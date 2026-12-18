#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <regex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <cnpy.h>
#include <dlfcn.h>
#include <simaai/gst-api.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "MlaModel.hpp"
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"
#include "VlmConfig.hpp"
#include "mla/RelocationLayout.hpp"
#include "mla/RuntimeContext.hpp"

using namespace simaai::llima;
namespace fs = std::filesystem;

namespace simaai::llima
{
    // Binds sections at byte offsets, which the public update_reloc cannot express.
    struct MlaModelTestAccess
    {
        static void bind_sections(MlaModelWithBuffer& model, std::map<std::string, MlaRelocBinding> relocs)
        {
            std::lock_guard lock(RuntimeContext::get_instance().execution_mutex);
            auto binding = model.prepare_reloc(relocs, true);
            model.program_->activate_relocation(binding);
            model.reloc_buffers_.swap(relocs);
            model.relocation_ = std::move(binding);
        }
    };
} // namespace simaai::llima

namespace
{
    constexpr const char* LoraModelEnv         = "SIMA_TEST_LLIMA_LORA_MODEL";
    constexpr const char* DefaultLoraModelName = "Qwen2.5-0.5B-Instruct-LoRA-CI-a16w4";

    // Makes the next relocation update fail before it reaches MLA-RT.
    bool s_fail_next_update = false;

    struct TestPackage
    {
        fs::path path;
        explicit TestPackage(const fs::path& model)
        {
            std::string directory = (fs::temp_directory_path() / "llima-lora-XXXXXX").string();
            if (!::mkdtemp(directory.data())) { throw std::runtime_error("Could not create test directory"); }
            path = directory;
            try
            {
                fs::create_directory(path / "npy_files");
                for (const auto& entry : fs::directory_iterator(fs::absolute(model)))
                {
                    if (entry.path().filename() != "npy_files")
                    {
                        fs::create_symlink(entry.path(), path / entry.path().filename());
                    }
                }
            }
            catch (...)
            {
                fs::remove_all(path);
                throw;
            }
        }
        VlmConfig disable_group_prefill()
        {
            const auto devkit = path / "devkit";
            const auto source = fs::read_symlink(devkit);
            fs::remove(devkit);
            fs::create_directory(devkit);
            for (const auto& entry : fs::directory_iterator(source))
            {
                if (entry.path().filename() != "vlm_config.json")
                {
                    fs::create_symlink(entry.path(), devkit / entry.path().filename());
                }
            }
            auto config = nlohmann::json::parse(std::ifstream(source / "vlm_config.json"));
            config.at("pipeline_cfg")["input_token_group_offsets"] = nullptr;
            std::ofstream(devkit / "vlm_config.json") << config;
            return config.get<VlmConfig>();
        }
        ~TestPackage()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    using simaai::llima::test::require;

    fs::path get_pre_elf(const fs::path& directory, unsigned width = 1)
    {
        const std::regex pre("_n" + std::to_string(width) + R"(_pre_layer\d+_stage1_mla\.elf$)");
        fs::path first;
        for (const auto& entry : fs::directory_iterator(directory))
        {
            if (std::regex_search(entry.path().filename().string(), pre) && (first.empty() || entry.path() < first))
            {
                first = entry.path();
            }
        }
        if (first.empty())
        {
            throw std::runtime_error("No pre ELF for N" + std::to_string(width) + " in " + directory.string());
        }
        return first;
    }

    struct PortLengths
    {
        std::vector<int> ifm_len_array, ofm_len_array, reloc_len_array;
    };

    PortLengths get_port_lengths(const fs::path& elf)
    {
        MlaModelWithBuffer probe(elf, {}, {});
        probe.load();
        auto& context     = RuntimeContext::get_instance();
        const auto& model = *context.models.at(context.reserve(elf)->index);
        const auto copy   = [](auto lengths) {
            return std::vector<int>(lengths.begin(), lengths.end());
        };
        return { copy(model.ifmLengths()), copy(model.ofmLengths()), copy(model.relocLengths()) };
    }

    // Another relocatable N1 pre ELF, then the given ELF, whose sections then follow another program's.
    std::vector<fs::path> get_relocatable_elfs(const fs::path& directory, const fs::path& elf)
    {
        static const std::regex PreElf(R"(_n1_pre_layer\d+_stage1_mla\.elf$)");
        std::vector<fs::path> candidates;
        for (const auto& entry : fs::directory_iterator(directory))
        {
            if (entry.path() != elf && std::regex_search(entry.path().filename().string(), PreElf))
            {
                candidates.push_back(entry.path());
            }
        }
        std::ranges::sort(candidates);
        for (const auto& candidate : candidates)
        {
            if (!get_port_lengths(candidate).reloc_len_array.empty()) { return { candidate, elf }; }
        }
        return { elf };
    }

    void expect_malformed_rejected(const fs::path& path, const std::string& stem, size_t count)
    {
        fs::create_directory(path);
        const std::array<uint8_t, 16> bytes {};
        for (size_t i = 0; i < count; ++i)
        {
            cnpy::npy_save((path / (stem + "_" + std::to_string(i) + ".npy")).string(), bytes.data(), { bytes.size() });
        }
    }

    void reject(VisionLanguageModel& model, const char* adapter, std::string_view diagnostic)
    {
        try
        {
            model.set_reloc(adapter);
        }
        catch (const std::invalid_argument& error)
        {
            if (std::string_view(error.what()).find(diagnostic) != std::string_view::npos) { return; }
            throw;
        }
        throw std::runtime_error("Accepted an invalid adapter: " + std::string(adapter));
    }

    void verify_graph_widths(const fs::path& model)
    {
        TestPackage package(fs::absolute(model));
        const auto cfg   = package.disable_group_prefill();
        const auto width = cfg.lm_cfg.get_single_num_tokens();
        const auto elf   = get_pre_elf(package.path / "elf_files", width);
        const auto root  = package.path / "npy_files";
        expect_malformed_rejected(root / "unknown_width", "model_n65535_pre_layer0_stage1_mla", 1);
        expect_malformed_rejected(root / "wrong_count", elf.stem().string(),
                                  get_port_lengths(elf).reloc_len_array.size() + 1);
        if (cfg.pipeline_cfg.input_token_group_size != width && cfg.pipeline_cfg.input_token_group_size > 1)
        {
            const auto group =
                std::regex_replace(elf.filename().string(), std::regex("_n[0-9]+_pre"),
                                   "_n" + std::to_string(cfg.pipeline_cfg.input_token_group_size) + "_pre");
            if (fs::is_regular_file(elf.parent_path() / group))
            {
                const std::array<uint8_t, 1> bytes {};
                const auto section = root / "wrong_count" / (fs::path(group).stem().string() + "_0.npy");
                cnpy::npy_save(section.string(), bytes.data(), { bytes.size() });
            }
        }
        VisionLanguageModel target(package.path);
        reject(target, "unknown_width", "graph not present");
        reject(target, "wrong_count", "Relocation count");
        std::cout << "Validated N" << width << " as the active width with grouped prefill disabled\n";
    }

    // Token IDs, because different token sequences can decode to the same text.
    std::vector<uint32_t> generate(VisionLanguageModel& model)
    {
        auto chat = model.create_chat();
        chat.clear_system_prompt();
        chat.add_query("Translate: the sky is blue.");
        auto result = model
                          .generate(chat, { .max_new_tokens = 32,
                                            .callbacks      = { .text =
                                                                    [](const std::string&, bool, bool) {
                                                               } } })
                          .token_ids;
        require(!result.empty(), "Expected generated tokens");
        return result;
    }

    size_t count_open_descriptors()
    {
        return static_cast<size_t>(std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator {}));
    }

    // A forked child, connected on its own, loads an adapter with two descriptors per slab and one for the
    // zero allocation, whatever its program count; eight leave room for the files read while loading.
    void verify_descriptor_limit(const fs::path& package, const char* adapter)
    {
        const pid_t child = ::fork();
        require(child >= 0, "Could not fork the descriptor-limit check");
        if (child == 0)
        {
            int code = 1;
            try
            {
                test::Connection connection("/tmp/llima-lora-limit-test.log", spdlog::level::warn);
                {
                    VisionLanguageModel target(package);
                    size_t programs = 0;
                    for (const auto& model : RuntimeContext::get_instance().models)
                    {
                        programs += model && !model->relocLengths().empty() ? 1 : 0;
                    }
                    require(programs > 0, "Expected relocatable programs");
                    rlimit limit {};
                    require(::getrlimit(RLIMIT_NOFILE, &limit) == 0, "Could not read the descriptor limit");
                    limit.rlim_cur = count_open_descriptors() + 8;
                    require(::setrlimit(RLIMIT_NOFILE, &limit) == 0, "Could not lower the descriptor limit");
                    target.set_reloc(adapter);
                    generate(target);
                    std::cout << "Loaded " << adapter << " for " << programs << " relocatable programs under "
                              << limit.rlim_cur << " descriptors\n";
                }
                connection.close();
                code = 0;
            }
            catch (const std::exception& error)
            {
                std::cerr << "Descriptor-limit check failed: " << error.what() << '\n';
            }
            std::exit(code);
        }
        int status = 0;
        require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                "Loading an adapter needed descriptors per program");
    }

    // The first update of a program fails, so no adapter was ever applied; the base model must still run.
    void verify_first_update_failure(VisionLanguageModel& target)
    {
        const auto base    = generate(target);
        s_fail_next_update = true;
        bool reported      = false;
        try
        {
            target.set_reloc("adapter_a");
        }
        catch (const std::runtime_error& error)
        {
            reported = std::string_view(error.what()).find("MLA-RT relocation failed") != std::string_view::npos;
        }
        require(reported && !s_fail_next_update, "A failed first relocation update was not reported");
        require(generate(target) == base, "A failed first relocation update changed base generation");
        std::cout << "The base model runs after a failed first relocation update\n";
    }

    // Each switch frees the previous adapter, its imports and the lanes that reserved them.
    void verify_switch_descriptors(VisionLanguageModel& target)
    {
        std::map<std::string, size_t> bound;
        std::optional<size_t> unset;
        for (int i = 0; i < 10; ++i)
        {
            const std::string adapter = i % 2 == 0 ? "adapter_a" : "adapter_b";
            target.set_reloc(adapter);
            generate(target);
            const auto [count, first] = bound.try_emplace(adapter, count_open_descriptors());
            require(first || count->second == count_open_descriptors(), "Switching to an adapter leaked descriptors");
            target.unset_reloc();
            generate(target);
            require(unset.value_or(count_open_descriptors()) == count_open_descriptors(),
                    "Unsetting an adapter leaked descriptors");
            unset = count_open_descriptors();
        }
        std::cout << "Ten switches kept " << bound["adapter_a"] << " and " << bound["adapter_b"]
                  << " descriptors with an adapter and " << *unset << " without\n";
    }

    using Buffers = std::vector<std::unique_ptr<MlaBuffer>>;

    Buffers allocate(const std::vector<int>& lengths, const std::string& name, int pattern)
    {
        Buffers buffers;
        for (const auto n : lengths)
        {
            require(n > 0, "Expected nonempty ELF ports");
            const size_t size = static_cast<size_t>(n);
            auto buffer       = std::make_unique<MlaBuffer>(name, std::vector<size_t> { size }, "int8", false);
            buffer->allocate();
            std::vector<uint8_t> data(size);
            for (size_t i = 0; i < size; ++i)
            {
                data[i] = pattern < 0 ? static_cast<uint8_t>(i * 31u + 7u) : static_cast<uint8_t>(pattern);
            }
            buffer->upload(data.data());
            buffers.push_back(std::move(buffer));
        }
        return buffers;
    }

    std::unique_ptr<MlaBuffer> upload_bytes(const std::string& name, const uint8_t* data, size_t size)
    {
        auto buffer = std::make_unique<MlaBuffer>(name, std::vector<size_t> { size }, "int8", false);
        buffer->allocate();
        buffer->upload(data);
        return buffer;
    }

    std::vector<MlaBufferSlice> get_views(const Buffers& buffers)
    {
        std::vector<MlaBufferSlice> slices;
        for (auto& buffer : buffers) { slices.emplace_back(buffer.get()); }
        return slices;
    }

    std::map<std::string, MlaBuffer*> make_reloc_map(const Buffers& buffers)
    {
        std::map<std::string, MlaBuffer*> result;
        for (size_t i = 0; i < buffers.size(); ++i) { result.emplace(fmt::format("port_{:03d}", i), buffers[i].get()); }
        return result;
    }

    std::vector<uint8_t> take_snapshot(const Buffers& buffers)
    {
        std::vector<uint8_t> bytes;
        for (auto& buffer : buffers)
        {
            const auto begin = bytes.size();
            bytes.resize(begin + buffer->get_num_elems());
            buffer->invalidate_cache();
            buffer->download(bytes.data() + begin);
        }
        return bytes;
    }

    // Sections of several programs packed into one slab must match separate buffers, which an ignored offset
    // would not; ports aliasing offset 0 of one allocation, as zero relocations do, must match copies.
    void verify_slab_sections(const std::vector<fs::path>& elfs)
    {
        std::vector<PortLengths> sizes;
        std::vector<size_t> lengths;
        for (const auto& elf : elfs)
        {
            sizes.push_back(get_port_lengths(elf));
            require(!sizes.back().reloc_len_array.empty(),
                    "Expected relocation sections in " + elf.filename().string());
            lengths.insert(lengths.end(), sizes.back().reloc_len_array.begin(), sizes.back().reloc_len_array.end());
        }
        const auto layout = pack_relocation_sections(lengths);
        require(layout.slab_sizes.size() == 1, "Expected the sections to fit one slab");
        std::vector<uint8_t> image(layout.slab_sizes.front(), 0);
        for (size_t i = 0; i < lengths.size(); ++i)
        {
            for (size_t j = 0; j < lengths[i]; ++j)
            {
                image[layout.placements[i].offset + j] = static_cast<uint8_t>(j * 31u + 7u + i * 69u);
            }
        }
        MlaBuffer slab("slab", { image.size() }, "int8", false);
        slab.allocate();
        slab.upload(image.data());
        size_t first     = 0;
        size_t detecting = 0;
        for (size_t e = 0; e < elfs.size(); ++e)
        {
            const auto& size   = sizes[e];
            const size_t count = size.reloc_len_array.size();
            const auto largest = *std::max_element(lengths.begin() + first, lengths.begin() + first + count);
            auto shared        = upload_bytes("shared", image.data() + layout.placements[first].offset, largest);
            Buffers separate;
            Buffers at_zero;
            Buffers copies;
            std::map<std::string, MlaRelocBinding> in_slab;
            std::map<std::string, MlaRelocBinding> aliased;
            for (size_t k = 0; k < count; ++k)
            {
                const auto i      = first + k;
                const auto offset = layout.placements[i].offset;
                const auto key    = fmt::format("port_{:03d}", k);
                separate.push_back(upload_bytes("separate", image.data() + offset, lengths[i]));
                at_zero.push_back(upload_bytes("at_zero", image.data(), lengths[i]));
                copies.push_back(upload_bytes("copy", image.data() + layout.placements[first].offset, lengths[i]));
                in_slab.emplace(key, MlaRelocBinding { &slab, offset, lengths[i] });
                aliased.emplace(key, MlaRelocBinding { shared.get(), 0, lengths[i] });
            }
            auto inputs = allocate(size.ifm_len_array, "input", -1);
            std::array<Buffers, 5> outputs;
            for (auto& output : outputs) { output = allocate(size.ofm_len_array, "output", 0); }
            MlaModelWithBuffer by_buffer(elfs[e], get_views(inputs), get_views(outputs[0]));
            MlaModelWithBuffer by_offset(elfs[e], get_views(inputs), get_views(outputs[1]));
            MlaModelWithBuffer by_zero(elfs[e], get_views(inputs), get_views(outputs[2]));
            MlaModelWithBuffer by_copy(elfs[e], get_views(inputs), get_views(outputs[3]));
            MlaModelWithBuffer by_alias(elfs[e], get_views(inputs), get_views(outputs[4]));
            by_buffer.update_reloc(make_reloc_map(separate));
            by_buffer.run();
            by_zero.update_reloc(make_reloc_map(at_zero));
            by_zero.run();
            MlaModelTestAccess::bind_sections(by_offset, in_slab);
            by_offset.run();
            by_copy.update_reloc(make_reloc_map(copies));
            by_copy.run();
            MlaModelTestAccess::bind_sections(by_alias, aliased);
            by_alias.run();
            const auto expected = take_snapshot(outputs[0]);
            const bool detects  = take_snapshot(outputs[2]) != expected;
            detecting += detects ? 1 : 0;
            require(take_snapshot(outputs[1]) == expected, "Slab relocation sections differ from separate buffers");
            require(take_snapshot(outputs[4]) == take_snapshot(outputs[3]),
                    "Ports aliasing one allocation at offset 0 differ from separate copies");
            for (auto* model : { &by_buffer, &by_offset, &by_zero, &by_copy, &by_alias }) { model->reset_reloc(); }
            std::cout << elfs[e].filename().string() << ": " << count << " sections at slab offsets up to "
                      << layout.placements[first + count - 1].offset << " match separate buffers; " << count
                      << " ports aliasing offset 0 match separate copies"
                      << (detects ? "; an ignored offset changes the output\n" : "\n");
            first += count;
        }
        require(detecting > 0, "Chosen ELFs and input cannot detect an ignored relocation offset");
        std::cout << "Slab relocation of " << lengths.size() << " sections from " << elfs.size() << " programs in "
                  << image.size() << " bytes matches separate buffers\n";
    }

    void verify_mixed_queue(const fs::path& elf, const PortLengths& sizes, const fs::path& idle_model = {})
    {
        require(!sizes.reloc_len_array.empty(), "Expected relocatable N1 pre ELF");
        auto inputs = allocate(sizes.ifm_len_array, "input", -1);
        auto out_a  = allocate(sizes.ofm_len_array, "out_a", 0);
        auto out_b  = allocate(sizes.ofm_len_array, "out_b", 0);
        auto rel_a  = allocate(sizes.reloc_len_array, "rel_a", 0x5a);
        auto rel_b  = allocate(sizes.reloc_len_array, "rel_b", 0xa5);
        MlaModelWithBuffer a(elf, get_views(inputs), get_views(out_a));
        MlaModelWithBuffer b(elf, get_views(inputs), get_views(out_b));
        a.update_reloc(make_reloc_map(rel_a));
        a.run();
        const auto direct_a = take_snapshot(out_a);
        auto& context       = RuntimeContext::get_instance();
        const auto program  = context.reserve(elf);
        MlaModelWithBuffer::free_all_models(elf);
        require(!context.models.at(program->index), "Explicit unload kept an idle shared program resident");
        for (auto& buffer : out_a) { buffer->clear(); }
        a.run();
        require(take_snapshot(out_a) == direct_a, "Reloading a program lost the wrapper's adapter");
        b.update_reloc(make_reloc_map(rel_b));
        b.run();
        const auto direct_b = take_snapshot(out_b);
        require(direct_a != direct_b, "Chosen ELF and input cannot distinguish the two relocations");
        for (auto& buffer : out_a) { buffer->clear(); }
        for (auto& buffer : out_b) { buffer->clear(); }
        std::unique_ptr<VisionLanguageModel> idle;
        if (!idle_model.empty()) { idle = std::make_unique<VisionLanguageModel>(idle_model); }
        a.add_to_queue();
        b.add_to_queue();
        idle.reset();
        require(program->queued_runs == 2, "Destroying an idle model consumed another model's queued work");
        std::jthread([&] { MlaModelWithBuffer::free_all_models(elf); }).join();
        require(context.models.at(program->index) != nullptr, "Bulk unload freed another thread's queued program");
        a.reset_reloc();
        b.reset_reloc();
        rel_a.clear();
        rel_b.clear();
        MlaModelWithBuffer::run_queue();
        require(take_snapshot(out_a) == direct_a && take_snapshot(out_b) == direct_b,
                "Sharing an ELF changed the queued runs' adapter selection");
        require(!context.models.at(program->index), "Deferred unload kept the program after its final wait");
        a.add_to_queue();
        MlaModelWithBuffer::free_all_models(elf);
        MlaModelWithBuffer::discard_queue();
        require(!context.models.at(program->index), "Discarding the pending run did not finish unloading");
    }
} // namespace

// Wrap MLA-RT's relocation update to inject a failure.
extern "C" int mla_update_model_reloc(mla_model_p model, int count, const mla_tensor relocations[])
{
    static auto* const Update =
        reinterpret_cast<decltype(&mla_update_model_reloc)>(::dlsym(RTLD_NEXT, "mla_update_model_reloc"));
    if (!Update) { std::abort(); }
    if (std::exchange(s_fail_next_update, false)) { return -ENOMEM; }
    return Update(model, count, relocations);
}

int main(int argc, char** argv)
{
    try
    {
        if (argc == 3 && std::string_view(argv[1]) == "--graph-widths")
        {
            test::Connection connection("/tmp/llima-lora-width-test.log", spdlog::level::warn);
            verify_graph_widths(argv[2]);
            connection.close();
            return 0;
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--queue-elf")
        {
            test::Connection connection("/tmp/llima-lora-queue-test.log", spdlog::level::warn);
            const auto sizes = get_port_lengths(argv[2]);
            verify_slab_sections({ argv[2] });
            verify_mixed_queue(argv[2], sizes, argc == 4 ? argv[3] : "");
            connection.close();
            std::cout << "Mixed-adapter queue matches both direct submissions\n";
            return 0;
        }
        if (argc > 4)
        {
            throw std::invalid_argument("Usage: lora_adapter_test [[MODEL_DIRECTORY] [ADAPTER_A ADAPTER_B]] | "
                                        "--queue-elf ELF [IDLE_MODEL] | --graph-widths MODEL");
        }
        // Without a model directory, two adapters select the LoRA fixture and none the text model.
        const bool adapters = argc >= 3;
        fs::path model;
        if (argc == 2 || argc == 4) { model = fs::absolute(argv[1]); }
        else if (adapters)
        {
            model = test::resolve_model_dir(LoraModelEnv, DefaultLoraModelName, "LoRA", "devkit/vlm_config.json");
        }
        else
        {
            model = test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName, "LoRA recovery",
                                            "devkit/vlm_config.json");
        }
        TestPackage package(model);
        const auto root = package.path / "npy_files";
        if (adapters)
        {
            fs::create_directory_symlink(model / "npy_files" / argv[argc - 2], root / "adapter_a");
            fs::create_directory_symlink(model / "npy_files" / argv[argc - 1], root / "adapter_b");
            verify_descriptor_limit(package.path, "adapter_a");
        }

        test::Connection connection("/tmp/llima-lora-adapter-test.log", spdlog::level::warn);

        const fs::path elf = get_pre_elf(package.path / "elf_files");
        const auto sizes   = get_port_lengths(elf);
        const auto ports   = sizes.reloc_len_array.size();
        expect_malformed_rejected(root / "wrong_count", elf.stem().string(), ports > 1 ? ports - 1 : ports + 1);
        expect_malformed_rejected(root / "unknown_width", "model_n65535_pre_layer0_stage1_mla", 1);
        expect_malformed_rejected(root / "unknown_graph", "model_n1_pre_layer255_stage1_mla", 1);
        {
            VisionLanguageModel target(package.path);
            const auto base = generate(target);
            reject(target, "unknown_width", "graph not present");
            reject(target, "unknown_graph", "graph not present");
            reject(target, "wrong_count", "Relocation count");
            target.unset_reloc();
            require(generate(target) == base, "Rejected adapter changed base generation");
            if (adapters)
            {
                verify_first_update_failure(target);
                target.set_reloc("adapter_a");
                const auto a = generate(target);
                reject(target, "wrong_count", "Relocation count");
                require(generate(target) == a, "Rejected adapter displaced the selected adapter");
                target.set_reloc("adapter_b");
                require(generate(target) != a, "Adapters A and B generated identical tokens");
                target.set_reloc("adapter_a");
                require(generate(target) == a, "Adapter A was not restored");
                target.unset_reloc();
                verify_switch_descriptors(target);
            }
        }
        if (adapters)
        {
            verify_slab_sections(get_relocatable_elfs(package.path / "elf_files", elf));
            verify_mixed_queue(elf, sizes);
        }
        connection.close();
    }
    catch (const std::exception& error)
    {
        std::cerr << "LoRA adapter test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "LoRA adapter test passed\n";
    return 0;
}
