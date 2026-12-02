#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <system_error>
#include <thread>

#include <cnpy.h>

#include "MlaModel.hpp"
#include "RuntimeTestUtils.hpp"
#include "Setup.hpp"
#include "VisionLanguageModel.hpp"
#include "VlmConfig.hpp"
#include "mla/RuntimeContext.hpp"

using namespace simaai::llima;
namespace fs = std::filesystem;

namespace
{
    struct TestPackage
    {
        fs::path Path;
        explicit TestPackage(const fs::path& model)
        {
            std::string directory = (fs::temp_directory_path() / "llima-lora-XXXXXX").string();
            if (!::mkdtemp(directory.data()))
            {
                throw std::runtime_error("Could not create test directory");
            }
            Path = directory;
            try
            {
                fs::create_directory(Path / "npy_files");
                for (const auto& entry : fs::directory_iterator(fs::absolute(model)))
                {
                    if (entry.path().filename() != "npy_files")
                    {
                        fs::create_symlink(entry.path(), Path / entry.path().filename());
                    }
                }
            }
            catch (...)
            {
                fs::remove_all(Path);
                throw;
            }
        }
        VlmConfig DisableGroupPrefill()
        {
            const auto devkit = Path / "devkit";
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
            auto config                                            = nlohmann::json::parse(std::ifstream(source / "vlm_config.json"));
            config.at("pipeline_cfg")["input_token_group_offsets"] = nullptr;
            std::ofstream(devkit / "vlm_config.json") << config;
            return config.get<VlmConfig>();
        }
        ~TestPackage()
        {
            std::error_code ec;
            fs::remove_all(Path, ec);
        }
    };

    void Require(bool ok, const char* message)
    {
        if (!ok)
        {
            throw std::runtime_error(message);
        }
    }

    fs::path GetPreElf(const fs::path& directory, unsigned width = 1)
    {
        const std::regex pre("_n" + std::to_string(width) + R"(_pre_layer\d+_stage1_mla\.elf$)");
        fs::path         first;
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

    MlaModelIFMOFMLengths GetPortLengths(const fs::path& elf)
    {
        MlaModelWithBuffer probe(elf, {}, {});
        probe.Load();
        auto& context = RuntimeContext::GetInstance();
        return mla_get_ifm_ofm_len_vector(context.Models.at(context.Reserve(elf)->Index));
    }

    void ExpectMalformedRejected(const fs::path& path, const std::string& stem, size_t count)
    {
        fs::create_directory(path);
        const std::array<uint8_t, 16> bytes {};
        for (size_t i = 0; i < count; ++i)
        {
            cnpy::npy_save((path / (stem + "_" + std::to_string(i) + ".npy")).string(),
                           bytes.data(),
                           { bytes.size() });
        }
    }

    void Reject(VisionLanguageModel& model, const char* adapter, std::string_view diagnostic)
    {
        try
        {
            model.SetReloc(adapter);
        }
        catch (const std::invalid_argument& error)
        {
            if (std::string_view(error.what()).find(diagnostic) != std::string_view::npos)
            {
                return;
            }
            throw;
        }
        throw std::runtime_error("Accepted an invalid adapter: " + std::string(adapter));
    }

    void VerifyGraphWidths(const fs::path& model)
    {
        TestPackage package(fs::absolute(model));
        const auto  cfg   = package.DisableGroupPrefill();
        const auto  width = cfg.lm_cfg.GetSingleNumTokens();
        const auto  elf   = GetPreElf(package.Path / "elf_files", width);
        const auto  root  = package.Path / "npy_files";
        ExpectMalformedRejected(root / "unknown_width", "model_n65535_pre_layer0_stage1_mla", 1);
        ExpectMalformedRejected(root / "wrong_count", elf.stem().string(), GetPortLengths(elf).reloc_len_array.size() + 1);
        if (cfg.pipeline_cfg.input_token_group_size != width && cfg.pipeline_cfg.input_token_group_size > 1)
        {
            const auto group = std::regex_replace(elf.filename().string(), std::regex("_n[0-9]+_pre"), "_n" + std::to_string(cfg.pipeline_cfg.input_token_group_size) + "_pre");
            if (fs::is_regular_file(elf.parent_path() / group))
            {
                const std::array<uint8_t, 1> bytes {};
                const auto                   section = root / "wrong_count" / (fs::path(group).stem().string() + "_0.npy");
                cnpy::npy_save(section.string(), bytes.data(), { bytes.size() });
            }
        }
        VisionLanguageModel target(package.Path);
        Reject(target, "unknown_width", "graph not present");
        Reject(target, "wrong_count", "Relocation count");
        std::cout << "Validated N" << width << " as the active width with grouped prefill disabled\n";
    }

    using Buffers = std::vector<std::unique_ptr<MlaBuffer>>;

    Buffers Allocate(const std::vector<int>& lengths, const std::string& name, int pattern)
    {
        Buffers buffers;
        for (const auto n : lengths)
        {
            Require(n > 0, "Expected nonempty ELF ports");
            const size_t size   = static_cast<size_t>(n);
            auto         buffer = std::make_unique<MlaBuffer>(name, std::vector<size_t> { size }, "int8", false);
            buffer->Allocate();
            std::vector<uint8_t> data(size);
            for (size_t i = 0; i < size; ++i)
            {
                data[i] = pattern < 0 ? static_cast<uint8_t>(i * 31u + 7u) : static_cast<uint8_t>(pattern);
            }
            buffer->Upload(data.data());
            buffers.push_back(std::move(buffer));
        }
        return buffers;
    }

    std::vector<MlaBufferSlice> GetViews(const Buffers& buffers)
    {
        std::vector<MlaBufferSlice> slices;
        for (auto& buffer : buffers)
        {
            slices.emplace_back(buffer.get());
        }
        return slices;
    }

    std::map<std::string, MlaBuffer*> MakeRelocMap(const Buffers& buffers)
    {
        std::map<std::string, MlaBuffer*> result;
        for (size_t i = 0; i < buffers.size(); ++i)
        {
            result.emplace(fmt::format("port_{:03d}", i), buffers[i].get());
        }
        return result;
    }

    std::vector<uint8_t> TakeSnapshot(const Buffers& buffers)
    {
        std::vector<uint8_t> bytes;
        for (auto& buffer : buffers)
        {
            const auto begin = bytes.size();
            bytes.resize(begin + buffer->GetNumElems());
            buffer->InvalidateCache();
            buffer->Download(bytes.data() + begin);
        }
        return bytes;
    }

    void VerifyMixedQueue(const fs::path& elf, const MlaModelIFMOFMLengths& sizes, const fs::path& idle_model = {})
    {
        Require(!sizes.reloc_len_array.empty(), "Expected relocatable N1 pre ELF");
        auto               inputs = Allocate(sizes.ifm_len_array, "input", -1);
        auto               out_a  = Allocate(sizes.ofm_len_array, "out_a", 0);
        auto               out_b  = Allocate(sizes.ofm_len_array, "out_b", 0);
        auto               rel_a  = Allocate(sizes.reloc_len_array, "rel_a", 0x5a);
        auto               rel_b  = Allocate(sizes.reloc_len_array, "rel_b", 0xa5);
        MlaModelWithBuffer a(elf, GetViews(inputs), GetViews(out_a));
        MlaModelWithBuffer b(elf, GetViews(inputs), GetViews(out_b));
        a.UpdateReloc(MakeRelocMap(rel_a));
        a.Run();
        const auto direct_a = TakeSnapshot(out_a);
        auto&      context  = RuntimeContext::GetInstance();
        const auto program  = context.Reserve(elf);
        MlaModelWithBuffer::FreeAllModels(elf);
        Require(!context.Models.at(program->Index), "Explicit unload kept an idle shared program resident");
        for (auto& buffer : out_a)
        {
            buffer->Clear();
        }
        a.Run();
        Require(TakeSnapshot(out_a) == direct_a, "Reloading a program lost the wrapper's adapter");
        b.UpdateReloc(MakeRelocMap(rel_b));
        b.Run();
        const auto direct_b = TakeSnapshot(out_b);
        Require(direct_a != direct_b, "Chosen ELF and input cannot distinguish the two relocations");
        for (auto& buffer : out_a)
        {
            buffer->Clear();
        }
        for (auto& buffer : out_b)
        {
            buffer->Clear();
        }
        std::unique_ptr<VisionLanguageModel> idle;
        if (!idle_model.empty())
        {
            idle = std::make_unique<VisionLanguageModel>(idle_model);
        }
        a.AddToQueue();
        b.AddToQueue();
        idle.reset();
        Require(program->QueuedRuns == 2, "Destroying an idle model consumed another model's queued work");
        std::jthread([&] { MlaModelWithBuffer::FreeAllModels(elf); }).join();
        Require(context.Models.at(program->Index), "Bulk unload freed another thread's queued program");
        a.ResetReloc();
        b.ResetReloc();
        rel_a.clear();
        rel_b.clear();
        MlaModelWithBuffer::RunQueue();
        Require(TakeSnapshot(out_a) == direct_a && TakeSnapshot(out_b) == direct_b,
                "Sharing an ELF changed the queued runs' adapter selection");
        Require(!context.Models.at(program->Index), "Deferred unload kept the program after its final wait");
        a.AddToQueue();
        MlaModelWithBuffer::FreeAllModels(elf);
        MlaModelWithBuffer::DiscardQueue();
        Require(!context.Models.at(program->Index), "Discarding the pending run did not finish unloading");
    }
} // namespace

int main(int argc, char** argv)
{
    bool connected = false;
    try
    {
        if (argc == 3 && std::string_view(argv[1]) == "--graph-widths")
        {
            Connect({}, "/tmp/llima-lora-width-test.log", spdlog::level::warn);
            connected = true;
            VerifyGraphWidths(argv[2]);
            Disconnect();
            return 0;
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--queue-elf")
        {
            Connect({}, "/tmp/llima-lora-queue-test.log", spdlog::level::warn);
            connected = true;
            VerifyMixedQueue(argv[2], GetPortLengths(argv[2]), argc == 4 ? argv[3] : "");
            Disconnect();
            std::cout << "Mixed-adapter queue matches both direct submissions\n";
            return 0;
        }
        if (argc != 1 && argc != 2 && argc != 4)
        {
            throw std::invalid_argument("Usage: lora_adapter_test [MODEL_DIRECTORY [ADAPTER_A ADAPTER_B]] | --queue-elf ELF [IDLE_MODEL] | --graph-widths MODEL");
        }
        const fs::path model = argc > 1 ? fs::absolute(argv[1]) :
                                          test::ResolveModelDir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName, "LoRA recovery", "devkit/vlm_config.json");
        TestPackage    package(model);
        const auto     root = package.Path / "npy_files";
        if (argc == 4)
        {
            fs::create_directory_symlink(model / "npy_files" / argv[2], root / "adapter_a");
            fs::create_directory_symlink(model / "npy_files" / argv[3], root / "adapter_b");
        }
        Connect({}, "/tmp/llima-lora-adapter-test.log", spdlog::level::warn);
        connected            = true;
        const fs::path elf   = GetPreElf(package.Path / "elf_files");
        const auto     sizes = GetPortLengths(elf);
        const auto     ports = sizes.reloc_len_array.size();
        ExpectMalformedRejected(root / "wrong_count", elf.stem().string(), ports > 1 ? ports - 1 : ports + 1);
        ExpectMalformedRejected(root / "unknown_width", "model_n65535_pre_layer0_stage1_mla", 1);
        ExpectMalformedRejected(root / "unknown_graph", "model_n1_pre_layer255_stage1_mla", 1);
        {
            VisionLanguageModel target(package.Path);
            auto                chat = target.CreateChat();
            chat.ClearSystemPrompt();
            chat.AddQuery("Translate: the sky is blue.");
            auto generate = [&] {
                auto result = target.Generate(chat, { .MaxNewTokens = 32, .Callbacks = { .Text = [](const std::string&, bool, bool) {
                                                                          } } })
                                  .Text;
                Require(!result.empty(), "Expected generated text");
                return result;
            };
            const auto base = generate();
            Reject(target, "unknown_width", "graph not present");
            Reject(target, "unknown_graph", "graph not present");
            Reject(target, "wrong_count", "Relocation count");
            target.UnsetReloc();
            Require(generate() == base, "Rejected adapter changed base generation");
            if (argc == 4)
            {
                target.SetReloc("adapter_a");
                const auto a = generate();
                Reject(target, "wrong_count", "Relocation count");
                Require(generate() == a, "Rejected adapter displaced the selected adapter");
                target.SetReloc("adapter_b");
                Require(generate() != a, "Adapters A and B generated identical text");
                target.SetReloc("adapter_a");
                Require(generate() == a, "Adapter A was not restored");
                target.UnsetReloc();
            }
        }
        if (argc == 4)
        {
            VerifyMixedQueue(elf, sizes);
        }
        Disconnect();
    }
    catch (const std::exception& error)
    {
        if (connected)
        {
            try
            {
                Disconnect();
            }
            catch (...)
            {}
        }
        std::cerr << "LoRA adapter test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "LoRA adapter test passed\n";
    return 0;
}
