#include "language/ExpertTemplates.hpp"
#include "language/LanguageModelState.hpp"
#include "mla/RelocationLayout.hpp"
#include "mla/RuntimeContext.hpp"

#include <cnpy.h>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>
#include <tuple>

namespace simaai::llima
{

    namespace
    {

        template <class T_Visit>
        void for_each_adapter_model(LanguageWorkspace& workspace, T_Visit visit)
        {
            auto visit_map = [&](auto& models) {
                for (auto& [key, model] : models) { visit(model); }
            };
            visit_map(workspace.stages.pre);
            visit_map(workspace.stages.post);
            visit_map(workspace.stages.router);
            visit_map(workspace.stages.experts);
            visit_map(workspace.stages.conv);
            visit_map(workspace.stages.conv_final);
            visit_map(workspace.stages.linear);
        }

    } // namespace

    void LanguageModel::bind_adapter(const std::shared_ptr<LoraAdapter>& adapter)
    {
        if (workspace_->bound_adapter == adapter) { return; }
        std::lock_guard lock(RuntimeContext::get_instance().execution_mutex);
        using Sections = std::map<std::string, MlaRelocBinding>;
        // Pending adapter binding update with retained relocations for commit or rollback.
        struct Change
        {
            MlaModelWithBuffer& model;
            Sections bound_buffers;
            std::shared_ptr<const RuntimeRelocation> next;
            std::shared_ptr<const RuntimeRelocation> previous;
        };
        std::vector<Change> changes;
        const Sections empty;
        std::deque<Sections> overlaid; // expert-template instances: their base sections with the adapter's
        std::map<size_t, std::shared_ptr<const RuntimeRelocation>> prepared;
        const auto* templates = workspace_->expert_templates.get();
        for_each_adapter_model(*workspace_, [&](MlaModelWithBuffer& model) {
            const auto index      = model.program_->index;
            const Sections* found = nullptr;
            if (adapter)
            {
                const auto entry = adapter->bindings.find(index);
                if (entry != adapter->bindings.end()) { found = &entry->second; }
            }
            const Sections* desired = found ? found : &empty;
            // An expert template instance keeps its expert's record; the adapter replaces its LoRA sections
            // (or, merged, the expert's weights) by name.
            if (const auto* base = templates ? templates->base_sections(index) : nullptr)
            {
                desired = base;
                if (found)
                {
                    auto& sections = overlaid.emplace_back(*base);
                    for (const auto& [name, binding] : *found)
                    {
                        const auto slot = sections.find(name);
                        if (slot == sections.end())
                        {
                            throw std::invalid_argument("LoRA names a section the expert template does not have: "
                                                        + name);
                        }
                        slot->second = binding;
                    }
                    desired = &sections;
                }
            }
            if (model.reloc_buffers_ == *desired) { return; }
            // A grouped final post can share its ELF with the single-token path.
            auto [slot, first] = prepared.try_emplace(index);
            if (first) { slot->second = model.prepare_reloc(*desired, true); }
            changes.push_back({ model, *desired, slot->second, model.program_->active_reloc });
        });

        // All ELF keys and ports are valid. Publish wrapper bindings only after every
        // native update succeeds. A failed driver call leaves existing requests retryable.
        size_t applied = 0;
        try
        {
            for (auto& change : changes)
            {
                change.model.program_->activate_relocation(change.next);
                ++applied;
            }
        }
        catch (...)
        {
            while (applied > 0)
            {
                auto& change = changes[--applied];
                try
                {
                    change.model.program_->activate_relocation(change.previous);
                }
                catch (const std::exception& error)
                {
                    // The wrapper still owns its original binding and will retry on submission.
                    logger_->error("Could not restore MLA relocation: {}", error.what());
                }
            }
            throw;
        }
        for (auto& change : changes)
        {
            change.model.reloc_buffers_.swap(change.bound_buffers);
            change.model.relocation_ = std::move(change.next);
        }
        workspace_->bound_adapter = adapter;
    }

    void LanguageModel::set_reloc(const std::string& reloc_name)
    {
        if (workspace_->bound_adapter && workspace_->bound_adapter->name == reloc_name) { return; }
        if (workspace_->streamed_moe)
        {
            // A streamed package's template instances serve whichever expert their cache entry holds, so
            // they cannot keep an adapter's per-(layer, expert) sections.
            throw std::runtime_error("LoRA adapters are not supported with streamed MoE experts");
        }
        if (files_->pulls_files())
        {
            throw std::runtime_error("LoRA requires a local model directory; the asset provider cannot list npy_files");
        }
        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        std::erase_if(assets_->adapters, [](const auto& entry) { return entry.second.expired(); });
        const auto found = assets_->adapters.find(reloc_name);
        auto adapter     = found == assets_->adapters.end() ? nullptr : found->second.lock();
        if (!adapter)
        {
            adapter              = std::make_shared<LoraAdapter>();
            adapter->name        = reloc_name;
            const auto directory = devkit_dir_.parent_path() / "npy_files" / reloc_name;
            std::map<std::string, size_t> active_graphs;
            std::map<size_t, std::map<std::string, std::string>> graph_files; // Runtime program index -> key -> file.
            const auto& paths = RuntimeContext::get_instance().paths;
            for_each_adapter_model(*workspace_, [&](const MlaModelWithBuffer& model) {
                const auto index = model.program_->index;
                active_graphs.emplace(paths.at(index).filename().string(), index);
            });
            // Expert template sections are per (width, layer, expert); the key is the section name.
            static const std::regex TemplatePattern(
                R"(_n(\d+)_moe_expert_template_layer(\d+)_expert(\d+)_.*_mla_reloc\.(.+)$)");
            // Compiler weight-map names identify the ELF before the relocation section.
            static const std::regex GraphPattern(
                R"(_(n(\d+)_(?:pre_layer\d+|post_layer\d+(?:_conv_final)?|router_layer\d+|layer\d+_(?:conv|linear)))(?!_conv_final)(?=[_.]))");
            // Packages may retain compiled group graphs which this configuration skips.
            const auto skipped_group = [&](unsigned long width, const std::string& stage) {
                return width > 1 && width != cfg_.lm_cfg.get_single_num_tokens()
                       && (!use_group_token_models_ || width == cfg_.pipeline_cfg.input_token_group_size)
                       && has_elf(stage);
            };
            for (const auto& entry : std::filesystem::directory_iterator(directory))
            {
                if (entry.path().extension() != ".npy") { continue; }
                std::smatch match;
                const auto filename = entry.path().filename().string();
                const auto stem     = entry.path().stem().string();
                if (std::regex_search(stem, match, TemplatePattern))
                {
                    const auto* templates = workspace_->expert_templates.get();
                    const auto program    = templates ?
                                                templates->instance_program(static_cast<uint16_t>(std::stoul(match[1])),
                                                                            static_cast<uint8_t>(std::stoul(match[2])),
                                                                            static_cast<uint16_t>(std::stoul(match[3]))) :
                                                std::nullopt;
                    if (!program)
                    {
                        const auto width = std::stoul(match[1]);
                        if (skipped_group(width, fmt::format("n{}_moe_expert_template", width))) { continue; }
                        throw std::invalid_argument("LoRA names an expert not present in the model: " + filename);
                    }
                    graph_files[*program].emplace(match[4].str(), filename);
                    continue;
                }
                if (!std::regex_search(filename, match, GraphPattern))
                {
                    throw std::invalid_argument("Invalid file name for relocation: " + filename);
                }
                const auto stage = match[1].str();
                const auto graph = active_graphs.find(get_elf_name(stage));
                if (graph == active_graphs.end())
                {
                    if (skipped_group(std::stoul(match[2]), stage)) { continue; }
                    throw std::invalid_argument("LoRA names a graph not present in the model: " + filename);
                }
                graph_files[graph->second].emplace(entry.path().stem().string(), filename);
            }
            // Slabs keep the adapter's descriptors and imports independent of its tensor and program counts
            // while the heap can hold them.
            std::vector<std::tuple<size_t, std::string, std::string>> sections; // Program index, key, path.
            std::vector<size_t> lengths;
            for (const auto& [index, files] : graph_files)
            {
                check_relocation_alignment(paths.at(index));
                for (const auto& [key, filename] : files)
                {
                    const std::string path = files_->get_path("npy_files/" + reloc_name + "/" + filename);
                    const std::unique_ptr<FILE, int (*)(FILE*)> file(std::fopen(path.c_str(), "rb"), std::fclose);
                    if (!file) { throw std::runtime_error("Could not open LoRA tensor: " + filename); }
                    size_t word_size = 0;
                    std::vector<size_t> shape;
                    bool fortran_order = false;
                    cnpy::parse_npy_header(file.get(), word_size, shape, fortran_order);
                    const auto count = std::accumulate(shape.begin(), shape.end(), size_t { 1 }, std::multiplies<>());
                    if (word_size != 1 || fortran_order || count == 0)
                    {
                        throw std::invalid_argument("LoRA tensor must contain contiguous row-major bytes: " + filename);
                    }
                    sections.emplace_back(index, key, path);
                    lengths.push_back(count);
                }
            }
            const auto layout = allocate_relocation_layout(lengths, [&](const RelocationLayout& candidate) {
                adapter->slabs.clear();
                for (const auto size : candidate.slab_sizes)
                {
                    auto name = reloc_name + "_slab" + std::to_string(adapter->slabs.size());
                    adapter->slabs.push_back(
                        std::make_unique<MlaBuffer>(std::move(name), std::vector<size_t> { size }, "int8", false));
                    adapter->slabs.back()->allocate();
                }
            });
            for (size_t i = 0; i < sections.size(); ++i)
            {
                const auto& [index, key, path] = sections[i];
                const auto [slab, offset]      = layout.placements[i];
                const auto tensor              = cnpy::npy_load(path);
                if (tensor.num_bytes() != lengths[i])
                {
                    throw std::runtime_error("LoRA tensor changed while loading: " + path);
                }
                // Compiler-produced arrays already contain the packed MLA section bytes.
                adapter->slabs[slab]->upload_raw(tensor.data<void>(), offset, lengths[i], false);
                adapter->bindings[index].emplace(key,
                                                 MlaRelocBinding { adapter->slabs[slab].get(), offset, lengths[i] });
            }
            for (const auto& slab : adapter->slabs) { slab->flush_cache(); }
            if (adapter->bindings.empty())
            {
                throw std::runtime_error("No LoRA relocation tensors found in " + directory.string());
            }
        }
        auto& cached = assets_->adapters[reloc_name];
        bind_adapter(adapter);
        cached = adapter;
        invalidate_all_prompt_reuse();
    }

    void LanguageModel::unset_reloc()
    {
        if (!workspace_->bound_adapter) { return; }
        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        bind_adapter(nullptr);
        invalidate_all_prompt_reuse();
    }

} // namespace simaai::llima
