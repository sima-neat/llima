#include "language/LanguageModelState.hpp"
#include "mla/RuntimeContext.hpp"

#include <cnpy.h>
#include <regex>
#include <stdexcept>

namespace simaai::llima
{

    namespace
    {

        template <class T_Visit>
        void ForEachAdapterModel(LanguageWorkspace& workspace, T_Visit visit)
        {
            auto visit_map = [&](auto& models) {
                for (auto& [key, model] : models)
                {
                    visit(model);
                }
            };
            visit_map(workspace.Stages.Pre);
            visit_map(workspace.Stages.Post);
            visit_map(workspace.Stages.Router);
            visit_map(workspace.Stages.Experts);
            visit_map(workspace.Stages.Conv);
            visit_map(workspace.Stages.ConvFinal);
            visit_map(workspace.Stages.Linear);
        }

    } // namespace

    void LanguageModel::BindAdapter(const std::shared_ptr<LoraAdapter>& adapter)
    {
        if (m_Workspace->BoundAdapter == adapter)
        {
            return;
        }
        std::lock_guard lock(RuntimeContext::GetInstance().ExecutionMutex);
        using Buffers = std::map<std::string, MlaBuffer*>;
        // Pending adapter binding update with retained relocations for commit or rollback.
        struct Change
        {
            MlaModelWithBuffer&                      Model;
            Buffers                                  BoundBuffers;
            std::shared_ptr<const RuntimeRelocation> Next;
            std::shared_ptr<const RuntimeRelocation> Previous;
        };
        std::vector<Change>                                        changes;
        const Buffers                                              empty;
        std::map<size_t, std::shared_ptr<const RuntimeRelocation>> prepared;
        ForEachAdapterModel(*m_Workspace, [&](MlaModelWithBuffer& model) {
            const auto     index   = model.m_Program->Index;
            const Buffers* desired = &empty;
            if (adapter)
            {
                const auto found = adapter->Bindings.find(index);
                if (found != adapter->Bindings.end())
                {
                    desired = &found->second;
                }
            }
            if (model.m_RelocBuffers == *desired)
            {
                return;
            }
            // A grouped final post can share its ELF with the single-token path.
            auto [slot, first] = prepared.try_emplace(index);
            if (first)
            {
                slot->second = model.PrepareReloc(*desired, true);
            }
            changes.push_back({ model, *desired, slot->second, model.m_Program->ActiveReloc });
        });

        // All ELF keys and ports are valid. Publish wrapper bindings only after every
        // native update succeeds. A failed driver call leaves existing requests retryable.
        size_t applied = 0;
        try
        {
            for (auto& change : changes)
            {
                change.Model.m_Program->ActivateRelocation(change.Next);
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
                    change.Model.m_Program->ActivateRelocation(change.Previous);
                }
                catch (const std::exception& error)
                {
                    // The wrapper still owns its original binding and will retry on submission.
                    m_Logger->error("Could not restore MLA relocation: {}", error.what());
                }
            }
            throw;
        }
        for (auto& change : changes)
        {
            change.Model.m_RelocBuffers.swap(change.BoundBuffers);
            change.Model.m_Relocation = std::move(change.Next);
        }
        m_Workspace->BoundAdapter = adapter;
    }

    void LanguageModel::SetReloc(const std::string& reloc_name)
    {
        if (m_Workspace->BoundAdapter && m_Workspace->BoundAdapter->Name == reloc_name)
        {
            return;
        }
        if (m_Files->PullsFiles())
        {
            throw std::runtime_error("LoRA requires a local model directory; the asset provider cannot list npy_files");
        }
        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        std::erase_if(m_Assets->Adapters, [](const auto& entry) { return entry.second.expired(); });
        const auto found   = m_Assets->Adapters.find(reloc_name);
        auto       adapter = found == m_Assets->Adapters.end() ? nullptr : found->second.lock();
        if (!adapter)
        {
            adapter                                 = std::make_shared<LoraAdapter>();
            adapter->Name                           = reloc_name;
            const auto                    directory = m_DevkitDir.parent_path() / "npy_files" / reloc_name;
            std::map<std::string, size_t> active_graphs;
            const auto&                   paths = RuntimeContext::GetInstance().Paths;
            ForEachAdapterModel(*m_Workspace, [&](const MlaModelWithBuffer& model) {
                const auto index = model.m_Program->Index;
                active_graphs.emplace(paths.at(index).filename().string(), index);
            });
            // Compiler weight-map names identify the ELF before the relocation section.
            static const std::regex GraphPattern(
                R"((_n(\d+)_(?:pre_layer\d+|post_layer\d+(?:_expert\d+|_conv_final)?|router_layer\d+|layer\d+_(?:conv|linear)))(?!_expert|_conv_final)(?=[_.]))");
            for (const auto& entry : std::filesystem::directory_iterator(directory))
            {
                if (entry.path().extension() != ".npy")
                {
                    continue;
                }
                std::smatch match;
                const auto  filename = entry.path().filename().string();
                if (!std::regex_search(filename, match, GraphPattern))
                {
                    throw std::invalid_argument("Invalid file name for relocation: " + filename);
                }
                const auto elf   = m_Cfg.language_model_name + match[1].str() + "_stage1_mla.elf";
                const auto graph = active_graphs.find(elf);
                if (graph == active_graphs.end())
                {
                    const auto width = std::stoul(match[2]);
                    // Packages may retain compiled group graphs which this configuration skips.
                    if (width > 1 && width != m_Cfg.lm_cfg.GetSingleNumTokens()
                        && (!m_UseGroupTokenModels || width == m_Cfg.pipeline_cfg.input_token_group_size)
                        && m_Files->Exists("elf_files/" + elf))
                    {
                        continue;
                    }
                    throw std::invalid_argument("LoRA names a graph not present in the model: " + filename);
                }
                const auto tensor = cnpy::npy_load(m_Files->GetPath("npy_files/" + reloc_name + "/" + filename));
                if (tensor.word_size != 1 || tensor.fortran_order || tensor.num_vals == 0)
                {
                    throw std::invalid_argument("LoRA tensor must contain contiguous row-major bytes: " + filename);
                }
                const auto key = entry.path().stem().string();
                // Compiler-produced arrays already contain the packed MLA section bytes.
                auto [buffer, inserted] = adapter->Buffers.try_emplace(
                    key,
                    key,
                    std::vector<size_t> { tensor.num_bytes() },
                    "int8",
                    false);
                buffer->second.Allocate();
                buffer->second.Upload(tensor.data<void>());
                adapter->Bindings[graph->second].emplace(key, &buffer->second);
            }
            if (adapter->Bindings.empty())
            {
                throw std::runtime_error("No LoRA relocation tensors found in " + directory.string());
            }
        }
        auto& cached = m_Assets->Adapters[reloc_name];
        BindAdapter(adapter);
        cached = adapter;
        InvalidateAllPromptReuse();
    }

    void LanguageModel::UnsetReloc()
    {
        if (!m_Workspace->BoundAdapter)
        {
            return;
        }
        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        BindAdapter(nullptr);
        InvalidateAllPromptReuse();
    }

} // namespace simaai::llima
