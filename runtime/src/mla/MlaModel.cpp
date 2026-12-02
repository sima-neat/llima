#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <simaai/gst-api.h>
#include <spdlog/spdlog.h>

#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "mla/RuntimeContext.hpp"


namespace simaai::llima
{
    namespace
    {

        // Owns a submitted run's program, relocations and buffer imports until execution or discard.
        struct QueuedRun
        {
            QueuedRun()                     = default;
            QueuedRun(QueuedRun&&) noexcept = default;
            ~QueuedRun()
            {
                if (!Program)
                {
                    return;
                }
                std::lock_guard lock(Program->Context->ExecutionMutex);
                ReleaseLocked();
            }

            void ReleaseLocked()
            {
                auto& context = *Program->Context;
                if (context.Handle && ConnectionGeneration == context.ConnectionGeneration)
                {
                    --Program->QueuedRuns;
                    if (Program->QueuedRuns == 0 && Program->UnloadRequested)
                    {
                        Program->Unload();
                    }
                }
                Relocation.reset();
                Imports.clear();
                Program.reset();
            }

            std::shared_ptr<RuntimeProgram>                   Program;
            std::shared_ptr<const RuntimeRelocation>          Relocation;
            uint64_t                                          ConnectionGeneration = 0;
            std::vector<std::shared_ptr<RuntimeBufferImport>> Imports;
            std::vector<mla_tensor>                           Ifms;
            std::vector<mla_tensor>                           Ofms;
        };

        RuntimeContext& GetRuntimeState()
        {
            return RuntimeContext::GetInstance();
        }

        thread_local std::vector<QueuedRun> s_QueuedRuns;
        thread_local std::size_t            s_QueuedRunCount = 0;

        mla_handle_p RequireHandle()
        {
            auto& state = GetRuntimeState();
            if (!state.Handle)
            {
                throw std::runtime_error("MLA-RT is not connected; call connect() first");
            }
            return state.Handle;
        }

        const std::shared_ptr<RuntimeBufferImport>& ImportBuffer(MlaBuffer* buffer)
        {
            auto&          state      = GetRuntimeState();
            const uint64_t generation = buffer->GetAllocationGeneration();
            if (generation == 0)
            {
                throw std::logic_error("cannot import an unallocated MLA buffer");
            }

            const auto found = state.ImportedBuffers.find(generation);
            if (found != state.ImportedBuffers.end())
            {
                return found->second;
            }

            uint32_t id = 0;
            // The driver holds its own dma_buf_get() reference until this import is released.
            const int rc = mla_import_dmabuf(
                RequireHandle(),
                buffer->GetDmabufFd(),
                MLA_BUF_IFM,
                &id,
                nullptr);
            if (rc != 0)
            {
                throw std::runtime_error(fmt::format(
                    "MLA-RT failed to import DMA-BUF: rc={} ({})",
                    rc,
                    std::strerror(rc < 0 ? -rc : rc)));
            }
            return state.ImportedBuffers.emplace(generation,
                                                 std::shared_ptr<RuntimeBufferImport>(new RuntimeBufferImport { &state, id, state.ConnectionGeneration }))
                .first->second;
        }

        bool PathMatchesFamily(
            const std::filesystem::path&                model_path,
            const std::optional<std::filesystem::path>& selector)
        {
            if (!selector)
            {
                return true;
            }
            const auto model  = std::filesystem::absolute(model_path).lexically_normal();
            const auto family = std::filesystem::absolute(*selector).lexically_normal();

            // Callers use either a directory (Whisper) or a filename stem (language
            // and vision models). Match real path components first, then accept a
            // sibling whose filename begins with the complete stem at a separator.
            const auto mismatch = std::mismatch(
                family.begin(),
                family.end(),
                model.begin(),
                model.end());
            if (mismatch.first == family.end())
            {
                return true;
            }
            if (family.parent_path() != model.parent_path())
            {
                return false;
            }

            const std::string stem      = family.filename().string();
            const std::string candidate = model.filename().string();
            if (candidate.size() <= stem.size() || candidate.compare(0, stem.size(), stem) != 0)
            {
                return false;
            }
            const char boundary = candidate[stem.size()];
            return boundary == '_' || boundary == '.';
        }

        void ValidateOverrideIndices(
            const std::map<uint8_t, MlaBufferSlice>* overrides,
            std::size_t                              count,
            const char*                              kind)
        {
            if (!overrides)
            {
                return;
            }
            for (const auto& [index, unused] : *overrides)
            {
                (void) unused;
                if (index >= count)
                {
                    throw std::out_of_range(fmt::format(
                        "{} override index {} is outside {} bindings",
                        kind,
                        index,
                        count));
                }
            }
        }

        const MlaBufferSlice& GetEffectiveSlice(
            const std::vector<MlaBufferSlice>&       defaults,
            const std::map<uint8_t, MlaBufferSlice>* overrides,
            std::size_t                              index)
        {
            if (overrides)
            {
                const auto override_it = overrides->find(static_cast<uint8_t>(index));
                if (override_it != overrides->end())
                {
                    return override_it->second;
                }
            }
            return defaults[index];
        }

        MlaBuffer* GetEffectiveBuffer(
            const std::vector<MlaBufferSlice>& defaults,
            const MlaBufferSlice&              slice,
            std::size_t                        index)
        {
            MlaBuffer* buffer = slice.GetBufPtr();
            if (!buffer)
            {
                buffer = defaults[index].GetBufPtr();
            }
            if (!buffer)
            {
                throw std::invalid_argument(fmt::format(
                    "MLA binding {} has no backing buffer",
                    index));
            }
            return buffer;
        }

        void MakeBindings(
            const std::vector<MlaBufferSlice>&                 defaults,
            const std::map<uint8_t, MlaBufferSlice>*           overrides,
            const char*                                        kind,
            std::vector<mla_tensor>&                           bindings,
            std::vector<std::shared_ptr<RuntimeBufferImport>>* imports = nullptr)
        {
            ValidateOverrideIndices(overrides, defaults.size(), kind);
            if (defaults.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::overflow_error(fmt::format("{} binding count exceeds MLA-RT", kind));
            }
            bindings.clear();
            bindings.reserve(defaults.size());
            for (std::size_t i = 0; i < defaults.size(); ++i)
            {
                const auto&    slice  = GetEffectiveSlice(defaults, overrides, i);
                MlaBuffer*     buffer = GetEffectiveBuffer(defaults, slice, i);
                const uint64_t offset = buffer->GetBufAddrOffset(slice.GetBufBegins());
                if (offset >= buffer->GetAllocationSize())
                {
                    throw std::out_of_range(fmt::format(
                        "{} binding {} starts at {} outside its {}-byte dma-buf",
                        kind,
                        i,
                        offset,
                        buffer->GetAllocationSize()));
                }
                // The fd binding describes the accessible carrier extent from this
                // offset. The model's descriptors define which bytes are actually
                // touched; this matters for strided KV-cache slices whose ELF section
                // size is larger than their per-token access span.
                const uint64_t length = buffer->GetAllocationSize() - offset;
                const auto&    lease  = ImportBuffer(buffer);
                bindings.push_back({ lease->Id, 0, offset, length });
                if (imports)
                {
                    imports->push_back(lease);
                }
            }
        }

        mla_model_p GetModelFor(std::size_t index)
        {
            auto&           state = GetRuntimeState();
            std::lock_guard lock(state.ExecutionMutex);
            if (index >= state.Models.size())
            {
                throw std::out_of_range("MLA model registry index is invalid");
            }
            return state.Models[index];
        }

        std::filesystem::path GetPathFor(std::size_t index)
        {
            auto&           state = GetRuntimeState();
            std::lock_guard lock(state.ExecutionMutex);
            if (index >= state.Paths.size())
            {
                throw std::out_of_range("MLA model registry index is invalid");
            }
            return state.Paths[index];
        }

        MlaBufferSlice MaterializeView(
            MlaBuffer*            buffer,
            const MlaBufferSlice& slice)
        {
            if (slice.GetBufShapes())
            {
                auto begins = slice.GetBufBegins().value_or(
                    std::vector<uint32_t>(buffer->GetShape().size(), 0));
                return MlaBufferSlice(buffer, std::move(begins), *slice.GetBufShapes());
            }
            if (slice.GetBufBegins())
            {
                return MlaBufferSlice(buffer, *slice.GetBufBegins());
            }
            return MlaBufferSlice(buffer);
        }

    } // namespace

    // MLA relocations apply to the native model until replaced. Only change them
    // while the model is idle and retain the imports until a later binding takes over.
    void RuntimeProgram::ActivateRelocation(const std::shared_ptr<const RuntimeRelocation>& desired)
    {
        if (ActiveReloc == desired)
        {
            return;
        }
        const auto& binding = desired ? desired : NeutralReloc;
        const int   rc      = mla_update_model_reloc(GetModelFor(Index),
                                              static_cast<int>(binding->Ports.size()),
                                              binding->Ports.data());
        if (rc != 0)
        {
            throw std::runtime_error(fmt::format("MLA-RT relocation failed for {}: rc={}",
                                                 GetPathFor(Index),
                                                 rc));
        }
        ActiveReloc = desired;
        if (desired)
        {
            NeutralReloc = desired->Neutral;
        }
    }

    RuntimeContext& RuntimeContext::GetInstance()
    {
        static RuntimeContext s_Context;
        return s_Context;
    }

    std::shared_ptr<RuntimeProgram> RuntimeContext::Reserve(std::filesystem::path path)
    {
        path = std::filesystem::absolute(path).lexically_normal();
        std::lock_guard execution_lock(ExecutionMutex);
        auto [it, inserted] = PathToIndex.emplace(path, Paths.size());
        const auto index    = it->second;
        if (inserted)
        {
            Paths.push_back(std::move(path));
            Models.push_back(nullptr);
            Programs.emplace_back();
        }
        if (auto existing = Programs[index].lock())
        {
            return existing;
        }
        // A last lease can expire before its destructor obtains execution_mutex.
        // Retire its native handle before publishing a replacement lease.
        if (Models[index])
        {
            mla_free_model(Models[index]);
            Models[index] = nullptr;
        }
        auto program    = std::shared_ptr<RuntimeProgram>(new RuntimeProgram { this, index });
        Programs[index] = program;
        return program;
    }

    RuntimeBufferImport::~RuntimeBufferImport()
    {
        std::lock_guard execution_lock(Context->ExecutionMutex);
        if (!Context->Handle || Context->ConnectionGeneration != ConnectionGeneration)
        {
            return;
        }
        const int rc = mla_release_dmabuf(Context->Handle, Id);
        if (rc != 0)
        {
            Context->FailedBufferReleases.push_back(Id);
            spdlog::error("MLA-RT DMA import release failed: id={}, rc={}", Id, rc);
        }
    }

    RuntimeProgram::~RuntimeProgram()
    {
        std::lock_guard execution_lock(Context->ExecutionMutex);
        // A replacement may have claimed this slot while this destructor waited.
        if (!Context->Programs[Index].expired())
        {
            return;
        }
        Unload();
    }

    void RuntimeProgram::Unload()
    {
        // Pending runs may live on other threads or outlive their original wrapper.
        if (QueuedRuns != 0)
        {
            UnloadRequested = true;
            return;
        }
        if (Context->Models[Index])
        {
            mla_free_model(Context->Models[Index]);
            Context->Models[Index] = nullptr;
        }
        ActiveReloc.reset();
        NeutralReloc.reset();
        UnloadRequested = false;
    }

    void ReleaseMlaBufferImport(const MlaBuffer* buffer) noexcept
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        const auto      found = state.ImportedBuffers.find(buffer->GetAllocationGeneration());
        if (found == state.ImportedBuffers.end())
        {
            return;
        }

        // Queued submissions retain their imports until their final wait completes.
        state.ImportedBuffers.erase(found);
    }

    void ConnectMlaRt(const std::vector<std::string>& args)
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        if (state.Handle)
        {
            return;
        }

        Dl_info info {};
        if (dladdr(reinterpret_cast<void*>(mla_get_handle_argv), &info) && info.dli_fname)
        {
            spdlog::info("Loaded libMLArt.so: {}", info.dli_fname);
        }

        std::vector<std::string> effective_args = args;
        if (effective_args.empty())
        {
            effective_args = {
                "libMLArt.so",
                "--connect",
                "kernel,ma",
                "-t",
                "-b=no",
                "-x",
                "4"
            };
        }
        std::vector<char*> argv;
        argv.reserve(effective_args.size());
        for (auto& value : effective_args)
        {
            argv.push_back(value.data());
        }

        spdlog::info("Connect MLA-RT with args: [{}]", fmt::join(effective_args, ", "));
        try
        {
            // LLiMa is a throughput workload. Keep latency-sensitive vision
            // processes at the platform default priority above it. MLA_CTX_PRIORITY
            // can override this request before the first connection.
            mla_ctx_cfg cfg {};
            cfg.fields     = MLA_CTX_CFG_GROUP_PRIO;
            cfg.group_prio = 10;
            state.Handle   = mla_get_handle_cfg(
                static_cast<int>(argv.size()),
                argv.data(),
                &cfg);
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error(fmt::format("Failed to connect MLA-RT: {}", error.what()));
        }
        if (!state.Handle)
        {
            throw std::runtime_error("Failed to connect MLA-RT");
        }

        mla_ctx_cfg applied_cfg {};
        const int   cfg_rc = mla_get_ctx_cfg(state.Handle, &applied_cfg);
        if (cfg_rc != 0)
        {
            mla_free_handle(state.Handle);
            state.Handle = nullptr;
            throw std::runtime_error(fmt::format(
                "MLA-RT failed to read back context priority: rc={} ({})",
                cfg_rc,
                std::strerror(cfg_rc < 0 ? -cfg_rc : cfg_rc)));
        }
        ++state.ConnectionGeneration;
        spdlog::info("MLA-RT context group priority: {}", applied_cfg.group_prio);
    }

    void DisconnectMlaRt()
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        for (auto& model : state.Models)
        {
            if (model)
            {
                mla_free_model(model);
                model = nullptr;
            }
        }
        s_QueuedRuns.clear();
        s_QueuedRunCount = 0;
        for (const auto& weak : state.Programs)
        {
            if (auto program = weak.lock())
            {
                program->QueuedRuns      = 0;
                program->UnloadRequested = false;
                program->ActiveReloc.reset();
                program->NeutralReloc.reset();
            }
        }
        state.ImportedBuffers.clear();
        for (const auto id : state.FailedBufferReleases)
        {
            const int rc = mla_release_dmabuf(state.Handle, id);
            if (rc != 0)
            {
                spdlog::error("MLA-RT DMA import release retry failed: id={}, rc={}", id, rc);
            }
        }
        state.FailedBufferReleases.clear();
        if (state.Handle)
        {
            mla_free_handle(state.Handle);
            state.Handle = nullptr;
        }
    }

    MlaModelWithBuffer::MlaModelWithBuffer(
        std::filesystem::path       model_path,
        std::vector<MlaBufferSlice> ifms,
        std::vector<MlaBufferSlice> ofms) :
        m_Program(RuntimeContext::GetInstance().Reserve(std::move(model_path))),
        m_Ifms(std::move(ifms)), m_Ofms(std::move(ofms)) {}

    void MlaModelWithBuffer::Load()
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        RequireHandle();
        const auto index = m_Program->Index;
        if (state.Models[index])
        {
            return;
        }
        state.Models[index] = mla_load_model(state.Handle, state.Paths[index].c_str());
        if (!state.Models[index])
        {
            throw std::runtime_error(fmt::format(
                "MLA-RT failed to load model: {}",
                state.Paths[index]));
        }
        spdlog::info("Loaded model: {}", state.Paths[index]);
    }

    void MlaModelWithBuffer::Free()
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        m_Program->Unload();
    }

    void MlaModelWithBuffer::Run(
        std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
        std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        Load();
        RefreshReloc();
        m_Program->ActivateRelocation(m_Relocation);
        LogInputsAndOutputs("ifm", ifm_map_ptr);

        std::vector<mla_tensor> ifms;
        std::vector<mla_tensor> ofms;
        MakeBindings(m_Ifms, ifm_map_ptr, "IFM", ifms);
        MakeBindings(m_Ofms, ofm_map_ptr, "OFM", ofms);
        mla_job_h job = nullptr;
        int       rc  = mla_submit_async(
            GetModelFor(m_Program->Index),
            static_cast<int>(ifms.size()),
            ifms.data(),
            static_cast<int>(ofms.size()),
            ofms.data(),
            &job);
        if (rc != 0)
        {
            throw std::runtime_error(fmt::format(
                "MLA-RT submit failed for {}: rc={} ({})",
                GetPathFor(m_Program->Index),
                rc,
                std::strerror(rc < 0 ? -rc : rc)));
        }
        uint64_t tile_us           = 0;
        uint64_t submit_to_reap_us = 0;
        rc                         = mla_wait(job, &tile_us, &submit_to_reap_us);
        if (rc != 0)
        {
            throw std::runtime_error(fmt::format(
                "MLA-RT wait failed for {}: rc={} ({})",
                GetPathFor(m_Program->Index),
                rc,
                std::strerror(rc < 0 ? -rc : rc)));
        }
        if (s_Profile)
        {
            spdlog::info(
                "MLA-RT run {}: tile={} us, submit-to-reap={} us",
                GetPathFor(m_Program->Index),
                tile_us,
                submit_to_reap_us);
        }
        LogInputsAndOutputs("ofm", ofm_map_ptr);
    }

    void MlaModelWithBuffer::AddToQueue(
        std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
        std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        if (!s_EnableQueue)
        {
            Run(ifm_map_ptr, ofm_map_ptr);
            return;
        }
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        Load();
        RefreshReloc();
        const std::size_t slot = s_QueuedRunCount;
        if (slot == s_QueuedRuns.size())
        {
            s_QueuedRuns.emplace_back();
        }
        auto& queued = s_QueuedRuns[slot];
        try
        {
            MakeBindings(m_Ifms, ifm_map_ptr, "IFM", queued.Ifms, &queued.Imports);
            MakeBindings(m_Ofms, ofm_map_ptr, "OFM", queued.Ofms, &queued.Imports);
        }
        catch (...)
        {
            queued.Imports.clear();
            throw;
        }
        queued.Program              = m_Program;
        queued.Relocation           = m_Relocation;
        queued.ConnectionGeneration = state.ConnectionGeneration;
        ++m_Program->QueuedRuns;
        ++s_QueuedRunCount;
    }

    void MlaModelWithBuffer::DiscardQueue()
    {
        s_QueuedRuns.clear();
        s_QueuedRunCount = 0;
    }

    void MlaModelWithBuffer::RunQueue()
    {
        if (!s_EnableQueue || s_QueuedRunCount == 0)
        {
            return;
        }
        auto&             state = GetRuntimeState();
        std::lock_guard   execution_lock(state.ExecutionMutex);
        const std::size_t run_count                                     = s_QueuedRunCount;
        s_QueuedRunCount                                                = 0;
        const auto                                    queue_start       = std::chrono::steady_clock::now();
        uint64_t                                      total_tile_us     = 0;
        constexpr std::size_t                         queue_ahead_depth = 256;
        std::deque<std::pair<mla_job_h, std::size_t>> inflight;
        std::size_t                                   next = 0;
        std::string                                   first_error;

        // Submit the complete model sequence before reaping, matching MLA-RT's
        // legacy pipelined multi-model behavior while retaining one kernel
        // scheduling boundary per model. The public async pool is capped at 256;
        // longer queues advance as completed slots become available.
        while (next < run_count || !inflight.empty())
        {
            while (first_error.empty() && next < run_count && inflight.size() < queue_ahead_depth)
            {
                const auto& queued = s_QueuedRuns[next];
                if (queued.ConnectionGeneration != state.ConnectionGeneration)
                {
                    first_error = "Queued MLA run belongs to a closed connection";
                    break;
                }
                mla_model_p model = GetModelFor(queued.Program->Index);
                if (!model)
                {
                    first_error = fmt::format(
                        "MLA model was released before queued execution: {}",
                        GetPathFor(queued.Program->Index));
                    break;
                }
                if (queued.Program->ActiveReloc != queued.Relocation)
                {
                    // The driver rejects relocation changes on a model with pending
                    // jobs. Finish this batch before starting the next adapter.
                    if (std::ranges::any_of(inflight, [&](const auto& job) {
                            return job.second == queued.Program->Index;
                        }))
                    {
                        break;
                    }
                    try
                    {
                        queued.Program->ActivateRelocation(queued.Relocation);
                    }
                    catch (const std::exception& error)
                    {
                        first_error = error.what();
                        break;
                    }
                }
                mla_job_h job = nullptr;
                int       rc  = mla_submit_async(
                    model,
                    static_cast<int>(queued.Ifms.size()),
                    queued.Ifms.data(),
                    static_cast<int>(queued.Ofms.size()),
                    queued.Ofms.data(),
                    &job);
                if (rc != 0)
                {
                    first_error = fmt::format(
                        "MLA-RT queued submit failed for {}: rc={} ({})",
                        GetPathFor(queued.Program->Index),
                        rc,
                        std::strerror(rc < 0 ? -rc : rc));
                    break;
                }
                inflight.emplace_back(job, queued.Program->Index);
                ++next;
            }

            if (inflight.empty())
            {
                break;
            }
            const auto [job, model_index] = inflight.front();
            inflight.pop_front();
            uint64_t  tile_us = 0;
            const int rc      = mla_wait(job, &tile_us, nullptr);
            if (rc != 0 && first_error.empty())
            {
                first_error = fmt::format(
                    "MLA-RT queued wait failed for {}: rc={} ({})",
                    GetPathFor(model_index),
                    rc,
                    std::strerror(rc < 0 ? -rc : rc));
            }
            total_tile_us += tile_us;
        }
        // Every submitted job has been reaped; retain vector capacity, release ownership.
        for (size_t i = 0; i < run_count; ++i)
        {
            s_QueuedRuns[i].ReleaseLocked();
        }
        if (!first_error.empty())
        {
            throw std::runtime_error(first_error);
        }
        if (s_Profile)
        {
            const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - queue_start)
                                     .count();
            spdlog::info(
                "MLA-RT queue: {} jobs, total tile={} us, wall={} us",
                run_count,
                total_tile_us,
                wall_us);
        }
    }

    std::shared_ptr<const RuntimeRelocation> MlaModelWithBuffer::PrepareReloc(
        const std::map<std::string, MlaBuffer*>& buffers,
        bool                                     complete_sections)
    {
        if (buffers.empty())
        {
            return {};
        }
        Load();
        const auto lengths = mla_get_ifm_ofm_len_vector(GetModelFor(m_Program->Index)).reloc_len_array;
        if (lengths.size() != buffers.size())
        {
            throw std::invalid_argument(fmt::format("Relocation count for {} is {}, model expects {}",
                                                    GetPathFor(m_Program->Index),
                                                    buffers.size(),
                                                    lengths.size()));
        }
        auto binding  = std::make_shared<RuntimeRelocation>();
        auto neutral  = m_Program->NeutralReloc ? nullptr : std::make_shared<RuntimeRelocation>();
        auto add_port = [&](RuntimeRelocation& reloc, MlaBuffer& buffer, size_t size) {
            const auto& lease = ImportBuffer(&buffer);
            reloc.Ports.push_back({ lease->Id, 0, buffer.GetBufAddrOffset(), size });
            reloc.Imports.push_back(lease);
        };
        for (const auto& [name, buffer] : buffers)
        {
            const auto size = lengths[binding->Ports.size()];
            if (!buffer || size <= 0 || buffer->GetAllocationSize() < static_cast<size_t>(size))
            {
                throw std::invalid_argument(fmt::format("Relocation {} for {} needs {} bytes",
                                                        name,
                                                        GetPathFor(m_Program->Index),
                                                        size));
            }
            if (complete_sections && buffer->GetNumElems() * buffer->GetElemSize() != static_cast<size_t>(size))
            {
                throw std::invalid_argument(fmt::format("LoRA tensor {} must contain exactly {} bytes for {}",
                                                        name,
                                                        size,
                                                        GetPathFor(m_Program->Index)));
            }
            add_port(*binding, *buffer, size);
            if (neutral)
            {
                MlaBuffer zero(name + "_neutral", { static_cast<size_t>(size) }, "int8", false);
                zero.Allocate();
                zero.Clear();
                add_port(*neutral, zero, size);
            }
        }
        binding->Neutral = neutral ? std::move(neutral) : m_Program->NeutralReloc;
        return binding;
    }

    void MlaModelWithBuffer::RefreshReloc()
    {
        if (m_Relocation && m_Relocation->Imports.front()->ConnectionGeneration != GetRuntimeState().ConnectionGeneration)
        {
            m_Relocation = PrepareReloc(m_RelocBuffers);
        }
    }

    void MlaModelWithBuffer::UpdateReloc(const std::map<std::string, MlaBuffer*>& buffers)
    {
        if (buffers.empty())
        {
            return;
        }
        std::lock_guard lock(GetRuntimeState().ExecutionMutex);
        auto            desired = buffers;
        auto            binding = PrepareReloc(desired);
        m_Program->ActivateRelocation(binding);
        m_RelocBuffers.swap(desired);
        m_Relocation = std::move(binding);
    }

    void MlaModelWithBuffer::ResetReloc()
    {
        std::lock_guard lock(GetRuntimeState().ExecutionMutex);
        m_Program->ActivateRelocation(nullptr);
        m_RelocBuffers.clear();
        m_Relocation.reset();
    }

    void MlaModelWithBuffer::LoadAllModels(const std::optional<std::filesystem::path>& relative_dir)
    {
        LoadAllModels(relative_dir, nullptr);
    }

    void MlaModelWithBuffer::LoadAllModels(
        const std::optional<std::filesystem::path>& relative_dir,
        FileProvider*                               files)
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        RequireHandle();

        // Deferred assets require serial fetch -> load -> evict, not batch loading.
        const bool must_pull = files != nullptr && files->PullsFiles();
        if (!s_DisableParallelLoad && !must_pull)
        {
            std::map<std::filesystem::path, uint16_t> batch_paths;
            for (const auto& [path, index] : state.PathToIndex)
            {
                if (!state.Models[index] && !state.Programs[index].expired()
                    && PathMatchesFamily(path, relative_dir))
                {
                    if (batch_paths.size() > std::numeric_limits<uint16_t>::max())
                    {
                        throw std::overflow_error("MLA model batch exceeds MLA-RT index range");
                    }
                    batch_paths.emplace(path, static_cast<uint16_t>(batch_paths.size()));
                }
            }
            if (!batch_paths.empty())
            {
                std::vector<mla_model_p> batch_models(batch_paths.size(), nullptr);
                mla_load_model_multi(state.Handle, batch_paths, batch_models, std::nullopt);
                // Retain every successful handle before reporting a partial batch failure.
                // Program leases then release all partial results during constructor unwinding.
                for (const auto& [path, batch_index] : batch_paths)
                {
                    state.Models[state.PathToIndex.at(path)] = batch_models[batch_index];
                }
                for (const auto& [path, batch_index] : batch_paths)
                {
                    auto model = batch_models[batch_index];
                    if (!model)
                    {
                        throw std::runtime_error(fmt::format(
                            "MLA-RT bulk load failed for model: {}",
                            path));
                    }
                    spdlog::info("Loaded model: {}", path);
                }
            }
            return;
        }

        for (const auto& [path, index] : state.PathToIndex)
        {
            if (state.Models[index] || state.Programs[index].expired()
                || !PathMatchesFamily(path, relative_dir))
            {
                continue;
            }
            if (files)
            {
                files->Fetch(path); // pull over PCIe (no-op on disk)
            }
            state.Models[index] = mla_load_model(state.Handle, path.c_str());
            if (!state.Models[index])
            {
                // Leave the fetched file in place for debugging on failure.
                throw std::runtime_error(fmt::format("MLA-RT failed to load model: {}", path));
            }
            if (files)
            {
                files->Evict(path); // delete disk copy (no-op on disk)
            }
            spdlog::info("Loaded model: {}", path);
        }
    }

    void MlaModelWithBuffer::FreeAllModels(
        const std::optional<std::filesystem::path>& relative_dir)
    {
        auto&           state = GetRuntimeState();
        std::lock_guard execution_lock(state.ExecutionMutex);
        for (std::size_t i = 0; i < state.Models.size(); ++i)
        {
            if (!state.Models[i] || !PathMatchesFamily(state.Paths[i], relative_dir))
            {
                continue;
            }
            if (auto program = state.Programs[i].lock())
            {
                program->Unload();
            }
            else
            {
                // The final lease's destructor may still be waiting on this mutex.
                mla_free_model(state.Models[i]);
                state.Models[i] = nullptr;
            }
        }
    }

    void MlaModelWithBuffer::RecordCacheBindings(
        std::map<std::string, std::vector<MlaBuffer**>>& bindings)
    {
        for (auto* slices : { &m_Ifms, &m_Ofms })
        {
            for (auto& slice : *slices)
            {
                if (!slice.m_BufPtr)
                {
                    continue;
                }
                const auto binding = bindings.find(slice.m_BufPtr->GetName());
                if (binding != bindings.end())
                {
                    binding->second.push_back(&slice.m_BufPtr);
                }
            }
        }
    }

    void MlaModelWithBuffer::BindIfm(
        uint8_t                         index,
        MlaBuffer*                      buffer,
        std::initializer_list<uint32_t> begins)
    {
        m_Ifms.at(index).Bind(buffer, begins);
    }

    void MlaModelWithBuffer::BindOfm(
        uint8_t                         index,
        MlaBuffer*                      buffer,
        std::initializer_list<uint32_t> begins)
    {
        m_Ofms.at(index).Bind(buffer, begins);
    }

    void MlaModelWithBuffer::LogInputsAndOutputs(
        const std::string&                 name,
        std::map<uint8_t, MlaBufferSlice>* fm_map_ptr)
    {
        if (!s_PrintInouts && !s_SaveInouts)
        {
            return;
        }
        auto& defaults = name == "ifm" ? m_Ifms : m_Ofms;
        ValidateOverrideIndices(fm_map_ptr, defaults.size(), name.c_str());
        for (std::size_t i = 0; i < defaults.size(); ++i)
        {
            const auto& slice  = GetEffectiveSlice(defaults, fm_map_ptr, i);
            MlaBuffer*  buffer = GetEffectiveBuffer(defaults, slice, i);
            const auto  view   = MaterializeView(buffer, slice);

            if (s_PrintInouts)
            {
                std::ostringstream output;
                output << GetPathFor(m_Program->Index) << '\n'
                       << name << i << ' ' << view;
                spdlog::info("{}", output.str());
            }
            if (s_SaveInouts)
            {
                const auto directory = std::filesystem::path(s_SaveInoutDir)
                                       / GetPathFor(m_Program->Index).stem() / fmt::format("{}{}", name, i);
                std::filesystem::create_directories(directory);
                const auto file = directory / fmt::format("{}.bin", CountRegularFiles(directory));
                view.WriteToFile(file);
            }
        }
    }

} // namespace simaai::llima
