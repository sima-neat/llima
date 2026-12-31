#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "mla/MlaModelInstances.hpp"
#include "mla/MlaModelStreaming.hpp"
#include "mla/RelocationLayout.hpp"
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
                if (!program) { return; }
                std::lock_guard lock(program->context->execution_mutex);
                release_locked();
            }

            void release_locked()
            {
                auto& context = *program->context;
                if (context.lease && connection_generation == context.connection_generation)
                {
                    --program->queued_runs;
                    if (program->queued_runs == 0 && program->unload_requested) { program->unload(); }
                }
                relocation.reset();
                imports.clear();
                program.reset();
            }

            std::shared_ptr<RuntimeProgram> program;
            std::shared_ptr<const RuntimeRelocation> relocation;
            uint64_t connection_generation = 0;
            std::vector<std::shared_ptr<RuntimeBufferImport>> imports;
            std::vector<runner::DirectMlaExtent> ifms;
            std::vector<runner::DirectMlaExtent> ofms;
        };

        using RunnerError = ::simaai::neat::internal::dmabuf::Error;

        RuntimeContext& get_runtime_state()
        {
            return RuntimeContext::get_instance();
        }

        thread_local std::vector<QueuedRun> s_queued_runs;
        thread_local std::size_t s_queued_run_count = 0;

        // Streamed MoE: reaps the jobs MlaModelStreamingAccess left in flight (defined below).
        bool has_inflight();
        void drain_inflight(RuntimeContext& state) noexcept;

        std::string describe(const RunnerError& error)
        {
            return fmt::format("{} (errno {})", error.message(), error.code);
        }

        const char* connection_error(const RuntimeContext& state)
        {
            if (!state.lease) { return "MLA-RT is not connected; call connect() first"; }
            if (state.retirement_unknown)
            {
                return "An MLA job's retirement is unknown; "
                       "the MLA connection is unusable until the process restarts";
            }
            return nullptr;
        }

        void require_connection()
        {
            if (const char* error = connection_error(get_runtime_state())) { throw std::runtime_error(error); }
        }

        void provision(runner::DirectMlaJob& job, std::size_t ports)
        {
            RunnerError error;
            if (!job.prepareMemoryAccessV1(ports, &error))
            {
                throw std::runtime_error(fmt::format("MLA job provisioning failed: {}", describe(error)));
            }
        }

        // Raises every idle lane's device-reservation capacity to the model's port count;
        // a job also reserves each allocation bound to the model's relocations.
        void provision_ring(RuntimeContext& state, const runner::DirectMlaModel& model)
        {
            const auto ports = model.ifmLengths().size() + model.ofmLengths().size() + model.relocLengths().size();
            if (ports <= state.ring_ports) { return; }
            for (auto& slot : state.ring)
            {
                if (!slot.released) { provision(slot.job, ports); }
            }
            state.ring_ports = ports;
        }

        // Waiting on, resetting or destroying a job whose retirement is unknown blocks
        // forever, so such a job is never released.
        void abandon(RuntimeContext& state, RuntimeSlot& slot) noexcept
        {
            state.retirement_unknown = true;
            static_cast<void>(new (std::nothrow) runner::DirectMlaJob(std::move(slot.job)));
            slot.released = true;
        }

        // An idle lane and its last binding keep the buffers and models it used alive.
        void release_slot(RuntimeContext& state, RuntimeSlot& slot) noexcept
        {
            slot.binding.reset();
            slot.imports.clear();
            if (slot.released) { return; }
            if (slot.job.retirementUnknown()) { abandon(state, slot); }
            else
            {
                runner::DirectMlaJob released(std::move(slot.job));
                slot.released = true;
            }
        }

        void release_ring(RuntimeContext& state) noexcept
        {
            drain_inflight(state);
            for (auto& slot : state.ring) { release_slot(state, slot); }
        }

        // Readies a lane and records the imports it is about to bind, including the program's
        // relocation, so that freeing a buffer releases only the lanes that used it.
        void ready_slot(RuntimeContext& state,
                        RuntimeSlot& slot,
                        const RuntimeProgram& program,
                        const std::vector<runner::DirectMlaExtent>& ifms,
                        const std::vector<runner::DirectMlaExtent>& ofms)
        {
            if (slot.released)
            {
                slot.job = runner::DirectMlaJob(runner::DirectMlaCollection::Caller);
                if (state.ring_ports) { provision(slot.job, state.ring_ports); }
                slot.released = false;
            }
            auto record = [&](const runner::DirectMlaImport* import) {
                if (std::ranges::find(slot.imports, import) == slot.imports.end()) { slot.imports.push_back(import); }
            };
            for (const auto* extents : { &ifms, &ofms })
            {
                for (const auto& extent : *extents) { record(extent.buffer); }
            }
            // Unloading a program releases every lane, so its zero binding needs no record.
            if (program.active_reloc)
            {
                for (const auto& lease : program.active_reloc->imports) { record(&lease->import); }
            }
        }

        bool prepare_and_submit(runner::DirectMlaModel& model,
                                RuntimeSlot& slot,
                                const std::vector<runner::DirectMlaExtent>& ifms,
                                const std::vector<runner::DirectMlaExtent>& ofms,
                                RunnerError& error)
        {
            return model.prepareExtents(ifms, ofms, &slot.binding, &error)
                   && model.submit(slot.binding, &slot.job, RuntimeContext::RunnerJobTimeoutMs, &error);
        }

        void free_model(RuntimeContext& state, std::size_t index) noexcept
        {
            if (!state.models[index]) { return; }
            release_ring(state);
            state.models[index].reset();
        }

        std::optional<runner::DirectMlaSubmitResult> reap(RuntimeContext& state, RuntimeSlot& slot, RunnerError& error)
        {
            if (!slot.job.retirementUnknown())
            {
                auto result = slot.job.wait(&error);
                if (result || !slot.job.retirementUnknown()) { return result; }
            }
            error = { slot.job.retirementError(), "MLA job retirement is unknown" };
            abandon(state, slot);
            return std::nullopt;
        }

        const std::shared_ptr<RuntimeBufferImport>& import_buffer(MlaBuffer* buffer)
        {
            auto& state               = get_runtime_state();
            const uint64_t generation = buffer->get_allocation_generation();
            if (generation == 0) { throw std::logic_error("cannot import an unallocated MLA buffer"); }

            const auto found = state.imported_buffers.find(generation);
            if (found != state.imported_buffers.end()) { return found->second; }

            require_connection();
            RunnerError error;
            auto import = runner::DirectMlaImport::create(buffer->get_dmabuf_fd(), &error);
            if (!import)
            {
                throw std::runtime_error(fmt::format("MLA-RT failed to import DMA-BUF: {}", describe(error)));
            }
            return state.imported_buffers
                .emplace(generation, std::shared_ptr<RuntimeBufferImport>(
                                         new RuntimeBufferImport { std::move(*import), state.connection_generation }))
                .first->second;
        }

        size_t get_largest_relocation(std::span<const int> lengths)
        {
            const auto largest = std::ranges::max_element(lengths);
            return largest == lengths.end() || *largest <= 0 ? 0 : static_cast<size_t>(*largest);
        }

        // Every zero relocation port of every program reads offset 0 of one zeroed allocation sized for the
        // largest loaded section; Runner's import keeps it after the buffer closes, and nothing writes it.
        std::shared_ptr<const RuntimeRelocation> make_zero_relocation(std::span<const int> lengths)
        {
            auto& state = get_runtime_state();
            auto zero   = state.zero_import.lock();
            if (!zero || zero->connection_generation != state.connection_generation
                || state.zero_bytes < get_largest_relocation(lengths))
            {
                size_t bytes = get_largest_relocation(lengths);
                for (const auto& model : state.models)
                {
                    if (model) { bytes = std::max(bytes, get_largest_relocation(model->relocLengths())); }
                }
                MlaBuffer buffer("zero_relocation", { bytes }, "int8", false);
                buffer.allocate();
                buffer.clear();
                zero              = import_buffer(&buffer);
                state.zero_import = zero;
                state.zero_bytes  = bytes;
            }
            auto relocation = std::make_shared<RuntimeRelocation>();
            relocation->ports.assign(lengths.size(), runner::DirectMlaExtent { &zero->import, 0 });
            relocation->imports.push_back(std::move(zero));
            return relocation;
        }

        bool path_matches_family(const std::filesystem::path& model_path,
                                 const std::optional<std::filesystem::path>& selector)
        {
            if (!selector) { return true; }
            const auto model  = std::filesystem::absolute(model_path).lexically_normal();
            const auto family = std::filesystem::absolute(*selector).lexically_normal();

            // Callers use either a directory (Whisper) or a filename stem (language
            // and vision models). Match real path components first, then accept a
            // sibling whose filename begins with the complete stem at a separator.
            const auto mismatch = std::mismatch(family.begin(), family.end(), model.begin(), model.end());
            if (mismatch.first == family.end()) { return true; }
            if (family.parent_path() != model.parent_path()) { return false; }

            const std::string stem      = family.filename().string();
            const std::string candidate = model.filename().string();
            if (candidate.size() <= stem.size() || candidate.compare(0, stem.size(), stem) != 0) { return false; }
            const char boundary = candidate[stem.size()];
            return boundary == '_' || boundary == '.';
        }

        void validate_override_indices(const std::map<uint8_t, MlaBufferSlice>* overrides,
                                       std::size_t count,
                                       const char* kind)
        {
            if (!overrides) { return; }
            for (const auto& [index, unused] : *overrides)
            {
                (void) unused;
                if (index >= count)
                {
                    throw std::out_of_range(
                        fmt::format("{} override index {} is outside {} bindings", kind, index, count));
                }
            }
        }

        const MlaBufferSlice& get_effective_slice(const std::vector<MlaBufferSlice>& defaults,
                                                  const std::map<uint8_t, MlaBufferSlice>* overrides,
                                                  std::size_t index)
        {
            if (overrides)
            {
                const auto override_it = overrides->find(static_cast<uint8_t>(index));
                if (override_it != overrides->end()) { return override_it->second; }
            }
            return defaults[index];
        }

        MlaBuffer* get_effective_buffer(const std::vector<MlaBufferSlice>& defaults,
                                        const MlaBufferSlice& slice,
                                        std::size_t index)
        {
            MlaBuffer* buffer = slice.get_buf_ptr();
            if (!buffer) { buffer = defaults[index].get_buf_ptr(); }
            if (!buffer) { throw std::invalid_argument(fmt::format("MLA binding {} has no backing buffer", index)); }
            return buffer;
        }

        void make_bindings(const std::vector<MlaBufferSlice>& defaults,
                           const std::map<uint8_t, MlaBufferSlice>* overrides,
                           const char* kind,
                           std::vector<runner::DirectMlaExtent>& bindings,
                           std::vector<std::shared_ptr<RuntimeBufferImport>>* imports = nullptr)
        {
            validate_override_indices(overrides, defaults.size(), kind);
            if (defaults.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            {
                throw std::overflow_error(fmt::format("{} binding count exceeds MLA-RT", kind));
            }
            bindings.clear();
            bindings.reserve(defaults.size());
            for (std::size_t i = 0; i < defaults.size(); ++i)
            {
                const auto& slice     = get_effective_slice(defaults, overrides, i);
                MlaBuffer* buffer     = get_effective_buffer(defaults, slice, i);
                const uint64_t offset = buffer->get_buf_addr_offset(slice.get_buf_begins());
                if (offset >= buffer->get_allocation_size())
                {
                    throw std::out_of_range(fmt::format("{} binding {} starts at {} outside its {}-byte dma-buf", kind,
                                                        i, offset, buffer->get_allocation_size()));
                }
                // The extent runs to the allocation end: the model's descriptors decide which
                // bytes are touched, as strided KV-cache slices need.
                const auto& lease = import_buffer(buffer);
                bindings.push_back({ &lease->import, offset });
                if (imports) { imports->push_back(lease); }
            }
        }

        runner::DirectMlaModel* get_model_for(std::size_t index)
        {
            auto& state = get_runtime_state();
            std::lock_guard lock(state.execution_mutex);
            if (index >= state.models.size()) { throw std::out_of_range("MLA model registry index is invalid"); }
            return state.models[index].get();
        }

        std::filesystem::path get_path_for(std::size_t index)
        {
            auto& state = get_runtime_state();
            std::lock_guard lock(state.execution_mutex);
            if (index >= state.paths.size()) { throw std::out_of_range("MLA model registry index is invalid"); }
            return state.paths[index];
        }

        MlaBufferSlice materialize_view(MlaBuffer* buffer, const MlaBufferSlice& slice)
        {
            if (slice.get_buf_shapes())
            {
                auto begins = slice.get_buf_begins().value_or(std::vector<uint32_t>(buffer->get_shape().size(), 0));
                return MlaBufferSlice(buffer, std::move(begins), *slice.get_buf_shapes());
            }
            if (slice.get_buf_begins()) { return MlaBufferSlice(buffer, *slice.get_buf_begins()); }
            return MlaBufferSlice(buffer);
        }

        // ---- Streamed MoE (MlaModelStreamingAccess): jobs left in flight across calls. Other models
        // never leave jobs in flight, so none of this runs for them.

        MlaHostCounters s_counters;
        // Host times are measured only when streamed-MoE stats ask for them.
        bool s_host_timing = false;

        std::chrono::steady_clock::time_point timing_start()
        {
            return s_host_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
        }

        uint64_t get_ns_since(std::chrono::steady_clock::time_point start)
        {
            if (!s_host_timing) { return 0; }
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        }

        // Jobs submitted and not yet reaped, oldest first, with the lane each uses.
        struct InflightRun
        {
            QueuedRun run;
            std::size_t lane = 0;
        };
        std::deque<InflightRun> s_inflight;
        // Idle lanes, the most recently freed last: a few jobs stay in flight, and taking the warm
        // lane instead of the next of 256 in ring order keeps its job and binding state in the caches.
        std::vector<std::size_t> s_free_lanes;

        bool has_inflight()
        {
            return !s_inflight.empty();
        }

        std::size_t take_lane(const RuntimeContext& state)
        {
            if (s_free_lanes.size() + s_inflight.size() != state.ring.size())
            {
                // The ring was (re)built: every lane without a job in flight is idle.
                std::vector<bool> busy(state.ring.size(), false);
                for (const auto& inflight : s_inflight) { busy[inflight.lane] = true; }
                s_free_lanes.clear();
                for (std::size_t lane = state.ring.size(); lane-- > 0;)
                {
                    if (!busy[lane]) { s_free_lanes.push_back(lane); }
                }
            }
            return s_free_lanes.back();
        }

        // Prepares and submits one job, timing it for the stats.
        bool submit_timed(runner::DirectMlaModel& model,
                          RuntimeSlot& slot,
                          const std::vector<runner::DirectMlaExtent>& ifms,
                          const std::vector<runner::DirectMlaExtent>& ofms,
                          RunnerError& error)
        {
            const bool idle     = s_inflight.empty();
            auto start          = timing_start();
            const bool prepared = model.prepareExtents(ifms, ofms, &slot.binding, &error);
            s_counters.extents_ns += get_ns_since(start);
            if (!prepared) { return false; }
            start                = timing_start();
            const bool submitted = model.submit(slot.binding, &slot.job, RuntimeContext::RunnerJobTimeoutMs, &error);
            const uint64_t ns    = get_ns_since(start);
            s_counters.runner_ns += ns;
            if (idle)
            {
                ++s_counters.idle_jobs;
                s_counters.idle_runner_ns += ns;
            }
            if (submitted) { ++s_counters.jobs; }
            return submitted;
        }

        // Reaps the oldest in-flight job and releases its run. Returns its device time.
        uint64_t reap_oldest(RuntimeContext& state, std::string& first_error)
        {
            const auto reap_start = timing_start();
            auto inflight         = std::move(s_inflight.front());
            s_inflight.pop_front();
            auto& slot = state.ring[inflight.lane];
            RunnerError error;
            uint64_t tile_us      = 0;
            const auto wait_start = timing_start();
            const auto result     = reap(state, slot, error);
            s_counters.wait_ns += get_ns_since(wait_start);
            if (result) { tile_us = result->deviceLatencyUs; }
            else if (first_error.empty())
            {
                first_error =
                    fmt::format("MLA-RT queued wait failed for {}: {}", state.paths[slot.model_index], describe(error));
            }
            if (s_free_lanes.size() + s_inflight.size() + 1 == state.ring.size())
            {
                s_free_lanes.push_back(inflight.lane);
            }
            inflight.run.release_locked();
            s_counters.tile_us += tile_us;
            s_counters.reap_ns += get_ns_since(reap_start);
            return tile_us;
        }

        void drain_inflight(RuntimeContext& state) noexcept
        {
            std::string ignored;
            while (!s_inflight.empty())
            {
                try
                {
                    reap_oldest(state, ignored);
                }
                catch (...)
                {
                    // Reaping releases runs; their destructors do not throw.
                }
            }
            if (!ignored.empty()) { spdlog::warn("{}", ignored); }
        }

        // Submits the calling thread's queued runs, keeping at most `outstanding` jobs in flight
        // (reaping the oldest to make room). Returns the device time of the jobs reaped meanwhile.
        uint64_t submit_queued(RuntimeContext& state, std::size_t outstanding, std::string& first_error)
        {
            const auto submit_start     = timing_start();
            const uint64_t reap_before  = s_counters.reap_ns;
            const std::size_t run_count = s_queued_run_count;
            s_queued_run_count          = 0;
            const std::size_t depth     = state.ring.size();
            outstanding                 = std::clamp<std::size_t>(outstanding, 1, depth);
            uint64_t tile_us            = 0;
            if (const char* message = connection_error(state)) { first_error = message; }
            std::size_t next = 0;
            RunnerError error;
            while (first_error.empty() && next < run_count)
            {
                auto& queued = s_queued_runs[next];
                if (s_inflight.size() >= outstanding)
                {
                    tile_us += reap_oldest(state, first_error);
                    continue;
                }
                if (queued.connection_generation != state.connection_generation)
                {
                    first_error = "Queued MLA run belongs to a closed connection";
                    break;
                }
                auto* model = state.models[queued.program->index].get();
                if (!model)
                {
                    first_error = fmt::format("MLA model was released before queued execution: {}",
                                              state.paths[queued.program->index]);
                    break;
                }
                if (queued.program->relocation_unknown || queued.program->active_reloc != queued.relocation)
                {
                    // The driver rejects relocation changes on a model with pending jobs. Finish
                    // its jobs before starting the next adapter.
                    const bool busy = std::ranges::any_of(s_inflight, [&](const InflightRun& inflight) {
                        return inflight.run.program->index == queued.program->index;
                    });
                    if (busy)
                    {
                        tile_us += reap_oldest(state, first_error);
                        continue;
                    }
                    try
                    {
                        queued.program->activate_relocation(queued.relocation);
                    }
                    catch (const std::exception& failure)
                    {
                        first_error = failure.what();
                        break;
                    }
                }
                const std::size_t lane = take_lane(state);
                auto& slot             = state.ring[lane];
                try
                {
                    ready_slot(state, slot, *queued.program, queued.ifms, queued.ofms);
                }
                catch (const std::exception& failure)
                {
                    first_error = failure.what();
                    break;
                }
                if (!submit_timed(*model, slot, queued.ifms, queued.ofms, error))
                {
                    // Another workload holds the shared job capacity: reap one of ours and retry.
                    if (error.code == runner::kDirectMlaCapacityRejected && !s_inflight.empty())
                    {
                        tile_us += reap_oldest(state, first_error);
                        continue;
                    }
                    first_error = fmt::format("MLA-RT queued submit failed for {}: {}",
                                              state.paths[queued.program->index], describe(error));
                    break;
                }
                slot.model_index = queued.program->index;
                s_free_lanes.pop_back();
                s_inflight.push_back({ std::move(queued), lane });
                ++next;
            }
            // Runs that were not submitted release their ownership now.
            for (std::size_t i = next; i < run_count; ++i)
            {
                if (s_queued_runs[i].program) { s_queued_runs[i].release_locked(); }
            }
            s_counters.submit_ns += get_ns_since(submit_start) - (s_counters.reap_ns - reap_before);
            return tile_us;
        }

        // Directory for the instance links of one ELF: beside it when writable, else a per-user cache.
        std::filesystem::path get_instance_link_dir(const std::filesystem::path& elf)
        {
            const auto beside = elf.parent_path() / ".llima_instances";
            std::error_code error;
            std::filesystem::create_directories(beside, error);
            if (!error && ::access(beside.c_str(), W_OK) == 0) { return beside; }
            const char* cache = std::getenv("XDG_CACHE_HOME");
            const char* home  = std::getenv("HOME");
            const std::filesystem::path root =
                cache && *cache ? std::filesystem::path(cache) :
                                  (home && *home ? std::filesystem::path(home) / ".cache" : std::filesystem::path());
            if (root.empty()) { throw std::runtime_error("No writable directory for MLA model instance links"); }
            const auto dir = root / "llima" / "instances"
                             / fmt::format("{:016x}", std::hash<std::string> {}(elf.parent_path().string()));
            std::filesystem::create_directories(dir);
            return dir;
        }

        // Symlink i of elf in dir, created or repaired as needed (reused across runs).
        std::string ensure_instance_link(const std::filesystem::path& dir, const std::filesystem::path& elf, size_t i)
        {
            const auto link = dir / fmt::format("{}.{}{}", elf.stem().string(), i, elf.extension().string());
            std::error_code error;
            if (std::filesystem::is_symlink(link, error) && std::filesystem::read_symlink(link, error) == elf)
            {
                return link.string();
            }
            std::filesystem::remove(link, error);
            std::filesystem::create_symlink(elf, link, error);
            // Another process starting the same package can create the link first.
            if (error && !(std::filesystem::is_symlink(link) && std::filesystem::read_symlink(link) == elf))
            {
                throw std::filesystem::filesystem_error("Cannot create the model instance link", elf, link, error);
            }
            return link.string();
        }

        // Extra instances of one ELF (expert template instances, hundreds per package). Runner
        // rejects a repeated path in a batch, and single loads are slow, so the instances load in
        // parallel batches of distinct symlinks to the ELF. A batch MLA-RT rejects falls back to
        // single loads of its instances.
        void load_instances(RuntimeContext& state, const std::vector<std::size_t>& indices)
        {
            constexpr std::size_t batch_size = 256;
            RunnerError error;
            bool batched = true;
            std::map<std::filesystem::path, std::filesystem::path> link_dirs;
            std::map<std::filesystem::path, size_t> next_link;
            std::vector<std::string> link_paths;
            link_paths.reserve(indices.size());
            for (const std::size_t index : indices)
            {
                const auto& elf      = state.paths[index];
                auto [dir, inserted] = link_dirs.try_emplace(elf);
                if (inserted) { dir->second = get_instance_link_dir(elf); }
                link_paths.push_back(ensure_instance_link(dir->second, elf, next_link[elf]++));
            }
            for (std::size_t at = 0; at < indices.size(); at += batch_size)
            {
                const size_t count = std::min(batch_size, indices.size() - at);
                const auto chunk   = std::span(indices).subspan(at, count);
                std::vector<std::unique_ptr<runner::DirectMlaModel>> models;
                if (batched)
                {
                    models = runner::DirectMlaModel::loadBatch(std::span(link_paths).subspan(at, count), &error);
                    if (models.size() != count)
                    {
                        spdlog::warn("MLA-RT batch load of {} model instances failed ({}); loading them one at a time",
                                     count, describe(error));
                        batched = false;
                        models.clear();
                    }
                }
                if (!batched)
                {
                    for (std::size_t i = 0; i < count; ++i)
                    {
                        const auto& link = link_paths[at + i];
                        auto model       = runner::DirectMlaModel::load(link, &error);
                        if (!model)
                        {
                            throw std::runtime_error(
                                fmt::format("MLA-RT failed to load model: {}: {}", link, describe(error)));
                        }
                        models.push_back(std::move(model));
                    }
                }
                for (std::size_t i = 0; i < count; ++i)
                {
                    provision_ring(state, *models[i]);
                    state.models[chunk[i]] = std::move(models[i]);
                }
            }
        }

        void teardown_mla_rt(bool release_thread_queue)
        {
            auto& state = get_runtime_state();
            std::lock_guard execution_lock(state.execution_mutex);
            release_ring(state);
            for (auto& model : state.models) { model.reset(); }
            // At process exit the calling thread's queued runs were already destroyed.
            if (release_thread_queue)
            {
                s_queued_runs.clear();
                s_queued_run_count = 0;
            }
            for (const auto& weak : state.programs)
            {
                if (auto program = weak.lock())
                {
                    program->queued_runs      = 0;
                    program->unload_requested = false;
                    program->active_reloc.reset();
                    program->relocation_unknown = false;
                    program->neutral_reloc.reset();
                }
            }
            state.imported_buffers.clear();
            state.ring.clear();
            state.ring_ports = 0;
            state.lease.reset();
        }

    } // namespace

    // MLA relocations apply to the native model until replaced. Only change them
    // while the model is idle and retain the imports until a later binding takes over.
    void RuntimeProgram::activate_relocation(const std::shared_ptr<const RuntimeRelocation>& desired)
    {
        // A failed first update must still be able to restore the base model.
        if (desired && !neutral_reloc) { neutral_reloc = desired->neutral; }
        apply_relocation(active_reloc, relocation_unknown, desired, [&] {
            const auto& binding = desired ? desired : neutral_reloc;
            RunnerError error;
            if (!get_model_for(index)->updateRelocation(binding->ports, &error))
            {
                throw std::runtime_error(
                    fmt::format("MLA-RT relocation failed for {}: {}", get_path_for(index), describe(error)));
            }
        });
    }

    RuntimeContext& RuntimeContext::get_instance()
    {
        static RuntimeContext s_context;
        return s_context;
    }

    std::shared_ptr<RuntimeProgram> RuntimeContext::reserve(std::filesystem::path path, uint32_t instance)
    {
        path = std::filesystem::absolute(path).lexically_normal();
        std::lock_guard execution_lock(execution_mutex);
        // Extra instances of one ELF are keyed "<path>#<instance>"; paths[] keeps the file.
        auto key = instance == 0 ? path : std::filesystem::path(fmt::format("{}#{}", path.string(), instance));
        auto [it, inserted] = path_to_index.emplace(std::move(key), paths.size());
        const auto index    = it->second;
        if (inserted)
        {
            paths.push_back(std::move(path));
            models.push_back(nullptr);
            programs.emplace_back();
        }
        if (auto existing = programs[index].lock()) { return existing; }
        // A last lease can expire before its destructor obtains execution_mutex.
        // Retire its native handle before publishing a replacement lease.
        free_model(*this, index);
        auto program    = std::shared_ptr<RuntimeProgram>(new RuntimeProgram { this, index });
        programs[index] = program;
        return program;
    }

    RuntimeProgram::~RuntimeProgram()
    {
        std::lock_guard execution_lock(context->execution_mutex);
        // A replacement may have claimed this slot while this destructor waited.
        if (!context->programs[index].expired()) { return; }
        unload();
    }

    void RuntimeProgram::unload()
    {
        // Pending runs may live on other threads or outlive their original wrapper.
        if (queued_runs != 0)
        {
            unload_requested = true;
            return;
        }
        free_model(*context, index);
        active_reloc.reset();
        relocation_unknown = false;
        neutral_reloc.reset();
        unload_requested = false;
    }

    void release_mla_buffer_import(const MlaBuffer* buffer) noexcept
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        const auto found = state.imported_buffers.find(buffer->get_allocation_generation());
        if (found == state.imported_buffers.end()) { return; }
        drain_inflight(state);

        // Queued submissions retain their imports until their final wait completes.
        for (auto& slot : state.ring)
        {
            if (std::ranges::find(slot.imports, &found->second->import) != slot.imports.end())
            {
                release_slot(state, slot);
            }
        }
        state.imported_buffers.erase(found);
    }

    void connect_mla_rt(const std::vector<std::string>& args)
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        if (state.lease) { return; }
        if (!args.empty())
        {
            spdlog::warn("Ignoring MLA-RT connection arguments [{}]; Runner owns the process MLA-RT context",
                         fmt::join(args, ", "));
        }

        // LLiMa is a throughput workload. Keep latency-sensitive vision processes
        // at the platform default priority above it.
        constexpr int group_priority = 10;
        RunnerError error;
        auto lease = runner::DirectMlaContext::acquire(group_priority, &error);
        if (!lease) { throw std::runtime_error(fmt::format("Failed to connect MLA-RT: {}", describe(error))); }
        std::vector<RuntimeSlot> ring(RuntimeContext::RunnerQueueDepth);
        const int applied = lease->appliedGroupPriority();
        if (applied == group_priority) { spdlog::info("MLA-RT context group priority: {}", applied); }
        else
        {
            spdlog::info("MLA-RT context group priority: {}, not {}: the process context was opened earlier "
                         "or MLA_CTX_PRIORITY is set, and every MLA workload in the process shares it",
                         applied, group_priority);
        }
        state.ring  = std::move(ring);
        state.lease = std::move(lease);
        ++state.connection_generation;
        // Tear down before MLA-RT's own static destructors run at process exit.
        static bool s_exit_registered = false;
        if (!s_exit_registered)
        {
            s_exit_registered = true;
            if (std::atexit([] { teardown_mla_rt(false); }) != 0)
            {
                spdlog::warn("Could not register MLA-RT teardown at process exit");
            }
        }
    }

    void disconnect_mla_rt()
    {
        teardown_mla_rt(true);
    }

    MlaModelWithBuffer::MlaModelWithBuffer(std::filesystem::path model_path,
                                           std::vector<MlaBufferSlice> ifms,
                                           std::vector<MlaBufferSlice> ofms) :
        program_(RuntimeContext::get_instance().reserve(std::move(model_path))), ifms_(std::move(ifms)),
        ofms_(std::move(ofms))
    {}

    void MlaModelWithBuffer::load()
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        require_connection();
        if (state.models[program_->index]) { return; }
        RunnerError error;
        auto model = runner::DirectMlaModel::load(state.paths[program_->index].string(), &error);
        if (!model)
        {
            throw std::runtime_error(
                fmt::format("MLA-RT failed to load model: {}: {}", state.paths[program_->index], describe(error)));
        }
        provision_ring(state, *model);
        state.models[program_->index] = std::move(model);
        spdlog::info("Loaded model: {}", state.paths[program_->index]);
    }

    void MlaModelWithBuffer::free()
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        program_->unload();
    }

    void MlaModelWithBuffer::run(std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
                                 std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        drain_inflight(state);
        load();
        refresh_reloc();
        program_->activate_relocation(relocation_);
        log_inputs_and_outputs("ifm", ifm_map_ptr);

        std::vector<runner::DirectMlaExtent> ifms;
        std::vector<runner::DirectMlaExtent> ofms;
        make_bindings(ifms_, ifm_map_ptr, "IFM", ifms);
        make_bindings(ofms_, ofm_map_ptr, "OFM", ofms);
        auto& model = *get_model_for(program_->index);
        auto& slot  = state.ring.front();
        ready_slot(state, slot, *program_, ifms, ofms);
        RunnerError error;
        if (!prepare_and_submit(model, slot, ifms, ofms, error))
        {
            throw std::runtime_error(
                fmt::format("MLA-RT submit failed for {}: {}", get_path_for(program_->index), describe(error)));
        }
        const auto result = reap(state, slot, error);
        if (!result)
        {
            throw std::runtime_error(
                fmt::format("MLA-RT wait failed for {}: {}", get_path_for(program_->index), describe(error)));
        }
        if (s_profile)
        {
            spdlog::info("MLA-RT run {}: tile={} us, submit-to-reap={} us", get_path_for(program_->index),
                         result->deviceLatencyUs, result->submitToReapUs);
        }
        log_inputs_and_outputs("ofm", ofm_map_ptr);
    }

    void MlaModelWithBuffer::add_to_queue(std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
                                          std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        if (!s_enable_queue)
        {
            run(ifm_map_ptr, ofm_map_ptr);
            return;
        }
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        load();
        refresh_reloc();
        const std::size_t slot = s_queued_run_count;
        if (slot == s_queued_runs.size()) { s_queued_runs.emplace_back(); }
        auto& queued = s_queued_runs[slot];
        try
        {
            make_bindings(ifms_, ifm_map_ptr, "IFM", queued.ifms, &queued.imports);
            make_bindings(ofms_, ofm_map_ptr, "OFM", queued.ofms, &queued.imports);
        }
        catch (...)
        {
            queued.imports.clear();
            throw;
        }
        queued.program               = program_;
        queued.relocation            = relocation_;
        queued.connection_generation = state.connection_generation;
        ++program_->queued_runs;
        ++s_queued_run_count;
    }

    void MlaModelWithBuffer::discard_queue()
    {
        s_queued_runs.clear();
        s_queued_run_count = 0;
    }

    void MlaModelWithBuffer::run_queue()
    {
        if (!s_enable_queue) { return; }
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        if (has_inflight())
        {
            // Streamed MoE left jobs in flight: submit behind them, then reap everything.
            std::string first_error;
            submit_queued(state, RuntimeContext::MaxOutstandingJobs, first_error);
            while (has_inflight()) { reap_oldest(state, first_error); }
            if (!first_error.empty()) { throw std::runtime_error(first_error); }
            return;
        }
        if (s_queued_run_count == 0) { return; }
        const std::size_t run_count = s_queued_run_count;
        s_queued_run_count          = 0;
        const auto queue_start      = std::chrono::steady_clock::now();
        uint64_t total_tile_us      = 0;
        const std::size_t depth     = state.ring.size();
        std::size_t head            = 0;
        std::size_t inflight        = 0;
        std::size_t next            = 0;
        std::string first_error;
        if (const char* message = connection_error(state)) { first_error = message; }
        RunnerError error;

        // Submit up to MaxOutstandingJobs ahead through the fixed lanes and reap in submission
        // order; the queue advances as lanes are reaped.
        while (next < run_count || inflight > 0)
        {
            while (first_error.empty() && next < run_count && inflight < RuntimeContext::MaxOutstandingJobs)
            {
                const auto& queued = s_queued_runs[next];
                if (queued.connection_generation != state.connection_generation)
                {
                    first_error = "Queued MLA run belongs to a closed connection";
                    break;
                }
                auto* model = get_model_for(queued.program->index);
                if (!model)
                {
                    first_error = fmt::format("MLA model was released before queued execution: {}",
                                              get_path_for(queued.program->index));
                    break;
                }
                if (queued.program->relocation_unknown || queued.program->active_reloc != queued.relocation)
                {
                    // The driver rejects relocation changes on a model with pending
                    // jobs. Finish this batch before starting the next adapter.
                    bool busy = false;
                    for (std::size_t i = 0; i < inflight; ++i)
                    {
                        busy |= state.ring[(head + i) % depth].model_index == queued.program->index;
                    }
                    if (busy) { break; }
                    try
                    {
                        queued.program->activate_relocation(queued.relocation);
                    }
                    catch (const std::exception& error)
                    {
                        first_error = error.what();
                        break;
                    }
                }
                auto& slot = state.ring[(head + inflight) % depth];
                try
                {
                    ready_slot(state, slot, *queued.program, queued.ifms, queued.ofms);
                }
                catch (const std::exception& failure)
                {
                    first_error = failure.what();
                    break;
                }
                if (!prepare_and_submit(*model, slot, queued.ifms, queued.ofms, error))
                {
                    // Another workload holds the shared job capacity: reap one of ours and retry.
                    if (error.code == runner::kDirectMlaCapacityRejected && inflight > 0) { break; }
                    first_error = fmt::format("MLA-RT queued submit failed for {}: {}",
                                              get_path_for(queued.program->index), describe(error));
                    break;
                }
                slot.model_index = queued.program->index;
                ++inflight;
                ++next;
            }

            if (inflight == 0) { break; }
            auto& slot = state.ring[head];
            if (const auto result = reap(state, slot, error)) { total_tile_us += result->deviceLatencyUs; }
            else if (first_error.empty())
            {
                first_error = fmt::format("MLA-RT queued wait failed for {}: {}", get_path_for(slot.model_index),
                                          describe(error));
            }
            head = (head + 1) % depth;
            --inflight;
        }
        // Every submitted job has been reaped; retain vector capacity, release ownership.
        for (size_t i = 0; i < run_count; ++i) { s_queued_runs[i].release_locked(); }
        s_counters.jobs += run_count;
        s_counters.tile_us += total_tile_us;
        if (!first_error.empty()) { throw std::runtime_error(first_error); }
        if (s_profile)
        {
            const auto wall_us =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - queue_start)
                    .count();
            spdlog::info("MLA-RT queue: {} jobs, total tile={} us, wall={} us", run_count, total_tile_us, wall_us);
        }
    }

    MlaModelWithBuffer MlaModelInstanceAccess::create_instance(const std::filesystem::path& model_path,
                                                               std::vector<MlaBufferSlice> ifms,
                                                               std::vector<MlaBufferSlice> ofms,
                                                               uint32_t instance)
    {
        MlaModelWithBuffer model(model_path, std::move(ifms), std::move(ofms));
        if (instance != 0) { model.program_ = RuntimeContext::get_instance().reserve(model_path, instance); }
        return model;
    }

    void MlaModelInstanceAccess::bind_relocation(MlaModelWithBuffer& model,
                                                 std::map<std::string, MlaRelocBinding> sections)
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        if (model.program_->queued_runs != 0)
        {
            throw std::logic_error(
                fmt::format("Relocation of {} changed while it has queued jobs", state.paths[model.program_->index]));
        }
        // prepare_reloc binds the sections in name order, the port order; the names also rebuild the
        // relocation after a reconnect.
        auto relocation = model.prepare_reloc(sections, true);
        model.program_->activate_relocation(relocation);
        model.reloc_buffers_.swap(sections);
        model.relocation_ = std::move(relocation);
    }

    size_t MlaModelInstanceAccess::program_index(const MlaModelWithBuffer& model)
    {
        return model.program_->index;
    }

    std::shared_ptr<const void> MlaModelInstanceAccess::reserve_zero_relocation()
    {
        std::lock_guard execution_lock(get_runtime_state().execution_mutex);
        return make_zero_relocation({});
    }

    void MlaModelStreamingAccess::submit_queue(std::size_t outstanding)
    {
        if (!MlaModelWithBuffer::s_enable_queue || s_queued_run_count == 0) { return; }
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        std::string first_error;
        submit_queued(state, outstanding, first_error);
        if (!first_error.empty())
        {
            drain_inflight(state);
            throw std::runtime_error(first_error);
        }
    }

    void MlaModelStreamingAccess::run_queue_keep_last(std::size_t keep, std::size_t outstanding)
    {
        if (!MlaModelWithBuffer::s_enable_queue) { return; }
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        std::string first_error;
        submit_queued(state, std::max(outstanding, keep + 1), first_error);
        while (first_error.empty() && s_inflight.size() > keep) { reap_oldest(state, first_error); }
        if (!first_error.empty())
        {
            drain_inflight(state);
            throw std::runtime_error(first_error);
        }
    }

    void MlaModelStreamingAccess::set_host_timing(bool enabled)
    {
        std::lock_guard execution_lock(get_runtime_state().execution_mutex);
        s_host_timing = enabled;
    }

    MlaHostCounters MlaModelStreamingAccess::get_host_counters()
    {
        std::lock_guard execution_lock(get_runtime_state().execution_mutex);
        return s_counters;
    }

    void MlaModelStreamingAccess::wait_queue()
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        std::string first_error;
        while (!s_inflight.empty()) { reap_oldest(state, first_error); }
        if (!first_error.empty()) { throw std::runtime_error(first_error); }
    }

    std::shared_ptr<const RuntimeRelocation>
    MlaModelWithBuffer::prepare_reloc(const std::map<std::string, MlaRelocBinding>& relocs, bool complete_sections)
    {
        if (relocs.empty()) { return {}; }
        load();
        const auto lengths = get_model_for(program_->index)->relocLengths();
        if (lengths.size() != relocs.size())
        {
            throw std::invalid_argument(fmt::format("Relocation count for {} is {}, model expects {}",
                                                    get_path_for(program_->index), relocs.size(), lengths.size()));
        }
        auto binding = std::make_shared<RuntimeRelocation>();
        for (const auto& [name, reloc] : relocs)
        {
            const auto size = lengths[binding->ports.size()];
            if (!reloc.buffer || size <= 0 || reloc.offset > reloc.buffer->get_allocation_size()
                || std::max<uint64_t>(reloc.size, size) > reloc.buffer->get_allocation_size() - reloc.offset)
            {
                throw std::invalid_argument(fmt::format("Relocation {} for {} needs {} bytes at offset {}", name,
                                                        get_path_for(program_->index), size, reloc.offset));
            }
            if (complete_sections && reloc.size != static_cast<uint64_t>(size))
            {
                throw std::invalid_argument(fmt::format("LoRA tensor {} must contain exactly {} bytes for {}", name,
                                                        size, get_path_for(program_->index)));
            }
            // Sections sharing an allocation share its import.
            const auto& lease = import_buffer(reloc.buffer);
            binding->ports.push_back({ &lease->import, reloc.offset });
            if (binding->imports.empty() || binding->imports.back() != lease) { binding->imports.push_back(lease); }
        }
        binding->neutral = program_->neutral_reloc;
        if (!binding->neutral) { binding->neutral = make_zero_relocation(lengths); }
        return binding;
    }

    void MlaModelWithBuffer::refresh_reloc()
    {
        if (relocation_
            && relocation_->imports.front()->connection_generation != get_runtime_state().connection_generation)
        {
            relocation_ = prepare_reloc(reloc_buffers_);
        }
    }

    void MlaModelWithBuffer::update_reloc(const std::map<std::string, MlaBuffer*>& buffers)
    {
        if (buffers.empty()) { return; }
        std::lock_guard lock(get_runtime_state().execution_mutex);
        std::map<std::string, MlaRelocBinding> desired;
        for (const auto& [name, buffer] : buffers)
        {
            const uint64_t size = buffer ? buffer->get_num_elems() * buffer->get_elem_size() : 0;
            desired.emplace(name, MlaRelocBinding { buffer, 0, size });
        }
        auto binding = prepare_reloc(desired);
        program_->activate_relocation(binding);
        reloc_buffers_.swap(desired);
        relocation_ = std::move(binding);
    }

    void MlaModelWithBuffer::reset_reloc()
    {
        std::lock_guard lock(get_runtime_state().execution_mutex);
        program_->activate_relocation(nullptr);
        reloc_buffers_.clear();
        relocation_.reset();
    }

    void MlaModelWithBuffer::load_all_models(const std::optional<std::filesystem::path>& relative_dir)
    {
        load_all_models(relative_dir, nullptr);
    }

    void MlaModelWithBuffer::load_all_models(const std::optional<std::filesystem::path>& relative_dir,
                                             FileProvider* files)
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        require_connection();
        RunnerError error;

        // Extra instances of one ELF (expert templates) load after the other models.
        std::vector<std::size_t> instance_indices;
        const auto defer_instance = [&](const std::filesystem::path& key, std::size_t index) {
            const auto& path = state.paths[index];
            if (key == path) { return false; }
            if (!state.models[index] && !state.programs[index].expired() && path_matches_family(path, relative_dir))
            {
                instance_indices.push_back(index);
            }
            return true;
        };

        // Deferred assets require serial fetch -> load -> evict, not batch loading.
        const bool must_pull = files != nullptr && files->pulls_files();
        if (!s_disable_parallel_load && !must_pull)
        {
            std::vector<std::string> batch_paths;
            std::vector<std::size_t> batch_indices;
            for (const auto& [path, index] : state.path_to_index)
            {
                if (defer_instance(path, index)) { continue; }
                if (!state.models[index] && !state.programs[index].expired() && path_matches_family(path, relative_dir))
                {
                    batch_paths.push_back(path.string());
                    batch_indices.push_back(index);
                }
            }
            if (!batch_paths.empty())
            {
                auto batch_models = runner::DirectMlaModel::loadBatch(batch_paths, &error);
                if (batch_models.empty())
                {
                    throw std::runtime_error(
                        fmt::format("MLA-RT bulk load of {} models failed: {}", batch_paths.size(), describe(error)));
                }
                for (const auto& model : batch_models) { provision_ring(state, *model); }
                for (std::size_t i = 0; i < batch_models.size(); ++i)
                {
                    state.models[batch_indices[i]] = std::move(batch_models[i]);
                    spdlog::info("Loaded model: {}", batch_paths[i]);
                }
            }
            load_instances(state, instance_indices);
            return;
        }

        for (const auto& [path, index] : state.path_to_index)
        {
            if (defer_instance(path, index)) { continue; }
            if (state.models[index] || state.programs[index].expired() || !path_matches_family(path, relative_dir))
            {
                continue;
            }
            if (files)
            {
                files->fetch(path); // pull over PCIe (no-op on disk)
            }
            auto model = runner::DirectMlaModel::load(path.string(), &error);
            if (!model)
            {
                // Leave the fetched file in place for debugging on failure.
                throw std::runtime_error(fmt::format("MLA-RT failed to load model: {}: {}", path, describe(error)));
            }
            provision_ring(state, *model);
            state.models[index] = std::move(model);
            // Instances of an ELF load from its file after this loop, so it stays on disk.
            if (files && !state.path_to_index.contains(path.string() + "#1"))
            {
                files->evict(path); // delete disk copy (no-op on disk)
            }
            spdlog::info("Loaded model: {}", path);
        }
        load_instances(state, instance_indices);
    }

    void MlaModelWithBuffer::free_all_models(const std::optional<std::filesystem::path>& relative_dir)
    {
        auto& state = get_runtime_state();
        std::lock_guard execution_lock(state.execution_mutex);
        for (std::size_t i = 0; i < state.models.size(); ++i)
        {
            if (!state.models[i] || !path_matches_family(state.paths[i], relative_dir)) { continue; }
            if (auto program = state.programs[i].lock()) { program->unload(); }
            else
            {
                // The final lease's destructor may still be waiting on this mutex.
                free_model(state, i);
            }
        }
    }

    void MlaModelWithBuffer::record_cache_bindings(std::map<std::string, std::vector<MlaBuffer**>>& bindings)
    {
        for (auto* slices : { &ifms_, &ofms_ })
        {
            for (auto& slice : *slices)
            {
                if (!slice.buf_ptr_) { continue; }
                const auto binding = bindings.find(slice.buf_ptr_->get_name());
                if (binding != bindings.end()) { binding->second.push_back(&slice.buf_ptr_); }
            }
        }
    }

    void MlaModelWithBuffer::bind_ifm(uint8_t index, MlaBuffer* buffer, std::initializer_list<uint32_t> begins)
    {
        ifms_.at(index).bind(buffer, begins);
    }

    void MlaModelWithBuffer::bind_ofm(uint8_t index, MlaBuffer* buffer, std::initializer_list<uint32_t> begins)
    {
        ofms_.at(index).bind(buffer, begins);
    }

    void MlaModelWithBuffer::log_inputs_and_outputs(const std::string& name,
                                                    std::map<uint8_t, MlaBufferSlice>* fm_map_ptr)
    {
        if (!s_print_inouts && !s_save_inouts) { return; }
        auto& defaults = name == "ifm" ? ifms_ : ofms_;
        validate_override_indices(fm_map_ptr, defaults.size(), name.c_str());
        for (std::size_t i = 0; i < defaults.size(); ++i)
        {
            const auto& slice = get_effective_slice(defaults, fm_map_ptr, i);
            MlaBuffer* buffer = get_effective_buffer(defaults, slice, i);
            const auto view   = materialize_view(buffer, slice);

            if (s_print_inouts)
            {
                std::ostringstream output;
                output << get_path_for(program_->index) << '\n' << name << i << ' ' << view;
                spdlog::info("{}", output.str());
            }
            if (s_save_inouts)
            {
                const auto directory = std::filesystem::path(s_save_inout_dir) / get_path_for(program_->index).stem()
                                       / fmt::format("{}{}", name, i);
                std::filesystem::create_directories(directory);
                const auto file = directory / fmt::format("{}.bin", count_regular_files(directory));
                view.write_to_file(file);
            }
        }
    }

} // namespace simaai::llima
