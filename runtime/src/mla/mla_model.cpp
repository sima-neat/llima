#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "file_provider.hpp"
#include "mla_model.hpp"
#include "mla/runtime_context.hpp"

namespace simaai {
namespace llima {
namespace {

// Owns a submitted run's program, relocations and buffer imports until execution or discard.
struct QueuedRun {
    QueuedRun() = default;
    QueuedRun(QueuedRun&&) noexcept = default;
    ~QueuedRun() {
        if (!program) return;
        std::lock_guard lock(program->context->execution_mutex);
        release_locked();
    }

    void release_locked() {
        auto& context = *program->context;
        if (context.lease && connection_generation == context.connection_generation) {
            --program->queued_runs;
            if (program->queued_runs == 0 && program->unload_requested)
                program->unload();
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

RuntimeContext& runtime_state() { return RuntimeContext::instance(); }

thread_local std::vector<QueuedRun> queued_runs;
thread_local std::size_t queued_run_count = 0;

std::string describe(const RunnerError& error) {
    return fmt::format("{} (errno {})", error.message(), error.code);
}

const char* connection_error(const RuntimeContext& state) {
    if (!state.lease) return "MLA-RT is not connected; call connect() first";
    if (state.retirement_unknown)
        return "An MLA job's retirement is unknown; "
               "the MLA connection is unusable until the process restarts";
    return nullptr;
}

void require_connection() {
    if (const char* error = connection_error(runtime_state())) throw std::runtime_error(error);
}

void provision(runner::DirectMlaJob& job, std::size_t ports) {
    RunnerError error;
    if (!job.prepareMemoryAccessV1(ports, &error))
        throw std::runtime_error(fmt::format("MLA job provisioning failed: {}", describe(error)));
}

// Raises every idle lane's device-reservation capacity to the model's port count;
// a job also reserves each allocation bound to the model's relocations.
void provision_ring(RuntimeContext& state, const runner::DirectMlaModel& model) {
    const auto ports = model.ifmLengths().size() + model.ofmLengths().size() + model.relocLengths().size();
    if (ports <= state.ring_ports) return;
    for (auto& slot : state.ring) {
        if (!slot.released) provision(slot.job, ports);
    }
    state.ring_ports = ports;
}

// Waiting on, resetting or destroying a job whose retirement is unknown blocks
// forever, so such a job is never released.
void abandon(RuntimeContext& state, RuntimeSlot& slot) noexcept {
    state.retirement_unknown = true;
    static_cast<void>(new (std::nothrow) runner::DirectMlaJob(std::move(slot.job)));
    slot.released = true;
}

// An idle lane and its last binding keep the buffers and models it used alive.
void release_slot(RuntimeContext& state, RuntimeSlot& slot) noexcept {
    slot.binding.reset();
    slot.imports.clear();
    if (slot.released) return;
    if (slot.job.retirementUnknown()) {
        abandon(state, slot);
    } else {
        runner::DirectMlaJob released(std::move(slot.job));
        slot.released = true;
    }
}

void release_ring(RuntimeContext& state) noexcept {
    for (auto& slot : state.ring) release_slot(state, slot);
}

// Readies a lane and records the imports it is about to bind, so that freeing
// a buffer releases only the lanes that used it.
void ready_slot(RuntimeContext& state, RuntimeSlot& slot,
                const std::vector<runner::DirectMlaExtent>& ifms,
                const std::vector<runner::DirectMlaExtent>& ofms) {
    if (slot.released) {
        slot.job = runner::DirectMlaJob(runner::DirectMlaCollection::Caller);
        if (state.ring_ports) provision(slot.job, state.ring_ports);
        slot.released = false;
    }
    for (const auto* extents : {&ifms, &ofms}) {
        for (const auto& extent : *extents) {
            if (std::ranges::find(slot.imports, extent.buffer) == slot.imports.end())
                slot.imports.push_back(extent.buffer);
        }
    }
}

bool prepare_and_submit(runner::DirectMlaModel& model, RuntimeSlot& slot,
                        const std::vector<runner::DirectMlaExtent>& ifms,
                        const std::vector<runner::DirectMlaExtent>& ofms, RunnerError& error) {
    return model.prepareExtents(ifms, ofms, &slot.binding, &error) &&
           model.submit(slot.binding, &slot.job, RuntimeContext::kRunnerJobTimeoutMs, &error);
}

void free_model(RuntimeContext& state, std::size_t index) noexcept {
    if (!state.models[index]) return;
    release_ring(state);
    state.models[index].reset();
}

std::optional<runner::DirectMlaSubmitResult> reap(
    RuntimeContext& state, RuntimeSlot& slot, RunnerError& error
) {
    if (!slot.job.retirementUnknown()) {
        auto result = slot.job.wait(&error);
        if (result || !slot.job.retirementUnknown()) return result;
    }
    error = {slot.job.retirementError(), "MLA job retirement is unknown"};
    abandon(state, slot);
    return std::nullopt;
}

const std::shared_ptr<RuntimeBufferImport>& import_buffer(MLABuffer* buffer) {
    auto& state = runtime_state();
    const uint64_t generation = buffer->get_allocation_generation();
    if (generation == 0) {
        throw std::logic_error("cannot import an unallocated MLA buffer");
    }

    const auto found = state.imported_buffers.find(generation);
    if (found != state.imported_buffers.end()) return found->second;

    require_connection();
    RunnerError error;
    auto import = runner::DirectMlaImport::create(buffer->get_dmabuf_fd(), &error);
    if (!import) {
        throw std::runtime_error(fmt::format("MLA-RT failed to import DMA-BUF: {}", describe(error)));
    }
    return state.imported_buffers.emplace(generation,
        std::shared_ptr<RuntimeBufferImport>(new RuntimeBufferImport{std::move(*import), state.connection_generation})).first->second;
}

bool path_matches_family(
    const std::filesystem::path& model_path,
    const std::optional<std::filesystem::path>& selector
) {
    if (!selector) return true;
    const auto model = std::filesystem::absolute(model_path).lexically_normal();
    const auto family = std::filesystem::absolute(*selector).lexically_normal();

    // Callers use either a directory (Whisper) or a filename stem (language
    // and vision models). Match real path components first, then accept a
    // sibling whose filename begins with the complete stem at a separator.
    const auto mismatch = std::mismatch(
        family.begin(), family.end(), model.begin(), model.end()
    );
    if (mismatch.first == family.end()) {
        return true;
    }
    if (family.parent_path() != model.parent_path()) {
        return false;
    }

    const std::string stem = family.filename().string();
    const std::string candidate = model.filename().string();
    if (candidate.size() <= stem.size() ||
        candidate.compare(0, stem.size(), stem) != 0) {
        return false;
    }
    const char boundary = candidate[stem.size()];
    return boundary == '_' || boundary == '.';
}

void validate_override_indices(
    const std::map<uint8_t, MLABufferSlice>* overrides,
    std::size_t count,
    const char* kind
) {
    if (!overrides) return;
    for (const auto& [index, unused] : *overrides) {
        (void)unused;
        if (index >= count) {
            throw std::out_of_range(fmt::format(
                "{} override index {} is outside {} bindings", kind, index, count
            ));
        }
    }
}

const MLABufferSlice& effective_slice(
    const std::vector<MLABufferSlice>& defaults,
    const std::map<uint8_t, MLABufferSlice>* overrides,
    std::size_t index
) {
    if (overrides) {
        const auto override_it = overrides->find(static_cast<uint8_t>(index));
        if (override_it != overrides->end()) return override_it->second;
    }
    return defaults[index];
}

MLABuffer* effective_buffer(
    const std::vector<MLABufferSlice>& defaults,
    const MLABufferSlice& slice,
    std::size_t index
) {
    MLABuffer* buffer = slice.get_buf_ptr();
    if (!buffer) buffer = defaults[index].get_buf_ptr();
    if (!buffer) {
        throw std::invalid_argument(fmt::format(
            "MLA binding {} has no backing buffer", index
        ));
    }
    return buffer;
}

void make_bindings(
    const std::vector<MLABufferSlice>& defaults,
    const std::map<uint8_t, MLABufferSlice>* overrides,
    const char* kind,
    std::vector<runner::DirectMlaExtent>& bindings,
    std::vector<std::shared_ptr<RuntimeBufferImport>>* imports = nullptr
) {
    validate_override_indices(overrides, defaults.size(), kind);
    if (defaults.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(fmt::format("{} binding count exceeds MLA-RT", kind));
    }
    bindings.clear();
    bindings.reserve(defaults.size());
    for (std::size_t i = 0; i < defaults.size(); ++i) {
        const auto& slice = effective_slice(defaults, overrides, i);
        MLABuffer* buffer = effective_buffer(defaults, slice, i);
        const uint64_t offset = buffer->get_buf_addr_offset(slice.get_buf_begins());
        if (offset >= buffer->get_allocation_size()) {
            throw std::out_of_range(fmt::format(
                "{} binding {} starts at {} outside its {}-byte dma-buf",
                kind, i, offset, buffer->get_allocation_size()
            ));
        }
        // The extent runs to the allocation end: the model's descriptors decide which
        // bytes are touched, as strided KV-cache slices need.
        const auto& lease = import_buffer(buffer);
        bindings.push_back({&lease->import, offset});
        if (imports) imports->push_back(lease);
    }
}

runner::DirectMlaModel* model_for(std::size_t index) {
    auto& state = runtime_state();
    std::lock_guard lock(state.execution_mutex);
    if (index >= state.models.size()) {
        throw std::out_of_range("MLA model registry index is invalid");
    }
    return state.models[index].get();
}

std::filesystem::path path_for(std::size_t index) {
    auto& state = runtime_state();
    std::lock_guard lock(state.execution_mutex);
    if (index >= state.paths.size()) {
        throw std::out_of_range("MLA model registry index is invalid");
    }
    return state.paths[index];
}

MLABufferSlice materialize_view(
    MLABuffer* buffer,
    const MLABufferSlice& slice
) {
    if (slice.get_buf_shapes()) {
        auto begins = slice.get_buf_begins().value_or(
            std::vector<uint32_t>(buffer->get_shape().size(), 0)
        );
        return MLABufferSlice(buffer, std::move(begins), *slice.get_buf_shapes());
    }
    if (slice.get_buf_begins()) {
        return MLABufferSlice(buffer, *slice.get_buf_begins());
    }
    return MLABufferSlice(buffer);
}

void teardown_mla_rt(bool release_thread_queue) {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    release_ring(state);
    for (auto& model : state.models) model.reset();
    // At process exit the calling thread's queued runs were already destroyed.
    if (release_thread_queue) {
        queued_runs.clear();
        queued_run_count = 0;
    }
    for (const auto& weak : state.programs) {
        if (auto program = weak.lock()) {
            program->queued_runs = 0;
            program->unload_requested = false;
            program->active_reloc.reset();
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
void RuntimeProgram::activate_relocation(const std::shared_ptr<const RuntimeRelocation>& desired) {
    if (active_reloc == desired) return;
    const auto& binding = desired ? desired : neutral_reloc;
    auto* model = model_for(index);
    if (!model) throw std::logic_error(fmt::format("MLA model is not loaded: {}", path_for(index)));
    RunnerError error;
    if (!model->updateRelocation(binding->ports, &error))
        throw std::runtime_error(fmt::format("MLA-RT relocation failed for {}: {}",
                                             path_for(index), describe(error)));
    active_reloc = desired;
    if (desired) neutral_reloc = desired->neutral;
}

RuntimeContext& RuntimeContext::instance() {
    static RuntimeContext context;
    return context;
}

std::shared_ptr<RuntimeProgram> RuntimeContext::reserve(std::filesystem::path path) {
    path = std::filesystem::absolute(path).lexically_normal();
    std::lock_guard execution_lock(execution_mutex);
    auto [it, inserted] = path_to_index.emplace(path, paths.size());
    const auto index = it->second;
    if (inserted) {
        paths.push_back(std::move(path));
        models.push_back(nullptr);
        programs.emplace_back();
    }
    if (auto existing = programs[index].lock())
        return existing;
    // A last lease can expire before its destructor obtains execution_mutex.
    // Retire its native handle before publishing a replacement lease.
    free_model(*this, index);
    auto program = std::shared_ptr<RuntimeProgram>(new RuntimeProgram{this, index});
    programs[index] = program;
    return program;
}

RuntimeProgram::~RuntimeProgram() {
    std::lock_guard execution_lock(context->execution_mutex);
    // A replacement may have claimed this slot while this destructor waited.
    if (!context->programs[index].expired())
        return;
    unload();
}

void RuntimeProgram::unload() {
    // Pending runs may live on other threads or outlive their original wrapper.
    if (queued_runs != 0) {
        unload_requested = true;
        return;
    }
    free_model(*context, index);
    active_reloc.reset();
    neutral_reloc.reset();
    unload_requested = false;
}

void release_mla_buffer_import(const MLABuffer* buffer) noexcept {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    const auto found = state.imported_buffers.find(buffer->get_allocation_generation());
    if (found == state.imported_buffers.end()) return;

    // Queued submissions retain their imports until their final wait completes.
    for (auto& slot : state.ring) {
        if (std::ranges::find(slot.imports, &found->second->import) != slot.imports.end())
            release_slot(state, slot);
    }
    state.imported_buffers.erase(found);
}

void connect_mla_rt(const std::vector<std::string>& args) {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    if (state.lease) return;
    if (!args.empty()) {
        spdlog::warn("Ignoring MLA-RT connection arguments [{}]; Runner owns the process MLA-RT context",
                     fmt::join(args, ", "));
    }

    // LLiMa is a throughput workload. Keep latency-sensitive vision processes
    // at the platform default priority above it.
    constexpr int group_priority = 10;
    RunnerError error;
    auto lease = runner::DirectMlaContext::acquire(group_priority, &error);
    if (!lease)
        throw std::runtime_error(fmt::format("Failed to connect MLA-RT: {}", describe(error)));
    std::vector<RuntimeSlot> ring(RuntimeContext::kRunnerQueueDepth);
    const int applied = lease->appliedGroupPriority();
    if (applied == group_priority) {
        spdlog::info("MLA-RT context group priority: {}", applied);
    } else {
        spdlog::info("MLA-RT context group priority: {}, not {}: the process context was opened earlier "
                     "or MLA_CTX_PRIORITY is set, and every MLA workload in the process shares it",
                     applied, group_priority);
    }
    state.ring = std::move(ring);
    state.ring_ports = 0;
    state.lease = std::move(lease);
    ++state.connection_generation;
    // Tear down before MLA-RT's own static destructors run at process exit.
    static bool exit_registered = false;
    if (!exit_registered) {
        exit_registered = true;
        if (std::atexit([] { teardown_mla_rt(false); }) != 0)
            spdlog::warn("Could not register MLA-RT teardown at process exit");
    }
}

void disconnect_mla_rt() { teardown_mla_rt(true); }

MLAModelWithBuffer::MLAModelWithBuffer(
    std::filesystem::path model_path,
    std::vector<MLABufferSlice> ifms,
    std::vector<MLABufferSlice> ofms
) : _program(RuntimeContext::instance().reserve(std::move(model_path))),
    _ifms(std::move(ifms)), _ofms(std::move(ofms)) {}

void MLAModelWithBuffer::load() {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    require_connection();
    if (state.models[_program->index]) return;
    RunnerError error;
    auto model = runner::DirectMlaModel::load(state.paths[_program->index].string(), &error);
    if (!model) {
        throw std::runtime_error(fmt::format(
            "MLA-RT failed to load model: {}: {}", state.paths[_program->index], describe(error)
        ));
    }
    provision_ring(state, *model);
    state.models[_program->index] = std::move(model);
    spdlog::info("Loaded model: {}", state.paths[_program->index]);
}

void MLAModelWithBuffer::free() {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    _program->unload();
}

void MLAModelWithBuffer::run(
    std::map<uint8_t, MLABufferSlice>* ifm_map_ptr,
    std::map<uint8_t, MLABufferSlice>* ofm_map_ptr
) {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    load();
    _refresh_reloc();
    _program->activate_relocation(_relocation);
    _debug_inouts("ifm", ifm_map_ptr);

    std::vector<runner::DirectMlaExtent> ifms;
    std::vector<runner::DirectMlaExtent> ofms;
    make_bindings(_ifms, ifm_map_ptr, "IFM", ifms);
    make_bindings(_ofms, ofm_map_ptr, "OFM", ofms);
    auto& model = *model_for(_program->index);
    auto& slot = state.ring.front();
    ready_slot(state, slot, ifms, ofms);
    RunnerError error;
    if (!prepare_and_submit(model, slot, ifms, ofms, error)) {
        throw std::runtime_error(fmt::format(
            "MLA-RT submit failed for {}: {}", path_for(_program->index), describe(error)
        ));
    }
    const auto result = reap(state, slot, error);
    if (!result) {
        throw std::runtime_error(fmt::format(
            "MLA-RT wait failed for {}: {}", path_for(_program->index), describe(error)
        ));
    }
    if (_profile) {
        spdlog::info(
            "MLA-RT run {}: tile={} us, submit-to-reap={} us",
            path_for(_program->index), result->deviceLatencyUs, result->submitToReapUs
        );
    }
    _debug_inouts("ofm", ofm_map_ptr);
}

void MLAModelWithBuffer::add_to_queue(
    std::map<uint8_t, MLABufferSlice>* ifm_map_ptr,
    std::map<uint8_t, MLABufferSlice>* ofm_map_ptr
) {
    if (!_enable_queue) {
        run(ifm_map_ptr, ofm_map_ptr);
        return;
    }
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    load();
    _refresh_reloc();
    const std::size_t slot = queued_run_count;
    if (slot == queued_runs.size()) queued_runs.emplace_back();
    auto& queued = queued_runs[slot];
    try {
        make_bindings(_ifms, ifm_map_ptr, "IFM", queued.ifms, &queued.imports);
        make_bindings(_ofms, ofm_map_ptr, "OFM", queued.ofms, &queued.imports);
    } catch (...) {
        queued.imports.clear();
        throw;
    }
    queued.program = _program;
    queued.relocation = _relocation;
    queued.connection_generation = state.connection_generation;
    ++_program->queued_runs;
    ++queued_run_count;
}

void MLAModelWithBuffer::discard_queue() {
    queued_runs.clear();
    queued_run_count = 0;
}

void MLAModelWithBuffer::run_queue() {
    if (!_enable_queue || queued_run_count == 0) return;
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    const std::size_t run_count = queued_run_count;
    queued_run_count = 0;
    const auto queue_start = std::chrono::steady_clock::now();
    uint64_t total_tile_us = 0;
    const std::size_t depth = state.ring.size();
    std::size_t head = 0;
    std::size_t inflight = 0;
    std::size_t next = 0;
    std::string first_error;
    if (const char* message = connection_error(state)) first_error = message;
    RunnerError error;

    // Submit ahead through the fixed lanes and reap in submission order, one
    // kernel scheduling boundary per model; longer queues advance as lanes are reaped.
    while (next < run_count || inflight > 0) {
        while (first_error.empty() && next < run_count && inflight < depth) {
            const auto& queued = queued_runs[next];
            if (queued.connection_generation != state.connection_generation) {
                first_error = "Queued MLA run belongs to a closed connection";
                break;
            }
            auto* model = model_for(queued.program->index);
            if (!model) {
                first_error = fmt::format(
                    "MLA model was released before queued execution: {}",
                    path_for(queued.program->index)
                );
                break;
            }
            if (queued.program->active_reloc != queued.relocation) {
                // The driver rejects relocation changes on a model with pending
                // jobs. Finish this batch before starting the next adapter.
                bool busy = false;
                for (std::size_t i = 0; i < inflight; ++i)
                    busy |= state.ring[(head + i) % depth].model_index == queued.program->index;
                if (busy) break;
                try {
                    queued.program->activate_relocation(queued.relocation);
                } catch (const std::exception& error) {
                    first_error = error.what();
                    break;
                }
            }
            auto& slot = state.ring[(head + inflight) % depth];
            try {
                ready_slot(state, slot, queued.ifms, queued.ofms);
            } catch (const std::exception& failure) {
                first_error = failure.what();
                break;
            }
            if (!prepare_and_submit(*model, slot, queued.ifms, queued.ofms, error)) {
                // Another workload holds the shared job capacity: reap one of ours and retry.
                if (error.code == runner::kDirectMlaCapacityRejected && inflight > 0) break;
                first_error = fmt::format(
                    "MLA-RT queued submit failed for {}: {}",
                    path_for(queued.program->index), describe(error)
                );
                break;
            }
            slot.model_index = queued.program->index;
            ++inflight;
            ++next;
        }

        if (inflight == 0) break;
        auto& slot = state.ring[head];
        if (const auto result = reap(state, slot, error)) {
            total_tile_us += result->deviceLatencyUs;
        } else if (first_error.empty()) {
            first_error = fmt::format(
                "MLA-RT queued wait failed for {}: {}", path_for(slot.model_index), describe(error)
            );
        }
        head = (head + 1) % depth;
        --inflight;
    }
    // Every submitted job has been reaped; retain vector capacity, release ownership.
    for (size_t i = 0; i < run_count; ++i) queued_runs[i].release_locked();
    if (!first_error.empty()) throw std::runtime_error(first_error);
    if (_profile) {
        const auto wall_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - queue_start
        ).count();
        spdlog::info(
            "MLA-RT queue: {} jobs, total tile={} us, wall={} us",
            run_count, total_tile_us, wall_us
        );
    }
}

std::shared_ptr<const RuntimeRelocation> MLAModelWithBuffer::_prepare_reloc(
    const std::map<std::string, MLABuffer*>& buffers, bool complete_sections
) {
    if (buffers.empty()) return {};
    load();
    const auto lengths = model_for(_program->index)->relocLengths();
    if (lengths.size() != buffers.size())
        throw std::invalid_argument(fmt::format("Relocation count for {} is {}, model expects {}",
                                                path_for(_program->index), buffers.size(), lengths.size()));
    auto binding = std::make_shared<RuntimeRelocation>();
    auto neutral = _program->neutral_reloc ? nullptr : std::make_shared<RuntimeRelocation>();
    auto add_port = [&](RuntimeRelocation& reloc, MLABuffer& buffer) {
        const auto& lease = import_buffer(&buffer);
        reloc.ports.push_back({&lease->import, buffer.get_buf_addr_offset()});
        reloc.imports.push_back(lease);
    };
    for (const auto& [name, buffer] : buffers) {
        const auto size = lengths[binding->ports.size()];
        if (!buffer || size <= 0 || buffer->get_allocation_size() < static_cast<size_t>(size))
            throw std::invalid_argument(fmt::format("Relocation {} for {} needs {} bytes",
                                                    name, path_for(_program->index), size));
        if (complete_sections && buffer->get_num_elems() * buffer->get_elem_size() != static_cast<size_t>(size))
            throw std::invalid_argument(fmt::format("LoRA tensor {} must contain exactly {} bytes for {}",
                                                    name, size, path_for(_program->index)));
        add_port(*binding, *buffer);
        if (neutral) {
            MLABuffer zero(name + "_neutral", {static_cast<size_t>(size)}, "int8", false);
            zero.allocate();
            zero.clear();
            add_port(*neutral, zero);
        }
    }
    binding->neutral = neutral ? std::move(neutral) : _program->neutral_reloc;
    return binding;
}

void MLAModelWithBuffer::_refresh_reloc() {
    if (_relocation && _relocation->imports.front()->connection_generation != runtime_state().connection_generation)
        _relocation = _prepare_reloc(_reloc_buffers);
}

void MLAModelWithBuffer::update_reloc(const std::map<std::string, MLABuffer*>& buffers) {
    if (buffers.empty()) return;
    std::lock_guard lock(runtime_state().execution_mutex);
    auto desired = buffers;
    auto binding = _prepare_reloc(desired);
    _program->activate_relocation(binding);
    _reloc_buffers.swap(desired);
    _relocation = std::move(binding);
}

void MLAModelWithBuffer::reset_reloc() {
    std::lock_guard lock(runtime_state().execution_mutex);
    _program->activate_relocation(nullptr);
    _reloc_buffers.clear();
    _relocation.reset();
}

void MLAModelWithBuffer::load_all_models(std::optional<std::filesystem::path> relative_dir) {
    load_all_models(std::move(relative_dir), nullptr);
}

void MLAModelWithBuffer::load_all_models(
    std::optional<std::filesystem::path> relative_dir,
    FileProvider* files
) {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    require_connection();
    RunnerError error;

    // Deferred assets require serial fetch -> load -> evict, not batch loading.
    const bool must_pull = files != nullptr && files->pulls_files();
    if (!_disable_parallel_load && !must_pull) {
        std::vector<std::string> batch_paths;
        std::vector<std::size_t> batch_indices;
        for (const auto& [path, index] : state.path_to_index) {
            if (!state.models[index] && !state.programs[index].expired()
                && path_matches_family(path, relative_dir)) {
                batch_paths.push_back(path.string());
                batch_indices.push_back(index);
            }
        }
        if (!batch_paths.empty()) {
            auto batch_models = runner::DirectMlaModel::loadBatch(batch_paths, &error);
            if (batch_models.empty()) {
                throw std::runtime_error(fmt::format(
                    "MLA-RT bulk load of {} models failed: {}", batch_paths.size(), describe(error)
                ));
            }
            for (const auto& model : batch_models) provision_ring(state, *model);
            for (std::size_t i = 0; i < batch_models.size(); ++i) {
                state.models[batch_indices[i]] = std::move(batch_models[i]);
                spdlog::info("Loaded model: {}", batch_paths[i]);
            }
        }
        return;
    }

    for (const auto& [path, index] : state.path_to_index) {
        if (state.models[index] || state.programs[index].expired()
            || !path_matches_family(path, relative_dir)) continue;
        if (files) files->fetch(path);           // pull over PCIe (no-op on disk)
        auto model = runner::DirectMlaModel::load(path.string(), &error);
        if (!model) {
            // Leave the fetched file in place for debugging on failure.
            throw std::runtime_error(fmt::format(
                "MLA-RT failed to load model: {}: {}", path, describe(error)
            ));
        }
        provision_ring(state, *model);
        state.models[index] = std::move(model);
        if (files) files->evict(path);           // delete disk copy (no-op on disk)
        spdlog::info("Loaded model: {}", path);
    }
}

void MLAModelWithBuffer::free_all_models(
    std::optional<std::filesystem::path> relative_dir
) {
    auto& state = runtime_state();
    std::lock_guard execution_lock(state.execution_mutex);
    for (std::size_t i = 0; i < state.models.size(); ++i) {
        if (!state.models[i] || !path_matches_family(state.paths[i], relative_dir)) continue;
        if (auto program = state.programs[i].lock()) {
            program->unload();
        } else {
            // The final lease's destructor may still be waiting on this mutex.
            free_model(state, i);
        }
    }
}

void MLAModelWithBuffer::_record_cache_bindings(
    std::map<std::string, std::vector<MLABuffer**>>& bindings
) {
    for (auto* slices : {&_ifms, &_ofms}) {
        for (auto& slice : *slices) {
            if (!slice._buf_ptr) continue;
            const auto binding = bindings.find(slice._buf_ptr->get_name());
            if (binding != bindings.end())
                binding->second.push_back(&slice._buf_ptr);
        }
    }
}

void MLAModelWithBuffer::_bind_ifm(
    uint8_t index,
    MLABuffer* buffer,
    std::initializer_list<uint32_t> begins
) {
    _ifms.at(index)._bind(buffer, begins);
}

void MLAModelWithBuffer::_bind_ofm(
    uint8_t index,
    MLABuffer* buffer,
    std::initializer_list<uint32_t> begins
) {
    _ofms.at(index)._bind(buffer, begins);
}

void MLAModelWithBuffer::_debug_inouts(
    const std::string& name,
    std::map<uint8_t, MLABufferSlice>* fm_map_ptr
) {
    if (!_print_inouts && !_save_inouts) return;
    auto& defaults = name == "ifm" ? _ifms : _ofms;
    validate_override_indices(fm_map_ptr, defaults.size(), name.c_str());
    for (std::size_t i = 0; i < defaults.size(); ++i) {
        const auto& slice = effective_slice(defaults, fm_map_ptr, i);
        MLABuffer* buffer = effective_buffer(defaults, slice, i);
        const auto view = materialize_view(buffer, slice);

        if (_print_inouts) {
            std::ostringstream output;
            output << path_for(_program->index) << '\n' << name << i << ' ' << view;
            spdlog::info("{}", output.str());
        }
        if (_save_inouts) {
            const auto directory = std::filesystem::path(_save_inout_dir)
                / path_for(_program->index).stem() / fmt::format("{}{}", name, i);
            std::filesystem::create_directories(directory);
            const auto file = directory / fmt::format("{}.bin", count_regular_files(directory));
            view.to_file(file);
        }
    }
}

}
}
