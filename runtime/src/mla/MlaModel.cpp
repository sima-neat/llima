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
        if (context.handle && connection_generation == context.connection_generation) {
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
    std::vector<mla_tensor> ifms;
    std::vector<mla_tensor> ofms;
};

RuntimeContext& GetRuntimeState() { return RuntimeContext::GetInstance(); }

thread_local std::vector<QueuedRun> queued_runs;
thread_local std::size_t queued_run_count = 0;

mla_handle_p require_handle() {
    auto& state = GetRuntimeState();
    if (!state.handle) {
        throw std::runtime_error("MLA-RT is not connected; call connect() first");
    }
    return state.handle;
}

const std::shared_ptr<RuntimeBufferImport>& import_buffer(MlaBuffer* buffer) {
    auto& state = GetRuntimeState();
    const uint64_t generation = buffer->get_allocation_generation();
    if (generation == 0) {
        throw std::logic_error("cannot import an unallocated MLA buffer");
    }

    const auto found = state.imported_buffers.find(generation);
    if (found != state.imported_buffers.end()) return found->second;

    uint32_t id = 0;
    // The driver holds its own dma_buf_get() reference until this import is released.
    const int rc = mla_import_dmabuf(
        require_handle(), buffer->get_dmabuf_fd(), MLA_BUF_IFM, &id, nullptr
    );
    if (rc != 0) {
        throw std::runtime_error(fmt::format(
            "MLA-RT failed to import DMA-BUF: rc={} ({})",
            rc, std::strerror(rc < 0 ? -rc : rc)
        ));
    }
    return state.imported_buffers.emplace(generation,
        std::shared_ptr<RuntimeBufferImport>(new RuntimeBufferImport{&state, id, state.connection_generation})).first->second;
}

bool PathMatchesFamily(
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
    const std::map<uint8_t, MlaBufferSlice>* overrides,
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

const MlaBufferSlice& GetEffectiveSlice(
    const std::vector<MlaBufferSlice>& defaults,
    const std::map<uint8_t, MlaBufferSlice>* overrides,
    std::size_t index
) {
    if (overrides) {
        const auto override_it = overrides->find(static_cast<uint8_t>(index));
        if (override_it != overrides->end()) return override_it->second;
    }
    return defaults[index];
}

MlaBuffer* GetEffectiveBuffer(
    const std::vector<MlaBufferSlice>& defaults,
    const MlaBufferSlice& slice,
    std::size_t index
) {
    MlaBuffer* buffer = slice.get_buf_ptr();
    if (!buffer) buffer = defaults[index].get_buf_ptr();
    if (!buffer) {
        throw std::invalid_argument(fmt::format(
            "MLA binding {} has no backing buffer", index
        ));
    }
    return buffer;
}

void make_bindings(
    const std::vector<MlaBufferSlice>& defaults,
    const std::map<uint8_t, MlaBufferSlice>* overrides,
    const char* kind,
    std::vector<mla_tensor>& bindings,
    std::vector<std::shared_ptr<RuntimeBufferImport>>* imports = nullptr
) {
    validate_override_indices(overrides, defaults.size(), kind);
    if (defaults.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(fmt::format("{} binding count exceeds MLA-RT", kind));
    }
    bindings.clear();
    bindings.reserve(defaults.size());
    for (std::size_t i = 0; i < defaults.size(); ++i) {
        const auto& slice = GetEffectiveSlice(defaults, overrides, i);
        MlaBuffer* buffer = GetEffectiveBuffer(defaults, slice, i);
        const uint64_t offset = buffer->get_buf_addr_offset(slice.get_buf_begins());
        if (offset >= buffer->get_allocation_size()) {
            throw std::out_of_range(fmt::format(
                "{} binding {} starts at {} outside its {}-byte dma-buf",
                kind, i, offset, buffer->get_allocation_size()
            ));
        }
        // The fd binding describes the accessible carrier extent from this
        // offset. The model's descriptors define which bytes are actually
        // touched; this matters for strided KV-cache slices whose ELF section
        // size is larger than their per-token access span.
        const uint64_t length = buffer->get_allocation_size() - offset;
        const auto& lease = import_buffer(buffer);
        bindings.push_back({lease->id, 0, offset, length});
        if (imports) imports->push_back(lease);
    }
}

mla_model_p GetModelFor(std::size_t index) {
    auto& state = GetRuntimeState();
    std::lock_guard lock(state.execution_mutex);
    if (index >= state.models.size()) {
        throw std::out_of_range("MLA model registry index is invalid");
    }
    return state.models[index];
}

std::filesystem::path GetPathFor(std::size_t index) {
    auto& state = GetRuntimeState();
    std::lock_guard lock(state.execution_mutex);
    if (index >= state.paths.size()) {
        throw std::out_of_range("MLA model registry index is invalid");
    }
    return state.paths[index];
}

MlaBufferSlice materialize_view(
    MlaBuffer* buffer,
    const MlaBufferSlice& slice
) {
    if (slice.get_buf_shapes()) {
        auto begins = slice.get_buf_begins().value_or(
            std::vector<uint32_t>(buffer->get_shape().size(), 0)
        );
        return MlaBufferSlice(buffer, std::move(begins), *slice.get_buf_shapes());
    }
    if (slice.get_buf_begins()) {
        return MlaBufferSlice(buffer, *slice.get_buf_begins());
    }
    return MlaBufferSlice(buffer);
}

} // namespace

// MLA relocations apply to the native model until replaced. Only change them
// while the model is idle and retain the imports until a later binding takes over.
void RuntimeProgram::activate_relocation(const std::shared_ptr<const RuntimeRelocation>& desired) {
    if (active_reloc == desired) return;
    const auto& binding = desired ? desired : neutral_reloc;
    const int rc = mla_update_model_reloc(GetModelFor(index),
                                          static_cast<int>(binding->ports.size()),
                                          binding->ports.data());
    if (rc != 0)
        throw std::runtime_error(fmt::format("MLA-RT relocation failed for {}: rc={}",
                                             GetPathFor(index), rc));
    active_reloc = desired;
    if (desired) neutral_reloc = desired->neutral;
}

RuntimeContext& RuntimeContext::GetInstance() {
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
    if (models[index]) {
        mla_free_model(models[index]);
        models[index] = nullptr;
    }
    auto program = std::shared_ptr<RuntimeProgram>(new RuntimeProgram{this, index});
    programs[index] = program;
    return program;
}

RuntimeBufferImport::~RuntimeBufferImport() {
    std::lock_guard execution_lock(context->execution_mutex);
    if (!context->handle || context->connection_generation != connection_generation)
        return;
    const int rc = mla_release_dmabuf(context->handle, id);
    if (rc != 0) {
        context->failed_buffer_releases.push_back(id);
        spdlog::error("MLA-RT DMA import release failed: id={}, rc={}", id, rc);
    }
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
    if (context->models[index]) {
        mla_free_model(context->models[index]);
        context->models[index] = nullptr;
    }
    active_reloc.reset();
    neutral_reloc.reset();
    unload_requested = false;
}

void release_mla_buffer_import(const MlaBuffer* buffer) noexcept {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    const auto found = state.imported_buffers.find(buffer->get_allocation_generation());
    if (found == state.imported_buffers.end()) return;

    // Queued submissions retain their imports until their final wait completes.
    state.imported_buffers.erase(found);
}

void connect_mla_rt(const std::vector<std::string>& args) {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    if (state.handle) return;

    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(mla_get_handle_argv), &info) && info.dli_fname) {
        spdlog::info("Loaded libMLArt.so: {}", info.dli_fname);
    }

    std::vector<std::string> effective_args = args;
    if (effective_args.empty()) {
        effective_args = {
            "libMLArt.so", "--connect", "kernel,ma", "-t", "-b=no", "-x", "4"
        };
    }
    std::vector<char*> argv;
    argv.reserve(effective_args.size());
    for (auto& value : effective_args) argv.push_back(value.data());

    spdlog::info("Connect MLA-RT with args: [{}]", fmt::join(effective_args, ", "));
    try {
        // LLiMa is a throughput workload. Keep latency-sensitive vision
        // processes at the platform default priority above it. MLA_CTX_PRIORITY
        // can override this request before the first connection.
        mla_ctx_cfg cfg{};
        cfg.fields = MLA_CTX_CFG_GROUP_PRIO;
        cfg.group_prio = 10;
        state.handle = mla_get_handle_cfg(
            static_cast<int>(argv.size()), argv.data(), &cfg
        );
    } catch (const std::exception& error) {
        throw std::runtime_error(fmt::format("Failed to connect MLA-RT: {}", error.what()));
    }
    if (!state.handle) throw std::runtime_error("Failed to connect MLA-RT");

    mla_ctx_cfg applied_cfg{};
    const int cfg_rc = mla_get_ctx_cfg(state.handle, &applied_cfg);
    if (cfg_rc != 0) {
        mla_free_handle(state.handle);
        state.handle = nullptr;
        throw std::runtime_error(fmt::format(
            "MLA-RT failed to read back context priority: rc={} ({})",
            cfg_rc, std::strerror(cfg_rc < 0 ? -cfg_rc : cfg_rc)
        ));
    }
    ++state.connection_generation;
    spdlog::info("MLA-RT context group priority: {}", applied_cfg.group_prio);
}

void disconnect_mla_rt() {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    for (auto& model : state.models) {
        if (model) {
            mla_free_model(model);
            model = nullptr;
        }
    }
    queued_runs.clear();
    queued_run_count = 0;
    for (const auto& weak : state.programs) {
        if (auto program = weak.lock()) {
            program->queued_runs = 0;
            program->unload_requested = false;
            program->active_reloc.reset();
            program->neutral_reloc.reset();
        }
    }
    state.imported_buffers.clear();
    for (const auto id : state.failed_buffer_releases) {
        const int rc = mla_release_dmabuf(state.handle, id);
        if (rc != 0) spdlog::error("MLA-RT DMA import release retry failed: id={}, rc={}", id, rc);
    }
    state.failed_buffer_releases.clear();
    if (state.handle) {
        mla_free_handle(state.handle);
        state.handle = nullptr;
    }
}

MlaModelWithBuffer::MlaModelWithBuffer(
    std::filesystem::path model_path,
    std::vector<MlaBufferSlice> ifms,
    std::vector<MlaBufferSlice> ofms
) : _program(RuntimeContext::GetInstance().reserve(std::move(model_path))),
    _ifms(std::move(ifms)), _ofms(std::move(ofms)) {}

void MlaModelWithBuffer::load() {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    require_handle();
    const auto index = _program->index;
    if (state.models[index]) return;
    state.models[index] = mla_load_model(state.handle, state.paths[index].c_str());
    if (!state.models[index]) {
        throw std::runtime_error(fmt::format(
            "MLA-RT failed to load model: {}", state.paths[index]
        ));
    }
    spdlog::info("Loaded model: {}", state.paths[index]);
}

void MlaModelWithBuffer::free() {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    _program->unload();
}

void MlaModelWithBuffer::run(
    std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
    std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr
) {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    load();
    _refresh_reloc();
    _program->activate_relocation(_relocation);
    LogInputsAndOutputs("ifm", ifm_map_ptr);

    std::vector<mla_tensor> ifms;
    std::vector<mla_tensor> ofms;
    make_bindings(_ifms, ifm_map_ptr, "IFM", ifms);
    make_bindings(_ofms, ofm_map_ptr, "OFM", ofms);
    mla_job_h job = nullptr;
    int rc = mla_submit_async(
        GetModelFor(_program->index),
        static_cast<int>(ifms.size()), ifms.data(),
        static_cast<int>(ofms.size()), ofms.data(),
        &job
    );
    if (rc != 0) {
        throw std::runtime_error(fmt::format(
            "MLA-RT submit failed for {}: rc={} ({})",
            GetPathFor(_program->index), rc, std::strerror(rc < 0 ? -rc : rc)
        ));
    }
    uint64_t tile_us = 0;
    uint64_t submit_to_reap_us = 0;
    rc = mla_wait(job, &tile_us, &submit_to_reap_us);
    if (rc != 0) {
        throw std::runtime_error(fmt::format(
            "MLA-RT wait failed for {}: rc={} ({})",
            GetPathFor(_program->index), rc, std::strerror(rc < 0 ? -rc : rc)
        ));
    }
    if (_profile) {
        spdlog::info(
            "MLA-RT run {}: tile={} us, submit-to-reap={} us",
            GetPathFor(_program->index), tile_us, submit_to_reap_us
        );
    }
    LogInputsAndOutputs("ofm", ofm_map_ptr);
}

void MlaModelWithBuffer::add_to_queue(
    std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
    std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr
) {
    if (!_enable_queue) {
        run(ifm_map_ptr, ofm_map_ptr);
        return;
    }
    auto& state = GetRuntimeState();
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

void MlaModelWithBuffer::discard_queue() {
    queued_runs.clear();
    queued_run_count = 0;
}

void MlaModelWithBuffer::run_queue() {
    if (!_enable_queue || queued_run_count == 0) return;
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    const std::size_t run_count = queued_run_count;
    queued_run_count = 0;
    const auto queue_start = std::chrono::steady_clock::now();
    uint64_t total_tile_us = 0;
    constexpr std::size_t queue_ahead_depth = 256;
    std::deque<std::pair<mla_job_h, std::size_t>> inflight;
    std::size_t next = 0;
    std::string first_error;

    // Submit the complete model sequence before reaping, matching MLA-RT's
    // legacy pipelined multi-model behavior while retaining one kernel
    // scheduling boundary per model. The public async pool is capped at 256;
    // longer queues advance as completed slots become available.
    while (next < run_count || !inflight.empty()) {
        while (first_error.empty() && next < run_count &&
               inflight.size() < queue_ahead_depth) {
            const auto& queued = queued_runs[next];
            if (queued.connection_generation != state.connection_generation) {
                first_error = "Queued MLA run belongs to a closed connection";
                break;
            }
            mla_model_p model = GetModelFor(queued.program->index);
            if (!model) {
                first_error = fmt::format(
                    "MLA model was released before queued execution: {}",
                    GetPathFor(queued.program->index)
                );
                break;
            }
            if (queued.program->active_reloc != queued.relocation) {
                // The driver rejects relocation changes on a model with pending
                // jobs. Finish this batch before starting the next adapter.
                if (std::ranges::any_of(inflight, [&](const auto& job) {
                        return job.second == queued.program->index;
                    })) break;
                try {
                    queued.program->activate_relocation(queued.relocation);
                } catch (const std::exception& error) {
                    first_error = error.what();
                    break;
                }
            }
            mla_job_h job = nullptr;
            int rc = mla_submit_async(
                model,
                static_cast<int>(queued.ifms.size()), queued.ifms.data(),
                static_cast<int>(queued.ofms.size()), queued.ofms.data(),
                &job
            );
            if (rc != 0) {
                first_error = fmt::format(
                    "MLA-RT queued submit failed for {}: rc={} ({})",
                    GetPathFor(queued.program->index), rc,
                    std::strerror(rc < 0 ? -rc : rc)
                );
                break;
            }
            inflight.emplace_back(job, queued.program->index);
            ++next;
        }

        if (inflight.empty()) break;
        const auto [job, model_index] = inflight.front();
        inflight.pop_front();
        uint64_t tile_us = 0;
        const int rc = mla_wait(job, &tile_us, nullptr);
        if (rc != 0 && first_error.empty()) {
            first_error = fmt::format(
                "MLA-RT queued wait failed for {}: rc={} ({})",
                GetPathFor(model_index), rc, std::strerror(rc < 0 ? -rc : rc)
            );
        }
        total_tile_us += tile_us;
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

std::shared_ptr<const RuntimeRelocation> MlaModelWithBuffer::_prepare_reloc(
    const std::map<std::string, MlaBuffer*>& buffers, bool complete_sections
) {
    if (buffers.empty()) return {};
    load();
    const auto lengths = mla_get_ifm_ofm_len_vector(GetModelFor(_program->index)).reloc_len_array;
    if (lengths.size() != buffers.size())
        throw std::invalid_argument(fmt::format("Relocation count for {} is {}, model expects {}",
                                                GetPathFor(_program->index), buffers.size(), lengths.size()));
    auto binding = std::make_shared<RuntimeRelocation>();
    auto neutral = _program->neutral_reloc ? nullptr : std::make_shared<RuntimeRelocation>();
    auto add_port = [&](RuntimeRelocation& reloc, MlaBuffer& buffer, size_t size) {
        const auto& lease = import_buffer(&buffer);
        reloc.ports.push_back({lease->id, 0, buffer.get_buf_addr_offset(), size});
        reloc.imports.push_back(lease);
    };
    for (const auto& [name, buffer] : buffers) {
        const auto size = lengths[binding->ports.size()];
        if (!buffer || size <= 0 || buffer->get_allocation_size() < static_cast<size_t>(size))
            throw std::invalid_argument(fmt::format("Relocation {} for {} needs {} bytes",
                                                    name, GetPathFor(_program->index), size));
        if (complete_sections && buffer->get_num_elems() * buffer->get_elem_size() != static_cast<size_t>(size))
            throw std::invalid_argument(fmt::format("LoRA tensor {} must contain exactly {} bytes for {}",
                                                    name, size, GetPathFor(_program->index)));
        add_port(*binding, *buffer, size);
        if (neutral) {
            MlaBuffer zero(name + "_neutral", {static_cast<size_t>(size)}, "int8", false);
            zero.allocate();
            zero.clear();
            add_port(*neutral, zero, size);
        }
    }
    binding->neutral = neutral ? std::move(neutral) : _program->neutral_reloc;
    return binding;
}

void MlaModelWithBuffer::_refresh_reloc() {
    if (_relocation && _relocation->imports.front()->connection_generation != GetRuntimeState().connection_generation)
        _relocation = _prepare_reloc(_reloc_buffers);
}

void MlaModelWithBuffer::update_reloc(const std::map<std::string, MlaBuffer*>& buffers) {
    if (buffers.empty()) return;
    std::lock_guard lock(GetRuntimeState().execution_mutex);
    auto desired = buffers;
    auto binding = _prepare_reloc(desired);
    _program->activate_relocation(binding);
    _reloc_buffers.swap(desired);
    _relocation = std::move(binding);
}

void MlaModelWithBuffer::reset_reloc() {
    std::lock_guard lock(GetRuntimeState().execution_mutex);
    _program->activate_relocation(nullptr);
    _reloc_buffers.clear();
    _relocation.reset();
}

void MlaModelWithBuffer::load_all_models(std::optional<std::filesystem::path> relative_dir) {
    load_all_models(std::move(relative_dir), nullptr);
}

void MlaModelWithBuffer::load_all_models(
    std::optional<std::filesystem::path> relative_dir,
    FileProvider* files
) {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    require_handle();

    // Deferred assets require serial fetch -> load -> evict, not batch loading.
    const bool must_pull = files != nullptr && files->PullsFiles();
    if (!_disable_parallel_load && !must_pull) {
        std::map<std::filesystem::path, uint16_t> batch_paths;
        for (const auto& [path, index] : state.path_to_index) {
            if (!state.models[index] && !state.programs[index].expired()
                && PathMatchesFamily(path, relative_dir)) {
                if (batch_paths.size() > std::numeric_limits<uint16_t>::max()) {
                    throw std::overflow_error("MLA model batch exceeds MLA-RT index range");
                }
                batch_paths.emplace(path, static_cast<uint16_t>(batch_paths.size()));
            }
        }
        if (!batch_paths.empty()) {
            std::vector<mla_model_p> batch_models(batch_paths.size(), nullptr);
            mla_load_model_multi(state.handle, batch_paths, batch_models, std::nullopt);
            // Retain every successful handle before reporting a partial batch failure.
            // Program leases then release all partial results during constructor unwinding.
            for (const auto& [path, batch_index] : batch_paths) {
                state.models[state.path_to_index.at(path)] = batch_models[batch_index];
            }
            for (const auto& [path, batch_index] : batch_paths) {
                auto model = batch_models[batch_index];
                if (!model) {
                    throw std::runtime_error(fmt::format(
                        "MLA-RT bulk load failed for model: {}", path
                    ));
                }
                spdlog::info("Loaded model: {}", path);
            }
        }
        return;
    }

    for (const auto& [path, index] : state.path_to_index) {
        if (state.models[index] || state.programs[index].expired()
            || !PathMatchesFamily(path, relative_dir)) continue;
        if (files) files->fetch(path);           // pull over PCIe (no-op on disk)
        state.models[index] = mla_load_model(state.handle, path.c_str());
        if (!state.models[index]) {
            // Leave the fetched file in place for debugging on failure.
            throw std::runtime_error(fmt::format("MLA-RT failed to load model: {}", path));
        }
        if (files) files->evict(path);           // delete disk copy (no-op on disk)
        spdlog::info("Loaded model: {}", path);
    }
}

void MlaModelWithBuffer::free_all_models(
    std::optional<std::filesystem::path> relative_dir
) {
    auto& state = GetRuntimeState();
    std::lock_guard execution_lock(state.execution_mutex);
    for (std::size_t i = 0; i < state.models.size(); ++i) {
        if (!state.models[i] || !PathMatchesFamily(state.paths[i], relative_dir)) continue;
        if (auto program = state.programs[i].lock()) {
            program->unload();
        } else {
            // The final lease's destructor may still be waiting on this mutex.
            mla_free_model(state.models[i]);
            state.models[i] = nullptr;
        }
    }
}

void MlaModelWithBuffer::_record_cache_bindings(
    std::map<std::string, std::vector<MlaBuffer**>>& bindings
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

void MlaModelWithBuffer::_bind_ifm(
    uint8_t index,
    MlaBuffer* buffer,
    std::initializer_list<uint32_t> begins
) {
    _ifms.at(index)._bind(buffer, begins);
}

void MlaModelWithBuffer::_bind_ofm(
    uint8_t index,
    MlaBuffer* buffer,
    std::initializer_list<uint32_t> begins
) {
    _ofms.at(index)._bind(buffer, begins);
}

void MlaModelWithBuffer::LogInputsAndOutputs(
    const std::string& name,
    std::map<uint8_t, MlaBufferSlice>* fm_map_ptr
) {
    if (!_print_inouts && !_save_inouts) return;
    auto& defaults = name == "ifm" ? _ifms : _ofms;
    validate_override_indices(fm_map_ptr, defaults.size(), name.c_str());
    for (std::size_t i = 0; i < defaults.size(); ++i) {
        const auto& slice = GetEffectiveSlice(defaults, fm_map_ptr, i);
        MlaBuffer* buffer = GetEffectiveBuffer(defaults, slice, i);
        const auto view = materialize_view(buffer, slice);

        if (_print_inouts) {
            std::ostringstream output;
            output << GetPathFor(_program->index) << '\n' << name << i << ' ' << view;
            spdlog::info("{}", output.str());
        }
        if (_save_inouts) {
            const auto directory = std::filesystem::path(_save_inout_dir)
                / GetPathFor(_program->index).stem() / fmt::format("{}{}", name, i);
            std::filesystem::create_directories(directory);
            const auto file = directory / fmt::format("{}.bin", count_regular_files(directory));
            view.WriteToFile(file);
        }
    }
}

}
}
