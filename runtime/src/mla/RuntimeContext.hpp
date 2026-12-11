#pragma once

// Backend ownership stays private; model wrappers own bindings and lease programs.
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <simaai/runtime/backends/mla.h>
#include <unordered_map>
#include <vector>

#include "mla/ElfPortOrder.hpp"

namespace simaai::llima
{

    namespace runner = ::simaai::neat::processmla;
    class RuntimeContext;
    class MlaBuffer;
    // Tracks one imported DMA buffer and the MLA connection that imported it.
    struct RuntimeBufferImport
    {
        runner::DirectMlaImport import;
        uint64_t connection_generation;
    };
    // Buffer addresses applied to a program's relocatable sections.
    // Keeps the corresponding DMA-buffer imports alive while that relocation is used.
    struct RuntimeRelocation
    {
        std::vector<runner::DirectMlaExtent> ports;
        std::vector<std::shared_ptr<RuntimeBufferImport>> imports;
        // The zero binding that restores the base model.
        std::shared_ptr<const RuntimeRelocation> neutral;
    };
    // Shared native program and relocation state.
    // Unloading is deferred while queued runs still retain the program.
    struct RuntimeProgram
    {
        RuntimeContext* context;
        size_t index;
        ~RuntimeProgram();
        void activate_relocation(const std::shared_ptr<const RuntimeRelocation>& desired);
        void unload();
        size_t queued_runs    = 0;
        bool unload_requested = false;
        std::shared_ptr<const RuntimeRelocation> neutral_reloc;
        std::shared_ptr<const RuntimeRelocation> active_reloc; // Null selects the base model.
        bool relocation_unknown = false;                       // A failed update left either binding in effect.
    };

    // One fixed submission lane; every lane is idle whenever execution_mutex is free.
    struct RuntimeSlot
    {
        runner::DirectMlaJob job { runner::DirectMlaCollection::Caller };
        runner::DirectMlaPreparedBinding binding;
        // Imports this lane's binding or job may still hold since it was last rebuilt.
        std::vector<const runner::DirectMlaImport*> imports;
        size_t model_index = 0;
        // A released lane holds no job and is rebuilt before its next submission.
        bool released = false;
    };

    // Tracks the MLA connection, loaded programs and imported buffers for the process.
    // Its mutex prevents hardware calls and registry updates from running at the same time.
    class RuntimeContext
    {
    public:

        // Lanes in the submission ring, MLA-RT's per-connection job limit. A queue's job i takes
        // lane i every step, so a lane keeps the binding and imports of one job.
        static constexpr size_t RunnerQueueDepth = 256;
        // Jobs LLiMa keeps outstanding at once. MLA-RT runs a context's jobs in submit order, so
        // another workload's job waits behind at most this many.
        static constexpr size_t MaxOutstandingJobs = 4;
        static_assert(MaxOutstandingJobs <= RunnerQueueDepth);
        // The largest timeout Runner accepts, so a job waits without a deadline.
        static constexpr uint32_t RunnerJobTimeoutMs = std::numeric_limits<uint32_t>::max();
        static RuntimeContext& get_instance();
        std::shared_ptr<RuntimeProgram> reserve(std::filesystem::path path);
        // Serializes MLA calls and the program/import ownership registry.
        std::recursive_mutex execution_mutex;
        std::unique_ptr<runner::DirectMlaContext> lease;
        std::map<std::filesystem::path, size_t> path_to_index;
        std::vector<std::filesystem::path> paths;
        std::vector<std::unique_ptr<runner::DirectMlaModel>> models;
        // Per program, the ELF's binding order of its ports, read when the program loads; Runner binds
        // positionally in this order.
        std::vector<ElfPortOrder> port_orders;
        std::vector<std::weak_ptr<RuntimeProgram>> programs;
        std::vector<RuntimeSlot> ring;
        size_t ring_ports = 0;
        // Set for the process lifetime once a job's retirement is unknown; such a
        // job pins the MLA connection and can never be reaped or destroyed.
        bool retirement_unknown = false;
        // Queued work and imports can only be released on their original connection.
        uint64_t connection_generation = 0;
        // Allocation identity follows storage when recurrent state swaps buffers.
        std::unordered_map<uint64_t, std::shared_ptr<RuntimeBufferImport>> imported_buffers;
        // The last non-empty run_queue(): jobs, summed MLA tile time and wall time from first submit to
        // last wait. Phase timing resets it under execution_mutex before each queue it measures.
        struct QueueStats
        {
            size_t jobs        = 0;
            uint64_t tile_us   = 0;
            uint64_t wall_us   = 0;
            uint64_t submit_us = 0; // Host time preparing and submitting jobs (binding checks, DMA-BUF lookups).
            uint64_t reap_us   = 0; // Summed per-job submit-to-reap time that Runner reports.
        } last_queue;
        // Zeroed allocation that every zero relocation port reads at offset 0; those relocations own it.
        std::weak_ptr<RuntimeBufferImport> zero_import;
        size_t zero_bytes = 0;
    };

} // namespace simaai::llima
