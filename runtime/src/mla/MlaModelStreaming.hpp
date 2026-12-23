#pragma once

// Private MLA execution extensions used by streamed MoE (language/streamed_moe): template instances with
// their own relocation, port-ordered relocation binding, and jobs left in flight across calls.
// Not part of the installed API.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "MlaModel.hpp"

namespace simaai::llima
{

    // MLA job path counters since process start (all threads), for streamed-MoE stats. Jobs and
    // device time are always counted; host times only after set_host_timing(true).
    struct MlaHostCounters
    {
        uint64_t jobs           = 0; // jobs submitted
        uint64_t submit_ns      = 0; // submitting queued runs, excluding the reaps done to make room
        uint64_t extents_ns     = 0; // ... of which Runner prepareExtents()
        uint64_t runner_ns      = 0; // ... of which Runner submit()
        uint64_t idle_jobs      = 0; // jobs submitted with no job of the queue in flight
        uint64_t idle_runner_ns = 0; // ... their Runner submit() time
        uint64_t reap_ns        = 0; // reaping jobs: the wait and the release of each run
        uint64_t wait_ns        = 0; // ... of which waiting for the job (wait())
        uint64_t tile_us        = 0; // MLA device time of the reaped jobs

        [[nodiscard]] MlaHostCounters operator-(const MlaHostCounters& start) const
        {
            return { jobs - start.jobs,           submit_ns - start.submit_ns, extents_ns - start.extents_ns,
                     runner_ns - start.runner_ns, idle_jobs - start.idle_jobs, idle_runner_ns - start.idle_runner_ns,
                     reap_ns - start.reap_ns,     wait_ns - start.wait_ns,     tile_us - start.tile_us };
        }
    };

    struct MlaModelStreamingAccess
    {
        // A binding of model_path; instance > 0 loads its own copy of the ELF, whose relocation is
        // independent of the other instances (MLA-RT shares identical sections between copies).
        static MlaModelWithBuffer create_instance(const std::filesystem::path& model_path,
                                                  std::vector<MlaBufferSlice> ifms,
                                                  std::vector<MlaBufferSlice> ofms,
                                                  uint32_t instance);
        // Binds the relocation ports in port order and applies them now (off the submission
        // path). No queued or running job may use the model.
        static void bind_relocation(MlaModelWithBuffer& model, std::span<const MlaRelocBinding> ports);
        // Submits the calling thread's queued runs and returns; at most `outstanding` jobs stay
        // in flight (the oldest are reaped to make room). Jobs run in submission order.
        static void submit_queue(std::size_t outstanding);
        // Submits, then reaps all but the last `keep` jobs.
        static void run_queue_keep_last(std::size_t keep, std::size_t outstanding);
        // Reaps every job in flight.
        static void wait_queue();
        static void set_host_timing(bool enabled);
        [[nodiscard]] static MlaHostCounters get_host_counters();
    };

} // namespace simaai::llima
