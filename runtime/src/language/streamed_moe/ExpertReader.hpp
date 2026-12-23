#pragma once

// Reads one batch of expert records at a time with a pool of threads (FetchFunction: the expert
// source, PcieExpertTransport or NvmeExpertSource). A thread fetches either up to
// records_per_request whole records, or one part of one record: when a batch has fewer records
// than threads and the source allows parts (max_parts > 1), each record is split into parts read
// by different threads, so a single miss is not limited to one read in flight. start() returns at
// once; wait() blocks for the whole batch and wait_for(i) until request i has fully landed.

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "language/streamed_moe/ExpertRecords.hpp"

namespace simaai::llima
{

    class MlaBuffer;

    class ExpertReader
    {
    public:

        // Where a record lands: its physical address (sources that DMA into it) and its cache slab
        // and byte offset in it (sources that copy into it).
        struct Request
        {
            ExpertKey key;
            uint64_t phys   = 0;
            uint32_t entry  = 0; // cache entry, for on_done
            MlaBuffer* slab = nullptr;
            uint64_t offset = 0;
        };
        // Fetches part `part` of `num_parts` of each request and blocks until it has landed
        // (num_parts is 1 unless the reader was given max_parts > 1).
        using FetchFunction =
            std::function<void(std::span<const Request>, uint32_t part, uint32_t num_parts, bool urgent)>;
        // Called on a reader thread once a request has landed (landed) or failed; may throw.
        using DoneFunction = std::function<void(const Request&, bool landed)>;

        // max_parts: most parts a record is split into (1: whole records only).
        ExpertReader(FetchFunction fetch,
                     uint32_t threads,
                     uint32_t records_per_request,
                     DoneFunction on_done = {},
                     uint32_t max_parts   = 1);
        ~ExpertReader();
        ExpertReader(const ExpertReader&)            = delete;
        ExpertReader& operator=(const ExpertReader&) = delete;

        // Demand reads: served ahead of read-ahead by sources that order requests.
        void set_urgent(bool urgent) { urgent_ = urgent; }
        // Starts reading requests; they must stay alive until wait() returns. One batch at a time.
        void start(std::span<const Request> requests);
        // Wait for the batch, or for request `index` of it; throw if a read of the batch (or that
        // request) failed.
        void wait();
        void wait_for(size_t index);
        // Waits for the batch and ignores its errors (their entries were emptied).
        void wait_quietly();
        void read(std::span<const Request> requests)
        {
            start(requests);
            wait();
        }

    private:

        void run_worker();

        FetchFunction fetch_;
        DoneFunction on_done_;
        uint32_t records_per_request_;
        uint32_t max_parts_;
        bool urgent_ = false;
        std::mutex mutex_;
        std::condition_variable work_ready_;
        std::condition_variable work_done_;
        std::span<const Request> batch_;
        // Work items of the batch: runs of up to records_per_request_ records (parts_ == 1), or
        // one part of one record.
        uint32_t parts_   = 1;
        size_t num_items_ = 0;
        size_t next_      = 0;
        size_t remaining_ = 0;             // records not fully landed
        std::vector<uint32_t> parts_left_; // per request
        std::vector<uint8_t> failed_;      // per request: a part failed
        std::vector<bool> landed_;
        uint64_t generation_ = 0;
        bool stop_           = false;
        std::string error_;
        std::vector<std::thread> threads_;
    };

} // namespace simaai::llima
