#pragma once

// Streamed Mixture-of-Experts runtime support (MixtureOfExpertsConfig::streamed_experts).
//
// Expert weights live on storage as fixed-size records written by
// sima_lmm/host/gen_expert_blobs.py: layer_<L>.bin holds num_experts records, each holding the
// expert template's reloc sections in reloc order. At run time:
//   - ExpertCache keeps recently used records in a few large MLA buffers (slabs) under a byte
//     budget, evicting least-recently-used records. One dma-buf per slab, not per record:
//     a process can hold only about as many dma-bufs as open file descriptors.
//   - ExpertStore reads missing records with a thread pool. O_DIRECT cannot target the MLA
//     carve-out (no struct pages, EFAULT), so each thread reads into an aligned host bounce
//     buffer and copies into the slab.
//   - ExpertSlotPool caches relocation bindings. Runner owns the shared template
//     program and holds the selected bindings until each queued job completes.

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "MlaBuffer.hpp"
#include "MlaModel.hpp"
#include "language/ExpertRequantize.hpp"

namespace simaai::llima
{

    struct ExpertSection
    {
        std::string name;
        uint64_t offset = 0; // inside a record
        uint64_t size   = 0;
    };

    struct ExpertIndex
    {
        std::filesystem::path dir;
        uint32_t num_layers  = 0;
        uint32_t num_experts = 0;
        uint32_t num_tokens  = 1;
        uint64_t record_size = 0;
        struct RecordCopy
        {
            uint64_t source = 0, destination = 0, size = 0;
            bool operator==(const RecordCopy&) const = default;
        };
        // Optional byte-preserving layout conversion from existing on-disk records.
        uint64_t source_record_size = 0;
        std::vector<RecordCopy> record_copies;
        std::filesystem::path requantize_config;
        std::shared_ptr<const ExpertRequantizer> requantizer;
        uint64_t alignment = 4096;
        std::vector<ExpertSection> sections;            // reloc order
        std::vector<std::filesystem::path> layer_files; // indexed by layer

        static ExpertIndex load(const std::filesystem::path& dir);
    };

    // Identifies one routed expert.
    struct ExpertKey
    {
        uint32_t layer                          = 0;
        uint32_t expert                         = 0;
        bool operator==(const ExpertKey&) const = default;
    };

    class ExpertCache
    {
    public:

        // Allocate slabs for the requested capacity, rounded down to whole records.
        ExpertCache(const ExpertIndex& index, uint64_t capacity_bytes, uint64_t slab_bytes);

        struct Entry
        {
            MlaBuffer* slab       = nullptr;
            uint64_t offset       = 0;  // record offset in the slab
            int64_t key           = -1; // layer * num_experts + expert, -1 when empty
            uint64_t last_use     = 0;
            uint64_t pinned_epoch = 0;
        };

        // Returns the entry holding key, or claims an evictable entry and reports miss = true;
        // the caller must fill it before use. Entries acquired in the current or the previous
        // batch are never evicted, so the next batch can be read while the current one runs.
        // low_priority (prefetch): a filled entry starts as the least recently used, so a
        // misprediction is evicted first once unpinned; a hit is not promoted. The prediction
        // thread and the main thread may call acquire/contains/begin_batch concurrently.
        uint32_t acquire(ExpertKey key, bool& miss, bool low_priority = false);
        void begin_batch()
        {
            std::lock_guard lock(mutex_);
            ++epoch_;
        }
        Entry& entry(uint32_t id) { return entries_.at(id); }
        uint32_t num_entries() const { return static_cast<uint32_t>(entries_.size()); }
        bool contains(ExpertKey key) const
        {
            std::lock_guard lock(mutex_);
            return entry_of_key_.at(static_cast<size_t>(record_index(key))) >= 0;
        }
        // Entries stay unevictable for this many batches after their last acquire (default 2:
        // the current and the previous batch). Two-layer-ahead prefetch needs 3.
        void set_pin_batches(uint32_t n) { pin_batches_ = std::max<uint32_t>(n, 1); }
        uint64_t hits() const { return hits_; }
        uint64_t misses() const { return misses_; }

    private:

        int64_t record_index(ExpertKey key) const
        {
            return static_cast<int64_t>(key.layer) * index_.num_experts + key.expert;
        }
        const ExpertIndex& index_;
        std::vector<std::unique_ptr<MlaBuffer>> slabs_;
        std::vector<Entry> entries_;
        std::vector<int32_t> entry_of_key_; // key -> entry id or -1
        uint64_t clock_             = 0;
        uint64_t epoch_             = 1;
        uint64_t hits_              = 0;
        uint64_t misses_            = 0;
        uint32_t pin_batches_       = 2;
        uint32_t protected_records_ = 0;
        mutable std::mutex mutex_;
    };

    class ExpertStore
    {
    public:

        ExpertStore(const ExpertIndex& index, uint32_t io_threads);
        ~ExpertStore();
        ExpertStore(const ExpertStore&)            = delete;
        ExpertStore& operator=(const ExpertStore&) = delete;

        struct Request
        {
            ExpertKey key;
            ExpertCache::Entry* entry;
        };
        // Reads every request into its entry (parallel across io_threads) and flushes the
        // written slab ranges for the MLA. Blocks until all reads finish.
        void read(std::span<const Request> requests)
        {
            start(requests);
            wait();
        }
        // Asynchronous form: start() returns at once, wait() blocks until the batch is done.
        // The store owns a copy of the active batch until all workers finish.
        void start(std::span<const Request> requests);
        void wait();
        // Blocks until request `index` of the current batch is read (and flushed).
        void wait_for(size_t index);

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    class ExpertSlotPool
    {
    public:

        // template_elf: the expert template for one token width. ifms/ofms: its default
        // bindings (norm_hidden, weight, acc) -> (acc_out); callers override per job.
        ExpertSlotPool(const ExpertIndex& index,
                       const std::filesystem::path& template_elf,
                       uint32_t num_slots,
                       const std::vector<MlaBufferSlice>& ifms,
                       const std::vector<MlaBufferSlice>& ofms);

        uint32_t num_slots() const { return static_cast<uint32_t>(slots_.size()); }
        // Slot bound to entry_id, rebinding the least-recently-used slot not used in the current
        // batch if needed. Throws if every slot is already used in this batch.
        MlaModelWithBuffer& slot_for(uint32_t entry_id, ExpertCache& cache);
        void begin_batch() { ++epoch_; }
        uint64_t rebinds() const { return rebinds_; }
        uint64_t rebind_ns() const { return rebind_ns_; }

    private:

        struct Slot
        {
            std::unique_ptr<MlaModelWithBuffer> model;
            int64_t entry_id    = -1;
            uint64_t used_epoch = 0;
            std::list<uint32_t>::iterator lru; // position in lru_ (front = most recent)
        };
        const ExpertIndex& index_;
        std::vector<Slot> slots_;
        std::list<uint32_t> lru_;                              // slot ids, most recent first
        std::unordered_map<uint32_t, uint32_t> slot_of_entry_; // cache entry -> bound slot
        uint64_t clock_     = 0;
        uint64_t epoch_     = 1;
        uint64_t rebinds_   = 0;
        uint64_t rebind_ns_ = 0;
    };

    // Fused decode template: all top_k routed experts of a layer in one job. Slot j's reloc sections
    // are the single template's sections with "experts.0." renamed "experts.<j>.", so every slot uses
    // the same record layout and any cache entry can be bound to any slot. The queued job retains
    // its bindings until Runner has finished using the shared program.
    class FusedExpertTemplate
    {
    public:

        FusedExpertTemplate(const ExpertIndex& index,
                            const std::filesystem::path& template_elf,
                            uint32_t num_slots,
                            uint32_t num_instances,
                            const std::vector<MlaBufferSlice>& ifms,
                            const std::vector<MlaBufferSlice>& ofms);

        uint32_t num_slots() const { return num_slots_; }
        // Instance bound to entry_ids[j] in slot j (entry_ids.size() == num_slots()).
        MlaModelWithBuffer& bind(std::span<const uint32_t> entry_ids, ExpertCache& cache);
        uint64_t rebinds() const { return rebinds_; }
        uint64_t rebind_ns() const { return rebind_ns_; }

    private:

        struct Port
        {
            uint32_t slot   = 0;
            uint64_t offset = 0; // inside a record
            uint64_t size   = 0;
        };
        uint32_t num_slots_ = 0;
        std::map<std::string, Port> ports_; // in reloc port order (sorted fused section names)
        std::vector<std::unique_ptr<MlaModelWithBuffer>> instances_;
        uint32_t next_      = 0;
        uint64_t rebinds_   = 0;
        uint64_t rebind_ns_ = 0;
    };

    // The compiler tiles the template per token width, so each width has its own record set in
    // <dir>/n<N>/ and its own cache, reader and slot pool.
    //
    // Runtime knobs (environment):
    //   SIMA_LLIMA_EXPERT_DIR          record directory (default <model>/expert_files)
    //   SIMA_LLIMA_EXPERT_CACHE_BYTES  decode (n1) expert cache budget (default: every record)
    //   SIMA_LLIMA_EXPERT_PREFILL_CACHE_BYTES
    //                                  prefill expert cache budget (default 256 MiB: prefill hits
    //                                  ~0% because each prompt touches thousands of experts once,
    //                                  so the bytes are better spent on the decode cache)
    //   SIMA_LLIMA_EXPERT_SLAB_BYTES   slab size (default 256 MiB)
    //   SIMA_LLIMA_EXPERT_IO_THREADS   storage read threads (default 8: measured on dvt57, 8 beat 4
    //                                  for prefill throughput; 12 gave no further gain)
    //   SIMA_LLIMA_EXPERT_SLOTS        cached decode bindings (default: one per decode cache entry)
    //   SIMA_LLIMA_EXPERT_PREFETCH_TOPK
    //                                  next-layer experts predicted and prefetched per decode layer
    //                                  (default 10; 0 disables; needs router_gates.bin)
    //   SIMA_LLIMA_EXPERT_PREFETCH_AHEAD
    //                                  decode layers predicted ahead: 1 = next layer (default),
    //                                  2 = also the layer after it (earlier reads, more mispredictions)
    //   SIMA_LLIMA_EXPERT_PREFETCH_LOW_PRIORITY
    //                                  1 (default): prefetched records enter the cache as least
    //                                  recently used, so mispredictions do not displace used records
    //   SIMA_LLIMA_EXPERT_PREFILL_SLOTS
    //                                  cached prefill bindings (at least one per job in a batch)
    //   SIMA_LLIMA_EXPERT_FUSED        1: decode runs each layer's top_k experts as one job on the fused
    //                                  template, if its ELF is deployed (default 0). Measured slower
    //                                  on dvt57 (80B: 7.0 vs 8.6 tok/s): MLA time only drops 88.6 ->
    //                                  85.7 ms/token, while rebinding its 60 reloc sections costs
    //                                  ~470 us per layer. Ignored with SIMA_LLIMA_EXPERT_MIN_WEIGHT.
    //   SIMA_LLIMA_EXPERT_PREFILL_BATCH
    //                                  experts per prefill queue flush (default 32)
    struct ExpertStreamingOptions
    {
        std::filesystem::path dir;
        uint64_t cache_bytes         = 0;
        uint64_t prefill_cache_bytes = 256ull << 20;
        uint64_t slab_bytes          = 256ull << 20;
        uint32_t io_threads          = 8;
        uint32_t slots               = 0;
        uint32_t prefill_slots       = 0;     // 0 = one per prefill cache entry (bind once)
        uint32_t prefill_batch       = 32;    // SIMA_LLIMA_EXPERT_PREFILL_BATCH: experts per prefill flush
        bool fused                   = false; // SIMA_LLIMA_EXPERT_FUSED: one decode job per layer
        uint32_t prefetch_topk       = 10;    // SIMA_LLIMA_EXPERT_PREFETCH_TOPK, 0 disables prefetch
        uint32_t prefetch_ahead      = 1;     // SIMA_LLIMA_EXPERT_PREFETCH_AHEAD
        uint32_t prefetch_io_threads = 0;     // SIMA_LLIMA_EXPERT_PREFETCH_IO_THREADS (0 = io_threads)
        bool prefetch_low_priority   = true;  // SIMA_LLIMA_EXPERT_PREFETCH_LOW_PRIORITY

        static ExpertStreamingOptions from_env(const std::filesystem::path& default_dir, uint32_t top_k);
    };

    // Predicts the next layer's experts from the current layer's normalized hidden state with the
    // next layer's router weights (router_gates.bin beside the decode records: num_layers x
    // num_experts x hidden BF16, from the source checkpoint). Consecutive layers see similar hidden
    // states, so the predicted experts can be read from storage while the current layer runs.
    class ExpertPredictor
    {
    public:

        // Returns nullptr when the gate file is absent.
        static std::unique_ptr<ExpertPredictor>
        load(const std::filesystem::path& file, uint32_t num_layers, uint32_t num_experts, uint32_t hidden);
        // Top-k expert indices of `layer` for hidden state x (length hidden).
        std::vector<uint32_t> predict(uint32_t layer, std::span<const float> x, uint32_t k) const;

    private:

        uint32_t num_layers_  = 0;
        uint32_t num_experts_ = 0;
        uint32_t hidden_      = 0;
        // INT8 gates with one scale per expert row: ranking needs only approximate scores, and
        // the CPU's memory bandwidth (not compute) bounds the per-layer product.
        std::vector<int8_t> gates_;     // [layer][expert][hidden]
        std::vector<float> row_scales_; // [layer][expert]
    };

    // Counters for one phase (prefill or decode) of streamed MoE, printed with SIMA_LLIMA_EXPERT_STATS.
    struct ExpertPhaseStats
    {
        uint64_t layers                 = 0; // router calls
        uint64_t expert_jobs            = 0;
        uint64_t hits                   = 0;
        uint64_t misses                 = 0;
        uint64_t rebinds                = 0;
        uint64_t read_ns                = 0; // NVMe reads (blocking part)
        uint64_t rebind_ns              = 0; // mla_update_model_reloc
        uint64_t mla_wait_ns            = 0; // run_queue inside streamed MoE (router + batch flushes)
        uint64_t host_ns                = 0; // rest of the streamed-MoE host step
        uint64_t prefetches             = 0; // records read ahead from a prediction
        uint64_t prefetch_used          = 0; // ... that the next layer then selected
        uint64_t predict_ns             = 0;
        uint64_t prefetch_wait_ns       = 0; // main thread: waiting for this layer's prefetched records
        uint64_t prefetch_reuse_wait_ns = 0; // helper thread: previous prefetch batch before reuse
        uint64_t first_queue_ns         = 0; // router done -> first expert job queued
        uint64_t route_ns               = 0; // host routing: logits download, top-k, weight uploads
        void reset() { *this = ExpertPhaseStats {}; }
    };

    // One persistent thread running one task at a time (the decode read-ahead prediction). A thread
    // per layer from std::async cost ~150 us of MLA idle time per layer on dvt57.
    class BackgroundWorker
    {
    public:

        BackgroundWorker() : thread_([this] { loop(); }) {}
        ~BackgroundWorker()
        {
            {
                std::lock_guard lock(mutex_);
                stop_ = true;
            }
            cv_.notify_all();
            thread_.join();
        }
        // Runs task on the worker; the previous task must have been joined.
        void submit(std::function<void()> task)
        {
            {
                std::lock_guard lock(mutex_);
                if (busy_) { throw std::logic_error("BackgroundWorker: previous task not joined"); }
                task_ = std::move(task);
                busy_ = true;
            }
            cv_.notify_all();
        }
        // Waits for the submitted task, if any, and rethrows its exception.
        void join()
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return !busy_; });
            if (error_) { std::rethrow_exception(std::exchange(error_, nullptr)); }
        }


    private:

        void loop()
        {
            std::unique_lock lock(mutex_);
            for (;;)
            {
                cv_.wait(lock, [&] { return stop_ || (busy_ && task_); });
                if (stop_) { return; }
                auto task = std::move(task_);
                task_     = nullptr;
                lock.unlock();
                std::exception_ptr error;
                try
                {
                    task();
                }
                catch (...)
                {
                    error = std::current_exception();
                }
                lock.lock();
                error_ = error;
                busy_  = false;
                cv_.notify_all();
            }
        }
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::function<void()> task_;
        std::exception_ptr error_;
        bool busy_ = false;
        bool stop_ = false;
        std::thread thread_;
    };

    // Everything streamed MoE keeps for one token width.
    struct ExpertWidthState
    {
        std::unique_ptr<ExpertIndex> index;
        std::shared_ptr<ExpertCache> cache;
        std::unique_ptr<ExpertStore> store;
        std::unique_ptr<ExpertSlotPool> slots;
        // Decode only: all top_k experts of a layer as one job (SIMA_LLIMA_EXPERT_FUSED=1).
        std::unique_ptr<FusedExpertTemplate> fused;
        static constexpr uint32_t PrefillInstances = 8;
        std::unique_ptr<FusedExpertTemplate> grouped_prefill;
        std::unique_ptr<FusedExpertTemplate> decode_two;
        std::unique_ptr<FusedExpertTemplate> decode_four;
        // Decode read-ahead: one batch per layer in a ring indexed by layer % size, so the reads
        // for layer L+1 (and L+2) can be issued while layer L still consumes its own.
        struct PrefetchBatch
        {
            std::unique_ptr<ExpertStore> store;
            uint32_t layer = UINT32_MAX;
            std::vector<ExpertStore::Request> reads; // in flight on store; keys[i] is reads[i]
            std::vector<ExpertKey> keys;
        };
        std::vector<PrefetchBatch> prefetch;
    };

} // namespace simaai::llima
