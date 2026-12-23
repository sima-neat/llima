#pragma once

// Which expert records are resident in MLA memory. The cache owns no memory: entry e is
// record-sized storage at (slab, offset), and the caller owns the slabs (StreamedMoe allocates
// them). Entries acquired in the current batch or the previous pin_batches - 1 batches, and entries
// whose record is still being read, are never evicted.

#include <cstdint>
#include <mutex>
#include <vector>

#include "language/streamed_moe/ExpertRecords.hpp"
#include "mla/RelocationLayout.hpp"

namespace simaai::llima
{

    class ExpertCache
    {
    public:

        struct Entry
        {
            uint32_t slab         = 0;
            uint64_t offset       = 0;  // byte offset of the record in its slab
            int64_t key           = -1; // layer * num_experts + expert, -1 when empty
            uint64_t last_use     = 0;
            uint64_t pinned_epoch = 0;
            bool filling          = false; // its record is still being read
        };

        // One entry per placement (at most one per expert record): the record's slab and offset.
        ExpertCache(uint32_t num_layers, uint32_t num_experts, const std::vector<RelocationPlacement>& placements);

        // Entries needed for capacity_bytes of records (at most every record).
        [[nodiscard]] static uint64_t
        compute_num_records(uint64_t capacity_bytes, uint64_t record_size, uint32_t num_layers, uint32_t num_experts);

        // The entry holding key, or a claimed evictable one with miss set (read into it, then end_fill). Thread safe.
        // low_priority (read-ahead, prefill): fills start least recently used, hits are not promoted.
        uint32_t acquire(ExpertKey key, bool& miss, bool low_priority = false, bool count_use = true);
        // The read into a claimed entry finished; a failed read leaves the entry empty.
        void end_fill(uint32_t id, bool landed);
        [[nodiscard]] bool is_filling(uint32_t id) const;
        void begin_batch();
        [[nodiscard]] const Entry& get_entry(uint32_t id) const { return entries_.at(id); }
        [[nodiscard]] uint32_t get_num_entries() const { return static_cast<uint32_t>(entries_.size()); }
        [[nodiscard]] bool contains(ExpertKey key) const;
        void set_pin_batches(uint32_t batches);
        [[nodiscard]] uint64_t get_hits() const { return hits_; }
        [[nodiscard]] uint64_t get_misses() const { return misses_; }
        // Marks a cached expert most recently used without counting a use (preload).
        void touch(ExpertKey key);
        // Every expert acquired for a job or cached now, with its use count.
        struct Usage
        {
            ExpertKey key;
            uint32_t uses     = 0;
            bool cached       = false;
            uint64_t last_use = 0;
        };
        [[nodiscard]] std::vector<Usage> get_usage() const;

    private:

        [[nodiscard]] int64_t to_index(ExpertKey key) const;

        uint32_t num_experts_;
        std::vector<Entry> entries_;
        std::vector<int32_t> entry_of_key_; // key -> entry id or -1
        std::vector<uint32_t> uses_;        // per key
        uint64_t clock_       = 0;
        uint64_t epoch_       = 1;
        uint64_t hits_        = 0;
        uint64_t misses_      = 0;
        uint32_t pin_batches_ = 2;
        mutable std::mutex mutex_;
    };

} // namespace simaai::llima
