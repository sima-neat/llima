#pragma once

// Assignment of expert-template instances (slots) to cache entries for one token width. A slot
// stays bound to one entry; running an expert reuses the slot bound to its entry or rebinds the
// least recently used slot not used in the current batch. A rebind is legal only while the slot
// has no queued or running job, so callers rebind between queue flushes (or, for slots outside
// the current batch, while it runs). The pool owns no MLA state: bind(slot, entry) performs a
// rebind.

#include <cstdint>
#include <functional>
#include <list>
#include <unordered_map>
#include <vector>

namespace simaai::llima
{

    class ExpertSlotPool
    {
    public:

        using Binder = std::function<void(uint32_t slot, uint32_t entry)>;

        ExpertSlotPool(uint32_t num_slots, Binder bind);

        [[nodiscard]] uint32_t get_num_slots() const { return static_cast<uint32_t>(slots_.size()); }
        // Slot bound to entry, rebinding if needed. Throws if every slot is used by this batch.
        uint32_t allocate_slot(uint32_t entry);
        // Binds slot s to entry s for s < min(slots, entries) (done at load).
        void bind_all(uint32_t num_entries);
        void begin_batch() { ++epoch_; }
        [[nodiscard]] uint64_t get_rebinds() const { return rebinds_; }

    private:

        struct Slot
        {
            int64_t entry       = -1;
            uint64_t used_epoch = 0;
            std::list<uint32_t>::iterator lru; // position in lru_ (front = most recent)
        };

        Binder bind_;
        std::vector<Slot> slots_;
        std::list<uint32_t> lru_;
        std::unordered_map<uint32_t, uint32_t> slot_of_entry_;
        uint64_t epoch_   = 1;
        uint64_t rebinds_ = 0;
    };

} // namespace simaai::llima
