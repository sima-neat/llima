#include "language/streamed_moe/ExpertSlotPool.hpp"

#include <algorithm>
#include <stdexcept>

namespace simaai::llima
{

    ExpertSlotPool::ExpertSlotPool(uint32_t num_slots, Binder bind) : bind_(std::move(bind))
    {
        if (num_slots == 0) { throw std::invalid_argument("Expert template slot pool is empty"); }
        slots_.resize(num_slots);
        for (uint32_t s = 0; s < num_slots; ++s) { slots_[s].lru = lru_.insert(lru_.end(), s); }
        slot_of_entry_.reserve(num_slots * 2);
    }

    void ExpertSlotPool::bind_all(uint32_t num_entries)
    {
        const uint32_t count = std::min<uint32_t>(get_num_slots(), num_entries);
        for (uint32_t s = 0; s < count; ++s)
        {
            if (slots_[s].entry >= 0) { slot_of_entry_.erase(static_cast<uint32_t>(slots_[s].entry)); }
            slots_[s].entry = -1;
            bind_(s, s);
            slots_[s].entry   = s;
            slot_of_entry_[s] = s;
        }
    }

    uint32_t ExpertSlotPool::allocate_slot(uint32_t entry)
    {
        uint32_t chosen = 0;
        if (const auto found = slot_of_entry_.find(entry); found != slot_of_entry_.end()) { chosen = found->second; }
        else
        {
            bool any = false;
            for (auto it = lru_.rbegin(); it != lru_.rend(); ++it)
            {
                if (slots_[*it].used_epoch != epoch_)
                {
                    chosen = *it;
                    any    = true;
                    break;
                }
            }
            if (!any) { throw std::runtime_error("Every expert template slot is in use by this batch"); }
            auto& slot = slots_[chosen];
            if (slot.entry >= 0) { slot_of_entry_.erase(static_cast<uint32_t>(slot.entry)); }
            // A failed rebind leaves the slot unbound (its relocation state is unknown).
            slot.entry = -1;
            bind_(chosen, entry);
            slot.entry            = entry;
            slot_of_entry_[entry] = chosen;
            ++rebinds_;
        }
        auto& slot = slots_[chosen];
        lru_.splice(lru_.begin(), lru_, slot.lru);
        slot.used_epoch = epoch_;
        return chosen;
    }

} // namespace simaai::llima
