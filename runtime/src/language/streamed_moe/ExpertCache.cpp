#include "language/streamed_moe/ExpertCache.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace simaai::llima
{

    ExpertCache::ExpertCache(uint32_t num_layers,
                             uint32_t num_experts,
                             const std::vector<RelocationPlacement>& placements) :
        num_experts_(num_experts), entry_of_key_(static_cast<size_t>(num_layers) * num_experts, -1),
        uses_(static_cast<size_t>(num_layers) * num_experts, 0)
    {
        if (placements.empty()) { throw std::invalid_argument("Expert cache holds no records"); }
        if (placements.size() > entry_of_key_.size())
        {
            throw std::invalid_argument("Expert cache holds more entries than expert records");
        }
        entries_.reserve(placements.size());
        for (const auto& [slab, offset] : placements) { entries_.push_back({ static_cast<uint32_t>(slab), offset }); }
    }

    uint64_t ExpertCache::compute_num_records(uint64_t capacity_bytes,
                                              uint64_t record_size,
                                              uint32_t num_layers,
                                              uint32_t num_experts)
    {
        return std::min<uint64_t>(capacity_bytes / record_size, static_cast<uint64_t>(num_layers) * num_experts);
    }

    int64_t ExpertCache::to_index(ExpertKey key) const
    {
        const int64_t index = static_cast<int64_t>(key.layer) * num_experts_ + key.expert;
        if (key.expert >= num_experts_ || index >= static_cast<int64_t>(entry_of_key_.size()))
        {
            throw std::out_of_range("Expert key outside the expert records");
        }
        return index;
    }

    uint32_t ExpertCache::acquire(ExpertKey key, bool& miss, bool low_priority, bool count_use)
    {
        std::lock_guard lock(mutex_);
        const int64_t k = to_index(key);
        if (count_use) { ++uses_[static_cast<size_t>(k)]; }
        const int32_t found = entry_of_key_[static_cast<size_t>(k)];
        if (found >= 0)
        {
            auto& entry = entries_[static_cast<size_t>(found)];
            if (!low_priority) { entry.last_use = ++clock_; }
            entry.pinned_epoch = epoch_;
            miss               = false;
            ++hits_;
            return static_cast<uint32_t>(found);
        }
        // Evict the least recently used entry that no recent batch pins (an empty one first).
        uint32_t victim = std::numeric_limits<uint32_t>::max();
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (uint32_t i = 0; i < entries_.size(); ++i)
        {
            const auto& entry = entries_[i];
            if (entry.filling || (entry.pinned_epoch != 0 && entry.pinned_epoch + pin_batches_ > epoch_)) { continue; }
            if (entry.key < 0)
            {
                victim = i;
                break;
            }
            if (entry.last_use < oldest)
            {
                oldest = entry.last_use;
                victim = i;
            }
        }
        if (victim == std::numeric_limits<uint32_t>::max())
        {
            throw std::runtime_error("The expert cache is smaller than the experts in use or being read; "
                                     "raise expert_streaming.cache_bytes");
        }
        auto& entry = entries_[victim];
        if (entry.key >= 0) { entry_of_key_[static_cast<size_t>(entry.key)] = -1; }
        entry.key                             = k;
        entry.last_use                        = low_priority ? 0 : ++clock_;
        entry.pinned_epoch                    = epoch_;
        entry.filling                         = true;
        entry_of_key_[static_cast<size_t>(k)] = static_cast<int32_t>(victim);
        miss                                  = true;
        ++misses_;
        return victim;
    }

    void ExpertCache::end_fill(uint32_t id, bool landed)
    {
        std::lock_guard lock(mutex_);
        auto& entry   = entries_.at(id);
        entry.filling = false;
        if (landed || entry.key < 0) { return; }
        entry_of_key_[static_cast<size_t>(entry.key)] = -1;
        entry.key                                     = -1;
        entry.last_use                                = 0;
    }

    bool ExpertCache::is_filling(uint32_t id) const
    {
        std::lock_guard lock(mutex_);
        return entries_.at(id).filling;
    }

    void ExpertCache::begin_batch()
    {
        std::lock_guard lock(mutex_);
        ++epoch_;
    }

    bool ExpertCache::contains(ExpertKey key) const
    {
        std::lock_guard lock(mutex_);
        return entry_of_key_[static_cast<size_t>(to_index(key))] >= 0;
    }

    void ExpertCache::set_pin_batches(uint32_t batches)
    {
        std::lock_guard lock(mutex_);
        pin_batches_ = std::max<uint32_t>(batches, 1);
    }

    void ExpertCache::touch(ExpertKey key)
    {
        std::lock_guard lock(mutex_);
        const int32_t id = entry_of_key_[static_cast<size_t>(to_index(key))];
        if (id >= 0) { entries_[static_cast<size_t>(id)].last_use = ++clock_; }
    }

    std::vector<ExpertCache::Usage> ExpertCache::get_usage() const
    {
        std::lock_guard lock(mutex_);
        std::vector<Usage> out;
        for (size_t k = 0; k < entry_of_key_.size(); ++k)
        {
            const int32_t id = entry_of_key_[k];
            if (uses_[k] == 0 && id < 0) { continue; }
            out.push_back({ { static_cast<uint32_t>(k / num_experts_), static_cast<uint32_t>(k % num_experts_) },
                            uses_[k],
                            id >= 0,
                            id >= 0 ? entries_[static_cast<size_t>(id)].last_use : 0 });
        }
        return out;
    }

} // namespace simaai::llima
