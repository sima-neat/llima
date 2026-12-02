#pragma once

#include "GenerationTypes.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace simaai::llima
{

    // Assigns bounded physical slots to named contexts and the unnamed context.
    // The serialized model owner keeps storage and execution separate from this policy.
    class CacheSlots
    {
    public:

        // Selected slot and whether this call assigned its cache ID.
        struct Selection
        {
            size_t index;
            bool   assigned_new_id;
        };
        explicit CacheSlots(size_t capacity) :
            used_(validate_capacity(capacity), false) {}

        void check_available(const std::optional<std::string>& id) const
        {
            validate(id);
            if (!assigned_.contains(id) && assigned_.size() == used_.size())
            {
                throw CacheCapacityError("All " + std::to_string(used_.size()) + " cache slots are assigned; remove a context before using another");
            }
        }
        Selection acquire(const std::optional<std::string>& id)
        {
            check_available(id);
            if (const auto found = assigned_.find(id); found != assigned_.end())
            {
                return { found->second, false };
            }
            const auto free  = std::find(used_.begin(), used_.end(), false);
            const auto index = static_cast<size_t>(free - used_.begin());
            assigned_.emplace(id, index);
            used_[index] = true;
            count_.store(assigned_.size(), std::memory_order_relaxed);
            return { index, true };
        }
        std::optional<size_t> remove(const std::optional<std::string>& id)
        {
            validate(id);
            const auto found = assigned_.find(id);
            if (found == assigned_.end())
            {
                return std::nullopt;
            }
            const auto index = found->second;
            assigned_.erase(found);
            used_[index] = false;
            count_.store(assigned_.size(), std::memory_order_relaxed);
            return index;
        }
        void clear()
        {
            assigned_.clear();
            std::fill(used_.begin(), used_.end(), false);
            count_.store(0, std::memory_order_relaxed);
        }
        [[nodiscard]] size_t count() const { return count_.load(std::memory_order_relaxed); }
        [[nodiscard]] size_t get_capacity() const { return used_.size(); }

    private:

        static size_t validate_capacity(size_t capacity)
        {
            if (!capacity)
            {
                throw std::invalid_argument("max_cache_slots must be positive");
            }
            return capacity;
        }
        static void validate(const std::optional<std::string>& id)
        {
            if (id && id->empty())
            {
                throw std::invalid_argument("cache_id must be non-empty or omitted");
            }
        }
        std::vector<bool>                            used_;
        std::map<std::optional<std::string>, size_t> assigned_;
        std::atomic_size_t                           count_ { 0 };
    };

} // namespace simaai::llima
