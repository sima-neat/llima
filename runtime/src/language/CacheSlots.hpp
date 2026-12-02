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
            size_t Index;
            bool   AssignedNewId;
        };
        explicit CacheSlots(size_t capacity) :
            m_Used(ValidateCapacity(capacity), false) {}

        void CheckAvailable(const std::optional<std::string>& id) const
        {
            Validate(id);
            if (!m_Assigned.contains(id) && m_Assigned.size() == m_Used.size())
            {
                throw CacheCapacityError("All " + std::to_string(m_Used.size()) + " cache slots are assigned; remove a context before using another");
            }
        }
        Selection Acquire(const std::optional<std::string>& id)
        {
            CheckAvailable(id);
            if (const auto found = m_Assigned.find(id); found != m_Assigned.end())
            {
                return { found->second, false };
            }
            const auto free  = std::find(m_Used.begin(), m_Used.end(), false);
            const auto index = static_cast<size_t>(free - m_Used.begin());
            m_Assigned.emplace(id, index);
            m_Used[index] = true;
            m_Count.store(m_Assigned.size(), std::memory_order_relaxed);
            return { index, true };
        }
        std::optional<size_t> Remove(const std::optional<std::string>& id)
        {
            Validate(id);
            const auto found = m_Assigned.find(id);
            if (found == m_Assigned.end())
            {
                return std::nullopt;
            }
            const auto index = found->second;
            m_Assigned.erase(found);
            m_Used[index] = false;
            m_Count.store(m_Assigned.size(), std::memory_order_relaxed);
            return index;
        }
        void Clear()
        {
            m_Assigned.clear();
            std::fill(m_Used.begin(), m_Used.end(), false);
            m_Count.store(0, std::memory_order_relaxed);
        }
        [[nodiscard]] size_t Count() const { return m_Count.load(std::memory_order_relaxed); }
        [[nodiscard]] size_t GetCapacity() const { return m_Used.size(); }

    private:

        static size_t ValidateCapacity(size_t capacity)
        {
            if (!capacity)
            {
                throw std::invalid_argument("max_cache_slots must be positive");
            }
            return capacity;
        }
        static void Validate(const std::optional<std::string>& id)
        {
            if (id && id->empty())
            {
                throw std::invalid_argument("cache_id must be non-empty or omitted");
            }
        }
        std::vector<bool>                            m_Used;
        std::map<std::optional<std::string>, size_t> m_Assigned;
        std::atomic_size_t                           m_Count { 0 };
    };

} // namespace simaai::llima
