#pragma once

// Qwen3.5-35B-A3B split INT4 kernels. Each prefill job has eight slots of
// sixteen token rows. A popular expert can occupy more than one slot.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "language/streamed_moe/ExpertRecords.hpp"

namespace simaai::llima::grouped_qwen
{
    constexpr uint32_t Slots  = 8;
    constexpr uint32_t Rows   = 16;
    constexpr uint32_t Tokens = 128;

    inline void check_index(const ExpertIndex& index)
    {
        // The grouped ELFs sort all filter ports before all scale ports.
        constexpr std::array names { "down_proj_chunk0.weight", "gate_up_proj_chunk0.weight",
                                     "gate_up_proj_chunk1.weight" };
        constexpr std::array<uint64_t, 6> sizes { 524288, 524288, 524288, 4096, 2048, 2048 };
        if (index.sections.size() != sizes.size() || index.record_size != 1585152)
        {
            throw std::runtime_error("Grouped Qwen requires split INT4 records");
        }
        uint64_t offset = 0;
        for (size_t i = 0; i < sizes.size(); ++i)
        {
            const auto& section = index.sections[i];
            if (section.size != sizes[i] || section.offset != offset
                || !section.name.starts_with(i < 3 ? "reloc.filter." : "reloc.scale.")
                || !section.name.ends_with(names[i % 3]))
            {
                throw std::runtime_error("Incompatible grouped Qwen record section " + section.name);
            }
            offset += std::max<uint64_t>(sizes[i], 4096);
        }
    }

    inline size_t decode_count(std::span<Eigen::bfloat16> weights, uint8_t layer, bool reduced, bool decode)
    {
        if (weights.size() != Slots) { throw std::invalid_argument("Qwen requires eight router weights"); }
        // The final prefill layer uses the single-token template too. Keep all eight there.
        if (!reduced || !decode) { return Slots; }
        const size_t count = layer < 4 || layer >= 32 ? 4 : 2;
        float mass         = 0.0f;
        for (size_t i = 0; i < count; ++i) { mass += float(weights[i]); }
        if (!(mass > 0.0f) || !std::isfinite(mass)) { throw std::runtime_error("Invalid retained router mass"); }
        const float divisor = std::pow(mass, 0.65f);
        for (size_t i = 0; i < count; ++i) { weights[i] = Eigen::bfloat16(float(weights[i]) / divisor); }
        return count;
    }

    struct Slot
    {
        uint32_t expert;
        uint32_t count = 0;
        std::array<uint32_t, Rows> selection {};
    };

    inline std::vector<Slot>
    pack(std::span<const int32_t> indices, uint16_t rows, std::span<const Eigen::bfloat16> weights = {})
    {
        if (!rows || rows > Tokens || indices.size() < rows * Slots
            || (!weights.empty() && weights.size() < rows * Slots))
        {
            throw std::invalid_argument("Invalid grouped prefill rows");
        }
        // Preserve the full router's first-seen expert order, even if its first
        // occurrence was removed. Split popular experts into consecutive jobs.
        if (!weights.empty())
        {
            std::array<std::vector<uint32_t>, 256> routes;
            std::array<bool, 256> seen {};
            std::vector<uint32_t> order;
            for (uint32_t i = 0; i < rows * Slots; ++i)
            {
                const auto expert = static_cast<uint32_t>(indices[i]);
                if (!seen.at(expert))
                {
                    order.push_back(expert);
                    seen[expert] = true;
                }
                if (float(weights[i]) > 0) { routes[expert].push_back(i); }
            }
            std::vector<Slot> result;
            for (auto expert : order)
            {
                for (auto i : routes[expert])
                {
                    if (result.empty() || result.back().expert != expert || result.back().count == Rows)
                    {
                        result.push_back({ expert });
                    }
                    auto& slot                   = result.back();
                    slot.selection[slot.count++] = i;
                }
            }
            if (result.empty()) { throw std::invalid_argument("Empty Qwen prefill routes"); }
            return result;
        }
        std::array<int, 256> active;
        active.fill(-1);
        std::vector<Slot> slots;
        slots.reserve(active.size() + rows * Slots / Rows);
        for (uint32_t i = 0; i < rows * Slots; ++i)
        {
            const auto expert = static_cast<uint32_t>(indices[i]);
            auto& pos         = active.at(expert);
            if (pos < 0 || slots[pos].count == Rows)
            {
                pos = static_cast<int>(slots.size());
                slots.push_back({ expert });
            }
            auto& slot                   = slots[pos];
            slot.selection[slot.count++] = i;
        }
        return slots;
    }
} // namespace simaai::llima::grouped_qwen
