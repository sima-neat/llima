#pragma once
// The memory encoder's anchors and mask in the slots' layout, where slot s's event has its anchors at pair
// position s (the anchors move with the slots, as a reference states them), built from what the engine
// writes (an event keeps its pair position): for comparing the two.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "action/MemoryEncoderInputs.hpp"

namespace simaai::llima::test
{

    // A device's copy of an input: the rows flagged in `rows` are written from `values`, the others kept.
    inline void write_rows(std::vector<float>& kept, std::span<const float> values, std::span<const uint8_t> rows)
    {
        if (kept.size() != values.size()) { kept.assign(values.size(), std::numeric_limits<float>::quiet_NaN()); }
        const size_t width = rows.empty() ? values.size() : values.size() / rows.size();
        for (size_t row = 0; row < rows.size(); ++row)
        {
            if (!rows[row]) { continue; }
            std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(row * width), width,
                        kept.begin() + static_cast<std::ptrdiff_t>(row * width));
        }
    }

    // BF16 values (the mask, the anchors) as floats.
    inline std::vector<float> widen(std::span<const Eigen::bfloat16> values)
    {
        std::vector<float> out(values.size());
        std::transform(values.begin(), values.end(), out.begin(),
                       [](Eigen::bfloat16 v) { return static_cast<float>(v); });
        return out;
    }

    struct SlotLayout
    {
        std::vector<float> mask;    // [E·Q, E·2K]: slot s's rows open on columns s·2K .. (an empty slot: s·2K)
        std::vector<float> anchors; // [E·2K, d']: slot s's event's pair at rows s·2K ..; an empty slot zero
    };

    // `mask` and `anchors` as the engine wrote them for a request of `events` events; `closed` the mask's
    // closed value. Throws std::runtime_error when an event slot's rows do not open exactly one pair position.
    inline SlotLayout slot_layout(const action::MemoryEncoderShape& shape,
                                  uint32_t events,
                                  std::span<const float> mask,
                                  std::span<const float> anchors,
                                  float closed)
    {
        const size_t two     = 2 * static_cast<size_t>(shape.anchor_rows);
        const size_t columns = shape.events * two;
        const size_t pair    = two * shape.anchor_width;
        const size_t used    = shape.events - events;
        SlotLayout out { std::vector<float>(mask.size(), closed), std::vector<float>(anchors.size(), 0.0f) };
        for (size_t slot = 0; slot < shape.events; ++slot)
        {
            for (size_t q = 0; q < shape.tokens_per_event; ++q)
            {
                const size_t row = (slot * shape.tokens_per_event + q) * columns;
                if (slot < used)
                {
                    out.mask[row + slot * two] = 0.0f;
                    continue;
                }
                size_t first = columns, open = 0;
                for (size_t c = 0; c < columns; ++c)
                {
                    if (mask[row + c] != 0.0f) { continue; }
                    first = std::min(first, c);
                    ++open;
                }
                if (open != two || first % two != 0)
                {
                    throw std::runtime_error("a memory slot's rows do not open one anchor pair");
                }
                for (size_t c = 0; c < two; ++c) { out.mask[row + slot * two + c] = 0.0f; }
                if (q == 0)
                {
                    const auto from = anchors.begin() + static_cast<std::ptrdiff_t>(first / two * pair);
                    std::copy(from, from + static_cast<std::ptrdiff_t>(pair),
                              out.anchors.begin() + static_cast<std::ptrdiff_t>(slot * pair));
                }
            }
        }
        return out;
    }

} // namespace simaai::llima::test
