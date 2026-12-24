#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <vector>

#include "Utils.hpp"
#include "language/MediaSpan.hpp"

namespace simaai::llima
{
    // Half-open range of prompt rows processed together at every layer.
    struct ImageWindow
    {
        uint16_t begin;
        uint16_t end;
        bool operator==(const ImageWindow&) const = default;
    };

    struct CacheView
    {
        uint16_t begin;
        uint16_t capacity;
    };

    // Groups touched by the same image must complete each layer together.
    inline std::vector<ImageWindow> gemma4_image_windows(std::span<const MediaSpan> spans, uint16_t group)
    {
        std::vector<ImageWindow> windows;
        for (const auto& span : spans)
        {
            if (span.kind != MediaKind::Image) { continue; }
            const uint16_t first = span.begin / group * group;
            const uint16_t last  = (span.end + group - 1) / group * group;
            if (!windows.empty() && first < windows.back().end)
            {
                windows.back().end = std::max(last, windows.back().end);
            }
            else { windows.emplace_back(first, last); }
        }
        return windows;
    }

    // Include the oldest key visible to the first query and the last token in any intersecting image.
    inline CacheView gemma4_cache_view(uint16_t query_begin,
                                       uint16_t rows,
                                       uint16_t context,
                                       uint16_t window,
                                       std::span<const MediaSpan> spans)
    {
        const uint16_t begin = std::max(0, static_cast<int>(query_begin) + 1 - window);
        uint16_t end         = query_begin + rows;
        for (const auto& span : spans)
        {
            if (span.kind == MediaKind::Image && span.begin < query_begin + rows && span.end > query_begin)
            {
                end = std::max(end, span.end);
            }
        }
        const uint16_t capacity = round_up_to(end - begin, rows);
        return { std::min<uint16_t>(begin, context - capacity), capacity };
    }

    // Only sliding layers allow a query to look ahead within its own image.
    inline std::vector<Eigen::bfloat16> gemma4_attention_mask(uint16_t query_begin,
                                                              uint16_t rows,
                                                              CacheView keys,
                                                              uint16_t valid_end,
                                                              std::span<const MediaSpan> spans,
                                                              uint16_t window)
    {
        const auto [key_begin, capacity] = keys;
        std::vector<Eigen::bfloat16> mask(static_cast<size_t>(rows) * capacity,
                                          std::numeric_limits<Eigen::bfloat16>::lowest());
        for (uint32_t row = 0; row < rows; ++row)
        {
            const int q = query_begin + row;
            if (q >= valid_end)
            {
                mask[row * capacity] = Eigen::bfloat16 { 0.0f };
                continue;
            }
            const auto image =
                window ? std::find_if(spans.begin(), spans.end(),
                                      [&](const MediaSpan& span) {
                                          return span.kind == MediaKind::Image && span.begin <= q && q < span.end;
                                      }) :
                         spans.end();
            for (uint32_t col = 0; col < capacity; ++col)
            {
                const int k  = key_begin + col;
                bool allowed = k <= q && (window == 0 || k > q - window);
                if (image != spans.end() && image->begin <= k && k < image->end) { allowed = true; }
                if (allowed && k < valid_end) { mask[row * capacity + col] = Eigen::bfloat16 { 0.0f }; }
            }
        }
        return mask;
    }

} // namespace simaai::llima
