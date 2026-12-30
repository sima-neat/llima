#pragma once

#include <cstdint>


namespace simaai::llima
{
    enum class MediaKind
    {
        Image,
        Audio
    };

    // A contiguous run of soft tokens [begin, end) in prompt order.
    struct MediaSpan
    {
        MediaKind kind;
        uint16_t begin;
        uint16_t end;
    };
} // namespace simaai::llima
