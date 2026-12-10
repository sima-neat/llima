#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>


namespace simaai::llima
{
    class MlaBufferSlice;

    enum class MediaKind
    {
        Image,
        Audio
    };

    // A contiguous run of soft tokens in the prepared prompt. Attachment indices are per modality.
    struct MediaSpan
    {
        MediaKind kind;
        size_t attachment_index;
        uint16_t begin;
        uint16_t end;
    };

    using MediaLoader = std::function<
        void(const MediaSpan&, uint16_t source_row, const MlaBufferSlice& destination, const MlaBufferSlice* scales)>;
} // namespace simaai::llima
