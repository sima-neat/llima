#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>


namespace simaai::llima
{

    // The grid cells (row-major indices into an image's merged-patch grid) of the image's tokens in prompt
    // order, after image token merging. Empty means every cell, in order.
    struct ImageTokenLayout
    {
        std::vector<uint16_t> cells;
    };


    // Tokens an image keeps when `fraction` of its num_tokens are merged away.
    inline size_t count_kept_image_tokens(size_t num_tokens, double fraction)
    {
        return num_tokens - static_cast<size_t>(fraction * static_cast<double>(num_tokens));
    }

} // namespace simaai::llima
