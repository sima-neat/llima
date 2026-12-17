#pragma once
// The bytes of an MLA buffer slice: what a file export of the slice writes.
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace simaai::llima
{

    // The byte count of a slice starting at `offset` in its dma-buf, of `length` bytes when the slice has a shape;
    // `end` is where the buffer ends in the dma-buf. A slice without a shape (a whole buffer, or rows from a
    // begin on) reaches the end of the buffer, the extent the program is bound with. Throws std::out_of_range when
    // the slice starts or ends past the end of the buffer.
    inline uint64_t slice_extent(uint64_t offset, std::optional<uint64_t> length, uint64_t end)
    {
        if (offset > end) { throw std::out_of_range("MLA buffer slice starts past the end of its buffer"); }
        if (!length) { return end - offset; }
        if (*length > end - offset) { throw std::out_of_range("MLA buffer slice export exceeds allocation"); }
        return *length;
    }

} // namespace simaai::llima
