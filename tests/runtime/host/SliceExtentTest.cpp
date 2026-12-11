// The bytes a file export of an MLA buffer slice writes (mla/SliceExtent.hpp): a slice of rows from a begin on,
// with no shape, as a unit reads a row of a buffer, must export to the end of the buffer, not the buffer's whole
// size from its begin.
#include <iostream>
#include <optional>
#include <stdexcept>

#include "TestSupport.hpp"
#include "mla/SliceExtent.hpp"

using simaai::llima::slice_extent;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

int main()
{
    try
    {
        // A [16, 64] BF16 buffer of 128-byte rows at offset 0 of its dma-buf: 2048 bytes.
        constexpr uint64_t row_bytes = 128, buffer_end = 16 * row_bytes;
        require(slice_extent(0, std::nullopt, buffer_end) == buffer_end, "the whole buffer");
        require(slice_extent(15 * row_bytes, std::nullopt, buffer_end) == row_bytes,
                "the last row from its begin, no shape");
        require(slice_extent(3 * row_bytes, std::nullopt, buffer_end) == 13 * row_bytes,
                "rows from a begin to the end");
        require(slice_extent(3 * row_bytes, 2 * row_bytes, buffer_end) == 2 * row_bytes, "a shaped slice");
        require(slice_extent(15 * row_bytes, row_bytes, buffer_end) == row_bytes,
                "a shaped slice that ends with the buffer");
        // An adopted buffer at offset 4096 of its dma-buf ends at 4096 + 2048.
        require(slice_extent(4096 + 15 * row_bytes, std::nullopt, 4096 + buffer_end) == row_bytes,
                "a row of an adopted buffer");
        require_throws<std::out_of_range>([] { slice_extent(15 * row_bytes, 2 * row_bytes, buffer_end); },
                                          "a shaped slice past the end is refused");
        require_throws<std::out_of_range>([] { slice_extent(buffer_end + 1, std::nullopt, buffer_end); },
                                          "a slice that starts past the end is refused");
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "slice extent tests passed\n";
    return 0;
}
