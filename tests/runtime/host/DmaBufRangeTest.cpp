// A buffer adopted from a caller's dma-buf (MlaBuffer::adopt, mla/DmaBufRange.hpp) must lie inside it: an offset
// or a length past the end would make the MLA read or write memory the caller does not own.
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include <sys/mman.h>
#include <unistd.h>

#include "TestSupport.hpp"
#include "mla/DmaBufRange.hpp"

using simaai::llima::check_dmabuf_range;
using simaai::llima::dmabuf_size;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

int main()
{
    try
    {
        // An anonymous file stands in for the dma-buf: lseek to its end reports its size the same way.
        const int fd = memfd_create("sima_lmm_dmabuf_range_test", MFD_CLOEXEC);
        require(fd >= 0 && ftruncate(fd, 4096) == 0, "an anonymous 4096-byte file");
        const auto size = dmabuf_size(fd, "test");
        close(fd);
        require(size == 4096, "the size of the buffer behind the fd");
        check_dmabuf_range(0, 4096, size, "test");
        check_dmabuf_range(4000, 96, size, "test");
        check_dmabuf_range(4096, 0, size, "test");
        require_throws<std::invalid_argument>([&] { check_dmabuf_range(16, 4096, size, "test"); },
                                              "a buffer that ends past the dma-buf is refused");
        require_throws<std::invalid_argument>([&] { check_dmabuf_range(4112, 0, size, "test"); },
                                              "an offset past the dma-buf is refused");
        require_throws<std::invalid_argument>([&] { check_dmabuf_range(16, UINT64_MAX, size, "test"); },
                                              "a length that would wrap around is refused");
        require_throws<std::invalid_argument>([] { dmabuf_size(-1, "test"); }, "a closed fd is refused");
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "dma-buf range tests passed\n";
    return 0;
}
