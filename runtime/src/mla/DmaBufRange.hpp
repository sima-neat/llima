#pragma once
// Whether a buffer adopted from a caller's dma-buf lies inside it.
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#include <unistd.h>

namespace simaai::llima
{

    // The size of the dma-buf (or file) behind `fd`, as lseek to its end reports it. Throws std::invalid_argument,
    // naming `name`, when the size cannot be read.
    inline uint64_t dmabuf_size(int fd, std::string_view name)
    {
        const auto end = ::lseek(fd, 0, SEEK_END);
        if (end < 0)
        {
            throw std::invalid_argument(std::string(name) + ": the size of dma-buf fd " + std::to_string(fd)
                                        + " cannot be read: " + std::strerror(errno));
        }
        return static_cast<uint64_t>(end);
    }

    // Refuses (std::invalid_argument naming `name`) `bytes` at `offset` that do not fit in a dma-buf of `size`
    // bytes: the MLA would read or write past its end.
    inline void check_dmabuf_range(uint64_t offset, uint64_t bytes, uint64_t size, std::string_view name)
    {
        if (offset > size || bytes > size - offset)
        {
            throw std::invalid_argument(std::string(name) + ": " + std::to_string(bytes) + " bytes at offset "
                                        + std::to_string(offset) + " do not fit in the dma-buf's "
                                        + std::to_string(size) + " bytes");
        }
    }

} // namespace simaai::llima
