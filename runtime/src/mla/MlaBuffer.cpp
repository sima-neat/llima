#include <atomic>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include <fmt/ranges.h>
#include <simaai/simaai_heap.h>

#include "MlaBuffer.hpp"


namespace simaai::llima
{

    // Private hook into the MLA-RT import registry in MlaModel.cpp.
    void ReleaseMlaBufferImport(const MlaBuffer* buffer) noexcept;

    namespace
    {
        std::atomic<uint64_t> s_NextAllocationGeneration { 1 };

// MLA-RT performs partial cache maintenance the same way: the
// cacheable DMA-BUF mapping gives userspace a VA and arm64 permits dc cvac/civac
// at EL0 when Linux enables SCTLR_EL1.UCI. Keep these operations local to
// MLABuffer: every buffer allocated by this class comes from the shared SiMa
// MLA dma-heap and LLiMa serializes CPU access with MLA completion.
#if defined(__aarch64__)
        constexpr size_t A65CacheLineSize = 64;

        void CleanCacheRange(const void* virtual_address, size_t size)
        {
            if (!virtual_address || size == 0)
            {
                return;
            }
            uintptr_t       address = reinterpret_cast<uintptr_t>(virtual_address);
            const uintptr_t end     = address + size;
            address &= ~static_cast<uintptr_t>(A65CacheLineSize - 1);
            for (; address < end; address += A65CacheLineSize)
            {
                __asm__ __volatile__("dc cvac, %0" : : "r"(address) : "memory");
            }
            __asm__ __volatile__("dsb sy" : : : "memory");
        }

        void InvalidateCacheRange(const void* virtual_address, size_t size)
        {
            if (!virtual_address || size == 0)
            {
                return;
            }
            uintptr_t       address = reinterpret_cast<uintptr_t>(virtual_address);
            const uintptr_t end     = address + size;
            address &= ~static_cast<uintptr_t>(A65CacheLineSize - 1);
            // civac is available at EL0 and protects unrelated dirty bytes sharing an
            // edge cache line. Ownership discipline guarantees that device-written
            // ranges do not contain intentional dirty CPU data when this is called.
            for (; address < end; address += A65CacheLineSize)
            {
                __asm__ __volatile__("dc civac, %0" : : "r"(address) : "memory");
            }
            __asm__ __volatile__("dsb sy" : : : "memory");
        }
#endif

        size_t CheckedMulSize(size_t lhs, size_t rhs, const char* what)
        {
            if (rhs != 0 && lhs > std::numeric_limits<size_t>::max() / rhs)
            {
                throw std::overflow_error(what);
            }
            return lhs * rhs;
        }

        size_t CheckedRoundUpSize(size_t value, size_t alignment, const char* what)
        {
            if (alignment == 0)
            {
                throw std::invalid_argument("MLA buffer alignment must be non-zero");
            }
            const size_t remainder = value % alignment;
            if (remainder == 0)
            {
                return value;
            }
            const size_t increment = alignment - remainder;
            if (value > std::numeric_limits<size_t>::max() - increment)
            {
                throw std::overflow_error(what);
            }
            return value + increment;
        }
    } // namespace

    MlaBuffer::MlaBuffer(
        std::string         name,
        std::vector<size_t> shape,
        std::string         dtype,
        bool                align_last_dim) :
        m_Name(std::move(name)),
        m_Shape(std::move(shape)),
        m_Dtype(std::move(dtype)),
        m_AlignLastDim(align_last_dim)
    {
        if (m_Shape.empty())
        {
            throw std::runtime_error(
                std::string("Shape needs to have at least 1 dimension") + std::to_string(m_Shape.size()));
        }

        if (m_Dtype == "bfloat16")
        {
            m_ElemSize = 2;
        }
        else if (m_Dtype == "int32")
        {
            m_ElemSize = 4;
        }
        else if (m_Dtype == "int8")
        {
            m_ElemSize = 1;
        }
        else
        {
            throw std::runtime_error(std::string("Dtype to elem size is not defined: ") + m_Dtype);
        }

        /*
         * Compute both logical and physically padded sizes with checked
         * arithmetic.  An overflow here would otherwise wrap into a small DMS0
         * allocation and make every later BufferView range check meaningless.
         */
        m_Size = m_ElemSize;
        for (const size_t dim : m_Shape)
        {
            if (dim == 0)
            {
                throw std::runtime_error(fmt::format("Invalid zero-sized shape: {}", m_Shape));
            }
            m_Size = CheckedMulSize(m_Size, dim, "MLA buffer logical size overflow");
        }
        m_Stride                     = std::vector<uint64_t>(m_Shape.size());
        m_Stride[m_Shape.size() - 1] = 1;
        if (m_AlignLastDim)
        {
            const size_t logical_row_bytes = CheckedMulSize(
                m_Shape.back(),
                m_ElemSize,
                "MLA buffer row size overflow");
            m_SizePadded = CheckedRoundUpSize(
                logical_row_bytes,
                MlaRowSize,
                "MLA buffer padded row size overflow");
            for (uint32_t i = 0; i < m_Shape.size() - 1; ++i)
            {
                m_SizePadded = CheckedMulSize(
                    m_SizePadded,
                    m_Shape[i],
                    "MLA buffer padded size overflow");
            }
            if (m_Shape.size() > 1)
            {
                m_Stride[m_Shape.size() - 2] = CheckedRoundUpSize(
                                                   logical_row_bytes,
                                                   MlaRowSize,
                                                   "MLA buffer padded row size overflow")
                                               / m_ElemSize;
            }
        }
        else
        {
            m_SizePadded = CheckedRoundUpSize(
                m_Size,
                MlaRowSize,
                "MLA buffer padded size overflow");
            if (m_Shape.size() > 1)
            {
                m_Stride[m_Shape.size() - 2] = m_Shape.back();
            }
        }
        if (m_Shape.size() > 2)
        {
            for (int i = m_Shape.size() - 3; i >= 0; --i)
            {
                m_Stride[i] = CheckedMulSize(
                    m_Stride[i + 1],
                    m_Shape[i + 1],
                    "MLA buffer stride overflow");
            }
        }
    }


    MlaBuffer::~MlaBuffer()
    {
        if (m_SimaaiDmabufPtr)
        {
            Free();
        }
    }


    void MlaBuffer::Allocate()
    {
        // Check if the buffer is already allocated.
        if (m_SimaaiDmabufPtr)
        {
            throw std::runtime_error("Failed to allocate buffer (" + m_Name + "): Already allocated");
        }

        // Allocate the buffer.
        // Use the same shared heap as the MLA driver so tensor allocations follow
        // its DMS, ordinary Linux RAM, and CMA fallback policy. The heap endpoint
        // is required; do not select a different allocation policy in userspace.
        simaai_heap_t* heap = simaai_heap_open("simaai,mla");
        if (!heap)
        {
            throw std::runtime_error(
                "Failed to open simaai,mla heap for buffer (" + m_Name + "): " + std::strerror(errno));
        }
        m_SimaaiDmabufPtr = simaai_heap_alloc(
            heap,
            m_SizePadded,
            SIMAAI_HEAP_FLAG_DEFAULT);
        const int allocation_errno = errno;
        simaai_heap_close(heap);
        if (!m_SimaaiDmabufPtr)
        {
            throw std::runtime_error(
                "Failed to allocate buffer (" + m_Name + "): " + std::strerror(allocation_errno));
        }

        // Map to get the virtual address.
        m_VirtualAddr = simaai_dmabuf_map(m_SimaaiDmabufPtr);
        if (!m_VirtualAddr)
        {
            const int map_errno = errno;
            simaai_dmabuf_free(m_SimaaiDmabufPtr);
            m_SimaaiDmabufPtr = nullptr;
            throw std::runtime_error(
                "Failed to map buffer (" + m_Name + "): " + std::strerror(map_errno));
        }

        m_PhysicalAddr = simaai_dmabuf_get_phys(m_SimaaiDmabufPtr);
        if (m_PhysicalAddr == 0)
        {
            simaai_dmabuf_free(m_SimaaiDmabufPtr);
            m_SimaaiDmabufPtr = nullptr;
            m_VirtualAddr     = nullptr;
            throw std::runtime_error(
                "Failed to resolve physical address for buffer (" + m_Name + ")");
        }
        m_AllocationGeneration = s_NextAllocationGeneration.fetch_add(
            1,
            std::memory_order_relaxed);
    }

    void MlaBuffer::Free()
    {
        if (m_SimaaiDmabufPtr == nullptr)
        {
            return;
        }
        ReleaseMlaBufferImport(this);
        simaai_dmabuf_free(m_SimaaiDmabufPtr);
        m_SimaaiDmabufPtr      = nullptr;
        m_AllocationGeneration = 0;
        m_VirtualAddr          = nullptr;
        m_PhysicalAddr         = 0;
    }


    int MlaBuffer::GetDmabufFd() const
    {
        if (!m_SimaaiDmabufPtr)
        {
            throw std::logic_error("cannot get the dma-buf fd of an unallocated MLA buffer");
        }
        const int fd = simaai_dmabuf_get_fd(m_SimaaiDmabufPtr);
        if (fd < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to get dma-buf fd for MLA buffer {}",
                m_Name));
        }
        return fd;
    }

    void MlaBuffer::FlushCache() const
    {
        FlushCache(0, m_SizePadded);
    }

    void MlaBuffer::FlushCache(size_t offset, size_t size) const
    {
        if (!m_SimaaiDmabufPtr)
        {
            throw std::logic_error("cannot flush an unallocated MLA buffer");
        }
        if (offset > m_SizePadded || size > m_SizePadded - offset)
        {
            throw std::out_of_range(fmt::format(
                "Cache flush range [{}, {}) exceeds buffer {} size {}",
                offset,
                offset + size,
                m_Name,
                m_SizePadded));
        }
        if (size == 0)
        {
            return;
        }
#if defined(__aarch64__)
        const auto* address = static_cast<const uint8_t*>(m_VirtualAddr) + offset;
        CleanCacheRange(address, size);
#else
        const int rc = simaai_dmabuf_flush(m_SimaaiDmabufPtr);
        if (rc < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to flush MLA buffer {}: {}",
                m_Name,
                std::strerror(-rc)));
        }
#endif
    }

    void MlaBuffer::InvalidateCache() const
    {
        InvalidateCache(0, m_SizePadded);
    }

    void MlaBuffer::InvalidateCache(size_t offset, size_t size) const
    {
        if (!m_SimaaiDmabufPtr)
        {
            throw std::logic_error("cannot invalidate an unallocated MLA buffer");
        }
        if (offset > m_SizePadded || size > m_SizePadded - offset)
        {
            throw std::out_of_range(fmt::format(
                "Cache invalidate range [{}, {}) exceeds buffer {} size {}",
                offset,
                offset + size,
                m_Name,
                m_SizePadded));
        }
        if (size == 0)
        {
            return;
        }
#if defined(__aarch64__)
        const auto* address = static_cast<const uint8_t*>(m_VirtualAddr) + offset;
        InvalidateCacheRange(address, size);
#else
        const int rc = simaai_dmabuf_invalidate(m_SimaaiDmabufPtr);
        if (rc < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to invalidate MLA buffer {}: {}",
                m_Name,
                std::strerror(-rc)));
        }
#endif
    }

    void MlaBuffer::SwapStorage(MlaBuffer& other)
    {
        if (m_SizePadded != other.m_SizePadded)
        {
            throw std::invalid_argument("Cannot swap MLA buffers with different allocation sizes");
        }
        std::swap(m_SimaaiDmabufPtr, other.m_SimaaiDmabufPtr);
        // Keep allocation identity with storage so MLA-RT refreshes cached imports.
        std::swap(m_AllocationGeneration, other.m_AllocationGeneration);
        std::swap(m_PhysicalAddr, other.m_PhysicalAddr);
        std::swap(m_VirtualAddr, other.m_VirtualAddr);
    }

    void MlaBuffer::Clear(bool flush)
    {
        if (!m_SimaaiDmabufPtr || !m_VirtualAddr)
        {
            throw std::logic_error("cannot clear an unallocated MLA buffer");
        }
        std::memset(m_VirtualAddr, 0, m_SizePadded);
        if (flush)
        {
            FlushCache();
        }
    }


    void MlaBuffer::LoadFile(const std::filesystem::path& file_name)
    {
        const size_t file_size = std::filesystem::file_size(file_name);
        if (file_size != m_Size)
        {
            throw std::runtime_error(fmt::format(
                "Invalid size for {}: expected {} bytes, got {}",
                file_name.string(),
                m_Size,
                file_size));
        }
        std::ifstream stream(file_name, std::ios::binary);
        LoadStream(stream);
    }


    void MlaBuffer::LoadStream(std::istream& stream)
    {
        if (!m_SimaaiDmabufPtr || !m_VirtualAddr)
        {
            throw std::logic_error("cannot load an unallocated MLA buffer");
        }
        const size_t row_size = CheckedMulSize(
            m_Shape.back(),
            m_ElemSize,
            "MLA stream row size overflow");
        const size_t padded_row_size = CheckedRoundUpSize(
            row_size,
            MlaRowSize,
            "MLA stream padded row size overflow");
        if (m_AlignLastDim && row_size != padded_row_size)
        {
            const size_t num_rows = m_Size / row_size;
            for (size_t i = 0; i < num_rows; ++i)
            {
                stream.read(
                    reinterpret_cast<char*>(m_VirtualAddr) + i * padded_row_size,
                    row_size);
            }
        }
        else
        {
            stream.read(reinterpret_cast<char*>(m_VirtualAddr), m_Size);
        }
        if (!stream)
        {
            throw std::runtime_error(fmt::format("Failed to load buffer {}", m_Name));
        }
        FlushCache();
    }


    void MlaBuffer::Upload(const void* data, size_t data_begin, size_t data_size, bool flush)
    {
        if (!m_SimaaiDmabufPtr || !m_VirtualAddr)
        {
            throw std::logic_error("cannot upload to an unallocated MLA buffer");
        }
        if (!data)
        {
            throw std::invalid_argument("MLA buffer upload source is null");
        }
        if (data_size == 0)
        {
            if (data_begin != 0)
            {
                throw std::invalid_argument(
                    "full MLA buffer upload must begin at byte zero");
            }
            data_size = m_Size;
        }
        // Upload a full logical tensor, inserting physical MLA row padding when needed.
        if (data_begin != 0 || data_size != m_Size)
        {
            UploadRaw(data, data_begin, data_size, flush);
            return;
        }

        const uint32_t last_dim        = m_Shape.back() * m_ElemSize;
        const uint32_t last_dim_padded = RoundUpToRow(last_dim);
        if (m_AlignLastDim && last_dim != last_dim_padded)
        {
            uint32_t num_last_dims = m_SizePadded / last_dim_padded;

            for (uint32_t i = 0; i < num_last_dims; ++i)
            {
                std::memcpy(
                    reinterpret_cast<uint8_t*>(m_VirtualAddr) + i * last_dim_padded,
                    reinterpret_cast<const uint8_t*>(data) + i * last_dim,
                    last_dim);
            }
        }
        else
        {
            std::memcpy(reinterpret_cast<uint8_t*>(m_VirtualAddr) + data_begin, data, data_size);
        }
        if (flush)
        {
            FlushCache();
        }
    }


    void MlaBuffer::UploadRaw(
        const void* data,
        size_t      destination_offset,
        size_t      size,
        bool        flush)
    {
        // Copy bytes verbatim into a physical MLA buffer offset.
        if (destination_offset > m_SizePadded || size > m_SizePadded - destination_offset)
        {
            throw std::out_of_range(fmt::format(
                "Upload range [{}, {}) exceeds buffer {} size {}",
                destination_offset,
                destination_offset + size,
                m_Name,
                m_SizePadded));
        }
        if (size == 0)
        {
            return;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(m_VirtualAddr) + destination_offset, data, size);
        if (flush)
        {
            FlushCache(destination_offset, size);
        }
    }


    void MlaBuffer::Download(void* data) const
    {
        if (!m_SimaaiDmabufPtr || !m_VirtualAddr)
        {
            throw std::logic_error("cannot download an unallocated MLA buffer");
        }
        if (!data)
        {
            throw std::invalid_argument("MLA buffer download destination is null");
        }
        InvalidateCache();
        const size_t logical_row_bytes =
            CheckedMulSize(m_Shape.back(), m_ElemSize, "MLA download row overflow");
        const size_t physical_row_bytes = CheckedRoundUpSize(
            logical_row_bytes,
            MlaRowSize,
            "MLA download padded row overflow");
        if (m_AlignLastDim && logical_row_bytes != physical_row_bytes)
        {
            const size_t row_count = m_SizePadded / physical_row_bytes;

            std::memset(data, 0, m_Size);
            for (size_t i = 0; i < row_count; ++i)
            {
                std::memcpy(
                    reinterpret_cast<uint8_t*>(data) + i * logical_row_bytes,
                    reinterpret_cast<const uint8_t*>(m_VirtualAddr) + i * physical_row_bytes,
                    logical_row_bytes);
            }
        }
        else
        {
            std::memcpy(data, m_VirtualAddr, m_Size);
        }
    }


    uint64_t MlaBuffer::GetBufAddrOffset(
        const std::optional<std::vector<uint32_t>>& begin) const
    {
        if (!begin.has_value())
        {
            return 0;
        }
        if (begin->size() != m_Shape.size())
        {
            throw std::invalid_argument(fmt::format(
                "Buffer {} slice rank {} does not match allocation rank {}",
                m_Name,
                begin->size(),
                m_Shape.size()));
        }

        /*
         * `_stride` is the physical element stride, including the padded MLA row.
         * The previous logical row-major recurrence silently addressed the wrong
         * row whenever align_last_dim was enabled.
         */
        uint64_t element_offset = 0;
        for (std::size_t i = 0; i < m_Shape.size(); ++i)
        {
            if ((*begin)[i] >= m_Shape[i])
            {
                throw std::out_of_range(fmt::format(
                    "Buffer {} slice index {} is outside dimension {}",
                    m_Name,
                    (*begin)[i],
                    m_Shape[i]));
            }
            const uint64_t stride = static_cast<uint64_t>(m_Stride[i]);
            if ((*begin)[i] != 0 && stride > std::numeric_limits<uint64_t>::max() / (*begin)[i])
            {
                throw std::overflow_error("MLA buffer slice offset overflow");
            }
            const uint64_t term = stride * (*begin)[i];
            if (term > std::numeric_limits<uint64_t>::max() - element_offset)
            {
                throw std::overflow_error("MLA buffer slice offset overflow");
            }
            element_offset += term;
        }
        if (element_offset > std::numeric_limits<uint64_t>::max() / m_ElemSize)
        {
            throw std::overflow_error("MLA buffer byte offset overflow");
        }
        const uint64_t byte_offset = element_offset * m_ElemSize;
        if (byte_offset >= m_SizePadded)
        {
            throw std::out_of_range("MLA buffer slice starts outside allocation");
        }
        return byte_offset;
    }


    uint64_t MlaBuffer::GetBufLen(const std::optional<std::vector<uint32_t>>& shape) const
    {
        if (shape.has_value())
        {
            if (shape->size() != m_Shape.size())
            {
                throw std::invalid_argument(fmt::format(
                    "Buffer {} slice rank {} does not match allocation rank {}",
                    m_Name,
                    shape->size(),
                    m_Shape.size()));
            }
            for (const uint32_t dim : *shape)
            {
                if (dim == 0)
                {
                    throw std::invalid_argument("MLA buffer slice has a zero-sized dimension");
                }
            }
            size_t size = CheckedMulSize(
                shape->back(),
                m_ElemSize,
                "MLA buffer slice row size overflow");
            if (m_AlignLastDim)
            {
                size = CheckedRoundUpSize(
                    size,
                    MlaRowSize,
                    "MLA buffer slice padded row size overflow");
            }
            for (std::size_t i = 0; i + 1 < shape->size(); ++i)
            {
                size = CheckedMulSize(
                    size,
                    (*shape)[i],
                    "MLA buffer slice size overflow");
            }
            if (size > m_SizePadded)
            {
                throw std::out_of_range("MLA buffer slice is larger than its allocation");
            }
            return size;
        }
        else
        {
            return m_SizePadded;
        }
    }


    uint64_t MlaBuffer::GetBufAddr(
        const std::optional<std::vector<uint32_t>>& begin) const
    {
        if (!m_SimaaiDmabufPtr || m_PhysicalAddr == 0)
        {
            throw std::logic_error("cannot address an unallocated MLA buffer");
        }
        const uint64_t offset = GetBufAddrOffset(begin);
        if (offset > std::numeric_limits<uint64_t>::max() - m_PhysicalAddr)
        {
            throw std::overflow_error("MLA buffer physical address overflow");
        }
        return m_PhysicalAddr + offset;
    }


    void MlaBuffer::Print(
        std::ostream&                               s,
        const std::optional<std::vector<uint32_t>>& override_begin,
        const std::optional<std::vector<uint32_t>>& override_shape) const
    {
        // Basic info.
        assert(!m_Shape.empty());
        s << m_Name << " (" << m_Shape[0];
        for (uint32_t i = 1; i < m_Shape.size(); ++i)
        {
            s << ", " << m_Shape[i];
        }
        s << ") " << m_Dtype << '\n';

        std::vector<uint32_t> begin = override_begin.value_or(std::vector<uint32_t>(m_Shape.size(), 0));
        std::vector<uint32_t> shape = override_shape.value_or(std::vector<uint32_t>(m_Shape.begin(), m_Shape.end()));
        assert(begin.size() == m_Shape.size());
        assert(shape.size() == m_Shape.size());
        s << "begin = (" << begin[0];
        for (uint32_t i = 1; i < begin.size(); ++i)
        {
            assert(begin[i] >= 0 && begin[i] < m_Shape[i]);
            s << ", " << begin[i];
        }
        s << "), shape = (" << shape[0];
        for (uint32_t i = 1; i < shape.size(); ++i)
        {
            assert(shape[i] > 0 && begin[i] + shape[i] < m_Shape[i]);
            s << ", " << shape[i];
        }
        s << ")" << '\n';

        // Invalidate the cache to ensure the content is up to date.
        InvalidateCache();

        // Array content.
        if (m_Dtype == "int8")
        {
            PrintContent<int8_t>(s, 0, reinterpret_cast<int8_t*>(m_VirtualAddr), begin, shape);
        }
        else if (m_Dtype == "uint8")
        {
            PrintContent<uint8_t>(s, 0, reinterpret_cast<uint8_t*>(m_VirtualAddr), begin, shape);
        }
        else if (m_Dtype == "bfloat16")
        {
            PrintContent<Eigen::bfloat16>(
                s,
                0,
                reinterpret_cast<Eigen::bfloat16*>(m_VirtualAddr),
                begin,
                shape);
        }
        else if (m_Dtype == "float32")
        {
            PrintContent<float>(s, 0, reinterpret_cast<float*>(m_VirtualAddr), begin, shape);
        }
        else if (m_Dtype == "int32")
        {
            PrintContent<int32_t>(s, 0, reinterpret_cast<int32_t*>(m_VirtualAddr), begin, shape);
        }
        else
        {
            throw std::runtime_error(fmt::format("Unsupported print dtype: {}", m_Dtype));
        }

        // Flush ostream.
        s << std::flush;
    }


    template <typename T_Type>
    void MlaBuffer::PrintContent(
        std::ostream&                s,
        uint32_t                     level,
        const T_Type*                curr_ptr,
        const std::vector<uint32_t>& begin,
        const std::vector<uint32_t>& shape) const
    {
        const std::string  indent(level * 4, ' ');
        std::set<uint32_t> elem_idx_set;
        uint32_t           max_print_elems = 4;

        // Array content.
        uint32_t curr_end = begin[level] + shape[level];
        if (level + 1 == m_Shape.size())
        {
            // Last level. Print all elements in one line.
            for (uint32_t i = 0; i < shape[level] && i < max_print_elems; ++i)
            {
                elem_idx_set.emplace(begin[level] + i);
            }
            if (shape.back() > max_print_elems)
            {
                for (uint32_t i = 0; i < max_print_elems; ++i)
                {
                    elem_idx_set.emplace(curr_end - i - 1);
                }
            }
            s << indent << "[";
            uint32_t prev_idx = *elem_idx_set.begin();
            for (const auto& idx : elem_idx_set)
            {
                if (idx > prev_idx + 1)
                {
                    s << " ... ";
                }
                else
                {
                    s << " ";
                }
                s << curr_ptr[idx];
                prev_idx = idx;
            }
            s << " ]" << '\n';
        }
        else
        {
            for (uint32_t i = 0; i < shape[level] && i < max_print_elems; ++i)
            {
                elem_idx_set.emplace(begin[level] + i);
            }
            if (shape[level] > max_print_elems)
            {
                for (uint32_t i = 0; i < max_print_elems; ++i)
                {
                    elem_idx_set.emplace(curr_end - i - 1);
                }
            }
            s << indent << "[" << '\n';
            uint32_t prev_idx = *elem_idx_set.begin();
            for (const auto& idx : elem_idx_set)
            {
                if (idx > prev_idx + 1)
                {
                    s << indent << " ... " << '\n';
                }
                PrintContent<T_Type>(s, level + 1, curr_ptr + m_Stride[level] * idx, begin, shape);
                prev_idx = idx;
            }
            s << indent << "]" << '\n';
        }
    }


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer* buf_ptr) :
        m_BufPtr(buf_ptr), m_Begins(std::nullopt), m_Shapes(std::nullopt) {}


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer*            buf_ptr,
        std::vector<uint32_t> begins) :
        m_BufPtr(buf_ptr), m_Begins(std::move(begins)), m_Shapes(std::nullopt) {}


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer*            buf_ptr,
        std::vector<uint32_t> begins,
        std::vector<uint32_t> shapes) :
        m_BufPtr(buf_ptr), m_Begins(std::move(begins)), m_Shapes(std::move(shapes)) {}


    void MlaBufferSlice::Bind(
        MlaBuffer*                      buf_ptr,
        std::initializer_list<uint32_t> begins)
    {
        m_BufPtr = buf_ptr;
        if (!m_Begins.has_value())
        {
            m_Begins.emplace();
        }
        m_Begins->assign(begins);
    }


    uint64_t MlaBufferSlice::GetBufAddr() const
    {
        return m_BufPtr ? m_BufPtr->GetBufAddr(m_Begins) : 0;
    }


    uint64_t MlaBufferSlice::GetBufAddr(
        const std::optional<std::vector<uint32_t>>& begins) const
    {
        return m_BufPtr ? m_BufPtr->GetBufAddr(begins) : 0;
    }


    uint64_t MlaBufferSlice::GetByteOffset() const
    {
        if (!m_BufPtr)
        {
            throw std::invalid_argument("MLA buffer slice has no parent");
        }
        return m_BufPtr->GetBufAddrOffset(m_Begins);
    }


    void MlaBufferSlice::WriteToFile(const std::filesystem::path& file_name) const
    {
        std::filesystem::create_directories(file_name.parent_path());
        std::ofstream out_file(file_name, std::ios::out | std::ios::binary);

        assert(m_BufPtr != nullptr);
        const uint64_t byte_offset = m_BufPtr->GetBufAddrOffset(m_Begins);
        const uint64_t num_bytes   = m_BufPtr->GetBufLen(m_Shapes);
        /*
         * Size and offset are individually checked by MLABuffer.  Check their
         * combined envelope as well: a small slice near the end of an allocation
         * must not make a file export read beyond the mapped dma-buf.
         */
        if (byte_offset > m_BufPtr->GetAllocationSize() || num_bytes > m_BufPtr->GetAllocationSize() - byte_offset)
        {
            throw std::out_of_range("MLA buffer slice export exceeds allocation");
        }
        if (num_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()))
        {
            throw std::overflow_error("MLA buffer slice is too large for stream I/O");
        }
        m_BufPtr->InvalidateCache(byte_offset, num_bytes);
        const char* ptr = reinterpret_cast<const char*>(m_BufPtr->GetVirtualAddr())
                          + byte_offset;

        out_file.write(ptr, static_cast<std::streamsize>(num_bytes));
        out_file.close();
    }


} // namespace simaai::llima
