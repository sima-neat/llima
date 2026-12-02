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
    void release_mla_buffer_import(const MlaBuffer* buffer) noexcept;

    namespace
    {
        std::atomic<uint64_t> s_next_allocation_generation { 1 };

// MLA-RT performs partial cache maintenance the same way: the
// cacheable DMA-BUF mapping gives userspace a VA and arm64 permits dc cvac/civac
// at EL0 when Linux enables SCTLR_EL1.UCI. Keep these operations local to
// MLABuffer: every buffer allocated by this class comes from the shared SiMa
// MLA dma-heap and LLiMa serializes CPU access with MLA completion.
#if defined(__aarch64__)
        constexpr size_t A65CacheLineSize = 64;

        void clean_cache_range(const void* virtual_address, size_t size)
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

        void invalidate_cache_range(const void* virtual_address, size_t size)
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

        size_t checked_mul_size(size_t lhs, size_t rhs, const char* what)
        {
            if (rhs != 0 && lhs > std::numeric_limits<size_t>::max() / rhs)
            {
                throw std::overflow_error(what);
            }
            return lhs * rhs;
        }

        size_t checked_round_up_size(size_t value, size_t alignment, const char* what)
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
        name_(std::move(name)),
        shape_(std::move(shape)),
        dtype_(std::move(dtype)),
        align_last_dim_(align_last_dim)
    {
        if (shape_.empty())
        {
            throw std::runtime_error(
                std::string("Shape needs to have at least 1 dimension") + std::to_string(shape_.size()));
        }

        if (dtype_ == "bfloat16")
        {
            elem_size_ = 2;
        }
        else if (dtype_ == "int32")
        {
            elem_size_ = 4;
        }
        else if (dtype_ == "int8")
        {
            elem_size_ = 1;
        }
        else
        {
            throw std::runtime_error(std::string("Dtype to elem size is not defined: ") + dtype_);
        }

        /*
         * Compute both logical and physically padded sizes with checked
         * arithmetic.  An overflow here would otherwise wrap into a small DMS0
         * allocation and make every later BufferView range check meaningless.
         */
        size_ = elem_size_;
        for (const size_t dim : shape_)
        {
            if (dim == 0)
            {
                throw std::runtime_error(fmt::format("Invalid zero-sized shape: {}", shape_));
            }
            size_ = checked_mul_size(size_, dim, "MLA buffer logical size overflow");
        }
        stride_                    = std::vector<uint64_t>(shape_.size());
        stride_[shape_.size() - 1] = 1;
        if (align_last_dim_)
        {
            const size_t logical_row_bytes = checked_mul_size(
                shape_.back(),
                elem_size_,
                "MLA buffer row size overflow");
            size_padded_ = checked_round_up_size(
                logical_row_bytes,
                MlaRowSize,
                "MLA buffer padded row size overflow");
            for (uint32_t i = 0; i < shape_.size() - 1; ++i)
            {
                size_padded_ = checked_mul_size(
                    size_padded_,
                    shape_[i],
                    "MLA buffer padded size overflow");
            }
            if (shape_.size() > 1)
            {
                stride_[shape_.size() - 2] = checked_round_up_size(
                                                 logical_row_bytes,
                                                 MlaRowSize,
                                                 "MLA buffer padded row size overflow")
                                             / elem_size_;
            }
        }
        else
        {
            size_padded_ = checked_round_up_size(
                size_,
                MlaRowSize,
                "MLA buffer padded size overflow");
            if (shape_.size() > 1)
            {
                stride_[shape_.size() - 2] = shape_.back();
            }
        }
        if (shape_.size() > 2)
        {
            for (int i = shape_.size() - 3; i >= 0; --i)
            {
                stride_[i] = checked_mul_size(
                    stride_[i + 1],
                    shape_[i + 1],
                    "MLA buffer stride overflow");
            }
        }
    }


    MlaBuffer::~MlaBuffer()
    {
        if (simaai_dmabuf_ptr_)
        {
            free();
        }
    }


    void MlaBuffer::allocate()
    {
        // Check if the buffer is already allocated.
        if (simaai_dmabuf_ptr_)
        {
            throw std::runtime_error("Failed to allocate buffer (" + name_ + "): Already allocated");
        }

        // Allocate the buffer.
        // Use the same shared heap as the MLA driver so tensor allocations follow
        // its DMS, ordinary Linux RAM, and CMA fallback policy. The heap endpoint
        // is required; do not select a different allocation policy in userspace.
        simaai_heap_t* heap = simaai_heap_open("simaai,mla");
        if (!heap)
        {
            throw std::runtime_error(
                "Failed to open simaai,mla heap for buffer (" + name_ + "): " + std::strerror(errno));
        }
        simaai_dmabuf_ptr_ = simaai_heap_alloc(
            heap,
            size_padded_,
            SIMAAI_HEAP_FLAG_DEFAULT);
        const int allocation_errno = errno;
        simaai_heap_close(heap);
        if (!simaai_dmabuf_ptr_)
        {
            throw std::runtime_error(
                "Failed to allocate buffer (" + name_ + "): " + std::strerror(allocation_errno));
        }

        // Map to get the virtual address.
        virtual_addr_ = simaai_dmabuf_map(simaai_dmabuf_ptr_);
        if (!virtual_addr_)
        {
            const int map_errno = errno;
            simaai_dmabuf_free(simaai_dmabuf_ptr_);
            simaai_dmabuf_ptr_ = nullptr;
            throw std::runtime_error(
                "Failed to map buffer (" + name_ + "): " + std::strerror(map_errno));
        }

        physical_addr_ = simaai_dmabuf_get_phys(simaai_dmabuf_ptr_);
        if (physical_addr_ == 0)
        {
            simaai_dmabuf_free(simaai_dmabuf_ptr_);
            simaai_dmabuf_ptr_ = nullptr;
            virtual_addr_      = nullptr;
            throw std::runtime_error(
                "Failed to resolve physical address for buffer (" + name_ + ")");
        }
        allocation_generation_ = s_next_allocation_generation.fetch_add(
            1,
            std::memory_order_relaxed);
    }

    void MlaBuffer::free()
    {
        if (simaai_dmabuf_ptr_ == nullptr)
        {
            return;
        }
        release_mla_buffer_import(this);
        simaai_dmabuf_free(simaai_dmabuf_ptr_);
        simaai_dmabuf_ptr_     = nullptr;
        allocation_generation_ = 0;
        virtual_addr_          = nullptr;
        physical_addr_         = 0;
    }


    int MlaBuffer::get_dmabuf_fd() const
    {
        if (!simaai_dmabuf_ptr_)
        {
            throw std::logic_error("cannot get the dma-buf fd of an unallocated MLA buffer");
        }
        const int fd = simaai_dmabuf_get_fd(simaai_dmabuf_ptr_);
        if (fd < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to get dma-buf fd for MLA buffer {}",
                name_));
        }
        return fd;
    }

    void MlaBuffer::flush_cache() const
    {
        flush_cache(0, size_padded_);
    }

    void MlaBuffer::flush_cache(size_t offset, size_t size) const
    {
        if (!simaai_dmabuf_ptr_)
        {
            throw std::logic_error("cannot flush an unallocated MLA buffer");
        }
        if (offset > size_padded_ || size > size_padded_ - offset)
        {
            throw std::out_of_range(fmt::format(
                "Cache flush range [{}, {}) exceeds buffer {} size {}",
                offset,
                offset + size,
                name_,
                size_padded_));
        }
        if (size == 0)
        {
            return;
        }
#if defined(__aarch64__)
        const auto* address = static_cast<const uint8_t*>(virtual_addr_) + offset;
        clean_cache_range(address, size);
#else
        const int rc = simaai_dmabuf_flush(simaai_dmabuf_ptr_);
        if (rc < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to flush MLA buffer {}: {}",
                name_,
                std::strerror(-rc)));
        }
#endif
    }

    void MlaBuffer::invalidate_cache() const
    {
        invalidate_cache(0, size_padded_);
    }

    void MlaBuffer::invalidate_cache(size_t offset, size_t size) const
    {
        if (!simaai_dmabuf_ptr_)
        {
            throw std::logic_error("cannot invalidate an unallocated MLA buffer");
        }
        if (offset > size_padded_ || size > size_padded_ - offset)
        {
            throw std::out_of_range(fmt::format(
                "Cache invalidate range [{}, {}) exceeds buffer {} size {}",
                offset,
                offset + size,
                name_,
                size_padded_));
        }
        if (size == 0)
        {
            return;
        }
#if defined(__aarch64__)
        const auto* address = static_cast<const uint8_t*>(virtual_addr_) + offset;
        invalidate_cache_range(address, size);
#else
        const int rc = simaai_dmabuf_invalidate(simaai_dmabuf_ptr_);
        if (rc < 0)
        {
            throw std::runtime_error(fmt::format(
                "Failed to invalidate MLA buffer {}: {}",
                name_,
                std::strerror(-rc)));
        }
#endif
    }

    void MlaBuffer::swap_storage(MlaBuffer& other)
    {
        if (size_padded_ != other.size_padded_)
        {
            throw std::invalid_argument("Cannot swap MLA buffers with different allocation sizes");
        }
        std::swap(simaai_dmabuf_ptr_, other.simaai_dmabuf_ptr_);
        // Keep allocation identity with storage so MLA-RT refreshes cached imports.
        std::swap(allocation_generation_, other.allocation_generation_);
        std::swap(physical_addr_, other.physical_addr_);
        std::swap(virtual_addr_, other.virtual_addr_);
    }

    void MlaBuffer::clear(bool flush)
    {
        if (!simaai_dmabuf_ptr_ || !virtual_addr_)
        {
            throw std::logic_error("cannot clear an unallocated MLA buffer");
        }
        std::memset(virtual_addr_, 0, size_padded_);
        if (flush)
        {
            flush_cache();
        }
    }


    void MlaBuffer::load_file(const std::filesystem::path& file_name)
    {
        const size_t file_size = std::filesystem::file_size(file_name);
        if (file_size != size_)
        {
            throw std::runtime_error(fmt::format(
                "Invalid size for {}: expected {} bytes, got {}",
                file_name.string(),
                size_,
                file_size));
        }
        std::ifstream stream(file_name, std::ios::binary);
        load_stream(stream);
    }


    void MlaBuffer::load_stream(std::istream& stream)
    {
        if (!simaai_dmabuf_ptr_ || !virtual_addr_)
        {
            throw std::logic_error("cannot load an unallocated MLA buffer");
        }
        const size_t row_size = checked_mul_size(
            shape_.back(),
            elem_size_,
            "MLA stream row size overflow");
        const size_t padded_row_size = checked_round_up_size(
            row_size,
            MlaRowSize,
            "MLA stream padded row size overflow");
        if (align_last_dim_ && row_size != padded_row_size)
        {
            const size_t num_rows = size_ / row_size;
            for (size_t i = 0; i < num_rows; ++i)
            {
                stream.read(
                    reinterpret_cast<char*>(virtual_addr_) + i * padded_row_size,
                    row_size);
            }
        }
        else
        {
            stream.read(reinterpret_cast<char*>(virtual_addr_), size_);
        }
        if (!stream)
        {
            throw std::runtime_error(fmt::format("Failed to load buffer {}", name_));
        }
        flush_cache();
    }


    void MlaBuffer::upload(const void* data, size_t data_begin, size_t data_size, bool flush)
    {
        if (!simaai_dmabuf_ptr_ || !virtual_addr_)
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
            data_size = size_;
        }
        // Upload a full logical tensor, inserting physical MLA row padding when needed.
        if (data_begin != 0 || data_size != size_)
        {
            upload_raw(data, data_begin, data_size, flush);
            return;
        }

        const uint32_t last_dim        = shape_.back() * elem_size_;
        const uint32_t last_dim_padded = round_up_to_row(last_dim);
        if (align_last_dim_ && last_dim != last_dim_padded)
        {
            uint32_t num_last_dims = size_padded_ / last_dim_padded;

            for (uint32_t i = 0; i < num_last_dims; ++i)
            {
                std::memcpy(
                    reinterpret_cast<uint8_t*>(virtual_addr_) + i * last_dim_padded,
                    reinterpret_cast<const uint8_t*>(data) + i * last_dim,
                    last_dim);
            }
        }
        else
        {
            std::memcpy(reinterpret_cast<uint8_t*>(virtual_addr_) + data_begin, data, data_size);
        }
        if (flush)
        {
            flush_cache();
        }
    }


    void MlaBuffer::upload_raw(
        const void* data,
        size_t      destination_offset,
        size_t      size,
        bool        flush)
    {
        // Copy bytes verbatim into a physical MLA buffer offset.
        if (destination_offset > size_padded_ || size > size_padded_ - destination_offset)
        {
            throw std::out_of_range(fmt::format(
                "Upload range [{}, {}) exceeds buffer {} size {}",
                destination_offset,
                destination_offset + size,
                name_,
                size_padded_));
        }
        if (size == 0)
        {
            return;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(virtual_addr_) + destination_offset, data, size);
        if (flush)
        {
            flush_cache(destination_offset, size);
        }
    }


    void MlaBuffer::download(void* data) const
    {
        if (!simaai_dmabuf_ptr_ || !virtual_addr_)
        {
            throw std::logic_error("cannot download an unallocated MLA buffer");
        }
        if (!data)
        {
            throw std::invalid_argument("MLA buffer download destination is null");
        }
        invalidate_cache();
        const size_t logical_row_bytes =
            checked_mul_size(shape_.back(), elem_size_, "MLA download row overflow");
        const size_t physical_row_bytes = checked_round_up_size(
            logical_row_bytes,
            MlaRowSize,
            "MLA download padded row overflow");
        if (align_last_dim_ && logical_row_bytes != physical_row_bytes)
        {
            const size_t row_count = size_padded_ / physical_row_bytes;

            std::memset(data, 0, size_);
            for (size_t i = 0; i < row_count; ++i)
            {
                std::memcpy(
                    reinterpret_cast<uint8_t*>(data) + i * logical_row_bytes,
                    reinterpret_cast<const uint8_t*>(virtual_addr_) + i * physical_row_bytes,
                    logical_row_bytes);
            }
        }
        else
        {
            std::memcpy(data, virtual_addr_, size_);
        }
    }


    uint64_t MlaBuffer::get_buf_addr_offset(
        const std::optional<std::vector<uint32_t>>& begin) const
    {
        if (!begin.has_value())
        {
            return 0;
        }
        if (begin->size() != shape_.size())
        {
            throw std::invalid_argument(fmt::format(
                "Buffer {} slice rank {} does not match allocation rank {}",
                name_,
                begin->size(),
                shape_.size()));
        }

        /*
         * `_stride` is the physical element stride, including the padded MLA row.
         * The previous logical row-major recurrence silently addressed the wrong
         * row whenever align_last_dim was enabled.
         */
        uint64_t element_offset = 0;
        for (std::size_t i = 0; i < shape_.size(); ++i)
        {
            if ((*begin)[i] >= shape_[i])
            {
                throw std::out_of_range(fmt::format(
                    "Buffer {} slice index {} is outside dimension {}",
                    name_,
                    (*begin)[i],
                    shape_[i]));
            }
            const uint64_t stride = static_cast<uint64_t>(stride_[i]);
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
        if (element_offset > std::numeric_limits<uint64_t>::max() / elem_size_)
        {
            throw std::overflow_error("MLA buffer byte offset overflow");
        }
        const uint64_t byte_offset = element_offset * elem_size_;
        if (byte_offset >= size_padded_)
        {
            throw std::out_of_range("MLA buffer slice starts outside allocation");
        }
        return byte_offset;
    }


    uint64_t MlaBuffer::get_buf_len(const std::optional<std::vector<uint32_t>>& shape) const
    {
        if (shape.has_value())
        {
            if (shape->size() != shape_.size())
            {
                throw std::invalid_argument(fmt::format(
                    "Buffer {} slice rank {} does not match allocation rank {}",
                    name_,
                    shape->size(),
                    shape_.size()));
            }
            for (const uint32_t dim : *shape)
            {
                if (dim == 0)
                {
                    throw std::invalid_argument("MLA buffer slice has a zero-sized dimension");
                }
            }
            size_t size = checked_mul_size(
                shape->back(),
                elem_size_,
                "MLA buffer slice row size overflow");
            if (align_last_dim_)
            {
                size = checked_round_up_size(
                    size,
                    MlaRowSize,
                    "MLA buffer slice padded row size overflow");
            }
            for (std::size_t i = 0; i + 1 < shape->size(); ++i)
            {
                size = checked_mul_size(
                    size,
                    (*shape)[i],
                    "MLA buffer slice size overflow");
            }
            if (size > size_padded_)
            {
                throw std::out_of_range("MLA buffer slice is larger than its allocation");
            }
            return size;
        }
        else
        {
            return size_padded_;
        }
    }


    uint64_t MlaBuffer::get_buf_addr(
        const std::optional<std::vector<uint32_t>>& begin) const
    {
        if (!simaai_dmabuf_ptr_ || physical_addr_ == 0)
        {
            throw std::logic_error("cannot address an unallocated MLA buffer");
        }
        const uint64_t offset = get_buf_addr_offset(begin);
        if (offset > std::numeric_limits<uint64_t>::max() - physical_addr_)
        {
            throw std::overflow_error("MLA buffer physical address overflow");
        }
        return physical_addr_ + offset;
    }


    void MlaBuffer::print(
        std::ostream&                               s,
        const std::optional<std::vector<uint32_t>>& override_begin,
        const std::optional<std::vector<uint32_t>>& override_shape) const
    {
        // Basic info.
        assert(!shape_.empty());
        s << name_ << " (" << shape_[0];
        for (uint32_t i = 1; i < shape_.size(); ++i)
        {
            s << ", " << shape_[i];
        }
        s << ") " << dtype_ << '\n';

        std::vector<uint32_t> begin = override_begin.value_or(std::vector<uint32_t>(shape_.size(), 0));
        std::vector<uint32_t> shape = override_shape.value_or(std::vector<uint32_t>(shape_.begin(), shape_.end()));
        assert(begin.size() == shape_.size());
        assert(shape.size() == shape_.size());
        s << "begin = (" << begin[0];
        for (uint32_t i = 1; i < begin.size(); ++i)
        {
            assert(begin[i] >= 0 && begin[i] < shape_[i]);
            s << ", " << begin[i];
        }
        s << "), shape = (" << shape[0];
        for (uint32_t i = 1; i < shape.size(); ++i)
        {
            assert(shape[i] > 0 && begin[i] + shape[i] < shape_[i]);
            s << ", " << shape[i];
        }
        s << ")" << '\n';

        // Invalidate the cache to ensure the content is up to date.
        invalidate_cache();

        // Array content.
        if (dtype_ == "int8")
        {
            print_content<int8_t>(s, 0, reinterpret_cast<int8_t*>(virtual_addr_), begin, shape);
        }
        else if (dtype_ == "uint8")
        {
            print_content<uint8_t>(s, 0, reinterpret_cast<uint8_t*>(virtual_addr_), begin, shape);
        }
        else if (dtype_ == "bfloat16")
        {
            print_content<Eigen::bfloat16>(
                s,
                0,
                reinterpret_cast<Eigen::bfloat16*>(virtual_addr_),
                begin,
                shape);
        }
        else if (dtype_ == "float32")
        {
            print_content<float>(s, 0, reinterpret_cast<float*>(virtual_addr_), begin, shape);
        }
        else if (dtype_ == "int32")
        {
            print_content<int32_t>(s, 0, reinterpret_cast<int32_t*>(virtual_addr_), begin, shape);
        }
        else
        {
            throw std::runtime_error(fmt::format("Unsupported print dtype: {}", dtype_));
        }

        // Flush ostream.
        s << std::flush;
    }


    template <typename T_Type>
    void MlaBuffer::print_content(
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
        if (level + 1 == shape_.size())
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
                print_content<T_Type>(s, level + 1, curr_ptr + stride_[level] * idx, begin, shape);
                prev_idx = idx;
            }
            s << indent << "]" << '\n';
        }
    }


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer* buf_ptr) :
        buf_ptr_(buf_ptr), begins_(std::nullopt), shapes_(std::nullopt) {}


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer*            buf_ptr,
        std::vector<uint32_t> begins) :
        buf_ptr_(buf_ptr), begins_(std::move(begins)), shapes_(std::nullopt) {}


    MlaBufferSlice::MlaBufferSlice(
        MlaBuffer*            buf_ptr,
        std::vector<uint32_t> begins,
        std::vector<uint32_t> shapes) :
        buf_ptr_(buf_ptr), begins_(std::move(begins)), shapes_(std::move(shapes)) {}


    void MlaBufferSlice::bind(
        MlaBuffer*                      buf_ptr,
        std::initializer_list<uint32_t> begins)
    {
        buf_ptr_ = buf_ptr;
        if (!begins_.has_value())
        {
            begins_.emplace();
        }
        begins_->assign(begins);
    }


    uint64_t MlaBufferSlice::get_buf_addr() const
    {
        return buf_ptr_ ? buf_ptr_->get_buf_addr(begins_) : 0;
    }


    uint64_t MlaBufferSlice::get_buf_addr(
        const std::optional<std::vector<uint32_t>>& begins) const
    {
        return buf_ptr_ ? buf_ptr_->get_buf_addr(begins) : 0;
    }


    uint64_t MlaBufferSlice::get_byte_offset() const
    {
        if (!buf_ptr_)
        {
            throw std::invalid_argument("MLA buffer slice has no parent");
        }
        return buf_ptr_->get_buf_addr_offset(begins_);
    }


    void MlaBufferSlice::write_to_file(const std::filesystem::path& file_name) const
    {
        std::filesystem::create_directories(file_name.parent_path());
        std::ofstream out_file(file_name, std::ios::out | std::ios::binary);

        assert(buf_ptr_ != nullptr);
        const uint64_t byte_offset = buf_ptr_->get_buf_addr_offset(begins_);
        const uint64_t num_bytes   = buf_ptr_->get_buf_len(shapes_);
        /*
         * Size and offset are individually checked by MLABuffer.  Check their
         * combined envelope as well: a small slice near the end of an allocation
         * must not make a file export read beyond the mapped dma-buf.
         */
        if (byte_offset > buf_ptr_->get_allocation_size() || num_bytes > buf_ptr_->get_allocation_size() - byte_offset)
        {
            throw std::out_of_range("MLA buffer slice export exceeds allocation");
        }
        if (num_bytes > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()))
        {
            throw std::overflow_error("MLA buffer slice is too large for stream I/O");
        }
        buf_ptr_->invalidate_cache(byte_offset, num_bytes);
        const char* ptr = reinterpret_cast<const char*>(buf_ptr_->get_virtual_addr())
                          + byte_offset;

        out_file.write(ptr, static_cast<std::streamsize>(num_bytes));
        out_file.close();
    }


} // namespace simaai::llima
