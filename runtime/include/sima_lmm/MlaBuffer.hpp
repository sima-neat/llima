
#pragma once

#include <filesystem>
#include <initializer_list>
#include <istream>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <fmt/format.h>

#include "Utils.hpp"

using SimaaiDmabufT = struct simaai_dmabuf;


namespace simaai::llima
{

    // Owns a DMA allocation with tensor shape, type and MLA row-padding information.
    // Handles host transfers and cache maintenance for the allocation.
    class MlaBuffer
    {
    public:

        MlaBuffer(
            std::string         name,
            std::vector<size_t> shape,
            std::string         dtype,
            bool                align_last_dim);
        ~MlaBuffer();
        MlaBuffer(const MlaBuffer&)            = delete;
        MlaBuffer& operator=(const MlaBuffer&) = delete;
        MlaBuffer(MlaBuffer&&)                 = delete;
        MlaBuffer& operator=(MlaBuffer&&)      = delete;
        void       allocate();
        void       try_allocate()
        {
            if (!simaai_dmabuf_ptr_)
            {
                allocate();
            }
        }
        void free();
        void clear(bool flush = true);
        // Load exactly one raw, unpadded tensor payload from a file.
        void load_file(const std::filesystem::path& file_name);
        // Load the next raw, unpadded tensor payload from a stream.
        // MLA row padding is inserted when this buffer requires it.
        void load_stream(std::istream& stream);
        void upload(
            const void* data,
            size_t      data_begin = 0,
            size_t      data_size  = 0,
            bool        flush      = true);
        void upload_raw(
            const void* data,
            size_t      destination_offset,
            size_t      size,
            bool        flush = true);
        void                   download(void* data) const;
        [[nodiscard]] uint64_t get_buf_addr_offset(
            const std::optional<std::vector<uint32_t>>& begin = std::nullopt) const;
        [[nodiscard]] uint64_t get_buf_addr(
            const std::optional<std::vector<uint32_t>>& begin = std::nullopt) const;
        [[nodiscard]] uint64_t get_buf_len(
            const std::optional<std::vector<uint32_t>>& shape = std::nullopt) const;
        void flush_cache() const;
        void flush_cache(size_t offset, size_t size) const;
        void invalidate_cache() const;
        void invalidate_cache(size_t offset, size_t size) const;
        void swap_storage(MlaBuffer& other);

        [[nodiscard]] const std::string&         get_name() const { return name_; }
        [[nodiscard]] const std::string&         get_dtype() const { return dtype_; }
        [[nodiscard]] uint8_t                    get_elem_size() const { return elem_size_; }
        [[nodiscard]] const std::vector<size_t>& get_shape() const { return shape_; }
        [[nodiscard]] size_t                     get_num_elems() const { return size_ / elem_size_; }
        [[nodiscard]] size_t                     get_allocation_size() const { return size_padded_; }
        [[nodiscard]] void*                      get_virtual_addr() const { return virtual_addr_; }
        [[nodiscard]] uint64_t                   get_allocation_generation() const { return allocation_generation_; }
        [[nodiscard]] int                        get_dmabuf_fd() const;

        void print(
            std::ostream&                               s,
            const std::optional<std::vector<uint32_t>>& override_begin = std::nullopt,
            const std::optional<std::vector<uint32_t>>& override_shape = std::nullopt) const;

    private:

        template <typename T_Type>
        void print_content(
            std::ostream&                s,
            uint32_t                     level,
            const T_Type*                curr_ptr,
            const std::vector<uint32_t>& begin,
            const std::vector<uint32_t>& shape) const;

        std::string         name_;
        std::vector<size_t> shape_;
        std::string         dtype_;
        uint8_t             elem_size_;
        bool                align_last_dim_;

        size_t size_;
        size_t size_padded_;
        // Physical element strides.  These include MLA row padding and are
        // unsigned because a negative tensor stride is never valid here.
        std::vector<uint64_t> stride_;
        SimaaiDmabufT*        simaai_dmabuf_ptr_ { nullptr };
        uint64_t              allocation_generation_ = 0;
        uint64_t              physical_addr_         = 0;
        void*                 virtual_addr_ { nullptr };
    };


    inline std::ostream& operator<<(std::ostream& s, const MlaBuffer& buf)
    {
        buf.print(s);
        return s;
    }


    // Non-owning tensor region used to bind part of an MLABuffer to a program port.
    // The backing buffer must remain alive while the slice is used.
    class MlaBufferSlice
    {
        friend class MlaModelWithBuffer;

    public:

        // Implicit on purpose: a buffer is its whole slice, as std::string is a std::string_view.
        MlaBufferSlice(MlaBuffer* buf_ptr = nullptr); // NOLINT(google-explicit-constructor)
        MlaBufferSlice(MlaBuffer* buf_ptr, std::vector<uint32_t> begins);
        MlaBufferSlice(
            MlaBuffer*            buf_ptr,
            std::vector<uint32_t> begins,
            std::vector<uint32_t> shapes);

        [[nodiscard]] MlaBuffer*  get_buf_ptr() const { return buf_ptr_; }
        [[nodiscard]] uint64_t    get_buf_addr() const;
        [[nodiscard]] uint64_t    get_buf_addr(const std::optional<std::vector<uint32_t>>& begins) const;
        [[nodiscard]] const auto& get_buf_begins() const { return begins_; }
        [[nodiscard]] const auto& get_buf_shapes() const { return shapes_; }
        [[nodiscard]] uint64_t    get_byte_offset() const;

        void write_to_file(const std::filesystem::path& file_name) const;

    private:

        void bind(
            MlaBuffer*                      buf_ptr,
            std::initializer_list<uint32_t> begins);

        MlaBuffer*                           buf_ptr_;
        std::optional<std::vector<uint32_t>> begins_;
        std::optional<std::vector<uint32_t>> shapes_;
    };


    inline std::ostream& operator<<(std::ostream& s, const MlaBufferSlice& buf)
    {
        buf.get_buf_ptr()->print(s, buf.get_buf_begins(), buf.get_buf_shapes());
        return s;
    }


} // namespace simaai::llima
