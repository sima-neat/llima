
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
        void       Allocate();
        void       TryAllocate()
        {
            if (!m_SimaaiDmabufPtr)
            {
                Allocate();
            }
        }
        void Free();
        void Clear(bool flush = true);
        // Load exactly one raw, unpadded tensor payload from a file.
        void LoadFile(const std::filesystem::path& file_name);
        // Load the next raw, unpadded tensor payload from a stream.
        // MLA row padding is inserted when this buffer requires it.
        void LoadStream(std::istream& stream);
        void Upload(
            const void* data,
            size_t      data_begin = 0,
            size_t      data_size  = 0,
            bool        flush      = true);
        void UploadRaw(
            const void* data,
            size_t      destination_offset,
            size_t      size,
            bool        flush = true);
        void                   Download(void* data) const;
        [[nodiscard]] uint64_t GetBufAddrOffset(
            const std::optional<std::vector<uint32_t>>& begin = std::nullopt) const;
        [[nodiscard]] uint64_t GetBufAddr(
            const std::optional<std::vector<uint32_t>>& begin = std::nullopt) const;
        [[nodiscard]] uint64_t GetBufLen(
            const std::optional<std::vector<uint32_t>>& shape = std::nullopt) const;
        void FlushCache() const;
        void FlushCache(size_t offset, size_t size) const;
        void InvalidateCache() const;
        void InvalidateCache(size_t offset, size_t size) const;
        void SwapStorage(MlaBuffer& other);

        [[nodiscard]] const std::string&         GetName() const { return m_Name; }
        [[nodiscard]] const std::string&         GetDtype() const { return m_Dtype; }
        [[nodiscard]] uint8_t                    GetElemSize() const { return m_ElemSize; }
        [[nodiscard]] const std::vector<size_t>& GetShape() const { return m_Shape; }
        [[nodiscard]] size_t                     GetNumElems() const { return m_Size / m_ElemSize; }
        [[nodiscard]] size_t                     GetAllocationSize() const { return m_SizePadded; }
        [[nodiscard]] void*                      GetVirtualAddr() const { return m_VirtualAddr; }
        [[nodiscard]] uint64_t                   GetAllocationGeneration() const { return m_AllocationGeneration; }
        [[nodiscard]] int                        GetDmabufFd() const;

        void Print(
            std::ostream&                               s,
            const std::optional<std::vector<uint32_t>>& override_begin = std::nullopt,
            const std::optional<std::vector<uint32_t>>& override_shape = std::nullopt) const;

    private:

        template <typename T_Type>
        void PrintContent(
            std::ostream&                s,
            uint32_t                     level,
            const T_Type*                curr_ptr,
            const std::vector<uint32_t>& begin,
            const std::vector<uint32_t>& shape) const;

        std::string         m_Name;
        std::vector<size_t> m_Shape;
        std::string         m_Dtype;
        uint8_t             m_ElemSize;
        bool                m_AlignLastDim;

        size_t m_Size;
        size_t m_SizePadded;
        // Physical element strides.  These include MLA row padding and are
        // unsigned because a negative tensor stride is never valid here.
        std::vector<uint64_t> m_Stride;
        SimaaiDmabufT*        m_SimaaiDmabufPtr { nullptr };
        uint64_t              m_AllocationGeneration = 0;
        uint64_t              m_PhysicalAddr         = 0;
        void*                 m_VirtualAddr { nullptr };
    };


    inline std::ostream& operator<<(std::ostream& s, const MlaBuffer& buf)
    {
        buf.Print(s);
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

        [[nodiscard]] MlaBuffer*  GetBufPtr() const { return m_BufPtr; }
        [[nodiscard]] uint64_t    GetBufAddr() const;
        [[nodiscard]] uint64_t    GetBufAddr(const std::optional<std::vector<uint32_t>>& begins) const;
        [[nodiscard]] const auto& GetBufBegins() const { return m_Begins; }
        [[nodiscard]] const auto& GetBufShapes() const { return m_Shapes; }
        [[nodiscard]] uint64_t    GetByteOffset() const;

        void WriteToFile(const std::filesystem::path& file_name) const;

    private:

        void Bind(
            MlaBuffer*                      buf_ptr,
            std::initializer_list<uint32_t> begins);

        MlaBuffer*                           m_BufPtr;
        std::optional<std::vector<uint32_t>> m_Begins;
        std::optional<std::vector<uint32_t>> m_Shapes;
    };


    inline std::ostream& operator<<(std::ostream& s, const MlaBufferSlice& buf)
    {
        buf.GetBufPtr()->Print(s, buf.GetBufBegins(), buf.GetBufShapes());
        return s;
    }


} // namespace simaai::llima
