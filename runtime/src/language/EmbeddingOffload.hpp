#pragma once

// Private runtime implementation; not part of the installed API.
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace simaai::llima
{

    enum class EmbeddingOffloadMode
    {
        Auto,
        Off,
        On
    };
    EmbeddingOffloadMode GetEmbeddingOffloadMode();
    bool                 IsEmbeddingFileOnNvme(const std::filesystem::path& path);
    bool                 IsEmbeddingDeviceOnNvme(const std::filesystem::path& device);

    // Owns an open embedding file and gathers requested rows into caller-provided memory.
    class DiskEmbeddingTable
    {
    public:

        DiskEmbeddingTable(const std::filesystem::path& path, size_t rows, size_t row_bytes);
        ~DiskEmbeddingTable();
        DiskEmbeddingTable(const DiskEmbeddingTable&)            = delete;
        DiskEmbeddingTable& operator=(const DiskEmbeddingTable&) = delete;
        // Copies only requested rows; caller owns MLA cache maintenance. Repeated
        // token IDs within a gather reuse the first destination row.
        void Gather(std::span<const uint32_t> ids, void* destination, size_t stride);

    private:

        int                   m_Fd = -1;
        size_t                m_Rows;
        size_t                m_RowBytes;
        std::filesystem::path m_Path;
    };

    // Owns the disk-backed token and optional per-layer embedding tables shared by a model.
    struct EmbeddingOffload
    {
        std::unique_ptr<DiskEmbeddingTable> Normal;
        std::unique_ptr<DiskEmbeddingTable> PerLayer;
    };

} // namespace simaai::llima
