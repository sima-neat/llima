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
    EmbeddingOffloadMode get_embedding_offload_mode();
    bool                 is_embedding_file_on_nvme(const std::filesystem::path& path);
    bool                 is_embedding_device_on_nvme(const std::filesystem::path& device);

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
        void gather(std::span<const uint32_t> ids, void* destination, size_t stride);

    private:

        int                   fd_ = -1;
        size_t                rows_;
        size_t                row_bytes_;
        std::filesystem::path path_;
    };

    // Owns the disk-backed token and optional per-layer embedding tables shared by a model.
    struct EmbeddingOffload
    {
        std::unique_ptr<DiskEmbeddingTable> normal;
        std::unique_ptr<DiskEmbeddingTable> per_layer;
    };

} // namespace simaai::llima
