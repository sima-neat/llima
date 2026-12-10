#pragma once

#include "EigenTypes.hpp"
#include "MlaModel.hpp"
#include "language/MediaSpan.hpp"
#include "package/ModelResources.hpp"

namespace simaai::llima
{
    struct PreprocessedImage;
    struct PreprocessedChat;

    // Unified projects independent image patches or PCM frames directly into language embedding rows.
    class UnifiedMediaProjector
    {
    public:

        explicit UnifiedMediaProjector(const ModelResources<VlmConfig>& resources);

        std::vector<std::vector<std::byte>> encode_image(const PreprocessedImage& image);
        void fill_rows(const PreprocessedChat& prompt,
                       const MediaSpan& span,
                       size_t first_row,
                       const std::vector<std::vector<std::byte>>* cached_image,
                       const MlaBufferSlice& embeddings,
                       const MlaBufferSlice* scales);

    private:

        // Each call supplies contiguous output bytes and their byte offset within this request.
        // The optional second output contains the per-row scale for quantized embeddings.
        using WriteOutput = std::function<void(size_t port, size_t offset, std::span<const std::byte> bytes)>;
        void project(MediaKind kind,
                     std::span<const Eigen::bfloat16> features,
                     std::span<const uint16_t> positions,
                     size_t first_row,
                     size_t row_count,
                     const WriteOutput& write);

        const VlmConfig& cfg_;
        std::vector<Eigen::bfloat16> position_table_;
        std::map<std::string, MlaBuffer> buffers_;
        std::vector<MlaBuffer*> outputs_;
        std::unique_ptr<MlaModelWithBuffer> image_model_, audio_model_;
    };
} // namespace simaai::llima
