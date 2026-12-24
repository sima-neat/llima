#pragma once

#include "EigenTypes.hpp"
#include "MlaModel.hpp"
#include "language/MediaSpan.hpp"
#include "package/ModelResources.hpp"

namespace simaai::llima
{
    struct PreprocessedImage;
    struct AudioInput;

    // Unified projects independent image patches or PCM frames directly into language embedding rows.
    class UnifiedMediaProjector
    {
    public:

        explicit UnifiedMediaProjector(const ModelResources<VlmConfig>& resources);

        using OutputMap      = std::map<uint8_t, MlaBufferSlice>;
        using EncodedOutputs = std::vector<std::vector<std::byte>>;

        void project_image(const PreprocessedImage& image, const OutputMap& outputs);
        void project_audio(const AudioInput& audio, const OutputMap& outputs);
        EncodedOutputs encode_image(const PreprocessedImage& image);

    private:

        // With no prompt destination, retain the projected image for encode_images().
        EncodedOutputs project(MediaKind kind,
                               std::span<const Eigen::bfloat16> features,
                               std::span<const uint16_t> positions,
                               const OutputMap* destinations);

        const VlmConfig& cfg_;
        std::vector<Eigen::bfloat16> position_table_;
        std::map<std::string, MlaBuffer> buffers_;
        std::vector<MlaBuffer*> outputs_;
        std::unique_ptr<MlaModelWithBuffer> image_model_, audio_model_;
    };
} // namespace simaai::llima
