#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>


namespace simaai::llima
{

    // Which tokens of one image remain after ToMe bipartite soft matching, and what each one averages.
    struct ImageTokenMergePlan
    {
        std::vector<uint16_t> cells;               // Kept tokens' grid cells, increasing.
        std::vector<std::vector<uint16_t>> groups; // Per kept token, the image tokens it averages, itself first.
    };

    // ToMe (Bolya et al., 2023) on one image's token embeddings, rows [num_tokens, dim] in grid order: even
    // tokens are sources and odd tokens destinations, each source's match is its most similar destination
    // (cosine), and the floor(fraction * num_tokens) sources with the best matches merge into their matches.
    ImageTokenMergePlan
    plan_image_token_merge(std::span<const float> rows, size_t num_tokens, size_t dim, double fraction);

    // Outputs of one image as VisionModel::encode returns them: embeddings (int8 if quantized, else BF16),
    // their BF16 scales if quantized (value = q * scale / 127), then BF16 deepstack features. Each holds
    // num_tokens rows of a fixed, possibly padded stride.
    struct VisionOutputLayout
    {
        size_t num_tokens;
        size_t hidden_size;
        bool quantized;
    };

    // The embeddings as floats, rows [num_tokens, hidden_size].
    std::vector<float> read_vision_embeddings(std::span<const std::vector<std::byte>> outputs,
                                              const VisionOutputLayout& layout);

    // Every output reduced to the plan's kept tokens. A kept token is the mean of its group; tokens that
    // nothing merged into keep their bytes, and merged int8 rows are quantized again.
    std::vector<std::vector<std::byte>> merge_vision_outputs(std::span<const std::vector<std::byte>> outputs,
                                                             const VisionOutputLayout& layout,
                                                             const ImageTokenMergePlan& plan);

} // namespace simaai::llima
