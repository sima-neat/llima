#ifndef _SIMA_LLIMA_IMAGE_TOKEN_MERGE_
#define _SIMA_LLIMA_IMAGE_TOKEN_MERGE_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

namespace simaai {
namespace llima {

// Which tokens of an image reach the language model: the image's compiled resolution and, after token
// merging, the grid cells (row-major merged-patch indices) of its tokens in prompt order. Empty cells
// mean the full grid.
struct ImageTokenLayout {
    size_t resolution_idx = 0;
    std::vector<uint16_t> cells;
};


// Tokens an image keeps when `fraction` of its num_tokens are merged away.
inline size_t merged_token_count(size_t num_tokens, double fraction) {
    return num_tokens - static_cast<size_t>(fraction * static_cast<double>(num_tokens));
}


struct MergedImageTokens {
    std::vector<uint16_t> cells;  // Grid cells of the kept tokens, increasing.
    std::vector<uint16_t> sizes;  // How many of the image's tokens each kept token averages.
    std::vector<float> rows;      // Kept token embeddings, [cells.size(), dim].
};


// ToMe bipartite soft matching (Bolya et al. 2023) on one image's token embeddings, rows [num_tokens, dim]:
// even tokens are sources, odd tokens destinations; each source's most similar destination (cosine) is its
// match, and the floor(fraction * num_tokens) sources with the best matches are merged into their
// destinations as size-weighted means, in order of decreasing similarity.
inline MergedImageTokens merge_image_tokens(
    std::span<const float> x, size_t num_tokens, size_t dim, double fraction
) {
    if (x.size() != num_tokens * dim || fraction < 0.0 || fraction >= 1.0 || num_tokens > 65536)
        throw std::invalid_argument("merge_image_tokens: bad shape or fraction");
    const size_t num_merged = num_tokens - merged_token_count(num_tokens, fraction);
    const size_t num_src = (num_tokens + 1) / 2, num_dst = num_tokens / 2;
    using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMatrix> rows(x.data(), num_tokens, dim);
    RowMatrix src(num_src, dim), dst(num_dst, dim);
    for (size_t i = 0; i < num_src; ++i)
        src.row(i) = rows.row(2 * i).normalized();
    for (size_t i = 0; i < num_dst; ++i)
        dst.row(i) = rows.row(2 * i + 1).normalized();
    const RowMatrix similarity = src * dst.transpose();
    std::vector<float> best(num_src, -2.0f);
    std::vector<size_t> match(num_src, 0);
    for (size_t i = 0; i < num_src && num_dst > 0; ++i) {
        Eigen::Index j = 0;
        best[i] = similarity.row(i).maxCoeff(&j);
        match[i] = static_cast<size_t>(j);
    }
    std::vector<size_t> order(num_src);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return best[a] > best[b]; });

    RowMatrix out = rows;
    std::vector<uint16_t> size(num_tokens, 1);
    std::vector<bool> kept(num_tokens, true);
    for (size_t k = 0; k < std::min(num_merged, num_dst > 0 ? num_src : size_t{0}); ++k) {
        const size_t s = 2 * order[k], d = 2 * match[order[k]] + 1;
        out.row(d) = (out.row(d) * static_cast<float>(size[d]) + rows.row(s)) / static_cast<float>(size[d] + 1);
        ++size[d];
        kept[s] = false;
    }
    MergedImageTokens merged;
    for (size_t t = 0; t < num_tokens; ++t) {
        if (!kept[t])
            continue;
        merged.cells.push_back(static_cast<uint16_t>(t));
        merged.sizes.push_back(size[t]);
        merged.rows.insert(merged.rows.end(), out.row(t).data(), out.row(t).data() + dim);
    }
    return merged;
}


// Image embeddings as the vision encoder writes them: per token, int8 values and a BF16 scale that is the
// token's absolute maximum (value = q * scale / 127), the scale at the start of a row of scale_stride bytes.
inline void dequantize_token_row(const uint8_t* values, const uint8_t* scale, size_t dim, float* x) {
    Eigen::bfloat16 s;
    std::memcpy(&s, scale, sizeof(s));
    const float step = static_cast<float>(s) / 127.0f;
    const auto* q = reinterpret_cast<const int8_t*>(values);
    for (size_t c = 0; c < dim; ++c)
        x[c] = static_cast<float>(q[c]) * step;
}


inline void quantize_token_row(const float* x, size_t dim, uint8_t* values, uint8_t* scale) {
    float amax = 0.0f;
    for (size_t c = 0; c < dim; ++c)
        amax = std::max(amax, std::abs(x[c]));
    const Eigen::bfloat16 s(amax);
    std::memcpy(scale, &s, sizeof(s));
    const float inv = static_cast<float>(s) > 0.0f ? 127.0f / static_cast<float>(s) : 0.0f;
    auto* q = reinterpret_cast<int8_t*>(values);
    for (size_t c = 0; c < dim; ++c)
        q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(x[c] * inv), -127.0f, 127.0f));
}


// merge_image_tokens on one image's quantized embeddings: values [num_tokens, dim] and num_tokens scale rows
// of scale_stride bytes. Kept tokens that nothing merged into keep their bytes; merged ones are quantized
// again. Returns the kept tokens' cells, and their values and scale rows in the same layouts.
inline std::vector<uint16_t> merge_quantized_image_tokens(
    std::span<const uint8_t> values, std::span<const uint8_t> scales, size_t num_tokens, size_t dim,
    size_t scale_stride, double fraction, std::vector<uint8_t>& merged_values,
    std::vector<uint8_t>& merged_scales
) {
    if (values.size() != num_tokens * dim || scales.size() != num_tokens * scale_stride
        || scale_stride < sizeof(Eigen::bfloat16))
        throw std::invalid_argument("merge_quantized_image_tokens: buffers do not match the shape");
    std::vector<float> x(num_tokens * dim);
    for (size_t t = 0; t < num_tokens; ++t)
        dequantize_token_row(values.data() + t * dim, scales.data() + t * scale_stride, dim, x.data() + t * dim);
    const auto merged = merge_image_tokens(x, num_tokens, dim, fraction);
    const size_t num_kept = merged.cells.size();
    merged_values.assign(num_kept * dim, 0);
    merged_scales.assign(num_kept * scale_stride, 0);
    for (size_t k = 0; k < num_kept; ++k) {
        const size_t t = merged.cells[k];
        if (merged.sizes[k] == 1) {
            std::memcpy(merged_values.data() + k * dim, values.data() + t * dim, dim);
            std::memcpy(merged_scales.data() + k * scale_stride, scales.data() + t * scale_stride, scale_stride);
        } else {
            quantize_token_row(
                merged.rows.data() + k * dim, dim, merged_values.data() + k * dim,
                merged_scales.data() + k * scale_stride
            );
        }
    }
    return merged.cells;
}

}
}

#endif
