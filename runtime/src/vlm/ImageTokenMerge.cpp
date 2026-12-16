#include "vlm/ImageTokenMerge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include <Eigen/Dense>

#include "language/ImageTokenLayout.hpp"


namespace simaai::llima
{

    namespace
    {

        using RowMatrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        size_t row_stride(const std::vector<std::byte>& output, size_t num_tokens, size_t min_row_bytes)
        {
            if (num_tokens == 0 || output.size() % num_tokens != 0 || output.size() / num_tokens < min_row_bytes)
            {
                throw std::invalid_argument("Vision output does not hold one row per image token");
            }
            return output.size() / num_tokens;
        }

        float read_bf16(const std::byte* bytes)
        {
            Eigen::bfloat16 value;
            std::memcpy(&value, bytes, sizeof(value));
            return static_cast<float>(value);
        }

        void write_bf16(std::byte* bytes, float value)
        {
            const Eigen::bfloat16 rounded(value);
            std::memcpy(bytes, &rounded, sizeof(rounded));
        }

    } // namespace


    ImageTokenMergePlan
    plan_image_token_merge(std::span<const float> rows, size_t num_tokens, size_t dim, double fraction)
    {
        if (rows.size() != num_tokens * dim || num_tokens > UINT16_MAX + 1 || fraction < 0.0 || fraction > 0.5)
        {
            throw std::invalid_argument("Image token merging needs [num_tokens, dim] rows and a fraction up to 0.5");
        }
        const size_t num_merged = num_tokens - count_kept_image_tokens(num_tokens, fraction);
        const size_t num_src = (num_tokens + 1) / 2, num_dst = num_tokens / 2;
        Eigen::Map<const RowMatrix> x(rows.data(), num_tokens, dim);
        RowMatrix src(num_src, dim), dst(num_dst, dim);
        for (size_t i = 0; i < num_src; ++i) { src.row(i) = x.row(2 * i).normalized(); }
        for (size_t i = 0; i < num_dst; ++i) { dst.row(i) = x.row(2 * i + 1).normalized(); }
        const RowMatrix similarity = src * dst.transpose();
        std::vector<float> best(num_src, -2.0f);
        std::vector<size_t> match(num_src, 0);
        for (size_t i = 0; i < num_src && num_dst > 0; ++i)
        {
            Eigen::Index j = 0;
            best[i]        = similarity.row(i).maxCoeff(&j);
            match[i]       = 2 * static_cast<size_t>(j) + 1;
        }
        std::vector<size_t> order(num_src);
        std::iota(order.begin(), order.end(), size_t { 0 });
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return best[a] > best[b]; });

        std::vector<std::vector<uint16_t>> merged_into(num_tokens);
        std::vector<bool> kept(num_tokens, true);
        for (size_t k = 0; k < std::min(num_merged, num_dst > 0 ? num_src : size_t { 0 }); ++k)
        {
            const size_t s = 2 * order[k];
            merged_into[match[order[k]]].push_back(static_cast<uint16_t>(s));
            kept[s] = false;
        }
        ImageTokenMergePlan plan;
        for (size_t t = 0; t < num_tokens; ++t)
        {
            if (!kept[t]) { continue; }
            plan.cells.push_back(static_cast<uint16_t>(t));
            auto& group = plan.groups.emplace_back(1, static_cast<uint16_t>(t));
            group.insert(group.end(), merged_into[t].begin(), merged_into[t].end());
        }
        return plan;
    }


    std::vector<float> read_vision_embeddings(std::span<const std::vector<std::byte>> outputs,
                                              const VisionOutputLayout& layout)
    {
        const size_t n = layout.num_tokens, dim = layout.hidden_size;
        if (outputs.empty() || (layout.quantized && outputs.size() < 2))
        {
            throw std::invalid_argument("Vision outputs lack the embeddings or their scales");
        }
        std::vector<float> rows(n * dim);
        if (layout.quantized)
        {
            const size_t value_stride = row_stride(outputs[0], n, dim);
            const size_t scale_stride = row_stride(outputs[1], n, sizeof(Eigen::bfloat16));
            for (size_t t = 0; t < n; ++t)
            {
                const float step = read_bf16(outputs[1].data() + t * scale_stride) / 127.0f;
                const auto* q    = reinterpret_cast<const int8_t*>(outputs[0].data() + t * value_stride);
                for (size_t c = 0; c < dim; ++c) { rows[t * dim + c] = static_cast<float>(q[c]) * step; }
            }
            return rows;
        }
        const size_t stride = row_stride(outputs[0], n, dim * sizeof(Eigen::bfloat16));
        for (size_t t = 0; t < n; ++t)
        {
            for (size_t c = 0; c < dim; ++c)
            {
                rows[t * dim + c] = read_bf16(outputs[0].data() + t * stride + c * sizeof(Eigen::bfloat16));
            }
        }
        return rows;
    }


    std::vector<std::vector<std::byte>> merge_vision_outputs(std::span<const std::vector<std::byte>> outputs,
                                                             const VisionOutputLayout& layout,
                                                             const ImageTokenMergePlan& plan)
    {
        const size_t n = layout.num_tokens, dim = layout.hidden_size, kept = plan.cells.size();
        if (plan.groups.size() != kept) { throw std::invalid_argument("Malformed image token merge plan"); }
        std::vector<std::vector<std::byte>> merged(outputs.size());
        std::vector<float> mean(dim);

        // Copies a row that nothing merged into; returns false for a kept token that averages several.
        const auto copy_unmerged = [&](size_t port, size_t k, size_t stride) {
            if (plan.groups[k].size() != 1) { return false; }
            std::memcpy(merged[port].data() + k * stride, outputs[port].data() + plan.cells[k] * stride, stride);
            return true;
        };
        const auto bf16_mean = [&](size_t port, size_t k, size_t stride) {
            std::fill(mean.begin(), mean.end(), 0.0f);
            for (const auto t : plan.groups[k])
            {
                for (size_t c = 0; c < dim; ++c)
                {
                    mean[c] += read_bf16(outputs[port].data() + t * stride + c * sizeof(Eigen::bfloat16));
                }
            }
            for (size_t c = 0; c < dim; ++c)
            {
                write_bf16(merged[port].data() + k * stride + c * sizeof(Eigen::bfloat16),
                           mean[c] / static_cast<float>(plan.groups[k].size()));
            }
        };

        size_t first_bf16_port = 0;
        if (layout.quantized)
        {
            if (outputs.size() < 2) { throw std::invalid_argument("Vision outputs lack the embedding scales"); }
            const size_t value_stride = row_stride(outputs[0], n, dim);
            const size_t scale_stride = row_stride(outputs[1], n, sizeof(Eigen::bfloat16));
            merged[0].assign(kept * value_stride, std::byte { 0 });
            merged[1].assign(kept * scale_stride, std::byte { 0 });
            const auto embeddings = read_vision_embeddings(outputs, layout);
            for (size_t k = 0; k < kept; ++k)
            {
                if (copy_unmerged(0, k, value_stride))
                {
                    copy_unmerged(1, k, scale_stride);
                    continue;
                }
                std::fill(mean.begin(), mean.end(), 0.0f);
                for (const auto t : plan.groups[k])
                {
                    for (size_t c = 0; c < dim; ++c) { mean[c] += embeddings[t * dim + c]; }
                }
                float amax = 0.0f;
                for (auto& value : mean)
                {
                    value /= static_cast<float>(plan.groups[k].size());
                    amax = std::max(amax, std::abs(value));
                }
                const Eigen::bfloat16 scale(amax);
                std::memcpy(merged[1].data() + k * scale_stride, &scale, sizeof(scale));
                const float inv = static_cast<float>(scale) > 0.0f ? 127.0f / static_cast<float>(scale) : 0.0f;
                auto* q         = reinterpret_cast<int8_t*>(merged[0].data() + k * value_stride);
                for (size_t c = 0; c < dim; ++c)
                {
                    q[c] = static_cast<int8_t>(std::clamp(std::nearbyint(mean[c] * inv), -127.0f, 127.0f));
                }
            }
            first_bf16_port = 2;
        }
        // BF16 embeddings and deepstack features.
        for (size_t port = first_bf16_port; port < outputs.size(); ++port)
        {
            const size_t stride = row_stride(outputs[port], n, dim * sizeof(Eigen::bfloat16));
            merged[port].assign(kept * stride, std::byte { 0 });
            for (size_t k = 0; k < kept; ++k)
            {
                if (!copy_unmerged(port, k, stride)) { bf16_mean(port, k, stride); }
            }
        }
        return merged;
    }

} // namespace simaai::llima
