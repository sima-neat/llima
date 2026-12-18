#include "vlm/ImageTokenMerge.hpp"
#include "TestSupport.hpp"
#include "language/ExpertRouting.hpp"
#include "language/ImageTokenLayout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

using namespace simaai::llima;
using simaai::llima::test::require;
using simaai::llima::test::throws;

namespace
{

    std::vector<std::byte> bf16_rows(const std::vector<float>& x, size_t rows, size_t dim, size_t stride)
    {
        std::vector<std::byte> bytes(rows * stride, std::byte { 0 });
        for (size_t t = 0; t < rows; ++t)
        {
            for (size_t c = 0; c < dim; ++c)
            {
                const Eigen::bfloat16 value(x[t * dim + c]);
                std::memcpy(bytes.data() + t * stride + c * sizeof(value), &value, sizeof(value));
            }
        }
        return bytes;
    }

    float bf16_at(const std::vector<std::byte>& bytes, size_t stride, size_t row, size_t col)
    {
        Eigen::bfloat16 value;
        std::memcpy(&value, bytes.data() + row * stride + col * sizeof(value), sizeof(value));
        return static_cast<float>(value);
    }

    // The fixed input of the reference case: 14 tokens of 5 channels.
    std::vector<float> reference_rows()
    {
        std::vector<float> x(14 * 5);
        for (size_t t = 0; t < 14; ++t)
        {
            for (size_t c = 0; c < 5; ++c)
            {
                x[t * 5 + c] = static_cast<float>(std::sin(t * 0.37 + c * 1.3) + 0.1 * std::cos(t * t * 0.11 + c));
            }
        }
        return x;
    }

    void check_grouped_prefill(size_t rows)
    {
        // 148 text + 147 merged image tokens leave 39 live rows in the last n128 group.
        // The first seven experts each need three or five blocks. The last route changes
        // halfway through, leaving a partial eight-slot submission.
        constexpr size_t width = 128, top_k = 8, valid = 39;
        require(148 + count_kept_image_tokens(196, 0.25) == 2 * width + valid, "Unexpected merged length");
        std::vector<int32_t> indices(width * top_k, -1);
        std::vector<Eigen::bfloat16> values(width * top_k, Eigen::bfloat16(1.0f));
        for (size_t t = 0; t < valid; ++t)
        {
            for (size_t k = 0; k < top_k; ++k)
            {
                indices[t * top_k + k] = static_cast<int32_t>(k == 7 && t >= 19 ? 8 : k);
                values[t * top_k + k]  = Eigen::bfloat16(float(t + k + 1) / 512.0f);
            }
        }
        const auto routes = route_prompt_experts(indices, values, width, valid, 256, top_k);
        std::vector<Eigen::bfloat16> selectors(4 * width * width, Eigen::bfloat16(1.0f));
        std::vector<Eigen::bfloat16> scales(4 * width, Eigen::bfloat16(1.0f));
        const auto jobs     = pack_grouped_experts(indices, values, valid, rows, selectors, scales);
        const size_t blocks = rows == 16 ? 25 : 41;
        require(jobs.size() == blocks + 7, "Expected seven masked slots");
        const auto active_rows = jobs.size() * rows;
        if (active_rows < scales.size())
        {
            require(float(selectors[active_rows * width]) == 1 && float(scales[active_rows]) == 1,
                    "Grouped prefill overwrote unused buffer rows");
        }
        std::vector<float> recovered(9 * width);
        for (size_t row = 0; row < active_rows; ++row)
        {
            size_t selected = 0;
            for (size_t t = 0; t < width; ++t)
            {
                const float entry = float(selectors[row * width + t]);
                if (!entry) { continue; }
                require(entry == 1 && t < valid && row < blocks * rows, "Invalid grouped selector");
                ++selected;
                recovered.at(jobs[row / rows] * width + t) += float(scales[row]);
            }
            require(selected == (float(scales[row]) > 0.0f ? 1u : 0u), "Unmasked scale in packed padding");
        }
        for (size_t i = 0; i < recovered.size(); ++i)
        {
            require(recovered[i] == float(routes.weights[i]), "Grouping changed the contribution of an expert");
        }
        indices[0] = 256;
        require(
            throws<std::out_of_range>([&] { pack_grouped_experts(indices, values, valid, rows, selectors, scales); }),
            "Invalid grouped expert index accepted");
        indices[0] = 0;
        scales.resize(active_rows - 1);
        require(
            throws<std::logic_error>([&] { pack_grouped_experts(indices, values, valid, rows, selectors, scales); }),
            "Undersized grouped scale buffer accepted");
    }

    void check_qwen35_decode_routes()
    {
        for (uint8_t layer = 0; layer < 40; ++layer)
        {
            std::vector<Eigen::bfloat16> weights(8, Eigen::bfloat16(0.125f));
            const auto original = weights;
            require(select_qwen35_routes(weights, layer, false) == 8 && weights == original,
                    "Full routing changed the weights");
            const auto count = select_qwen35_routes(weights, layer, true);
            require(count == (layer >= 4 && layer <= 31 ? 2 : 4), "Wrong layer-dependent expert count");
            const auto expected = Eigen::bfloat16(0.125f / std::pow(count / 8.0f, 0.65f));
            for (size_t i = 0; i < count; ++i) { require(weights[i] == expected, "Wrong partial renormalization"); }
        }
        std::vector<Eigen::bfloat16> zeros(8, Eigen::bfloat16(0.0f));
        require(throws<std::runtime_error>([&] { select_qwen35_routes(zeros, 4, true); }), "Zero mass accepted");
    }

    void check_merged_prompt_routing()
    {
        constexpr size_t width = 128, top_k = 8, experts = 256;
        constexpr size_t text = 148;
        for (const double fraction : { 0.4, 0.5 })
        {
            const size_t tokens = text + count_kept_image_tokens(196, fraction);
            const size_t valid  = tokens % width;
            require(tokens == (fraction == 0.4 ? 266 : 246), "Unexpected Qwen3.5 compact prompt length");

            // Distinct padding sentinels must never reach expert selection or dispatch.
            std::vector<int32_t> indices(width * top_k, -1);
            std::vector<Eigen::bfloat16> weights(width * top_k, Eigen::bfloat16(1.0f));
            for (size_t i = 0; i < valid * top_k; ++i)
            {
                indices[i] = static_cast<int32_t>(i % (2 * top_k));
                weights[i] = Eigen::bfloat16(0.125f);
            }
            const auto routes = route_prompt_experts(indices, weights, width, valid, experts, top_k);
            require(routes.experts.size() == 2 * top_k, "Padding activated an expert");
            for (size_t expert = 0; expert < routes.experts.size(); ++expert)
            {
                for (size_t row = 0; row < width; ++row)
                {
                    const bool active = row < valid && row % 2 == routes.experts[expert] / top_k;
                    require(float(routes.weights[expert * width + row]) == (active ? 0.125f : 0.0f),
                            "Merged prefill routed a weight to the wrong row");
                }
            }
            indices[valid * top_k - 1] = experts;
            require(throws<std::out_of_range>(
                        [&] { route_prompt_experts(indices, weights, width, valid, experts, top_k); }),
                    "Invalid expert in a live row was accepted");
        }
    }

} // namespace

int main()
{
    try
    {
        check_merged_prompt_routing();
        check_grouped_prefill(16);
        check_grouped_prefill(8);
        check_qwen35_decode_routes();
        require(count_kept_image_tokens(180, 0.25) == 135 && count_kept_image_tokens(91, 0.25) == 69
                    && count_kept_image_tokens(1024, 0.25) == 768 && count_kept_image_tokens(64, 0.0) == 64,
                "count_kept_image_tokens");

        // Against a numpy port of ToMe (Bolya et al.) on the reference input: at 25 %, sources 6, 10 and
        // 0 merge into 7, 11 and 1.
        const auto x    = reference_rows();
        const auto plan = plan_image_token_merge(x, 14, 5, 0.25);
        require(plan.cells == std::vector<uint16_t>({ 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13 }), "kept cells");
        require(plan.groups.size() == plan.cells.size(), "one group per kept token");
        require(plan.groups[0] == std::vector<uint16_t>({ 1, 0 }) && plan.groups[5] == std::vector<uint16_t>({ 7, 6 })
                    && plan.groups[8] == std::vector<uint16_t>({ 11, 10 }),
                "merged groups");
        require(plan_image_token_merge(x, 14, 5, 0.0).cells.size() == 14, "fraction 0 keeps every token");
        require(plan_image_token_merge(x, 14, 5, 0.5).cells.size() == 7, "fraction 0.5 merges every source");
        require(throws<std::invalid_argument>([&] { plan_image_token_merge(x, 14, 5, 0.6); }), "fraction above 0.5");
        require(throws<std::invalid_argument>([&] { plan_image_token_merge(x, 13, 5, 0.25); }), "short rows");

        // The prompt holds count_kept_image_tokens placeholders per image, so every plan must keep exactly
        // that many tokens, in grid order, and average each token into exactly one group.
        for (const size_t n : { 1, 2, 3, 13, 14, 196, 257 })
        {
            std::vector<float> rows(n * 4);
            for (size_t i = 0; i < rows.size(); ++i) { rows[i] = static_cast<float>(std::sin(i * 0.73) + 0.01 * i); }
            for (const double fraction : { 0.0, 0.1, 0.25, 1.0 / 3.0, 0.5 })
            {
                const auto merge = plan_image_token_merge(rows, n, 4, fraction);
                std::vector<int> uses(n, 0);
                for (const auto& group : merge.groups)
                {
                    for (const auto t : group) { ++uses[t]; }
                }
                require(merge.cells.size() == count_kept_image_tokens(n, fraction)
                            && std::is_sorted(merge.cells.begin(), merge.cells.end())
                            && std::all_of(uses.begin(), uses.end(), [](int count) { return count == 1; }),
                        "plans keep count_kept_image_tokens tokens and partition the image");
            }
        }

        // BF16 embeddings with padded rows: a kept token is its group's mean; the others keep their bytes.
        const size_t dim = 5, bf16_stride = 16;
        const std::vector<std::vector<std::byte>> bf16_outputs { bf16_rows(x, 14, dim, bf16_stride) };
        const VisionOutputLayout bf16_layout { 14, dim, false };
        const auto merged_bf16 = merge_vision_outputs(bf16_outputs, bf16_layout, plan);
        require(merged_bf16.size() == 1 && merged_bf16[0].size() == plan.cells.size() * bf16_stride, "BF16 shape");
        for (size_t k = 0; k < plan.cells.size(); ++k)
        {
            for (size_t c = 0; c < dim; ++c)
            {
                float mean = 0.0f;
                for (const auto t : plan.groups[k]) { mean += bf16_at(bf16_outputs[0], bf16_stride, t, c); }
                mean /= static_cast<float>(plan.groups[k].size());
                require(bf16_at(merged_bf16[0], bf16_stride, k, c) == static_cast<float>(Eigen::bfloat16(mean)),
                        "BF16 merged rows are the group means");
            }
            if (plan.groups[k].size() == 1)
            {
                require(std::memcmp(merged_bf16[0].data() + k * bf16_stride,
                                    bf16_outputs[0].data() + plan.cells[k] * bf16_stride, bf16_stride)
                            == 0,
                        "BF16 rows nothing merged into keep their bytes");
            }
        }

        // int8 embeddings with BF16 absmax scales in 16-byte rows, then a BF16 deepstack feature.
        const size_t scale_stride = 16;
        std::vector<std::byte> values(14 * dim), scales(14 * scale_stride, std::byte { 0xab });
        for (size_t t = 0; t < 14; ++t)
        {
            float amax = 0.0f;
            for (size_t c = 0; c < dim; ++c) { amax = std::max(amax, std::abs(x[t * dim + c])); }
            const Eigen::bfloat16 scale(amax);
            std::memcpy(scales.data() + t * scale_stride, &scale, sizeof(scale));
            for (size_t c = 0; c < dim; ++c)
            {
                const auto q = static_cast<int8_t>(
                    std::clamp(std::nearbyint(x[t * dim + c] * 127.0f / static_cast<float>(scale)), -127.0f, 127.0f));
                std::memcpy(values.data() + t * dim + c, &q, 1);
            }
        }
        std::vector<float> deep(x.size());
        for (size_t i = 0; i < x.size(); ++i) { deep[i] = 2.0f * x[i] - 0.5f; }
        const std::vector<std::vector<std::byte>> int8_outputs { values, scales,
                                                                 bf16_rows(deep, 14, dim, bf16_stride) };
        const VisionOutputLayout int8_layout { 14, dim, true };
        const auto embeddings  = read_vision_embeddings(int8_outputs, int8_layout);
        const auto int8_plan   = plan_image_token_merge(embeddings, 14, dim, 0.25);
        const auto merged_int8 = merge_vision_outputs(int8_outputs, int8_layout, int8_plan);
        require(merged_int8.size() == 3 && merged_int8[0].size() == int8_plan.cells.size() * dim
                    && merged_int8[1].size() == int8_plan.cells.size() * scale_stride
                    && merged_int8[2].size() == int8_plan.cells.size() * bf16_stride,
                "int8 shapes");
        const auto merged_embeddings = read_vision_embeddings(merged_int8, { int8_plan.cells.size(), dim, true });
        for (size_t k = 0; k < int8_plan.cells.size(); ++k)
        {
            const size_t t = int8_plan.cells[k];
            if (int8_plan.groups[k].size() == 1)
            {
                require(std::memcmp(merged_int8[0].data() + k * dim, values.data() + t * dim, dim) == 0
                            && std::memcmp(merged_int8[1].data() + k * scale_stride, scales.data() + t * scale_stride,
                                           scale_stride)
                                   == 0,
                        "int8 rows nothing merged into keep their bytes");
                continue;
            }
            Eigen::bfloat16 scale;
            std::memcpy(&scale, merged_int8[1].data() + k * scale_stride, sizeof(scale));
            for (size_t c = 0; c < dim; ++c)
            {
                float mean = 0.0f, deep_mean = 0.0f;
                for (const auto s : int8_plan.groups[k])
                {
                    mean += embeddings[s * dim + c];
                    deep_mean += bf16_at(int8_outputs[2], bf16_stride, s, c);
                }
                mean /= static_cast<float>(int8_plan.groups[k].size());
                deep_mean /= static_cast<float>(int8_plan.groups[k].size());
                require(std::abs(merged_embeddings[k * dim + c] - mean)
                            <= 0.5f * static_cast<float>(scale) / 127.0f + 1e-6f,
                        "merged int8 rows are the group means within half a step");
                require(bf16_at(merged_int8[2], bf16_stride, k, c) == static_cast<float>(Eigen::bfloat16(deep_mean)),
                        "deepstack features merge with the same groups");
            }
        }
        require(throws<std::invalid_argument>([&] {
                    merge_vision_outputs(std::vector<std::vector<std::byte>> { values }, int8_layout, int8_plan);
                }),
                "int8 outputs without scales");

        std::cout << "PASS image_token_merge\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL image_token_merge: " << error.what() << '\n';
        return 1;
    }
}
