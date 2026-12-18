#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

namespace simaai::llima
{
    // One row of weights per active expert, with stride equal to the compiled group width.
    // The final group of a merged image prompt can end anywhere in that group.
    struct PromptRoutes
    {
        std::vector<uint32_t> experts;
        std::vector<Eigen::bfloat16> weights;
    };

    inline PromptRoutes route_prompt_experts(std::span<const int32_t> indices,
                                             std::span<const Eigen::bfloat16> values,
                                             size_t width,
                                             size_t valid_rows,
                                             size_t num_experts,
                                             size_t top_k)
    {
        if (!valid_rows || valid_rows > width || !top_k || top_k > num_experts || indices.size() != width * top_k
            || values.size() != indices.size())
        {
            throw std::invalid_argument("Invalid MoE prompt routing dimensions");
        }

        PromptRoutes routes;
        routes.weights.resize(num_experts * width, Eigen::bfloat16(0.0f));
        std::vector<int32_t> positions(num_experts, -1);
        for (size_t t = 0; t < valid_rows; ++t)
        {
            for (size_t j = 0; j < top_k; ++j)
            {
                const auto selection = t * top_k + j;
                const auto expert    = indices[selection];
                if (expert < 0 || static_cast<size_t>(expert) >= num_experts)
                {
                    throw std::out_of_range("MoE router emitted an invalid expert index");
                }
                auto& row = positions[expert];
                if (row < 0)
                {
                    row = static_cast<int32_t>(routes.experts.size());
                    routes.experts.push_back(expert);
                }
                routes.weights[static_cast<size_t>(row) * width + t] = values[selection];
            }
        }
        return routes;
    }

    // The n128 kernel gathers eight slots per job. Write only the submitted rows
    // directly into the mapped selector buffer, preserving expert and token order.
    inline std::vector<uint32_t> pack_grouped_experts(std::span<const int32_t> indices,
                                                      std::span<const Eigen::bfloat16> values,
                                                      size_t valid_rows,
                                                      size_t rows,
                                                      std::span<Eigen::bfloat16> selectors,
                                                      std::span<Eigen::bfloat16> scales)
    {
        constexpr size_t width = 128, slots = 8, top_k = 8, num_experts = 256;
        if (!valid_rows || valid_rows > width || (rows != 8 && rows != 16) || indices.size() != width * top_k
            || values.size() != indices.size())
        {
            throw std::invalid_argument("Invalid grouped expert routing dimensions");
        }

        // Index only live rows. Padded router outputs may contain invalid ids.
        std::array<size_t, num_experts> counts {};
        std::array<size_t, num_experts> offsets {};
        std::array<bool, num_experts> seen {};
        std::vector<uint32_t> experts;
        experts.reserve(num_experts);
        for (size_t i = 0; i < valid_rows * top_k; ++i)
        {
            const auto expert = indices[i];
            if (expert < 0 || static_cast<size_t>(expert) >= num_experts)
            {
                throw std::out_of_range("MoE router emitted an invalid expert index");
            }
            if (!seen[expert])
            {
                seen[expert] = true;
                experts.push_back(expert);
            }
            if (float(values[i]) != 0.0f) { ++counts[expert]; }
        }
        std::vector<uint32_t> jobs;
        jobs.reserve(num_experts + valid_rows * top_k / rows);
        for (const auto expert : experts)
        {
            offsets[expert] = jobs.size() * rows;
            jobs.insert(jobs.end(), (counts[expert] + rows - 1) / rows, expert);
        }
        if (jobs.empty()) { throw std::logic_error("Grouped prefill has no active routes"); }
        // Inactive slots share a resident record and have zero selectors and scales.
        jobs.resize((jobs.size() + slots - 1) / slots * slots, jobs.back());
        const size_t used_rows = jobs.size() * rows;
        if (used_rows > scales.size() || used_rows > selectors.size() / width)
        {
            throw std::logic_error("Grouped prefill exceeds selector or scale capacity");
        }
        std::fill_n(selectors.begin(), used_rows * width, Eigen::bfloat16(0.0f));
        std::fill_n(scales.begin(), used_rows, Eigen::bfloat16(0.0f));
        for (size_t i = 0; i < valid_rows * top_k; ++i)
        {
            if (float(values[i]) == 0.0f) { continue; }
            const auto row                     = offsets[indices[i]]++;
            selectors[row * width + i / top_k] = Eigen::bfloat16(1.0f);
            scales[row]                        = values[i];
        }
        return jobs;
    }

    // The last prefill layer and token-wise prefill also use n1. Only decode
    // may reduce the top eight routes, and only under the opt-in 4-2-4 policy.
    inline uint16_t select_qwen35_routes(std::span<Eigen::bfloat16> weights, uint8_t layer, bool reduce_decode)
    {
        if (!reduce_decode) { return static_cast<uint16_t>(weights.size()); }
        if (weights.size() != 8 || layer >= 40) { throw std::invalid_argument("Expected Qwen3.5-35B-A3B routes"); }
        const uint16_t count = layer < 4 || layer >= 32 ? 4 : 2;
        float mass           = 0.0f;
        for (const auto weight : weights.first(count)) { mass += float(weight); }
        if (!(mass > 0.0f) || !std::isfinite(mass)) { throw std::runtime_error("Invalid retained router mass"); }
        const float divisor = std::pow(mass, 0.65f);
        for (auto& weight : weights.first(count)) { weight = Eigen::bfloat16(float(weight) / divisor); }
        return count;
    }
} // namespace simaai::llima
