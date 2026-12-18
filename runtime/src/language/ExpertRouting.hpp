#pragma once

#include <algorithm>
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

    // The n128 kernel gathers eight experts' 16-row blocks per invocation. Splitting
    // a busy expert across blocks must preserve every selected token's own scale.
    inline std::vector<uint32_t> pack_grouped_experts(const PromptRoutes& routes,
                                                      size_t valid_rows,
                                                      std::span<Eigen::bfloat16> selectors,
                                                      std::span<Eigen::bfloat16> scales)
    {
        constexpr size_t width = 128, rows = 16, slots = 8;
        if (!valid_rows || valid_rows > width || routes.experts.size() > routes.weights.size() / width)
        {
            throw std::invalid_argument("Invalid grouped expert routing dimensions");
        }
        std::fill(selectors.begin(), selectors.end(), Eigen::bfloat16(0.0f));
        std::fill(scales.begin(), scales.end(), Eigen::bfloat16(0.0f));
        const auto capacity = std::min(scales.size(), selectors.size() / width) / (rows * slots);
        std::vector<uint32_t> jobs;
        jobs.reserve(routes.experts.size());
        for (size_t k = 0; k < routes.experts.size(); ++k)
        {
            size_t used = 0;
            for (size_t t = 0; t < valid_rows; ++t)
            {
                const auto weight = routes.weights[k * width + t];
                if (float(weight) == 0.0f) { continue; }
                if (used % rows == 0)
                {
                    if (jobs.size() >= capacity * slots)
                    {
                        throw std::logic_error("Grouped prefill exceeds selector or scale capacity");
                    }
                    jobs.push_back(routes.experts[k]);
                }
                const size_t row           = (jobs.size() - 1) * rows + used % rows;
                selectors[row * width + t] = Eigen::bfloat16(1.0f);
                scales[row]                = weight;
                ++used;
            }
        }
        if (jobs.empty()) { throw std::logic_error("Grouped prefill has no active routes"); }
        // Fill inactive ports with a resident record. Their selectors and scales are zero.
        while (jobs.size() % slots) { jobs.push_back(jobs.back()); }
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
