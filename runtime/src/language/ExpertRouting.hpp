#pragma once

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
} // namespace simaai::llima
