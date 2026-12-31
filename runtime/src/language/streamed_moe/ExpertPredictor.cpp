#include "language/streamed_moe/ExpertPredictor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <fmt/std.h>

namespace simaai::llima
{

    namespace
    {
        float to_float(uint16_t bf16)
        {
            const uint32_t bits = static_cast<uint32_t>(bf16) << 16;
            float value         = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
    } // namespace

    ExpertPredictor::ExpertPredictor(std::span<const uint16_t> gates,
                                     uint32_t num_layers,
                                     uint32_t num_experts,
                                     uint32_t hidden) :
        num_layers_(num_layers), num_experts_(num_experts), hidden_(hidden)
    {
        const size_t rows = static_cast<size_t>(num_layers) * num_experts;
        if (gates.size() != rows * hidden) { throw std::invalid_argument("Router gate size mismatch"); }
        gates_.resize(gates.size());
        row_scales_.resize(rows);
        for (size_t r = 0; r < rows; ++r)
        {
            float amax = 0.0f;
            for (uint32_t i = 0; i < hidden; ++i) { amax = std::max(amax, std::fabs(to_float(gates[r * hidden + i]))); }
            const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
            row_scales_[r]    = scale;
            for (uint32_t i = 0; i < hidden; ++i)
            {
                gates_[r * hidden + i] = static_cast<int8_t>(std::lrint(to_float(gates[r * hidden + i]) / scale));
            }
        }
    }

    std::vector<uint32_t> ExpertPredictor::predict(uint32_t layer, std::span<const float> x, uint32_t k) const
    {
        if (layer >= num_layers_ || x.size() != hidden_) { throw std::out_of_range("Expert prediction input"); }
        float amax = 0.0f;
        for (const float v : x) { amax = std::max(amax, std::fabs(v)); }
        const float x_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        std::vector<int8_t> xq(hidden_);
        for (uint32_t i = 0; i < hidden_; ++i) { xq[i] = static_cast<int8_t>(std::lrint(x[i] / x_scale)); }
        const int8_t* weights  = gates_.data() + static_cast<size_t>(layer) * num_experts_ * hidden_;
        const float* row_scale = row_scales_.data() + static_cast<size_t>(layer) * num_experts_;
        std::vector<std::pair<float, uint32_t>> scores(num_experts_);
        const int8_t* xp      = xq.data();
        const uint32_t hidden = hidden_;
#pragma omp parallel for num_threads(4) schedule(static)
        for (int e = 0; e < static_cast<int>(num_experts_); ++e)
        {
            const int8_t* row = weights + static_cast<size_t>(e) * hidden;
            int32_t acc       = 0;
            for (uint32_t i = 0; i < hidden; ++i) { acc += int32_t(row[i]) * int32_t(xp[i]); }
            scores[static_cast<size_t>(e)] = { static_cast<float>(acc) * row_scale[e], static_cast<uint32_t>(e) };
        }
        k = std::min(k, num_experts_);
        std::partial_sort(scores.begin(), scores.begin() + k, scores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        std::vector<uint32_t> top(k);
        for (uint32_t i = 0; i < k; ++i) { top[i] = scores[i].second; }
        return top;
    }

} // namespace simaai::llima
