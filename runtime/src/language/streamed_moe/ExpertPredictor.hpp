#pragma once

// Predicts a later layer's experts from the current layer's router input, with that layer's
// router gates (or gates fitted for the prediction step by sima_lmm.host.expert_streaming gates).
// Consecutive layers see similar hidden states, so predicted records can be read while the
// current layer runs. Gate files: BF16 [num_layers][num_experts][hidden], little-endian.

#include <cstdint>
#include <span>
#include <vector>

namespace simaai::llima
{

    class ExpertPredictor
    {
    public:

        // From BF16 gate bits (num_layers * num_experts * hidden values).
        ExpertPredictor(std::span<const uint16_t> gates, uint32_t num_layers, uint32_t num_experts, uint32_t hidden);

        // The k highest-scoring experts of layer for hidden state x, best first (ties: lower id).
        [[nodiscard]] std::vector<uint32_t> predict(uint32_t layer, std::span<const float> x, uint32_t k) const;

    private:

        uint32_t num_layers_;
        uint32_t num_experts_;
        uint32_t hidden_;
        // INT8 gates with one scale per expert row: ranking needs only approximate scores, and the
        // CPU's memory bandwidth bounds the per-layer product.
        std::vector<int8_t> gates_;     // [layer][expert][hidden]
        std::vector<float> row_scales_; // [layer][expert]
    };

} // namespace simaai::llima
