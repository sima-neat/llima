#ifndef _SIMA_LLIMA_ACTION_EXPERT_
#define _SIMA_LLIMA_ACTION_EXPERT_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>

#include "eigen_types.hpp"

namespace simaai {
namespace llima {

// Host-side parts of the action expert (Alpamayo2-Edge, see ActionExpertConfig).

// Input features of the action input projection, row-major (num_waypoints, (action_dim + 1) * 2 *
// freqs.size()): for each action value, then for the timestep, sin(2 pi f v) for every frequency
// f, then cos(2 pi f v), scaled by sqrt(2).
inline void action_fourier_features(
    std::span<const float> actions,
    uint16_t action_dim,
    float timestep,
    const std::vector<float>& freqs,
    std::span<Eigen::bfloat16> features
) {
    const size_t num_freqs = freqs.size();
    const size_t row_size = (action_dim + 1u) * 2u * num_freqs;
    const size_t num_rows = actions.size() / action_dim;
    for (size_t row = 0; row < num_rows; ++row) {
        for (size_t value_idx = 0; value_idx <= action_dim; ++value_idx) {
            const float value = value_idx < action_dim
                ? actions[row * action_dim + value_idx]
                : timestep;
            Eigen::bfloat16* out = features.data() + row * row_size + value_idx * 2u * num_freqs;
            for (size_t k = 0; k < num_freqs; ++k) {
                // Same float evaluation order as the source model: ((v * f) * 2) * pi.
                const float arg = value * freqs[k] * 2.0f * std::numbers::pi_v<float>;
                out[k] = Eigen::bfloat16(std::sin(arg) * std::numbers::sqrt2_v<float>);
                out[num_freqs + k] = Eigen::bfloat16(std::cos(arg) * std::numbers::sqrt2_v<float>);
            }
        }
    }
}


// Attention mask of the action tokens, row-major (num_tokens, context): every action token sees
// the prefix and all action tokens, which follow the prefix in the cache.
inline std::vector<Eigen::bfloat16> action_attention_mask(
    uint16_t num_tokens, uint16_t prefix_length, uint16_t context
) {
    std::vector<Eigen::bfloat16> mask(
        static_cast<size_t>(num_tokens) * context, std::numeric_limits<Eigen::bfloat16>::lowest()
    );
    for (uint16_t row = 0; row < num_tokens; ++row) {
        std::fill_n(
            mask.begin() + static_cast<size_t>(row) * context, prefix_length + num_tokens,
            Eigen::bfloat16{0.0f}
        );
    }
    return mask;
}

}
}

#endif
