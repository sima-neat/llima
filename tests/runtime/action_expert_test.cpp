// Hermetic checks of the action expert's host-side parts (Alpamayo2-Edge): configuration parsing,
// cache context selection, input features and attention mask. No model files or MLA are needed.
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "action_expert.hpp"
#include "vlm_config.hpp"

using namespace simaai::llima;

namespace {

ActionExpertConfig make_config() {
    // As written by llima-compile for Alpamayo2-Edge (vlm_config.json "action_cfg").
    const auto json = nlohmann::json::parse(R"({
        "hidden_size": 512, "intermediate_size": 3840, "num_hidden_layers": 28, "mlp_act": "relu2",
        "num_waypoints": 64, "action_dim": 2,
        "fourier_freqs": [1.0, 1.671875, 2.78125, 4.65625, 7.75, 12.9375, 21.5, 36.0, 60.0, 100.0],
        "num_in_proj_layers": 2, "in_proj_hidden_size": 512, "num_inference_steps": 10,
        "anchor_token_id": 135084, "cache_bucket_size": 256,
        "action_space": {
            "type": "unicycle_accel_curvature_course", "accel_mean": 0.029052734375,
            "accel_std": 0.6796875, "curvature_mean": 0.0002689361572265625,
            "curvature_std": 0.026123046875, "dt": 0.1, "slip_gradient": 0.0025
        },
        "param_base_name": "expert"
    })");
    return json.get<ActionExpertConfig>();
}

void test_configuration(const ActionExpertConfig& cfg) {
    assert(cfg.num_waypoints == 64 && cfg.action_dim == 2 && cfg.num_hidden_layers == 28);
    assert(cfg.fourier_freqs.size() == 10 && cfg.num_input_features() == 60);
    assert(cfg.anchor_token_id == 135084 && cfg.num_inference_steps == 10);
    assert(cfg.action_space.dt == 0.1 && cfg.action_space.accel_std == 0.6796875);
    // The prefix and the 64 action tokens, rounded up to a 256-token bucket.
    assert(cfg.cache_context_length(3289, 4096) == 3584);
    assert(cfg.cache_context_length(192, 4096) == 256);
    assert(cfg.cache_context_length(193, 4096) == 512);
    assert(cfg.cache_context_length(4032, 4096) == 4096);
    bool threw = false;
    try {
        cfg.cache_context_length(4033, 4096);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Models without an action expert keep parsing as before.
    const auto vlm = nlohmann::json::parse(R"({"action_cfg": null})").get<VlmConfig>();
    assert(!vlm.action_cfg.has_value());
}

void test_features(const ActionExpertConfig& cfg) {
    const std::vector<float> actions{0.37f, -1.21f, 1.93f, 0.11f};
    std::vector<Eigen::bfloat16> features(2 * cfg.num_input_features());
    action_fourier_features(actions, cfg.action_dim, 0.3f, cfg.fourier_freqs, features);
    // sima_lmm.model.action_expert_model.action_fourier_features; one BF16 step of tolerance.
    struct Expected { size_t row, col; float value; };
    for (const auto& [row, col, value] : std::vector<Expected>{
            {0, 0, 1.030917f}, {0, 4, -1.045996f}, {0, 9, 0.000004f}, {0, 14, 0.951784f},
            {0, 23, 1.055291f}, {1, 9, 0.000030f}, {1, 29, 0.000007f}, {1, 40, 1.344997f},
            {1, 47, -1.344995f}, {1, 59, 1.414214f}}) {
        const float got = static_cast<float>(features[row * cfg.num_input_features() + col]);
        if (std::abs(got - value) > 1e-2f) {
            std::cerr << "feature [" << row << ", " << col << "] = " << got << ", expected " << value
                      << std::endl;
            assert(false);
        }
    }
}

void test_mask() {
    const auto mask = action_attention_mask(4, 10, 32);
    assert(mask.size() == 4 * 32);
    for (size_t row = 0; row < 4; ++row) {
        for (size_t col = 0; col < 32; ++col) {
            const float value = static_cast<float>(mask[row * 32 + col]);
            assert(col < 14 ? value == 0.0f : value < -1e30f);
        }
    }
}

}  // namespace

int main() {
    const auto cfg = make_config();
    test_configuration(cfg);
    test_features(cfg);
    test_mask();
    std::cout << "action expert tests passed" << std::endl;
    return 0;
}
