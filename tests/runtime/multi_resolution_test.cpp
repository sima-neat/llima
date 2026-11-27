// Hermetic checks of multi-resolution vision support (Cosmos3-Edge): configuration parsing,
// placeholder expansion, per-image resolution selection and patch order in ImageProcessor, and
// M-RoPE tables for prompts that mix image resolutions. No model files or MLA are needed.
#include <array>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "image_processor.hpp"
#include "rope_utils.hpp"
#include "vlm_config.hpp"
#include "vlm_helper.hpp"

using namespace simaai::llima;

namespace {

constexpr uint32_t kImageToken = 19;
constexpr uint16_t kMaxTokens = 1024;

VlmConfig make_config() {
    const auto json = nlohmann::json::parse(R"({
        "model_name": "cosmos3_edge",
        "model_type": "vlm-cosmos3_edge",
        "vm_cfg": {
            "image_size": [320, 576], "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 1, "hidden_size": 1152, "cls_embed": false,
            "deepstack_visual_indexes": [], "extra_image_sizes": [[224, 416]]
        },
        "mm_cfg": {"mm_tokens_per_image": 180},
        "lm_cfg": {
            "hidden_size": 2048,
            "rope_cfg": {
                "rope_theta": 100000000.0, "rope_local_base_freq": 100000000.0,
                "rope_dimension_count": 128,
                "rope_scaling": {
                    "factor": 1.0, "low_freq_factor": 0.0, "high_freq_factor": 0.0,
                    "original_max_position_embeddings": 0, "rope_type": "mrope",
                    "mrope_section": [24, 20, 20], "mrope_interleaved": true
                }
            }
        },
        "pipeline_cfg": {
            "max_num_tokens": 1024, "input_token_group_size": 128, "future_token_mask_size": 1,
            "return_logits": false
        },
        "vision_model_name": ["cosmos3_edge_vision_layer0", "cosmos3_edge_vision_layer1"],
        "extra_vision_model_names": [
            ["cosmos3_edge_vision_224x416_layer0", "cosmos3_edge_vision_224x416_layer1"]
        ]
    })");
    return json.get<VlmConfig>();
}

void test_configuration(const VlmConfig& cfg) {
    const auto& vm = cfg.vm_cfg.value();
    assert(cfg.has_multiple_resolutions());
    assert(vm.num_resolutions() == 2);
    assert((vm.image_size(1) == std::array<uint16_t, 2>{224, 416}));
    assert((vm.num_patches(0) == std::array<uint16_t, 2>{20, 36}));
    assert((vm.num_patches(1) == std::array<uint16_t, 2>{14, 26}));
    assert(vm.resolution_index(224, 416).value() == 1);
    assert(vm.resolution_index(320, 576).value() == 0);
    assert(!vm.resolution_index(1080, 1920).has_value());
    assert(cfg.mm_tokens_per_image(0) == 180 && cfg.mm_tokens_per_image(1) == 91);
    assert(cfg.resolution_for_image_tokens(91) == 1);
    assert(cfg.vision_model_names(1).back() == "cosmos3_edge_vision_224x416_layer1");
    bool threw = false;
    try {
        cfg.resolution_for_image_tokens(100);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Round trip through JSON keeps the additional resolutions.
    const nlohmann::json round_trip = cfg;
    const auto reloaded = round_trip.get<VlmConfig>();
    assert(reloaded.vm_cfg.value().extra_image_sizes == vm.extra_image_sizes);
    assert(reloaded.extra_vision_model_names.size() == 1);
}

void test_placeholder_expansion() {
    std::string text = "a<|image_pad|>b<|image_pad|>c";
    const auto found = expand_image_placeholders(text, "<|image_pad|>", {2, 3});
    assert(found == 2);
    assert(text == "a<|image_pad|><|image_pad|>b<|image_pad|><|image_pad|><|image_pad|>c");
    std::string extra = "<|image_pad|><|image_pad|>";
    assert(expand_image_placeholders(extra, "<|image_pad|>", {1}) == 2);
}

// Identity normalization keeps the 8-bit test pattern exact in bfloat16.
uint8_t pattern(int y, int x, int c) { return static_cast<uint8_t>((y * 7 + x * 3 + c * 11) % 256); }

void test_image_processor(const VlmConfig& cfg) {
    ImageProcessor processor(cfg, false, false, cv::INTER_CUBIC, 1.0, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
    const int height = 224, width = 416, patch = 16, merge = 2, channels = 3;
    cv::Mat image(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < channels; ++c)
                image.at<cv::Vec3b>(y, x)[c] = pattern(y, x, c);

    size_t resolution_idx = 99;
    const auto tensor = processor.preprocess(image, resolution_idx);
    assert(resolution_idx == 1);
    assert(tensor.size() == static_cast<size_t>(height * width * channels));
    // Cosmos3EdgeImageProcessor.patchify: (block_h, block_w, merge_h, merge_w, patch_h, patch_w, c).
    const int grid_h = height / (patch * merge), grid_w = width / (patch * merge);
    size_t idx = 0;
    for (int by = 0; by < grid_h; ++by)
        for (int bx = 0; bx < grid_w; ++bx)
            for (int my = 0; my < merge; ++my)
                for (int mx = 0; mx < merge; ++mx)
                    for (int py = 0; py < patch; ++py)
                        for (int px = 0; px < patch; ++px)
                            for (int c = 0; c < channels; ++c) {
                                const int y = (by * merge + my) * patch + py;
                                const int x = (bx * merge + mx) * patch + px;
                                assert(static_cast<float>(tensor[idx++]) == pattern(y, x, c));
                            }

    // The primary resolution is kept; any other size is resized to it.
    cv::Mat primary(320, 576, CV_8UC3, cv::Scalar(10, 20, 30));
    assert(processor.preprocess(primary, resolution_idx).size() == 320u * 576 * 3);
    assert(resolution_idx == 0);
    cv::Mat other(1080, 1920, CV_8UC3, cv::Scalar(10, 20, 30));
    assert(processor.preprocess(other, resolution_idx).size() == 320u * 576 * 3);
    assert(resolution_idx == 0);
}

void test_mrope_with_mixed_resolutions(const VlmConfig& cfg) {
    // Master rows encode their position; columns encode their frequency index.
    const size_t freq_dim = 64;
    RopeTable master;
    master.re.resize(kMaxTokens * freq_dim);
    master.im.resize(kMaxTokens * freq_dim);
    for (size_t pos = 0; pos < kMaxTokens; ++pos)
        for (size_t k = 0; k < freq_dim; ++k) {
            master.re[pos * freq_dim + k] = Eigen::bfloat16(static_cast<float>(pos));
            master.im[pos * freq_dim + k] = Eigen::bfloat16(static_cast<float>(k));
        }

    // 3 text, a 224x416 image (7x13), 2 text, a 320x576 image (10x18), 4 text.
    std::vector<uint32_t> ids(3, 1);
    ids.insert(ids.end(), 91, kImageToken);
    ids.insert(ids.end(), 2, 1);
    ids.insert(ids.end(), 180, kImageToken);
    ids.insert(ids.end(), 4, 1);
    const auto table = calc_mrope_with_image(cfg, master, kImageToken, ids);

    // Qwen-VL position rule (Transformers get_rope_index) with interleaved M-RoPE columns.
    std::vector<std::array<size_t, 3>> positions;
    size_t next = 0;
    auto add_text = [&](size_t n) {
        for (size_t i = 0; i < n; ++i, ++next)
            positions.push_back({next, next, next});
    };
    auto add_image = [&](size_t grid_h, size_t grid_w) {
        for (size_t i = 0; i < grid_h; ++i)
            for (size_t j = 0; j < grid_w; ++j)
                positions.push_back({next, next + i, next + j});
        next += std::max(grid_h, grid_w);
    };
    add_text(3);
    add_image(7, 13);
    add_text(2);
    add_image(10, 18);
    add_text(4);
    assert(positions.size() == ids.size());
    const std::array<size_t, 3> sections = {24, 20, 20};
    for (size_t token = 0; token < ids.size(); ++token) {
        for (size_t k = 0; k < freq_dim; ++k) {
            size_t axis = 0;
            if (k % 3 == 1 && k < 3 * sections[1]) axis = 1;
            if (k % 3 == 2 && k < 3 * sections[2]) axis = 2;
            const float expected = static_cast<float>(positions[token][axis]);
            assert(static_cast<float>(table.re[token * freq_dim + k]) == expected);
            assert(static_cast<float>(table.im[token * freq_dim + k]) == static_cast<float>(k));
        }
    }
    // Decoding continues from the next text position.
    assert(static_cast<float>(table.re[ids.size() * freq_dim]) == static_cast<float>(next));
}

}  // namespace

int main() {
    const auto cfg = make_config();
    test_configuration(cfg);
    test_placeholder_expansion();
    test_image_processor(cfg);
    test_mrope_with_mixed_resolutions(cfg);
    std::cout << "multi_resolution_test passed" << std::endl;
    return 0;
}
