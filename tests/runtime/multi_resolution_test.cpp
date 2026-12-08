// Hermetic checks of multi-resolution vision support (Cosmos3-Edge): configuration parsing,
// placeholder expansion, per-image resolution selection and patch order in ImageProcessor,
// parallel image preprocessing, the image embedding cache, M-RoPE tables for prompts that mix
// image resolutions, and image token merging (ToMe) with the M-RoPE of the kept tokens. No model
// files or MLA are needed.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>

#include "image_embedding_cache.hpp"
#include "image_processor.hpp"
#include "image_token_merge.hpp"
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

void test_parallel_preprocessing(const VlmConfig& cfg) {
    ImageProcessor processor(cfg, false, false, cv::INTER_CUBIC, 1.0, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
    const auto dir = std::filesystem::temp_directory_path()
        / ("llima_preprocess_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    // Files and in-memory PNGs at both resolutions.
    std::vector<ImageSource> images;
    for (int i = 0; i < 9; ++i) {
        const bool small = i % 3 == 1;
        cv::Mat image(small ? 224 : 320, small ? 416 : 576, CV_8UC3, cv::Scalar(i * 20, 255 - i * 9, i * 5));
        cv::circle(image, {40 + i * 30, 60}, 25, cv::Scalar(255, i * 25, 0), cv::FILLED);
        if (i % 2 == 0) {
            const auto file = dir / ("image" + std::to_string(i) + ".png");
            cv::imwrite(file.string(), image);
            images.emplace_back(file);
        } else {
            std::vector<uint8_t> png;
            cv::imencode(".png", image, png);
            images.emplace_back(std::move(png));
        }
    }
    std::vector<size_t> serial_resolutions, parallel_resolutions;
    const auto serial = preprocess_images(processor, images, serial_resolutions, 1);
    const auto parallel = preprocess_images(processor, images, parallel_resolutions, 4);
    assert(serial.size() == images.size() && parallel == serial);
    assert(parallel_resolutions == serial_resolutions);
    for (size_t i = 0; i < images.size(); ++i)
        assert(serial_resolutions[i] == (i % 3 == 1 ? 1u : 0u));

    // An unreadable image fails the whole batch.
    images.emplace_back(dir / "missing.png");
    bool threw = false;
    try {
        preprocess_images(processor, images, parallel_resolutions, 4);
    } catch (const std::exception&) {
        threw = true;
    }
    assert(threw);
    std::filesystem::remove_all(dir);
}

void test_image_embedding_cache() {
    using Entry = ImageEmbeddingCache::Entry;
    auto entry = [](size_t resolution_idx, uint8_t value) {
        return Entry{resolution_idx, {{0, std::vector<uint8_t>(4, value)}, {1, {value}}}};
    };
    ImageEmbeddingCache cache;
    cache.insert("a", entry(0, 1));
    assert(cache.size() == 0 && cache.find("a") == nullptr);  // Disabled by default.

    cache.set_capacity(2);
    cache.insert("a", entry(0, 1));
    cache.insert("b", entry(1, 2));
    assert(cache.find("a") != nullptr);  // "a" becomes the most recently used ...
    cache.insert("c", entry(0, 3));      // ... so "b" is evicted.
    assert(cache.size() == 2 && cache.find("b") == nullptr);
    const auto* found = cache.find("c");
    assert(found != nullptr && found->resolution_idx == 0 && found->outputs.at(1).front() == 3);
    cache.insert("a", entry(1, 4));      // Replaces "a".
    assert(cache.size() == 2 && cache.find("a")->resolution_idx == 1);
    assert(cache.find("a")->outputs.at(0) == std::vector<uint8_t>(4, 4));
    cache.set_capacity(1);
    assert(cache.size() == 1 && cache.find("a") != nullptr && cache.find("c") == nullptr);
    cache.clear();
    assert(cache.size() == 0);

    // Keys follow the file, through other spellings of its path, and change when it is rewritten.
    const auto dir = std::filesystem::temp_directory_path()
        / ("llima_cache_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir / "sub");
    const auto file = dir / "frame.png";
    std::ofstream(file) << "first";
    const auto key = ImageEmbeddingCache::key_of(file);
    assert(key.has_value() && ImageEmbeddingCache::key_of(dir / "sub" / ".." / "frame.png") == key);
    std::ofstream(file) << "second, longer";
    assert(ImageEmbeddingCache::key_of(file) != key);
    assert(!ImageEmbeddingCache::key_of(dir / "missing.png").has_value());
    std::filesystem::remove_all(dir);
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

void test_image_token_merge() {
    assert(merged_token_count(180, 0.25) == 135 && merged_token_count(91, 0.25) == 69);
    assert(merged_token_count(91, 0.0) == 91);

    // Against the study's ToMe (scripts/token_reduction_study.py, numpy port) on a fixed input:
    // 14 tokens of 5 dims, 25 %: sources 6, 10 and 0 merge into 7, 11 and 1.
    const size_t n = 14, dim = 5;
    std::vector<float> x(n * dim);
    for (size_t t = 0; t < n; ++t)
        for (size_t c = 0; c < dim; ++c)
            x[t * dim + c] = static_cast<float>(
                std::sin(t * 0.37 + c * 1.3) + 0.1 * std::cos(t * t * 0.11 + c)
            );
    const auto merged = merge_image_tokens(x, n, dim, 0.25);
    assert((merged.cells == std::vector<uint16_t>{1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13}));
    assert((merged.sizes == std::vector<uint16_t>{2, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1}));
    const std::vector<float> expected = {
        0.280506f, 1.028569f, 0.296647f, -0.895223f, -0.829863f, 0.764763f, 0.904971f, -0.273490f,
        -1.092962f, -0.363392f, 0.950568f, 0.627352f, -0.637144f, -1.022158f, 0.054217f, 0.977073f,
        0.260957f, -0.888098f, -0.780544f, 0.473106f, 0.868845f, -0.090463f, -0.962013f, -0.422160f,
        0.783146f, 0.657482f, -0.462987f, -0.871369f, 0.034883f, 0.897366f, 0.253299f, -0.917900f,
        -0.754464f, 0.463692f, 0.957982f, -0.274335f, -1.085065f, -0.354435f, 0.890780f, 0.874224f,
        -0.628229f, -0.841596f, 0.196307f, 0.946226f, 0.291168f, -1.062261f, -0.559347f, 0.739833f,
        0.984195f, -0.158732f, -0.898589f, -0.098504f, 0.886165f, 0.563388f, -0.634983f};
    assert(merged.rows.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        assert(std::abs(merged.rows[i] - expected[i]) < 1e-5f);

    // A destination takes the size-weighted mean of every source merged into it.
    const std::vector<float> y = {1, 0, 1, 0.2f, 0, 1, -1, 0, 0, 2, 0.1f, 1};
    const auto all = merge_image_tokens(y, 6, 2, 0.5);
    assert((all.cells == std::vector<uint16_t>{1, 3, 5}) && (all.sizes == std::vector<uint16_t>{2, 1, 3}));
    assert(std::abs(all.rows[0] - 1.0f) < 1e-6f && std::abs(all.rows[1] - 0.1f) < 1e-6f);
    assert(std::abs(all.rows[4] - 0.1f / 3) < 1e-6f && std::abs(all.rows[5] - 4.0f / 3) < 1e-6f);
    assert(merge_image_tokens(y, 6, 2, 0.0).cells.size() == 6);

    // Quantized as the vision encoder writes them (absmax int8, BF16 scale in 16-byte rows): kept
    // tokens nothing merged into keep their bytes; a merged one is the mean, quantized again.
    const size_t stride = 16;
    std::vector<uint8_t> values(n * dim), scales(n * stride, 0xab);
    for (size_t t = 0; t < n; ++t)
        quantize_token_row(x.data() + t * dim, dim, values.data() + t * dim, scales.data() + t * stride);
    std::vector<uint8_t> merged_values, merged_scales;
    const auto cells = merge_quantized_image_tokens(
        values, scales, n, dim, stride, 0.25, merged_values, merged_scales
    );
    assert(cells == merged.cells);
    assert(merged_values.size() == cells.size() * dim && merged_scales.size() == cells.size() * stride);
    std::vector<float> row(dim), source(dim), destination(dim);
    for (size_t k = 0; k < cells.size(); ++k) {
        const size_t t = cells[k];
        if (merged.sizes[k] == 1) {
            assert(std::equal(values.begin() + t * dim, values.begin() + (t + 1) * dim,
                              merged_values.begin() + k * dim));
            assert(std::equal(scales.begin() + t * stride, scales.begin() + (t + 1) * stride,
                              merged_scales.begin() + k * stride));
            continue;
        }
        // The two dequantized tokens' mean, within half a quantization step.
        const size_t s = t - 1;
        dequantize_token_row(merged_values.data() + k * dim, merged_scales.data() + k * stride, dim, row.data());
        dequantize_token_row(values.data() + s * dim, scales.data() + s * stride, dim, source.data());
        dequantize_token_row(values.data() + t * dim, scales.data() + t * stride, dim, destination.data());
        Eigen::bfloat16 scale;
        std::memcpy(&scale, merged_scales.data() + k * stride, sizeof(scale));
        for (size_t c = 0; c < dim; ++c)
            assert(std::abs(row[c] - (source[c] + destination[c]) / 2)
                   <= 0.5f * static_cast<float>(scale) / 127.0f + 1e-6f);
    }
}

void test_mrope_with_merged_tokens(const VlmConfig& cfg) {
    const size_t freq_dim = 64;
    RopeTable master;
    master.re.resize(kMaxTokens * freq_dim);
    master.im.resize(kMaxTokens * freq_dim);
    for (size_t pos = 0; pos < kMaxTokens; ++pos)
        for (size_t k = 0; k < freq_dim; ++k) {
            master.re[pos * freq_dim + k] = Eigen::bfloat16(static_cast<float>(pos));
            master.im[pos * freq_dim + k] = Eigen::bfloat16(static_cast<float>(k));
        }
    // The prompt of test_mrope_with_mixed_resolutions, and the same with 25 % of each image's tokens
    // merged away: the kept tokens take the rows of their cells, the text the same positions.
    std::vector<uint32_t> full(3, 1);
    full.insert(full.end(), 91, kImageToken);
    full.insert(full.end(), 2, 1);
    full.insert(full.end(), 180, kImageToken);
    full.insert(full.end(), 4, 1);
    const auto full_table = calc_mrope_with_image(cfg, master, kImageToken, full);
    std::vector<ImageTokenLayout> layouts = {{1, {}}, {0, {}}};
    std::vector<size_t> full_rows;   // The full prompt's row of each merged prompt row.
    std::vector<uint32_t> ids(3, 1);
    for (size_t i = 0; i < 3; ++i) full_rows.push_back(i);
    auto add_image = [&](ImageTokenLayout& layout, size_t num_tokens, size_t first_row) {
        for (size_t cell = 0; cell < num_tokens; ++cell)
            if (cell % 4 != 0 || layout.cells.size() + (num_tokens - cell) <= merged_token_count(num_tokens, 0.25))
                layout.cells.push_back(static_cast<uint16_t>(cell));
        assert(layout.cells.size() == merged_token_count(num_tokens, 0.25));
        for (const auto cell: layout.cells) full_rows.push_back(first_row + cell);
        ids.insert(ids.end(), layout.cells.size(), kImageToken);
    };
    add_image(layouts[0], 91, 3);
    for (size_t i = 0; i < 2; ++i) full_rows.push_back(94 + i);
    ids.insert(ids.end(), 2, 1);
    add_image(layouts[1], 180, 96);
    for (size_t i = 0; i < 4; ++i) full_rows.push_back(276 + i);
    ids.insert(ids.end(), 4, 1);
    assert(full_rows.size() == ids.size() && ids.size() == 3 + 69 + 2 + 135 + 4);
    const auto table = calc_mrope_with_image(cfg, master, kImageToken, ids, layouts);
    for (size_t row = 0; row < ids.size(); ++row)
        for (size_t k = 0; k < freq_dim; ++k) {
            assert(table.re[row * freq_dim + k] == full_table.re[full_rows[row] * freq_dim + k]);
            assert(table.im[row * freq_dim + k] == full_table.im[full_rows[row] * freq_dim + k]);
        }
    // Decoding continues from the same position as with the full prompt.
    assert(table.re[ids.size() * freq_dim] == full_table.re[full.size() * freq_dim]);
    assert(table.re[(ids.size() + 7) * freq_dim + 5] == full_table.re[(full.size() + 7) * freq_dim + 5]);

    // Full-grid layouts give the table of the prompt without layouts; a span that does not match
    // its layout is rejected.
    const std::vector<ImageTokenLayout> full_layouts = {{1, {}}, {0, {}}};
    assert(calc_mrope_with_image(cfg, master, kImageToken, full, full_layouts).re == full_table.re);
    bool threw = false;
    try {
        calc_mrope_with_image(cfg, master, kImageToken, full, layouts);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    const auto cfg = make_config();
    test_configuration(cfg);
    test_placeholder_expansion();
    test_image_processor(cfg);
    test_parallel_preprocessing(cfg);
    test_image_embedding_cache();
    test_mrope_with_mixed_resolutions(cfg);
    test_image_token_merge();
    test_mrope_with_merged_tokens(cfg);
    std::cout << "multi_resolution_test passed" << std::endl;
    return 0;
}
