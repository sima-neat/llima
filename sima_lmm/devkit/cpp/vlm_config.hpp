#ifndef _SIMA_LLIMA_VLM_CONFIG_
#define _SIMA_LLIMA_VLM_CONFIG_

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "nlohmann_optional.hpp"
#include "utils.hpp"

namespace simaai {
namespace llima {


// Redefines the *Config python classes in sima_lmm/config/vlm_config.py here. Only the fields that
// are used in the evaluation time is defined.

struct SpeculativeBudget {
    static constexpr uint16_t draft = 5;
    static constexpr uint16_t target = 16;
};

struct VisionModelConfig {
    std::vector<uint16_t> image_sizes;
    bool cls_embed;
    uint16_t temporal_patch_size;
    uint16_t spatial_patch_size;
    uint16_t spatial_merge_size;
    uint32_t hidden_size;
    std::vector<uint8_t> deepstack_visual_indexes;
    // Additional compiled [height, width] input resolutions (Cosmos3-Edge). Resolution index 0 is
    // image_sizes; index i > 0 is extra_image_sizes[i - 1].
    std::vector<std::vector<uint16_t>> extra_image_sizes;

    std::vector<uint16_t> num_spatial_patches;

    size_t num_resolutions() const { return 1 + extra_image_sizes.size(); }

    std::array<uint16_t, 2> image_size(size_t resolution_idx) const {
        if (resolution_idx == 0)
            return {image_sizes[0], image_sizes[1]};
        if (resolution_idx > extra_image_sizes.size())
            throw std::out_of_range("Vision resolution index is out of range");
        const auto& size = extra_image_sizes[resolution_idx - 1];
        return {size[0], size[1]};
    }

    // Patch grid [height, width] of a compiled resolution.
    std::array<uint16_t, 2> num_patches(size_t resolution_idx) const {
        const auto size = image_size(resolution_idx);
        return {
            static_cast<uint16_t>(size[0] / spatial_patch_size),
            static_cast<uint16_t>(size[1] / spatial_patch_size)
        };
    }

    std::optional<size_t> resolution_index(size_t height, size_t width) const {
        for (size_t idx = 0; idx < num_resolutions(); ++idx) {
            const auto size = image_size(idx);
            if (size[0] == height && size[1] == width)
                return idx;
        }
        return std::nullopt;
    }
};


inline void to_json(nlohmann::json& j, const VisionModelConfig& v) {
    if (v.image_sizes[0] == v.image_sizes[1]) {
        j["image_size"] = v.image_sizes[0];
    } else {
        j["image_size"] = v.image_sizes;
    }
    j["patch_size"] = v.spatial_patch_size;
    j["temporal_patch_size"] = v.temporal_patch_size;
    j["hidden_size"] = v.hidden_size;
    j["deepstack_visual_indexes"] = v.deepstack_visual_indexes;
    if (!v.extra_image_sizes.empty())
        j["extra_image_sizes"] = v.extra_image_sizes;
}


inline void from_json(const nlohmann::json& j, VisionModelConfig& v) {
    if (j.contains("image_size")) {
        auto image_size_json = j["image_size"];
        if (image_size_json.is_number_integer()) {
            uint16_t image_size = image_size_json.get<uint16_t>();
            v.image_sizes = std::vector<uint16_t>{image_size, image_size};
        } else if (image_size_json.is_array()) {
            v.image_sizes = image_size_json.get<std::vector<uint16_t>>();
        } else {
            throw std::runtime_error("Failed to parse image size: " + image_size_json.dump());
        }
    } else {
        throw std::runtime_error("Cannot find image_size in json");
    }
    if (j.contains("patch_size")) {
        v.spatial_patch_size = j["patch_size"].get<uint16_t>();
    } else {
        throw std::runtime_error("Cannot find patch_size in json");
    }
    v.temporal_patch_size = j.value("temporal_patch_size", 1);
    v.cls_embed = j.value("cls_embed", false);
    v.spatial_merge_size = j.value("spatial_merge_size", 1);
    v.hidden_size = j.value("hidden_size", 0);

    if (j.contains("deepstack_visual_indexes"))
        v.deepstack_visual_indexes = j["deepstack_visual_indexes"].get<std::vector<uint8_t>>();
    v.extra_image_sizes.clear();
    if (j.contains("extra_image_sizes")) {
        v.extra_image_sizes = j["extra_image_sizes"].get<std::vector<std::vector<uint16_t>>>();
        for (const auto& size: v.extra_image_sizes) {
            if (size.size() != 2 || size[0] == 0 || size[1] == 0)
                throw std::runtime_error(
                    "extra_image_sizes entries must be [height, width]: "
                    + j["extra_image_sizes"].dump()
                );
        }
    }

    v.num_spatial_patches = {
        static_cast<uint16_t>(v.image_sizes[0] / v.spatial_patch_size),
        static_cast<uint16_t>(v.image_sizes[1] / v.spatial_patch_size)
    };
}


struct MMConnectionConfig {
    uint16_t mm_tokens_per_image;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(MMConnectionConfig, mm_tokens_per_image)


struct TokenEmbedConfig {
    uint32_t vocab_size;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TokenEmbedConfig, vocab_size)


struct RopeScalingConfig {
    double factor;
    double low_freq_factor;
    double high_freq_factor;
    uint32_t original_max_position_embeddings;
    std::optional<double> attention_factor;
    std::optional<std::vector<double>> long_factor;
    std::optional<std::vector<double>> short_factor;
    std::string rope_type;
    std::optional<std::vector<size_t>> mrope_section;
    bool mrope_interleaved = false;
    // YaRN parameters (rope_type == "yarn"). Defaults match the HF fallbacks.
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    bool truncate = true;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    RopeScalingConfig, factor, low_freq_factor, high_freq_factor, original_max_position_embeddings,
    attention_factor, long_factor, short_factor, rope_type, mrope_section, mrope_interleaved,
    beta_fast, beta_slow, truncate
)


struct RoPEConfig {
    double rope_theta;
    double rope_local_base_freq;
    uint32_t rope_dimension_count = 0;
    std::optional<uint32_t> sliding_rope_dimension_count;
    RopeScalingConfig rope_scaling;

    uint32_t get_rope_dimension_count(const std::string& layer_type) const {
        if (layer_type == "sliding_attention" && sliding_rope_dimension_count.has_value()) {
            return sliding_rope_dimension_count.value();
        }
        return rope_dimension_count;
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    RoPEConfig, rope_theta, rope_local_base_freq, rope_dimension_count,
    sliding_rope_dimension_count, rope_scaling
)


struct AttentionBlockConfig {
    uint8_t num_attention_heads;
    uint8_t num_key_value_heads;
    uint32_t head_dim;
    std::optional<uint32_t> sliding_head_dim;
    bool swa_enable;
    uint8_t swa_ratio = 0;  // Deprecated in 2.1.
    std::optional<uint32_t> sliding_window;
    bool attn_output_gate = false;  // Qwen3.5: per-head sigmoid gate on attention output.


    uint32_t get_head_dim(const std::string& layer_type) const {
        if (layer_type == "sliding_attention" && sliding_head_dim.has_value()) {
            return sliding_head_dim.value();
        }
        return head_dim;
    }
    uint32_t get_q_size(const std::string& layer_type) const {
        return num_attention_heads * get_head_dim(layer_type);
    }
    uint32_t get_kv_size(const std::string& layer_type) const {
        return num_key_value_heads * get_head_dim(layer_type);
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    AttentionBlockConfig, num_attention_heads, num_key_value_heads, head_dim, sliding_head_dim,
    swa_enable, swa_ratio, sliding_window, attn_output_gate
)

struct LinearAttentionConfig {
    uint32_t conv_kernel_dim = 0;
    uint32_t key_head_dim = 0;
    uint32_t value_head_dim = 0;
    uint32_t num_key_heads = 0;
    uint32_t num_value_heads = 0;

    uint32_t get_key_dim() const { return num_key_heads * key_head_dim; }
    uint32_t get_value_dim() const { return num_value_heads * value_head_dim; }
    uint32_t get_conv_dim() const { return 2 * get_key_dim() + get_value_dim(); }
    uint32_t get_recurrent_state_size() const {
        return num_value_heads * key_head_dim * value_head_dim;
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    LinearAttentionConfig, conv_kernel_dim, key_head_dim, value_head_dim, num_key_heads,
    num_value_heads
)

struct SpeculativeDecodingConfig {
    std::string method = "eagle3";
    bool is_draft = false;
    uint16_t speculative_budget = 16;
    uint32_t backbone_hidden_size = 0;
    bool use_ordered_embeddings = false;
    uint32_t num_centroids = 0;
    uint32_t centroid_intermediate_top_k = 0;

    std::vector<uint8_t> target_layer_ids = {};
    int32_t mask_token_id = -1;

    bool is_dflash() const { return method == "dflash"; }
    bool is_eagle3() const { return method == "eagle3"; }
    bool is_gemma4_mtp() const { return method == "gemma4_mtp"; }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    SpeculativeDecodingConfig, method, is_draft, speculative_budget,
    backbone_hidden_size, use_ordered_embeddings, num_centroids,
    centroid_intermediate_top_k, target_layer_ids, mask_token_id
)

struct MixtureOfExpertsConfig {
    uint16_t num_experts;
    uint16_t num_experts_per_tok;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    MixtureOfExpertsConfig, num_experts, num_experts_per_tok
)

struct LayerTypes : std::vector<std::string> { using std::vector<std::string>::vector; };

struct LanguageModelConfig {
    TokenEmbedConfig token_cfg;
    RoPEConfig rope_cfg;
    AttentionBlockConfig attn_cfg;
    std::optional<LinearAttentionConfig> linear_attn_cfg;
    uint32_t hidden_size;
    uint8_t num_hidden_layers;
    uint16_t lm_head_num_splits;
    uint32_t lm_head_split_dim;
    LayerTypes layer_types = {};
    uint32_t conv_L_cache = 3;
    uint32_t hidden_size_per_layer_input = 0;
    uint32_t num_kv_shared_layers = 0;
    double rms_norm_eps = 1e-05;
    bool rms_norm_unit_offset = false;
    uint32_t draft_vocab_size = 0;
    std::optional<SpeculativeDecodingConfig> speculative_decoding_cfg = std::nullopt;
    std::string arch = "";
    std::optional<MixtureOfExpertsConfig> moe_cfg = std::nullopt;

    // Mixture-of-Experts: the post block is replaced by router + experts + weighted-sum.
    bool is_moe() const { return moe_cfg.has_value(); }
    // gpt_oss feeds a per-head "sink" logit into the attention softmax as an extra
    // per-layer input to the (shared) cache model.
    bool uses_attention_sinks() const { return arch == "gpt_oss"; }

    bool is_kv_shared_layer(uint8_t layer_idx) const {
        uint8_t first_shared_layer = num_hidden_layers - num_kv_shared_layers;
        return num_kv_shared_layers > 0 && layer_idx >= first_shared_layer;
    }

    uint8_t get_kv_source_layer(uint8_t layer_idx) const {
        if (!is_kv_shared_layer(layer_idx)) {
            return layer_idx;
        }
        for (int idx = num_hidden_layers - num_kv_shared_layers - 1; idx >= 0; --idx) {
            if (layer_types[idx] == layer_types[layer_idx]) {
                return static_cast<uint8_t>(idx);
            }
        }
        return layer_idx;
    }

    uint16_t get_single_num_tokens() const {
        const auto& spec = speculative_decoding_cfg;
        if (spec && !(spec->is_gemma4_mtp() && spec->is_draft)) {
            return spec->speculative_budget;
        }
        return 1;
    }

    bool is_spec_decode() const {
        return speculative_decoding_cfg.has_value();
    }

    bool is_dflash() const {
        return is_spec_decode() && speculative_decoding_cfg->is_dflash();
    }

    bool is_speculative_draft() const {
        return is_spec_decode() && speculative_decoding_cfg.value().is_draft;
    }

    bool is_eagle3_draft() const {
        return is_speculative_draft() && speculative_decoding_cfg.value().is_eagle3();
    }

    bool is_gemma4_mtp_draft() const {
        return is_speculative_draft() && speculative_decoding_cfg.value().is_gemma4_mtp();
    }

    bool is_gemma4_mtp_target() const {
        return is_spec_decode() && speculative_decoding_cfg->is_gemma4_mtp()
            && !speculative_decoding_cfg->is_draft;
    }

    uint32_t get_lm_head_output_size() const {
        if (is_speculative_draft() && !is_dflash() && draft_vocab_size > 0) {
            return draft_vocab_size;
        }
        return token_cfg.vocab_size;
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    LanguageModelConfig, token_cfg, rope_cfg, attn_cfg, num_hidden_layers, hidden_size,
    lm_head_num_splits, lm_head_split_dim, layer_types, conv_L_cache,
    hidden_size_per_layer_input, num_kv_shared_layers,
    rms_norm_eps, rms_norm_unit_offset,
    linear_attn_cfg,
    draft_vocab_size, speculative_decoding_cfg, arch, moe_cfg
)


inline void to_json(nlohmann::json& j, const LayerTypes& v) {
    j = static_cast<const std::vector<std::string>&>(v);
}


inline void from_json(const nlohmann::json& j, LayerTypes& v) {
    if (j.is_null()) {
        v.clear();
    } else {
        j.get_to(static_cast<std::vector<std::string>&>(v));
    }
}


struct PipelineConfig {
    std::optional<std::string> system_prompt;
    std::optional<std::string> chat_template;
    uint16_t max_num_tokens;
    uint16_t input_token_group_size;
    std::optional<std::vector<uint16_t>> input_token_group_offsets;
    uint16_t future_token_mask_size;
    std::optional<uint16_t> long_context_future_token_mask_size = std::nullopt;
    bool return_logits;
    bool use_strided_kv_cache = true;
    bool quantize_embeddings = false;
    bool quantize_kv_cache = false;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    PipelineConfig, system_prompt, chat_template, max_num_tokens, input_token_group_size,
    input_token_group_offsets, future_token_mask_size, long_context_future_token_mask_size,
    return_logits, use_strided_kv_cache, quantize_embeddings,
    quantize_kv_cache
)


// Trajectory decoding constants of an action expert. The runtime returns actions; decoding them
// into a trajectory is left to the application.
struct ActionSpaceConfig {
    std::string type;
    double accel_mean = 0.0;
    double accel_std = 1.0;
    double curvature_mean = 0.0;
    double curvature_std = 1.0;
    double dt = 0.1;
    double slip_gradient = 0.0;
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    ActionSpaceConfig, type, accel_mean, accel_std, curvature_mean, curvature_std, dt, slip_gradient
)


// Flow-matching action expert that attends to the language model's KV cache (Alpamayo2-Edge).
struct ActionExpertConfig {
    uint32_t hidden_size;
    uint8_t num_hidden_layers;
    uint16_t num_waypoints;
    uint16_t action_dim;
    std::vector<float> fourier_freqs;
    uint16_t num_inference_steps;
    uint32_t anchor_token_id;
    uint16_t cache_bucket_size;
    ActionSpaceConfig action_space;

    // Width of the input projection's input: Fourier features of the actions, then of the timestep.
    uint32_t num_input_features() const {
        return (action_dim + 1u) * 2u * static_cast<uint32_t>(fourier_freqs.size());
    }

    // Context of the action cache model: the prefix and the action tokens, rounded up to a bucket.
    uint16_t cache_context_length(uint16_t prefix_length, uint16_t max_num_tokens) const {
        const uint32_t context = (
            (prefix_length + num_waypoints + cache_bucket_size - 1u) / cache_bucket_size
        ) * cache_bucket_size;
        if (context > max_num_tokens) {
            throw std::runtime_error(
                "A " + std::to_string(prefix_length) + "-token prefix and "
                + std::to_string(num_waypoints) + " action tokens exceed the "
                + std::to_string(max_num_tokens) + "-token context"
            );
        }
        return static_cast<uint16_t>(context);
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    ActionExpertConfig, hidden_size, num_hidden_layers, num_waypoints, action_dim, fourier_freqs,
    num_inference_steps, anchor_token_id, cache_bucket_size, action_space
)


struct VisionModelNames : std::vector<std::string> {
    using std::vector<std::string>::vector;
};


inline void to_json(nlohmann::json& j, const VisionModelNames& names) {
    if (names.size() == 1) {
        j = names.front();
    } else {
        j = static_cast<const std::vector<std::string>&>(names);
    }
}


inline void from_json(const nlohmann::json& j, VisionModelNames& names) {
    if (j.is_string()) {
        names = VisionModelNames{j.get<std::string>()};
    } else if (j.is_array()) {
        j.get_to(static_cast<std::vector<std::string>&>(names));
    } else {
        throw std::runtime_error(
            "vision_model_name must be a string or an array of strings"
        );
    }
}


struct VlmConfig {
    std::string model_name;
    std::string model_type;
    std::optional<VisionModelConfig> vm_cfg;
    std::optional<MMConnectionConfig> mm_cfg;
    LanguageModelConfig lm_cfg;
    PipelineConfig pipeline_cfg;
    VisionModelNames vision_model_name = {};
    // Vision model names of vm_cfg.extra_image_sizes, in the same order.
    std::vector<VisionModelNames> extra_vision_model_names = {};
    std::string language_model_name;
    std::string gguf_file_name = "";
    std::optional<ActionExpertConfig> action_cfg;
    std::string action_model_name;

    bool is_multimodal() const { return vm_cfg.has_value(); }
    bool has_multiple_resolutions() const {
        return vm_cfg.has_value() && !vm_cfg.value().extra_image_sizes.empty();
    }

    const VisionModelNames& vision_model_names(size_t resolution_idx) const {
        if (resolution_idx == 0)
            return vision_model_name;
        if (resolution_idx > extra_vision_model_names.size())
            throw std::out_of_range("Vision resolution index is out of range");
        return extra_vision_model_names[resolution_idx - 1];
    }

    // Language tokens of one image at a compiled resolution.
    uint32_t mm_tokens_per_image(size_t resolution_idx) const {
        if (resolution_idx == 0)
            return mm_cfg.value().mm_tokens_per_image;
        const auto& vm = vm_cfg.value();
        const auto patches = vm.num_patches(resolution_idx);
        return static_cast<uint32_t>(patches[0] / vm.spatial_merge_size)
            * (patches[1] / vm.spatial_merge_size);
    }

    // Resolution of an image from its number of language tokens. Multi-resolution models keep one
    // contiguous run of image tokens per image, and the token counts are distinct per resolution.
    size_t resolution_for_image_tokens(uint32_t num_tokens) const {
        const size_t num_resolutions = vm_cfg.has_value() ? vm_cfg.value().num_resolutions() : 1;
        for (size_t idx = 0; idx < num_resolutions; ++idx) {
            if (mm_tokens_per_image(idx) == num_tokens)
                return idx;
        }
        throw std::runtime_error(
            "An image span of " + std::to_string(num_tokens)
            + " tokens does not match any compiled vision resolution"
        );
    }
    bool support_image() const {
        static bool disable_vision = get_env_var("SIMA_LLIMA_RUN_DISABLE_VISION", false);
        return (
            is_multimodal()
            && !(model_type == "vlm-gemma3" && vm_cfg.value().image_sizes[0] > 448)
            && !disable_vision
        );
    }
};
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
    VlmConfig, model_name, model_type, vm_cfg, mm_cfg, lm_cfg, pipeline_cfg, vision_model_name,
    extra_vision_model_names, language_model_name, gguf_file_name, action_cfg, action_model_name
)

}
}

#endif
