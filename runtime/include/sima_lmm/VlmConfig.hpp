#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "NlohmannOptional.hpp"
#include "Utils.hpp"


namespace simaai::llima
{


    // Redefines the *Config python classes in sima_lmm/config/vlm_config.py here. Only the fields that
    // are used in the evaluation time is defined.

    enum class LayerType
    {
        FullAttention,
        SlidingAttention,
        LinearAttention,
        Conv
    };

    inline constexpr std::array<std::string_view, 4> LayerTypeNames { "full_attention", "sliding_attention",
                                                                      "linear_attention", "conv" };

    inline std::string_view get_layer_type_name(LayerType type)
    {
        return LayerTypeNames.at(static_cast<size_t>(type));
    }

    [[nodiscard]] constexpr bool is_attention_layer(LayerType type)
    {
        return type == LayerType::FullAttention || type == LayerType::SlidingAttention;
    }

    // Layer kinds read from the compiled package's JSON string list.
    struct LayerTypes : std::vector<LayerType>
    {
        using std::vector<LayerType>::vector;
    };

    inline void to_json(nlohmann::json& j, const LayerTypes& layers)
    {
        j = nlohmann::json::array();
        for (auto type : layers) { j.push_back(get_layer_type_name(type)); }
    }

    inline void from_json(const nlohmann::json& j, LayerTypes& layers)
    {
        LayerTypes parsed;
        if (!j.is_null())
        {
            for (const auto& entry : j.get_ref<const nlohmann::json::array_t&>())
            {
                if (!entry.is_string())
                {
                    throw std::invalid_argument(
                        fmt::format("Expected a string at layer_types[{}], got {}", parsed.size(), entry.dump()));
                }
                const auto& name = entry.get_ref<const std::string&>();
                const auto found = std::find(LayerTypeNames.begin(), LayerTypeNames.end(), name);
                if (found == LayerTypeNames.end())
                {
                    throw std::invalid_argument(
                        fmt::format("Unknown layer_types[{}]: {}", parsed.size(), entry.dump()));
                }
                parsed.push_back(static_cast<LayerType>(found - LayerTypeNames.begin()));
            }
        }
        layers = std::move(parsed);
    }

    // Compiled image sizes, patch layout and vision-encoder feature dimensions.
    struct VisionModelConfig
    {
        std::vector<uint16_t> image_sizes;             // NOLINT(readability-identifier-naming): JSON key
        bool cls_embed;                                // NOLINT(readability-identifier-naming): JSON key
        uint16_t temporal_patch_size;                  // NOLINT(readability-identifier-naming): JSON key
        uint16_t spatial_patch_size;                   // NOLINT(readability-identifier-naming): JSON key
        uint16_t spatial_merge_size;                   // NOLINT(readability-identifier-naming): JSON key
        uint32_t hidden_size;                          // NOLINT(readability-identifier-naming): JSON key
        std::vector<uint8_t> deepstack_visual_indexes; // NOLINT(readability-identifier-naming): JSON key

        std::vector<uint16_t> num_spatial_patches; // NOLINT(readability-identifier-naming): JSON key
        uint16_t max_soft_tokens         = 0;      // NOLINT(readability-identifier-naming): JSON key
        uint16_t num_position_embeddings = 0;      // NOLINT(readability-identifier-naming): JSON key
    };


    inline void to_json(nlohmann::json& j, const VisionModelConfig& v)
    {
        if (v.image_sizes[0] == v.image_sizes[1]) { j["image_size"] = v.image_sizes[0]; }
        else { j["image_size"] = v.image_sizes; }
        j["patch_size"]               = v.spatial_patch_size;
        j["temporal_patch_size"]      = v.temporal_patch_size;
        j["hidden_size"]              = v.hidden_size;
        j["spatial_merge_size"]       = v.spatial_merge_size;
        j["max_soft_tokens"]          = v.max_soft_tokens;
        j["num_position_embeddings"]  = v.num_position_embeddings;
        j["deepstack_visual_indexes"] = v.deepstack_visual_indexes;
    }


    inline void from_json(const nlohmann::json& j, VisionModelConfig& v)
    {
        if (j.contains("image_size"))
        {
            auto image_size_json = j["image_size"];
            if (image_size_json.is_number_integer())
            {
                uint16_t image_size = image_size_json.get<uint16_t>();
                v.image_sizes       = std::vector<uint16_t> { image_size, image_size };
            }
            else if (image_size_json.is_array()) { v.image_sizes = image_size_json.get<std::vector<uint16_t>>(); }
            else { throw std::runtime_error("Failed to parse image size: " + image_size_json.dump()); }
        }
        else { throw std::runtime_error("Cannot find image_size in json"); }
        if (j.contains("patch_size")) { v.spatial_patch_size = j["patch_size"].get<uint16_t>(); }
        else { throw std::runtime_error("Cannot find patch_size in json"); }
        v.temporal_patch_size     = j.value("temporal_patch_size", 1);
        v.cls_embed               = j.value("cls_embed", false);
        v.spatial_merge_size      = j.value("spatial_merge_size", 1);
        v.hidden_size             = j.value("hidden_size", 0);
        v.max_soft_tokens         = j.value("max_soft_tokens", 0);
        v.num_position_embeddings = j.value("num_position_embeddings", 0);

        if (j.contains("deepstack_visual_indexes"))
        {
            v.deepstack_visual_indexes = j["deepstack_visual_indexes"].get<std::vector<uint8_t>>();
        }

        v.num_spatial_patches = { static_cast<uint16_t>(v.image_sizes[0] / v.spatial_patch_size),
                                  static_cast<uint16_t>(v.image_sizes[1] / v.spatial_patch_size) };
    }


    // Number of language-model token positions occupied by each encoded image.
    struct MmConnectionConfig
    {
        uint16_t mm_tokens_per_image; // NOLINT(readability-identifier-naming): JSON key
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(MmConnectionConfig, mm_tokens_per_image)


    // Vocabulary size used to locate token embedding rows.
    struct TokenEmbedConfig
    {
        uint32_t vocab_size; // NOLINT(readability-identifier-naming): JSON key
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(TokenEmbedConfig, vocab_size)


    // Model-specific scaling parameters used to build rotary position tables.
    struct RopeScalingConfig
    {
        double factor;                                    // NOLINT(readability-identifier-naming): JSON key
        double low_freq_factor;                           // NOLINT(readability-identifier-naming): JSON key
        double high_freq_factor;                          // NOLINT(readability-identifier-naming): JSON key
        uint32_t original_max_position_embeddings;        // NOLINT(readability-identifier-naming): JSON key
        std::optional<double> attention_factor;           // NOLINT(readability-identifier-naming): JSON key
        std::optional<std::vector<double>> long_factor;   // NOLINT(readability-identifier-naming): JSON key
        std::optional<std::vector<double>> short_factor;  // NOLINT(readability-identifier-naming): JSON key
        std::string rope_type;                            // NOLINT(readability-identifier-naming): JSON key
        std::optional<std::vector<size_t>> mrope_section; // NOLINT(readability-identifier-naming): JSON key
        bool mrope_interleaved = false;                   // NOLINT(readability-identifier-naming): JSON key
        // YaRN parameters (rope_type == "yarn"). Defaults match the HF fallbacks.
        double beta_fast = 32.0; // NOLINT(readability-identifier-naming): JSON key
        double beta_slow = 1.0;  // NOLINT(readability-identifier-naming): JSON key
        bool truncate    = true; // NOLINT(readability-identifier-naming): JSON key
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(RopeScalingConfig,
                                                    factor,
                                                    low_freq_factor,
                                                    high_freq_factor,
                                                    original_max_position_embeddings,
                                                    attention_factor,
                                                    long_factor,
                                                    short_factor,
                                                    rope_type,
                                                    mrope_section,
                                                    mrope_interleaved,
                                                    beta_fast,
                                                    beta_slow,
                                                    truncate)


    // Rotary frequencies and dimensions for full and sliding attention layers. rope_full_width selects
    // head_dim-wide signed cos and sin tables; false or missing selects half-width tables.
    struct RopeConfig
    {
        double rope_theta;                                    // NOLINT(readability-identifier-naming): JSON key
        double rope_local_base_freq;                          // NOLINT(readability-identifier-naming): JSON key
        uint32_t rope_dimension_count = 0;                    // NOLINT(readability-identifier-naming): JSON key
        std::optional<uint32_t> sliding_rope_dimension_count; // NOLINT(readability-identifier-naming): JSON key
        RopeScalingConfig rope_scaling;                       // NOLINT(readability-identifier-naming): JSON key
        bool rope_full_width = false;                         // NOLINT(readability-identifier-naming): JSON key

        [[nodiscard]] uint32_t get_rope_dimension_count(LayerType layer_type) const
        {
            if (layer_type == LayerType::SlidingAttention && sliding_rope_dimension_count.has_value())
            {
                return sliding_rope_dimension_count.value();
            }
            return rope_dimension_count;
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(RopeConfig,
                                                    rope_theta,
                                                    rope_local_base_freq,
                                                    rope_dimension_count,
                                                    sliding_rope_dimension_count,
                                                    rope_scaling,
                                                    rope_full_width)


    // Attention head dimensions, KV layout and sliding-window settings.
    struct AttentionBlockConfig
    {
        uint8_t num_attention_heads;              // NOLINT(readability-identifier-naming): JSON key
        uint8_t num_key_value_heads;              // NOLINT(readability-identifier-naming): JSON key
        uint32_t head_dim;                        // NOLINT(readability-identifier-naming): JSON key
        std::optional<uint32_t> sliding_head_dim; // NOLINT(readability-identifier-naming): JSON key
        bool swa_enable;                          // NOLINT(readability-identifier-naming): JSON key
        uint8_t swa_ratio = 0;                    // Deprecated in 2.1. NOLINT(readability-identifier-naming): JSON key
        std::optional<uint32_t> sliding_window;   // NOLINT(readability-identifier-naming): JSON key
        bool attn_output_gate = false;            // Qwen3.5: per-head sigmoid gate on attention output.
                                                  // NOLINT(readability-identifier-naming): JSON key
        std::optional<uint8_t> sliding_num_key_value_heads; // NOLINT(readability-identifier-naming): JSON key


        [[nodiscard]] uint32_t get_head_dim(LayerType layer_type) const
        {
            if (layer_type == LayerType::SlidingAttention && sliding_head_dim.has_value())
            {
                return sliding_head_dim.value();
            }
            return head_dim;
        }
        [[nodiscard]] uint32_t get_q_size(LayerType layer_type) const
        {
            return num_attention_heads * get_head_dim(layer_type);
        }
        [[nodiscard]] uint8_t get_num_key_value_heads(LayerType layer_type) const
        {
            return layer_type == LayerType::SlidingAttention ?
                       sliding_num_key_value_heads.value_or(num_key_value_heads) :
                       num_key_value_heads;
        }
        [[nodiscard]] uint32_t get_kv_size(LayerType layer_type) const
        {
            return get_num_key_value_heads(layer_type) * get_head_dim(layer_type);
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(AttentionBlockConfig,
                                                    num_attention_heads,
                                                    num_key_value_heads,
                                                    head_dim,
                                                    sliding_head_dim,
                                                    swa_enable,
                                                    swa_ratio,
                                                    sliding_window,
                                                    attn_output_gate,
                                                    sliding_num_key_value_heads)

    // Dimensions of linear-attention heads, convolution history and recurrent state.
    struct LinearAttentionConfig
    {
        uint32_t conv_kernel_dim = 0; // NOLINT(readability-identifier-naming): JSON key
        uint32_t key_head_dim    = 0; // NOLINT(readability-identifier-naming): JSON key
        uint32_t value_head_dim  = 0; // NOLINT(readability-identifier-naming): JSON key
        uint32_t num_key_heads   = 0; // NOLINT(readability-identifier-naming): JSON key
        uint32_t num_value_heads = 0; // NOLINT(readability-identifier-naming): JSON key

        [[nodiscard]] uint32_t get_key_dim() const { return num_key_heads * key_head_dim; }
        [[nodiscard]] uint32_t get_value_dim() const { return num_value_heads * value_head_dim; }
        [[nodiscard]] uint32_t get_conv_dim() const { return 2 * get_key_dim() + get_value_dim(); }
        [[nodiscard]] uint32_t get_recurrent_state_size() const
        {
            return num_value_heads * key_head_dim * value_head_dim;
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(LinearAttentionConfig,
                                                    conv_kernel_dim,
                                                    key_head_dim,
                                                    value_head_dim,
                                                    num_key_heads,
                                                    num_value_heads)

    // Compiled speculative method, target/draft role and method-specific dimensions.
    struct SpeculativeDecodingConfig
    {
        std::string method                   = "eagle3"; // NOLINT(readability-identifier-naming): JSON key
        bool is_draft                        = false;    // NOLINT(readability-identifier-naming): JSON key
        uint16_t speculative_budget          = 16;       // NOLINT(readability-identifier-naming): JSON key
        uint32_t backbone_hidden_size        = 0;        // NOLINT(readability-identifier-naming): JSON key
        bool use_ordered_embeddings          = false;    // NOLINT(readability-identifier-naming): JSON key
        uint32_t num_centroids               = 0;        // NOLINT(readability-identifier-naming): JSON key
        uint32_t centroid_intermediate_top_k = 0;        // NOLINT(readability-identifier-naming): JSON key

        std::vector<uint8_t> target_layer_ids; // NOLINT(readability-identifier-naming): JSON key
        int32_t mask_token_id = -1;            // NOLINT(readability-identifier-naming): JSON key

        [[nodiscard]] bool is_dflash() const { return method == "dflash"; }
        [[nodiscard]] bool is_eagle3() const { return method == "eagle3"; }
        [[nodiscard]] bool is_gemma4_mtp() const { return method == "gemma4_mtp"; }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(SpeculativeDecodingConfig,
                                                    method,
                                                    is_draft,
                                                    speculative_budget,
                                                    backbone_hidden_size,
                                                    use_ordered_embeddings,
                                                    num_centroids,
                                                    centroid_intermediate_top_k,
                                                    target_layer_ids,
                                                    mask_token_id)

    // Total expert count and the number selected for each token.
    struct MixtureOfExpertsConfig
    {
        uint16_t num_experts;         // NOLINT(readability-identifier-naming): JSON key
        uint16_t num_experts_per_tok; // NOLINT(readability-identifier-naming): JSON key
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(MixtureOfExpertsConfig, num_experts, num_experts_per_tok)


    // Compiled language architecture and layer layout used to choose programs and buffers.
    struct LanguageModelConfig
    {
        TokenEmbedConfig token_cfg;                           // NOLINT(readability-identifier-naming): JSON key
        RopeConfig rope_cfg;                                  // NOLINT(readability-identifier-naming): JSON key
        AttentionBlockConfig attn_cfg;                        // NOLINT(readability-identifier-naming): JSON key
        std::optional<LinearAttentionConfig> linear_attn_cfg; // NOLINT(readability-identifier-naming): JSON key
        uint32_t hidden_size;                                 // NOLINT(readability-identifier-naming): JSON key
        uint8_t num_hidden_layers;                            // NOLINT(readability-identifier-naming): JSON key
        uint16_t lm_head_num_splits;                          // NOLINT(readability-identifier-naming): JSON key
        uint32_t lm_head_split_dim;                           // NOLINT(readability-identifier-naming): JSON key
        LayerTypes layer_types               = {};            // NOLINT(readability-identifier-naming): JSON key
        uint32_t conv_L_cache                = 3;             // NOLINT(readability-identifier-naming): JSON key
        uint32_t hidden_size_per_layer_input = 0;             // NOLINT(readability-identifier-naming): JSON key
        uint32_t num_kv_shared_layers        = 0;             // NOLINT(readability-identifier-naming): JSON key
        double rms_norm_eps                  = 1e-05;         // NOLINT(readability-identifier-naming): JSON key
        bool rms_norm_unit_offset            = false;         // NOLINT(readability-identifier-naming): JSON key
        uint32_t draft_vocab_size            = 0;             // NOLINT(readability-identifier-naming): JSON key
        std::optional<SpeculativeDecodingConfig> speculative_decoding_cfg =
            std::nullopt;                                             // NOLINT(readability-identifier-naming): JSON key
        std::string arch;                                             // NOLINT(readability-identifier-naming): JSON key
        std::optional<MixtureOfExpertsConfig> moe_cfg = std::nullopt; // NOLINT(readability-identifier-naming): JSON key

        // Mixture-of-Experts: the post block is replaced by router + experts + weighted-sum.
        [[nodiscard]] bool is_moe() const { return moe_cfg.has_value(); }
        // gpt_oss feeds a per-head "sink" logit into the attention softmax as an extra
        // per-layer input to the (shared) cache model.
        [[nodiscard]] bool uses_attention_sinks() const { return arch == "gpt_oss"; }

        [[nodiscard]] bool is_kv_shared_layer(uint8_t layer_idx) const
        {
            uint8_t first_shared_layer = num_hidden_layers - num_kv_shared_layers;
            return num_kv_shared_layers > 0 && layer_idx >= first_shared_layer;
        }

        [[nodiscard]] uint8_t get_kv_source_layer(uint8_t layer_idx) const
        {
            if (!is_kv_shared_layer(layer_idx)) { return layer_idx; }
            for (int idx = num_hidden_layers - num_kv_shared_layers - 1; idx >= 0; --idx)
            {
                if (layer_types[idx] == layer_types[layer_idx]) { return static_cast<uint8_t>(idx); }
            }
            return layer_idx;
        }

        [[nodiscard]] uint16_t get_single_num_tokens() const
        {
            const auto& spec = speculative_decoding_cfg;
            if (spec && !(spec->is_gemma4_mtp() && spec->is_draft)) { return spec->speculative_budget; }
            return 1;
        }

        [[nodiscard]] bool is_spec_decode() const { return speculative_decoding_cfg.has_value(); }

        [[nodiscard]] bool is_dflash() const { return is_spec_decode() && speculative_decoding_cfg->is_dflash(); }

        [[nodiscard]] bool is_speculative_draft() const
        {
            return is_spec_decode() && speculative_decoding_cfg.value().is_draft;
        }

        [[nodiscard]] bool is_dflash_draft() const { return is_dflash() && speculative_decoding_cfg->is_draft; }

        [[nodiscard]] bool is_dflash_target() const { return is_dflash() && !speculative_decoding_cfg->is_draft; }

        [[nodiscard]] bool is_eagle3_draft() const
        {
            return is_speculative_draft() && speculative_decoding_cfg.value().is_eagle3();
        }

        [[nodiscard]] bool is_eagle3_target() const
        {
            return is_spec_decode() && speculative_decoding_cfg->is_eagle3() && !speculative_decoding_cfg->is_draft;
        }

        [[nodiscard]] bool is_gemma4_mtp_draft() const
        {
            return is_speculative_draft() && speculative_decoding_cfg.value().is_gemma4_mtp();
        }

        [[nodiscard]] bool is_gemma4_mtp_target() const
        {
            return is_spec_decode() && speculative_decoding_cfg->is_gemma4_mtp() && !speculative_decoding_cfg->is_draft;
        }

        [[nodiscard]] uint32_t get_lm_head_output_size() const
        {
            if (is_speculative_draft() && !is_dflash() && draft_vocab_size > 0) { return draft_vocab_size; }
            return token_cfg.vocab_size;
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(LanguageModelConfig,
                                                    token_cfg,
                                                    rope_cfg,
                                                    attn_cfg,
                                                    num_hidden_layers,
                                                    hidden_size,
                                                    lm_head_num_splits,
                                                    lm_head_split_dim,
                                                    layer_types,
                                                    conv_L_cache,
                                                    hidden_size_per_layer_input,
                                                    num_kv_shared_layers,
                                                    rms_norm_eps,
                                                    rms_norm_unit_offset,
                                                    linear_attn_cfg,
                                                    draft_vocab_size,
                                                    speculative_decoding_cfg,
                                                    arch,
                                                    moe_cfg)


    // Compiled context capacity, prefill block sizes, output mode and tensor layouts.
    struct PipelineConfig
    {
        std::optional<std::string> system_prompt; // NOLINT(readability-identifier-naming): JSON key
        std::optional<std::string> chat_template; // NOLINT(readability-identifier-naming): JSON key
        uint16_t max_num_tokens;                  // NOLINT(readability-identifier-naming): JSON key
        uint16_t input_token_group_size;          // NOLINT(readability-identifier-naming): JSON key
        std::optional<std::vector<uint16_t>>
            input_token_group_offsets;   // NOLINT(readability-identifier-naming): JSON key
        uint16_t future_token_mask_size; // NOLINT(readability-identifier-naming): JSON key
        std::optional<uint16_t> long_context_future_token_mask_size =
            std::nullopt;                  // NOLINT(readability-identifier-naming): JSON key
        bool return_logits;                // NOLINT(readability-identifier-naming): JSON key
        bool use_strided_kv_cache = true;  // NOLINT(readability-identifier-naming): JSON key
        bool quantize_embeddings  = false; // NOLINT(readability-identifier-naming): JSON key
        bool quantize_kv_cache    = false; // NOLINT(readability-identifier-naming): JSON key
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(PipelineConfig,
                                                    system_prompt,
                                                    chat_template,
                                                    max_num_tokens,
                                                    input_token_group_size,
                                                    input_token_group_offsets,
                                                    future_token_mask_size,
                                                    long_context_future_token_mask_size,
                                                    return_logits,
                                                    use_strided_kv_cache,
                                                    quantize_embeddings,
                                                    quantize_kv_cache)


    // Vision program names. Accepts one name or an array in the package JSON.
    struct VisionModelNames : std::vector<std::string>
    {
        using std::vector<std::string>::vector;
    };


    inline void to_json(nlohmann::json& j, const VisionModelNames& names)
    {
        if (names.size() == 1) { j = names.front(); }
        else { j = static_cast<const std::vector<std::string>&>(names); }
    }


    inline void from_json(const nlohmann::json& j, VisionModelNames& names)
    {
        if (j.is_string()) { names = VisionModelNames { j.get<std::string>() }; }
        else if (j.is_array()) { j.get_to(static_cast<std::vector<std::string>&>(names)); }
        else { throw std::runtime_error("vision_model_name must be a string or an array of strings"); }
    }


    // Early Unified packages stored their single audio projector as a string.
    // The compiler now writes an array for both projectors and layered encoders.
    struct AudioModelNames : std::vector<std::string>
    {
        using std::vector<std::string>::vector;
        using std::vector<std::string>::operator=;

        AudioModelNames() = default;
        AudioModelNames(std::vector<std::string> names) : std::vector<std::string>(std::move(names)) {}
    };

    inline void from_json(const nlohmann::json& j, AudioModelNames& names)
    {
        if (j.is_string())
        {
            const auto& name = j.get_ref<const std::string&>();
            names            = name.empty() ? AudioModelNames {} : AudioModelNames { name };
        }
        else { j.get_to(static_cast<std::vector<std::string>&>(names)); }
    }

    struct AudioModelConfig
    {
        uint32_t hidden_size          = 1024;
        uint32_t num_hidden_layers    = 12;
        uint32_t max_tokens           = 750;
        uint32_t attention_chunk_size = 12;
        uint32_t samples_per_token    = 640;
        uint32_t sampling_rate        = 16000;
        uint32_t token_id             = 0;
        uint32_t begin_token_id       = 0;
        uint32_t end_token_id         = 0;

        uint32_t num_frames() const { return 4 * max_tokens; }
        uint32_t padded_tokens() const
        {
            return (max_tokens + attention_chunk_size - 1) / attention_chunk_size * attention_chunk_size;
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(AudioModelConfig,
                                                    hidden_size,
                                                    num_hidden_layers,
                                                    max_tokens,
                                                    attention_chunk_size,
                                                    samples_per_token,
                                                    sampling_rate,
                                                    token_id,
                                                    begin_token_id,
                                                    end_token_id)

    struct VlmConfig
    {
        std::string model_name;                   // NOLINT(readability-identifier-naming): JSON key
        std::string model_type;                   // NOLINT(readability-identifier-naming): JSON key
        std::optional<VisionModelConfig> vm_cfg;  // NOLINT(readability-identifier-naming): JSON key
        std::optional<MmConnectionConfig> mm_cfg; // NOLINT(readability-identifier-naming): JSON key
        LanguageModelConfig lm_cfg;               // NOLINT(readability-identifier-naming): JSON key
        PipelineConfig pipeline_cfg;              // NOLINT(readability-identifier-naming): JSON key
        VisionModelNames vision_model_name = {};  // NOLINT(readability-identifier-naming): JSON key
        std::string language_model_name;          // NOLINT(readability-identifier-naming): JSON key
        std::string gguf_file_name;               // NOLINT(readability-identifier-naming): JSON key

        std::optional<AudioModelConfig> audio_cfg;
        AudioModelNames audio_model_name;

        [[nodiscard]] bool is_gemma4_unified_target() const
        {
            return model_type == "vlm-gemma4_unified" && !lm_cfg.is_speculative_draft();
        }
        [[nodiscard]] bool is_unified_prefill(uint16_t width) const
        {
            return is_gemma4_unified_target() && width == pipeline_cfg.input_token_group_size;
        }
        [[nodiscard]] uint16_t get_prefill_cache_capacity(LayerType layer_type) const
        {
            const auto context = pipeline_cfg.max_num_tokens;
            if (layer_type != LayerType::SlidingAttention) { return context; }
            // A grouped query can need both its sliding history and the end of its image.
            const auto group = pipeline_cfg.input_token_group_size;
            const auto rows  = lm_cfg.attn_cfg.sliding_window.value() + group + vm_cfg.value().max_soft_tokens - 2;
            return std::min<uint32_t>(context, round_up_to(rows, group));
        }
        [[nodiscard]] bool supports_audio() const { return audio_cfg.has_value() && !audio_model_name.empty(); }
        [[nodiscard]] bool is_multimodal() const { return vm_cfg.has_value(); }
        [[nodiscard]] bool supports_image() const
        {
            static bool s_disable_vision = get_env_flag("SIMA_LLIMA_RUN_DISABLE_VISION", false);
            return (is_multimodal() && !(model_type == "vlm-gemma3" && vm_cfg.value().image_sizes[0] > 448)
                    && !s_disable_vision);
        }
    };
    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(VlmConfig,
                                                    model_name,
                                                    model_type,
                                                    vm_cfg,
                                                    mm_cfg,
                                                    lm_cfg,
                                                    pipeline_cfg,
                                                    vision_model_name,
                                                    language_model_name,
                                                    gguf_file_name,
                                                    audio_cfg,
                                                    audio_model_name)

} // namespace simaai::llima
