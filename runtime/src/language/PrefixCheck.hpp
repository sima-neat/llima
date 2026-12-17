#pragma once

// Configuration checks for a prefix-only language model (the backbone of an action model).
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>

#include "VlmConfig.hpp"

namespace simaai::llima
{

    // Throws std::runtime_error naming the first setting a prefix-only backbone cannot run with.
    inline void validate_prefix_backbone(const VlmConfig& cfg)
    {
        const auto& prefix   = cfg.prefix.value();
        const auto& pipeline = cfg.pipeline_cfg;
        const auto& language = cfg.lm_cfg;
        auto require         = [](bool condition, std::string_view message) {
            if (!condition) { throw std::runtime_error(fmt::format("Action-model backbone: {}", message)); }
        };
        const auto& offsets = pipeline.input_token_group_offsets;
        require(offsets && offsets->size() == 1 && offsets->front() == 0,
                "the prefix must be compiled as one input group at offset 0 (input_token_group_offsets [0])");
        require(pipeline.max_num_tokens >= pipeline.input_token_group_size,
                fmt::format("max_num_tokens {} is smaller than the prefix group of {} tokens", pipeline.max_num_tokens,
                            pipeline.input_token_group_size));
        require(prefix.tokens == pipeline.input_token_group_size,
                fmt::format("prefix.tokens {} differs from the compiled group of {} tokens", prefix.tokens,
                            pipeline.input_token_group_size));
        require(!pipeline.quantize_kv_cache, "an INT8 K/V cache is not supported; compile with a BF16 K/V cache");
        require(pipeline.use_strided_kv_cache, "the K/V cache must use the strided layout");
        const bool per_layer_inputs = cfg.model_type == "vlm-gemma4" && language.hidden_size_per_layer_input > 0;
        require(!language.is_spec_decode() && !language.is_moe() && !per_layer_inputs,
                "speculative, MoE and per-layer-input language models cannot be prefixes");
        require(!language.attn_cfg.swa_enable, "sliding-window attention is not supported in a prefix");
        if (language.rope_cfg.rope_scaling.rope_type == "mrope")
        {
            require(cfg.vm_cfg.has_value() && cfg.mm_cfg.has_value()
                        && language.rope_cfg.rope_scaling.mrope_section.has_value(),
                    "an M-RoPE prefix needs the vision and multimodal configs and mrope_section");
        }
        for (const auto type : language.layer_types)
        {
            require(type == LayerType::FullAttention, "every prefix layer must be a full-attention layer");
        }
    }

} // namespace simaai::llima
