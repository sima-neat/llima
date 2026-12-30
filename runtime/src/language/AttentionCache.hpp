#pragma once

#include <algorithm>
#include <compare>
#include <cstdint>
#include <initializer_list>
#include <optional>

#include "VlmConfig.hpp"

namespace simaai::llima
{

    class MlaBuffer;

    // Identifies a cache program shared by layers with the same attention layout.
    struct CacheProgramKey
    {
        uint16_t width;
        bool sliding;
        uint16_t aligned_position;
        auto operator<=>(const CacheProgramKey&) const = default;
    };

    inline uint16_t
    cache_mask_size(const PipelineConfig& pipeline, LayerType type, uint16_t context_length, bool is_group)
    {
        constexpr uint16_t long_context_min_tokens = 2048;
        if (type != LayerType::SlidingAttention && pipeline.long_context_future_token_mask_size
            && context_length > long_context_min_tokens)
        {
            return *pipeline.long_context_future_token_mask_size;
        }
        return is_group ? pipeline.input_token_group_size : pipeline.future_token_mask_size;
    }

    inline CacheProgramKey select_cache_program(const VlmConfig& cfg,
                                                LayerType layer_type,
                                                uint16_t num_tokens,
                                                uint16_t token_idx,
                                                uint16_t cache_token_idx_begin)
    {
        const uint16_t eff_token_idx         = token_idx - cache_token_idx_begin;
        const uint16_t eff_num_cached_tokens = token_idx + num_tokens - cache_token_idx_begin;
        const uint16_t single_num_tokens     = cfg.lm_cfg.get_single_num_tokens();
        const bool is_single_model           = num_tokens == single_num_tokens;
        const uint16_t sliding_window        = cfg.lm_cfg.attn_cfg.sliding_window.value_or(0);
        const auto& attention                = cfg.lm_cfg.attn_cfg;
        const bool separate_sliding_cache =
            layer_type == LayerType::SlidingAttention
            && (attention.get_head_dim(layer_type) != attention.head_dim
                || attention.get_num_key_value_heads(layer_type) != attention.num_key_value_heads);
        const auto& pipeline        = cfg.pipeline_cfg;
        const auto full_decode_mask = cache_mask_size(pipeline, LayerType::FullAttention, sliding_window, false);
        // Bucket differences matter only when the sliding window truncates the context.
        const bool sliding_cache_mask_differs =
            (layer_type == LayerType::SlidingAttention && !separate_sliding_cache
             && sliding_window < pipeline.max_num_tokens
             && (cache_mask_size(pipeline, LayerType::FullAttention, sliding_window, true)
                     != cache_mask_size(pipeline, LayerType::SlidingAttention, sliding_window, true)
                 || full_decode_mask != cache_mask_size(pipeline, LayerType::SlidingAttention, sliding_window, false)));
        const bool use_sliding_cache =
            (separate_sliding_cache
             || (layer_type == LayerType::SlidingAttention && (!is_single_model || cfg.lm_cfg.is_spec_decode())
                 && token_idx + num_tokens > sliding_window)
             // Older Gemma 2 packages pad the sliding graph. For ordinary decode, reuse the full
             // graph when it covers the window exactly, so the last read stays within KV storage.
             || (is_single_model && sliding_cache_mask_differs && eff_num_cached_tokens >= sliding_window
                 && (cfg.lm_cfg.is_spec_decode() || sliding_window % full_decode_mask != 0)));
        const LayerType cache_layer_type = (use_sliding_cache ? LayerType::SlidingAttention : LayerType::FullAttention);
        const uint16_t mask_size = cache_mask_size(pipeline, cache_layer_type, eff_num_cached_tokens, !is_single_model);
        const bool use_single_future_token_mask = is_single_model && mask_size > 1;
        const bool use_group_future_token_mask  = (!is_single_model && mask_size > num_tokens);

        uint16_t aligned_eff_token_idx;
        if (use_single_future_token_mask)
        {
            aligned_eff_token_idx =
                std::min(round_up_to(eff_num_cached_tokens, mask_size) - 1, pipeline.max_num_tokens - 1);
        }
        else if (use_group_future_token_mask)
        {
            const uint16_t aligned_eff_num_cached_tokens =
                std::min<uint16_t>(round_up_to(eff_num_cached_tokens, mask_size), pipeline.max_num_tokens);
            aligned_eff_token_idx = aligned_eff_num_cached_tokens - num_tokens;
        }
        else { aligned_eff_token_idx = eff_token_idx; }
        if (use_sliding_cache && is_single_model)
        {
            // The last bucket spans the first query's window and the remaining verification rows.
            aligned_eff_token_idx = std::min<int>(aligned_eff_token_idx, sliding_window + num_tokens - 2);
        }

        return { num_tokens, use_sliding_cache, aligned_eff_token_idx };
    }

    // Borrowed KV, scale and attention-sink buffers for one layer.
    // Resolves shared-KV layers to their source buffers.
    struct CacheLayerBuffers
    {
        MlaBuffer* key         = nullptr;
        MlaBuffer* value       = nullptr;
        MlaBuffer* key_scale   = nullptr;
        MlaBuffer* value_scale = nullptr;
        MlaBuffer* sinks       = nullptr;

        template <class T_Lookup>
        static CacheLayerBuffers make_for_layer(const VlmConfig& cfg, uint8_t layer, T_Lookup lookup)
        {
            CacheLayerBuffers buffers;
            const auto& model = cfg.lm_cfg;
            const auto type   = model.layer_types.at(layer);
            if (!is_attention_layer(type)) { return buffers; }
            if (model.uses_attention_sinks()) { buffers.sinks = lookup(fmt::format("sinks_l{}", layer)); }
            // Shared assistant inputs are supplied by the paired target at execution.
            if (model.is_gemma4_mtp_draft() && model.is_kv_shared_layer(layer)) { return buffers; }

            const auto source = model.get_kv_source_layer(layer);
            buffers.key       = lookup(fmt::format("cache_key_l{}", source));
            buffers.value     = lookup(fmt::format("cache_val_l{}", source));
            if (cfg.pipeline_cfg.quantize_kv_cache)
            {
                buffers.key_scale   = lookup(fmt::format("cache_key_scale_l{}", source));
                buffers.value_scale = lookup(fmt::format("cache_val_scale_l{}", source));
            }
            return buffers;
        }
    };

    // Identifies which cached KV rows are visible and how many query tokens use them.
    struct CacheWindow
    {
        uint32_t begin;          // First visible KV row in the backing buffer.
        uint32_t compiled_width; // Compiled cache ELF's aligned context width.
        uint32_t valid_rows;     // Valid context, before alignment.
        uint32_t queries;
    };

    // Selects the shape and offset of the cache program's attention mask input.
    enum class CacheMaskLayout
    {
        None,
        Group,
        Single,
        Speculative
    };

    // Defines cache-stage input positions and slice layouts from the compiled configuration.
    // Used by both binding construction and execution to keep optional inputs consistent.
    struct CachePorts
    {
        static constexpr uint8_t Query = 0;
        static constexpr uint8_t Key   = 1;
        std::optional<uint8_t> key_scale, mask, sinks, value_scale;
        uint8_t value;
        uint8_t count;
        CacheMaskLayout mask_kind { CacheMaskLayout::None };

        CachePorts(const VlmConfig& config, uint16_t queries, uint16_t mask_size, bool unified_sliding = false)
        {
            const auto& language = config.lm_cfg;
            if (queries == language.get_single_num_tokens())
            {
                if (mask_size > 1)
                {
                    mask_kind = language.is_spec_decode() ? CacheMaskLayout::Speculative : CacheMaskLayout::Single;
                }
            }
            else if (mask_size > queries || unified_sliding) { mask_kind = CacheMaskLayout::Group; }
            uint8_t next = Key + 1;
            if (config.pipeline_cfg.quantize_kv_cache) { key_scale = next++; }
            if (mask_kind != CacheMaskLayout::None) { mask = next++; }
            if (language.uses_attention_sinks()) { sinks = next++; }
            value = next++;
            if (config.pipeline_cfg.quantize_kv_cache) { value_scale = next++; }
            count = next;
        }

        [[nodiscard]] uint32_t get_context_width(uint16_t aligned_index, uint16_t queries) const
        {
            const bool single_mask = mask_kind == CacheMaskLayout::Single || mask_kind == CacheMaskLayout::Speculative;
            return static_cast<uint32_t>(aligned_index) + (single_mask ? 1u : queries);
        }

        // The builder materializes slices. The executor can update just pointers and offsets.
        using Dimensions = std::initializer_list<uint32_t>;
        template <class T_Bind>
        void bind_layer(const CacheLayerBuffers& buffers,
                        const VlmConfig& config,
                        LayerType type,
                        CacheWindow window,
                        T_Bind bind) const
        {
            const auto& attention   = config.lm_cfg.attn_cfg;
            const uint32_t heads    = attention.get_num_key_value_heads(type);
            const uint32_t capacity = config.pipeline_cfg.max_num_tokens;
            auto bind_pair          = [&](Dimensions offset, Dimensions shape) {
                bind(Key, buffers.key, offset, shape);
                bind(value, buffers.value, offset, shape);
            };
            if (config.pipeline_cfg.use_strided_kv_cache)
            {
                bind_pair({ 0, window.begin, 0 }, { heads, capacity, attention.get_head_dim(type) });
            }
            else { bind_pair({ window.begin, 0 }, { window.compiled_width, attention.get_kv_size(type) }); }
            if (key_scale)
            {
                bind(*key_scale, buffers.key_scale, { 0, window.begin, 0 }, { heads, capacity, 1 });
                bind(*value_scale, buffers.value_scale, { 0, window.begin, 0 }, { heads, capacity, 1 });
            }
            if (sinks) { bind(*sinks, buffers.sinks, { 0, 0 }, { window.queries, attention.num_attention_heads }); }
        }

        template <class T_Bind>
        void bind_mask(MlaBuffer* buffer, CacheWindow window, uint32_t capacity, bool packed_rows, T_Bind bind) const
        {
            switch (mask_kind)
            {
                case CacheMaskLayout::None: break;
                case CacheMaskLayout::Group:
                    bind(*mask, buffer, { 0 }, { window.queries * window.compiled_width });
                    break;
                case CacheMaskLayout::Single:
                    bind(*mask, buffer, { capacity - window.valid_rows }, { window.compiled_width });
                    break;
                case CacheMaskLayout::Speculative:
                    // DFlash and MTP upload packed rows relative to the bound KV slice.
                    bind(*mask, buffer, { 0, packed_rows ? 0u : window.begin },
                         { window.queries, window.compiled_width });
                    break;
            }
        }
    };

} // namespace simaai::llima
