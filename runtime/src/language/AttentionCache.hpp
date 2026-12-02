#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>

#include "VlmConfig.hpp"

namespace simaai::llima
{

    class MlaBuffer;

    // Borrowed KV, scale and attention-sink buffers for one layer.
    // Resolves shared-KV layers to their source buffers.
    struct CacheLayerBuffers
    {
        MlaBuffer* Key        = nullptr;
        MlaBuffer* Value      = nullptr;
        MlaBuffer* KeyScale   = nullptr;
        MlaBuffer* ValueScale = nullptr;
        MlaBuffer* Sinks      = nullptr;

        template <class T_Lookup>
        static CacheLayerBuffers MakeForLayer(const VlmConfig& cfg, uint8_t layer, T_Lookup lookup)
        {
            CacheLayerBuffers buffers;
            const auto&       model = cfg.lm_cfg;
            const auto        type  = model.layer_types.at(layer);
            if (type != LayerType::FullAttention && type != LayerType::SlidingAttention)
            {
                return buffers;
            }
            if (model.UsesAttentionSinks())
            {
                buffers.Sinks = lookup(fmt::format("sinks_l{}", layer));
            }
            // Shared assistant inputs are supplied by the paired target at execution.
            if (model.IsGemma4MtpDraft() && model.IsKvSharedLayer(layer))
            {
                return buffers;
            }

            const auto source = model.GetKvSourceLayer(layer);
            buffers.Key       = lookup(fmt::format("cache_key_l{}", source));
            buffers.Value     = lookup(fmt::format("cache_val_l{}", source));
            if (cfg.pipeline_cfg.quantize_kv_cache)
            {
                buffers.KeyScale   = lookup(fmt::format("cache_key_scale_l{}", source));
                buffers.ValueScale = lookup(fmt::format("cache_val_scale_l{}", source));
            }
            return buffers;
        }
    };

    // Identifies which cached KV rows are visible and how many query tokens use them.
    struct CacheWindow
    {
        uint32_t Begin;         // First visible KV row in the backing buffer.
        uint32_t CompiledWidth; // Compiled cache ELF's aligned context width.
        uint32_t ValidRows;     // Valid context, before alignment.
        uint32_t Queries;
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
        std::optional<uint8_t>   KeyScale, Mask, Sinks, ValueScale;
        uint8_t                  Value;
        uint8_t                  Count;
        CacheMaskLayout          MaskKind { CacheMaskLayout::None };

        CachePorts(const VlmConfig& config, uint16_t queries, uint16_t mask_size)
        {
            const auto& language = config.lm_cfg;
            if (queries == language.GetSingleNumTokens())
            {
                if (mask_size > 1)
                {
                    MaskKind = language.IsSpecDecode() ? CacheMaskLayout::Speculative : CacheMaskLayout::Single;
                }
            }
            else if (mask_size > queries)
            {
                MaskKind = CacheMaskLayout::Group;
            }
            uint8_t next = Key + 1;
            if (config.pipeline_cfg.quantize_kv_cache)
            {
                KeyScale = next++;
            }
            if (MaskKind != CacheMaskLayout::None)
            {
                Mask = next++;
            }
            if (language.UsesAttentionSinks())
            {
                Sinks = next++;
            }
            Value = next++;
            if (config.pipeline_cfg.quantize_kv_cache)
            {
                ValueScale = next++;
            }
            Count = next;
        }

        [[nodiscard]] uint32_t GetContextWidth(uint16_t aligned_index, uint16_t queries) const
        {
            const bool single_mask = MaskKind == CacheMaskLayout::Single || MaskKind == CacheMaskLayout::Speculative;
            return static_cast<uint32_t>(aligned_index) + (single_mask ? 1u : queries);
        }

        // The builder materializes slices. The executor can update just pointers and offsets.
        using Dimensions = std::initializer_list<uint32_t>;
        template <class T_Bind>
        void BindLayer(const CacheLayerBuffers& buffers, const VlmConfig& config, LayerType type, CacheWindow window, T_Bind bind) const
        {
            const auto&    attention = config.lm_cfg.attn_cfg;
            const uint32_t heads     = attention.num_key_value_heads;
            const uint32_t capacity  = config.pipeline_cfg.max_num_tokens;
            auto           bind_pair = [&](Dimensions offset, Dimensions shape) {
                bind(Key, buffers.Key, offset, shape);
                bind(Value, buffers.Value, offset, shape);
            };
            if (config.pipeline_cfg.use_strided_kv_cache)
            {
                bind_pair({ 0, window.Begin, 0 }, { heads, capacity, attention.GetHeadDim(type) });
            }
            else
            {
                bind_pair({ window.Begin, 0 }, { window.CompiledWidth, attention.GetKvSize(type) });
            }
            if (KeyScale)
            {
                bind(*KeyScale, buffers.KeyScale, { 0, window.Begin, 0 }, { heads, capacity, 1 });
                bind(*ValueScale, buffers.ValueScale, { 0, window.Begin, 0 }, { heads, capacity, 1 });
            }
            if (Sinks)
            {
                bind(*Sinks, buffers.Sinks, { 0, 0 }, { window.Queries, attention.num_attention_heads });
            }
        }

        template <class T_Bind>
        void BindMask(MlaBuffer* buffer, CacheWindow window, uint32_t capacity, bool packed_rows, T_Bind bind) const
        {
            switch (MaskKind)
            {
                case CacheMaskLayout::None:
                    break;
                case CacheMaskLayout::Group:
                    bind(*Mask, buffer, { 0 }, { window.Queries * window.CompiledWidth });
                    break;
                case CacheMaskLayout::Single:
                    bind(*Mask, buffer, { capacity - window.ValidRows }, { window.CompiledWidth });
                    break;
                case CacheMaskLayout::Speculative:
                    // DFlash and MTP upload packed rows relative to the bound KV slice.
                    bind(*Mask, buffer, { 0, packed_rows ? 0u : window.Begin }, { window.Queries, window.CompiledWidth });
                    break;
            }
        }
    };

} // namespace simaai::llima
