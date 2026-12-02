#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <limits>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"


namespace simaai::llima
{
    namespace
    {
        constexpr size_t PerLayerEmbeddingMaxShardSize = 1024ULL * 1024 * 1024;
    }


    void LanguageWorkspace::PublishBufferBytes()
    {
        size_t bytes = 0;
        for (const auto& [name, buffer] : Buffers)
        {
            bytes += buffer.GetAllocationSize();
        }
        BufferBytes.store(bytes, std::memory_order_relaxed);
    }

    void LanguageModel::DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype, bool align_last_dim)
    {
        m_Workspace->Buffers.erase(name);
        m_Workspace->Buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }

    void LanguageModel::DefineResourceBuffer(const std::string&         name,
                                             const std::vector<size_t>& shape,
                                             const std::string&         dtype,
                                             bool                       align_last_dim)
    {
        m_Assets->Buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }

    void LanguageModel::DefineCacheBuffer(const std::string&         name,
                                          const std::vector<size_t>& shape,
                                          const std::string&         dtype)
    {
        if (!m_CacheLayout->Buffers.try_emplace(name, CacheLayout::BufferSpec { shape, dtype }).second)
        {
            return;
        }
        const auto bytes = MlaBuffer(name, shape, dtype, true).GetAllocationSize();
        if (bytes > std::numeric_limits<size_t>::max() - m_CacheLayout->BytesPerSlot)
        {
            throw std::overflow_error("KV cache slot allocation size overflows size_t");
        }
        m_CacheLayout->BytesPerSlot += bytes;
        m_Workspace->CacheBindings.try_emplace(name);
    }

    MlaBuffer& LanguageModel::GetBuffer(const std::string& name)
    {
        if (auto it = m_Workspace->Buffers.find(name); it != m_Workspace->Buffers.end())
        {
            return it->second;
        }
        if (auto it = m_ActiveCache->Buffers.find(name); it != m_ActiveCache->Buffers.end())
        {
            return it->second;
        }
        return m_Assets->Buffers.at(name);
    }

    bool LanguageModel::HasBuffer(const std::string& name) const
    {
        return m_Workspace->Buffers.contains(name) || m_ActiveCache->Buffers.contains(name) || m_Assets->Buffers.contains(name);
    }

    void LanguageModel::DefineBufferFreqTable(const std::string& name, uint32_t rope_dimension_count)
    {
        DefineBuffer(
            fmt::format("{}_freq_real", name),
            { m_Cfg.pipeline_cfg.max_num_tokens, rope_dimension_count / 2 });
        DefineBuffer(
            fmt::format("{}_freq_imag", name),
            { m_Cfg.pipeline_cfg.max_num_tokens, rope_dimension_count / 2 });
    }


    void LanguageModel::DefineBuffers()
    {
        DefineEmbeddingAndPositionBuffers();
        DefineSequenceBuffers();
        DefineWorkspaceBuffers();
    }

    void LanguageModel::DefineEmbeddingAndPositionBuffers()
    {
        // Embedding table. Drafts use the target's embeddings, so skip.
        const bool is_draft = m_Cfg.lm_cfg.IsSpeculativeDraft();
        if (!is_draft)
        {
            if (!m_Assets->OffloadedEmbeddings)
            {
                DefineResourceBuffer(
                    "embeddings",
                    { m_Cfg.lm_cfg.token_cfg.vocab_size, m_Cfg.lm_cfg.hidden_size },
                    (m_Cfg.pipeline_cfg.quantize_embeddings) ? "int8" : "bfloat16");
            }
            if (m_Assets->OffloadedEmbeddings)
            {
                DefineBuffer("offload_decode_embeds", { 1, m_Cfg.lm_cfg.hidden_size }, m_Cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
                if (m_Cfg.pipeline_cfg.quantize_embeddings)
                {
                    DefineBuffer("offload_decode_scales", { 1, 1 });
                }
            }
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                DefineResourceBuffer("embedding_scales", { m_Cfg.lm_cfg.token_cfg.vocab_size, 1 });
            }
        }
        if (m_Cfg.lm_cfg.IsSpecDecode()
            && m_Cfg.pipeline_cfg.quantize_embeddings)
        {
            const uint16_t single_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
            DefineBuffer(
                fmt::format("speculative_input_embeds_n{}", single_num_tokens),
                { single_num_tokens, m_Cfg.lm_cfg.hidden_size },
                "int8");
            DefineBuffer(
                fmt::format("speculative_input_embedding_scales_n{}", single_num_tokens),
                { single_num_tokens, 1 });
            const uint16_t group_num_tokens = m_Cfg.pipeline_cfg.input_token_group_size;
            if (is_draft && m_UseGroupTokenModels && group_num_tokens != single_num_tokens)
            {
                DefineBuffer(
                    fmt::format("speculative_input_embeds_n{}", group_num_tokens),
                    { group_num_tokens, m_Cfg.lm_cfg.hidden_size },
                    "int8");
                DefineBuffer(
                    fmt::format("speculative_input_embedding_scales_n{}", group_num_tokens),
                    { group_num_tokens, 1 });
            }
        }

        // Frequency tables.
        DefineBufferFreqTable(
            "global",
            m_Cfg.lm_cfg.rope_cfg.GetRopeDimensionCount(LayerType::FullAttention));
        if (m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            DefineBufferFreqTable(
                "local",
                m_Cfg.lm_cfg.rope_cfg.GetRopeDimensionCount(LayerType::SlidingAttention));
        }

        if (HasLinearAttentionLayers())
        {
            DefineBuffer(
                "linear_valid_mask",
                { std::max(
                      m_Cfg.pipeline_cfg.input_token_group_size,
                      m_Cfg.lm_cfg.GetSingleNumTokens()),
                  1 },
                "bfloat16",
                true);
        }
    }

    void LanguageModel::DefineSequenceBuffers()
    {
        std::vector<size_t> cache_shape;
        const uint16_t      conv_working_len = m_Cfg.pipeline_cfg.input_token_group_size + m_Cfg.lm_cfg.conv_L_cache - 2;
        std::vector<size_t> conv_cache_shape { conv_working_len, m_Cfg.lm_cfg.hidden_size };
        for (uint8_t i = 0; i < m_Cfg.lm_cfg.num_hidden_layers; ++i)
        {
            if (m_Cfg.lm_cfg.layer_types[i] == LayerType::Conv)
            {
                DefineCacheBuffer(fmt::format("conv_cache_history_l{}", i), conv_cache_shape);
            }
            else if (m_Cfg.lm_cfg.layer_types[i] == LayerType::LinearAttention)
            {
                const auto&    linear_cfg              = GetLinearAttnCfg();
                const uint16_t linear_conv_working_len = static_cast<uint16_t>(
                    m_Cfg.pipeline_cfg.input_token_group_size + linear_cfg.conv_kernel_dim - 2);
                DefineCacheBuffer(
                    fmt::format("linear_conv_cache_history_l{}", i),
                    { linear_conv_working_len, linear_cfg.GetConvDim() });
                DefineCacheBuffer(
                    fmt::format("linear_delta_state_history_l{}", i),
                    { 1,
                      linear_cfg.GetRecurrentStateSize() });
                // Ping-pong state avoids MLA read-after-write corruption during grouped prefill.
                DefineCacheBuffer(
                    fmt::format("linear_delta_state_history_alt_l{}", i),
                    { 1, linear_cfg.GetRecurrentStateSize() });
                if (m_Cfg.lm_cfg.IsDflash()
                    && !m_Cfg.lm_cfg.speculative_decoding_cfg.value().is_draft)
                {
                    const uint16_t block_size = m_Cfg.lm_cfg.GetSingleNumTokens();
                    DefineBuffer(
                        fmt::format("linear_conv_prefix_states_l{}", i),
                        { block_size + linear_cfg.conv_kernel_dim - 2, linear_cfg.GetConvDim() });
                    DefineBuffer(
                        fmt::format("linear_delta_resolver_output_l{}", i),
                        { 1, linear_cfg.GetRecurrentStateSize() });
                    DefineBuffer(
                        fmt::format("linear_delta_resolver_key_l{}", i),
                        { linear_cfg.num_value_heads,
                          block_size,
                          linear_cfg.key_head_dim });
                    DefineBuffer(
                        fmt::format("linear_delta_resolver_value_l{}", i),
                        { linear_cfg.num_value_heads,
                          block_size,
                          linear_cfg.value_head_dim });
                    DefineBuffer(
                        fmt::format("linear_delta_resolver_decay_mask_l{}", i),
                        { linear_cfg.num_value_heads, block_size, block_size });
                }
            }
            else
            {
                if (m_Cfg.pipeline_cfg.use_strided_kv_cache)
                {
                    cache_shape = {
                        m_Cfg.lm_cfg.attn_cfg.num_key_value_heads,
                        m_Cfg.pipeline_cfg.max_num_tokens,
                        m_Cfg.lm_cfg.attn_cfg.GetHeadDim(m_Cfg.lm_cfg.layer_types[i])
                    };
                }
                else
                {
                    cache_shape = {
                        m_Cfg.pipeline_cfg.max_num_tokens,
                        m_Cfg.lm_cfg.attn_cfg.GetKvSize(m_Cfg.lm_cfg.layer_types[i])
                    };
                }
                if (!m_Cfg.lm_cfg.IsKvSharedLayer(i))
                {
                    std::string kv_dtype = m_Cfg.pipeline_cfg.quantize_kv_cache ? "int8" : "bfloat16";
                    DefineCacheBuffer(fmt::format("cache_key_l{}", i), cache_shape, kv_dtype);
                    DefineCacheBuffer(fmt::format("cache_val_l{}", i), cache_shape, kv_dtype);
                    if (m_Cfg.pipeline_cfg.quantize_kv_cache)
                    {
                        // Keep the logical C=1 scale shape. MLABuffer aligns each BF16 row to
                        // the 16-byte MLA row required by the physical HWC16 layout.
                        std::vector<size_t> scale_shape = {
                            m_Cfg.lm_cfg.attn_cfg.num_key_value_heads,
                            m_Cfg.pipeline_cfg.max_num_tokens,
                            1
                        };
                        DefineCacheBuffer(fmt::format("cache_key_scale_l{}", i), scale_shape);
                        DefineCacheBuffer(fmt::format("cache_val_scale_l{}", i), scale_shape);
                    }
                }
            }
        }
    }

    void LanguageModel::DefineWorkspaceBuffers()
    {
        const bool is_draft            = m_Cfg.lm_cfg.IsSpeculativeDraft();
        const bool is_eagle3_draft     = m_Cfg.lm_cfg.IsEagle3Draft();
        const bool is_gemma4_mtp_draft = m_Cfg.lm_cfg.IsGemma4MtpDraft();
        // gpt_oss attention sinks: per-head logit for the (shared) cache model, one buffer per
        // layer broadcast across tokens; the cache model slices num_tokens rows.
        if (m_Cfg.lm_cfg.UsesAttentionSinks())
        {
            uint16_t max_sink_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
            if (m_UseGroupTokenModels)
            {
                max_sink_tokens = std::max(max_sink_tokens, m_Cfg.pipeline_cfg.input_token_group_size);
            }
            for (uint8_t i = 0; i < m_Cfg.lm_cfg.num_hidden_layers; ++i)
            {
                DefineResourceBuffer(
                    fmt::format("sinks_l{}", i),
                    { max_sink_tokens, m_Cfg.lm_cfg.attn_cfg.num_attention_heads });
            }
        }

        // Deepstack features for qwen3.
        if (m_Cfg.vm_cfg.has_value())
        {
            for (size_t i = 0; i < m_Cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
            {
                DefineBuffer(
                    fmt::format("deepstack_feature_l{}_active_cache", i),
                    { m_Cfg.pipeline_cfg.max_num_tokens, m_Cfg.lm_cfg.hidden_size });
            }
        }

        // Select the compiled widths that need workspace buffers.
        const uint16_t        single_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        std::vector<uint16_t> num_tokens_vec { single_num_tokens };
        if (m_UseGroupTokenModels
            && m_Cfg.pipeline_cfg.input_token_group_size != single_num_tokens)
        {
            num_tokens_vec.emplace_back(m_Cfg.pipeline_cfg.input_token_group_size);
        }
        // Allocate masks for decode, speculative verification, and grouped prefill.
        const uint16_t max_future_token_mask_size = GetMaxFutureTokenMaskSize();
        if (max_future_token_mask_size > 1)
        {
            if (m_Cfg.lm_cfg.IsSpecDecode())
            {
                DefineBuffer(
                    "future_token_mask",
                    { m_Cfg.lm_cfg.GetSingleNumTokens(), m_Cfg.pipeline_cfg.max_num_tokens });
            }
            else
            {
                uint32_t full_token_mask_size = RoundUpToRow(
                    m_Cfg.pipeline_cfg.max_num_tokens + max_future_token_mask_size - 1);
                DefineBuffer(
                    "future_token_mask",
                    { full_token_mask_size });
            }
        }
        if (m_Cfg.lm_cfg.IsSpecDecode()
            && m_Cfg.lm_cfg.speculative_decoding_cfg->IsGemma4Mtp()
            && m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            // Full and sliding attention can use different compiled mask strides.
            // They need separate storage because the entire transformer is queued.
            DefineBuffer(
                "gemma4_mtp_sliding_future_token_mask",
                { m_Cfg.lm_cfg.GetSingleNumTokens(), m_Cfg.pipeline_cfg.max_num_tokens });
        }
        const uint16_t group_size = m_Cfg.pipeline_cfg.input_token_group_size;
        if (m_UseGroupTokenModels
            && GetCacheMaskSize(
                   LayerType::FullAttention,
                   m_Cfg.pipeline_cfg.max_num_tokens,
                   true)
                   > group_size)
        {
            DefineBuffer(
                "group_future_token_mask",
                { static_cast<size_t>(group_size) * m_Cfg.pipeline_cfg.max_num_tokens },
                "bfloat16",
                false);
        }
        if (m_UseGroupTokenModels
            && m_Cfg.lm_cfg.attn_cfg.swa_enable
            && GetCacheMaskSize(
                   LayerType::SlidingAttention,
                   m_Cfg.pipeline_cfg.max_num_tokens,
                   true)
                   > group_size)
        {
            DefineBuffer(
                "group_sliding_future_token_mask",
                { static_cast<size_t>(group_size) * m_Cfg.pipeline_cfg.max_num_tokens },
                "bfloat16",
                false);
        }

        // Allocate intermediate tensors for each compiled width.
        for (const auto& num_tokens : num_tokens_vec)
        {
            // Pre input (for layer_idx > 0), post input and post output.
            DefineBuffer(
                fmt::format("n{}_buffer1", num_tokens),
                { num_tokens, m_Cfg.lm_cfg.hidden_size });
            if (m_Cfg.lm_cfg.IsDflash() && !is_draft)
            {
                const auto capture_count =
                    m_Cfg.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
                for (size_t index = 0; index < capture_count; ++index)
                {
                    DefineBuffer(
                        fmt::format("dflash_target_hidden_n{}_{}", num_tokens, index),
                        { num_tokens, m_Cfg.lm_cfg.hidden_size });
                }
            }

            // Pre output and cache input.
            DefineBuffer(
                fmt::format("n{}_buffer2", num_tokens),
                { m_Cfg.lm_cfg.attn_cfg.num_attention_heads, num_tokens, m_Cfg.lm_cfg.attn_cfg.head_dim });

            // Cache output and post input.
            DefineBuffer(
                fmt::format("n{}_buffer3", num_tokens),
                { num_tokens, m_Cfg.lm_cfg.attn_cfg.GetQSize(LayerType::FullAttention) });

            if (UsesPerLayerInputs())
            {
                // Output of the standalone per-layer model, consumed by each post layer.
                DefineBuffer(
                    fmt::format("n{}_per_layer_input", num_tokens),
                    { m_Cfg.lm_cfg.num_hidden_layers * num_tokens, m_Cfg.lm_cfg.hidden_size_per_layer_input });
            }

            if (m_Cfg.lm_cfg.IsGemma4MtpTarget())
            {
                DefineBuffer(
                    fmt::format("n{}_target_hidden_states", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
            }

            // Mixture-of-Experts working buffers (router outputs + per-expert outputs).
            if (m_Cfg.lm_cfg.IsMoe())
            {
                const uint16_t num_experts = m_Cfg.lm_cfg.moe_cfg.value().num_experts;
                const uint16_t top_k       = m_Cfg.lm_cfg.moe_cfg.value().num_experts_per_tok;
                // Router outputs: top-k weights + selected indices (int32 from the MLA), residual
                // h, and norm(h) (computed once by the router; every expert consumes it).
                DefineBuffer(fmt::format("n{}_router_values", num_tokens), { num_tokens, top_k });
                DefineBuffer(
                    fmt::format("n{}_router_indices", num_tokens),
                    { num_tokens, top_k },
                    "int32");
                DefineBuffer(
                    fmt::format("n{}_residual", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
                DefineBuffer(
                    fmt::format("n{}_norm_hidden", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
                // Dense per-expert routing weights (host scatters the k values here).
                DefineBuffer(fmt::format("n{}_router_weights", num_tokens), { num_tokens, num_experts });
                // Decode routes selected experts into top-k slots; prefill combines all experts.
                const uint16_t num_outputs = num_tokens == 1 ? top_k : num_experts;
                for (uint16_t e = 0; e < num_outputs; ++e)
                {
                    DefineBuffer(
                        fmt::format("n{}_expert{}", num_tokens, e),
                        { num_tokens, m_Cfg.lm_cfg.hidden_size });
                }
            }

            // Qwen3.5: transient gate buffer, written by Pre and consumed by Post within the same layer.
            if (m_Cfg.lm_cfg.attn_cfg.attn_output_gate)
            {
                DefineBuffer(
                    fmt::format("n{}_buffer_gate", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.attn_cfg.GetQSize(LayerType::FullAttention) });
            }

            // EAGLE3 draft-only buffers: second pre input, hidden-state output, FC fusion.
            if (is_eagle3_draft)
            {
                DefineBuffer(
                    fmt::format("n{}_buffer1a", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
                DefineBuffer(
                    fmt::format("n{}_buffer5", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
                DefineBuffer(
                    fmt::format("fc_n{}_input", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size * 3 });
            }
            else if (is_gemma4_mtp_draft)
            {
                DefineBuffer(
                    fmt::format("gemma4_mtp_input_n{}", num_tokens),
                    { num_tokens, 2 * m_Cfg.lm_cfg.speculative_decoding_cfg->backbone_hidden_size });
                DefineBuffer(
                    fmt::format("n{}_buffer5", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.speculative_decoding_cfg->backbone_hidden_size });
                if (m_Cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings)
                {
                    DefineBuffer(
                        fmt::format("n{}_gemma4_mtp_centroid_logits", num_tokens),
                        { num_tokens, m_Cfg.lm_cfg.speculative_decoding_cfg->num_centroids });
                }
            }
            if (is_eagle3_draft || (m_Cfg.lm_cfg.IsDflash() && is_draft))
            {
                DefineBuffer(
                    fmt::format("fc_n{}_output", num_tokens),
                    { num_tokens, m_Cfg.lm_cfg.hidden_size });
            }
        }

        // Set up per-layer embedding tables and staging buffers.
        if (UsesPerLayerInputs())
        {
            const std::string dtype = m_Cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16";
            // Vocabulary sharding keeps every token's complete L*H row contiguous.
            const size_t out_dim = static_cast<size_t>(m_Cfg.lm_cfg.num_hidden_layers)
                                   * m_Cfg.lm_cfg.hidden_size_per_layer_input;
            const size_t elem_size = m_Cfg.pipeline_cfg.quantize_embeddings ? sizeof(int8_t) : sizeof(Eigen::bfloat16);
            if (!m_Assets->Ready)
            {
                m_Assets->PerLayerEmbeddingRowsPerShard = std::max<size_t>(
                    1,
                    PerLayerEmbeddingMaxShardSize / (out_dim * elem_size));
            }
            const size_t vocab_size = m_Cfg.lm_cfg.token_cfg.vocab_size;
            const size_t num_shards = (vocab_size + m_Assets->PerLayerEmbeddingRowsPerShard - 1) / m_Assets->PerLayerEmbeddingRowsPerShard;
            if (!m_Assets->Ready)
            {
                m_Assets->PerLayerEmbeddingShards.clear();
                m_Assets->PerLayerEmbeddingShards.reserve(num_shards);
            }
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                DefineResourceBuffer("per_layer_embedding_scales", { vocab_size, 1 });
            }
            for (size_t shard_idx = 0; !m_Assets->OffloadedEmbeddings && shard_idx < num_shards; ++shard_idx)
            {
                const size_t row_begin = shard_idx * m_Assets->PerLayerEmbeddingRowsPerShard;
                const size_t num_rows  = std::min(
                    m_Assets->PerLayerEmbeddingRowsPerShard,
                    vocab_size - row_begin);
                const auto name = fmt::format("per_layer_embeddings_s{}", shard_idx);
                DefineResourceBuffer(
                    name,
                    { num_rows, out_dim },
                    dtype);
                if (!m_Assets->Ready)
                {
                    m_Assets->PerLayerEmbeddingShards.emplace_back(&m_Assets->Buffers.at(name));
                }
            }
            // MTP target verification consumes a native speculative-width projection.
            const auto            speculative_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
            std::vector<uint16_t> per_layer_num_tokens_vec {
                (m_Cfg.lm_cfg.IsGemma4MtpTarget() || m_Cfg.lm_cfg.IsDflash()) ? speculative_num_tokens : uint16_t { 1 }
            };
            if (m_UseGroupTokenModels)
            {
                const auto group_num_tokens = m_Cfg.pipeline_cfg.input_token_group_size;
                if (std::find(
                        per_layer_num_tokens_vec.begin(),
                        per_layer_num_tokens_vec.end(),
                        group_num_tokens)
                    == per_layer_num_tokens_vec.end())
                {
                    per_layer_num_tokens_vec.emplace_back(group_num_tokens);
                }
            }
            for (const auto num_tokens : per_layer_num_tokens_vec)
            {
                DefineBuffer(
                    fmt::format("per_layer_emb_staging_n{}", num_tokens),
                    { num_tokens, out_dim },
                    dtype);
                if (m_Cfg.pipeline_cfg.quantize_embeddings)
                {
                    DefineBuffer(
                        fmt::format("per_layer_emb_staging_scale_n{}", num_tokens),
                        { num_tokens, 1 });
                }
            }
        }

        DefineOutputBuffers(num_tokens_vec);

        m_Workspace->Rope.GlobalReal = &m_Workspace->Buffers.at("global_freq_real");
        m_Workspace->Rope.GlobalImag = &m_Workspace->Buffers.at("global_freq_imag");
        if (m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            m_Workspace->Rope.LocalReal = &m_Workspace->Buffers.at("local_freq_real");
            m_Workspace->Rope.LocalImag = &m_Workspace->Buffers.at("local_freq_imag");
        }
    }

    void LanguageModel::DefineOutputBuffers(std::span<const uint16_t> widths)
    {
        const bool is_draft = m_Cfg.lm_cfg.IsSpeculativeDraft();
        if (!m_Cfg.lm_cfg.IsSpecDecode())
        {
            if (!m_LmHeadReturnsLogits)
            {
                DefineBuffer("n1_buffer4", { 1 }, "int32");
            }
            else
            {
                DefineBuffer("n1_buffer4", { m_Cfg.lm_cfg.token_cfg.vocab_size });
            }
        }
        else
        {
            const auto  lm_head_output_size = m_Cfg.lm_cfg.GetLmHeadOutputSize();
            const auto& split_dim           = m_Cfg.lm_cfg.lm_head_split_dim;
            for (const auto& num_tokens : widths)
            {
                // Target prefill reuses the single-token-group final post model
                // (n16 for EAGLE3). Only drafts need group-width final-post outputs.
                if (!is_draft
                    && num_tokens != m_Cfg.lm_cfg.GetSingleNumTokens())
                {
                    continue;
                }
                if (!m_LmHeadReturnsLogits)
                {
                    DefineBuffer(
                        fmt::format("n{}_buffer4", num_tokens),
                        { num_tokens, 1 },
                        "int32");
                }
                else if (m_Cfg.lm_cfg.lm_head_num_splits == 1)
                {
                    const uint16_t output_rows = is_draft && m_Cfg.lm_cfg.IsDflash() ? num_tokens - 1 : num_tokens;
                    DefineBuffer(
                        fmt::format("n{}_buffer4", num_tokens),
                        { output_rows, lm_head_output_size });
                }
                else
                {
                    uint32_t i = 0;
                    for (uint32_t split_begin = 0; split_begin < lm_head_output_size; split_begin += split_dim, ++i)
                    {
                        uint32_t       split_size  = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                        const uint16_t output_rows = is_draft && m_Cfg.lm_cfg.IsDflash() ? num_tokens - 1 : num_tokens;
                        DefineBuffer(
                            fmt::format("n{}_lm_split{}", num_tokens, i),
                            { output_rows, split_size });
                    }
                }
            }
        }
    }


    void LanguageModel::InitAttentionBindings()
    {
        auto& layers = m_Workspace->AttentionBindingBuffers;
        layers.reserve(m_Cfg.lm_cfg.num_hidden_layers);
        for (uint8_t layer = 0; layer < m_Cfg.lm_cfg.num_hidden_layers; ++layer)
        {
            layers.push_back(CacheLayerBuffers::MakeForLayer(m_Cfg, layer, [&](const std::string& name) {
                return &GetBuffer(name);
            }));
        }
        for (auto& layer : layers)
        {
            for (auto** buffer : { &layer.Key, &layer.Value, &layer.KeyScale, &layer.ValueScale })
            {
                if (*buffer)
                {
                    m_Workspace->CacheBindings.at((*buffer)->GetName()).push_back(buffer);
                }
            }
        }
    }

} // namespace simaai::llima
