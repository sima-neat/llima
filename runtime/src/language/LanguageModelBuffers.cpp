#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <limits>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/RopeUtils.hpp"


namespace simaai::llima
{
    namespace
    {
        constexpr size_t PerLayerEmbeddingMaxShardSize = 1024ULL * 1024 * 1024;
    }


    void LanguageWorkspace::publish_buffer_bytes()
    {
        size_t bytes = 0;
        for (const auto& [name, buffer] : buffers) { bytes += buffer.get_allocation_size(); }
        buffer_bytes.store(bytes, std::memory_order_relaxed);
    }

    void LanguageModel::define_buffer(const std::string& name,
                                      const std::vector<size_t>& shape,
                                      const std::string& dtype,
                                      bool align_last_dim)
    {
        workspace_->buffers.erase(name);
        workspace_->buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }

    void LanguageModel::define_resource_buffer(const std::string& name,
                                               const std::vector<size_t>& shape,
                                               const std::string& dtype,
                                               bool align_last_dim)
    {
        assets_->buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }

    void LanguageModel::define_cache_buffer(const std::string& name,
                                            const std::vector<size_t>& shape,
                                            const std::string& dtype)
    {
        if (!cache_layout_->buffers.try_emplace(name, CacheLayout::BufferSpec { shape, dtype }).second) { return; }
        const auto bytes = MlaBuffer(name, shape, dtype, true).get_allocation_size();
        if (bytes > std::numeric_limits<size_t>::max() - cache_layout_->bytes_per_slot)
        {
            throw std::overflow_error("KV cache slot allocation size overflows size_t");
        }
        cache_layout_->bytes_per_slot += bytes;
        workspace_->cache_bindings.try_emplace(name);
    }

    MlaBuffer& LanguageModel::get_buffer(const std::string& name)
    {
        if (auto it = workspace_->buffers.find(name); it != workspace_->buffers.end()) { return it->second; }
        if (auto it = active_cache_->buffers.find(name); it != active_cache_->buffers.end()) { return it->second; }
        return assets_->buffers.at(name);
    }

    bool LanguageModel::has_buffer(const std::string& name) const
    {
        return workspace_->buffers.contains(name) || active_cache_->buffers.contains(name)
               || assets_->buffers.contains(name);
    }

    void LanguageModel::define_buffer_freq_table(const std::string& name, LayerType layer_type)
    {
        // Only sliding layers bind "local", so one width per prefix is enough.
        const uint32_t width = rope_table_width(cfg_, layer_type);
        define_buffer(fmt::format("{}_freq_real", name), { cfg_.pipeline_cfg.max_num_tokens, width });
        define_buffer(fmt::format("{}_freq_imag", name), { cfg_.pipeline_cfg.max_num_tokens, width });
    }


    void LanguageModel::define_buffers()
    {
        define_embedding_and_position_buffers();
        define_sequence_buffers();
        define_workspace_buffers();
    }

    void LanguageModel::define_embedding_and_position_buffers()
    {
        // Embedding table. Drafts use the target's embeddings, so skip.
        const bool is_draft = cfg_.lm_cfg.is_speculative_draft();
        if (!is_draft)
        {
            if (!assets_->offloaded_embeddings)
            {
                define_resource_buffer("embeddings", { cfg_.lm_cfg.token_cfg.vocab_size, cfg_.lm_cfg.hidden_size },
                                       (cfg_.pipeline_cfg.quantize_embeddings) ? "int8" : "bfloat16");
            }
            if (assets_->offloaded_embeddings)
            {
                define_buffer("offload_decode_embeds", { 1, cfg_.lm_cfg.hidden_size },
                              cfg_.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
                if (cfg_.pipeline_cfg.quantize_embeddings) { define_buffer("offload_decode_scales", { 1, 1 }); }
            }
            if (cfg_.pipeline_cfg.quantize_embeddings)
            {
                define_resource_buffer("embedding_scales", { cfg_.lm_cfg.token_cfg.vocab_size, 1 });
            }
        }
        if (cfg_.lm_cfg.is_spec_decode() && cfg_.pipeline_cfg.quantize_embeddings)
        {
            const uint16_t single_num_tokens = cfg_.lm_cfg.get_single_num_tokens();
            define_buffer(fmt::format("speculative_input_embeds_n{}", single_num_tokens),
                          { single_num_tokens, cfg_.lm_cfg.hidden_size }, "int8");
            define_buffer(fmt::format("speculative_input_embedding_scales_n{}", single_num_tokens),
                          { single_num_tokens, 1 });
            const uint16_t group_num_tokens = cfg_.pipeline_cfg.input_token_group_size;
            if (is_draft && use_group_token_models_ && group_num_tokens != single_num_tokens)
            {
                define_buffer(fmt::format("speculative_input_embeds_n{}", group_num_tokens),
                              { group_num_tokens, cfg_.lm_cfg.hidden_size }, "int8");
                define_buffer(fmt::format("speculative_input_embedding_scales_n{}", group_num_tokens),
                              { group_num_tokens, 1 });
            }
        }

        // Frequency tables.
        define_buffer_freq_table("global", LayerType::FullAttention);
        if (cfg_.lm_cfg.attn_cfg.swa_enable) { define_buffer_freq_table("local", LayerType::SlidingAttention); }

        if (has_linear_attention_layers())
        {
            define_buffer(
                "linear_valid_mask",
                { std::max(cfg_.pipeline_cfg.input_token_group_size, cfg_.lm_cfg.get_single_num_tokens()), 1 },
                "bfloat16", true);
        }
    }

    void LanguageModel::define_sequence_buffers()
    {
        std::vector<size_t> cache_shape;
        const uint16_t conv_working_len = cfg_.pipeline_cfg.input_token_group_size + cfg_.lm_cfg.conv_L_cache - 2;
        std::vector<size_t> conv_cache_shape { conv_working_len, cfg_.lm_cfg.hidden_size };
        for (uint8_t i = 0; i < cfg_.lm_cfg.num_hidden_layers; ++i)
        {
            if (cfg_.lm_cfg.layer_types[i] == LayerType::Conv)
            {
                define_cache_buffer(fmt::format("conv_cache_history_l{}", i), conv_cache_shape);
            }
            else if (cfg_.lm_cfg.layer_types[i] == LayerType::LinearAttention)
            {
                const auto& linear_cfg = get_linear_attn_cfg();
                const uint16_t linear_conv_working_len =
                    static_cast<uint16_t>(cfg_.pipeline_cfg.input_token_group_size + linear_cfg.conv_kernel_dim - 2);
                define_cache_buffer(fmt::format("linear_conv_cache_history_l{}", i),
                                    { linear_conv_working_len, linear_cfg.get_conv_dim() });
                define_cache_buffer(fmt::format("linear_delta_state_history_l{}", i),
                                    { 1, linear_cfg.get_recurrent_state_size() });
                // Ping-pong state avoids MLA read-after-write corruption during grouped prefill.
                define_cache_buffer(fmt::format("linear_delta_state_history_alt_l{}", i),
                                    { 1, linear_cfg.get_recurrent_state_size() });
                if (cfg_.lm_cfg.is_dflash_target())
                {
                    const uint16_t block_size = cfg_.lm_cfg.get_single_num_tokens();
                    define_buffer(fmt::format("linear_conv_prefix_states_l{}", i),
                                  { block_size + linear_cfg.conv_kernel_dim - 2, linear_cfg.get_conv_dim() });
                    define_buffer(fmt::format("linear_delta_resolver_output_l{}", i),
                                  { 1, linear_cfg.get_recurrent_state_size() });
                    define_buffer(fmt::format("linear_delta_resolver_key_l{}", i),
                                  { linear_cfg.num_value_heads, block_size, linear_cfg.key_head_dim });
                    define_buffer(fmt::format("linear_delta_resolver_value_l{}", i),
                                  { linear_cfg.num_value_heads, block_size, linear_cfg.value_head_dim });
                    define_buffer(fmt::format("linear_delta_resolver_decay_mask_l{}", i),
                                  { linear_cfg.num_value_heads, block_size, block_size });
                }
            }
            else
            {
                if (cfg_.pipeline_cfg.use_strided_kv_cache)
                {
                    cache_shape = { cfg_.lm_cfg.attn_cfg.num_key_value_heads, cfg_.pipeline_cfg.max_num_tokens,
                                    cfg_.lm_cfg.attn_cfg.get_head_dim(cfg_.lm_cfg.layer_types[i]) };
                }
                else
                {
                    cache_shape = { cfg_.pipeline_cfg.max_num_tokens,
                                    cfg_.lm_cfg.attn_cfg.get_kv_size(cfg_.lm_cfg.layer_types[i]) };
                }
                if (!cfg_.lm_cfg.is_kv_shared_layer(i))
                {
                    std::string kv_dtype = cfg_.pipeline_cfg.quantize_kv_cache ? "int8" : "bfloat16";
                    define_cache_buffer(fmt::format("cache_key_l{}", i), cache_shape, kv_dtype);
                    define_cache_buffer(fmt::format("cache_val_l{}", i), cache_shape, kv_dtype);
                    if (cfg_.pipeline_cfg.quantize_kv_cache)
                    {
                        // Keep the logical C=1 scale shape. MLABuffer aligns each BF16 row to
                        // the 16-byte MLA row required by the physical HWC16 layout.
                        std::vector<size_t> scale_shape = { cfg_.lm_cfg.attn_cfg.num_key_value_heads,
                                                            cfg_.pipeline_cfg.max_num_tokens, 1 };
                        define_cache_buffer(fmt::format("cache_key_scale_l{}", i), scale_shape);
                        define_cache_buffer(fmt::format("cache_val_scale_l{}", i), scale_shape);
                    }
                }
            }
        }
    }

    void LanguageModel::define_workspace_buffers()
    {
        const bool is_eagle3_draft     = cfg_.lm_cfg.is_eagle3_draft();
        const bool is_gemma4_mtp_draft = cfg_.lm_cfg.is_gemma4_mtp_draft();
        // gpt_oss attention sinks: per-head logit for the (shared) cache model, one buffer per
        // layer broadcast across tokens; the cache model slices num_tokens rows.
        if (cfg_.lm_cfg.uses_attention_sinks())
        {
            uint16_t max_sink_tokens = cfg_.lm_cfg.get_single_num_tokens();
            if (use_group_token_models_)
            {
                max_sink_tokens = std::max(max_sink_tokens, cfg_.pipeline_cfg.input_token_group_size);
            }
            for (uint8_t i = 0; i < cfg_.lm_cfg.num_hidden_layers; ++i)
            {
                define_resource_buffer(fmt::format("sinks_l{}", i),
                                       { max_sink_tokens, cfg_.lm_cfg.attn_cfg.num_attention_heads });
            }
        }

        // Deepstack features for qwen3.
        if (cfg_.vm_cfg.has_value())
        {
            for (size_t i = 0; i < cfg_.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
            {
                define_buffer(fmt::format("deepstack_feature_l{}_active_cache", i),
                              { cfg_.pipeline_cfg.max_num_tokens, cfg_.lm_cfg.hidden_size });
            }
        }

        // The compiled widths need workspace buffers.
        const std::vector<uint16_t> num_tokens_vec = get_compiled_widths();
        // Allocate masks for decode, speculative verification, and grouped prefill.
        const uint16_t max_future_token_mask_size = get_max_future_token_mask_size();
        if (max_future_token_mask_size > 1)
        {
            if (cfg_.lm_cfg.is_spec_decode())
            {
                define_buffer("future_token_mask",
                              { cfg_.lm_cfg.get_single_num_tokens(), cfg_.pipeline_cfg.max_num_tokens });
            }
            else
            {
                uint32_t full_token_mask_size =
                    round_up_to_row(cfg_.pipeline_cfg.max_num_tokens + max_future_token_mask_size - 1);
                define_buffer("future_token_mask", { full_token_mask_size });
            }
        }
        if (cfg_.lm_cfg.is_spec_decode() && cfg_.lm_cfg.speculative_decoding_cfg->is_gemma4_mtp()
            && cfg_.lm_cfg.attn_cfg.swa_enable)
        {
            // Full and sliding attention can use different compiled mask strides.
            // They need separate storage because the entire transformer is queued.
            define_buffer("gemma4_mtp_sliding_future_token_mask",
                          { cfg_.lm_cfg.get_single_num_tokens(), cfg_.pipeline_cfg.max_num_tokens });
        }
        const uint16_t group_size = cfg_.pipeline_cfg.input_token_group_size;
        if (use_group_token_models_
            && get_cache_mask_size(LayerType::FullAttention, cfg_.pipeline_cfg.max_num_tokens, true) > group_size)
        {
            define_buffer("group_future_token_mask",
                          { static_cast<size_t>(group_size) * cfg_.pipeline_cfg.max_num_tokens }, "bfloat16", false);
        }
        if (use_group_token_models_ && cfg_.lm_cfg.attn_cfg.swa_enable
            && get_cache_mask_size(LayerType::SlidingAttention, cfg_.pipeline_cfg.max_num_tokens, true) > group_size)
        {
            define_buffer("group_sliding_future_token_mask",
                          { static_cast<size_t>(group_size) * cfg_.pipeline_cfg.max_num_tokens }, "bfloat16", false);
        }

        // Allocate intermediate tensors for each compiled width.
        for (const auto& num_tokens : num_tokens_vec)
        {
            // Pre input (for layer_idx > 0), post input and post output.
            define_buffer(fmt::format("n{}_buffer1", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
            if (cfg_.lm_cfg.is_dflash_target())
            {
                const auto capture_count = cfg_.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
                for (size_t index = 0; index < capture_count; ++index)
                {
                    define_buffer(fmt::format("dflash_target_hidden_n{}_{}", num_tokens, index),
                                  { num_tokens, cfg_.lm_cfg.hidden_size });
                }
            }

            // Pre output and cache input.
            define_buffer(fmt::format("n{}_buffer2", num_tokens),
                          { cfg_.lm_cfg.attn_cfg.num_attention_heads, num_tokens, cfg_.lm_cfg.attn_cfg.head_dim });

            // Cache output and post input.
            define_buffer(fmt::format("n{}_buffer3", num_tokens),
                          { num_tokens, cfg_.lm_cfg.attn_cfg.get_q_size(LayerType::FullAttention) });

            if (uses_per_layer_inputs())
            {
                // Output of the standalone per-layer model, consumed by each post layer.
                define_buffer(fmt::format("n{}_per_layer_input", num_tokens),
                              { cfg_.lm_cfg.num_hidden_layers * num_tokens, cfg_.lm_cfg.hidden_size_per_layer_input });
            }

            if (cfg_.lm_cfg.is_gemma4_mtp_target())
            {
                define_buffer(fmt::format("n{}_target_hidden_states", num_tokens),
                              { num_tokens, cfg_.lm_cfg.hidden_size });
            }

            // Streamed MoE: router outputs, two ping-pong accumulators, per-slot weights (decode)
            // or the chain's per-expert token weights (prefill).
            if (cfg_.lm_cfg.is_streamed_moe())
            {
                const uint16_t num_experts = cfg_.lm_cfg.moe_cfg.value().num_experts;
                const uint16_t top_k       = cfg_.lm_cfg.moe_cfg.value().num_experts_per_tok;
                const uint32_t hidden      = cfg_.lm_cfg.hidden_size;
                define_buffer(fmt::format("n{}_router_values", num_tokens), { num_tokens, top_k });
                define_buffer(fmt::format("n{}_router_indices", num_tokens), { num_tokens, top_k }, "int32");
                define_buffer(fmt::format("n{}_norm_hidden", num_tokens), { num_tokens, hidden });
                define_buffer(fmt::format("n{}_moe_acc0", num_tokens), { num_tokens, hidden });
                define_buffer(fmt::format("n{}_moe_acc1", num_tokens), { num_tokens, hidden });
                if (num_tokens == 1)
                {
                    for (uint16_t j = 0; j < top_k; ++j) { define_buffer(fmt::format("n1_moe_w{}", j), { 1, 1 }); }
                    if (cfg_.lm_cfg.moe_cfg.value().host_topk)
                    {
                        define_buffer("n1_router_logits", { 1, num_experts });
                        // All slot weights in one buffer: one upload per layer instead of top_k.
                        define_buffer("n1_moe_wslots", { top_k, 1 });
                    }
                    define_buffer("n1_moe_acc_final", { 1, hidden });
                }
                else
                {
                    const auto packed      = get_env_string("SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS", std::string {});
                    const auto packed_rows = packed.empty() ? 0ul : std::stoul(packed);
                    if (packed_rows != 0 && packed_rows != 4 && packed_rows != 8 && packed_rows != 16)
                    {
                        throw std::runtime_error(
                            "Packed expert candidate requires 4, 8, or 16 rows and a matching four-input ELF");
                    }
                    expert_packed_tokens_ = static_cast<uint16_t>(packed_rows);
                    if (expert_packed_tokens_)
                    {
                        const size_t jobs =
                            num_experts + static_cast<size_t>(num_tokens) * top_k / expert_packed_tokens_;
                        define_buffer(fmt::format("n{}_moe_selectors", num_tokens),
                                      { jobs * expert_packed_tokens_, num_tokens });
                    }
                    define_buffer(fmt::format("n{}_moe_chain_weights", num_tokens),
                                  { static_cast<uint32_t>(num_experts) * num_tokens, 1 });
                }
            }
            else if (cfg_.lm_cfg.is_moe())
            {
                const uint16_t num_experts = cfg_.lm_cfg.moe_cfg.value().num_experts;
                const uint16_t top_k       = cfg_.lm_cfg.moe_cfg.value().num_experts_per_tok;
                // Router outputs: top-k weights + selected indices (int32 from the MLA), residual
                // h, and norm(h) (computed once by the router; every expert consumes it).
                define_buffer(fmt::format("n{}_router_values", num_tokens), { num_tokens, top_k });
                define_buffer(fmt::format("n{}_router_indices", num_tokens), { num_tokens, top_k }, "int32");
                define_buffer(fmt::format("n{}_residual", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
                define_buffer(fmt::format("n{}_norm_hidden", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
                // Dense per-expert routing weights (host scatters the k values here).
                define_buffer(fmt::format("n{}_router_weights", num_tokens), { num_tokens, num_experts });
                // Decode routes selected experts into top-k slots; prefill combines all experts.
                const uint16_t num_outputs = num_tokens == 1 ? top_k : num_experts;
                for (uint16_t e = 0; e < num_outputs; ++e)
                {
                    define_buffer(fmt::format("n{}_expert{}", num_tokens, e), { num_tokens, cfg_.lm_cfg.hidden_size });
                }
            }

            // Qwen3.5: transient gate buffer, written by Pre and consumed by Post within the same layer.
            if (cfg_.lm_cfg.attn_cfg.attn_output_gate)
            {
                define_buffer(fmt::format("n{}_buffer_gate", num_tokens),
                              { num_tokens, cfg_.lm_cfg.attn_cfg.get_q_size(LayerType::FullAttention) });
            }

            // EAGLE3 draft-only buffers: second pre input, hidden-state output, FC fusion.
            if (is_eagle3_draft)
            {
                define_buffer(fmt::format("n{}_buffer1a", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
                define_buffer(fmt::format("n{}_buffer5", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
                define_buffer(fmt::format("fc_n{}_input", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size * 3 });
            }
            else if (is_gemma4_mtp_draft)
            {
                define_buffer(fmt::format("gemma4_mtp_input_n{}", num_tokens),
                              { num_tokens, 2 * cfg_.lm_cfg.speculative_decoding_cfg->backbone_hidden_size });
                define_buffer(fmt::format("n{}_buffer5", num_tokens),
                              { num_tokens, cfg_.lm_cfg.speculative_decoding_cfg->backbone_hidden_size });
                if (cfg_.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings)
                {
                    define_buffer(fmt::format("n{}_gemma4_mtp_centroid_logits", num_tokens),
                                  { num_tokens, cfg_.lm_cfg.speculative_decoding_cfg->num_centroids });
                }
            }
            if (is_eagle3_draft || cfg_.lm_cfg.is_dflash_draft())
            {
                define_buffer(fmt::format("fc_n{}_output", num_tokens), { num_tokens, cfg_.lm_cfg.hidden_size });
            }
        }

        // Set up per-layer embedding tables and staging buffers.
        if (uses_per_layer_inputs())
        {
            const std::string dtype = cfg_.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16";
            // Vocabulary sharding keeps every token's complete L*H row contiguous.
            const size_t out_dim =
                static_cast<size_t>(cfg_.lm_cfg.num_hidden_layers) * cfg_.lm_cfg.hidden_size_per_layer_input;
            const size_t elem_size = cfg_.pipeline_cfg.quantize_embeddings ? sizeof(int8_t) : sizeof(Eigen::bfloat16);
            if (!assets_->ready)
            {
                assets_->per_layer_embedding_rows_per_shard =
                    std::max<size_t>(1, PerLayerEmbeddingMaxShardSize / (out_dim * elem_size));
            }
            const size_t vocab_size = cfg_.lm_cfg.token_cfg.vocab_size;
            const size_t num_shards = (vocab_size + assets_->per_layer_embedding_rows_per_shard - 1)
                                      / assets_->per_layer_embedding_rows_per_shard;
            if (!assets_->ready)
            {
                assets_->per_layer_embedding_shards.clear();
                assets_->per_layer_embedding_shards.reserve(num_shards);
            }
            if (cfg_.pipeline_cfg.quantize_embeddings)
            {
                define_resource_buffer("per_layer_embedding_scales", { vocab_size, 1 });
            }
            for (size_t shard_idx = 0; !assets_->offloaded_embeddings && shard_idx < num_shards; ++shard_idx)
            {
                const size_t row_begin = shard_idx * assets_->per_layer_embedding_rows_per_shard;
                const size_t num_rows  = std::min(assets_->per_layer_embedding_rows_per_shard, vocab_size - row_begin);
                const auto name        = fmt::format("per_layer_embeddings_s{}", shard_idx);
                define_resource_buffer(name, { num_rows, out_dim }, dtype);
                if (!assets_->ready) { assets_->per_layer_embedding_shards.emplace_back(&assets_->buffers.at(name)); }
            }
            // MTP target verification consumes a native speculative-width projection.
            for (const auto num_tokens : get_per_layer_widths())
            {
                define_buffer(fmt::format("per_layer_emb_staging_n{}", num_tokens), { num_tokens, out_dim }, dtype);
                if (cfg_.pipeline_cfg.quantize_embeddings)
                {
                    define_buffer(fmt::format("per_layer_emb_staging_scale_n{}", num_tokens), { num_tokens, 1 });
                }
            }
        }

        define_output_buffers(num_tokens_vec);

        workspace_->rope.global_real = &workspace_->buffers.at("global_freq_real");
        workspace_->rope.global_imag = &workspace_->buffers.at("global_freq_imag");
        if (cfg_.lm_cfg.attn_cfg.swa_enable)
        {
            workspace_->rope.local_real = &workspace_->buffers.at("local_freq_real");
            workspace_->rope.local_imag = &workspace_->buffers.at("local_freq_imag");
        }
    }

    void LanguageModel::define_output_buffers(std::span<const uint16_t> widths)
    {
        const bool is_draft = cfg_.lm_cfg.is_speculative_draft();
        if (!cfg_.lm_cfg.is_spec_decode())
        {
            if (!lm_head_returns_logits_) { define_buffer("n1_buffer4", { 1 }, "int32"); }
            else { define_buffer("n1_buffer4", { cfg_.lm_cfg.token_cfg.vocab_size }); }
        }
        else
        {
            const auto lm_head_output_size = cfg_.lm_cfg.get_lm_head_output_size();
            const auto& split_dim          = cfg_.lm_cfg.lm_head_split_dim;
            for (const auto& num_tokens : widths)
            {
                // Target prefill reuses the single-token-group final post model
                // (n16 for EAGLE3). Only drafts need group-width final-post outputs.
                if (!is_draft && num_tokens != cfg_.lm_cfg.get_single_num_tokens()) { continue; }
                if (!lm_head_returns_logits_)
                {
                    define_buffer(fmt::format("n{}_buffer4", num_tokens), { num_tokens, 1 }, "int32");
                }
                else if (cfg_.lm_cfg.lm_head_num_splits == 1)
                {
                    const uint16_t output_rows = cfg_.lm_cfg.is_dflash_draft() ? num_tokens - 1 : num_tokens;
                    define_buffer(fmt::format("n{}_buffer4", num_tokens), { output_rows, lm_head_output_size });
                }
                else
                {
                    uint32_t i = 0;
                    for (uint32_t split_begin = 0; split_begin < lm_head_output_size; split_begin += split_dim, ++i)
                    {
                        uint32_t split_size = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                        const uint16_t output_rows = cfg_.lm_cfg.is_dflash_draft() ? num_tokens - 1 : num_tokens;
                        define_buffer(fmt::format("n{}_lm_split{}", num_tokens, i), { output_rows, split_size });
                    }
                }
            }
        }
    }


    void LanguageModel::init_attention_bindings()
    {
        auto& layers = workspace_->attention_binding_buffers;
        layers.reserve(cfg_.lm_cfg.num_hidden_layers);
        for (uint8_t layer = 0; layer < cfg_.lm_cfg.num_hidden_layers; ++layer)
        {
            layers.push_back(CacheLayerBuffers::make_for_layer(
                cfg_, layer, [&](const std::string& name) { return &get_buffer(name); }));
        }
        for (auto& layer : layers)
        {
            for (auto** buffer : { &layer.key, &layer.value, &layer.key_scale, &layer.value_scale })
            {
                if (*buffer) { workspace_->cache_bindings.at((*buffer)->get_name()).push_back(buffer); }
            }
        }
    }

} // namespace simaai::llima
