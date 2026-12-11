#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <limits>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LinearLayerPorts.hpp"
#include "language/RopeUtils.hpp"


namespace simaai::llima
{

    namespace
    {
        // Package directory holding the compiled stage programs.
        constexpr const char* ElfFilesDir = "elf_files/";
    } // namespace


    template <class T_Key>
    void LanguageModel::define_model(std::map<T_Key, MlaModelWithBuffer>& models,
                                     const T_Key& key,
                                     const std::filesystem::path& model_path,
                                     const std::vector<MlaBufferSlice>& ifms,
                                     const std::vector<MlaBufferSlice>& ofms)
    {
        const auto [model, inserted] = models.emplace(key, MlaModelWithBuffer(model_path, ifms, ofms));
        if (inserted) { model->second.record_cache_bindings(workspace_->cache_bindings); }
    }


    void LanguageModel::define_attn_models_iter(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx)
    {
        const LayerProgramKey pre_post_key { num_tokens, layer_idx };
        const auto cache_key       = get_cache_model_key(num_tokens, token_idx, layer_idx);
        const bool define_pre      = !workspace_->stages.pre.contains(pre_post_key);
        const bool define_cache    = !workspace_->stages.cache.contains(cache_key);
        const auto& post_model_map = cfg_.lm_cfg.is_moe() ? workspace_->stages.router : workspace_->stages.post;
        const bool define_post     = !post_model_map.contains(pre_post_key);
        if (!define_pre && !define_cache && !define_post) { return; }

        const auto pre = define_attention_pre(pre_post_key, token_idx, define_pre);
        if (is_prefix_kv_only_layer(layer_idx)) { return; }
        const auto layer_type = cfg_.lm_cfg.layer_types[layer_idx];
        const MlaBufferSlice cache_output { &get_buffer(fmt::format("n{}_buffer3", num_tokens)),
                                            { 0, 0 },
                                            { num_tokens, cfg_.lm_cfg.attn_cfg.get_q_size(layer_type) } };
        if (define_cache) { define_attention_cache(cache_key, layer_idx, token_idx, pre.query, cache_output); }
        if (define_post)
        {
            define_attention_post(pre_post_key, token_idx, pre.residual, cache_output, pre.uses_scales);
        }
    }

    LanguageModel::AttentionPreOutput
    LanguageModel::define_attention_pre(LayerProgramKey key, uint16_t token_idx, bool define_pre)
    {
        const auto [num_tokens, layer_idx] = key;
        const auto& layer_type             = cfg_.lm_cfg.layer_types[layer_idx];

        // Pre model.
        std::vector<uint32_t> pre_kv_cache_shape;
        std::vector<uint32_t> pre_kv_cache_offset;
        if (cfg_.pipeline_cfg.use_strided_kv_cache)
        {
            pre_kv_cache_offset = { 0, token_idx, 0 };
            pre_kv_cache_shape  = { cfg_.lm_cfg.attn_cfg.num_key_value_heads, cfg_.pipeline_cfg.max_num_tokens,
                                    cfg_.lm_cfg.attn_cfg.get_head_dim(layer_type) };
        }
        else
        {
            pre_kv_cache_offset = { token_idx, 0 };
            pre_kv_cache_shape  = { num_tokens, cfg_.lm_cfg.attn_cfg.get_kv_size(layer_type) };
        }

        // Draft pre takes an extra IFM (buffer1a) for the FC fusion output / target hidden state.
        const bool is_eagle3_draft          = cfg_.lm_cfg.is_eagle3_draft();
        const bool pre_uses_embedding_scale = uses_pre_embedding_scale(layer_idx);

        std::vector<MlaBufferSlice> pre_ifms;
        std::vector<MlaBufferSlice> pre_ofms;
        if (layer_idx)
        {
            pre_ifms.emplace_back(&get_buffer(fmt::format("n{}_buffer1", num_tokens)));
            if (is_eagle3_draft) { pre_ifms.emplace_back(&get_buffer(fmt::format("n{}_buffer1a", num_tokens))); }
        }
        else
        {
            pre_ifms.emplace_back();
            if (pre_uses_embedding_scale)
            {
                pre_ifms.emplace_back(MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
            }
            if (is_eagle3_draft) { pre_ifms.emplace_back(); }
        }
        for (MlaBuffer* table : { &workspace_->rope.get_real(layer_type), &workspace_->rope.get_imag(layer_type) })
        {
            pre_ifms.emplace_back(MlaBufferSlice { table,
                                                   { token_idx, 0 },
                                                   { num_tokens, static_cast<uint32_t>(table->get_shape().back()) } });
        }
        pre_ofms.emplace_back(MlaBufferSlice {
            &get_buffer(fmt::format("n{}_buffer2", num_tokens)),
            { 0, 0, 0 },
            { cfg_.lm_cfg.attn_cfg.num_attention_heads, num_tokens, cfg_.lm_cfg.attn_cfg.get_head_dim(layer_type) } });
        if (!cfg_.lm_cfg.is_kv_shared_layer(layer_idx))
        {
            pre_ofms.emplace_back(

                &get_buffer(fmt::format("cache_key_l{}", layer_idx)), pre_kv_cache_offset, pre_kv_cache_shape

            );
            if (cfg_.pipeline_cfg.quantize_kv_cache)
            {
                pre_ofms.emplace_back(
                    MlaBufferSlice(&get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)), { 0, token_idx, 0 },
                                   { cfg_.lm_cfg.attn_cfg.num_key_value_heads, cfg_.pipeline_cfg.max_num_tokens, 1 }));
            }
            pre_ofms.emplace_back(

                &get_buffer(fmt::format("cache_val_l{}", layer_idx)), pre_kv_cache_offset, pre_kv_cache_shape

            );
            if (cfg_.pipeline_cfg.quantize_kv_cache)
            {
                pre_ofms.emplace_back(
                    MlaBufferSlice(&get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)), { 0, token_idx, 0 },
                                   { cfg_.lm_cfg.attn_cfg.num_key_value_heads, cfg_.pipeline_cfg.max_num_tokens, 1 }));
            }
        }
        if (cfg_.lm_cfg.attn_cfg.attn_output_gate)
        {
            pre_ofms.emplace_back(&get_buffer(fmt::format("n{}_buffer_gate", num_tokens)));
        }
        if (define_pre)
        {
            define_model(workspace_->stages.pre, key,
                         reserve_elf(fmt::format("n{}_pre_layer{}", num_tokens, layer_idx)), pre_ifms, pre_ofms);
        }
        const size_t residual_idx = is_eagle3_draft ? 1 + pre_uses_embedding_scale : 0;
        return { pre_ofms.front(), pre_ifms[residual_idx], pre_uses_embedding_scale && !is_eagle3_draft };
    }

    void LanguageModel::define_attention_cache(CacheProgramKey key,
                                               uint8_t layer_idx,
                                               uint16_t token_idx,
                                               const MlaBufferSlice& query,
                                               const MlaBufferSlice& output)
    {
        const auto num_tokens                = key.width;
        const auto layer_type                = cfg_.lm_cfg.layer_types[layer_idx];
        const uint16_t cache_token_idx_begin = get_cache_token_idx_begin(num_tokens, token_idx, layer_type);
        const bool single                    = num_tokens == cfg_.lm_cfg.get_single_num_tokens();
        const bool sliding                   = key.sliding;
        const LayerType cache_type           = sliding ? LayerType::SlidingAttention : LayerType::FullAttention;
        const uint16_t effective_length      = token_idx + num_tokens - cache_token_idx_begin;
        const auto mask_size                 = get_cache_mask_size(cache_type, effective_length, !single);
        const auto& ports =
            workspace_->stages.cache_ports_by_key.try_emplace(key, cfg_, num_tokens, mask_size).first->second;
        const uint16_t aligned_idx = key.aligned_position;
        const CacheWindow window { cache_token_idx_begin, ports.get_context_width(aligned_idx, num_tokens),
                                   effective_length, num_tokens };
        std::vector<MlaBufferSlice> inputs(ports.count);
        // The cache consumes the query slice produced by the pre stage.
        inputs[CachePorts::Query] = query;
        auto bind = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions shape) {
            if (buffer) { inputs[port] = MlaBufferSlice { buffer, begin, shape }; }
        };
        ports.bind_layer(workspace_->attention_binding_buffers.at(layer_idx), cfg_, layer_type, window, bind);
        if (ports.mask && cfg_.prefix)
        {
            // The whole [width, width] prefix mask, with its padded rows.
            inputs[*ports.mask] = MlaBufferSlice { &get_buffer("prefix_attention_mask") };
        }
        else if (ports.mask)
        {
            const char* name = "future_token_mask";
            if (ports.mask_kind == CacheMaskLayout::Group)
            {
                name = sliding ? "group_sliding_future_token_mask" : "group_future_token_mask";
            }
            ports.bind_mask(&get_buffer(name), window, cfg_.pipeline_cfg.max_num_tokens, false, bind);
        }
        define_model(workspace_->stages.cache, key, reserve_cache_elf(num_tokens, aligned_idx, sliding), inputs,
                     { output });
    }

    void LanguageModel::define_attention_post(LayerProgramKey key,
                                              uint16_t token_idx,
                                              const MlaBufferSlice& residual,
                                              const MlaBufferSlice& cache_output,
                                              bool post_uses_embedding_scale)
    {
        const auto [num_tokens, layer_idx] = key;
        const auto layer_type              = cfg_.lm_cfg.layer_types[layer_idx];
        const auto single_num_tokens       = cfg_.lm_cfg.get_single_num_tokens();
        const bool is_draft                = cfg_.lm_cfg.is_speculative_draft();
        const bool is_eagle3_draft         = cfg_.lm_cfg.is_eagle3_draft();
        const bool is_gemma4_mtp_draft     = cfg_.lm_cfg.is_gemma4_mtp_draft();

        // Draft post consumes the BF16 FC-fused hidden state. Target post consumes the same
        // embedding input as pre and therefore also needs its per-row scale.
        std::vector<MlaBufferSlice> post_ifms { residual };
        if (post_uses_embedding_scale)
        {
            post_ifms.emplace_back(MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
        }
        const size_t post_self_attn_idx = post_ifms.size();
        post_ifms.emplace_back(cache_output);
        const bool is_group_model = (use_group_token_models_ && num_tokens == cfg_.pipeline_cfg.input_token_group_size);
        const bool use_single_post_for_target_group =
            (cfg_.lm_cfg.is_spec_decode() && !is_draft && is_group_model && num_tokens != single_num_tokens
             && layer_idx == cfg_.lm_cfg.num_hidden_layers - 1);
        if (use_single_post_for_target_group)
        {
            post_ifms[0] =
                MlaBufferSlice { post_ifms[0].get_buf_ptr(), { 0, 0 }, { single_num_tokens, cfg_.lm_cfg.hidden_size } };
            post_ifms[post_self_attn_idx] =
                MlaBufferSlice { post_ifms[post_self_attn_idx].get_buf_ptr(),
                                 { 0, 0 },
                                 { single_num_tokens, cfg_.lm_cfg.attn_cfg.get_q_size(layer_type) } };
        }
        // Append optional inputs in ELF port order.
        if (uses_per_layer_inputs())
        {
            post_ifms.emplace_back(

                &get_buffer(fmt::format("n{}_per_layer_input", num_tokens)),
                std::vector<uint32_t> { static_cast<uint32_t>(layer_idx) * num_tokens, 0 },
                std::vector<uint32_t> { use_single_post_for_target_group ? single_num_tokens : num_tokens,
                                        cfg_.lm_cfg.hidden_size_per_layer_input }

            );
        }
        if (cfg_.lm_cfg.attn_cfg.attn_output_gate)
        {
            post_ifms.emplace_back(&get_buffer(fmt::format("n{}_buffer_gate", num_tokens)));
        }
        if (cfg_.vm_cfg.has_value() && layer_idx < cfg_.vm_cfg.value().deepstack_visual_indexes.size()
            && num_tokens > 1)
        {
            const auto buf_name = fmt::format("deepstack_feature_l{}_active_cache", layer_idx);
            post_ifms.emplace_back(
                MlaBufferSlice { &get_buffer(buf_name),
                                 { token_idx, 0 },
                                 { use_single_post_for_target_group ? single_num_tokens : num_tokens,
                                   static_cast<uint32_t>(get_buffer(buf_name).get_shape().back()) } });
        }
        // Bind the residual output or the final layer's prediction outputs.
        std::vector<MlaBufferSlice> post_ofms;
        std::string post_elf_path;
        if (layer_idx < cfg_.lm_cfg.num_hidden_layers - 1 || cfg_.prefix)
        {
            // A prefix keeps its last hidden state (before the final norm) in prefix_hidden.
            const bool prefix_output = layer_idx == cfg_.lm_cfg.num_hidden_layers - 1;
            post_ofms.emplace_back(
                &get_buffer(prefix_output ? std::string("prefix_hidden") : fmt::format("n{}_buffer1", num_tokens)));
            post_elf_path = reserve_elf(fmt::format("n{}_post_layer{}", num_tokens, layer_idx));
        }
        else
        {
            // Speculative target prefill can reuse the narrower verification post
            // because only the final valid prompt row needs a prediction.
            const uint16_t post_num_tokens =
                use_single_post_for_target_group ? single_num_tokens : (cfg_.lm_cfg.is_spec_decode() ? num_tokens : 1);
            post_elf_path = reserve_elf(fmt::format("n{}_post_layer{}", post_num_tokens, layer_idx));

            if (cfg_.lm_cfg.lm_head_num_splits == 1)
            {
                const std::string buf_name = cfg_.lm_cfg.is_spec_decode() ?
                                                 fmt::format("n{}_buffer4", post_num_tokens) :
                                                 std::string("n1_buffer4");
                post_ofms.emplace_back(&get_buffer(buf_name));
            }
            else
            {
                const auto lm_head_output_size = cfg_.lm_cfg.get_lm_head_output_size();
                const auto& split_dim          = cfg_.lm_cfg.lm_head_split_dim;

                if (cfg_.lm_cfg.is_spec_decode())
                {
                    uint32_t i = 0;
                    for (uint32_t split_begin = 0; split_begin < lm_head_output_size; split_begin += split_dim, ++i)
                    {
                        post_ofms.emplace_back(

                            &get_buffer(fmt::format("n{}_lm_split{}", post_num_tokens, i))

                        );
                    }
                }
                else
                {
                    for (uint32_t split_begin = 0; split_begin < lm_head_output_size; split_begin += split_dim)
                    {
                        auto split_size = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                        post_ofms.emplace_back(
                            MlaBufferSlice { &get_buffer("n1_buffer4"), { split_begin }, { split_size } });
                    }
                }
            }

            if (cfg_.lm_cfg.speculative_decoding_cfg && cfg_.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings)
            {
                post_ofms.emplace_back(

                    &get_buffer(fmt::format("n{}_gemma4_mtp_centroid_logits", post_num_tokens))

                );
            }

            if (cfg_.lm_cfg.is_gemma4_mtp_target())
            {
                post_ofms.emplace_back(

                    &get_buffer(fmt::format("n{}_target_hidden_states", post_num_tokens))

                );
            }

            // Draft post produces an additional output: hidden states for next iteration.
            if (is_eagle3_draft || is_gemma4_mtp_draft)
            {
                post_ofms.emplace_back(&get_buffer(fmt::format("n{}_buffer5", num_tokens)));
            }
        }
        if (cfg_.lm_cfg.is_moe()) { define_moe_post_models(num_tokens, layer_idx, post_ifms, post_ofms); }
        else { define_model(workspace_->stages.post, key, post_elf_path, post_ifms, post_ofms); }
    }


    void LanguageModel::define_moe_post_models(uint16_t num_tokens,
                                               uint8_t layer_idx,
                                               const std::vector<MlaBufferSlice>& post_ifms,
                                               const std::vector<MlaBufferSlice>& post_ofms)
    {
        const auto& moe            = cfg_.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;
        const bool is_last         = (layer_idx == cfg_.lm_cfg.num_hidden_layers - 1);

        // Last layer runs single-token (n1 ELFs/buffers), like the dense post.
        const uint16_t moe_nt = (is_last && !cfg_.lm_cfg.is_spec_decode()) ? 1 : num_tokens;

        // The router consumes the same residual, embedding scales and attention as dense post.
        std::vector<MlaBufferSlice> router_ofms {
            MlaBufferSlice { &get_buffer(fmt::format("n{}_router_values", moe_nt)) },
            MlaBufferSlice { &get_buffer(fmt::format("n{}_router_indices", moe_nt)) },
            MlaBufferSlice { &get_buffer(fmt::format("n{}_residual", moe_nt)) },
            MlaBufferSlice { &get_buffer(fmt::format("n{}_norm_hidden", moe_nt)) },
        };
        const LayerProgramKey model_key { num_tokens, layer_idx };
        define_model(workspace_->stages.router, model_key,
                     reserve_elf(fmt::format("n{}_router_layer{}", moe_nt, layer_idx)), post_ifms, router_ofms);

        // Experts consume norm(h), scaled by their routing-weight column (runtime runs the top-k).
        for (uint16_t e = 0; e < num_experts; ++e)
        {
            std::vector<MlaBufferSlice> expert_ifms {
                MlaBufferSlice { &get_buffer(fmt::format("n{}_norm_hidden", moe_nt)) },
                MlaBufferSlice { &get_buffer(fmt::format("n{}_router_weights", moe_nt)) },
            };
            // Decode always overrides OFM 0 with the selected combine slot when queuing.
            const uint16_t output_slot = moe_nt == 1 ? 0 : e;
            std::vector<MlaBufferSlice> expert_ofms {
                MlaBufferSlice { &get_buffer(fmt::format("n{}_expert{}", moe_nt, output_slot)) },
            };
            ExpertProgramKey expert_key { num_tokens, layer_idx, e };
            define_model(workspace_->stages.experts, expert_key,
                         reserve_elf(fmt::format("n{}_post_layer{}_expert{}", moe_nt, layer_idx, e)), expert_ifms,
                         expert_ofms);
        }

        // Weighted sum of the routing-weighted expert outputs + residual (decode sums the top-k).
        const uint16_t n_combine = (moe_nt == 1) ? top_k : num_experts;
        std::vector<MlaBufferSlice> ws_ifms;
        for (uint16_t e = 0; e < n_combine; ++e)
        {
            ws_ifms.emplace_back(&get_buffer(fmt::format("n{}_expert{}", moe_nt, e)));
        }
        ws_ifms.emplace_back(&get_buffer(fmt::format("n{}_residual", moe_nt)));

        define_model(workspace_->stages.weightedsum, model_key,
                     reserve_elf(fmt::format("n{}_moe_weightedsum_layer{}", moe_nt, layer_idx)), ws_ifms, post_ofms);
    }


    void LanguageModel::define_state_models_iter(uint16_t num_tokens, uint8_t layer_idx)
    {
        if (cfg_.lm_cfg.layer_types[layer_idx] == LayerType::Conv) { define_conv_models_iter(num_tokens, layer_idx); }
        else if (cfg_.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
        {
            define_linear_models_iter(num_tokens, layer_idx);
        }
    }


    void LanguageModel::define_conv_models_iter(uint16_t num_tokens, uint8_t layer_idx)
    {
        LayerProgramKey model_key { num_tokens, layer_idx };
        const uint16_t tail_size  = std::max<uint16_t>(1, cfg_.lm_cfg.conv_L_cache - 1);
        const uint16_t tail_begin = cfg_.pipeline_cfg.input_token_group_size - 1;

        // Conv model.
        std::vector<MlaBufferSlice> conv_ifms;
        std::vector<MlaBufferSlice> conv_ofms;
        if (layer_idx) { conv_ifms.emplace_back(&get_buffer(fmt::format("n{}_buffer1", num_tokens))); }
        else
        {
            conv_ifms.emplace_back();
            if (cfg_.pipeline_cfg.quantize_embeddings)
            {
                conv_ifms.emplace_back(MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
            }
        }
        conv_ifms.emplace_back(MlaBufferSlice { &get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)),
                                                { tail_begin, 0 },
                                                { tail_size, cfg_.lm_cfg.hidden_size } });
        conv_ofms.emplace_back(&get_buffer(fmt::format("n{}_buffer1", num_tokens)));
        conv_ofms.emplace_back(MlaBufferSlice(
            &get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)), { num_tokens > 1 ? 0 : tail_begin, 0 },
            { static_cast<uint32_t>(num_tokens + tail_size - 1), cfg_.lm_cfg.hidden_size }));
        define_model(workspace_->stages.conv, model_key,
                     reserve_elf(fmt::format("n{}_layer{}_conv", num_tokens, layer_idx)), conv_ifms, conv_ofms);

        // Conv final model.
        std::vector<MlaBufferSlice> conv_final_ifms { conv_ofms[0] };
        std::vector<MlaBufferSlice> conv_final_ofms;
        std::string post_elf_path;
        if (layer_idx < cfg_.lm_cfg.num_hidden_layers - 1) { return; }
        else if (cfg_.lm_cfg.lm_head_num_splits == 1) { conv_final_ofms.emplace_back(&get_buffer("n1_buffer4")); }
        else
        {
            const auto& vocab_size = cfg_.lm_cfg.token_cfg.vocab_size;
            const auto& split_dim  = cfg_.lm_cfg.lm_head_split_dim;
            for (uint32_t split_begin = 0; split_begin < vocab_size; split_begin += split_dim)
            {
                auto split_size = std::min(vocab_size, split_begin + split_dim) - split_begin;
                conv_final_ofms.emplace_back(
                    MlaBufferSlice { &get_buffer("n1_buffer4"), { split_begin }, { split_size } });
            }
        }
        define_model(workspace_->stages.conv_final, model_key,
                     reserve_elf(fmt::format("n1_post_layer{}_conv_final", layer_idx)), conv_final_ifms,
                     conv_final_ofms);
    }


    void LanguageModel::define_linear_models_iter(uint16_t num_tokens, uint8_t layer_idx)
    {
        const auto& linear_cfg = get_linear_attn_cfg();
        LayerProgramKey model_key { num_tokens, layer_idx };
        const uint16_t conv_tail_size = static_cast<uint16_t>(linear_cfg.conv_kernel_dim - 1);
        const uint16_t tail_begin     = cfg_.pipeline_cfg.input_token_group_size - 1;
        const bool is_dflash_target_verify =
            (cfg_.lm_cfg.is_dflash_target() && num_tokens == cfg_.lm_cfg.get_single_num_tokens());
        const bool uses_linear_valid_mask = (num_tokens > 1 && !is_dflash_target_verify);

        // A prefix-only model reads a zero state (each prefix is a whole sequence); the outputs below land
        // in the layer's state buffers, which no prefix reads.
        const auto inputs =
            linear_layer_inputs(layer_idx == 0 && cfg_.pipeline_cfg.quantize_embeddings, uses_linear_valid_mask);
        std::vector<MlaBufferSlice> linear_ifms;
        std::vector<MlaBufferSlice> linear_ofms;
        for (const auto input : inputs)
        {
            if (cfg_.prefix && !linear_prefix_zero_buffer(input).empty())
            {
                linear_ifms.emplace_back(&get_buffer(std::string(linear_prefix_zero_buffer(input))));
                continue;
            }
            switch (input)
            {
                case LinearInput::Rows:
                    if (layer_idx) { linear_ifms.emplace_back(&get_buffer(fmt::format("n{}_buffer1", num_tokens))); }
                    else { linear_ifms.emplace_back(); }
                    break;
                case LinearInput::InputScale:
                    linear_ifms.emplace_back(MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
                    break;
                case LinearInput::ConvState:
                    linear_ifms.emplace_back(
                        MlaBufferSlice { &get_buffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)),
                                         { tail_begin, 0 },
                                         { conv_tail_size, linear_cfg.get_conv_dim() } });
                    break;
                case LinearInput::ValidMask:
                    linear_ifms.emplace_back(
                        MlaBufferSlice { &get_buffer("linear_valid_mask"), { 0, 0 }, { num_tokens, 1 } });
                    break;
                case LinearInput::DeltaState:
                    linear_ifms.emplace_back(
                        MlaBufferSlice { &get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)),
                                         { 0, 0 },
                                         { 1, linear_cfg.get_recurrent_state_size() } });
                    break;
            }
        }

        linear_ofms.emplace_back(&get_buffer(fmt::format("n{}_buffer1", num_tokens)));
        linear_ofms.emplace_back(MlaBufferSlice {
            &get_buffer(is_dflash_target_verify ? fmt::format("linear_conv_prefix_states_l{}", layer_idx) :
                                                  fmt::format("linear_conv_cache_history_l{}", layer_idx)),
            { is_dflash_target_verify || num_tokens > 1 ? uint32_t { 0 } : static_cast<uint32_t>(tail_begin), 0 },
            { static_cast<uint32_t>(num_tokens + conv_tail_size - 1), linear_cfg.get_conv_dim() } });
        linear_ofms.emplace_back(
            MlaBufferSlice { &get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)),
                             { 0, 0 },
                             { 1, linear_cfg.get_recurrent_state_size() } });
        if (is_dflash_target_verify)
        {
            linear_ofms.emplace_back(&get_buffer(fmt::format("linear_delta_resolver_key_l{}", layer_idx)));
            linear_ofms.emplace_back(&get_buffer(fmt::format("linear_delta_resolver_value_l{}", layer_idx)));
            linear_ofms.emplace_back(&get_buffer(fmt::format("linear_delta_resolver_decay_mask_l{}", layer_idx)));
        }
        if (cfg_.prefix && !is_dflash_target_verify)
        {
            // A prefix reads no state: its programs may be compiled without the state ports (both inputs and
            // both outputs), the hidden rows, the input scale and the valid mask keeping their order.
            workspace_->linear_optional_ports[model_key] = linear_prefix_state_ports(inputs);
        }
        define_model(workspace_->stages.linear, model_key,
                     reserve_elf(fmt::format("n{}_layer{}_linear", num_tokens, layer_idx)), linear_ifms, linear_ofms);
    }


    void LanguageModel::fit_linear_state_ports()
    {
        for (const auto& [key, optional] : workspace_->linear_optional_ports)
        {
            auto& model             = workspace_->stages.linear.at(key);
            const auto elf_ifms     = model.get_port_bytes(false).size();
            const auto elf_ofms     = model.get_port_bytes(true).size();
            const auto program_name = get_elf_name(fmt::format("n{}_layer{}_linear", key.width, key.layer));
            // A program whose ELF names no ports binds in the caller's order, with every port.
            if ((elf_ifms == 0 && elf_ofms == 0)
                || has_optional_ports(program_name, model.ifms_.size(), model.ofms_.size(), optional, elf_ifms,
                                      elf_ofms))
            {
                continue;
            }
            // The cache-slot bindings point into the port lists: forget this program's, then record them again.
            for (auto& [name, bindings] : workspace_->cache_bindings)
            {
                std::erase_if(bindings, [&](MlaBuffer** binding) {
                    const auto* at = reinterpret_cast<const std::byte*>(binding);
                    for (const auto* slices : { &model.ifms_, &model.ofms_ })
                    {
                        const auto* begin = reinterpret_cast<const std::byte*>(slices->data());
                        if (at >= begin && at < begin + slices->size() * sizeof(MlaBufferSlice)) { return true; }
                    }
                    return false;
                });
            }
            drop_optional_ports(model.ifms_, optional.ifms);
            drop_optional_ports(model.ofms_, optional.ofms);
            model.record_cache_bindings(workspace_->cache_bindings);
            logger_->info("{} has no state ports: binding its rows and valid mask only", program_name);
        }
    }


    void LanguageModel::define_models()
    {
        const uint16_t single_num_tokens = cfg_.lm_cfg.get_single_num_tokens();
        for (const auto& num_tokens : get_compiled_widths())
        {
            const auto& max_num_tokens    = cfg_.pipeline_cfg.max_num_tokens;
            const auto& num_hidden_layers = cfg_.lm_cfg.num_hidden_layers;

            if (cfg_.lm_cfg.is_dflash_draft() && num_tokens != single_num_tokens) { continue; }
            if (num_tokens == single_num_tokens)
            {
                for (uint16_t token_idx = 0; token_idx < max_num_tokens; ++token_idx)
                {
                    if (cfg_.lm_cfg.is_dflash() && token_idx + num_tokens > max_num_tokens) { break; }
                    for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
                    {
                        if (is_attention_layer(cfg_.lm_cfg.layer_types[layer_idx]))
                        {
                            define_attn_models_iter(num_tokens, token_idx, layer_idx);
                        }
                    }
                }
            }
            else
            {
                for (const auto& token_idx : cfg_.pipeline_cfg.input_token_group_offsets.value())
                {
                    for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
                    {
                        if (is_attention_layer(cfg_.lm_cfg.layer_types[layer_idx]))
                        {
                            define_attn_models_iter(num_tokens, token_idx, layer_idx);
                        }
                    }
                }
            }

            for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
            {
                define_state_models_iter(num_tokens, layer_idx);
            }
        }
        define_per_layer_models();

        // Draft-only: FC fusion models.
        if (cfg_.lm_cfg.is_eagle3_draft() || cfg_.lm_cfg.is_dflash_draft()) { define_draft_fc_models(); }
        if (cfg_.lm_cfg.is_dflash()) { define_dflash_models(); }
    }


    void LanguageModel::define_draft_fc_models()
    {
        for (const auto& num_tokens : get_compiled_widths())
        {
            // Reserve ELF paths now; deferred providers fetch them at MLA load time.
            auto elf_path = reserve_elf(fmt::format("n{}_draft_fc", num_tokens));
            std::vector<MlaBufferSlice> ifms;
            if (cfg_.lm_cfg.is_dflash())
            {
                for (size_t index = 0; index < cfg_.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
                     ++index)
                {
                    ifms.emplace_back();
                }
            }
            else { ifms.emplace_back(&get_buffer(fmt::format("fc_n{}_input", num_tokens))); }
            std::vector<MlaBufferSlice> ofms { MlaBufferSlice {
                &get_buffer(fmt::format("fc_n{}_output", num_tokens)) } };
            workspace_->stages.fc.emplace(num_tokens, MlaModelWithBuffer(elf_path, ifms, ofms));
        }
    }


    void LanguageModel::define_dflash_models()
    {
        const auto& spec_cfg             = cfg_.lm_cfg.speculative_decoding_cfg.value();
        const uint16_t single_num_tokens = cfg_.lm_cfg.get_single_num_tokens();
        if (!spec_cfg.is_draft)
        {
            if (!has_linear_attention_layers()) { return; }
            const auto& linear_cfg = get_linear_attn_cfg();
            const auto elf_path    = reserve_elf(fmt::format("n{}_dflash_state_resolver", single_num_tokens));
            for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
            {
                if (cfg_.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention) { continue; }
                auto [model, inserted] = workspace_->stages.dflash_state_resolver.emplace(
                    LayerProgramKey { single_num_tokens, layer_idx },
                    MlaModelWithBuffer(
                        elf_path,
                        {
                            MlaBufferSlice {
                                &get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)) },
                            MlaBufferSlice { &get_buffer(fmt::format("linear_delta_resolver_key_l{}", layer_idx)) },
                            MlaBufferSlice { &get_buffer(fmt::format("linear_delta_resolver_value_l{}", layer_idx)) },
                            MlaBufferSlice {
                                &get_buffer(fmt::format("linear_delta_resolver_decay_mask_l{}", layer_idx)),
                                { 0, 0, 0 },
                                { linear_cfg.num_value_heads, 1, single_num_tokens } },
                        },
                        { MlaBufferSlice {
                            &get_buffer(fmt::format("linear_delta_resolver_output_l{}", layer_idx)) } }));
                if (inserted) { model->second.record_cache_bindings(workspace_->cache_bindings); }
            }
            return;
        }

        for (const auto num_tokens : get_compiled_widths())
        {
            for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
            {
                const auto& layer_type = cfg_.lm_cfg.layer_types[layer_idx];
                const auto freq_dim    = rope_table_width(cfg_, layer_type);
                std::vector<MlaBufferSlice> outputs;
                auto& key                            = get_buffer(fmt::format("cache_key_l{}", layer_idx));
                auto& value                          = get_buffer(fmt::format("cache_val_l{}", layer_idx));
                const std::vector<uint32_t> kv_begin = cfg_.pipeline_cfg.use_strided_kv_cache ?
                                                           std::vector<uint32_t> { 0, 0, 0 } :
                                                           std::vector<uint32_t> { 0, 0 };
                const std::vector<uint32_t> kv_shape =
                    cfg_.pipeline_cfg.use_strided_kv_cache ?
                        std::vector<uint32_t> { cfg_.lm_cfg.attn_cfg.num_key_value_heads, num_tokens,
                                                cfg_.lm_cfg.attn_cfg.get_head_dim(layer_type) } :
                        std::vector<uint32_t> { num_tokens, cfg_.lm_cfg.attn_cfg.get_kv_size(layer_type) };
                outputs.emplace_back(&key, kv_begin, kv_shape);
                if (cfg_.pipeline_cfg.quantize_kv_cache)
                {
                    outputs.emplace_back(
                        MlaBufferSlice { &get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                                         { 0, 0, 0 },
                                         { cfg_.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1 } });
                }
                outputs.emplace_back(&value, kv_begin, kv_shape);
                if (cfg_.pipeline_cfg.quantize_kv_cache)
                {
                    outputs.emplace_back(
                        MlaBufferSlice { &get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                                         { 0, 0, 0 },
                                         { cfg_.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1 } });
                }
                const LayerProgramKey key_id { num_tokens, layer_idx };
                auto [model, inserted] = workspace_->stages.dflash_context.emplace(
                    key_id,
                    MlaModelWithBuffer(reserve_elf(fmt::format("n{}_dflash_context_layer{}", num_tokens, layer_idx)),
                                       {
                                           MlaBufferSlice { &get_buffer(fmt::format("fc_n{}_output", num_tokens)) },
                                           MlaBufferSlice { &workspace_->rope.get_real(layer_type),
                                                            { 0, 0 },
                                                            { num_tokens, freq_dim } },
                                           MlaBufferSlice { &workspace_->rope.get_imag(layer_type),
                                                            { 0, 0 },
                                                            { num_tokens, freq_dim } },
                                       },
                                       outputs));
                if (inserted) { model->second.record_cache_bindings(workspace_->cache_bindings); }
            }
        }
    }


    void LanguageModel::define_per_layer_models()
    {
        if (!uses_per_layer_inputs()) { return; }

        for (auto num_tokens : get_per_layer_widths())
        {
            LayerProgramKey key { num_tokens, 0 };
            std::vector<MlaBufferSlice> ifms { MlaBufferSlice {
                &get_buffer(fmt::format("per_layer_emb_staging_n{}", num_tokens)) } };
            if (cfg_.pipeline_cfg.quantize_embeddings)
            {
                ifms.emplace_back(

                    &get_buffer(fmt::format("per_layer_emb_staging_scale_n{}", num_tokens))

                );
            }
            ifms.emplace_back();
            if (cfg_.pipeline_cfg.quantize_embeddings) { ifms.emplace_back(); }
            std::vector<MlaBufferSlice> ofms { MlaBufferSlice {
                &get_buffer(fmt::format("n{}_per_layer_input", num_tokens)) } };
            define_model(workspace_->stages.per_layer, key, reserve_elf(fmt::format("n{}_per_layer", num_tokens)), ifms,
                         ofms);
        }
    }


    std::string LanguageModel::get_elf_name(std::string_view stage) const
    {
        return fmt::format("{}_{}_stage1_mla.elf", cfg_.language_model_name, stage);
    }


    bool LanguageModel::has_elf(std::string_view stage) const
    {
        return files_->exists(ElfFilesDir + get_elf_name(stage));
    }


    std::filesystem::path LanguageModel::reserve_elf(std::string_view stage)
    {
        return files_->reserve(ElfFilesDir + get_elf_name(stage));
    }


    std::filesystem::path
    LanguageModel::reserve_cache_elf(uint16_t num_tokens, uint16_t token_idx, bool use_sliding_cache)
    {
        const auto stage =
            fmt::format("n{}_{}_token{}", num_tokens, use_sliding_cache ? "sliding_cache" : "cache", token_idx);
        if (use_sliding_cache && (num_tokens != cfg_.lm_cfg.get_single_num_tokens() || cfg_.lm_cfg.is_spec_decode())
            && token_idx + num_tokens > cfg_.lm_cfg.attn_cfg.sliding_window.value() && !has_elf(stage))
        {
            throw std::runtime_error(
                fmt::format("Incompatible compiled sliding-attention model. Recompile the affected "
                            "sliding-cache stages and redeploy. Missing: {}.",
                            get_elf_name(stage)));
        }
        return reserve_elf(stage);
    }


    std::vector<uint16_t> LanguageModel::get_compiled_widths() const
    {
        const uint16_t single_num_tokens = cfg_.lm_cfg.get_single_num_tokens();
        const uint16_t group_num_tokens  = cfg_.pipeline_cfg.input_token_group_size;
        // A prefix has no decode programs.
        if (cfg_.prefix) { return { group_num_tokens }; }
        std::vector<uint16_t> widths { single_num_tokens };
        if (use_group_token_models_ && group_num_tokens != single_num_tokens) { widths.emplace_back(group_num_tokens); }
        return widths;
    }


    std::vector<uint16_t> LanguageModel::get_per_layer_widths() const
    {
        const bool speculative_width    = cfg_.lm_cfg.is_gemma4_mtp_target() || cfg_.lm_cfg.is_dflash();
        const uint16_t first_width      = speculative_width ? cfg_.lm_cfg.get_single_num_tokens() : uint16_t { 1 };
        const uint16_t group_num_tokens = cfg_.pipeline_cfg.input_token_group_size;
        std::vector<uint16_t> widths { first_width };
        if (use_group_token_models_ && group_num_tokens != first_width) { widths.emplace_back(group_num_tokens); }
        return widths;
    }


} // namespace simaai::llima
