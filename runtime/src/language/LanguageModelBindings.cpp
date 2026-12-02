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


    template <class T_Key>
    void LanguageModel::DefineModel(
        std::map<T_Key, MlaModelWithBuffer>& models,
        const T_Key&                         key,
        const std::filesystem::path&         model_path,
        const std::vector<MlaBufferSlice>&   ifms,
        const std::vector<MlaBufferSlice>&   ofms)
    {
        const auto [model, inserted] = models.emplace(key, MlaModelWithBuffer(model_path, ifms, ofms));
        if (inserted)
        {
            model->second.RecordCacheBindings(m_Workspace->CacheBindings);
        }
    }


    void LanguageModel::DefineAttnModelsIter(
        uint16_t num_tokens,
        uint16_t token_idx,
        uint8_t  layer_idx)
    {
        const LayerProgramKey pre_post_key { num_tokens, layer_idx };
        const auto            cache_key = GetCacheModelKey(
            num_tokens,
            token_idx,
            layer_idx);
        const bool  define_pre     = !m_Workspace->Stages.Pre.contains(pre_post_key);
        const bool  define_cache   = !m_Workspace->Stages.Cache.contains(cache_key);
        const auto& post_model_map = m_Cfg.lm_cfg.IsMoe() ? m_Workspace->Stages.Router : m_Workspace->Stages.Post;
        const bool  define_post    = !post_model_map.contains(pre_post_key);
        if (!define_pre && !define_cache && !define_post)
        {
            return;
        }

        const auto           pre        = DefineAttentionPre(pre_post_key, token_idx, define_pre);
        const auto           layer_type = m_Cfg.lm_cfg.layer_types[layer_idx];
        const MlaBufferSlice cache_output { &GetBuffer(fmt::format("n{}_buffer3", num_tokens)),
                                            { 0, 0 },
                                            { num_tokens, m_Cfg.lm_cfg.attn_cfg.GetQSize(layer_type) } };
        if (define_cache)
        {
            DefineAttentionCache(cache_key, layer_idx, token_idx, pre.Query, cache_output);
        }
        if (define_post)
        {
            DefineAttentionPost(pre_post_key, token_idx, pre.Residual, cache_output, pre.UsesScales);
        }
    }

    LanguageModel::AttentionPreOutput LanguageModel::DefineAttentionPre(
        LayerProgramKey key,
        uint16_t        token_idx,
        bool            define_pre)
    {
        const auto [num_tokens, layer_idx] = key;
        const auto&       layer_type       = m_Cfg.lm_cfg.layer_types[layer_idx];
        const std::string freq_prefix      = layer_type == LayerType::SlidingAttention ? "local" : "global";

        // Pre model.
        std::vector<uint32_t> pre_kv_cache_shape;
        std::vector<uint32_t> pre_kv_cache_offset;
        if (m_Cfg.pipeline_cfg.use_strided_kv_cache)
        {
            pre_kv_cache_offset = { 0, token_idx, 0 };
            pre_kv_cache_shape  = {
                m_Cfg.lm_cfg.attn_cfg.num_key_value_heads,
                m_Cfg.pipeline_cfg.max_num_tokens,
                m_Cfg.lm_cfg.attn_cfg.GetHeadDim(layer_type)
            };
        }
        else
        {
            pre_kv_cache_offset = { token_idx, 0 };
            pre_kv_cache_shape  = { num_tokens, m_Cfg.lm_cfg.attn_cfg.GetKvSize(layer_type) };
        }

        // Draft pre takes an extra IFM (buffer1a) for the FC fusion output / target hidden state.
        const bool is_eagle3_draft          = m_Cfg.lm_cfg.IsEagle3Draft();
        const bool is_gemma4_mtp_draft      = m_Cfg.lm_cfg.IsGemma4MtpDraft();
        const bool pre_uses_embedding_scale = (m_Cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !is_gemma4_mtp_draft);

        std::vector<MlaBufferSlice> pre_ifms;
        std::vector<MlaBufferSlice> pre_ofms;
        if (layer_idx)
        {
            pre_ifms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
            if (is_eagle3_draft)
            {
                pre_ifms.emplace_back(
                    &GetBuffer(fmt::format("n{}_buffer1a", num_tokens)));
            }
        }
        else
        {
            pre_ifms.emplace_back();
            if (pre_uses_embedding_scale)
            {
                pre_ifms.emplace_back(
                    MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
            }
            if (is_eagle3_draft)
            {
                pre_ifms.emplace_back();
            }
        }
        auto buf_name = fmt::format("{}_freq_real", freq_prefix);
        pre_ifms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(buf_name),
                { token_idx, 0 },
                { num_tokens, static_cast<uint32_t>(GetBuffer(buf_name).GetShape().back()) } });
        buf_name = fmt::format("{}_freq_imag", freq_prefix);
        pre_ifms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(buf_name),
                { token_idx, 0 },
                { num_tokens, static_cast<uint32_t>(GetBuffer(buf_name).GetShape().back()) } });
        pre_ofms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(fmt::format("n{}_buffer2", num_tokens)),
                { 0, 0, 0 },
                { m_Cfg.lm_cfg.attn_cfg.num_attention_heads,
                  num_tokens,
                  m_Cfg.lm_cfg.attn_cfg.GetHeadDim(layer_type) } });
        if (!m_Cfg.lm_cfg.IsKvSharedLayer(layer_idx))
        {
            pre_ofms.emplace_back(

                &GetBuffer(fmt::format("cache_key_l{}", layer_idx)),
                pre_kv_cache_offset,
                pre_kv_cache_shape

            );
            if (m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                pre_ofms.emplace_back(
                    MlaBufferSlice(
                        &GetBuffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                        { 0, token_idx, 0 },
                        { m_Cfg.lm_cfg.attn_cfg.num_key_value_heads, m_Cfg.pipeline_cfg.max_num_tokens, 1 }));
            }
            pre_ofms.emplace_back(

                &GetBuffer(fmt::format("cache_val_l{}", layer_idx)),
                pre_kv_cache_offset,
                pre_kv_cache_shape

            );
            if (m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                pre_ofms.emplace_back(
                    MlaBufferSlice(
                        &GetBuffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                        { 0, token_idx, 0 },
                        { m_Cfg.lm_cfg.attn_cfg.num_key_value_heads, m_Cfg.pipeline_cfg.max_num_tokens, 1 }));
            }
        }
        if (m_Cfg.lm_cfg.attn_cfg.attn_output_gate)
        {
            pre_ofms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer_gate", num_tokens)));
        }
        if (define_pre)
        {
            DefineModel(
                m_Workspace->Stages.Pre,
                key,
                GetElfPathPre(num_tokens, layer_idx),
                pre_ifms,
                pre_ofms);
        }
        const size_t residual_idx = is_eagle3_draft ? 1 + pre_uses_embedding_scale : 0;
        return { pre_ofms.front(), pre_ifms[residual_idx], pre_uses_embedding_scale && !is_eagle3_draft };
    }

    void LanguageModel::DefineAttentionCache(CacheProgramKey key, uint8_t layer_idx, uint16_t token_idx, const MlaBufferSlice& query, const MlaBufferSlice& output)
    {
        const auto                  num_tokens            = key.Width;
        const auto                  layer_type            = m_Cfg.lm_cfg.layer_types[layer_idx];
        const uint16_t              cache_token_idx_begin = GetCacheTokenIdxBegin(num_tokens, token_idx, layer_type);
        const bool                  single                = num_tokens == m_Cfg.lm_cfg.GetSingleNumTokens();
        const bool                  sliding               = key.Sliding;
        const LayerType             cache_type            = sliding ? LayerType::SlidingAttention : LayerType::FullAttention;
        const uint16_t              effective_length      = token_idx + num_tokens - cache_token_idx_begin;
        const auto                  mask_size             = GetCacheMaskSize(cache_type, effective_length, !single);
        const auto&                 ports                 = m_Workspace->Stages.CachePortsByKey.try_emplace(key, m_Cfg, num_tokens, mask_size).first->second;
        const uint16_t              aligned_idx           = key.AlignedPosition;
        const CacheWindow           window { cache_token_idx_begin, ports.GetContextWidth(aligned_idx, num_tokens), effective_length, num_tokens };
        std::vector<MlaBufferSlice> inputs(ports.Count);
        // The cache consumes the query slice produced by the pre stage.
        inputs[ports.Query] = query;
        auto bind           = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions shape) {
            if (buffer)
            {
                inputs[port] = MlaBufferSlice { buffer, begin, shape };
            }
        };
        ports.BindLayer(m_Workspace->AttentionBindingBuffers.at(layer_idx), m_Cfg, layer_type, window, bind);
        if (ports.Mask)
        {
            const char* name = "future_token_mask";
            if (ports.MaskKind == CacheMaskLayout::Group)
            {
                name = sliding ? "group_sliding_future_token_mask" : "group_future_token_mask";
            }
            ports.BindMask(&GetBuffer(name), window, m_Cfg.pipeline_cfg.max_num_tokens, false, bind);
        }
        DefineModel(
            m_Workspace->Stages.Cache,
            key,
            GetElfPathCache(num_tokens, aligned_idx, sliding),
            inputs,
            { output });
    }

    void LanguageModel::DefineAttentionPost(LayerProgramKey key, uint16_t token_idx, const MlaBufferSlice& residual, const MlaBufferSlice& cache_output, bool post_uses_embedding_scale)
    {
        const auto [num_tokens, layer_idx] = key;
        const auto layer_type              = m_Cfg.lm_cfg.layer_types[layer_idx];
        const auto single_num_tokens       = m_Cfg.lm_cfg.GetSingleNumTokens();
        const bool is_draft                = m_Cfg.lm_cfg.IsSpeculativeDraft();
        const bool is_eagle3_draft         = m_Cfg.lm_cfg.IsEagle3Draft();
        const bool is_gemma4_mtp_draft     = m_Cfg.lm_cfg.IsGemma4MtpDraft();

        // Draft post consumes the BF16 FC-fused hidden state. Target post consumes the same
        // embedding input as pre and therefore also needs its per-row scale.
        std::vector<MlaBufferSlice> post_ifms { residual };
        if (post_uses_embedding_scale)
        {
            post_ifms.emplace_back(
                MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
        }
        const size_t post_self_attn_idx = post_ifms.size();
        post_ifms.emplace_back(cache_output);
        const bool is_group_model                   = (m_UseGroupTokenModels
                                     && num_tokens == m_Cfg.pipeline_cfg.input_token_group_size);
        const bool use_single_post_for_target_group = (m_Cfg.lm_cfg.IsSpecDecode()
                                                       && !is_draft
                                                       && is_group_model
                                                       && num_tokens != single_num_tokens
                                                       && layer_idx == m_Cfg.lm_cfg.num_hidden_layers - 1);
        if (use_single_post_for_target_group)
        {
            post_ifms[0] = MlaBufferSlice {
                post_ifms[0].GetBufPtr(),
                { 0, 0 },
                { single_num_tokens, m_Cfg.lm_cfg.hidden_size }
            };
            post_ifms[post_self_attn_idx] = MlaBufferSlice {
                post_ifms[post_self_attn_idx].GetBufPtr(),
                { 0, 0 },
                { single_num_tokens, m_Cfg.lm_cfg.attn_cfg.GetQSize(layer_type) }
            };
        }
        // Append optional inputs in ELF port order.
        if (UsesPerLayerInputs())
        {
            post_ifms.emplace_back(

                &GetBuffer(fmt::format("n{}_per_layer_input", num_tokens)),
                std::vector<uint32_t> { static_cast<uint32_t>(layer_idx) * num_tokens, 0 },
                std::vector<uint32_t> {
                    use_single_post_for_target_group ? single_num_tokens : num_tokens,
                    m_Cfg.lm_cfg.hidden_size_per_layer_input }

            );
        }
        if (m_Cfg.lm_cfg.attn_cfg.attn_output_gate)
        {
            post_ifms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer_gate", num_tokens)));
        }
        if (m_Cfg.vm_cfg.has_value()
            && layer_idx < m_Cfg.vm_cfg.value().deepstack_visual_indexes.size()
            && num_tokens > 1)
        {
            const auto buf_name = fmt::format("deepstack_feature_l{}_active_cache", layer_idx);
            post_ifms.emplace_back(
                MlaBufferSlice {
                    &GetBuffer(buf_name),
                    { token_idx, 0 },
                    { use_single_post_for_target_group ? single_num_tokens : num_tokens,
                      static_cast<uint32_t>(GetBuffer(buf_name).GetShape().back()) } });
        }
        // Bind the residual output or the final layer's prediction outputs.
        std::vector<MlaBufferSlice> post_ofms;
        std::string                 post_elf_path;
        if (layer_idx < m_Cfg.lm_cfg.num_hidden_layers - 1)
        {
            post_ofms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
            post_elf_path = GetElfPathPost(num_tokens, layer_idx);
        }
        else
        {
            // Speculative target prefill can reuse the narrower verification post
            // because only the final valid prompt row needs a prediction.
            const uint16_t post_num_tokens = use_single_post_for_target_group ? single_num_tokens : (m_Cfg.lm_cfg.IsSpecDecode() ? num_tokens : 1);
            post_elf_path                  = GetElfPathPost(post_num_tokens, layer_idx);

            if (m_Cfg.lm_cfg.lm_head_num_splits == 1)
            {
                const std::string buf_name = m_Cfg.lm_cfg.IsSpecDecode() ? fmt::format("n{}_buffer4", post_num_tokens) : std::string("n1_buffer4");
                post_ofms.emplace_back(&GetBuffer(buf_name));
            }
            else
            {
                const auto  lm_head_output_size = m_Cfg.lm_cfg.GetLmHeadOutputSize();
                const auto& split_dim           = m_Cfg.lm_cfg.lm_head_split_dim;

                if (m_Cfg.lm_cfg.IsSpecDecode())
                {
                    uint32_t i = 0;
                    for (uint32_t split_begin = 0;
                         split_begin < lm_head_output_size;
                         split_begin += split_dim, ++i)
                    {
                        post_ofms.emplace_back(

                            &GetBuffer(fmt::format("n{}_lm_split{}", post_num_tokens, i))

                        );
                    }
                }
                else
                {
                    for (uint32_t split_begin = 0;
                         split_begin < lm_head_output_size;
                         split_begin += split_dim)
                    {
                        auto split_size = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                        post_ofms.emplace_back(
                            MlaBufferSlice { &GetBuffer("n1_buffer4"), { split_begin }, { split_size } });
                    }
                }
            }

            if (m_Cfg.lm_cfg.speculative_decoding_cfg
                && m_Cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings)
            {
                post_ofms.emplace_back(

                    &GetBuffer(fmt::format(
                        "n{}_gemma4_mtp_centroid_logits",
                        post_num_tokens))

                );
            }

            if (m_Cfg.lm_cfg.IsGemma4MtpTarget())
            {
                post_ofms.emplace_back(

                    &GetBuffer(fmt::format("n{}_target_hidden_states", post_num_tokens))

                );
            }

            // Draft post produces an additional output: hidden states for next iteration.
            if (is_eagle3_draft || is_gemma4_mtp_draft)
            {
                post_ofms.emplace_back(
                    &GetBuffer(fmt::format("n{}_buffer5", num_tokens)));
            }
        }
        if (m_Cfg.lm_cfg.IsMoe())
        {
            DefineMoePostModels(num_tokens, layer_idx, post_ifms, post_ofms);
        }
        else
        {
            DefineModel(m_Workspace->Stages.Post, key, post_elf_path, post_ifms, post_ofms);
        }
    }


    void LanguageModel::DefineMoePostModels(
        uint16_t                           num_tokens,
        uint8_t                            layer_idx,
        const std::vector<MlaBufferSlice>& post_ifms,
        const std::vector<MlaBufferSlice>& post_ofms)
    {
        const auto&    moe         = m_Cfg.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;
        const bool     is_last     = (layer_idx == m_Cfg.lm_cfg.num_hidden_layers - 1);

        // Last layer runs single-token (n1 ELFs/buffers), like the dense post.
        const uint16_t moe_nt = (is_last && !m_Cfg.lm_cfg.IsSpecDecode()) ? 1 : num_tokens;

        // The router consumes the same residual, embedding scales and attention as dense post.
        std::vector<MlaBufferSlice> router_ofms {
            MlaBufferSlice { &GetBuffer(fmt::format("n{}_router_values", moe_nt)) },
            MlaBufferSlice { &GetBuffer(fmt::format("n{}_router_indices", moe_nt)) },
            MlaBufferSlice { &GetBuffer(fmt::format("n{}_residual", moe_nt)) },
            MlaBufferSlice { &GetBuffer(fmt::format("n{}_norm_hidden", moe_nt)) },
        };
        const LayerProgramKey model_key { num_tokens, layer_idx };
        DefineModel(
            m_Workspace->Stages.Router,
            model_key,
            GetElfPathRouter(moe_nt, layer_idx),
            post_ifms,
            router_ofms);

        // Experts consume norm(h), scaled by their routing-weight column (runtime runs the top-k).
        for (uint16_t e = 0; e < num_experts; ++e)
        {
            std::vector<MlaBufferSlice> expert_ifms {
                MlaBufferSlice { &GetBuffer(fmt::format("n{}_norm_hidden", moe_nt)) },
                MlaBufferSlice { &GetBuffer(fmt::format("n{}_router_weights", moe_nt)) },
            };
            // Decode always overrides OFM 0 with the selected combine slot when queuing.
            const uint16_t              output_slot = moe_nt == 1 ? 0 : e;
            std::vector<MlaBufferSlice> expert_ofms {
                MlaBufferSlice { &GetBuffer(fmt::format("n{}_expert{}", moe_nt, output_slot)) },
            };
            ExpertProgramKey expert_key { num_tokens, layer_idx, e };
            DefineModel(
                m_Workspace->Stages.Experts,
                expert_key,
                GetElfPathExpert(moe_nt, layer_idx, e),
                expert_ifms,
                expert_ofms);
        }

        // Weighted sum of the routing-weighted expert outputs + residual (decode sums the top-k).
        const uint16_t              n_combine = (moe_nt == 1) ? top_k : num_experts;
        std::vector<MlaBufferSlice> ws_ifms;
        for (uint16_t e = 0; e < n_combine; ++e)
        {
            ws_ifms.emplace_back(&GetBuffer(fmt::format("n{}_expert{}", moe_nt, e)));
        }
        ws_ifms.emplace_back(&GetBuffer(fmt::format("n{}_residual", moe_nt)));

        DefineModel(
            m_Workspace->Stages.Weightedsum,
            model_key,
            GetElfPathWeightedsum(moe_nt, layer_idx),
            ws_ifms,
            post_ofms);
    }


    void LanguageModel::DefineStateModelsIter(uint16_t num_tokens, uint8_t layer_idx)
    {
        if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::Conv)
        {
            DefineConvModelsIter(num_tokens, layer_idx);
        }
        else if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
        {
            DefineLinearModelsIter(num_tokens, layer_idx);
        }
    }


    void LanguageModel::DefineConvModelsIter(uint16_t num_tokens, uint8_t layer_idx)
    {
        LayerProgramKey model_key { num_tokens, layer_idx };
        const uint16_t  tail_size  = std::max<uint16_t>(1, m_Cfg.lm_cfg.conv_L_cache - 1);
        const uint16_t  tail_begin = m_Cfg.pipeline_cfg.input_token_group_size - 1;

        // Conv model.
        std::vector<MlaBufferSlice> conv_ifms;
        std::vector<MlaBufferSlice> conv_ofms;
        if (layer_idx)
        {
            conv_ifms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
        }
        else
        {
            conv_ifms.emplace_back();
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                conv_ifms.emplace_back(
                    MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
            }
        }
        conv_ifms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(fmt::format("conv_cache_history_l{}", layer_idx)),
                { tail_begin, 0 },
                { tail_size, m_Cfg.lm_cfg.hidden_size } });
        conv_ofms.emplace_back(&GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
        conv_ofms.emplace_back(
            MlaBufferSlice(
                &GetBuffer(fmt::format("conv_cache_history_l{}", layer_idx)),
                { num_tokens > 1 ? 0 : tail_begin, 0 },
                { static_cast<uint32_t>(num_tokens + tail_size - 1),
                  m_Cfg.lm_cfg.hidden_size }));
        DefineModel(
            m_Workspace->Stages.Conv,
            model_key,
            GetElfPathConv(num_tokens, layer_idx),
            conv_ifms,
            conv_ofms);

        // Conv final model.
        std::vector<MlaBufferSlice> conv_final_ifms { conv_ofms[0] };
        std::vector<MlaBufferSlice> conv_final_ofms;
        std::string                 post_elf_path;
        if (layer_idx < m_Cfg.lm_cfg.num_hidden_layers - 1)
        {
            return;
        }
        else if (m_Cfg.lm_cfg.lm_head_num_splits == 1)
        {
            conv_final_ofms.emplace_back(&GetBuffer("n1_buffer4"));
        }
        else
        {
            const auto& vocab_size = m_Cfg.lm_cfg.token_cfg.vocab_size;
            const auto& split_dim  = m_Cfg.lm_cfg.lm_head_split_dim;
            for (uint32_t split_begin = 0; split_begin < vocab_size; split_begin += split_dim)
            {
                auto split_size = std::min(vocab_size, split_begin + split_dim) - split_begin;
                conv_final_ofms.emplace_back(
                    MlaBufferSlice { &GetBuffer("n1_buffer4"), { split_begin }, { split_size } });
            }
        }
        DefineModel(
            m_Workspace->Stages.ConvFinal,
            model_key,
            GetElfPathConvFinal(layer_idx),
            conv_final_ifms,
            conv_final_ofms);
    }


    void LanguageModel::DefineLinearModelsIter(uint16_t num_tokens, uint8_t layer_idx)
    {
        const auto&     linear_cfg = GetLinearAttnCfg();
        LayerProgramKey model_key { num_tokens, layer_idx };
        const uint16_t  conv_tail_size          = static_cast<uint16_t>(linear_cfg.conv_kernel_dim - 1);
        const uint16_t  tail_begin              = m_Cfg.pipeline_cfg.input_token_group_size - 1;
        const bool      is_dflash_target_verify = (m_Cfg.lm_cfg.IsDflash()
                                              && !m_Cfg.lm_cfg.speculative_decoding_cfg.value().is_draft
                                              && num_tokens == m_Cfg.lm_cfg.GetSingleNumTokens());
        const bool      uses_linear_valid_mask  = (num_tokens > 1
                                             && !is_dflash_target_verify);

        std::vector<MlaBufferSlice> linear_ifms;
        std::vector<MlaBufferSlice> linear_ofms;
        if (layer_idx)
        {
            linear_ifms.emplace_back(
                &GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
        }
        else
        {
            linear_ifms.emplace_back();
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                linear_ifms.emplace_back(
                    MlaBufferSlice { nullptr, { 0, 0 }, { num_tokens, 1 } });
            }
        }
        linear_ifms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)),
                { tail_begin, 0 },
                { conv_tail_size, linear_cfg.GetConvDim() } });
        if (uses_linear_valid_mask)
        {
            linear_ifms.emplace_back(MlaBufferSlice {
                &GetBuffer("linear_valid_mask"),
                { 0, 0 },
                { num_tokens, 1 } });
        }
        linear_ifms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(fmt::format("linear_delta_state_history_l{}", layer_idx)),
                { 0, 0 },
                { 1, linear_cfg.GetRecurrentStateSize() } });

        linear_ofms.emplace_back(
            &GetBuffer(fmt::format("n{}_buffer1", num_tokens)));
        linear_ofms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(
                    is_dflash_target_verify ? fmt::format("linear_conv_prefix_states_l{}", layer_idx) : fmt::format("linear_conv_cache_history_l{}", layer_idx)),
                { is_dflash_target_verify || num_tokens > 1 ? uint32_t { 0 } : static_cast<uint32_t>(tail_begin),
                  0 },
                { static_cast<uint32_t>(num_tokens + conv_tail_size - 1),
                  linear_cfg.GetConvDim() } });
        linear_ofms.emplace_back(
            MlaBufferSlice {
                &GetBuffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)),
                { 0, 0 },
                { 1,
                  linear_cfg.GetRecurrentStateSize() } });
        if (is_dflash_target_verify)
        {
            linear_ofms.emplace_back(
                &GetBuffer(fmt::format("linear_delta_resolver_key_l{}", layer_idx)));
            linear_ofms.emplace_back(
                &GetBuffer(fmt::format("linear_delta_resolver_value_l{}", layer_idx)));
            linear_ofms.emplace_back(
                &GetBuffer(fmt::format(
                    "linear_delta_resolver_decay_mask_l{}",
                    layer_idx)));
        }
        DefineModel(
            m_Workspace->Stages.Linear,
            model_key,
            GetElfPathLinear(num_tokens, layer_idx),
            linear_ifms,
            linear_ofms);
    }


    void LanguageModel::DefineModels()
    {
        const uint16_t        single_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        std::vector<uint16_t> num_tokens_vec    = { single_num_tokens };
        if (m_UseGroupTokenModels
            && m_Cfg.pipeline_cfg.input_token_group_size != single_num_tokens)
        {
            num_tokens_vec.emplace_back(m_Cfg.pipeline_cfg.input_token_group_size);
        }
        for (const auto& num_tokens : num_tokens_vec)
        {
            const auto& max_num_tokens    = m_Cfg.pipeline_cfg.max_num_tokens;
            const auto& num_hidden_layers = m_Cfg.lm_cfg.num_hidden_layers;

            const bool is_dflash_draft = m_Cfg.lm_cfg.IsDflash()
                                         && m_Cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
            if (is_dflash_draft && num_tokens != single_num_tokens)
            {
                continue;
            }
            if (num_tokens == single_num_tokens)
            {
                for (uint16_t token_idx = 0; token_idx < max_num_tokens; ++token_idx)
                {
                    if (m_Cfg.lm_cfg.IsDflash() && token_idx + num_tokens > max_num_tokens)
                    {
                        break;
                    }
                    for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
                    {
                        if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::FullAttention
                            || m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::SlidingAttention)
                        {
                            DefineAttnModelsIter(num_tokens, token_idx, layer_idx);
                        }
                    }
                }
            }
            else
            {
                for (const auto& token_idx : m_Cfg.pipeline_cfg.input_token_group_offsets.value())
                {
                    for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
                    {
                        if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::FullAttention
                            || m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::SlidingAttention)
                        {
                            DefineAttnModelsIter(num_tokens, token_idx, layer_idx);
                        }
                    }
                }
            }

            for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx)
            {
                DefineStateModelsIter(num_tokens, layer_idx);
            }
        }
        DefinePerLayerModels();

        // Draft-only: FC fusion models.
        if (m_Cfg.lm_cfg.IsEagle3Draft()
            || (m_Cfg.lm_cfg.IsDflash() && m_Cfg.lm_cfg.IsSpeculativeDraft()))
        {
            DefineDraftFcModels();
        }
        if (m_Cfg.lm_cfg.IsDflash())
        {
            DefineDflashModels();
        }
    }


    void LanguageModel::DefineDraftFcModels()
    {
        const uint16_t        single_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        std::vector<uint16_t> num_tokens_vec    = { single_num_tokens };
        if (m_UseGroupTokenModels
            && m_Cfg.pipeline_cfg.input_token_group_size != single_num_tokens)
        {
            num_tokens_vec.emplace_back(m_Cfg.pipeline_cfg.input_token_group_size);
        }
        for (const auto& num_tokens : num_tokens_vec)
        {
            // Reserve ELF paths now; deferred providers fetch them at MLA load time.
            auto                        elf_path = m_Files->Reserve(fmt::format(
                "elf_files/{}_n{}_draft_fc_stage1_mla.elf",
                m_Cfg.language_model_name,
                num_tokens));
            std::vector<MlaBufferSlice> ifms;
            if (m_Cfg.lm_cfg.IsDflash())
            {
                for (size_t index = 0;
                     index < m_Cfg.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
                     ++index)
                {
                    ifms.emplace_back();
                }
            }
            else
            {
                ifms.emplace_back(
                    &GetBuffer(fmt::format("fc_n{}_input", num_tokens)));
            }
            std::vector<MlaBufferSlice> ofms {
                MlaBufferSlice { &GetBuffer(fmt::format("fc_n{}_output", num_tokens)) }
            };
            m_Workspace->Stages.Fc.emplace(
                num_tokens,
                MlaModelWithBuffer(elf_path, ifms, ofms));
        }
    }


    void LanguageModel::DefineDflashModels()
    {
        const auto&    spec_cfg          = m_Cfg.lm_cfg.speculative_decoding_cfg.value();
        const uint16_t single_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (!spec_cfg.is_draft)
        {
            if (!HasLinearAttentionLayers())
            {
                return;
            }
            const auto& linear_cfg = GetLinearAttnCfg();
            const auto  elf_path   = m_Files->Reserve(fmt::format(
                "elf_files/{}_n{}_dflash_state_resolver_stage1_mla.elf",
                m_Cfg.language_model_name,
                single_num_tokens));
            for (uint8_t layer_idx = 0;
                 layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
                 ++layer_idx)
            {
                if (m_Cfg.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention)
                {
                    continue;
                }
                auto [model, inserted] = m_Workspace->Stages.DflashStateResolver.emplace(
                    LayerProgramKey { single_num_tokens, layer_idx },
                    MlaModelWithBuffer(
                        elf_path,
                        {
                            MlaBufferSlice { &GetBuffer(fmt::format(
                                "linear_delta_state_history_alt_l{}",
                                layer_idx)) },
                            MlaBufferSlice { &GetBuffer(fmt::format(
                                "linear_delta_resolver_key_l{}",
                                layer_idx)) },
                            MlaBufferSlice { &GetBuffer(fmt::format(
                                "linear_delta_resolver_value_l{}",
                                layer_idx)) },
                            MlaBufferSlice {
                                &GetBuffer(fmt::format(
                                    "linear_delta_resolver_decay_mask_l{}",
                                    layer_idx)),
                                { 0, 0, 0 },
                                { linear_cfg.num_value_heads,
                                  1,
                                  single_num_tokens } },
                        },
                        { MlaBufferSlice { &GetBuffer(fmt::format(
                            "linear_delta_resolver_output_l{}",
                            layer_idx)) } }));
                if (inserted)
                {
                    model->second.RecordCacheBindings(m_Workspace->CacheBindings);
                }
            }
            return;
        }

        std::vector<uint16_t> widths { single_num_tokens };
        if (m_UseGroupTokenModels
            && m_Cfg.pipeline_cfg.input_token_group_size != single_num_tokens)
        {
            widths.emplace_back(m_Cfg.pipeline_cfg.input_token_group_size);
        }
        for (const auto num_tokens : widths)
        {
            for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers; ++layer_idx)
            {
                const auto&                 layer_type  = m_Cfg.lm_cfg.layer_types[layer_idx];
                const char*                 freq_prefix = layer_type == LayerType::SlidingAttention ? "local" : "global";
                const auto                  freq_dim    = m_Cfg.lm_cfg.rope_cfg.GetRopeDimensionCount(layer_type) / 2;
                std::vector<MlaBufferSlice> outputs;
                auto&                       key      = GetBuffer(fmt::format("cache_key_l{}", layer_idx));
                auto&                       value    = GetBuffer(fmt::format("cache_val_l{}", layer_idx));
                const std::vector<uint32_t> kv_begin = m_Cfg.pipeline_cfg.use_strided_kv_cache ? std::vector<uint32_t> { 0, 0, 0 } : std::vector<uint32_t> { 0, 0 };
                const std::vector<uint32_t> kv_shape = m_Cfg.pipeline_cfg.use_strided_kv_cache ? std::vector<uint32_t> {
                    m_Cfg.lm_cfg.attn_cfg.num_key_value_heads,
                    num_tokens,
                    m_Cfg.lm_cfg.attn_cfg.GetHeadDim(layer_type)
                } :
                                                                                                 std::vector<uint32_t> { num_tokens, m_Cfg.lm_cfg.attn_cfg.GetKvSize(layer_type) };
                outputs.emplace_back(&key, kv_begin, kv_shape);
                if (m_Cfg.pipeline_cfg.quantize_kv_cache)
                {
                    outputs.emplace_back(MlaBufferSlice {
                        &GetBuffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                        { 0, 0, 0 },
                        { m_Cfg.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1 } });
                }
                outputs.emplace_back(&value, kv_begin, kv_shape);
                if (m_Cfg.pipeline_cfg.quantize_kv_cache)
                {
                    outputs.emplace_back(MlaBufferSlice {
                        &GetBuffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                        { 0, 0, 0 },
                        { m_Cfg.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1 } });
                }
                const LayerProgramKey key_id { num_tokens, layer_idx };
                auto [model, inserted] = m_Workspace->Stages.DflashContext.emplace(
                    key_id,
                    MlaModelWithBuffer(
                        m_Files->Reserve(fmt::format(
                            "elf_files/{}_n{}_dflash_context_layer{}_stage1_mla.elf",
                            m_Cfg.language_model_name,
                            num_tokens,
                            layer_idx)),
                        {
                            MlaBufferSlice { &GetBuffer(fmt::format("fc_n{}_output", num_tokens)) },
                            MlaBufferSlice {
                                &GetBuffer(fmt::format("{}_freq_real", freq_prefix)),
                                { 0, 0 },
                                { num_tokens, freq_dim } },
                            MlaBufferSlice {
                                &GetBuffer(fmt::format("{}_freq_imag", freq_prefix)),
                                { 0, 0 },
                                { num_tokens, freq_dim } },
                        },
                        outputs));
                if (inserted)
                {
                    model->second.RecordCacheBindings(m_Workspace->CacheBindings);
                }
            }
        }
    }


    void LanguageModel::DefinePerLayerModels()
    {
        if (!UsesPerLayerInputs())
        {
            return;
        }

        const auto            speculative_num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        std::vector<uint16_t> num_tokens_vec         = {
            (m_Cfg.lm_cfg.IsGemma4MtpTarget() || m_Cfg.lm_cfg.IsDflash()) ? speculative_num_tokens : uint16_t { 1 }
        };
        if (m_UseGroupTokenModels)
        {
            const auto group_num_tokens = m_Cfg.pipeline_cfg.input_token_group_size;
            if (std::find(num_tokens_vec.begin(), num_tokens_vec.end(), group_num_tokens)
                == num_tokens_vec.end())
            {
                num_tokens_vec.emplace_back(group_num_tokens);
            }
        }

        for (auto num_tokens : num_tokens_vec)
        {
            LayerProgramKey             key { num_tokens, 0 };
            std::vector<MlaBufferSlice> ifms {
                MlaBufferSlice { &GetBuffer(fmt::format("per_layer_emb_staging_n{}", num_tokens)) }
            };
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                ifms.emplace_back(

                    &GetBuffer(
                        fmt::format("per_layer_emb_staging_scale_n{}", num_tokens))

                );
            }
            ifms.emplace_back();
            if (m_Cfg.pipeline_cfg.quantize_embeddings)
            {
                ifms.emplace_back();
            }
            std::vector<MlaBufferSlice> ofms {
                MlaBufferSlice { &GetBuffer(fmt::format("n{}_per_layer_input", num_tokens)) }
            };
            DefineModel(m_Workspace->Stages.PerLayer, key, GetElfPathPerLayer(num_tokens), ifms, ofms);
        }
    }


    std::filesystem::path LanguageModel::GetElfPathPre(uint16_t num_tokens, uint8_t layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_pre_layer{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathCache(
        uint16_t num_tokens,
        uint16_t token_idx,
        bool     use_sliding_cache)
    {
        const std::string cache_name    = use_sliding_cache ? "sliding_cache" : "cache";
        auto              elf_file_name = fmt::format(
            "{}_n{}_{}_token{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            cache_name,
            token_idx);
        if (use_sliding_cache
            && (num_tokens != m_Cfg.lm_cfg.GetSingleNumTokens() || m_Cfg.lm_cfg.IsSpecDecode())
            && token_idx + num_tokens > m_Cfg.lm_cfg.attn_cfg.sliding_window.value()
            && !m_Files->Exists("elf_files/" + elf_file_name))
        {
            throw std::runtime_error(fmt::format(
                "Incompatible compiled sliding-attention model. Recompile the affected "
                "sliding-cache stages and redeploy. Missing: {}.",
                elf_file_name));
        }
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathPost(uint16_t num_tokens, uint8_t layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_post_layer{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathRouter(uint16_t num_tokens, uint8_t layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_router_layer{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathExpert(
        uint16_t num_tokens,
        uint8_t  layer_idx,
        uint16_t expert_idx)
    {
        // Experts keep the factory post_layer..expert.. naming.
        auto elf_file_name = fmt::format(
            "{}_n{}_post_layer{}_expert{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx,
            expert_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathWeightedsum(
        uint16_t num_tokens,
        uint8_t  layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_moe_weightedsum_layer{}_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathConv(uint16_t num_tokens, uint8_t layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_layer{}_conv_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathConvFinal(uint8_t layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n1_post_layer{}_conv_final_stage1_mla.elf",
            m_Cfg.language_model_name,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathPerLayer(uint16_t num_tokens)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_per_layer_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


    std::filesystem::path LanguageModel::GetElfPathLinear(
        uint16_t num_tokens,
        uint8_t  layer_idx)
    {
        auto elf_file_name = fmt::format(
            "{}_n{}_layer{}_linear_stage1_mla.elf",
            m_Cfg.language_model_name,
            num_tokens,
            layer_idx);
        return m_Files->Reserve("elf_files/" + elf_file_name);
    }


} // namespace simaai::llima
