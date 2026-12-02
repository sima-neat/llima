#include "language/LayerExecutor.hpp"
#include "language/LanguageModelState.hpp"
#include "mla/RuntimeContext.hpp"
#include <fmt/format.h>

namespace simaai::llima
{

    LayerExecutor::EmbeddingInput LayerExecutor::StageTokens(LanguageModel&            model,
                                                             LanguageModel&            source,
                                                             std::span<const uint32_t> ids,
                                                             uint16_t                  width,
                                                             MlaBuffer*                floating_input)
    {
        const bool quantized = model.m_Cfg.pipeline_cfg.quantize_embeddings;
        auto*      values    = quantized ? &model.GetBuffer(fmt::format("speculative_input_embeds_n{}", width)) : (floating_input ? floating_input : &model.GetBuffer(fmt::format("n{}_buffer1", width)));
        auto*      scales    = quantized ? &model.GetBuffer(fmt::format("speculative_input_embedding_scales_n{}", width)) : nullptr;
        model.StageEmbeddingRows(source, ids, *values, scales);
        return { values, scales };
    }

    LayerExecutor::Overrides LayerExecutor::MakePerLayerInputs(LanguageModel&          model,
                                                               MlaBuffer*              values,
                                                               MlaBuffer*              scales,
                                                               uint32_t                row,
                                                               uint16_t                rows,
                                                               std::optional<uint32_t> token)
    {
        const bool quantized = model.m_Cfg.pipeline_cfg.quantize_embeddings;
        Overrides  inputs;
        if (token)
        {
            const uint32_t canonical = model.m_ImageTokenId && *token == *model.m_ImageTokenId ? model.m_PadTokenId.value() : *token;
            const bool     offloaded = model.m_Assets->OffloadedEmbeddings != nullptr;
            if (offloaded)
            {
                model.UploadPerLayerEmbeddingRows({ &canonical, 1 }, 1);
            }
            auto*      shard = offloaded ? &model.GetBuffer("per_layer_emb_staging_n1") : model.m_Assets->PerLayerEmbeddingShards.at(canonical / model.m_Assets->PerLayerEmbeddingRowsPerShard);
            const auto shard_row =
                offloaded ? 0 : canonical % model.m_Assets->PerLayerEmbeddingRowsPerShard;
            inputs.emplace(0, MlaBufferSlice { shard, { static_cast<uint32_t>(shard_row), 0 }, { 1, static_cast<uint32_t>(shard->GetShape().back()) } });
            if (quantized)
            {
                inputs.emplace(1, MlaBufferSlice { &model.GetBuffer("per_layer_embedding_scales"), { canonical, 0 }, { 1, 1 } });
            }
        }
        inputs.emplace(quantized ? 2 : 1,
                       MlaBufferSlice { values, { row, 0 }, { rows, model.m_Cfg.lm_cfg.hidden_size } });
        if (quantized)
        {
            inputs.emplace(3, MlaBufferSlice { scales, { row, 0 }, { rows, 1 } });
        }
        return inputs;
    }

    void LayerExecutor::BindAttentionInputs(LanguageModel& model, MlaModelWithBuffer& pre, MlaModelWithBuffer& post, uint8_t layer, MlaBuffer* scales, uint32_t scale_row, uint16_t rope_row)
    {
        const bool pre_scale   = model.m_Cfg.pipeline_cfg.quantize_embeddings && layer == 0 && !model.m_Cfg.lm_cfg.IsGemma4MtpDraft();
        const bool eagle_draft = model.m_Cfg.lm_cfg.IsEagle3Draft();
        if (pre_scale)
        {
            if (!scales)
            {
                throw std::runtime_error("Quantized embedding input is missing its scale buffer");
            }
            pre.BindIfm(1, scales, { scale_row, 0 });
            if (!eagle_draft)
            {
                post.BindIfm(1, scales, { scale_row, 0 });
            }
        }
        const uint8_t port    = 1 + static_cast<uint8_t>(pre_scale) + static_cast<uint8_t>(eagle_draft);
        const bool    sliding = model.m_Cfg.lm_cfg.layer_types[layer] == LayerType::SlidingAttention;
        pre.BindIfm(port,
                    sliding ? model.m_Workspace->Rope.LocalReal : model.m_Workspace->Rope.GlobalReal,
                    { rope_row, 0 });
        pre.BindIfm(port + 1,
                    sliding ? model.m_Workspace->Rope.LocalImag : model.m_Workspace->Rope.GlobalImag,
                    { rope_row, 0 });
    }

    void LayerExecutor::BindKvOutputs(LanguageModel& model, MlaModelWithBuffer& pre, uint8_t layer, uint16_t position)
    {
        if (model.m_Cfg.lm_cfg.IsKvSharedLayer(layer))
        {
            return;
        }
        const auto& buffers = model.m_Workspace->AttentionBindingBuffers.at(layer);
        uint8_t     port    = 1;
        if (model.m_Cfg.pipeline_cfg.use_strided_kv_cache)
        {
            pre.BindOfm(port++, buffers.Key, { 0, position, 0 });
            if (model.m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                pre.BindOfm(port++, buffers.KeyScale, { 0, position, 0 });
            }
            pre.BindOfm(port++, buffers.Value, { 0, position, 0 });
        }
        else
        {
            pre.BindOfm(port++, buffers.Key, { position, 0 });
            if (model.m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                pre.BindOfm(port++, buffers.KeyScale, { 0, position, 0 });
            }
            pre.BindOfm(port++, buffers.Value, { position, 0 });
        }
        if (model.m_Cfg.pipeline_cfg.quantize_kv_cache)
        {
            pre.BindOfm(port, buffers.ValueScale, { 0, position, 0 });
        }
    }

    LayerExecutor::Overrides LayerExecutor::MakePostRows(LanguageModel& model, uint16_t width, uint8_t layer, uint16_t position, uint32_t first, uint16_t rows, MlaBuffer* hidden)
    {
        const auto& cfg    = model.m_Cfg;
        const auto  q_size = cfg.lm_cfg.attn_cfg.GetQSize(cfg.lm_cfg.layer_types[layer]);
        Overrides   inputs {
              { 0, MlaBufferSlice { hidden, { first, 0 }, { rows, cfg.lm_cfg.hidden_size } } },
              { 1, MlaBufferSlice { nullptr, { first, 0 }, { rows, q_size } } },
        };
        uint8_t port = 2;
        if (model.UsesPerLayerInputs())
        {
            inputs.emplace(port++, MlaBufferSlice { nullptr, { static_cast<uint32_t>(layer) * width + first, 0 }, { rows, cfg.lm_cfg.hidden_size_per_layer_input } });
        }
        if (cfg.lm_cfg.attn_cfg.attn_output_gate)
        {
            inputs.emplace(port++, MlaBufferSlice { nullptr, { first, 0 }, { rows, q_size } });
        }
        if (cfg.vm_cfg && layer < cfg.vm_cfg->deepstack_visual_indexes.size())
        {
            auto& deepstack = model.GetBuffer(fmt::format("deepstack_feature_l{}_active_cache", layer));
            inputs.emplace(port,
                           MlaBufferSlice { nullptr,
                                            { position + first, 0 },
                                            { rows, static_cast<uint32_t>(deepstack.GetShape().back()) } });
        }
        return inputs;
    }

    LayerExecutor::LogitsWindow LayerExecutor::MakeLogitsWindow(const LanguageModelConfig& cfg,
                                                                uint16_t                   width,
                                                                uint16_t                   row)
    {
        const uint16_t post_width = cfg.IsSpeculativeDraft() || width == 1 ? width : cfg.GetSingleNumTokens();
        const uint16_t first      = row >= post_width ? row + 1 - post_width : 0;
        return { first, post_width };
    }

    void LayerExecutor::QueueAttention(AttentionPrograms models, LayerBindings bindings)
    {
        models.Pre.AddToQueue(bindings.Input);
        models.Cache.AddToQueue(bindings.Cache);
        models.Post.AddToQueue(bindings.PostInput, bindings.Output);
    }

    void LayerExecutor::QueueLayer(LanguageModel& model, uint16_t width, uint16_t position, uint8_t layer, MlaBuffer* scales, uint32_t scale_row, LayerBindings bindings, LayerOutput output, uint16_t logit_row)
    {
        const auto& cfg  = model.m_Cfg.lm_cfg;
        const auto& type = cfg.layer_types[layer];
        if (type == LayerType::FullAttention || type == LayerType::SlidingAttention)
        {
            auto programs = BindAttention(model, width, position, layer, scales, scale_row);
            if (output == LayerOutput::CacheOnly)
            {
                programs.Pre.AddToQueue(bindings.Input);
                return;
            }

            // The final post consumes one row for ordinary generation or a contiguous
            // verification-width window containing the requested row for speculative targets.
            Overrides sliced_inputs;
            if (output == LayerOutput::LogitsRow)
            {
                const auto window = MakeLogitsWindow(cfg, width, logit_row);
                if (window.Width != width)
                {
                    MlaBuffer* hidden = nullptr;
                    if (bindings.PostInput && bindings.PostInput->contains(0))
                    {
                        hidden = bindings.PostInput->at(0).GetBufPtr();
                    }
                    sliced_inputs      = MakePostRows(model, width, layer, position, window.First, window.Width, hidden);
                    bindings.PostInput = &sliced_inputs;
                }
            }
            if (cfg.IsMoe())
            {
                programs.Pre.AddToQueue(bindings.Input);
                programs.Cache.AddToQueue(bindings.Cache);
                model.RunMoePost(bindings.PostInput, width, layer);
            }
            else
            {
                QueueAttention(programs, bindings);
            }
            return;
        }

        if (type != LayerType::LinearAttention && type != LayerType::Conv)
        {
            throw std::runtime_error(fmt::format("Unsupported layer type: {}", GetLayerTypeName(type)));
        }
        const LayerProgramKey key { width, layer };
        auto&                 program = type == LayerType::LinearAttention ? model.m_Workspace->Stages.Linear.at(key) : model.m_Workspace->Stages.Conv.at(key);
        if (model.m_Cfg.pipeline_cfg.quantize_embeddings && layer == 0)
        {
            program.BindIfm(1, scales, { scale_row, 0 });
        }
        program.AddToQueue(bindings.Input, bindings.Output);
        if (type == LayerType::Conv && output == LayerOutput::LogitsRow)
        {
            Overrides row;
            if (width > 1)
            {
                row.emplace(0, MlaBufferSlice { nullptr, { logit_row, 0 }, { 1, cfg.hidden_size } });
            }
            model.m_Workspace->Stages.ConvFinal.at(key).AddToQueue(&row);
        }
    }

    LayerExecutor::AttentionPrograms LayerExecutor::BindAttention(
        LanguageModel& model,
        uint16_t       num_tokens,
        uint16_t       token_idx,
        uint8_t        layer_idx,
        MlaBuffer*     embedding_scale_buf,
        uint32_t       embedding_scale_row)
    {
        const auto&           cfg = model.m_Cfg;
        const LayerProgramKey pre_post_key { num_tokens, layer_idx };
        const auto            cache_key   = model.GetCacheModelKey(num_tokens, token_idx, layer_idx);
        auto&                 pre_model   = model.m_Workspace->Stages.Pre.at(pre_post_key);
        auto&                 cache_model = model.m_Workspace->Stages.Cache.at(cache_key);
        // MoE has no post model; bind these inputs to the router (it consumes the raw hidden).
        auto& post_model = cfg.lm_cfg.IsMoe() ? model.m_Workspace->Stages.Router.at(pre_post_key) : model.m_Workspace->Stages.Post.at(pre_post_key);

        const auto& layer_type      = cfg.lm_cfg.layer_types[layer_idx];
        const auto& binding_buffers = model.m_Workspace->AttentionBindingBuffers.at(layer_idx);

        const uint16_t cache_token_idx_begin =
            model.GetCacheTokenIdxBegin(num_tokens, token_idx, layer_type);

        const bool is_eagle3_draft     = cfg.lm_cfg.IsEagle3Draft();
        const bool is_gemma4_mtp_draft = cfg.lm_cfg.IsGemma4MtpDraft();
        BindAttentionInputs(model, pre_model, post_model, layer_idx, embedding_scale_buf, embedding_scale_row, token_idx);

        if (is_gemma4_mtp_draft && cfg.lm_cfg.IsKvSharedLayer(layer_idx))
        {
            throw std::runtime_error("Gemma4 MTP shared-KV binding requires the MTP draft execution path");
        }

        BindKvOutputs(model, pre_model, layer_idx, token_idx);

        const auto&       ports = model.m_Workspace->Stages.CachePortsByKey.at(cache_key);
        const CacheWindow window {
            cache_token_idx_begin,
            ports.GetContextWidth(cache_key.AlignedPosition, num_tokens),
            static_cast<uint32_t>(token_idx) + num_tokens - cache_token_idx_begin,
            num_tokens
        };
        auto rebind = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions) {
            cache_model.BindIfm(port, buffer, begin);
        };
        // Query, group mask, and shapes are fixed by the cache executable.
        ports.BindLayer(binding_buffers, cfg, layer_type, window, rebind);
        if (ports.Mask && ports.MaskKind != CacheMaskLayout::Group)
        {
            ports.BindMask(&model.GetBuffer("future_token_mask"), window, cfg.pipeline_cfg.max_num_tokens, cfg.lm_cfg.IsDflash(), rebind);
        }

        // Per-layer post input is invariant because post wrappers remain per layer.
        const uint8_t post_ifm_idx =
            (2 + static_cast<uint8_t>(cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !is_gemma4_mtp_draft && !is_eagle3_draft) + static_cast<uint8_t>(model.UsesPerLayerInputs()) + static_cast<uint8_t>(cfg.lm_cfg.attn_cfg.attn_output_gate));
        if (cfg.vm_cfg.has_value() && layer_idx < cfg.vm_cfg.value().deepstack_visual_indexes.size() && num_tokens > 1)
        {
            auto& deepstack = model.GetBuffer(fmt::format("deepstack_feature_l{}_active_cache", layer_idx));
            post_model.BindIfm(post_ifm_idx, &deepstack, { token_idx, 0 });
        }
        return { pre_model, cache_model, post_model };
    }

    std::unique_lock<std::recursive_mutex> LayerExecutor::LockExecution()
    {
        return std::unique_lock(RuntimeContext::GetInstance().ExecutionMutex);
    }


} // namespace simaai::llima
