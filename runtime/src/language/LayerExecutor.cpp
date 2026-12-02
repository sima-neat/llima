#include "language/LayerExecutor.hpp"
#include "language/LanguageModelState.hpp"
#include <fmt/format.h>
#include "mla/RuntimeContext.hpp"

namespace simaai::llima {

LayerExecutor::EmbeddingInput LayerExecutor::stage_tokens(LanguageModel& model,
                                                                LanguageModel& source,
                                                                std::span<const uint32_t> ids,
                                                                uint16_t width,
                                                                MlaBuffer* floating_input) {
    const bool quantized = model._cfg.pipeline_cfg.quantize_embeddings;
    auto* values = quantized
                       ? &model.get_buffer(fmt::format("speculative_input_embeds_n{}", width))
                       : (floating_input ? floating_input
                                         : &model.get_buffer(fmt::format("n{}_buffer1", width)));
    auto* scales = quantized
                       ? &model.get_buffer(fmt::format("speculative_input_embedding_scales_n{}", width))
                       : nullptr;
    model._stage_embedding_rows(source, ids, *values, scales);
    return {values, scales};
}

LayerExecutor::Overrides LayerExecutor::MakePerLayerInputs(LanguageModel& model,
                                                               MlaBuffer* values, MlaBuffer* scales,
                                                               uint32_t row, uint16_t rows,
                                                               std::optional<uint32_t> token) {
    const bool quantized = model._cfg.pipeline_cfg.quantize_embeddings;
    Overrides inputs;
    if (token) {
        const uint32_t canonical = model._image_token_id && *token == *model._image_token_id
                                       ? model._pad_token_id.value()
                                       : *token;
        const bool offloaded = model._assets->OffloadedEmbeddings != nullptr;
        if (offloaded)
            model._upload_per_layer_embedding_rows({&canonical, 1}, 1);
        auto* shard = offloaded
                          ? &model.get_buffer("per_layer_emb_staging_n1")
                          : model._assets->per_layer_embedding_shards.at(
                                canonical / model._assets->per_layer_embedding_rows_per_shard);
        const auto shard_row =
            offloaded ? 0 : canonical % model._assets->per_layer_embedding_rows_per_shard;
        inputs.emplace(0, MlaBufferSlice{shard,
                                         {static_cast<uint32_t>(shard_row), 0},
                                         {1, static_cast<uint32_t>(shard->get_shape().back())}});
        if (quantized)
            inputs.emplace(1, MlaBufferSlice{&model.get_buffer("per_layer_embedding_scales"),
                                             {canonical, 0},
                                             {1, 1}});
    }
    inputs.emplace(quantized ? 2 : 1,
                   MlaBufferSlice{values, {row, 0}, {rows, model._cfg.lm_cfg.hidden_size}});
    if (quantized)
        inputs.emplace(3, MlaBufferSlice{scales, {row, 0}, {rows, 1}});
    return inputs;
}

void LayerExecutor::bind_attention_inputs(LanguageModel& model, MlaModelWithBuffer& pre,
                                             MlaModelWithBuffer& post, uint8_t layer,
                                             MlaBuffer* scales, uint32_t scale_row,
                                             uint16_t rope_row) {
    const bool pre_scale = model._cfg.pipeline_cfg.quantize_embeddings && layer == 0 &&
                           !model._cfg.lm_cfg.is_gemma4_mtp_draft();
    const bool eagle_draft = model._cfg.lm_cfg.is_eagle3_draft();
    if (pre_scale) {
        if (!scales)
            throw std::runtime_error("Quantized embedding input is missing its scale buffer");
        pre._bind_ifm(1, scales, {scale_row, 0});
        if (!eagle_draft)
            post._bind_ifm(1, scales, {scale_row, 0});
    }
    const uint8_t port = 1 + static_cast<uint8_t>(pre_scale) + static_cast<uint8_t>(eagle_draft);
    const bool sliding = model._cfg.lm_cfg.layer_types[layer] == LayerType::SlidingAttention;
    pre._bind_ifm(port,
                  sliding ? model._workspace->rope.local_real : model._workspace->rope.global_real,
                  {rope_row, 0});
    pre._bind_ifm(port + 1,
                  sliding ? model._workspace->rope.local_imag : model._workspace->rope.global_imag,
                  {rope_row, 0});
}

void LayerExecutor::bind_kv_outputs(LanguageModel& model, MlaModelWithBuffer& pre, uint8_t layer,
                                       uint16_t position) {
    if (model._cfg.lm_cfg.is_kv_shared_layer(layer))
        return;
    const auto& buffers = model._workspace->attention_binding_buffers.at(layer);
    uint8_t port = 1;
    if (model._cfg.pipeline_cfg.use_strided_kv_cache) {
        pre._bind_ofm(port++, buffers.key, {0, position, 0});
        if (model._cfg.pipeline_cfg.quantize_kv_cache)
            pre._bind_ofm(port++, buffers.key_scale, {0, position, 0});
        pre._bind_ofm(port++, buffers.value, {0, position, 0});
    } else {
        pre._bind_ofm(port++, buffers.key, {position, 0});
        if (model._cfg.pipeline_cfg.quantize_kv_cache)
            pre._bind_ofm(port++, buffers.key_scale, {0, position, 0});
        pre._bind_ofm(port++, buffers.value, {position, 0});
    }
    if (model._cfg.pipeline_cfg.quantize_kv_cache)
        pre._bind_ofm(port, buffers.value_scale, {0, position, 0});
}

LayerExecutor::Overrides LayerExecutor::MakePostRows(LanguageModel& model, uint16_t width,
                                                        uint8_t layer, uint16_t position,
                                                        uint32_t first, uint16_t rows,
                                                        MlaBuffer* hidden) {
    const auto& cfg = model._cfg;
    const auto q_size = cfg.lm_cfg.attn_cfg.get_q_size(cfg.lm_cfg.layer_types[layer]);
    Overrides inputs{
        {0, MlaBufferSlice{hidden, {first, 0}, {rows, cfg.lm_cfg.hidden_size}}},
        {1, MlaBufferSlice{nullptr, {first, 0}, {rows, q_size}}},
    };
    uint8_t port = 2;
    if (model.UsesPerLayerInputs()) {
        inputs.emplace(port++, MlaBufferSlice{nullptr,
                                              {static_cast<uint32_t>(layer) * width + first, 0},
                                              {rows, cfg.lm_cfg.hidden_size_per_layer_input}});
    }
    if (cfg.lm_cfg.attn_cfg.attn_output_gate) {
        inputs.emplace(port++, MlaBufferSlice{nullptr, {first, 0}, {rows, q_size}});
    }
    if (cfg.vm_cfg && layer < cfg.vm_cfg->deepstack_visual_indexes.size()) {
        auto& deepstack = model.get_buffer(fmt::format("deepstack_feature_l{}_active_cache", layer));
        inputs.emplace(port,
                       MlaBufferSlice{nullptr,
                                      {position + first, 0},
                                      {rows, static_cast<uint32_t>(deepstack.get_shape().back())}});
    }
    return inputs;
}

LayerExecutor::LogitsWindow LayerExecutor::MakeLogitsWindow(const LanguageModelConfig& cfg,
                                                              uint16_t width, uint16_t row) {
    const uint16_t post_width = cfg.is_speculative_draft() || width == 1 ? width : cfg.get_single_num_tokens();
    const uint16_t first = row >= post_width ? row + 1 - post_width : 0;
    return {first, post_width};
}

void LayerExecutor::queue_attention(AttentionPrograms models, LayerBindings bindings) {
    models.pre.add_to_queue(bindings.input);
    models.cache.add_to_queue(bindings.cache);
    models.post.add_to_queue(bindings.post_input, bindings.output);
}

void LayerExecutor::queue_layer(LanguageModel& model, uint16_t width, uint16_t position,
                                   uint8_t layer, MlaBuffer* scales, uint32_t scale_row,
                                   LayerBindings bindings, LayerOutput output, uint16_t logit_row) {
    const auto& cfg = model._cfg.lm_cfg;
    const auto& type = cfg.layer_types[layer];
    if (type == LayerType::FullAttention || type == LayerType::SlidingAttention) {
        auto programs = bind_attention(model, width, position, layer, scales, scale_row);
        if (output == LayerOutput::CacheOnly) {
            programs.pre.add_to_queue(bindings.input);
            return;
        }

        // The final post consumes one row for ordinary generation or a contiguous
        // verification-width window containing the requested row for speculative targets.
        Overrides sliced_inputs;
        if (output == LayerOutput::LogitsRow) {
            const auto window = MakeLogitsWindow(cfg, width, logit_row);
            if (window.width != width) {
                MlaBuffer* hidden = nullptr;
                if (bindings.post_input && bindings.post_input->contains(0))
                    hidden = bindings.post_input->at(0).get_buf_ptr();
                sliced_inputs = MakePostRows(model, width, layer, position, window.first, window.width, hidden);
                bindings.post_input = &sliced_inputs;
            }
        }
        if (cfg.is_moe()) {
            programs.pre.add_to_queue(bindings.input);
            programs.cache.add_to_queue(bindings.cache);
            model._run_moe_post(bindings.post_input, width, layer);
        } else {
            queue_attention(programs, bindings);
        }
        return;
    }

    if (type != LayerType::LinearAttention && type != LayerType::Conv)
        throw std::runtime_error(fmt::format("Unsupported layer type: {}", GetLayerTypeName(type)));
    const LayerProgramKey key{width, layer};
    auto& program = type == LayerType::LinearAttention ? model._workspace->stages.linear.at(key)
                                               : model._workspace->stages.conv.at(key);
    if (model._cfg.pipeline_cfg.quantize_embeddings && layer == 0)
        program._bind_ifm(1, scales, {scale_row, 0});
    program.add_to_queue(bindings.input, bindings.output);
    if (type == LayerType::Conv && output == LayerOutput::LogitsRow) {
        Overrides row;
        if (width > 1)
            row.emplace(0, MlaBufferSlice{nullptr, {logit_row, 0}, {1, cfg.hidden_size}});
        model._workspace->stages.conv_final.at(key).add_to_queue(&row);
    }
}

LayerExecutor::AttentionPrograms LayerExecutor::bind_attention(
    LanguageModel& model, uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx,
    MlaBuffer* embedding_scale_buf, uint32_t embedding_scale_row) {
    const auto& cfg = model._cfg;
    const LayerProgramKey pre_post_key{num_tokens, layer_idx};
    const auto cache_key = model._get_cache_model_key(num_tokens, token_idx, layer_idx);
    auto& pre_model = model._workspace->stages.pre.at(pre_post_key);
    auto& cache_model = model._workspace->stages.cache.at(cache_key);
    // MoE has no post model; bind these inputs to the router (it consumes the raw hidden).
    auto& post_model = cfg.lm_cfg.is_moe() ? model._workspace->stages.router.at(pre_post_key)
                                            : model._workspace->stages.post.at(pre_post_key);

    const auto& layer_type = cfg.lm_cfg.layer_types[layer_idx];
    const auto& binding_buffers = model._workspace->attention_binding_buffers.at(layer_idx);

    const uint16_t cache_token_idx_begin =
        model._get_cache_token_idx_begin(num_tokens, token_idx, layer_type);

    const bool is_eagle3_draft = cfg.lm_cfg.is_eagle3_draft();
    const bool is_gemma4_mtp_draft = cfg.lm_cfg.is_gemma4_mtp_draft();
    bind_attention_inputs(model, pre_model, post_model, layer_idx,
                                            embedding_scale_buf, embedding_scale_row, token_idx);

    if (is_gemma4_mtp_draft && cfg.lm_cfg.is_kv_shared_layer(layer_idx)) {
        throw std::runtime_error("Gemma4 MTP shared-KV binding requires the MTP draft execution path");
    }

    bind_kv_outputs(model, pre_model, layer_idx, token_idx);

    const auto& ports = model._workspace->stages.CachePortsByKey.at(cache_key);
    const CacheWindow window{
        cache_token_idx_begin, ports.GetContextWidth(cache_key.aligned_position, num_tokens),
        static_cast<uint32_t>(token_idx) + num_tokens - cache_token_idx_begin,
        num_tokens
    };
    auto rebind = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin,
                      CachePorts::Dimensions) {
        cache_model._bind_ifm(port, buffer, begin);
    };
    // Query, group mask, and shapes are fixed by the cache executable.
    ports.bind_layer(binding_buffers, cfg, layer_type, window, rebind);
    if (ports.mask && ports.mask_kind != CacheMaskLayout::Group)
        ports.bind_mask(&model.get_buffer("future_token_mask"), window, cfg.pipeline_cfg.max_num_tokens,
                        cfg.lm_cfg.is_dflash(), rebind);

    // Per-layer post input is invariant because post wrappers remain per layer.
    const uint8_t post_ifm_idx =
        (2 +
         static_cast<uint8_t>(cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 &&
                              !is_gemma4_mtp_draft && !is_eagle3_draft) +
         static_cast<uint8_t>(model.UsesPerLayerInputs()) +
         static_cast<uint8_t>(cfg.lm_cfg.attn_cfg.attn_output_gate));
    if (cfg.vm_cfg.has_value() &&
        layer_idx < cfg.vm_cfg.value().deepstack_visual_indexes.size() && num_tokens > 1) {
        auto& deepstack = model.get_buffer(fmt::format("deepstack_feature_l{}_active_cache", layer_idx));
        post_model._bind_ifm(post_ifm_idx, &deepstack, {token_idx, 0});
    }
    return {pre_model, cache_model, post_model};
}

std::unique_lock<std::recursive_mutex> LayerExecutor::lock_execution() {
    return std::unique_lock(RuntimeContext::GetInstance().execution_mutex);
}


} // namespace simaai::llima
