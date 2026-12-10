#include "language/Gemma4UnifiedAttention.hpp"
#include "language/LayerExecutor.hpp"

namespace simaai::llima
{

    void LanguageModel::stage_unified_input(std::span<const uint32_t> ids,
                                            uint16_t begin,
                                            uint16_t end,
                                            const MediaLoader& media_loader)
    {
        auto& input  = get_buffer("input_embeds");
        auto* scales = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        input.clear(false);
        if (scales) { scales->clear(false); }
        const uint16_t valid_end = std::min<size_t>(end, ids.size());
        uint16_t at              = begin;
        auto gather_text_until   = [&](uint16_t next) {
            if (at < next) { gather_embedding_rows(ids.subspan(at, next - at), input, scales, at - begin); }
        };
        for (const auto& span : workspace_->media_spans)
        {
            if (span.end <= begin) { continue; }
            if (span.begin >= valid_end) { break; }
            if (!media_loader) { throw std::invalid_argument("Media tokens require image/audio inputs"); }
            const uint16_t first = std::max(begin, span.begin);
            const uint16_t last  = std::min(valid_end, span.end);
            gather_text_until(first);
            const uint32_t offset = first - begin, rows = last - first;
            const MlaBufferSlice values { &input, { offset, 0 }, { rows, cfg_.lm_cfg.hidden_size } };
            const MlaBufferSlice scale_rows { scales, { offset, 0 }, { rows, 1 } };
            media_loader(span, first - span.begin, values, scales ? &scale_rows : nullptr);
            at = last;
        }
        gather_text_until(valid_end);
        input.flush_cache();
        if (scales) { scales->flush_cache(); }
    }

    uint16_t LanguageModel::prepare_image_windows(std::span<const MediaSpan> spans)
    {
        const auto group          = cfg_.pipeline_cfg.input_token_group_size;
        workspace_->image_windows = gemma4_image_windows(spans, group);
        uint16_t rows             = group;
        for (const auto& [begin, end] : workspace_->image_windows)
        {
            if (end > cfg_.pipeline_cfg.max_num_tokens)
            {
                throw std::invalid_argument("Image window exceeds the compiled context");
            }
            rows = std::max<uint16_t>(rows, end - begin);
        }
        if (rows == group || rows <= workspace_->image_scratch_rows) { return rows; }

        // Invalidate before replacing the old buffers. If growth fails, retry every allocation.
        workspace_->image_scratch_rows = 0;
        const auto& attn               = cfg_.lm_cfg.attn_cfg;
        const auto dim =
            std::max(attn.get_head_dim(LayerType::FullAttention), attn.get_head_dim(LayerType::SlidingAttention));
        auto allocate = [&](const char* name, std::vector<size_t> shape, bool align = false) {
            define_buffer(name, shape, "bfloat16", align);
            get_buffer(name).allocate();
        };
        allocate("image_hidden", { rows, cfg_.lm_cfg.hidden_size }, true);
        allocate("image_queries", { static_cast<size_t>(rows) * attn.num_attention_heads * dim });
        if (get_cache_mask_size(LayerType::FullAttention, cfg_.pipeline_cfg.max_num_tokens, true) > group)
        {
            allocate("image_global_masks", { static_cast<size_t>(rows) * cfg_.pipeline_cfg.max_num_tokens });
        }
        allocate("image_sliding_masks",
                 { static_cast<size_t>(rows) * cfg_.get_prefill_cache_capacity(LayerType::SlidingAttention) });
        workspace_->image_scratch_rows = rows;
        return rows;
    }

    void LanguageModel::upload_image_attention_masks(uint16_t begin,
                                                     uint16_t valid_end,
                                                     std::optional<uint16_t> scratch_slot)
    {
        const auto group = cfg_.pipeline_cfg.input_token_group_size;
        for (const auto type : { LayerType::FullAttention, LayerType::SlidingAttention })
        {
            const bool sliding = type == LayerType::SlidingAttention;
            const auto stride  = cfg_.get_prefill_cache_capacity(type);
            uint16_t capacity;
            if (sliding)
            {
                capacity = gemma4_cache_view(begin, group, cfg_.pipeline_cfg.max_num_tokens,
                                             *cfg_.lm_cfg.attn_cfg.sliding_window, workspace_->media_spans)
                               .second;
            }
            else
            {
                const auto mask_size = get_cache_mask_size(type, begin + group, true);
                if (mask_size <= group) { continue; } // Causal mask is baked into this ELF.
                capacity = std::min<uint16_t>(round_up_to(begin + group, mask_size), stride);
            }
            const auto mask =
                gemma4_attention_mask(begin, group, get_cache_token_idx_begin(group, begin, type), capacity, valid_end,
                                      workspace_->media_spans, sliding ? *cfg_.lm_cfg.attn_cfg.sliding_window : 0);
            const auto name = scratch_slot ? (sliding ? "image_sliding_masks" : "image_global_masks") :
                                             (sliding ? "group_sliding_future_token_mask" : "group_future_token_mask");
            auto offset     = static_cast<size_t>(scratch_slot.value_or(0)) * group * stride;
            get_buffer(name).upload_raw(mask.data(), offset * sizeof(Eigen::bfloat16),
                                        mask.size() * sizeof(Eigen::bfloat16));
        }
    }

    uint32_t LanguageModel::run_image_window(uint16_t begin, uint16_t end, uint16_t prompt_length)
    {
        const auto group        = cfg_.pipeline_cfg.input_token_group_size;
        const uint16_t last_row = (prompt_length - 1 - begin) % group;
        const uint32_t hidden   = cfg_.lm_cfg.hidden_size;
        auto& hidden_rows       = get_buffer("image_hidden");
        auto& queries           = get_buffer("image_queries");
        auto* scales = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        for (uint16_t offset = 0; begin + offset < end; offset += group)
        {
            upload_image_attention_masks(begin + offset, std::min(end, prompt_length), offset / group);
        }

        for (uint8_t layer = 0; layer < cfg_.lm_cfg.num_hidden_layers; ++layer)
        {
            auto execution             = LayerExecutor::lock_execution();
            const auto type            = cfg_.lm_cfg.layer_types[layer];
            const bool sliding         = type == LayerType::SlidingAttention;
            const uint32_t query_width = cfg_.lm_cfg.attn_cfg.get_q_size(type);
            auto* residual             = layer == 0 ? &get_buffer("input_embeds") : &hidden_rows;
            const bool last_layer      = layer + 1 == cfg_.lm_cfg.num_hidden_layers;

            // Materialize all keys and values for this layer before any query reads
            // its image's future tokens across a group boundary.
            for (uint32_t row = 0; begin + row < end; row += group)
            {
                auto programs = LayerExecutor::bind_attention(*this, group, begin + row, layer, scales, row);
                LayerExecutor::Overrides input { { 0, { residual, { row, 0 }, { group, hidden } } } };
                LayerExecutor::Overrides output { { 0, { &queries, { row * query_width }, { group * query_width } } } };
                programs.pre.add_to_queue(&input, &output);
            }
            MlaModelWithBuffer::run_queue();
            if (request_control_->is_cancelled()) { return 0; }
            if (last_layer && end < prompt_length) { return 0; } // Later prompt groups only need this layer's KV.

            for (uint32_t row = last_layer ? end - begin - group : 0; begin + row < end; row += group)
            {
                const uint16_t position = begin + row;
                auto programs           = LayerExecutor::bind_attention(*this, group, position, layer, scales, row);
                LayerExecutor::Overrides cache_inputs {
                    { CachePorts::Query, { &queries, { row * query_width }, { group * query_width } } }
                };
                const auto key    = get_cache_model_key(group, position, layer);
                const auto& ports = workspace_->stages.cache_ports_by_key.at(key);
                if (ports.mask)
                {
                    const uint32_t stride = cfg_.get_prefill_cache_capacity(type);
                    const uint32_t width  = ports.get_context_width(key.aligned_position, group);
                    cache_inputs.emplace(*ports.mask, MlaBufferSlice { &get_buffer(sliding ? "image_sliding_masks" :
                                                                                             "image_global_masks"),
                                                                       { row * stride },
                                                                       { group * width } });
                }
                programs.cache.add_to_queue(&cache_inputs);
                if (last_layer)
                {
                    const auto window = LayerExecutor::make_logits_window(cfg_.lm_cfg, group, last_row);
                    auto inputs       = LayerExecutor::make_post_rows(*this, group, layer, position, window.first,
                                                                      window.width, residual, row);
                    programs.post.add_to_queue(&inputs);
                }
                else
                {
                    LayerExecutor::Overrides input { { 0, { residual, { row, 0 }, { group, hidden } } } };
                    LayerExecutor::Overrides output { { 0, { &hidden_rows, { row, 0 }, { group, hidden } } } };
                    programs.post.add_to_queue(&input, &output);
                }
            }
            MlaModelWithBuffer::run_queue();
            if (request_control_->is_cancelled()) { return 0; }
        }
        return read_step_token(group, last_row);
    }

} // namespace simaai::llima
