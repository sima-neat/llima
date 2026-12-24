#include "language/Gemma4UnifiedAttention.hpp"
#include "language/LayerExecutor.hpp"

namespace simaai::llima
{

    void LanguageModel::prepare_image_attention(std::span<const MediaSpan> spans, size_t prompt_length)
    {
        const auto group   = cfg_.pipeline_cfg.input_token_group_size;
        const auto context = cfg_.pipeline_cfg.max_num_tokens;
        const auto window  = cfg_.lm_cfg.attn_cfg.sliding_window.value();
        workspace_->media_spans.assign(spans.begin(), spans.end());
        workspace_->image_windows = gemma4_image_windows(spans, group);

        // Mask upload, ELF selection and KV binding share the same view for each prompt group.
        auto& views = workspace_->sliding_cache_views;
        views.clear();
        for (size_t begin = 0; begin < prompt_length; begin += group)
        {
            views.push_back(gemma4_cache_view(begin, group, context, window, spans));
        }

        uint16_t rows = group;
        for (const auto& [begin, end] : workspace_->image_windows)
        {
            if (end > context) { throw std::invalid_argument("Image window exceeds the compiled context"); }
            rows = std::max<uint16_t>(rows, end - begin);
        }
        if (rows == group || rows <= workspace_->image_scratch_rows) { return; }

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
    }

    void LanguageModel::upload_image_attention_masks(uint16_t begin,
                                                     uint16_t valid_end,
                                                     std::optional<uint16_t> scratch_slot)
    {
        const auto group = cfg_.pipeline_cfg.input_token_group_size;
        auto upload      = [&](const char* name, CacheView keys, uint16_t window, uint16_t stride) {
            const auto mask     = gemma4_attention_mask(begin, group, keys, valid_end, workspace_->media_spans, window);
            const size_t offset = static_cast<size_t>(scratch_slot.value_or(0)) * group * stride;
            get_buffer(name).upload_raw(mask.data(), offset * sizeof(Eigen::bfloat16),
                                             mask.size() * sizeof(Eigen::bfloat16));
        };

        upload(scratch_slot ? "image_sliding_masks" : "group_sliding_future_token_mask",
               workspace_->sliding_cache_views.at(begin / group), cfg_.lm_cfg.attn_cfg.sliding_window.value(),
               cfg_.get_prefill_cache_capacity(LayerType::SlidingAttention));

        // Small global attention programs already contain a causal mask.
        const auto mask_size = get_cache_mask_size(LayerType::FullAttention, begin + group, true);
        if (mask_size <= group) { return; }
        const auto context  = cfg_.pipeline_cfg.max_num_tokens;
        const auto capacity = std::min<uint16_t>(round_up_to(begin + group, mask_size), context);
        upload(scratch_slot ? "image_global_masks" : "group_future_token_mask", { 0, capacity }, 0, context);
    }

    uint32_t LanguageModel::run_image_window(uint16_t begin, uint16_t end, uint16_t prompt_length)
    {
        const auto group        = cfg_.pipeline_cfg.input_token_group_size;
        const uint16_t last_row = (prompt_length - 1 - begin) % group;
        const uint32_t hidden   = cfg_.lm_cfg.hidden_size;
        auto& hidden_rows       = get_buffer("image_hidden");
        auto& queries           = get_buffer("image_queries");
        const auto input        = prompt_input(end - begin, begin);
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
            // The prompt uses absolute rows. Later layers reuse window-local scratch.
            auto* residual                = layer == 0 ? input.values : &hidden_rows;
            const uint32_t residual_begin = layer == 0 ? input.row : 0;
            const bool last_layer         = layer + 1 == cfg_.lm_cfg.num_hidden_layers;

            // Materialize all keys and values for this layer before any query reads
            // its image's future tokens across a group boundary.
            for (uint32_t row = 0; begin + row < end; row += group)
            {
                auto programs =
                    LayerExecutor::bind_attention(*this, group, begin + row, layer, input.scales, input.row + row);
                LayerExecutor::Overrides residual_input {
                    { 0, { residual, { residual_begin + row, 0 }, { group, hidden } } }
                };
                LayerExecutor::Overrides output { { 0, { &queries, { row * query_width }, { group * query_width } } } };
                programs.pre.add_to_queue(&residual_input, &output);
            }
            MlaModelWithBuffer::run_queue();
            if (request_control_->is_cancelled()) { return 0; }
            if (last_layer && end < prompt_length) { return 0; } // Later prompt groups only need this layer's KV.

            for (uint32_t row = last_layer ? end - begin - group : 0; begin + row < end; row += group)
            {
                const uint16_t position = begin + row;
                auto programs =
                    LayerExecutor::bind_attention(*this, group, position, layer, input.scales, input.row + row);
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
                                                                      window.width, residual, residual_begin + row);
                    programs.post.add_to_queue(&inputs);
                }
                else
                {
                    LayerExecutor::Overrides residual_input {
                        { 0, { residual, { residual_begin + row, 0 }, { group, hidden } } }
                    };
                    LayerExecutor::Overrides output { { 0, { &hidden_rows, { row, 0 }, { group, hidden } } } };
                    programs.post.add_to_queue(&residual_input, &output);
                }
            }
            MlaModelWithBuffer::run_queue();
            if (request_control_->is_cancelled()) { return 0; }
        }
        return read_step_token(group, last_row);
    }

} // namespace simaai::llima
