#include <numeric>
#include <stdexcept>

#include <fmt/format.h>

#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"
#include "language/PrefixCheck.hpp"
#include "language/RopeUtils.hpp"

namespace simaai::llima
{

    void LanguageModel::validate_prefix_config() const
    {
        validate_prefix_backbone(cfg_);
    }


    std::map<uint8_t, MlaBufferSlice> LanguageModel::make_prefix_image_outputs(uint32_t row)
    {
        const uint32_t rows   = cfg_.mm_cfg.value().mm_tokens_per_image;
        const uint32_t hidden = cfg_.lm_cfg.hidden_size;
        std::map<uint8_t, MlaBufferSlice> outputs;
        outputs.try_emplace(0, &get_buffer("input_embeds"), std::vector<uint32_t> { row, 0 },
                            std::vector<uint32_t> { rows, hidden });
        uint8_t port = 1;
        if (cfg_.pipeline_cfg.quantize_embeddings)
        {
            outputs.try_emplace(port++, &get_buffer("input_embedding_scales"), std::vector<uint32_t> { row, 0 },
                                std::vector<uint32_t> { rows, 1 });
        }
        for (size_t i = 0; i < cfg_.vm_cfg.value().deepstack_visual_indexes.size(); ++i)
        {
            outputs.try_emplace(port++, &get_buffer(fmt::format("deepstack_feature_l{}_active_cache", i)),
                                std::vector<uint32_t> { row, 0 }, std::vector<uint32_t> { rows, hidden });
        }
        return outputs;
    }


    void LanguageModel::write_prefix_embeddings(std::span<const uint32_t> ids, uint16_t row)
    {
        auto* scales = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        gather_embedding_rows(ids, get_buffer("input_embeds"), scales, row);
    }


    LanguageModel::PrefixMaskView LanguageModel::map_prefix_mask()
    {
        auto& mask = get_buffer("prefix_attention_mask");
        return { { static_cast<std::byte*>(mask.get_virtual_addr()), mask.get_allocation_size() },
                 mask.get_buf_len(std::vector<uint32_t> { 1, get_prefix_width() }) };
    }


    void LanguageModel::flush_prefix_mask()
    {
        get_buffer("prefix_attention_mask").flush_cache();
    }


    void LanguageModel::queue_prefix(const PrefixInputs& inputs)
    {
        request_control_->require_active_request();
        const uint16_t width = get_prefix_width();
        if ((!inputs.valid.empty() && inputs.valid.size() != width)
            || (!inputs.image.empty() && inputs.image.size() != width))
        {
            throw std::invalid_argument(fmt::format("Prefix row flags must cover {} rows", width));
        }

        auto& values = get_buffer("input_embeds");
        auto* scales = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        gather_embedding_rows(inputs.token_ids, values, scales, inputs.token_row);
        if (!inputs.valid.empty())
        {
            auto& real = get_buffer("prefix_freq_real");
            auto& imag = get_buffer("prefix_freq_imag");
            if (cfg_.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope")
            {
                const auto rows = make_prefix_mrope(cfg_, assets_->master_rope_table, inputs.valid, inputs.image);
                std::vector<int32_t> identity(width);
                std::iota(identity.begin(), identity.end(), 0);
                upload_rope_rows(rows, identity, width, real, imag);
            }
            else
            {
                upload_rope_rows(assets_->global_freq_host, make_prefix_positions(inputs.valid), width, real, imag);
            }
        }

        for (uint8_t layer = 0; layer < cfg_.lm_cfg.num_hidden_layers; ++layer)
        {
            LayerExecutor::Overrides layer_inputs;
            if (layer == 0)
            {
                layer_inputs.emplace(0, MlaBufferSlice { &values, { 0, 0 }, { width, cfg_.lm_cfg.hidden_size } });
            }
            if (!is_prefix_kv_only_layer(layer))
            {
                LayerExecutor::queue_layer(*this, width, 0, layer, scales, 0,
                                           { .input = &layer_inputs, .post_input = &layer_inputs });
                continue;
            }
            // The last layer of a K/V-only prefix has no cache or post program.
            if (uses_pre_embedding_scale(layer))
            {
                throw std::runtime_error("A K/V-only prefix needs at least two layers with quantized embeddings");
            }
            auto& pre = workspace_->stages.pre.at({ width, layer });
            LayerExecutor::bind_attention_inputs(*this, pre, pre, layer, scales, 0, 0);
            LayerExecutor::bind_kv_outputs(*this, pre, layer, 0);
            pre.add_to_queue(&layer_inputs);
        }
    }

} // namespace simaai::llima
