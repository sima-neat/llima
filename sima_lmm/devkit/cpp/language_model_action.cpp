#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <fmt/format.h>

#include "action_expert.hpp"
#include "language_model.hpp"

namespace simaai {
namespace llima {

void LanguageModel::_define_action_buffers() {
    if (!_cfg.pipeline_cfg.use_strided_kv_cache) {
        throw std::runtime_error("The action expert requires the strided KV cache");
    }
    const auto& action_cfg = _cfg.action_cfg.value();
    const auto& attn_cfg = _cfg.lm_cfg.attn_cfg;
    const size_t num_tokens = action_cfg.num_waypoints;
    define_buffer("action_features", {num_tokens, action_cfg.num_input_features()});
    // Layer inputs and outputs alternate between two buffers.
    define_buffer("action_hidden0", {num_tokens, action_cfg.hidden_size});
    define_buffer("action_hidden1", {num_tokens, action_cfg.hidden_size});
    define_buffer(
        "action_query", {attn_cfg.num_attention_heads, num_tokens, attn_cfg.head_dim}
    );
    define_buffer("action_attn", {num_tokens, attn_cfg.get_q_size("full_attention")});
    define_buffer("action_velocity", {num_tokens, action_cfg.action_dim});
    // Compact (num_tokens, context) attention mask of the selected cache model.
    define_buffer(
        "action_mask", {num_tokens * _cfg.pipeline_cfg.max_num_tokens}, "bfloat16", false
    );
}


void LanguageModel::_define_action_models() {
    const auto& action_cfg = _cfg.action_cfg.value();
    const auto& attn_cfg = _cfg.lm_cfg.attn_cfg;
    const bool quantize_kv_cache = _cfg.pipeline_cfg.quantize_kv_cache;
    const uint32_t num_tokens = action_cfg.num_waypoints;
    const uint32_t max_num_tokens = _cfg.pipeline_cfg.max_num_tokens;
    const uint32_t freq_dim = static_cast<uint32_t>(_global_freq_real->get_shape().back());
    const std::vector<uint32_t> kv_shape{attn_cfg.num_key_value_heads, max_num_tokens, attn_cfg.head_dim};
    const std::vector<uint32_t> scale_shape{attn_cfg.num_key_value_heads, max_num_tokens, 1};
    auto elf_path = [&](const std::string& part) {
        return _files->reserve(fmt::format(
            "elf_files/{}_n{}_{}_stage1_mla.elf", _cfg.action_model_name, num_tokens, part
        ));
    };
    // Per-layer K/V slices. Pre models are bound to the prefix rows and the shared cache models to
    // a layer at run time.
    const std::vector<uint32_t> origin{0, 0, 0};
    auto key_slices = [&](const AttentionBindingBuffers& buffers) {
        std::vector<MLABufferSlice> slices{MLABufferSlice{buffers.key, origin, kv_shape}};
        if (quantize_kv_cache)
            slices.emplace_back(buffers.key_scale, origin, scale_shape);
        return slices;
    };
    auto value_slices = [&](const AttentionBindingBuffers& buffers) {
        std::vector<MLABufferSlice> slices{MLABufferSlice{buffers.value, origin, kv_shape}};
        if (quantize_kv_cache)
            slices.emplace_back(buffers.value_scale, origin, scale_shape);
        return slices;
    };
    const MLABufferSlice query{
        &get_buffer("action_query"), {0, 0, 0},
        {attn_cfg.num_attention_heads, num_tokens, attn_cfg.head_dim}
    };
    const MLABufferSlice attn{
        &get_buffer("action_attn"), {0, 0}, {num_tokens, attn_cfg.get_q_size("full_attention")}
    };

    _action_in_model.emplace(
        elf_path("in"),
        std::vector<MLABufferSlice>{MLABufferSlice{&get_buffer("action_features")}},
        std::vector<MLABufferSlice>{MLABufferSlice{&get_buffer("action_hidden0")}}
    );
    const uint8_t num_layers = _cfg.lm_cfg.num_hidden_layers;
    for (uint8_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        auto* input = &get_buffer(fmt::format("action_hidden{}", layer_idx % 2));
        auto* output = layer_idx + 1 < num_layers
            ? &get_buffer(fmt::format("action_hidden{}", (layer_idx + 1) % 2))
            : &get_buffer("action_velocity");
        const auto& buffers = _attention_binding_buffers.at(layer_idx);
        std::vector<MLABufferSlice> pre_ofms{query};
        for (auto&& slices : {key_slices(buffers), value_slices(buffers)})
            pre_ofms.insert(pre_ofms.end(), slices.begin(), slices.end());
        _action_pre_model_map.emplace(
            layer_idx,
            MLAModelWithBuffer(
                elf_path(fmt::format("pre_layer{}", layer_idx)),
                {
                    MLABufferSlice{input},
                    MLABufferSlice{_global_freq_real, {0, 0}, {num_tokens, freq_dim}},
                    MLABufferSlice{_global_freq_imag, {0, 0}, {num_tokens, freq_dim}},
                },
                pre_ofms
            )
        );
        _action_post_model_map.emplace(
            layer_idx,
            MLAModelWithBuffer(
                elf_path(fmt::format("post_layer{}", layer_idx)),
                {MLABufferSlice{input}, attn},
                {MLABufferSlice{output}}
            )
        );
    }
    // Input order: query, keys, key scales, mask, values, value scales.
    const auto& layer0 = _attention_binding_buffers.at(0);
    for (uint32_t context = action_cfg.cache_bucket_size; context <= max_num_tokens;
         context += action_cfg.cache_bucket_size) {
        std::vector<MLABufferSlice> ifms{query};
        const auto keys = key_slices(layer0);
        ifms.insert(ifms.end(), keys.begin(), keys.end());
        ifms.emplace_back(
            &get_buffer("action_mask"), std::vector<uint32_t>{0},
            std::vector<uint32_t>{num_tokens * context}
        );
        const auto values = value_slices(layer0);
        ifms.insert(ifms.end(), values.begin(), values.end());
        _action_cache_model_map.emplace(
            static_cast<uint16_t>(context),
            MLAModelWithBuffer(elf_path(fmt::format("cache_ctx{}", context)), ifms, {attn})
        );
    }
}


void LanguageModel::_upload_action_mask(uint16_t prefix_length, uint16_t context) {
    const auto mask = action_attention_mask(
        _cfg.action_cfg.value().num_waypoints, prefix_length, context
    );
    get_buffer("action_mask").upload_raw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
}


void LanguageModel::_queue_action_step(uint16_t prefix_length, MLAModelWithBuffer& cache_model) {
    const bool quantize_kv_cache = _cfg.pipeline_cfg.quantize_kv_cache;
    _action_in_model->add_to_queue();
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        const auto& buffers = _attention_binding_buffers.at(layer_idx);
        // The action tokens' K/V go right after the prefix, with the matching RoPE rows.
        auto& pre_model = _action_pre_model_map.at(layer_idx);
        pre_model._bind_ifm(1, _global_freq_real, {prefix_length, 0});
        pre_model._bind_ifm(2, _global_freq_imag, {prefix_length, 0});
        uint8_t ofm_idx = 1;
        pre_model._bind_ofm(ofm_idx++, buffers.key, {0, prefix_length, 0});
        if (quantize_kv_cache)
            pre_model._bind_ofm(ofm_idx++, buffers.key_scale, {0, prefix_length, 0});
        pre_model._bind_ofm(ofm_idx++, buffers.value, {0, prefix_length, 0});
        if (quantize_kv_cache)
            pre_model._bind_ofm(ofm_idx, buffers.value_scale, {0, prefix_length, 0});
        pre_model.add_to_queue();

        // The cache model is shared by all layers.
        uint8_t ifm_idx = 1;
        cache_model._bind_ifm(ifm_idx++, buffers.key, {0, 0, 0});
        if (quantize_kv_cache)
            cache_model._bind_ifm(ifm_idx++, buffers.key_scale, {0, 0, 0});
        ++ifm_idx;  // Mask.
        cache_model._bind_ifm(ifm_idx++, buffers.value, {0, 0, 0});
        if (quantize_kv_cache)
            cache_model._bind_ifm(ifm_idx, buffers.value_scale, {0, 0, 0});
        cache_model.add_to_queue();

        _action_post_model_map.at(layer_idx).add_to_queue();
    }
}


std::vector<float> LanguageModel::run_action_expert(
    std::span<const float> noise, std::optional<uint16_t> num_steps_opt
) {
    if (!has_action_expert()) {
        throw std::runtime_error("The model has no action expert");
    }
    const auto& action_cfg = _cfg.action_cfg.value();
    const uint16_t num_steps = num_steps_opt.value_or(action_cfg.num_inference_steps);
    if (num_steps == 0) {
        throw std::invalid_argument("The action expert needs at least one Euler step");
    }
    const uint16_t num_tokens = action_cfg.num_waypoints;
    const size_t num_values = static_cast<size_t>(num_tokens) * action_cfg.action_dim;
    if (noise.size() != num_values) {
        throw std::invalid_argument(fmt::format(
            "The action noise has {} values; the expert needs {} ({} x {})",
            noise.size(), num_values, num_tokens, action_cfg.action_dim
        ));
    }
    if (_last_stop_token_id != action_cfg.anchor_token_id) {
        throw std::runtime_error(fmt::format(
            "The action expert needs a generation that stopped at its anchor token {}",
            action_cfg.anchor_token_id
        ));
    }

    // Generation stops without feeding the anchor. Cache it: the action tokens attend to it.
    const uint16_t anchor_idx = static_cast<uint16_t>(_cached_token_ids.size());
    const uint16_t prefix_length = anchor_idx + 1;
    const uint16_t context = action_cfg.cache_context_length(
        prefix_length, _cfg.pipeline_cfg.max_num_tokens
    );
    ChronoTimer timer(true);
    run_model_once(1, anchor_idx, anchor_idx, action_cfg.anchor_token_id);
    _cached_token_ids.push_back(action_cfg.anchor_token_id);
    _last_stop_token_id.reset();
    const auto anchor_duration = timer.stop(true);

    _upload_action_mask(prefix_length, context);
    auto& cache_model = _action_cache_model_map.at(context);
    std::vector<float> actions(noise.begin(), noise.end());
    std::vector<Eigen::bfloat16> features(
        static_cast<size_t>(num_tokens) * action_cfg.num_input_features()
    );
    std::vector<Eigen::bfloat16> velocity(num_values);
    for (uint16_t step = 0; step < num_steps; ++step) {
        const float t = static_cast<float>(step) / num_steps;
        const float dt = static_cast<float>(step + 1) / num_steps - t;
        action_fourier_features(actions, action_cfg.action_dim, t, action_cfg.fourier_freqs, features);
        get_buffer("action_features").upload(features.data());
        _queue_action_step(prefix_length, cache_model);
        MLAModelWithBuffer::run_queue();
        get_buffer("action_velocity").download(velocity.data());
        for (size_t i = 0; i < num_values; ++i)
            actions[i] += dt * static_cast<float>(velocity[i]);
    }
    _logger->info(
        "Action expert: {}-token prefix, cache context {}, anchor {:.3f} s, {} steps {:.3f} s",
        prefix_length, context, anchor_duration, num_steps, timer.stop()
    );
    return actions;
}


}
}
