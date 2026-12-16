#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "language_model.hpp"

namespace simaai {
namespace llima {


void LanguageModel::_define_model(
    const std::string& model_type,
    const LanguageModelMapKey& key,
    const std::filesystem::path& model_path,
    const std::vector<MLABufferSlice>& ifms,
    const std::vector<MLABufferSlice>& ofms
) {
    LanguageModelMap& map = get_model_map(model_type);
    map.emplace(key, MLAModelWithBuffer(model_path, ifms, ofms));
}


void LanguageModel::_define_attn_models_iter(
    uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx
) {
    const LanguageModelMapKey pre_post_key{num_tokens, layer_idx, 0};
    const LanguageModelMapKey cache_key = _get_cache_model_key(
        num_tokens, token_idx, layer_idx
    );
    const bool define_pre = !_pre_model_map.contains(pre_post_key);
    const bool define_cache = !_cache_model_map.contains(cache_key);
    const auto& post_model_map = _cfg.lm_cfg.is_moe() ? _router_model_map : _post_model_map;
    const bool define_post = !post_model_map.contains(pre_post_key);
    if (!define_pre && !define_cache && !define_post) {
        return;
    }

    const auto& layer_type = _cfg.lm_cfg.layer_types[layer_idx];
    const auto kv_source_layer = _cfg.lm_cfg.get_kv_source_layer(layer_idx);
    const auto& kv_layer_type = _cfg.lm_cfg.layer_types[kv_source_layer];
    const std::string freq_prefix = layer_type == "sliding_attention" ? "local" : "global";
    const uint16_t cache_token_idx_begin = _get_cache_token_idx_begin(
        num_tokens, token_idx, layer_type
    );

    // Pre model.
    std::vector<uint32_t> pre_kv_cache_shape;
    std::vector<uint32_t> pre_kv_cache_offset;
    if (_cfg.pipeline_cfg.use_strided_kv_cache) {
        pre_kv_cache_offset = {0, token_idx, 0};
        pre_kv_cache_shape = {
            _cfg.lm_cfg.attn_cfg.num_key_value_heads,
            _cfg.pipeline_cfg.max_num_tokens,
            _cfg.lm_cfg.attn_cfg.get_head_dim(layer_type)
        };
    } else {
        pre_kv_cache_offset = {token_idx, 0};
        pre_kv_cache_shape = {num_tokens, _cfg.lm_cfg.attn_cfg.get_kv_size(layer_type)};
    }

    // Draft pre takes an extra IFM (buffer1a) for the FC fusion output / target hidden state.
    const bool is_draft = _cfg.lm_cfg.is_speculative_draft();
    const bool is_eagle3_draft = _cfg.lm_cfg.is_eagle3_draft();
    const bool is_gemma4_mtp_draft = _cfg.lm_cfg.is_gemma4_mtp_draft();
    const bool pre_uses_embedding_scale = (
        _cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !is_gemma4_mtp_draft
    );
    const bool post_uses_embedding_scale = pre_uses_embedding_scale && !is_eagle3_draft;

    std::vector<MLABufferSlice> pre_ifms;
    std::vector<MLABufferSlice> pre_ofms;
    if (layer_idx) {
        pre_ifms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
        );
        if (is_eagle3_draft) {
            pre_ifms.emplace_back(
                MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1a", num_tokens))}
            );
        }
    } else {
        pre_ifms.emplace_back(MLABufferSlice{});
        if (pre_uses_embedding_scale) {
            pre_ifms.emplace_back(
                MLABufferSlice{nullptr, {0, 0}, {num_tokens, 1}}
            );
        }
        if (is_eagle3_draft) {
            pre_ifms.emplace_back(MLABufferSlice{});
        }
    }
    auto buf_name = fmt::format("{}_freq_real", freq_prefix);
    pre_ifms.emplace_back(
        MLABufferSlice{
            &get_buffer(buf_name),
            {token_idx, 0},
            {num_tokens, (uint32_t)get_buffer(buf_name).get_shape().back()}
        }
    );
    buf_name = fmt::format("{}_freq_imag", freq_prefix);
    pre_ifms.emplace_back(
        MLABufferSlice{
            &get_buffer(buf_name),
            {token_idx, 0},
            {num_tokens, (uint32_t)get_buffer(buf_name).get_shape().back()}
        }
    );
    pre_ofms.emplace_back(
        MLABufferSlice{
            &get_buffer(fmt::format("n{}_buffer2", num_tokens)),
            {0, 0, 0},
            {
                _cfg.lm_cfg.attn_cfg.num_attention_heads,
                num_tokens,
                _cfg.lm_cfg.attn_cfg.get_head_dim(layer_type)
            }
        }
    );
    if (!_cfg.lm_cfg.is_kv_shared_layer(layer_idx)) {
        pre_ofms.emplace_back(
            MLABufferSlice(
                &get_buffer(fmt::format("cache_key_l{}", layer_idx)),
                pre_kv_cache_offset,
                pre_kv_cache_shape
            )
        );
        if (_cfg.pipeline_cfg.quantize_kv_cache) {
            pre_ofms.emplace_back(
                MLABufferSlice(
                    &get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                    {0, token_idx, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, _cfg.pipeline_cfg.max_num_tokens, 1}
                )
            );
        }
        pre_ofms.emplace_back(
            MLABufferSlice(
                &get_buffer(fmt::format("cache_val_l{}", layer_idx)),
                pre_kv_cache_offset,
                pre_kv_cache_shape
            )
        );
        if (_cfg.pipeline_cfg.quantize_kv_cache) {
            pre_ofms.emplace_back(
                MLABufferSlice(
                    &get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                    {0, token_idx, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, _cfg.pipeline_cfg.max_num_tokens, 1}
                )
            );
        }
    }
    if (_cfg.lm_cfg.attn_cfg.attn_output_gate) {
        pre_ofms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer_gate", num_tokens))}
        );
    }
    if (define_pre) {
        _define_model(
            "pre",
            pre_post_key,
            _get_elf_path_pre(num_tokens, layer_idx),
            pre_ifms,
            pre_ofms
        );
    }

    // Cache model.
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    const uint16_t eff_token_idx = token_idx - cache_token_idx_begin;
    const uint16_t eff_num_cached_tokens = token_idx + num_tokens - cache_token_idx_begin;
    const bool is_single_model = num_tokens == single_num_tokens;
    const bool use_sliding_cache = std::get<1>(cache_key) != 0;
    const std::string_view cache_layer_type = (
        use_sliding_cache ? "sliding_attention" : "full_attention"
    );
    const uint16_t cache_mask_size = _get_cache_mask_size(
        cache_layer_type, eff_num_cached_tokens, !is_single_model
    );
    const bool use_single_future_token_mask = (
        is_single_model && cache_mask_size > 1
    );
    const bool use_group_future_token_mask = (
        !is_single_model
        && cache_mask_size > num_tokens
    );
    const uint16_t aligned_eff_token_idx = std::get<2>(cache_key);
    const uint16_t aligned_eff_num_cached_tokens = use_single_future_token_mask
        ? aligned_eff_token_idx + 1
        : aligned_eff_token_idx + num_tokens;
    std::vector<uint32_t> cache_kv_cache_shape;
    std::vector<uint32_t> cache_kv_cache_offset;
    if (_cfg.pipeline_cfg.use_strided_kv_cache) {
        cache_kv_cache_offset = {0, cache_token_idx_begin, 0};
        cache_kv_cache_shape = {
            _cfg.lm_cfg.attn_cfg.num_key_value_heads,
            _cfg.pipeline_cfg.max_num_tokens,
            _cfg.lm_cfg.attn_cfg.get_head_dim(kv_layer_type)
        };
    } else {
        cache_kv_cache_offset = {cache_token_idx_begin, 0};
        cache_kv_cache_shape = {
            aligned_eff_num_cached_tokens,
            _cfg.lm_cfg.attn_cfg.get_kv_size(kv_layer_type)
        };
    }

    std::vector<MLABufferSlice> cache_ifms{
        MLABufferSlice{
            &get_buffer(fmt::format("n{}_buffer2", num_tokens)),
            {0, 0, 0},
            {
                _cfg.lm_cfg.attn_cfg.num_attention_heads,
                num_tokens,
                _cfg.lm_cfg.attn_cfg.get_head_dim(layer_type)
            }
        },
        is_gemma4_mtp_draft && _cfg.lm_cfg.is_kv_shared_layer(layer_idx)
            ? MLABufferSlice{}
            : MLABufferSlice{
                &get_buffer(fmt::format("cache_key_l{}", kv_source_layer)),
                cache_kv_cache_offset,
                cache_kv_cache_shape
            },
    };
    if (_cfg.pipeline_cfg.quantize_kv_cache) {
        cache_ifms.emplace_back(
            is_gemma4_mtp_draft && _cfg.lm_cfg.is_kv_shared_layer(layer_idx)
                ? MLABufferSlice{}
                : MLABufferSlice{
                    &get_buffer(fmt::format("cache_key_scale_l{}", kv_source_layer)),
                    {0, cache_token_idx_begin, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, _cfg.pipeline_cfg.max_num_tokens, 1}
                }
        );
    }

    if (use_group_future_token_mask) {
        cache_ifms.emplace_back(
            MLABufferSlice{
                &get_buffer(
                    cache_layer_type == "sliding_attention"
                        ? "group_sliding_future_token_mask"
                        : "group_future_token_mask"
                ),
                {0},
                {static_cast<uint32_t>(num_tokens) * aligned_eff_num_cached_tokens}
            }
        );
    } else if (use_single_future_token_mask) {
        if (_cfg.lm_cfg.is_spec_decode()) {
            // Shift the col begin to cache_token_idx_begin so that buffer col
            // p ↔ K-row p for any layer type: full (cache_token_idx_begin = 0)
            // reads cols [0, aligned_eff); sliding reads
            // [cache_token_idx_begin, cache_token_idx_begin + aligned_eff).
            // The mask data layout (col c = mask for K[c]) is the same for
            // both, so no second buffer or layout change is needed.
            cache_ifms.emplace_back(
                MLABufferSlice{
                    &get_buffer("future_token_mask"),
                    {0, cache_token_idx_begin},
                    {num_tokens, aligned_eff_num_cached_tokens}
                }
            );
        } else {
            cache_ifms.emplace_back(
                MLABufferSlice{
                    &get_buffer("future_token_mask"),
                    {(uint32_t)_cfg.pipeline_cfg.max_num_tokens - eff_num_cached_tokens},
                    {aligned_eff_num_cached_tokens}
                }
            );
        }
    }
    // gpt_oss attention sinks slot, right before cached_values (rebound per layer at runtime).
    if (_cfg.lm_cfg.uses_attention_sinks()) {
        cache_ifms.emplace_back(
            MLABufferSlice{
                &get_buffer(fmt::format("sinks_l{}", layer_idx)),
                {0, 0},
                {num_tokens, _cfg.lm_cfg.attn_cfg.num_attention_heads}
            }
        );
    }
    cache_ifms.emplace_back(
        is_gemma4_mtp_draft && _cfg.lm_cfg.is_kv_shared_layer(layer_idx)
            ? MLABufferSlice{}
            : MLABufferSlice{
                &get_buffer(fmt::format("cache_val_l{}", kv_source_layer)),
                cache_kv_cache_offset,
                cache_kv_cache_shape
            }
    );
    if (_cfg.pipeline_cfg.quantize_kv_cache) {
        cache_ifms.emplace_back(
            is_gemma4_mtp_draft && _cfg.lm_cfg.is_kv_shared_layer(layer_idx)
                ? MLABufferSlice{}
                : MLABufferSlice{
                    &get_buffer(fmt::format("cache_val_scale_l{}", kv_source_layer)),
                    {0, cache_token_idx_begin, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, _cfg.pipeline_cfg.max_num_tokens, 1}
                }
        );
    }
    std::vector<MLABufferSlice> cache_ofms{
        MLABufferSlice{
            &get_buffer(fmt::format("n{}_buffer3", num_tokens)),
            {0, 0},
            {num_tokens, _cfg.lm_cfg.attn_cfg.get_q_size(layer_type)}
        }
    };
    if (define_cache) {
        _define_model(
            "cache",
            cache_key,
            _get_elf_path_cache(num_tokens, aligned_eff_token_idx, use_sliding_cache),
            cache_ifms,
            cache_ofms
        );
    }

    if (!define_post) {
        return;
    }

    // Draft post consumes the BF16 FC-fused hidden state. Target post consumes the same
    // embedding input as pre and therefore also needs its per-row scale.
    const size_t pre_hidden_state_idx = 1 + static_cast<size_t>(pre_uses_embedding_scale);
    std::vector<MLABufferSlice> post_ifms{
        is_eagle3_draft ? pre_ifms[pre_hidden_state_idx] : pre_ifms[0]
    };
    if (post_uses_embedding_scale) {
        post_ifms.emplace_back(
            MLABufferSlice{nullptr, {0, 0}, {num_tokens, 1}}
        );
    }
    const size_t post_self_attn_idx = post_ifms.size();
    post_ifms.emplace_back(cache_ofms[0]);
    const bool is_group_model = (
        _use_group_token_models
        && num_tokens == _cfg.pipeline_cfg.input_token_group_size
    );
    const bool use_single_post_for_target_group = (
        _cfg.lm_cfg.is_spec_decode()
        && !is_draft
        && is_group_model
        && num_tokens != single_num_tokens
        && layer_idx == _cfg.lm_cfg.num_hidden_layers - 1
    );
    if (use_single_post_for_target_group) {
        post_ifms[0] = MLABufferSlice{
            post_ifms[0].get_buf_ptr(),
            {0, 0},
            {single_num_tokens, _cfg.lm_cfg.hidden_size}
        };
        post_ifms[post_self_attn_idx] = MLABufferSlice{
            post_ifms[post_self_attn_idx].get_buf_ptr(),
            {0, 0},
            {single_num_tokens, _cfg.lm_cfg.attn_cfg.get_q_size(layer_type)}
        };
    }
    if (_uses_per_layer_inputs()) {
        post_ifms.emplace_back(
            MLABufferSlice{
                &get_buffer(fmt::format("n{}_per_layer_input", num_tokens)),
                std::vector<uint32_t>{static_cast<uint32_t>(layer_idx) * num_tokens, 0},
                std::vector<uint32_t>{
                    use_single_post_for_target_group ? single_num_tokens : num_tokens,
                    _cfg.lm_cfg.hidden_size_per_layer_input
                }
            }
        );
    }
    if (_cfg.lm_cfg.attn_cfg.attn_output_gate) {
        post_ifms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer_gate", num_tokens))}
        );
    }
    if (
        _cfg.vm_cfg.has_value()
        && layer_idx < _cfg.vm_cfg.value().deepstack_visual_indexes.size()
        && num_tokens > 1
    ) {
        buf_name = fmt::format("deepstack_feature_l{}_cache", layer_idx);
        post_ifms.emplace_back(
            MLABufferSlice{
                &get_buffer(buf_name),
                {token_idx, 0},
                {
                    use_single_post_for_target_group ? single_num_tokens : num_tokens,
                    (uint32_t)get_buffer(buf_name).get_shape().back()
                }
            }
        );
    }
    std::vector<MLABufferSlice> post_ofms;
    std::string post_elf_path;
    if (layer_idx < _cfg.lm_cfg.num_hidden_layers - 1) {
        post_ofms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
        );
        post_elf_path = _get_elf_path_post(num_tokens, layer_idx);
    } else {
        // Target speculative prefill only needs the final valid prompt row's
        // logits, so reuse the n16 verification post instead of loading n128.
        const uint16_t post_num_tokens = use_single_post_for_target_group
            ? single_num_tokens
            : (_cfg.lm_cfg.is_spec_decode() ? num_tokens : 1);
        post_elf_path = _get_elf_path_post(post_num_tokens, layer_idx);

        if (_cfg.lm_cfg.lm_head_num_splits == 1) {
            const std::string buf_name = _cfg.lm_cfg.is_spec_decode()
                ? fmt::format("n{}_buffer4", post_num_tokens)
                : std::string("n1_buffer4");
            post_ofms.emplace_back(MLABufferSlice{&get_buffer(buf_name)});
        } else {
            const auto lm_head_output_size = _cfg.lm_cfg.get_lm_head_output_size();
            const auto& split_dim = _cfg.lm_cfg.lm_head_split_dim;

            if (_cfg.lm_cfg.is_spec_decode()) {
                uint32_t i = 0;
                for (uint32_t split_begin = 0;
                     split_begin < lm_head_output_size;
                     split_begin += split_dim, ++i)
                {
                    post_ofms.emplace_back(
                        MLABufferSlice{
                            &get_buffer(fmt::format("n{}_lm_split{}", post_num_tokens, i))
                        }
                    );
                }
            } else {
                for (uint32_t split_begin = 0;
                     split_begin < lm_head_output_size;
                     split_begin += split_dim)
                {
                    auto split_size = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                    post_ofms.emplace_back(
                        MLABufferSlice{&get_buffer("n1_buffer4"), {split_begin}, {split_size}}
                    );
                }
            }
        }

        if (
            _cfg.lm_cfg.speculative_decoding_cfg
            && _cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings
        ) {
            post_ofms.emplace_back(
                MLABufferSlice{
                    &get_buffer(fmt::format(
                        "n{}_gemma4_mtp_centroid_logits", post_num_tokens
                    ))
                }
            );
        }

        if (_cfg.lm_cfg.is_gemma4_mtp_target()) {
            post_ofms.emplace_back(
                MLABufferSlice{
                    &get_buffer(fmt::format("n{}_target_hidden_states", post_num_tokens))
                }
            );
        }

        // Draft post produces an additional output: hidden states for next iteration.
        if (is_eagle3_draft || is_gemma4_mtp_draft) {
            post_ofms.emplace_back(
                MLABufferSlice{&get_buffer(fmt::format("n{}_buffer5", num_tokens))}
            );
        }
    }
    if (_cfg.lm_cfg.is_moe()) {
        _define_moe_post_models(num_tokens, layer_idx, post_ifms, post_ofms);
    } else {
        _define_model("post", pre_post_key, post_elf_path, post_ifms, post_ofms);
    }
}


void LanguageModel::_define_moe_post_models(
    uint16_t num_tokens, uint8_t layer_idx,
    const std::vector<MLABufferSlice>& post_ifms,
    const std::vector<MLABufferSlice>& post_ofms
) {
    if (_cfg.lm_cfg.is_streamed_moe()) {
        _define_streamed_moe_models(num_tokens, layer_idx, post_ifms, post_ofms);
        return;
    }
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t num_experts = moe.num_experts;
    const uint16_t top_k = moe.num_experts_per_tok;
    const bool is_last = (layer_idx == _cfg.lm_cfg.num_hidden_layers - 1);

    // Last layer runs single-token (n1 ELFs/buffers), like the dense post.
    const uint16_t moe_nt = (is_last && !_cfg.lm_cfg.is_spec_decode()) ? 1 : num_tokens;

    // The router consumes the same residual, embedding scales and attention as dense post.
    std::vector<MLABufferSlice> router_ofms{
        MLABufferSlice{&get_buffer(fmt::format("n{}_router_values", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_router_indices", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_residual", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_norm_hidden", moe_nt))},
    };
    const LanguageModelMapKey model_key{num_tokens, layer_idx, 0};
    _define_model(
        "router", model_key, _get_elf_path_router(moe_nt, layer_idx), post_ifms, router_ofms
    );

    // Experts consume norm(h), scaled by their routing-weight column (runtime runs the top-k).
    for (uint16_t e = 0; e < num_experts; ++e) {
        std::vector<MLABufferSlice> expert_ifms{
            MLABufferSlice{&get_buffer(fmt::format("n{}_norm_hidden", moe_nt))},
            MLABufferSlice{&get_buffer(fmt::format("n{}_router_weights", moe_nt))},
        };
        // Decode always overrides OFM 0 with the selected combine slot when queuing.
        const uint16_t output_slot = moe_nt == 1 ? 0 : e;
        std::vector<MLABufferSlice> expert_ofms{
            MLABufferSlice{&get_buffer(fmt::format("n{}_expert{}", moe_nt, output_slot))},
        };
        LanguageModelMapKey expert_key{num_tokens, layer_idx, e};
        _define_model(
            "expert", expert_key, _get_elf_path_expert(moe_nt, layer_idx, e),
            expert_ifms, expert_ofms
        );
    }

    // Weighted sum of the routing-weighted expert outputs + residual (decode sums the top-k).
    const uint16_t n_combine = (moe_nt == 1) ? top_k : num_experts;
    std::vector<MLABufferSlice> ws_ifms;
    for (uint16_t e = 0; e < n_combine; ++e) {
        ws_ifms.emplace_back(MLABufferSlice{&get_buffer(fmt::format("n{}_expert{}", moe_nt, e))});
    }
    ws_ifms.emplace_back(MLABufferSlice{&get_buffer(fmt::format("n{}_residual", moe_nt))});

    _define_model(
        "weightedsum", model_key, _get_elf_path_weightedsum(moe_nt, layer_idx), ws_ifms, post_ofms
    );
}


void LanguageModel::_define_state_models_iter(uint16_t num_tokens, uint8_t layer_idx) {
    if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
        _define_conv_models_iter(num_tokens, layer_idx);
    } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
        _define_linear_models_iter(num_tokens, layer_idx);
    }
}


void LanguageModel::_define_conv_models_iter(uint16_t num_tokens, uint8_t layer_idx) {
    LanguageModelMapKey model_key{num_tokens, layer_idx, 0};
    const uint16_t tail_size = std::max<uint16_t>(1, _cfg.lm_cfg.conv_L_cache - 1);
    const uint16_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;

    // Conv model.
    std::vector<MLABufferSlice> conv_ifms;
    std::vector<MLABufferSlice> conv_ofms;
    if (layer_idx) {
        conv_ifms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
        );
    } else {
        conv_ifms.emplace_back(MLABufferSlice{});
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            conv_ifms.emplace_back(
                MLABufferSlice{nullptr, {0, 0}, {num_tokens, 1}}
            );
        }
    }
    conv_ifms.emplace_back(
        MLABufferSlice{
            &get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)),
            {tail_begin, 0},
            {tail_size, _cfg.lm_cfg.hidden_size}
        }
    );
    conv_ofms.emplace_back(MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))});
    conv_ofms.emplace_back(
        MLABufferSlice(
            &get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)),
            {num_tokens > 1 ? 0 : tail_begin, 0},
            {
                static_cast<uint32_t>(num_tokens + tail_size - 1),
                _cfg.lm_cfg.hidden_size
            }
        )
    );
    _define_model(
        "conv",
        model_key,
        _get_elf_path_conv(num_tokens, layer_idx),
        conv_ifms,
        conv_ofms
    );

    // Conv final model.
    std::vector<MLABufferSlice> conv_final_ifms{conv_ofms[0]};
    std::vector<MLABufferSlice> conv_final_ofms;
    std::string post_elf_path;
    if (layer_idx < _cfg.lm_cfg.num_hidden_layers - 1) {
        return;
    } else if (_cfg.lm_cfg.lm_head_num_splits == 1) {
        conv_final_ofms.emplace_back(MLABufferSlice{&get_buffer("n1_buffer4")});
    } else {
        const auto& vocab_size = _cfg.lm_cfg.token_cfg.vocab_size;
        const auto& split_dim = _cfg.lm_cfg.lm_head_split_dim;
        for (uint32_t split_begin = 0; split_begin < vocab_size; split_begin += split_dim) {
            auto split_size = std::min(vocab_size, split_begin + split_dim) - split_begin;
            conv_final_ofms.emplace_back(
                MLABufferSlice{&get_buffer("n1_buffer4"), {split_begin}, {split_size}}
            );
        }
    }
    _define_model(
        "conv_final",
        model_key,
        _get_elf_path_conv_final(layer_idx),
        conv_final_ifms,
        conv_final_ofms
    );
}


void LanguageModel::_define_linear_models_iter(uint16_t num_tokens, uint8_t layer_idx) {
    const auto& linear_cfg = _linear_attn_cfg();
    LanguageModelMapKey model_key{num_tokens, layer_idx, 0};
    const uint16_t conv_tail_size = static_cast<uint16_t>(linear_cfg.conv_kernel_dim - 1);
    const uint16_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;
    const bool is_dflash_target_verify = (
        _cfg.lm_cfg.is_dflash()
        && !_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft
        && num_tokens == _cfg.lm_cfg.get_single_num_tokens()
    );
    const bool uses_linear_valid_mask = (
        num_tokens > 1
        && !is_dflash_target_verify
    );

    std::vector<MLABufferSlice> linear_ifms;
    std::vector<MLABufferSlice> linear_ofms;
    if (layer_idx) {
        linear_ifms.emplace_back(
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
        );
    } else {
        linear_ifms.emplace_back(MLABufferSlice{});
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            linear_ifms.emplace_back(
                MLABufferSlice{nullptr, {0, 0}, {num_tokens, 1}}
            );
        }
    }
    linear_ifms.emplace_back(
        MLABufferSlice{
            &get_buffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)),
            {tail_begin, 0},
            {conv_tail_size, linear_cfg.get_conv_dim()}
        }
    );
    if (uses_linear_valid_mask) {
        linear_ifms.emplace_back(MLABufferSlice{
            &get_buffer("linear_valid_mask"), {0, 0}, {num_tokens, 1}
        });
    }
    linear_ifms.emplace_back(
        MLABufferSlice{
            &get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)),
            {0, 0},
            {1, linear_cfg.get_recurrent_state_size()}
        }
    );

    linear_ofms.emplace_back(
        MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
    );
    linear_ofms.emplace_back(
        MLABufferSlice{
            &get_buffer(
                is_dflash_target_verify
                    ? fmt::format("linear_conv_prefix_states_l{}", layer_idx)
                    : fmt::format("linear_conv_cache_history_l{}", layer_idx)
            ),
            {
                is_dflash_target_verify || num_tokens > 1
                    ? uint32_t{0}
                    : static_cast<uint32_t>(tail_begin),
                0
            },
            {
                static_cast<uint32_t>(num_tokens + conv_tail_size - 1),
                linear_cfg.get_conv_dim()
            }
        }
    );
    linear_ofms.emplace_back(
        MLABufferSlice{
            &get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)),
            {0, 0},
            {
                1,
                linear_cfg.get_recurrent_state_size()
            }
        }
    );
    if (is_dflash_target_verify) {
        linear_ofms.emplace_back(MLABufferSlice{
            &get_buffer(fmt::format("linear_delta_resolver_key_l{}", layer_idx))
        });
        linear_ofms.emplace_back(MLABufferSlice{
            &get_buffer(fmt::format("linear_delta_resolver_value_l{}", layer_idx))
        });
        linear_ofms.emplace_back(MLABufferSlice{
            &get_buffer(fmt::format(
                "linear_delta_resolver_decay_mask_l{}", layer_idx
            ))
        });
    }
    _define_model(
        "linear",
        model_key,
        _get_elf_path_linear(num_tokens, layer_idx),
        linear_ifms,
        linear_ofms
    );

    // Streamed MoE: the linear unit stops at the residual sum in n{N}_buffer1; the router
    // reads it and the expert chain writes the layer output back there.
    if (_cfg.lm_cfg.is_streamed_moe() && !_router_model_map.contains(model_key)) {
        const std::vector<MLABufferSlice> hidden{
            MLABufferSlice{&get_buffer(fmt::format("n{}_buffer1", num_tokens))}
        };
        _define_streamed_moe_models(num_tokens, layer_idx, hidden, hidden);
    }
}


void LanguageModel::_define_streamed_moe_models(
    uint16_t num_tokens, uint8_t layer_idx,
    const std::vector<MLABufferSlice>& router_ifms,
    const std::vector<MLABufferSlice>& post_ofms
) {
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t top_k = moe.num_experts_per_tok;
    const bool is_last = (layer_idx == _cfg.lm_cfg.num_hidden_layers - 1);
    // The last layer runs single-token, like the dense and weighted-sum MoE paths.
    const uint16_t moe_nt = is_last ? 1 : num_tokens;
    const LanguageModelMapKey model_key{num_tokens, layer_idx, 0};

    std::vector<MLABufferSlice> router_ofms{
        MLABufferSlice{&get_buffer(fmt::format("n{}_router_values", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_router_indices", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_moe_acc0", moe_nt))},
        MLABufferSlice{&get_buffer(fmt::format("n{}_norm_hidden", moe_nt))},
    };
    if (moe_nt == 1 && moe.host_topk) {
        // Decode router emits the expert logits; the host selects the experts.
        router_ofms = {
            MLABufferSlice{&get_buffer("n1_router_logits")},
            MLABufferSlice{&get_buffer("n1_moe_acc0")},
            MLABufferSlice{&get_buffer("n1_norm_hidden")},
        };
    } else if (moe_nt == 1) {
        // Single-token routers also emit each slot's weight as its own tensor, bound as
        // the template's weight input without a host round-trip.
        for (uint16_t j = 0; j < top_k; ++j) {
            router_ofms.emplace_back(MLABufferSlice{&get_buffer(fmt::format("n1_moe_w{}", j))});
        }
    }
    _define_model(
        "router", model_key, _get_elf_path_router(moe_nt, layer_idx), router_ifms, router_ofms
    );

    if (is_last) {
        // The chain ends in a scratch accumulator; the final head turns it into logits.
        MLABufferSlice final_acc{&get_buffer("n1_moe_acc_final")};
        _streamed_moe_output.insert_or_assign(model_key, final_acc);
        _define_model(
            "final_head", model_key, _get_elf_path_final_head(1, layer_idx), {final_acc}, post_ofms
        );
    } else {
        _streamed_moe_output.insert_or_assign(model_key, post_ofms.at(0));
    }

    if (!_expert_widths.contains(moe_nt)) {
        if (!_expert_options_loaded) {
            _expert_options = ExpertStreamingOptions::from_env(
                _devkit_dir.parent_path() / "expert_files", top_k
            );
            _expert_options_loaded = true;
        }
        auto& width = _expert_widths[moe_nt];
        const auto dir = _expert_options.dir / fmt::format("n{}", moe_nt);
        width.index = std::make_unique<ExpertIndex>(ExpertIndex::load(dir));
        if (width.index->num_layers != _cfg.lm_cfg.num_hidden_layers
            || width.index->num_experts != moe.num_experts) {
            throw std::runtime_error(fmt::format(
                "Expert records in {} have {} layers x {} experts; model has {} x {}",
                dir.string(), width.index->num_layers, width.index->num_experts,
                _cfg.lm_cfg.num_hidden_layers, moe.num_experts
            ));
        }
        // Default bindings only fix the template's IFM/OFM shapes; every job overrides them.
        std::vector<MLABufferSlice> ifms{
            MLABufferSlice{&get_buffer(fmt::format("n{}_norm_hidden", moe_nt))},
            moe_nt == 1
                ? MLABufferSlice{&get_buffer("n1_moe_w0")}
                : MLABufferSlice{&get_buffer(fmt::format("n{}_moe_chain_weights", moe_nt)),
                                 {0, 0}, {moe_nt, 1}},
            MLABufferSlice{&get_buffer(fmt::format("n{}_moe_acc0", moe_nt))},
        };
        if (moe_nt > 1 && _expert_packed_tokens) {
            ifms.emplace_back(&get_buffer(fmt::format("n{}_moe_selectors", moe_nt)),
                              std::vector<uint32_t>{0, 0},
                              std::vector<uint32_t>{_expert_packed_tokens, moe_nt});
        }
        const std::vector<MLABufferSlice> ofms{
            MLABufferSlice{&get_buffer(fmt::format("n{}_moe_acc1", moe_nt))},
        };
        uint32_t num_slots = _expert_options.slots;
        // Expert skipping (SIMA_LLIMA_EXPERT_MIN_WEIGHT, read later) runs a variable number of
        // experts per layer, so it keeps the per-expert jobs.
        const bool skips_experts = !get_env_var(
            "SIMA_LLIMA_EXPERT_MIN_WEIGHT", std::string{}
        ).empty();
        const auto fused_elf = moe_nt == 1 && _expert_options.fused && !skips_experts
            ? _get_elf_path_expert_fused_template() : std::nullopt;
        const bool fused = fused_elf.has_value();
        if (fused) {
            const auto group_text = get_env_var("SIMA_LLIMA_EXPERT_FUSED_GROUP", std::string{});
            const uint32_t fused_group = group_text.empty() ? top_k : std::stoul(group_text);
            if (!fused_group || fused_group > top_k || top_k % fused_group) {
                throw std::invalid_argument("Fused expert group must divide top_k and match the compiled template");
            }
            std::vector<MLABufferSlice> fused_ifms{
                MLABufferSlice{&get_buffer("n1_norm_hidden")},
                MLABufferSlice{&get_buffer("n1_moe_acc0")},
            };
            for (uint16_t j = 0; j < fused_group; ++j) {
                fused_ifms.emplace_back(moe.host_topk
                    ? MLABufferSlice{&get_buffer("n1_moe_wslots"), {j, 0}, {1, 1}}
                    : MLABufferSlice{&get_buffer(fmt::format("n1_moe_w{}", j))});
            }
            width.fused = std::make_unique<FusedExpertTemplate>(
                *width.index, *fused_elf, fused_group, std::max<uint32_t>(2, top_k / fused_group), fused_ifms, ofms
            );
            // The per-expert pool is then only a fallback; keep it minimal (fast startup).
            if (num_slots == 0) num_slots = top_k;
        }
        if (moe_nt == 1 && num_slots == 0) {
            // Default: one slot per decode cache entry (bind once).
            const uint64_t all = width.index->record_size * width.index->num_layers
                * width.index->num_experts;
            num_slots = static_cast<uint32_t>(
                std::min(_expert_options.cache_bytes, all) / width.index->record_size
            );
            num_slots = std::max<uint32_t>(num_slots, moe.num_experts_per_tok);
        }
        if (moe_nt != 1) {
            // Default: one slot per prefill cache entry, so slots stay bound to their entry.
            const uint64_t entries = std::max<uint64_t>(
                1, _expert_options.prefill_cache_bytes / width.index->record_size
            );
            num_slots = _expert_options.prefill_slots
                ? _expert_options.prefill_slots
                : static_cast<uint32_t>(std::min<uint64_t>(entries, 4096));
            num_slots = std::max(num_slots, _expert_options.prefill_batch);
        }
        width.slots = std::make_unique<ExpertSlotPool>(
            *width.index, _get_elf_path_expert_template(moe_nt), num_slots, ifms, ofms
        );
    }
}


void LanguageModel::_define_models() {
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    std::vector<uint16_t> num_tokens_vec = {single_num_tokens};
    if (
        _use_group_token_models
        && _cfg.pipeline_cfg.input_token_group_size != single_num_tokens
    ) {
        num_tokens_vec.emplace_back(_cfg.pipeline_cfg.input_token_group_size);
    }
    for (const auto& num_tokens: num_tokens_vec) {
        const auto& max_num_tokens = _cfg.pipeline_cfg.max_num_tokens;
        const auto& num_hidden_layers = _cfg.lm_cfg.num_hidden_layers;

        const bool is_dflash_draft = _cfg.lm_cfg.is_dflash()
            && _cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
        if (is_dflash_draft && num_tokens != single_num_tokens) {
            continue;
        }
        if (num_tokens == single_num_tokens) {
            for (uint16_t token_idx = 0; token_idx < max_num_tokens; ++token_idx) {
                if (_cfg.lm_cfg.is_dflash() && token_idx + num_tokens > max_num_tokens) {
                    break;
                }
                for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
                    if (
                        _cfg.lm_cfg.layer_types[layer_idx] == "full_attention"
                        || _cfg.lm_cfg.layer_types[layer_idx] == "sliding_attention"
                    ) {
                        _define_attn_models_iter(num_tokens, token_idx, layer_idx);
                    }
                }
            }
        } else {
            for (const auto& token_idx: _cfg.pipeline_cfg.input_token_group_offsets.value()) {
                for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
                    if (
                        _cfg.lm_cfg.layer_types[layer_idx] == "full_attention"
                        || _cfg.lm_cfg.layer_types[layer_idx] == "sliding_attention"
                    ) {
                        _define_attn_models_iter(num_tokens, token_idx, layer_idx);
                    }
                }
            }
        }

        for (uint8_t layer_idx = 0; layer_idx < num_hidden_layers; ++layer_idx) {
            _define_state_models_iter(num_tokens, layer_idx);
        }
    }
    _define_per_layer_models();

    // Draft-only: FC fusion models.
    if (_cfg.lm_cfg.is_eagle3_draft()
        || (_cfg.lm_cfg.is_dflash() && _cfg.lm_cfg.is_speculative_draft())) {
        _define_draft_fc_models();
    }
    if (_cfg.lm_cfg.is_dflash()) {
        _define_dflash_models();
    }
}


void LanguageModel::_define_draft_fc_models() {
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    std::vector<uint16_t> num_tokens_vec = {single_num_tokens};
    if (
        _use_group_token_models
        && _cfg.pipeline_cfg.input_token_group_size != single_num_tokens
    ) {
        num_tokens_vec.emplace_back(_cfg.pipeline_cfg.input_token_group_size);
    }
    for (const auto& num_tokens : num_tokens_vec) {
        // Reserve ELF paths now; deferred providers fetch them at MLA load time.
        auto elf_path = _files->reserve(fmt::format(
            "elf_files/{}_n{}_draft_fc_stage1_mla.elf",
            _cfg.language_model_name, num_tokens
        ));
        std::vector<MLABufferSlice> ifms;
        if (_cfg.lm_cfg.is_dflash()) {
            for (size_t index = 0;
                 index < _cfg.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
                 ++index) {
                ifms.emplace_back(MLABufferSlice{});
            }
        } else {
            ifms.emplace_back(MLABufferSlice{
                &get_buffer(fmt::format("fc_n{}_input", num_tokens))
            });
        }
        std::vector<MLABufferSlice> ofms{
            MLABufferSlice{&get_buffer(fmt::format("fc_n{}_output", num_tokens))}
        };
        _fc_model_map.emplace(
            num_tokens, MLAModelWithBuffer(elf_path, ifms, ofms)
        );
    }
}


void LanguageModel::_define_dflash_models() {
    const auto& spec_cfg = _cfg.lm_cfg.speculative_decoding_cfg.value();
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    if (!spec_cfg.is_draft) {
        if (!_has_linear_attention_layers()) {
            return;
        }
        const auto& linear_cfg = _linear_attn_cfg();
        const auto elf_path = _files->reserve(fmt::format(
            "elf_files/{}_n{}_dflash_state_resolver_stage1_mla.elf",
            _cfg.language_model_name, single_num_tokens
        ));
        for (uint8_t layer_idx = 0;
             layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
            if (_cfg.lm_cfg.layer_types[layer_idx] != "linear_attention") {
                continue;
            }
            _dflash_state_resolver_model_map.emplace(
                LanguageModelMapKey{single_num_tokens, layer_idx, 0},
                MLAModelWithBuffer(
                    elf_path,
                    {
                        MLABufferSlice{&get_buffer(fmt::format(
                            "linear_delta_state_history_alt_l{}", layer_idx
                        ))},
                        MLABufferSlice{&get_buffer(fmt::format(
                            "linear_delta_resolver_key_l{}", layer_idx
                        ))},
                        MLABufferSlice{&get_buffer(fmt::format(
                            "linear_delta_resolver_value_l{}", layer_idx
                        ))},
                        MLABufferSlice{
                            &get_buffer(fmt::format(
                                "linear_delta_resolver_decay_mask_l{}", layer_idx
                            )),
                            {0, 0, 0},
                            {
                                linear_cfg.num_value_heads,
                                1,
                                single_num_tokens
                            }
                        },
                    },
                    {
                        MLABufferSlice{&get_buffer(fmt::format(
                            "linear_delta_resolver_output_l{}", layer_idx
                        ))}
                    }
                )
            );
        }
        return;
    }

    std::vector<uint16_t> widths{single_num_tokens};
    if (
        _use_group_token_models
        && _cfg.pipeline_cfg.input_token_group_size != single_num_tokens
    ) {
        widths.emplace_back(_cfg.pipeline_cfg.input_token_group_size);
    }
    for (const auto num_tokens : widths) {
        for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
            const auto& layer_type = _cfg.lm_cfg.layer_types[layer_idx];
            const char* freq_prefix = layer_type == "sliding_attention" ? "local" : "global";
            const auto freq_dim = _cfg.lm_cfg.rope_cfg.get_rope_dimension_count(layer_type) / 2;
            std::vector<MLABufferSlice> outputs;
            auto& key = get_buffer(fmt::format("cache_key_l{}", layer_idx));
            auto& value = get_buffer(fmt::format("cache_val_l{}", layer_idx));
            const std::vector<uint32_t> kv_begin = _cfg.pipeline_cfg.use_strided_kv_cache
                ? std::vector<uint32_t>{0, 0, 0}
                : std::vector<uint32_t>{0, 0};
            const std::vector<uint32_t> kv_shape = _cfg.pipeline_cfg.use_strided_kv_cache
                ? std::vector<uint32_t>{
                    _cfg.lm_cfg.attn_cfg.num_key_value_heads,
                    num_tokens,
                    _cfg.lm_cfg.attn_cfg.get_head_dim(layer_type)
                }
                : std::vector<uint32_t>{
                    num_tokens, _cfg.lm_cfg.attn_cfg.get_kv_size(layer_type)
                };
            outputs.emplace_back(MLABufferSlice{&key, kv_begin, kv_shape});
            if (_cfg.pipeline_cfg.quantize_kv_cache) {
                outputs.emplace_back(MLABufferSlice{
                    &get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                    {0, 0, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1}
                });
            }
            outputs.emplace_back(MLABufferSlice{&value, kv_begin, kv_shape});
            if (_cfg.pipeline_cfg.quantize_kv_cache) {
                outputs.emplace_back(MLABufferSlice{
                    &get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                    {0, 0, 0},
                    {_cfg.lm_cfg.attn_cfg.num_key_value_heads, num_tokens, 1}
                });
            }
            const LanguageModelMapKey key_id{num_tokens, layer_idx, 0};
            _dflash_context_model_map.emplace(
                key_id,
                MLAModelWithBuffer(
                    _files->reserve(fmt::format(
                        "elf_files/{}_n{}_dflash_context_layer{}_stage1_mla.elf",
                        _cfg.language_model_name, num_tokens, layer_idx
                    )),
                    {
                        MLABufferSlice{&get_buffer(fmt::format("fc_n{}_output", num_tokens))},
                        MLABufferSlice{
                            &get_buffer(fmt::format("{}_freq_real", freq_prefix)),
                            {0, 0}, {num_tokens, freq_dim}
                        },
                        MLABufferSlice{
                            &get_buffer(fmt::format("{}_freq_imag", freq_prefix)),
                            {0, 0}, {num_tokens, freq_dim}
                        },
                    },
                    outputs
                )
            );
        }
    }
}


void LanguageModel::_define_per_layer_models() {
    if (!_uses_per_layer_inputs())
        return;

    const auto speculative_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    std::vector<uint16_t> num_tokens_vec = {
        (_cfg.lm_cfg.is_gemma4_mtp_target() || _cfg.lm_cfg.is_dflash())
            ? speculative_num_tokens : uint16_t{1}
    };
    if (_use_group_token_models) {
        const auto group_num_tokens = _cfg.pipeline_cfg.input_token_group_size;
        if (std::find(num_tokens_vec.begin(), num_tokens_vec.end(), group_num_tokens)
            == num_tokens_vec.end()) {
            num_tokens_vec.emplace_back(group_num_tokens);
        }
    }

    for (auto num_tokens : num_tokens_vec) {
        LanguageModelMapKey key{num_tokens, 0, 0};
        std::vector<MLABufferSlice> ifms{
            MLABufferSlice{&get_buffer(fmt::format("per_layer_emb_staging_n{}", num_tokens))}
        };
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            ifms.emplace_back(
                MLABufferSlice{
                    &get_buffer(
                        fmt::format("per_layer_emb_staging_scale_n{}", num_tokens)
                    )
                }
            );
        }
        ifms.emplace_back(MLABufferSlice{});
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            ifms.emplace_back(MLABufferSlice{});
        }
        std::vector<MLABufferSlice> ofms{
            MLABufferSlice{&get_buffer(fmt::format("n{}_per_layer_input", num_tokens))}
        };
        _define_model("per_layer", key, _get_elf_path_per_layer(num_tokens), ifms, ofms);
    }
}


LanguageModelMap& LanguageModel::get_model_map(const std::string& model_type) {
    if (model_type == "pre") {
        return _pre_model_map;
    } else if (model_type == "cache") {
        return _cache_model_map;
    } else if (model_type == "post") {
        return _post_model_map;
    } else if (model_type == "conv") {
        return _conv_model_map;
    } else if (model_type == "conv_final") {
        return _conv_final_model_map;
    } else if (model_type == "per_layer") {
        return _per_layer_model_map;
    } else if (model_type == "router") {
        return _router_model_map;
    } else if (model_type == "expert") {
        return _expert_model_map;
    } else if (model_type == "weightedsum") {
        return _weightedsum_model_map;
    } else if (model_type == "linear") {
        return _linear_model_map;
    } else if (model_type == "final_head") {
        return _final_head_model_map;
    } else {
        throw std::runtime_error(std::string("Invalid model type: ") + model_type);
    }
}


std::filesystem::path LanguageModel::_get_elf_path_pre(uint16_t num_tokens, uint8_t layer_idx) {
    auto elf_file_name = fmt::format(
        "{}_n{}_pre_layer{}_stage1_mla.elf", _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_cache(
    uint16_t num_tokens,
    uint16_t token_idx,
    bool use_sliding_cache
) {
    const std::string cache_name = use_sliding_cache ? "sliding_cache" : "cache";
    auto elf_file_name = fmt::format(
        "{}_n{}_{}_token{}_stage1_mla.elf",
        _cfg.language_model_name,
        num_tokens,
        cache_name,
        token_idx
    );
    if (use_sliding_cache
        && (num_tokens != _cfg.lm_cfg.get_single_num_tokens() || _cfg.lm_cfg.is_spec_decode())
        && token_idx + num_tokens > _cfg.lm_cfg.attn_cfg.sliding_window.value()
        && !_files->exists("elf_files/" + elf_file_name)) {
        throw std::runtime_error(fmt::format(
            "Incompatible compiled sliding-attention model. Recompile the affected "
            "sliding-cache stages and redeploy. Missing: {}.",
            elf_file_name
        ));
    }
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_post(uint16_t num_tokens, uint8_t layer_idx) {
    auto elf_file_name = fmt::format(
        "{}_n{}_post_layer{}_stage1_mla.elf", _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_router(uint16_t num_tokens, uint8_t layer_idx) {
    auto elf_file_name = fmt::format(
        "{}_n{}_router_layer{}_stage1_mla.elf", _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_expert(
    uint16_t num_tokens, uint8_t layer_idx, uint16_t expert_idx
) {
    // Experts keep the factory post_layer..expert.. naming.
    auto elf_file_name = fmt::format(
        "{}_n{}_post_layer{}_expert{}_stage1_mla.elf",
        _cfg.language_model_name, num_tokens, layer_idx, expert_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_weightedsum(
    uint16_t num_tokens, uint8_t layer_idx
) {
    auto elf_file_name = fmt::format(
        "{}_n{}_moe_weightedsum_layer{}_stage1_mla.elf",
        _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::optional<std::filesystem::path> LanguageModel::_get_elf_path_expert_fused_template() {
    // Optional unit: models compiled before it existed have no fused template.
    const auto elf_file_name = fmt::format(
        "{}_n1_moe_expert_fused_template_stage1_mla.elf", _cfg.language_model_name
    );
    if (!std::filesystem::exists(_devkit_dir.parent_path() / "elf_files" / elf_file_name)) {
        return std::nullopt;
    }
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_expert_template(uint16_t num_tokens) {
    auto elf_file_name = fmt::format(
        "{}_n{}_moe_expert_template_stage1_mla.elf", _cfg.language_model_name, num_tokens
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_final_head(
    uint16_t num_tokens, uint8_t layer_idx
) {
    auto elf_file_name = fmt::format(
        "{}_n{}_final_head_layer{}_stage1_mla.elf", _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_conv(uint16_t num_tokens, uint8_t layer_idx) {
    auto elf_file_name = fmt::format(
        "{}_n{}_layer{}_conv_stage1_mla.elf", _cfg.language_model_name, num_tokens, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_conv_final(uint8_t layer_idx) {
    auto elf_file_name = fmt::format(
        "{}_n1_post_layer{}_conv_final_stage1_mla.elf", _cfg.language_model_name, layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_per_layer(uint16_t num_tokens) {
    auto elf_file_name = fmt::format(
        "{}_n{}_per_layer_stage1_mla.elf", _cfg.language_model_name, num_tokens
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


std::filesystem::path LanguageModel::_get_elf_path_linear(
    uint16_t num_tokens, uint8_t layer_idx
) {
    auto elf_file_name = fmt::format(
        "{}_n{}_layer{}_linear_stage1_mla.elf",
        _cfg.language_model_name,
        num_tokens,
        layer_idx
    );
    return _files->reserve("elf_files/" + elf_file_name);
}


} // namespace llima
} // namespace simaai
