#include "embedding_offload.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <future>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>
#include <string_view>

#include <Eigen/Dense>
#include <cnpy.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "eagle_helpers.hpp"
#include "language_model.hpp"
#include "visual_grid_merge.hpp"
#include "utils.hpp"

namespace simaai {
namespace llima {

namespace {

LogLikelihoodResult score_logits(
    std::span<const Eigen::bfloat16> logits, uint32_t target_token_id
) {
    if (target_token_id >= logits.size()) {
        throw std::runtime_error(
            fmt::format(
                "Target token id {} is outside logits vocabulary size {}",
                target_token_id,
                logits.size()
            )
        );
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    uint32_t argmax_token_id = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const double value = static_cast<float>(logits[i]);
        if (value > max_logit) {
            max_logit = value;
            argmax_token_id = static_cast<uint32_t>(i);
        }
    }

    double exp_sum = 0.0;
    for (const auto logit : logits) {
        exp_sum += std::exp(static_cast<float>(logit) - max_logit);
    }

    const double target_logit = static_cast<float>(logits[target_token_id]);
    return {
        target_logit - (max_logit + std::log(exp_sum)),
        argmax_token_id == target_token_id
    };
}

}

namespace {
constexpr size_t PER_LAYER_EMBEDDING_MAX_SHARD_SIZE = 1024ULL * 1024 * 1024;

// Load a whole .bin file into one buffer and check its size. The old
// load_file() checked "file size == buffer size". load_stream() alone only
// catches a file that is too SHORT, so we also check that no bytes are left
// over (a file that is too LONG, e.g. from another model).
void load_whole_file(MLABuffer& buffer, std::istream& stream, const std::string& name) {
    buffer.load_stream(stream);
    if (stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error(fmt::format(
            "Invalid size for {}: file is larger than buffer {}", name, buffer.get_name()
        ));
    }
}
}

LanguageModel::LanguageModel(
    std::filesystem::path model_path,
    std::set<uint32_t> stop_token_ids,
    std::optional<uint32_t> image_token_id,
    std::optional<uint32_t> pad_token_id,
    TextStreamer& text_streamer
) : LanguageModel(
        std::move(model_path), std::move(stop_token_ids), image_token_id, pad_token_id,
        text_streamer, nullptr
    ) {}

LanguageModel::LanguageModel(
    std::filesystem::path model_path,
    std::set<uint32_t> stop_token_ids,
    std::optional<uint32_t> image_token_id,
    std::optional<uint32_t> pad_token_id,
    TextStreamer& text_streamer,
    std::shared_ptr<FileProvider> file_provider
) : BaseModel(model_path, std::move(file_provider)),
    _stop_token_ids(std::move(stop_token_ids)),
    _image_token_id(image_token_id),
    _pad_token_id(pad_token_id),
    _max_num_tokens(_cfg.pipeline_cfg.max_num_tokens),
    _text_streamer(text_streamer),
    _has_image_token(false),
    _is_running(false),
    _reloc_name(std::nullopt)
{
    if (
        _cfg.pipeline_cfg.max_num_tokens == 0
        || _cfg.pipeline_cfg.max_num_tokens % MAX_NUM_TOKENS_ALIGNMENT
    ) {
        throw std::runtime_error(
            "max_num_tokens must be a positive multiple of 1024"
        );
    }
    if (
        _cfg.lm_cfg.is_spec_decode()
        && _cfg.lm_cfg.speculative_decoding_cfg.value().is_eagle3()
        && _cfg.lm_cfg.attn_cfg.swa_enable
    ) {
        throw std::runtime_error(
            "EAGLE3 speculative decoding does not support sliding-window attention"
        );
    }

    _use_group_token_models = (
        _cfg.pipeline_cfg.input_token_group_offsets.has_value()
        && _cfg.pipeline_cfg.input_token_group_offsets.value().size() > 0
        // Gemma4 MTP assistants only execute their speculative-width path. Their
        // serialized pipeline config retains target group offsets, but the compiler
        // intentionally does not emit grouped assistant pre/cache/post models.
        && !_cfg.lm_cfg.is_gemma4_mtp_draft()
        // SIMA_LLIMA_TOKEN_PREFILL_ONLY=1: never load the grouped (prefill) models and process
        // prompts token by token. Frees their MLA memory (streamed 80B: ~1.4 GiB of DeltaNet
        // units) for the decode expert cache, at the cost of TTFT on long prompts.
        && !get_env_var("SIMA_LLIMA_TOKEN_PREFILL_ONLY", false)
    );
    _need_argmax = _cfg.lm_cfg.lm_head_num_splits > 1 || _cfg.pipeline_cfg.return_logits;

    // Backwards compatible for models without rope_dimension_count in config
    if (_cfg.lm_cfg.rope_cfg.rope_dimension_count == 0)
        _cfg.lm_cfg.rope_cfg.rope_dimension_count = _cfg.lm_cfg.attn_cfg.head_dim;

    if (_cfg.lm_cfg.layer_types.size() == 0) {
        if (_cfg.lm_cfg.attn_cfg.swa_enable) {
            for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
                if ((layer_idx + 1) % (_cfg.lm_cfg.attn_cfg.swa_ratio + 1)) {
                    _cfg.lm_cfg.layer_types.emplace_back("sliding_attention");
                } else {
                    _cfg.lm_cfg.layer_types.emplace_back("full_attention");
                }
            }
        } else {
            _cfg.lm_cfg.layer_types.resize(_cfg.lm_cfg.num_hidden_layers, "full_attention");
        }
    }

    if (_use_group_token_models) {
        // Collect indices for all stateful layer families.
        std::vector<uint8_t> conv_layer_indices;
        std::vector<uint8_t> linear_layer_indices;
        for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
            if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
                conv_layer_indices.emplace_back(layer_idx);
            } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
                linear_layer_indices.emplace_back(layer_idx);
            }
        }

        // Build _checkpoint_boundaries once if ANY stateful layer family exists.
        if (!conv_layer_indices.empty() || !linear_layer_indices.empty()) {
            const uint16_t group_size = _cfg.pipeline_cfg.input_token_group_size;
            const auto& offsets = _cfg.pipeline_cfg.input_token_group_offsets.value();
            // Checkpoint at each grouped start offset stores the state tail before that block.
            for (const auto& offset: offsets) {
                if (offset) {
                    _checkpoint_boundaries.emplace_back(offset);
                }
            }
            if (!offsets.empty()) {
                // Extra boundary after last grouped block supports reuse beyond grouped offsets.
                uint32_t extra_boundary = offsets.back() + group_size;
                if (extra_boundary < _cfg.pipeline_cfg.max_num_tokens) {
                    _checkpoint_boundaries.emplace_back(extra_boundary);
                }
            }
        }

        //Per-family CachedState init. Each stateful layer family gets its own block.
        if (!conv_layer_indices.empty()) {
            LanguageModel::CachedState conv_state;
            conv_state.buffer_name_prefix = "conv_cache_history_l";
            conv_state.tail_len = std::max<uint16_t>(1, _cfg.lm_cfg.conv_L_cache - 1);
            conv_state.num_elems = _cfg.lm_cfg.hidden_size;
            conv_state.elem_size = sizeof(Eigen::bfloat16);
            conv_state.tail_bytes = static_cast<size_t>(
                conv_state.tail_len * conv_state.num_elems * conv_state.elem_size
            );
            conv_state.layer_indices = std::move(conv_layer_indices);

            conv_state.checkpoints.resize(conv_state.layer_indices.size());
            for (auto& checkpoints: conv_state.checkpoints) {
                checkpoints.resize(
                    _state_checkpoint_positions.size(),
                    std::vector<uint8_t>(conv_state.tail_bytes)
                );
            }
            _cached_states.emplace_back(std::move(conv_state));
        }
        if (!linear_layer_indices.empty()) {
            const auto& linear_cfg = _linear_attn_cfg();
            LanguageModel::CachedState linear_conv_state;
            linear_conv_state.buffer_name_prefix = "linear_conv_cache_history_l";
            linear_conv_state.tail_len = static_cast<uint16_t>(linear_cfg.conv_kernel_dim - 1);
            linear_conv_state.num_elems = linear_cfg.get_conv_dim();
            linear_conv_state.elem_size = sizeof(Eigen::bfloat16);
            linear_conv_state.tail_bytes = static_cast<size_t>(
                linear_conv_state.tail_len
                * linear_conv_state.num_elems
                * linear_conv_state.elem_size
            );
            linear_conv_state.layer_indices = linear_layer_indices;

            linear_conv_state.checkpoints.resize(linear_conv_state.layer_indices.size());
            for (auto& checkpoints: linear_conv_state.checkpoints) {
                checkpoints.resize(
                    _state_checkpoint_positions.size(),
                    std::vector<uint8_t>(linear_conv_state.tail_bytes)
                );
            }
            _cached_states.emplace_back(std::move(linear_conv_state));

            LanguageModel::CachedState linear_delta_state;
            linear_delta_state.buffer_name_prefix = "linear_delta_state_history_l";
            linear_delta_state.tail_len = 1;
            linear_delta_state.num_elems = linear_cfg.get_recurrent_state_size();
            linear_delta_state.elem_size = sizeof(Eigen::bfloat16);
            linear_delta_state.prefill_single_output = true;
            linear_delta_state.tail_bytes = static_cast<size_t>(
                linear_delta_state.tail_len
                * linear_delta_state.num_elems
                * linear_delta_state.elem_size
            );
            linear_delta_state.layer_indices = std::move(linear_layer_indices);

            linear_delta_state.checkpoints.resize(linear_delta_state.layer_indices.size());
            for (auto& checkpoints: linear_delta_state.checkpoints) {
                checkpoints.resize(
                    _state_checkpoint_positions.size(),
                    std::vector<uint8_t>(linear_delta_state.tail_bytes)
                );
            }
            _cached_states.emplace_back(std::move(linear_delta_state));
        }
    }

    // EAGLE3: build the constant tree_mask_init (eye(topk)) once. Only the
    // draft uses it (consumed in topk_generate's depth loop seed and concat).
    if (_cfg.lm_cfg.is_eagle3_draft()) {
        const int topk = _cfg.lm_cfg.speculative_decoding_cfg.value().speculative_budget;
        _eagle3_tree_mask_init.data = std::vector<std::vector<std::vector<std::vector<float>>>>(
            1, std::vector<std::vector<std::vector<float>>>(
                1, std::vector<std::vector<float>>(
                    topk, std::vector<float>(topk, 0.0f)
                )
            )
        );
        for (int i = 0; i < topk; ++i) _eagle3_tree_mask_init.data[0][0][i][i] = 1.0f;

        _eagle3_position_ids.assign(topk, 0);
    }

    _initialize();
}


bool LanguageModel::_has_linear_attention_layers() const {
    return std::find(
        _cfg.lm_cfg.layer_types.begin(),
        _cfg.lm_cfg.layer_types.end(),
        "linear_attention"
    ) != _cfg.lm_cfg.layer_types.end();
}


const LinearAttentionConfig& LanguageModel::_linear_attn_cfg() const {
    if (!_cfg.lm_cfg.linear_attn_cfg.has_value()) {
        throw std::runtime_error("linear_attention layers require linear_attn_cfg");
    }
    const auto& linear_cfg = _cfg.lm_cfg.linear_attn_cfg.value();
    if (linear_cfg.conv_kernel_dim <= 1) {
        throw std::runtime_error("linear_attn_cfg.conv_kernel_dim must be greater than 1");
    }
    return linear_cfg;
}


std::vector<std::map<uint8_t, MLABufferSlice>> LanguageModel::create_input_buffers(
    std::span<const uint32_t> input_token_ids
) {
    // Log.
    _logger->info("Input token ids: [{}]", fmt::join(input_token_ids, ", "));

    // Determine the shape of the buffer for input embeds.
    const uint16_t num_input_tokens = input_token_ids.size();
    uint16_t num_padded_input_tokens = num_input_tokens;
    if (_use_group_token_models) {
        for (const auto& offset: _cfg.pipeline_cfg.input_token_group_offsets.value()) {
            if (offset + _cfg.pipeline_cfg.input_token_group_size > num_input_tokens) {
                num_padded_input_tokens = offset + _cfg.pipeline_cfg.input_token_group_size;
                break;
            }
        }
    }

    // Allocate the input embeds with padding to the buffer.
    if (_embedding_offload) {
        _embedding_offload->chunk_staging = !_image_token_id.has_value()
            || std::find(input_token_ids.begin(), input_token_ids.end(), *_image_token_id) == input_token_ids.end();
        if (_embedding_offload->chunk_staging) {
            num_padded_input_tokens = std::max<uint16_t>(
                _cfg.lm_cfg.get_single_num_tokens(),
                _use_group_token_models ? _cfg.pipeline_cfg.input_token_group_size : 1
            );
        }
    }
    define_buffer(
        "input_embeds",
        {num_padded_input_tokens, _cfg.lm_cfg.hidden_size},
        _cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16"
    );
    MLABuffer& input_embeds_buf = get_buffer("input_embeds");
    input_embeds_buf.allocate();
    input_embeds_buf.clear();
    if (_cfg.pipeline_cfg.quantize_embeddings) {
        define_buffer("input_embedding_scales", {num_padded_input_tokens, 1});
        auto& scale_buf = get_buffer("input_embedding_scales");
        scale_buf.allocate();
        scale_buf.clear();
    }

    std::vector<std::map<uint8_t, MLABufferSlice>> vision_ofm_maps;
    if (_cfg.vm_cfg.has_value()) {
        // Allocate the deepstack feature caches for qwen3 with the same size as input embeds.
        for (size_t i = 0; i < _cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i) {
            auto& buf = get_buffer(fmt::format("deepstack_feature_l{}_cache", i));
            buf.clear();
        }

        // Find all the start idx of the image tokens and create the ofm_maps for each image.
        auto mm_tokens_per_image = _cfg.mm_cfg.value().mm_tokens_per_image;
        uint32_t token_idx = 0;
        do {
            auto it = std::find(
                input_token_ids.begin() + token_idx, input_token_ids.end(), _image_token_id
            );
            if (it == input_token_ids.end())
                break;

            // Move the token_idx to the start of an image.
            token_idx = std::distance(input_token_ids.begin(), it);

            // Fill the ofm map.
            std::map<uint8_t, MLABufferSlice> ofm_map;
            ofm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(0),
                std::forward_as_tuple(
                    &get_buffer("input_embeds"),
                    std::vector<uint32_t>{token_idx, 0},
                    std::vector<uint32_t>{mm_tokens_per_image, _cfg.lm_cfg.hidden_size}
                )
            );
            const uint8_t deepstack_ofm_begin = _cfg.pipeline_cfg.quantize_embeddings ? 2 : 1;
            if (_cfg.pipeline_cfg.quantize_embeddings) {
                ofm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(1),
                    std::forward_as_tuple(
                        &get_buffer("input_embedding_scales"),
                        std::vector<uint32_t>{token_idx, 0},
                        std::vector<uint32_t>{mm_tokens_per_image, 1}
                    )
                );
            }
            for (size_t i = 0; i < _cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i) {
                ofm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(i + deepstack_ofm_begin),
                    std::forward_as_tuple(
                        &get_buffer(fmt::format("deepstack_feature_l{}_cache", i)),
                        std::vector<uint32_t>{token_idx, 0},
                        std::vector<uint32_t>{mm_tokens_per_image, _cfg.lm_cfg.hidden_size}
                    )
                );
            }
            vision_ofm_maps.emplace_back(ofm_map);
            token_idx += _cfg.mm_cfg.value().mm_tokens_per_image;
        } while (token_idx < input_token_ids.size());
    }
    return vision_ofm_maps;
}


std::optional<std::vector<uint32_t>> LanguageModel::run_model(
    std::span<const uint32_t> input_token_ids,
    std::optional<ChronoTimer> timer_ttft,
    std::optional<uint16_t> override_max_num_tokens,
    std::optional<std::set<uint32_t>> override_stop_token_ids,
    uint16_t stable_prefix_token_count
) {
    std::vector<uint32_t> compact_ids;
    if (_image_token_id && std::getenv("COUPANG_VISUAL_GRID") &&
        std::find(input_token_ids.begin(),input_token_ids.end(),*_image_token_id)!=input_token_ids.end()) {
        if (const auto grid = visual_grid(_cfg)) {
            if (override_max_num_tokens && *override_max_num_tokens < input_token_ids.size())
                throw std::invalid_argument("Visual prompt exceeds original context");
            compact_ids.assign(input_token_ids.begin(),input_token_ids.end());
            merge_visual_grid(compact_ids,*_image_token_id,&get_buffer("input_embeds"), *grid);
            if (override_max_num_tokens)
                *override_max_num_tokens -= input_token_ids.size()-compact_ids.size();
            input_token_ids = compact_ids;
            stable_prefix_token_count = 0;
            clear_cached_token_ids();
        }
    }
    // Update the state.
    _is_running = true;

    auto original_max_num_tokens = set_max_num_tokens(override_max_num_tokens);
    auto original_stop_token_ids = set_stop_token_ids(override_stop_token_ids);

    std::optional<std::vector<uint32_t>> output_token_ids{};

    // If the input is already greater than the cache size, no need to run the model.
    if (input_token_ids.size() > _max_num_tokens) {
        _notify_cache_full();
        output_token_ids = std::vector<uint32_t>();
    } else {
        _init_state_checkpoint_capture(input_token_ids.size(), stable_prefix_token_count);

        // Create input embeds from input token ids and image embeds.
        auto num_cached_tokens = _set_input_text_embeds(input_token_ids);

        // Prefill.
        auto token_id = run_model_prefill(input_token_ids, num_cached_tokens, timer_ttft);
        const auto output_token_id_begin = input_token_ids.size();
        if (!_is_running.load(std::memory_order_relaxed)) {
            // Do nothing.
        } else if (input_token_ids.size() == _max_num_tokens) {
            _notify_cache_full();
            output_token_ids = std::vector<uint32_t>();
        } else if (_stop_token_ids.contains(token_id)) {
            _notify_stop();
            output_token_ids = std::vector<uint32_t>{token_id};
        } else {
            // Decode.
            const auto uncached_tail = _run_model_decode_with_tail(input_token_ids.size(), token_id);
            output_token_ids = std::vector<uint32_t>(
                _cached_token_ids.begin() + output_token_id_begin, _cached_token_ids.end()
            );
            if (uncached_tail) output_token_ids->push_back(*uncached_tail);
        }
    }

    _rolling_checkpoint_slot = 0;
    _writable_checkpoint_slots = 0;
    _capture_state_checkpoints = false;

    // Wait until all the streaming finishes.
    _text_streamer.wait_streaming();

    // Restore the original values.
    set_max_num_tokens(original_max_num_tokens);
    set_stop_token_ids(original_stop_token_ids);

    if (_is_running) {
        _is_running = false;
        return output_token_ids;
    } else {
        return std::nullopt;
    }
}


std::optional<std::vector<uint32_t>> LanguageModel::run_model_speculative_decoding(
    LanguageModel& draft_lm, std::span<const uint32_t> input_token_ids,
    std::optional<uint16_t> override_max_num_tokens, std::optional<ChronoTimer> timer_ttft,
    GenerationPerformanceResult* performance_result) {
    return run_model_speculative_decoding(draft_lm, input_token_ids, override_max_num_tokens,
                                          timer_ttft, performance_result, 0);
}

std::optional<std::vector<uint32_t>> LanguageModel::run_model_speculative_decoding(
    LanguageModel& draft_lm, std::span<const uint32_t> input_token_ids,
    std::optional<uint16_t> override_max_num_tokens, std::optional<ChronoTimer> timer_ttft,
    GenerationPerformanceResult* performance_result, uint16_t stable_prefix_token_count) {
    if (!_cfg.lm_cfg.speculative_decoding_cfg.has_value() ||
        !draft_lm._cfg.lm_cfg.speculative_decoding_cfg.has_value()) {
        throw std::invalid_argument("Both models must contain speculative-decoding configuration");
    }
    const auto& target = _cfg.lm_cfg.speculative_decoding_cfg.value();
    const auto& draft = draft_lm._cfg.lm_cfg.speculative_decoding_cfg.value();
    if (target.is_draft || !draft.is_draft) {
        throw std::invalid_argument("Speculative decoding requires a target paired with a draft");
    }
    if (target.method != draft.method) {
        throw std::invalid_argument("Target and draft speculative methods do not match");
    }
    if (target.is_gemma4_mtp()) {
        return run_model_gemma4_mtp(draft_lm, input_token_ids, override_max_num_tokens, timer_ttft,
                                    performance_result);
    }
    if (_cfg.lm_cfg.hidden_size != draft_lm._cfg.lm_cfg.hidden_size ||
        _cfg.lm_cfg.token_cfg.vocab_size != draft_lm._cfg.lm_cfg.token_cfg.vocab_size) {
        throw std::invalid_argument("Target and draft hidden or vocabulary sizes do not match");
    }
    if (target.method == "dflash") {
        if (target.speculative_budget != draft.speculative_budget ||
            target.target_layer_ids != draft.target_layer_ids) {
            throw std::invalid_argument(
                "DFlash target and draft block configuration does not match");
        }
        if (_cfg.pipeline_cfg.input_token_group_size !=
            draft_lm._cfg.pipeline_cfg.input_token_group_size) {
            throw std::invalid_argument(
                "DFlash target and draft language group sizes do not match");
        }
        if (_cfg.pipeline_cfg.input_token_group_size <= target.speculative_budget) {
            throw std::invalid_argument("DFlash language group size must exceed the block size");
        }
        if (draft_lm._cfg.pipeline_cfg.max_num_tokens < _cfg.pipeline_cfg.max_num_tokens) {
            throw std::invalid_argument("DFlash draft cache is smaller than the target cache");
        }
        if (_cfg.pipeline_cfg.quantize_embeddings !=
            draft_lm._cfg.pipeline_cfg.quantize_embeddings) {
            throw std::invalid_argument(
                "DFlash target and draft embedding quantization modes do not match");
        }
        if (_cfg.pipeline_cfg.future_token_mask_size <= 1 ||
            draft_lm._cfg.pipeline_cfg.future_token_mask_size <= 1) {
            throw std::invalid_argument(
                "DFlash models require a multi-token future-mask configuration");
        }
        if (target.mask_token_id != draft.mask_token_id || draft.mask_token_id < 0 ||
            static_cast<uint32_t>(draft.mask_token_id) >= _cfg.lm_cfg.token_cfg.vocab_size) {
            throw std::invalid_argument("DFlash target and draft mask token IDs do not match");
        }
        return _run_model_dflash_speculative_decoding(
            draft_lm, input_token_ids, override_max_num_tokens, timer_ttft, performance_result,
            stable_prefix_token_count);
    }
    if (target.method == "eagle3") {
        return _run_model_eagle3_speculative_decoding(
            draft_lm, input_token_ids, override_max_num_tokens, timer_ttft, performance_result);
    }
    throw std::invalid_argument("Unsupported speculative-decoding method: " + target.method);
}

uint32_t LanguageModel::run_model_prefill(
    std::span<const uint32_t> input_token_ids,
    uint16_t num_cached_tokens,
    std::optional<ChronoTimer> timer_ttft
) {
    if (_uses_per_layer_inputs())
        _prompt_per_layer_token_ids = _get_per_layer_token_ids(input_token_ids);
    if (!timer_ttft.has_value())
        timer_ttft = ChronoTimer{true};
    _moe_phase = 0;
    _moe_stats[0].reset();
    const auto prefill_start = std::chrono::steady_clock::now();
    const uint16_t num_input_tokens = input_token_ids.size();
    const uint16_t group_size = _cfg.pipeline_cfg.input_token_group_size;
    uint16_t token_idx{};
    uint32_t next_token_id{};
    uint16_t last_group_valid_tokens = 0;
    num_cached_tokens = _prepare_state_checkpoints_for_prefill(num_cached_tokens);

    if (num_input_tokens == num_cached_tokens) {
        // All input tokens are already cached.
        if (num_cached_tokens < _cached_token_ids.size())
            next_token_id = _cached_token_ids[num_cached_tokens];
        else
            next_token_id = _cached_first_generated_token;
    } else if (_use_group_token_models && !_use_token_prefill(num_input_tokens - num_cached_tokens)) {
        const auto& offsets = _cfg.pipeline_cfg.input_token_group_offsets.value();
        const auto& num_tokens = _cfg.pipeline_cfg.input_token_group_size;
        auto it = offsets.end();
        while (it != offsets.begin()) {
            --it;
            token_idx = *it;
            if (*it > num_cached_tokens)
                continue;
            if (token_idx <= num_cached_tokens && token_idx + num_tokens > num_cached_tokens)
                break;
            // Number of cached tokens are greater than the supported group offsets.
            token_idx = num_cached_tokens;
            it = offsets.end();
            break;
        }

        while (token_idx < num_input_tokens) {
            if (it != offsets.end()) {
                assert(token_idx >= *it && token_idx < *it + num_tokens);
                token_idx = *it;
                last_group_valid_tokens = std::min(
                    num_input_tokens, static_cast<uint16_t>(token_idx + num_tokens)
                ) - token_idx;
                if (_uses_per_layer_inputs()) {
                    _compute_and_upload_per_layer_inputs_prefill(
                        num_tokens, token_idx, num_input_tokens
                    );
                }
                next_token_id = run_model_once(num_tokens, token_idx, num_input_tokens, 0);
                ++it;
                token_idx += num_tokens;
            } else {
                if (_uses_per_layer_inputs()) {
                    _compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
                }
                next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
                token_idx += 1;
            }
            if (!_is_running.load(std::memory_order_relaxed)) {
                if (!_cfg.lm_cfg.is_gemma4_mtp_target()) _notify_interrupt();
                _cached_token_ids.assign(
                    input_token_ids.begin(), input_token_ids.begin() + token_idx
                );
                return next_token_id;
            }
        }
        if (
            !_cached_states.empty()
            && last_group_valid_tokens > 0
            && last_group_valid_tokens < group_size
        ) {
            _move_state_tail_for_decode(last_group_valid_tokens);
        }
    } else {
        for (token_idx = num_cached_tokens; token_idx < num_input_tokens; ++token_idx) {
            if (_uses_per_layer_inputs()) {
                _compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
            }
            next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
            if (!_is_running.load(std::memory_order_relaxed)) {
                if (!_cfg.lm_cfg.is_gemma4_mtp_target()) _notify_interrupt();
                _cached_token_ids.assign(
                    input_token_ids.begin(), input_token_ids.begin() + token_idx + 1
                );
                return next_token_id;
            }
        }
    }
    _cached_token_ids.assign(input_token_ids.begin(), input_token_ids.end());
    if (_expert_stats && _cfg.lm_cfg.is_streamed_moe()) {
        _report_moe_stats(0, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - prefill_start).count(),
            num_input_tokens - num_cached_tokens);
    }
    _moe_phase = 1;
    _moe_stats[1].reset();
    auto duration = timer_ttft.value().stop();
    if (num_input_tokens < _max_num_tokens)
        _notify_first_token(next_token_id, duration);
    _cached_first_generated_token = next_token_id;
    return next_token_id;
}


void LanguageModel::run_model_decode(uint16_t num_input_tokens, uint32_t token_id) {
    (void)_run_model_decode_with_tail(num_input_tokens, token_id);
}

std::optional<uint32_t> LanguageModel::_run_model_decode_with_tail(
    uint16_t num_input_tokens, uint32_t token_id
) {
    ChronoTimer timer_tps(true);
    uint16_t token_idx;
    // Report streamed-MoE decode counters however the loop ends.
    struct DecodeStatsReport {
        LanguageModel* self;
        uint16_t first;
        const uint16_t* last;
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        ~DecodeStatsReport() {
            if (self->_expert_stats && self->_cfg.lm_cfg.is_streamed_moe()) {
                self->_report_moe_stats(1, std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start).count(), *last - first);
            }
        }
    } decode_report{this, num_input_tokens, &token_idx};
    const bool skip_unused = get_env_var("SIMA_LLIMA_SKIP_UNUSED_LAST_DECODE", false);
    for (token_idx = num_input_tokens; token_idx < _max_num_tokens; ++token_idx ) {
        // Prefill already emitted one token. At the output cap, this final token
        // need not be fed back through the model merely to append it to the cache.
        // Return it separately; cached token IDs continue to describe computed state.
        if (skip_unused && token_idx + 1 == _max_num_tokens) {
            _notify_cache_full();
            return token_id;
        }
        auto next_token_id = run_model_once(1, token_idx, num_input_tokens, token_id);
        _cached_token_ids.emplace_back(token_id);
        token_id = next_token_id;

        auto duration = timer_tps.stop(true);
        if (token_idx + 1 < _max_num_tokens) {
            _notify_new_token(next_token_id, duration);
            if (_stop_token_ids.contains(token_id)) {
                _notify_stop();
                return std::nullopt;
            }
        }
        if (!_is_running.load(std::memory_order_relaxed)) {
            _notify_interrupt();
            return std::nullopt;
        }
    }

    // Check if cache is full.
    if (token_idx == _max_num_tokens) {
        _notify_cache_full();
    }
    return std::nullopt;
}


LogLikelihoodResult LanguageModel::run_model_for_loglikelihood(
    std::span<const uint32_t> input_token_ids,
    size_t continuation_start,
    std::span<const uint32_t> continuation_token_ids,
    bool use_group_prefill
) {
    if (!_cfg.pipeline_cfg.return_logits) {
        throw std::runtime_error(
            "model not compiled with --return_logits; "
            "accuracy/loglikelihood tasks are unsupported"
        );
    }
    if (input_token_ids.empty()) {
        throw std::runtime_error("Loglikelihood request must include at least one input token");
    }
    if (input_token_ids.size() > _max_num_tokens) {
        throw std::runtime_error(
            fmt::format(
                "Loglikelihood input length {} exceeds max_num_tokens {}",
                input_token_ids.size(),
                _max_num_tokens
            )
        );
    }
    if (continuation_token_ids.empty()) {
        throw std::runtime_error("Loglikelihood request must include continuation token ids");
    }
    if (continuation_start > input_token_ids.size()) {
        throw std::runtime_error(
            fmt::format(
                "Continuation start {} exceeds input length {}",
                continuation_start,
                input_token_ids.size()
            )
        );
    }
    if (continuation_start + continuation_token_ids.size() > input_token_ids.size()) {
        throw std::runtime_error(
            fmt::format(
                "Continuation span [{}:{}) exceeds input length {}",
                continuation_start,
                continuation_start + continuation_token_ids.size(),
                input_token_ids.size()
            )
        );
    }

    _is_running = true;
    double total_logprob = 0.0;
    bool is_greedy = true;
    const size_t continuation_end = continuation_start + continuation_token_ids.size();
    size_t token_idx_begin = 0;

    auto score_current_logits = [this](uint32_t target_token_id) -> LogLikelihoodResult {
        MLABuffer* buf_ptr = &get_buffer("n1_buffer4");
        buf_ptr->invalidate_cache(
            0, static_cast<size_t>(_cfg.lm_cfg.token_cfg.vocab_size) *
                sizeof(Eigen::bfloat16)
        );

        const auto* logits_ptr = reinterpret_cast<const Eigen::bfloat16*>(
            buf_ptr->get_virtual_addr()
        );
        return score_logits(
            std::span<const Eigen::bfloat16>(logits_ptr, _cfg.lm_cfg.token_cfg.vocab_size),
            target_token_id
        );
    };

    try {
        const size_t group_size = _cfg.pipeline_cfg.input_token_group_size;
        const bool should_group_prefill = (
            use_group_prefill && _use_group_token_models && group_size > 1
        );
        if (!should_group_prefill) {
            // Single-token scoring rewrites the model cache from token zero without going
            // through run_model_prefill(), so the cached-token metadata is no longer valid.
            _cached_token_ids.clear();
            _prepare_state_checkpoints_for_prefill(0);
        }
        if (should_group_prefill) {
            create_input_buffers(input_token_ids);

            // Include the final context token so the grouped prefill output scores the first
            // continuation token, matching normal generation prefill behavior for short prompts.
            const size_t prefill_token_count = continuation_start + 1;
            std::span<const uint32_t> prefill_input_tokens(
                input_token_ids.data(), prefill_token_count
            );
            auto num_cached_tokens = _set_input_text_embeds(prefill_input_tokens);
            if (num_cached_tokens >= prefill_token_count && prefill_token_count > 0) {
                // Force the last prefill block to run so n1_buffer4 contains logits for the
                // final context token, not stale logits from a previous request.
                num_cached_tokens = static_cast<uint16_t>(prefill_token_count - 1);
            }
            run_model_prefill(prefill_input_tokens, num_cached_tokens, std::nullopt);
            if (!_is_running.load(std::memory_order_relaxed)) {
                throw std::runtime_error("Loglikelihood group prefill was interrupted");
            }
            const auto first_token_score = score_current_logits(continuation_token_ids[0]);
            total_logprob += first_token_score.logprob;
            is_greedy = is_greedy && first_token_score.is_greedy;
            token_idx_begin = prefill_token_count;
        }

        for (size_t token_idx = token_idx_begin; token_idx < input_token_ids.size(); ++token_idx) {
            if (token_idx >= continuation_start && token_idx < continuation_end) {
                const auto token_score = _run_model_once_for_loglikelihood(
                    static_cast<uint16_t>(token_idx),
                    input_token_ids[token_idx],
                    continuation_token_ids[token_idx - continuation_start]
                );
                total_logprob += token_score.logprob;
                is_greedy = is_greedy && token_score.is_greedy;
            } else {
                _run_model_once_for_loglikelihood_logits(
                    static_cast<uint16_t>(token_idx), input_token_ids[token_idx]
                );
            }
        }
    } catch (...) {
        _is_running = false;
        throw;
    }

    _is_running = false;
    return {total_logprob, is_greedy};
}


void LanguageModel::_run_model_once_for_loglikelihood_logits(
    uint16_t token_idx, uint32_t input_token_id
) {
    constexpr uint16_t num_tokens = 1;
    const uint16_t next_token_idx = token_idx + 1;
    _logger->info("Processing token no. {}-{}", token_idx, next_token_idx);

    // Loglikelihood only needs the single-token decode path to refresh n1_buffer4.
    // Keep this separate from run_model_once(), which is shared by normal generation.
    MLABuffer* normal_input_buf = &get_buffer(_embedding_offload ? "offload_decode_embeds" : "embeddings");
    const uint32_t normal_input_row = _embedding_offload ? 0 : input_token_id;
    MLABuffer* normal_scale_buf = _cfg.pipeline_cfg.quantize_embeddings
        ? &get_buffer(_embedding_offload ? "offload_decode_scales" : "embedding_scales") : nullptr;
    if (_embedding_offload) _gather_embedding_rows({&input_token_id, 1}, *normal_input_buf, normal_scale_buf);

    if (_uses_per_layer_inputs()) {
        LanguageModelMapKey per_layer_key{num_tokens, 0, 0};
        std::map<uint8_t, MLABufferSlice> per_layer_ifm_map;
        const uint32_t per_layer_token_id = (
            _image_token_id.has_value() && input_token_id == _image_token_id.value()
        ) ? _pad_token_id.value() : input_token_id;
        const size_t shard_idx = (
            per_layer_token_id / _per_layer_embedding_rows_per_shard
        );
        const size_t row_in_shard = _embedding_offload ? 0 : (
            per_layer_token_id % _per_layer_embedding_rows_per_shard
        );
        if (_embedding_offload) _upload_per_layer_embedding_rows({&per_layer_token_id, 1}, 1);
        auto* shard = _embedding_offload ? &get_buffer("per_layer_emb_staging_n1") : _per_layer_embedding_shards[shard_idx];
        per_layer_ifm_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(0),
            std::forward_as_tuple(
                shard,
                std::vector<uint32_t>{static_cast<uint32_t>(row_in_shard), 0},
                std::vector<uint32_t>{1, static_cast<uint32_t>(shard->get_shape().back())}
            )
        );
        per_layer_ifm_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(_cfg.pipeline_cfg.quantize_embeddings ? 2 : 1),
            std::forward_as_tuple(
                normal_input_buf,
                std::vector<uint32_t>{normal_input_row, 0},
                std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}
            )
        );
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            per_layer_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(1),
                std::forward_as_tuple(
                    &get_buffer("per_layer_embedding_scales"),
                    std::vector<uint32_t>{per_layer_token_id, 0},
                    std::vector<uint32_t>{1, 1}
                )
            );
            per_layer_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(3),
                std::forward_as_tuple(
                    normal_scale_buf,
                    std::vector<uint32_t>{normal_input_row, 0},
                    std::vector<uint32_t>{1, 1}
                )
            );
        }
        _per_layer_model_map.at(per_layer_key).add_to_queue(&per_layer_ifm_map);
    }

    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        LanguageModelMapKey model_key(num_tokens, layer_idx, 0);

        std::map<uint8_t, MLABufferSlice> ifm_map;
        if (layer_idx == 0) {
            ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(0),
                std::forward_as_tuple(
                    normal_input_buf,
                    std::vector<uint32_t>{normal_input_row, 0},
                    std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}
                )
            );
        }
        if (
            _cfg.lm_cfg.layer_types[layer_idx] == "full_attention"
            || _cfg.lm_cfg.layer_types[layer_idx] == "sliding_attention"
        ) {
            const auto attn_models = _bind_attn_models(
                num_tokens, token_idx, layer_idx, normal_scale_buf, normal_input_row
            );
            attn_models.pre->add_to_queue(&ifm_map);
            attn_models.cache->add_to_queue();
            if (_cfg.lm_cfg.is_moe()) {
                _run_moe_post(&ifm_map, num_tokens, layer_idx);
            } else {
                attn_models.post->add_to_queue(&ifm_map);
            }
        } else if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
            LanguageModelMapKey conv_model_key(num_tokens, layer_idx, 0);
            if (_cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0) {
                _conv_model_map.at(conv_model_key)._bind_ifm(
                    1, normal_scale_buf, {normal_input_row, 0}
                );
            }
            _conv_model_map.at(conv_model_key).add_to_queue(&ifm_map);

            if (layer_idx != (_cfg.lm_cfg.num_hidden_layers - 1)) {
                continue;
            }

            ifm_map.clear();
            _conv_final_model_map.at(conv_model_key).add_to_queue(&ifm_map);
        } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
            LanguageModelMapKey linear_model_key(num_tokens, layer_idx, 0);
            if (_cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0) {
                _linear_model_map.at(linear_model_key)._bind_ifm(
                    1, normal_scale_buf, {normal_input_row, 0}
                );
            }
            _linear_model_map.at(linear_model_key).add_to_queue(&ifm_map);
            if (_cfg.lm_cfg.is_streamed_moe()) {
                // The router reads the linear unit's residual sum, not the layer input.
                _run_streamed_moe_post(nullptr, num_tokens, layer_idx);
            }
        } else {
            throw std::runtime_error(
                std::string("Unsupported layer type: ") + _cfg.lm_cfg.layer_types[layer_idx]
            );
        }
    }

    MLAModelWithBuffer::run_queue();
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
            get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).swap_storage(
                get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx))
            );
        }
    }

}


LogLikelihoodResult LanguageModel::_run_model_once_for_loglikelihood(
    uint16_t token_idx, uint32_t input_token_id, uint32_t target_token_id
) {
    if (!_cfg.pipeline_cfg.return_logits) {
        throw std::runtime_error(
            "model not compiled with --return_logits; "
            "accuracy/loglikelihood tasks are unsupported"
        );
    }

    _run_model_once_for_loglikelihood_logits(token_idx, input_token_id);

    MLABuffer* buf_ptr = &get_buffer("n1_buffer4");
    buf_ptr->invalidate_cache(
        0, static_cast<size_t>(_cfg.lm_cfg.token_cfg.vocab_size) *
            sizeof(Eigen::bfloat16)
    );

    const auto* logits_ptr = reinterpret_cast<const Eigen::bfloat16*>(
        buf_ptr->get_virtual_addr()
    );
    return score_logits(
        std::span<const Eigen::bfloat16>(logits_ptr, _cfg.lm_cfg.token_cfg.vocab_size),
        target_token_id
    );
}


void LanguageModel::_upload_group_future_token_masks(
    uint16_t num_tokens,
    uint16_t token_idx
) {
    if (
        num_tokens != _cfg.pipeline_cfg.input_token_group_size
        || num_tokens == _cfg.lm_cfg.get_single_num_tokens()
    ) {
        return;
    }

    auto upload_group_mask = [&](
        const std::string& name,
        const std::string& layer_type,
        uint16_t cache_token_idx_begin
    ) {
        const uint16_t effective_context = token_idx + num_tokens - cache_token_idx_begin;
        const uint16_t mask_size = _get_cache_mask_size(
            layer_type, effective_context, true
        );
        if (mask_size <= num_tokens) {
            return;
        }
        const uint16_t effective_token_idx = token_idx - cache_token_idx_begin;
        const uint16_t aligned_context = std::min<uint16_t>(
            round_up_to(effective_context, mask_size),
            _cfg.pipeline_cfg.max_num_tokens
        );
        std::vector<Eigen::bfloat16> mask(
            num_tokens * aligned_context,
            std::numeric_limits<Eigen::bfloat16>::lowest()
        );
        for (uint16_t row = 0; row < num_tokens; ++row) {
            std::fill_n(
                mask.begin() + row * aligned_context,
                effective_token_idx + row + 1,
                Eigen::bfloat16{0.0f}
            );
        }
        get_buffer(name).upload_raw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
    };

    upload_group_mask(
        "group_future_token_mask", "full_attention", 0
    );
    if (_cfg.lm_cfg.attn_cfg.swa_enable) {
        const uint16_t cache_token_idx_begin = _get_cache_token_idx_begin(
            num_tokens, token_idx, "sliding_attention"
        );
        upload_group_mask(
            "group_sliding_future_token_mask", "sliding_attention", cache_token_idx_begin
        );
    }
}


uint32_t LanguageModel::run_model_once(
    uint16_t num_tokens,
    uint16_t token_idx,
    uint16_t num_input_tokens,
    uint32_t token_id,
    std::vector<Eigen::bfloat16>* logits_ptr
) {
    if (token_idx == 0 && logits_ptr)
        _prepare_state_checkpoints_for_prefill(0);

    uint16_t next_token_idx;
    if (num_tokens > 1) {
        next_token_idx = std::min(num_input_tokens, uint16_t(token_idx + num_tokens));
    } else {
        next_token_idx = token_idx + 1;
    }
    auto use_input_tokens = token_idx < num_input_tokens;
    _logger->info("Processing token no. {}-{}", token_idx, next_token_idx);

    _upload_group_future_token_masks(num_tokens, token_idx);
    // Rows of this chunk that hold prompt tokens (the rest of a group chunk is padding).
    _moe_valid_rows = num_tokens > 1 ? static_cast<uint16_t>(next_token_idx - token_idx) : 1;

    MLABuffer* normal_input_buf;
    MLABuffer* normal_scale_buf = nullptr;
    uint32_t normal_input_row;
    uint32_t normal_input_num_tokens;
    if (use_input_tokens) {
        normal_input_buf = &get_buffer("input_embeds");
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            normal_scale_buf = &get_buffer("input_embedding_scales");
        }
        if (_embedding_offload) _prepare_offloaded_prompt(num_tokens, token_idx);
        normal_input_row = _embedding_offload && _embedding_offload->chunk_staging ? 0 : token_idx;
        normal_input_num_tokens = num_tokens;
    } else {
        normal_input_buf = &get_buffer(_embedding_offload ? "offload_decode_embeds" : "embeddings");
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            normal_scale_buf = &get_buffer(_embedding_offload ? "offload_decode_scales" : "embedding_scales");
        }
        normal_input_row = _embedding_offload ? 0 : token_id;
        normal_input_num_tokens = 1;
        if (_embedding_offload) _gather_embedding_rows({&token_id, 1}, *normal_input_buf, normal_scale_buf);
    }

    // Run the standalone per-layer projection model before the transformer stack (Gemma4 only).
    // Quantized IFMs are ordered as [per-layer embedding, its scale, normal embedding,
    // its scale]. Without quantization, the two embedding IFMs remain adjacent.
    if (_uses_per_layer_inputs()) {
        LanguageModelMapKey per_layer_key{num_tokens, 0, 0};
        std::map<uint8_t, MLABufferSlice> per_layer_ifm_map;
        if (!use_input_tokens) {
            // Resident decode binds its shard row; offloaded decode fills n1 staging.
            const uint32_t per_layer_token_id = (
                _image_token_id.has_value() && token_id == _image_token_id.value()
            ) ? _pad_token_id.value() : token_id;
            const size_t shard_idx = (
                per_layer_token_id / _per_layer_embedding_rows_per_shard
            );
            const size_t row_in_shard = _embedding_offload ? 0 : (
                per_layer_token_id % _per_layer_embedding_rows_per_shard
            );
            if (_embedding_offload) _upload_per_layer_embedding_rows({&per_layer_token_id, 1}, 1);
            auto* shard = _embedding_offload ? &get_buffer("per_layer_emb_staging_n1") : _per_layer_embedding_shards[shard_idx];
            per_layer_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(0),
                std::forward_as_tuple(
                    shard,
                    std::vector<uint32_t>{static_cast<uint32_t>(row_in_shard), 0},
                    std::vector<uint32_t>{1, static_cast<uint32_t>(shard->get_shape().back())}
                )
            );
            if (_cfg.pipeline_cfg.quantize_embeddings) {
                per_layer_ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(1),
                    std::forward_as_tuple(
                        &get_buffer("per_layer_embedding_scales"),
                        std::vector<uint32_t>{per_layer_token_id, 0},
                        std::vector<uint32_t>{1, 1}
                    )
                );
            }
        }
        per_layer_ifm_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(_cfg.pipeline_cfg.quantize_embeddings ? 2 : 1),
            std::forward_as_tuple(
                normal_input_buf,
                std::vector<uint32_t>{normal_input_row, 0},
                std::vector<uint32_t>{normal_input_num_tokens, _cfg.lm_cfg.hidden_size}
            )
        );
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            per_layer_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(3),
                std::forward_as_tuple(
                    normal_scale_buf,
                    std::vector<uint32_t>{normal_input_row, 0},
                    std::vector<uint32_t>{normal_input_num_tokens, 1}
                )
            );
        }
        _per_layer_model_map.at(per_layer_key).add_to_queue(&per_layer_ifm_map);
    }

    if (num_tokens > 1 && _has_linear_attention_layers()) {
        const uint16_t valid_tokens = next_token_idx - token_idx;
        std::vector<Eigen::bfloat16> valid_mask(num_tokens, Eigen::bfloat16(0.0f));
        std::fill_n(valid_mask.begin(), valid_tokens, Eigen::bfloat16(1.0f));
        get_buffer("linear_valid_mask").upload(valid_mask.data());
    }

    const bool direct_dflash_capture = (
        _cfg.lm_cfg.is_dflash()
        && !_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft
        && num_tokens == _cfg.pipeline_cfg.input_token_group_size
    );
    MLABuffer* dflash_layer_input = nullptr;
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        LanguageModelMapKey model_key(num_tokens, layer_idx, 0);

        std::map<uint8_t, MLABufferSlice> ifm_map;
        if (layer_idx == 0) {
            ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(0),
                std::forward_as_tuple(
                    normal_input_buf,
                    std::vector<uint32_t>{normal_input_row, 0},
                    std::vector<uint32_t>{normal_input_num_tokens, _cfg.lm_cfg.hidden_size}
                )
            );
        } else if (dflash_layer_input != nullptr) {
            ifm_map.emplace(
                0,
                MLABufferSlice{
                    dflash_layer_input,
                    {0, 0},
                    {num_tokens, _cfg.lm_cfg.hidden_size}
                }
            );
        }

        MLABuffer* dflash_capture_buffer = nullptr;
        std::map<uint8_t, MLABufferSlice> ofm_map;
        if (direct_dflash_capture && layer_idx < _cfg.lm_cfg.num_hidden_layers - 1) {
            dflash_capture_buffer = _get_dflash_hidden_buffer(num_tokens, layer_idx);
            if (dflash_capture_buffer != nullptr) {
                ofm_map.emplace(
                    0,
                    MLABufferSlice{
                        dflash_capture_buffer,
                        {0, 0},
                        {num_tokens, _cfg.lm_cfg.hidden_size}
                    }
                );
            }
        }
        auto* output_overrides = ofm_map.empty() ? nullptr : &ofm_map;
        if (
            _cfg.lm_cfg.layer_types[layer_idx] == "full_attention"
            || _cfg.lm_cfg.layer_types[layer_idx] == "sliding_attention"
        ) {
            const auto attn_models = _bind_attn_models(
                num_tokens, token_idx, layer_idx, normal_scale_buf, normal_input_row
            );
            attn_models.pre->add_to_queue(&ifm_map);

            if (
                num_input_tokens > next_token_idx
                && layer_idx == _cfg.lm_cfg.num_hidden_layers - 1
            ) {
                break;
            }

            attn_models.cache->add_to_queue();

            const bool is_draft = _cfg.lm_cfg.is_spec_decode()
                && _cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
            const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
            // Using the single post for the target's final layer is valid only when the
            // draft does not require that layer's hidden states. If it does, use the
            // group post for the final layer so all group hidden states remain available.
            const bool use_single_post_for_target_group = (
                _cfg.lm_cfg.is_spec_decode()
                && !is_draft
                && num_tokens != single_num_tokens
                && layer_idx == _cfg.lm_cfg.num_hidden_layers - 1
            );

            // Non-spec uses n1 for the final row. Target speculative prefill reuses
            // the compiled verification width with a contiguous window containing that row.
            if (num_tokens > 1 && layer_idx == _cfg.lm_cfg.num_hidden_layers - 1
                && !_cfg.lm_cfg.is_spec_decode()) {
                const uint32_t last_valid_row = num_input_tokens - 1 - token_idx;
                ifm_map.clear();
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        nullptr,
                        std::vector<uint32_t>{last_valid_row, 0},
                        std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}
                    )
                );
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(1),
                    std::forward_as_tuple(
                        nullptr,
                        std::vector<uint32_t>{last_valid_row, 0},
                        std::vector<uint32_t>{
                            1,
                            _cfg.lm_cfg.attn_cfg.get_q_size(_cfg.lm_cfg.layer_types[layer_idx])
                        }
                    )
                );
                uint8_t post_ifm_idx = 2;
                if (_uses_per_layer_inputs()) {
                    const uint32_t layer_row_offset =
                        static_cast<uint32_t>(layer_idx) * num_tokens;
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx++),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{layer_row_offset + last_valid_row, 0},
                            std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size_per_layer_input}
                        )
                    );
                }
                if (_cfg.lm_cfg.attn_cfg.attn_output_gate) {
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx++),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{last_valid_row, 0},
                            std::vector<uint32_t>{
                                1,
                                _cfg.lm_cfg.attn_cfg.get_q_size(
                                    _cfg.lm_cfg.layer_types[layer_idx]
                                )
                            }
                        )
                    );
                }
                if (
                    _cfg.vm_cfg.has_value()
                    && layer_idx < _cfg.vm_cfg.value().deepstack_visual_indexes.size()
                ) {
                    const auto buf_name = fmt::format(
                        "deepstack_feature_l{}_cache", layer_idx
                    );
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{token_idx + last_valid_row, 0},
                            std::vector<uint32_t>{
                                1,
                                static_cast<uint32_t>(get_buffer(buf_name).get_shape().back())
                            }
                        )
                    );
                }
            }
            if (use_single_post_for_target_group) {
                const uint32_t last_valid_row = num_input_tokens - 1 - token_idx;
                const uint32_t slice_start = last_valid_row >= single_num_tokens - 1
                    ? last_valid_row - (single_num_tokens - 1)
                    : 0;

                ifm_map.clear();
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        dflash_layer_input,
                        std::vector<uint32_t>{slice_start, 0},
                        std::vector<uint32_t>{single_num_tokens, _cfg.lm_cfg.hidden_size}
                    )
                );
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(1),
                    std::forward_as_tuple(
                        nullptr,
                        std::vector<uint32_t>{slice_start, 0},
                        std::vector<uint32_t>{
                            single_num_tokens,
                            _cfg.lm_cfg.attn_cfg.get_q_size(_cfg.lm_cfg.layer_types[layer_idx])
                        }
                    )
                );
                uint8_t post_ifm_idx = 2;
                if (_uses_per_layer_inputs()) {
                    const uint32_t layer_row_offset =
                        static_cast<uint32_t>(layer_idx) * num_tokens;
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx++),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{layer_row_offset + slice_start, 0},
                            std::vector<uint32_t>{
                                single_num_tokens,
                                _cfg.lm_cfg.hidden_size_per_layer_input
                            }
                        )
                    );
                }
                if (_cfg.lm_cfg.attn_cfg.attn_output_gate) {
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx++),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{slice_start, 0},
                            std::vector<uint32_t>{
                                single_num_tokens,
                                _cfg.lm_cfg.attn_cfg.get_q_size(
                                    _cfg.lm_cfg.layer_types[layer_idx]
                                )
                            }
                        )
                    );
                }
                if (
                    _cfg.vm_cfg.has_value()
                    && layer_idx < _cfg.vm_cfg.value().deepstack_visual_indexes.size()
                ) {
                    const auto buf_name = fmt::format("deepstack_feature_l{}_cache", layer_idx);
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(post_ifm_idx),
                        std::forward_as_tuple(
                            nullptr,
                            std::vector<uint32_t>{token_idx + slice_start, 0},
                            std::vector<uint32_t>{
                                single_num_tokens,
                                static_cast<uint32_t>(get_buffer(buf_name).get_shape().back())
                            }
                        )
                    );
                }
            }
            if (_uses_per_layer_inputs() && num_tokens > 1
                && layer_idx == _cfg.lm_cfg.num_hidden_layers - 1
                && !_cfg.lm_cfg.is_spec_decode()) {
                uint32_t layer_row_offset = static_cast<uint32_t>(layer_idx) * num_tokens;
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(2),
                    std::forward_as_tuple(
                        nullptr,
                        std::vector<uint32_t>{
                            layer_row_offset + static_cast<uint32_t>(num_input_tokens - 1 - token_idx), 0
                        },
                        std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size_per_layer_input}
                    )
                );
            }
            if (_cfg.lm_cfg.is_moe()) {
                _run_moe_post(&ifm_map, num_tokens, layer_idx);
            } else {
                attn_models.post->add_to_queue(&ifm_map, output_overrides);
            }

        } else if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
            LanguageModelMapKey conv_model_key(num_tokens, layer_idx, 0);
            if (_cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0) {
                _conv_model_map.at(conv_model_key)._bind_ifm(
                    1, normal_scale_buf, {normal_input_row, 0}
                );
            }
            _conv_model_map.at(conv_model_key).add_to_queue(&ifm_map);

            if (
                num_input_tokens > next_token_idx
                || layer_idx != (_cfg.lm_cfg.num_hidden_layers - 1)
            ) {
                continue;
            }

            ifm_map.clear();
            if (num_tokens > 1) {
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        nullptr,
                        std::vector<uint32_t>{
                            static_cast<uint32_t>(num_input_tokens - 1 - token_idx), 0
                        },
                        std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}
                    )
                );
            }
            _conv_final_model_map.at(conv_model_key).add_to_queue(&ifm_map);
        } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
            LanguageModelMapKey linear_model_key(num_tokens, layer_idx, 0);
            if (_cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0) {
                _linear_model_map.at(linear_model_key)._bind_ifm(
                    1, normal_scale_buf, {normal_input_row, 0}
                );
            }
            _linear_model_map.at(linear_model_key).add_to_queue(
                &ifm_map, output_overrides
            );
            if (_cfg.lm_cfg.is_streamed_moe()) {
                // The router reads the linear unit's residual sum, not the layer input.
                _run_streamed_moe_post(nullptr, num_tokens, layer_idx);
            }
        } else {
            throw std::runtime_error(
                std::string("Unsupported layer type: ") + _cfg.lm_cfg.layer_types[layer_idx]
            );
        }

        dflash_layer_input = dflash_capture_buffer;

        if (
            _cfg.lm_cfg.is_spec_decode()
            && !_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft
            && _cfg.lm_cfg.speculative_decoding_cfg->is_eagle3()
            && layer_idx < _cfg.lm_cfg.num_hidden_layers - 1
        ) {
            const uint8_t num_layers = _cfg.lm_cfg.num_hidden_layers;
            const std::vector<uint8_t> capture_layers{
                2,
                static_cast<uint8_t>(num_layers / 2),
                static_cast<uint8_t>(num_layers - 3),
            };
            const auto it = std::find(
                capture_layers.begin(), capture_layers.end(), layer_idx
            );
            if (it != capture_layers.end()) {
                MLAModelWithBuffer::run_queue();
                const size_t capture_idx = std::distance(capture_layers.begin(), it);
                if (_eagle3_intermediate_hidden_states.size() < capture_layers.size()) {
                    _eagle3_intermediate_hidden_states.resize(capture_layers.size());
                }
                auto& buffer = get_buffer(fmt::format("n{}_buffer1", num_tokens));
                auto& capture = _eagle3_intermediate_hidden_states[capture_idx];
                capture.resize(static_cast<size_t>(num_tokens) * _cfg.lm_cfg.hidden_size);
                buffer.download(capture.data());
            }
        }
    }

    // Run all the queued models.
    MLAModelWithBuffer::run_queue();
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
            get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).swap_storage(
                get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx))
            );
        }
    }
    // If this run landed exactly on a checkpoint boundary, save the tail.
    const bool save_checkpoint = (
        _capture_state_checkpoints
        && std::binary_search(
            _checkpoint_boundaries.begin(), _checkpoint_boundaries.end(), next_token_idx
        )
    );
    if (save_checkpoint) {
        // A partial prefill group can land exactly on a checkpoint boundary.
        _save_state_checkpoint(
            next_token_idx, num_tokens, next_token_idx - token_idx,
            token_idx < num_input_tokens
        );
    }

    if (logits_ptr) {
        assert(num_tokens == 1 && _cfg.pipeline_cfg.return_logits);
        MLABuffer* buf_ptr = &get_buffer("n1_buffer4");
        buf_ptr->invalidate_cache(
            0, static_cast<size_t>(_cfg.lm_cfg.token_cfg.vocab_size) *
                sizeof(Eigen::bfloat16)
        );

        // Append the logits.
        auto* ptr = reinterpret_cast<Eigen::bfloat16*>(buf_ptr->get_virtual_addr());
        logits_ptr->insert(logits_ptr->end(), ptr, ptr + _cfg.lm_cfg.token_cfg.vocab_size);

        // Return dummy token id.
        return 0;
    }

    // Find the next token id.
    uint32_t next_token_id;
    if (num_input_tokens <= next_token_idx) {
        if (_cfg.lm_cfg.is_spec_decode()) {
            const bool is_draft = _cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
            const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
            const uint32_t last_valid_row = num_input_tokens - 1 - token_idx;
            const bool used_single_post_for_target_group = (
                !is_draft && num_tokens != single_num_tokens
            );
            const uint32_t slice_start = (
                used_single_post_for_target_group
                && last_valid_row >= single_num_tokens - 1
            ) ? last_valid_row - (single_num_tokens - 1) : 0;
            const uint32_t row = last_valid_row - slice_start;
            const uint16_t logits_num_tokens = used_single_post_for_target_group
                ? single_num_tokens
                : num_tokens;
            const uint32_t vocab_size = _cfg.lm_cfg.get_lm_head_output_size();

            if (_cfg.lm_cfg.lm_head_num_splits == 1) {
                MLABuffer* buf_ptr = &get_buffer(
                    fmt::format("n{}_buffer4", logits_num_tokens)
                );
                const size_t row_bytes =
                    static_cast<size_t>(vocab_size) * sizeof(Eigen::bfloat16);
                const size_t row_offset = static_cast<size_t>(row) * row_bytes;
                buf_ptr->invalidate_cache(row_offset, row_bytes);
                auto* ptr = reinterpret_cast<Eigen::bfloat16*>(
                    static_cast<uint8_t*>(buf_ptr->get_virtual_addr()) + row_offset
                );
                uint32_t best_idx = 0;
                Eigen::bfloat16 best_val = ptr[0];
                for (uint32_t i = 1; i < vocab_size; ++i) {
                    if (ptr[i] > best_val) {
                        best_val = ptr[i];
                        best_idx = i;
                    }
                }
                next_token_id = best_idx;
            } else {
                // Splits: argmax across all split buffers at this row.
                const auto& split_dim = _cfg.lm_cfg.lm_head_split_dim;
                uint32_t best_idx = 0;
                Eigen::bfloat16 best_val = std::numeric_limits<Eigen::bfloat16>::lowest();
                uint32_t i = 0;
                for (uint32_t split_begin = 0; split_begin < vocab_size; split_begin += split_dim, ++i) {
                    uint32_t split_size = std::min(vocab_size, split_begin + split_dim) - split_begin;
                    MLABuffer* buf_ptr = &get_buffer(
                        fmt::format("n{}_lm_split{}", logits_num_tokens, i)
                    );
                    const size_t row_bytes =
                        static_cast<size_t>(split_size) * sizeof(Eigen::bfloat16);
                    const size_t row_offset = static_cast<size_t>(row) * row_bytes;
                    buf_ptr->invalidate_cache(row_offset, row_bytes);
                    auto* ptr = reinterpret_cast<Eigen::bfloat16*>(
                        static_cast<uint8_t*>(buf_ptr->get_virtual_addr()) + row_offset
                    );
                    for (uint32_t j = 0; j < split_size; ++j) {
                        if (ptr[j] > best_val) {
                            best_val = ptr[j];
                            best_idx = split_begin + j;
                        }
                    }
                }
                next_token_id = best_idx;
            }
            if (_cfg.lm_cfg.is_gemma4_mtp_target()) {
                auto hidden_rows = _read_gemma4_mtp_target_hidden_rows(
                    logits_num_tokens, static_cast<uint16_t>(row + 1)
                );
                const size_t hidden_size = _cfg.lm_cfg.hidden_size;
                const auto row_begin = hidden_rows.begin()
                    + static_cast<std::ptrdiff_t>(row * hidden_size);
                _gemma4_mtp_prefill_hidden_state.emplace(
                    row_begin,
                    row_begin + static_cast<std::ptrdiff_t>(hidden_size)
                );
            }
        } else {
            // Non-spec: read from single n1_buffer4
            MLABuffer* buf_ptr = &get_buffer("n1_buffer4");
            const size_t result_bytes = _need_argmax
                ? static_cast<size_t>(_cfg.lm_cfg.token_cfg.vocab_size) *
                      sizeof(Eigen::bfloat16)
                : sizeof(uint32_t);
            buf_ptr->invalidate_cache(0, result_bytes);
            if (_need_argmax) {
                next_token_id = _calc_next_token_id(buf_ptr);
            } else {
                auto* ptr = reinterpret_cast<uint32_t*>(buf_ptr->get_virtual_addr());
                next_token_id = ptr[0];
            }
        }
    } else {
        next_token_id = 0;
    }
    return next_token_id;
}


void LanguageModel::_initialize() {
    const auto init_start = std::chrono::steady_clock::now();
    _logger->info("Language model initialize starting ...");
    const bool draft_model = _cfg.lm_cfg.is_spec_decode()
        && _cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
    const auto mode = embedding_offload_mode();
    if (!draft_model && mode != EmbeddingOffloadMode::Off) {
        const auto normal = _devkit_dir / (_cfg.language_model_name + "_embeddings.bin");
        const auto per_layer = _devkit_dir / (_cfg.language_model_name + "_per_layer_embeddings.bin");
        const bool offload_enabled = mode == EmbeddingOffloadMode::On
            || (std::filesystem::is_regular_file(normal)
                && (!_uses_per_layer_inputs() || std::filesystem::is_regular_file(per_layer)));
        if (offload_enabled) {
            auto offload = std::make_shared<EmbeddingOffload>();
            const size_t elem = _cfg.pipeline_cfg.quantize_embeddings ? 1 : 2;
            const size_t vocab = _cfg.lm_cfg.token_cfg.vocab_size;
            offload->normal = std::make_unique<DiskEmbeddingTable>(normal, vocab, _cfg.lm_cfg.hidden_size * elem);
            if (_uses_per_layer_inputs()) {
                offload->per_layer = std::make_unique<DiskEmbeddingTable>(per_layer, vocab,
                    static_cast<size_t>(_cfg.lm_cfg.num_hidden_layers) * _cfg.lm_cfg.hidden_size_per_layer_input * elem);
            }
            _embedding_offload = std::move(offload);
            _logger->info("Embedding offload enabled (scales remain in DRAM)");
            if (!embedding_file_on_nvme(normal)
                || (_uses_per_layer_inputs() && !embedding_file_on_nvme(per_layer))) {
                _logger->warn("Embedding offload is enabled on non-NVMe storage; performance may be reduced. "
                    "Set SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off to keep embeddings in DRAM.");
            }
        } else {
            _logger->info("Embedding offload auto: resident DRAM (raw tables are unavailable)");
        }
    } else if (!draft_model) {
        _logger->info("Embedding offload disabled: resident DRAM");
    }
    BaseModel::_initialize();

    // Define and load the models in parallel.
    _define_models();
    MLAModelWithBuffer::load_all_models(_elf_dir / _cfg.language_model_name, _files.get());

    // Resolve the MoE host round-trip handles once (buffers allocated above).
    if (_cfg.lm_cfg.is_streamed_moe()) {
        _init_expert_streaming();
    } else if (_cfg.lm_cfg.is_moe()) {
        _init_moe_host_cache();
    }

    // Upload language embeddings (drafts use the target's embeddings, so skip).
    const bool is_eagle3_draft = _cfg.lm_cfg.is_eagle3_draft();
    if (!draft_model) {
        if (!_embedding_offload) {
            const auto embeddings_bin = "devkit/" + _cfg.language_model_name + "_embeddings.bin";
            // The .bin file is optional. Use exists() to check softly: if it
            // is there, exists() pulls it and we use it; if it is missing we
            // fall back to the required .npy below with get_path(), which
            // pulls it and fails loudly if it is not there either. Both go
            // through _files, so PCIe and disk take the same path. Do NOT use
            // get_path() for the optional check — it throws when the file is
            // missing.
            if (_files->exists(embeddings_bin)) {
                load_whole_file(get_buffer("embeddings"), *_files->open_stream(embeddings_bin),
                                embeddings_bin);
            } else {
                // Compatibility with packages generated before raw embedding files were introduced.
                const auto embeddings_npy = "devkit/" + _cfg.language_model_name + "_embeddings.npy";
                auto embeddings_tensor = cnpy::npy_load(_files->get_path(embeddings_npy));
                // cnpy has read the whole file into memory, so the disk copy
                // is no longer needed (over PCIe this frees recv_root space).
                _files->release(embeddings_npy);
                get_buffer("embeddings").upload(embeddings_tensor.data<void>());
            }
        }
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            const auto scale_file =
                "devkit/" + _cfg.language_model_name + "_embedding_scales.bin";
            load_whole_file(get_buffer("embedding_scales"), *_files->open_stream(scale_file),
                            scale_file);
        }
    } else if (is_eagle3_draft) {
        // Load d2t mapping (int64 in npy, narrows to int32 — values fit easily).
        auto d2t_tensor = cnpy::npy_load(_files->get_path("devkit/d2t.npy"));
        _files->release("devkit/d2t.npy");   // already in memory
        const int64_t* src = d2t_tensor.data<int64_t>();
        const size_t n = d2t_tensor.num_vals;
        _d2t.resize(n);
        for (size_t i = 0; i < n; ++i) {
            _d2t[i] = static_cast<int32_t>(src[i]);
        }
        _logger->info("Loaded d2t mapping with {} entries", _d2t.size());
    } else if (
        _cfg.lm_cfg.speculative_decoding_cfg
        && _cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings
    ) {
        const auto ordering_file_name = _files->get_path("devkit/gemma4_token_ordering.npy");
        const auto ordering_tensor = cnpy::npy_load(ordering_file_name);
        _files->release("devkit/gemma4_token_ordering.npy");
        const size_t vocab_size = _cfg.lm_cfg.token_cfg.vocab_size;
        if (
            ordering_tensor.word_size != sizeof(int64_t)
            || ordering_tensor.num_vals != vocab_size
        ) {
            throw std::runtime_error(fmt::format(
                "Invalid Gemma4 MTP token ordering in {}: expected {} int64 entries",
                ordering_file_name.string(),
                vocab_size
            ));
        }
        if (
            _cfg.lm_cfg.speculative_decoding_cfg->num_centroids == 0
            || vocab_size % _cfg.lm_cfg.speculative_decoding_cfg->num_centroids != 0
            || _cfg.lm_cfg.speculative_decoding_cfg->centroid_intermediate_top_k == 0
            || _cfg.lm_cfg.speculative_decoding_cfg->centroid_intermediate_top_k
                > _cfg.lm_cfg.speculative_decoding_cfg->num_centroids
        ) {
            throw std::runtime_error("Invalid Gemma4 MTP ordered-embedding configuration");
        }

        const int64_t* source = ordering_tensor.data<int64_t>();
        std::vector<uint8_t> seen(vocab_size, 0);
        _gemma4_token_ordering.resize(vocab_size);
        for (size_t index = 0; index < vocab_size; ++index) {
            const int64_t token_id = source[index];
            if (
                token_id < 0 || static_cast<size_t>(token_id) >= vocab_size
                || seen[static_cast<size_t>(token_id)] != 0
            ) {
                throw std::runtime_error(fmt::format(
                    "Invalid Gemma4 MTP token ordering entry at index {}", index
                ));
            }
            seen[static_cast<size_t>(token_id)] = 1;
            _gemma4_token_ordering[index] = static_cast<uint32_t>(token_id);
        }
        _logger->info(
            "Loaded Gemma4 MTP token ordering with {} entries",
            _gemma4_token_ordering.size()
        );
    }

    // Upload attention sinks (gpt_oss): broadcast each layer's per-head vector across its
    // buffer rows. Raw bf16, shape (num_layers, num_heads).
    if (_cfg.lm_cfg.uses_attention_sinks()) {
        const auto sinks_asset = "devkit/" + _cfg.language_model_name + "_sinks.bin";
        const auto sinks_file_name = _files->get_path(sinks_asset);
        std::ifstream sinks_file(sinks_file_name, std::ios::binary);
        if (!sinks_file) {
            throw std::runtime_error(
                fmt::format("Missing attention sinks file: {}", sinks_file_name.string())
            );
        }
        const uint16_t num_heads = _cfg.lm_cfg.attn_cfg.num_attention_heads;
        std::vector<uint16_t> sinks(  // raw bf16, 2 bytes/elem
            static_cast<size_t>(_cfg.lm_cfg.num_hidden_layers) * num_heads
        );
        // A stale or truncated file would leave entries zeroed, and a zero sink is not neutral:
        // it is a logit in the softmax, so it silently reweights attention. Require an exact match.
        const auto expected_bytes = static_cast<std::uintmax_t>(sinks.size() * sizeof(uint16_t));
        const auto actual_bytes = std::filesystem::file_size(sinks_file_name);
        if (actual_bytes != expected_bytes) {
            throw std::runtime_error(fmt::format(
                "Attention sinks file {} has {} bytes, expected {} for {} layers x {} heads. "
                "The file is stale or truncated; recompile the model.",
                sinks_file_name.string(), actual_bytes, expected_bytes,
                static_cast<unsigned>(_cfg.lm_cfg.num_hidden_layers), num_heads
            ));
        }
        sinks_file.read(
            reinterpret_cast<char*>(sinks.data()),
            static_cast<std::streamsize>(expected_bytes)
        );
        sinks_file.close();
        _files->release(sinks_asset);
        for (uint8_t layer = 0; layer < _cfg.lm_cfg.num_hidden_layers; ++layer) {
            auto& buf = get_buffer(fmt::format("sinks_l{}", layer));
            const size_t rows = buf.get_shape()[0];
            std::vector<uint16_t> host(rows * num_heads);
            for (size_t r = 0; r < rows; ++r) {
                std::copy_n(
                    sinks.data() + static_cast<size_t>(layer) * num_heads, num_heads,
                    host.begin() + r * num_heads
                );
            }
            buf.upload(host.data());
        }
    }

    // Upload freq real and imag.
    auto rope_table = calc_freq_real_imag(
        _cfg.pipeline_cfg.max_num_tokens,
        _cfg.lm_cfg.rope_cfg.rope_scaling.rope_type,
        _cfg.lm_cfg.rope_cfg.rope_theta,
        _cfg.lm_cfg.rope_cfg.get_rope_dimension_count("full_attention"),
        _cfg.lm_cfg.attn_cfg.get_head_dim("full_attention"),
        _cfg.lm_cfg.rope_cfg.rope_scaling
    );
    get_buffer("global_freq_real").upload(rope_table.re.data());
    get_buffer("global_freq_imag").upload(rope_table.im.data());
    // Save a pristine host copy for sourcing tree-RoPE rows without re-reading
    // the (mutated) device buffer.
    _global_freq_host = rope_table;
    if (_cfg.lm_cfg.attn_cfg.swa_enable) {
        // A distinct local base freq (Gemma3) means an unscaled local rope; when it
        // matches rope_theta the sliding layers share the global scaling (gpt-oss YaRN).
        const std::string local_rope_type =
            _cfg.lm_cfg.rope_cfg.rope_local_base_freq != _cfg.lm_cfg.rope_cfg.rope_theta
            ? "default" : _cfg.lm_cfg.rope_cfg.rope_scaling.rope_type;
        rope_table = calc_freq_real_imag(
            _cfg.pipeline_cfg.max_num_tokens,
            local_rope_type,
            _cfg.lm_cfg.rope_cfg.rope_local_base_freq,
            _cfg.lm_cfg.rope_cfg.get_rope_dimension_count("sliding_attention"),
            _cfg.lm_cfg.attn_cfg.get_head_dim("sliding_attention"),
            _cfg.lm_cfg.rope_cfg.rope_scaling
        );
        get_buffer("local_freq_real").upload(rope_table.re.data());
        get_buffer("local_freq_imag").upload(rope_table.im.data());
        // Save a pristine host copy for sourcing tree-RoPE rows in spec verify
        // (mirrors _global_freq_host).
        _local_freq_host = rope_table;
    }
    if (_cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope") {
        assert(!_cfg.lm_cfg.attn_cfg.swa_enable);
        _master_rope_table = std::move(rope_table);
    }

    if (_uses_per_layer_inputs()) {
        _load_per_layer_embeddings();
    }

    // Upload the future token mask.
    const uint16_t max_future_token_mask_size = _get_max_future_token_mask_size();
    if (max_future_token_mask_size > 1) {
        std::vector<Eigen::bfloat16> future_token_mask(
            max_future_token_mask_size - 1,
            std::numeric_limits<Eigen::bfloat16>::lowest()
        );
        MLABuffer& future_token_mask_buf = get_buffer("future_token_mask");
        future_token_mask_buf.clear();
        // The pointwise Gemma4 MTP draft has exactly one max_num_tokens-wide
        // mask row, with no legacy tail space. Its runtime mask is populated
        // immediately before every draft execution.
        if (!_cfg.lm_cfg.is_gemma4_mtp_draft()) {
            future_token_mask_buf.upload_raw(
                future_token_mask.data(),
                _cfg.pipeline_cfg.max_num_tokens * 2,
                future_token_mask.size() * 2
            );
        }
    }
    // Clear the KV caches and caches states.
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
            get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)).clear();
        } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
            get_buffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)).clear();
            get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).clear();
            get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)).clear();
        } else if (!_cfg.lm_cfg.is_kv_shared_layer(layer_idx)) {
            get_buffer(fmt::format("cache_key_l{}", layer_idx)).clear();
            get_buffer(fmt::format("cache_val_l{}", layer_idx)).clear();
            if (_cfg.pipeline_cfg.quantize_kv_cache) {
                get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)).clear();
                get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)).clear();
            }
        }
    }

    _logger->info("Language model initialize completed in {:.3f}s",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - init_start).count());
}

void LanguageModel::_init_state_checkpoint_capture(
    size_t input_token_count, uint16_t stable_prefix_token_count
) {
    if (_cached_states.empty())
        return;
    _capture_state_checkpoints = true;
    _rolling_checkpoint_slot = 0;
    _writable_checkpoint_slots = 0;
    const auto system_boundary = std::upper_bound(
        _checkpoint_boundaries.begin(), _checkpoint_boundaries.end(),
        std::min<size_t>(stable_prefix_token_count, input_token_count)
    );
    _system_checkpoint_position = system_boundary == _checkpoint_boundaries.begin()
        ? 0 : *std::prev(system_boundary);
    if (_system_checkpoint_position && _state_checkpoint_positions[0] != _system_checkpoint_position)
        _state_checkpoint_positions[0] = 0;
}


// Restore the latest checkpoint, or clear state when checkpoints are unavailable.
uint16_t LanguageModel::_prepare_state_checkpoints_for_prefill(uint16_t num_cached_tokens) {
    if (_cached_states.empty()) {
        bool cleared_state = false;
        for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
            if (_cfg.lm_cfg.layer_types[layer_idx] == "conv") {
                get_buffer(fmt::format("conv_cache_history_l{}", layer_idx)).clear();
                cleared_state = true;
            } else if (_cfg.lm_cfg.layer_types[layer_idx] == "linear_attention") {
                get_buffer(fmt::format("linear_conv_cache_history_l{}", layer_idx)).clear();
                get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).clear();
                get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)).clear();
                cleared_state = true;
            }
        }
        return cleared_state ? 0 : num_cached_tokens;
    }

    // Manual clamp semantics: if cache reuse asks past the last grouped block,
    // clamp to last_offset + group_size before selecting a checkpoint boundary.
    const auto& offsets = _cfg.pipeline_cfg.input_token_group_offsets.value();
    const uint16_t clamp_token_count =
        static_cast<uint16_t>(offsets.back() + _cfg.pipeline_cfg.input_token_group_size);
    if (num_cached_tokens > clamp_token_count) {
        num_cached_tokens = clamp_token_count;
    }

    // Invalidate checkpoints from the old conversation branch and select the newest match.
    size_t checkpoint_slot = 0;
    for (size_t i = 0; i < _state_checkpoint_positions.size(); ++i) {
        if (_state_checkpoint_positions[i] > num_cached_tokens)
            _state_checkpoint_positions[i] = 0;
        if (_state_checkpoint_positions[i] > _state_checkpoint_positions[checkpoint_slot])
            checkpoint_slot = i;
    }
    if (!_state_checkpoint_positions[checkpoint_slot]) {
        for (const auto& state: _cached_states) {
            for (const auto& layer_idx: state.layer_indices) {
                get_buffer(fmt::format("{}{}", state.buffer_name_prefix, layer_idx)).clear();
            }
        }
        return 0;
    }
    const auto restored_token_count = _state_checkpoint_positions[checkpoint_slot];
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;
    for (auto& state: _cached_states) {
        const uint32_t restore_row_offset = state.prefill_single_output ? 0 : tail_begin;
        const size_t dst_offset = static_cast<size_t>(
            restore_row_offset * state.num_elems * state.elem_size
        );
        for (size_t layer_slot = 0; layer_slot < state.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layer_indices[layer_slot];
            auto& checkpoints = state.checkpoints[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.buffer_name_prefix, layer_idx));
            buf.upload_raw(
                checkpoints[checkpoint_slot].data(),
                dst_offset,
                state.tail_bytes
            );
        }
    }
    return restored_token_count;
}


std::optional<size_t> LanguageModel::_select_state_checkpoint_slot(
    uint16_t token_count, bool is_prefill
) {
    if (token_count < _system_checkpoint_position)
        return std::nullopt;

    size_t checkpoint_slot = 0;
    if (token_count != _system_checkpoint_position) {
        if (!_writable_checkpoint_slots) {
            const size_t first_slot = _system_checkpoint_position ? 1 : 0;
            _rolling_checkpoint_slot = first_slot;
            for (size_t i = first_slot; i < _state_checkpoint_positions.size(); ++i) {
                if (!_state_checkpoint_positions[i])
                    _writable_checkpoint_slots |= 1u << i;
                if (_state_checkpoint_positions[i] < _state_checkpoint_positions[_rolling_checkpoint_slot])
                    _rolling_checkpoint_slot = i;
            }
            _writable_checkpoint_slots |= 1u << _rolling_checkpoint_slot;
        }
        // Prefill keeps the latest boundaries in spare slots; decode advances only the newest one.
        if (is_prefill) {
            for (size_t i = 0; i < _state_checkpoint_positions.size(); ++i) {
                if ((_writable_checkpoint_slots & (1u << i))
                    && _state_checkpoint_positions[i] < _state_checkpoint_positions[_rolling_checkpoint_slot])
                    _rolling_checkpoint_slot = i;
            }
        }
        checkpoint_slot = _rolling_checkpoint_slot;
    }
    return checkpoint_slot;
}


void LanguageModel::_save_state_checkpoint(
    uint16_t token_count, uint16_t num_tokens, uint16_t valid_tokens, bool is_prefill
) {
    const auto checkpoint_slot = _select_state_checkpoint_slot(token_count, is_prefill);
    if (!checkpoint_slot.has_value())
        return;

    // Save the L-1 tail of each stateful layer's MLA buffer
    // so a future prefill can resume from this boundary without replay.
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;

    for (auto& state: _cached_states) {
        const uint32_t tail_row_offset = state.prefill_single_output
            ? 0
            : (
                num_tokens > 1
                    ? static_cast<uint32_t>(valid_tokens - 1)
                    : tail_begin
            );
        const size_t src_offset_bytes = tail_row_offset * state.num_elems * state.elem_size;
        for (size_t layer_slot = 0; layer_slot < state.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layer_indices[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.buffer_name_prefix, layer_idx));
            buf.invalidate_cache(src_offset_bytes, state.tail_bytes);
            auto* ptr = static_cast<const uint8_t*>(buf.get_virtual_addr());
            std::memcpy(
                state.checkpoints[layer_slot][*checkpoint_slot].data(),
                ptr + src_offset_bytes,
                state.tail_bytes
            );
        }
    }
    _state_checkpoint_positions[*checkpoint_slot] = token_count;
}


void LanguageModel::_move_state_tail_for_decode(uint16_t valid_tokens) {
    // After a partial last group, move the valid tail to the end of the conv buffer,
    //  where the decode MLAModel expects it.
    const uint32_t tail_begin = _cfg.pipeline_cfg.input_token_group_size - 1;
    for (auto& state: _cached_states) {
        if (state.prefill_single_output) {
            continue;
        }
        const size_t src_offset_bytes = (valid_tokens - 1) * state.num_elems * state.elem_size;
        const size_t dst_offset_bytes = tail_begin * state.num_elems * state.elem_size;
        for (size_t layer_slot = 0; layer_slot < state.layer_indices.size(); ++layer_slot) {
            auto layer_idx = state.layer_indices[layer_slot];
            auto& buf = get_buffer(fmt::format("{}{}", state.buffer_name_prefix, layer_idx));
            const size_t access_begin = std::min(src_offset_bytes, dst_offset_bytes);
            const size_t access_end = std::max(
                src_offset_bytes + state.tail_bytes,
                dst_offset_bytes + state.tail_bytes
            );
            buf.invalidate_cache(access_begin, access_end - access_begin);
            auto* ptr = static_cast<uint8_t*>(buf.get_virtual_addr());
            std::memmove(
                ptr + dst_offset_bytes,
                ptr + src_offset_bytes,
                state.tail_bytes
            );
            buf.flush_cache(dst_offset_bytes, state.tail_bytes);
        }
    }
}


void LanguageModel::_finalize() {
    _logger->info("Language model finalize starting ...");
    MLAModelWithBuffer::free_all_models(_elf_dir / _cfg.language_model_name);
    BaseModel::_finalize();
    _embedding_offload.reset();
    _logger->info("Language model finalize completed");
}


void LanguageModel::_define_buffer_freq_table(const std::string& name, uint32_t rope_dimension_count) {
    define_buffer(
        fmt::format("{}_freq_real", name),
        {_cfg.pipeline_cfg.max_num_tokens, rope_dimension_count / 2}
    );
    define_buffer(
        fmt::format("{}_freq_imag", name),
        {_cfg.pipeline_cfg.max_num_tokens, rope_dimension_count / 2}
    );
}


void LanguageModel::_define_buffers() {
    // Embedding table. Drafts use the target's embeddings, so skip.
    const bool is_draft = _cfg.lm_cfg.is_speculative_draft();
    const bool is_eagle3_draft = _cfg.lm_cfg.is_eagle3_draft();
    const bool is_gemma4_mtp_draft = _cfg.lm_cfg.is_gemma4_mtp_draft();
    if (!is_draft) {
        if (!_embedding_offload) define_buffer(
            "embeddings",
            {_cfg.lm_cfg.token_cfg.vocab_size, _cfg.lm_cfg.hidden_size},
            (_cfg.pipeline_cfg.quantize_embeddings)? "int8" : "bfloat16"
        );
        if (_embedding_offload) {
            define_buffer("offload_decode_embeds", {1, _cfg.lm_cfg.hidden_size},
                _cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
            if (_cfg.pipeline_cfg.quantize_embeddings) define_buffer("offload_decode_scales", {1, 1});
        }
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            define_buffer("embedding_scales", {_cfg.lm_cfg.token_cfg.vocab_size, 1});
        }
    }
    if (
        _cfg.lm_cfg.is_spec_decode()
        && _cfg.pipeline_cfg.quantize_embeddings
    ) {
        const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
        define_buffer(
            fmt::format("eagle3_input_embeds_n{}", single_num_tokens),
            {single_num_tokens, _cfg.lm_cfg.hidden_size},
            "int8"
        );
        define_buffer(
            fmt::format("eagle3_input_embedding_scales_n{}", single_num_tokens),
            {single_num_tokens, 1}
        );
        const uint16_t group_num_tokens = _cfg.pipeline_cfg.input_token_group_size;
        if (is_draft && _use_group_token_models && group_num_tokens != single_num_tokens) {
            define_buffer(
                fmt::format("eagle3_input_embeds_n{}", group_num_tokens),
                {group_num_tokens, _cfg.lm_cfg.hidden_size},
                "int8"
            );
            define_buffer(
                fmt::format("eagle3_input_embedding_scales_n{}", group_num_tokens),
                {group_num_tokens, 1}
            );
        }
    }

    // Frequency tables.
    _define_buffer_freq_table(
        "global", _cfg.lm_cfg.rope_cfg.get_rope_dimension_count("full_attention")
    );
    if (_cfg.lm_cfg.attn_cfg.swa_enable)
        _define_buffer_freq_table(
            "local", _cfg.lm_cfg.rope_cfg.get_rope_dimension_count("sliding_attention")
        );

    if (_has_linear_attention_layers()) {
        define_buffer(
            "linear_valid_mask",
            {
                std::max(
                    _cfg.pipeline_cfg.input_token_group_size,
                    _cfg.lm_cfg.get_single_num_tokens()
                ),
                1
            },
            "bfloat16",
            true
        );
    }

    // KV caches.
    std::vector<size_t> cache_shape;
    const uint16_t conv_working_len = _cfg.pipeline_cfg.input_token_group_size + _cfg.lm_cfg.conv_L_cache - 2;
    std::vector<size_t> conv_cache_shape{conv_working_len, _cfg.lm_cfg.hidden_size};
    for (uint8_t i = 0; i < _cfg.lm_cfg.num_hidden_layers; ++i) {
        if (_cfg.lm_cfg.layer_types[i] == "conv") {
            define_buffer(fmt::format("conv_cache_history_l{}", i), conv_cache_shape);
        } else if (_cfg.lm_cfg.layer_types[i] == "linear_attention") {
            const auto& linear_cfg = _linear_attn_cfg();
            const uint16_t linear_conv_working_len = static_cast<uint16_t>(
                _cfg.pipeline_cfg.input_token_group_size + linear_cfg.conv_kernel_dim - 2
            );
            define_buffer(
                fmt::format("linear_conv_cache_history_l{}", i),
                {linear_conv_working_len, linear_cfg.get_conv_dim()}
            );
            define_buffer(
                fmt::format("linear_delta_state_history_l{}", i),
                {
                    1,
                    linear_cfg.get_recurrent_state_size()
                }
            );
            // Ping-pong state avoids MLA read-after-write corruption during grouped prefill.
            define_buffer(
                fmt::format("linear_delta_state_history_alt_l{}", i),
                {1, linear_cfg.get_recurrent_state_size()}
            );
            if (
                _cfg.lm_cfg.is_dflash()
                && !_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft
            ) {
                const uint16_t block_size = _cfg.lm_cfg.get_single_num_tokens();
                define_buffer(
                    fmt::format("linear_conv_prefix_states_l{}", i),
                    {block_size + linear_cfg.conv_kernel_dim - 2, linear_cfg.get_conv_dim()}
                );
                define_buffer(
                    fmt::format("linear_delta_resolver_output_l{}", i),
                    {1, linear_cfg.get_recurrent_state_size()}
                );
                define_buffer(
                    fmt::format("linear_delta_resolver_key_l{}", i),
                    {
                        linear_cfg.num_value_heads,
                        block_size,
                        linear_cfg.key_head_dim
                    }
                );
                define_buffer(
                    fmt::format("linear_delta_resolver_value_l{}", i),
                    {
                        linear_cfg.num_value_heads,
                        block_size,
                        linear_cfg.value_head_dim
                    }
                );
                define_buffer(
                    fmt::format("linear_delta_resolver_decay_mask_l{}", i),
                    {linear_cfg.num_value_heads, block_size, block_size}
                );
            }
        } else {
            if (_cfg.pipeline_cfg.use_strided_kv_cache) {
                cache_shape = {
                    _cfg.lm_cfg.attn_cfg.num_key_value_heads,
                    _cfg.pipeline_cfg.max_num_tokens,
                    _cfg.lm_cfg.attn_cfg.get_head_dim(_cfg.lm_cfg.layer_types[i])
                };
            } else {
                cache_shape = {
                    _cfg.pipeline_cfg.max_num_tokens,
                    _cfg.lm_cfg.attn_cfg.get_kv_size(_cfg.lm_cfg.layer_types[i])
                };
            }
            if (!_cfg.lm_cfg.is_kv_shared_layer(i)) {
                std::string kv_dtype = _cfg.pipeline_cfg.quantize_kv_cache ? "int8" : "bfloat16";
                define_buffer(fmt::format("cache_key_l{}", i), cache_shape, kv_dtype);
                define_buffer(fmt::format("cache_val_l{}", i), cache_shape, kv_dtype);
                if (_cfg.pipeline_cfg.quantize_kv_cache) {
                    // Keep the logical C=1 scale shape. MLABuffer aligns each BF16 row to
                    // the 16-byte MLA row required by the physical HWC16 layout.
                    std::vector<size_t> scale_shape = {
                        _cfg.lm_cfg.attn_cfg.num_key_value_heads,
                        _cfg.pipeline_cfg.max_num_tokens,
                        1
                    };
                    define_buffer(fmt::format("cache_key_scale_l{}", i), scale_shape);
                    define_buffer(fmt::format("cache_val_scale_l{}", i), scale_shape);
                }
            }
        }
    }

    // gpt_oss attention sinks: per-head logit for the (shared) cache model, one buffer per
    // layer broadcast across tokens; the cache model slices num_tokens rows.
    if (_cfg.lm_cfg.uses_attention_sinks()) {
        uint16_t max_sink_tokens = _cfg.lm_cfg.get_single_num_tokens();
        if (_use_group_token_models) {
            max_sink_tokens = std::max(max_sink_tokens, _cfg.pipeline_cfg.input_token_group_size);
        }
        for (uint8_t i = 0; i < _cfg.lm_cfg.num_hidden_layers; ++i) {
            define_buffer(
                fmt::format("sinks_l{}", i),
                {max_sink_tokens, _cfg.lm_cfg.attn_cfg.num_attention_heads}
            );
        }
    }

    // Deepstack features for qwen3.
    if (_cfg.vm_cfg.has_value()) {
        for (size_t i = 0; i < _cfg.vm_cfg.value().deepstack_visual_indexes.size(); ++i) {
            define_buffer(
                fmt::format("deepstack_feature_l{}_cache", i),
                {_cfg.pipeline_cfg.max_num_tokens, _cfg.lm_cfg.hidden_size}
            );
        }
    }

    // Other buffers.
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    std::vector<uint16_t> num_tokens_vec{single_num_tokens};
    if (
        _use_group_token_models
        && _cfg.pipeline_cfg.input_token_group_size != single_num_tokens
    ) {
        num_tokens_vec.emplace_back(_cfg.pipeline_cfg.input_token_group_size);
    }
    const uint16_t max_future_token_mask_size = _get_max_future_token_mask_size();
    if (max_future_token_mask_size > 1) {
        if (_cfg.lm_cfg.is_spec_decode()) {
            define_buffer(
                "future_token_mask",
                {_cfg.lm_cfg.get_single_num_tokens(), _cfg.pipeline_cfg.max_num_tokens}
            );
        } else {
            uint32_t full_token_mask_size = round_up_to_row(
                _cfg.pipeline_cfg.max_num_tokens + max_future_token_mask_size - 1
            );
            define_buffer(
                "future_token_mask",
                {full_token_mask_size}
            );
        }
    }
    if (
        _cfg.lm_cfg.is_spec_decode()
        && _cfg.lm_cfg.speculative_decoding_cfg->is_gemma4_mtp()
        && _cfg.lm_cfg.attn_cfg.swa_enable
    ) {
        // Full and sliding attention can use different compiled mask strides.
        // They need separate storage because the entire transformer is queued.
        define_buffer(
            "gemma4_mtp_sliding_future_token_mask",
            {_cfg.lm_cfg.get_single_num_tokens(), _cfg.pipeline_cfg.max_num_tokens}
        );
    }
    const uint16_t group_size = _cfg.pipeline_cfg.input_token_group_size;
    if (
        _use_group_token_models
        && _get_cache_mask_size(
            "full_attention", _cfg.pipeline_cfg.max_num_tokens, true
        ) > group_size
    ) {
        define_buffer(
            "group_future_token_mask",
            {
                static_cast<size_t>(group_size) * _cfg.pipeline_cfg.max_num_tokens
            },
            "bfloat16",
            false
        );
    }
    if (
        _use_group_token_models
        && _cfg.lm_cfg.attn_cfg.swa_enable
        && _get_cache_mask_size(
            "sliding_attention", _cfg.pipeline_cfg.max_num_tokens, true
        ) > group_size
    ) {
        define_buffer(
            "group_sliding_future_token_mask",
            {static_cast<size_t>(group_size) * _cfg.pipeline_cfg.max_num_tokens},
            "bfloat16",
            false
        );
    }

    for (const auto& num_tokens: num_tokens_vec) {
        // Pre input (for layer_idx > 0), post input and post output.
        define_buffer(
            fmt::format("n{}_buffer1", num_tokens), {num_tokens, _cfg.lm_cfg.hidden_size}
        );
        if (_cfg.lm_cfg.is_dflash() && !is_draft) {
            const auto capture_count =
                _cfg.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
            for (size_t index = 0; index < capture_count; ++index) {
                define_buffer(
                    fmt::format("dflash_target_hidden_n{}_{}", num_tokens, index),
                    {num_tokens, _cfg.lm_cfg.hidden_size}
                );
            }
        }

        // Pre output and cache input.
        define_buffer(
            fmt::format("n{}_buffer2", num_tokens),
            {_cfg.lm_cfg.attn_cfg.num_attention_heads, num_tokens, _cfg.lm_cfg.attn_cfg.head_dim}
        );

        // Cache output and post input.
        define_buffer(
            fmt::format("n{}_buffer3", num_tokens),
            {num_tokens, _cfg.lm_cfg.attn_cfg.get_q_size("full_attention")}
        );

        if (_uses_per_layer_inputs()) {
            // Output of the standalone per-layer model, consumed by each post layer.
            define_buffer(
                fmt::format("n{}_per_layer_input", num_tokens),
                {_cfg.lm_cfg.num_hidden_layers * num_tokens, _cfg.lm_cfg.hidden_size_per_layer_input}
            );
        }

        if (_cfg.lm_cfg.is_gemma4_mtp_target()) {
            define_buffer(
                fmt::format("n{}_target_hidden_states", num_tokens),
                {num_tokens, _cfg.lm_cfg.hidden_size}
            );
        }

        // Streamed MoE: router outputs, two ping-pong accumulators, per-slot weights (decode)
        // or the chain's per-expert token weights (prefill).
        if (_cfg.lm_cfg.is_streamed_moe()) {
            const uint16_t num_experts = _cfg.lm_cfg.moe_cfg.value().num_experts;
            const uint16_t top_k = _cfg.lm_cfg.moe_cfg.value().num_experts_per_tok;
            const uint32_t hidden = _cfg.lm_cfg.hidden_size;
            define_buffer(fmt::format("n{}_router_values", num_tokens), {num_tokens, top_k});
            define_buffer(
                fmt::format("n{}_router_indices", num_tokens), {num_tokens, top_k}, "int32"
            );
            define_buffer(fmt::format("n{}_norm_hidden", num_tokens), {num_tokens, hidden});
            define_buffer(fmt::format("n{}_moe_acc0", num_tokens), {num_tokens, hidden});
            define_buffer(fmt::format("n{}_moe_acc1", num_tokens), {num_tokens, hidden});
            if (num_tokens == 1) {
                for (uint16_t j = 0; j < top_k; ++j) {
                    define_buffer(fmt::format("n1_moe_w{}", j), {1, 1});
                }
                if (_cfg.lm_cfg.moe_cfg.value().host_topk) {
                    define_buffer("n1_router_logits", {1, num_experts});
                    // All slot weights in one buffer: one upload per layer instead of top_k.
                    define_buffer("n1_moe_wslots", {top_k, 1});
                }
                define_buffer("n1_moe_acc_final", {1, hidden});
            } else {
                const auto packed = get_env_var("SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS", std::string{});
                const auto packed_rows = packed.empty() ? 0ul : std::stoul(packed);
                if (packed_rows != 0 && packed_rows != 4 && packed_rows != 8 && packed_rows != 16) {
                    throw std::runtime_error("Packed expert candidate requires 4, 8, or 16 rows and a matching four-input ELF");
                }
                _expert_packed_tokens = static_cast<uint16_t>(packed_rows);
                if (_expert_packed_tokens) {
                    const size_t jobs = num_experts + static_cast<size_t>(num_tokens) * top_k / _expert_packed_tokens;
                    define_buffer(fmt::format("n{}_moe_selectors", num_tokens),
                                  {jobs * _expert_packed_tokens, num_tokens});
                }
                define_buffer(
                    fmt::format("n{}_moe_chain_weights", num_tokens),
                    {static_cast<uint32_t>(num_experts) * num_tokens, 1}
                );
            }
        }
        // Mixture-of-Experts working buffers (router outputs + per-expert outputs).
        else if (_cfg.lm_cfg.is_moe()) {
            const uint16_t num_experts = _cfg.lm_cfg.moe_cfg.value().num_experts;
            const uint16_t top_k = _cfg.lm_cfg.moe_cfg.value().num_experts_per_tok;
            // Router outputs: top-k weights + selected indices (int32 from the MLA), residual
            // h, and norm(h) (computed once by the router; every expert consumes it).
            define_buffer(fmt::format("n{}_router_values", num_tokens), {num_tokens, top_k});
            define_buffer(
                fmt::format("n{}_router_indices", num_tokens), {num_tokens, top_k}, "int32"
            );
            define_buffer(
                fmt::format("n{}_residual", num_tokens), {num_tokens, _cfg.lm_cfg.hidden_size}
            );
            define_buffer(
                fmt::format("n{}_norm_hidden", num_tokens), {num_tokens, _cfg.lm_cfg.hidden_size}
            );
            // Dense per-expert routing weights (host scatters the k values here).
            define_buffer(fmt::format("n{}_router_weights", num_tokens), {num_tokens, num_experts});
            // Decode routes selected experts into top-k slots; prefill combines all experts.
            const uint16_t num_outputs = num_tokens == 1 ? top_k : num_experts;
            for (uint16_t e = 0; e < num_outputs; ++e) {
                define_buffer(
                    fmt::format("n{}_expert{}", num_tokens, e),
                    {num_tokens, _cfg.lm_cfg.hidden_size}
                );
            }
        }

        // Qwen3.5: transient gate buffer, written by Pre and consumed by Post within the same layer.
        if (_cfg.lm_cfg.attn_cfg.attn_output_gate) {
            define_buffer(
                fmt::format("n{}_buffer_gate", num_tokens),
                {num_tokens, _cfg.lm_cfg.attn_cfg.get_q_size("full_attention")}
            );
        }

        // EAGLE3 draft-only buffers: second pre input, hidden-state output, FC fusion.
        if (is_eagle3_draft) {
            define_buffer(
                fmt::format("n{}_buffer1a", num_tokens),
                {num_tokens, _cfg.lm_cfg.hidden_size}
            );
            define_buffer(
                fmt::format("n{}_buffer5", num_tokens),
                {num_tokens, _cfg.lm_cfg.hidden_size}
            );
            define_buffer(
                fmt::format("fc_n{}_input", num_tokens),
                {num_tokens, _cfg.lm_cfg.hidden_size * 3}
            );
        } else if (is_gemma4_mtp_draft) {
            define_buffer(
                fmt::format("gemma4_mtp_input_n{}", num_tokens),
                {num_tokens, 2 * _cfg.lm_cfg.speculative_decoding_cfg->backbone_hidden_size}
            );
            define_buffer(
                fmt::format("n{}_buffer5", num_tokens),
                {num_tokens, _cfg.lm_cfg.speculative_decoding_cfg->backbone_hidden_size}
            );
            if (_cfg.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings) {
                define_buffer(
                    fmt::format("n{}_gemma4_mtp_centroid_logits", num_tokens),
                    {num_tokens, _cfg.lm_cfg.speculative_decoding_cfg->num_centroids}
                );
            }
        }
        if (is_eagle3_draft || (_cfg.lm_cfg.is_dflash() && is_draft)) {
            define_buffer(
                fmt::format("fc_n{}_output", num_tokens),
                {num_tokens, _cfg.lm_cfg.hidden_size}
            );
        }
    }

    if (_uses_per_layer_inputs()) {
        const std::string dtype = _cfg.pipeline_cfg.quantize_embeddings
            ? "int8" : "bfloat16";
        // Vocabulary sharding keeps every token's complete L*H row contiguous.
        const size_t out_dim = static_cast<size_t>(_cfg.lm_cfg.num_hidden_layers)
                             * _cfg.lm_cfg.hidden_size_per_layer_input;
        const size_t elem_size = _cfg.pipeline_cfg.quantize_embeddings
            ? sizeof(int8_t) : sizeof(Eigen::bfloat16);
        _per_layer_embedding_rows_per_shard = std::max<size_t>(
            1, PER_LAYER_EMBEDDING_MAX_SHARD_SIZE / (out_dim * elem_size)
        );
        const size_t vocab_size = _cfg.lm_cfg.token_cfg.vocab_size;
        const size_t num_shards = (
            vocab_size + _per_layer_embedding_rows_per_shard - 1
        ) / _per_layer_embedding_rows_per_shard;
        _per_layer_embedding_shards.clear();
        _per_layer_embedding_shards.reserve(num_shards);
        if (_cfg.pipeline_cfg.quantize_embeddings) {
            define_buffer("per_layer_embedding_scales", {vocab_size, 1});
        }
        for (size_t shard_idx = 0; !_embedding_offload && shard_idx < num_shards; ++shard_idx) {
            const size_t row_begin = shard_idx * _per_layer_embedding_rows_per_shard;
            const size_t num_rows = std::min(
                _per_layer_embedding_rows_per_shard, vocab_size - row_begin
            );
            const auto name = fmt::format("per_layer_embeddings_s{}", shard_idx);
            define_buffer(
                name,
                {num_rows, out_dim},
                dtype
            );
            _per_layer_embedding_shards.emplace_back(&get_buffer(name));
        }
        // MTP target verification consumes a native speculative-width projection.
        const auto speculative_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
        std::vector<uint16_t> per_layer_num_tokens_vec{
            (_cfg.lm_cfg.is_gemma4_mtp_target() || _cfg.lm_cfg.is_dflash())
                ? speculative_num_tokens : uint16_t{1}
        };
        if (_use_group_token_models) {
            const auto group_num_tokens = _cfg.pipeline_cfg.input_token_group_size;
            if (
                std::find(
                    per_layer_num_tokens_vec.begin(),
                    per_layer_num_tokens_vec.end(),
                    group_num_tokens
                ) == per_layer_num_tokens_vec.end()
            ) {
                per_layer_num_tokens_vec.emplace_back(group_num_tokens);
            }
        }
        for (const auto num_tokens: per_layer_num_tokens_vec) {
            define_buffer(
                fmt::format("per_layer_emb_staging_n{}", num_tokens),
                {num_tokens, out_dim},
                dtype
            );
            if (_cfg.pipeline_cfg.quantize_embeddings) {
                define_buffer(
                    fmt::format("per_layer_emb_staging_scale_n{}", num_tokens),
                    {num_tokens, 1}
                );
            }
        }
    }

    // Post output for last layer.
    if (!_cfg.lm_cfg.is_spec_decode()){
        if (_cfg.lm_cfg.lm_head_num_splits == 1 && !_cfg.pipeline_cfg.return_logits)
            define_buffer("n1_buffer4", {1}, "int32");
        else
            define_buffer("n1_buffer4", {_cfg.lm_cfg.token_cfg.vocab_size});
    } else {
        const auto lm_head_output_size = _cfg.lm_cfg.get_lm_head_output_size();
        const auto& split_dim = _cfg.lm_cfg.lm_head_split_dim;
        for (const auto& num_tokens: num_tokens_vec) {
            // Target prefill reuses the single-token-group final post model
            // (n16 for EAGLE3). Only drafts need group-width final-post outputs.
            if (
                !is_draft
                && num_tokens != _cfg.lm_cfg.get_single_num_tokens()
            ) {
                continue;
            }
            if (
                _cfg.lm_cfg.lm_head_num_splits == 1
                && !_cfg.pipeline_cfg.return_logits
                && !(is_draft && _cfg.lm_cfg.is_dflash())
            ) {
                define_buffer(
                    fmt::format("n{}_buffer4", num_tokens), {num_tokens, 1}, "int32"
                );
            } else if (_cfg.lm_cfg.lm_head_num_splits == 1) {
                const uint16_t output_rows = is_draft && _cfg.lm_cfg.is_dflash()
                    ? num_tokens - 1 : num_tokens;
                define_buffer(
                    fmt::format("n{}_buffer4", num_tokens),
                    {output_rows, lm_head_output_size}
                );
            } else {
                uint32_t i = 0;
                for(uint32_t split_begin = 0; split_begin < lm_head_output_size; split_begin += split_dim, ++i) {
                    uint32_t split_size = std::min(lm_head_output_size, split_begin + split_dim) - split_begin;
                    const uint16_t output_rows = is_draft && _cfg.lm_cfg.is_dflash()
                        ? num_tokens - 1 : num_tokens;
                    define_buffer(
                        fmt::format("n{}_lm_split{}", num_tokens, i),
                        {output_rows, split_size}
                    );
                }
            }
        }
    }

    _global_freq_real = &get_buffer("global_freq_real");
    _global_freq_imag = &get_buffer("global_freq_imag");
    if (_cfg.lm_cfg.attn_cfg.swa_enable) {
        _local_freq_real = &get_buffer("local_freq_real");
        _local_freq_imag = &get_buffer("local_freq_imag");
    }
    // Gemma4 assistants bind the target's KV buffers at each draft step.
    // All assistant layers share KV, so there are no private buffers to cache.
    if (_cfg.lm_cfg.is_gemma4_mtp_draft()) {
        return;
    }
    _attention_binding_buffers.resize(_cfg.lm_cfg.num_hidden_layers);
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        const auto& layer_type = _cfg.lm_cfg.layer_types[layer_idx];
        if (layer_type != "full_attention" && layer_type != "sliding_attention") continue;
        const auto source_layer = _cfg.lm_cfg.get_kv_source_layer(layer_idx);
        auto& buffers = _attention_binding_buffers[layer_idx];
        buffers.key = &get_buffer(fmt::format("cache_key_l{}", source_layer));
        buffers.value = &get_buffer(fmt::format("cache_val_l{}", source_layer));
        if (_cfg.pipeline_cfg.quantize_kv_cache) {
            buffers.key_scale = &get_buffer(
                fmt::format("cache_key_scale_l{}", source_layer)
            );
            buffers.value_scale = &get_buffer(
                fmt::format("cache_val_scale_l{}", source_layer)
            );
        }
    }
}



uint16_t LanguageModel::_get_cache_token_idx_begin(
    uint16_t num_tokens, uint16_t token_idx, const std::string& layer_type
) const {
    if (layer_type != "sliding_attention") {
        return 0;
    }
    // Retain the first query's full window for prefill and verification.
    return std::max(
        0, token_idx + 1 - static_cast<int>(_cfg.lm_cfg.attn_cfg.sliding_window.value())
    );
}


LanguageModelMapKey LanguageModel::_get_cache_model_key(
    uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx
) const {
    const auto& layer_type = _cfg.lm_cfg.layer_types[layer_idx];
    const uint16_t cache_token_idx_begin = _get_cache_token_idx_begin(
        num_tokens, token_idx, layer_type
    );

    const uint16_t eff_token_idx = token_idx - cache_token_idx_begin;
    const uint16_t eff_num_cached_tokens = token_idx + num_tokens - cache_token_idx_begin;
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    const bool is_single_model = num_tokens == single_num_tokens;
    const uint16_t sliding_window = _cfg.lm_cfg.attn_cfg.sliding_window.value_or(0);
    const bool separate_sliding_cache = (
        layer_type == "sliding_attention"
        && _cfg.lm_cfg.attn_cfg.sliding_head_dim.has_value()
        && _cfg.lm_cfg.attn_cfg.sliding_head_dim.value() != _cfg.lm_cfg.attn_cfg.head_dim
    );
    // Bucket differences matter only when the sliding window truncates the context.
    const bool sliding_cache_mask_differs = (
        layer_type == "sliding_attention"
        && !separate_sliding_cache
        && sliding_window < _cfg.pipeline_cfg.max_num_tokens
        && (
            _get_cache_mask_size("full_attention", sliding_window, true)
                != _get_cache_mask_size("sliding_attention", sliding_window, true)
            || _get_cache_mask_size("full_attention", sliding_window, false)
                != _get_cache_mask_size("sliding_attention", sliding_window, false)
        )
    );
    const bool use_sliding_cache = (
        separate_sliding_cache
        || (layer_type == "sliding_attention"
            && (!is_single_model || _cfg.lm_cfg.is_spec_decode())
            && token_idx + num_tokens > sliding_window)
        || (is_single_model && sliding_cache_mask_differs
            && eff_num_cached_tokens >= sliding_window)
    );
    const std::string cache_layer_type = (
        use_sliding_cache ? "sliding_attention" : "full_attention"
    );
    const uint16_t cache_mask_size = _get_cache_mask_size(
        cache_layer_type, eff_num_cached_tokens, !is_single_model
    );
    const bool use_single_future_token_mask = is_single_model && cache_mask_size > 1;
    const bool use_group_future_token_mask = (
        !is_single_model && cache_mask_size > num_tokens
    );

    uint16_t aligned_eff_token_idx;
    if (use_single_future_token_mask) {
        aligned_eff_token_idx = std::min(
            round_up_to(eff_num_cached_tokens, cache_mask_size) - 1,
            _cfg.pipeline_cfg.max_num_tokens - 1
        );
    } else if (use_group_future_token_mask) {
        const uint16_t aligned_eff_num_cached_tokens = std::min<uint16_t>(
            round_up_to(eff_num_cached_tokens, cache_mask_size),
            _cfg.pipeline_cfg.max_num_tokens
        );
        aligned_eff_token_idx = aligned_eff_num_cached_tokens - num_tokens;
    } else {
        aligned_eff_token_idx = eff_token_idx;
    }
    if (use_sliding_cache && is_single_model && _cfg.lm_cfg.is_spec_decode()) {
        aligned_eff_token_idx = std::min<uint16_t>(
            aligned_eff_token_idx, sliding_window + num_tokens - 2
        );
    }

    // The second key field is a cache executable kind, not a transformer layer.
    return LanguageModelMapKey{
        num_tokens,
        static_cast<uint8_t>(use_sliding_cache),
        aligned_eff_token_idx
    };
}


LanguageModel::BoundAttentionModels LanguageModel::_bind_attn_models(
    uint16_t num_tokens,
    uint16_t token_idx,
    uint8_t layer_idx,
    MLABuffer* embedding_scale_buf,
    uint32_t embedding_scale_row
) {
    const LanguageModelMapKey pre_post_key{num_tokens, layer_idx, 0};
    const LanguageModelMapKey cache_key = _get_cache_model_key(
        num_tokens, token_idx, layer_idx
    );
    auto& pre_model = _pre_model_map.at(pre_post_key);
    auto& cache_model = _cache_model_map.at(cache_key);
    // MoE has no post model; bind these inputs to the router (it consumes the raw hidden).
    auto& post_model = _cfg.lm_cfg.is_moe()
        ? _router_model_map.at(pre_post_key)
        : _post_model_map.at(pre_post_key);

    const auto& layer_type = _cfg.lm_cfg.layer_types[layer_idx];
    const auto& binding_buffers = _attention_binding_buffers.at(layer_idx);
    const uint16_t single_num_tokens = _cfg.lm_cfg.get_single_num_tokens();
    const bool is_single_model = num_tokens == single_num_tokens;

    const uint16_t cache_token_idx_begin = _get_cache_token_idx_begin(
        num_tokens, token_idx, layer_type
    );

    const bool is_draft = _cfg.lm_cfg.is_speculative_draft();
    const bool is_eagle3_draft = _cfg.lm_cfg.is_eagle3_draft();
    const bool is_gemma4_mtp_draft = _cfg.lm_cfg.is_gemma4_mtp_draft();
    const bool pre_uses_embedding_scale = (
        _cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !is_gemma4_mtp_draft
    );
    const bool post_uses_embedding_scale = pre_uses_embedding_scale && !is_eagle3_draft;
    if (pre_uses_embedding_scale) {
        if (embedding_scale_buf == nullptr) {
            throw std::runtime_error("Quantized embedding input is missing its scale buffer");
        }
        pre_model._bind_ifm(1, embedding_scale_buf, {embedding_scale_row, 0});
    }
    const uint8_t freq_ifm_idx = (
        1 + static_cast<uint8_t>(pre_uses_embedding_scale)
        + static_cast<uint8_t>(is_eagle3_draft)
    );
    MLABuffer* freq_real = layer_type == "sliding_attention"
        ? _local_freq_real : _global_freq_real;
    MLABuffer* freq_imag = layer_type == "sliding_attention"
        ? _local_freq_imag : _global_freq_imag;
    pre_model._bind_ifm(freq_ifm_idx, freq_real, {token_idx, 0});
    pre_model._bind_ifm(freq_ifm_idx + 1, freq_imag, {token_idx, 0});

    if (is_gemma4_mtp_draft && _cfg.lm_cfg.is_kv_shared_layer(layer_idx)) {
        throw std::runtime_error(
            "Gemma4 MTP shared-KV binding must use run_model_gemma4_mtp"
        );
    }

    if (!_cfg.lm_cfg.is_kv_shared_layer(layer_idx)) {
        uint8_t ofm_idx = 1;
        if (_cfg.pipeline_cfg.use_strided_kv_cache) {
            pre_model._bind_ofm(ofm_idx++, binding_buffers.key, {0, token_idx, 0});
            if (_cfg.pipeline_cfg.quantize_kv_cache) {
                pre_model._bind_ofm(
                    ofm_idx++, binding_buffers.key_scale, {0, token_idx, 0}
                );
            }
            pre_model._bind_ofm(ofm_idx++, binding_buffers.value, {0, token_idx, 0});
        } else {
            pre_model._bind_ofm(ofm_idx++, binding_buffers.key, {token_idx, 0});
            if (_cfg.pipeline_cfg.quantize_kv_cache) {
                pre_model._bind_ofm(
                    ofm_idx++, binding_buffers.key_scale, {0, token_idx, 0}
                );
            }
            pre_model._bind_ofm(ofm_idx++, binding_buffers.value, {token_idx, 0});
        }
        if (_cfg.pipeline_cfg.quantize_kv_cache) {
            pre_model._bind_ofm(
                ofm_idx, binding_buffers.value_scale, {0, token_idx, 0}
            );
        }
    }

    const uint16_t eff_num_cached_tokens = token_idx + num_tokens - cache_token_idx_begin;
    const bool use_sliding_cache = std::get<1>(cache_key) != 0;
    const char* cache_layer_type = use_sliding_cache
        ? "sliding_attention" : "full_attention";
    const uint16_t cache_mask_size = _get_cache_mask_size(
        cache_layer_type, eff_num_cached_tokens, !is_single_model
    );
    const bool use_single_future_token_mask = is_single_model && cache_mask_size > 1;
    const bool use_group_future_token_mask = (
        !is_single_model && cache_mask_size > num_tokens
    );
    // IFM 0 is the query buffer. Its pointer, begin, and shape are invariant
    // for a compact cache key, so only the layer-owned cache inputs are rebound.
    uint8_t cache_ifm_idx = 1;
    if (_cfg.pipeline_cfg.use_strided_kv_cache) {
        cache_model._bind_ifm(
            cache_ifm_idx++, binding_buffers.key, {0, cache_token_idx_begin, 0}
        );
    } else {
        cache_model._bind_ifm(
            cache_ifm_idx++, binding_buffers.key, {cache_token_idx_begin, 0}
        );
    }
    if (_cfg.pipeline_cfg.quantize_kv_cache) {
        cache_model._bind_ifm(
            cache_ifm_idx++, binding_buffers.key_scale,
            {0, cache_token_idx_begin, 0}
        );
    }
    if (use_group_future_token_mask) {
        // Group-mask buffer, begin, and shape are fixed by the compact key.
        ++cache_ifm_idx;
    } else if (use_single_future_token_mask) {
        auto& mask = get_buffer("future_token_mask");
        if (_cfg.lm_cfg.is_dflash()) {
            // DFlash uploads the compact [B, aligned_context] mask layout.
            cache_model._bind_ifm(cache_ifm_idx++, &mask, {0, 0});
        } else if (_cfg.lm_cfg.is_spec_decode()) {
            cache_model._bind_ifm(cache_ifm_idx++, &mask, {0, cache_token_idx_begin});
        } else {
            cache_model._bind_ifm(
                cache_ifm_idx++, &mask,
                {static_cast<uint32_t>(_cfg.pipeline_cfg.max_num_tokens - eff_num_cached_tokens)}
            );
        }
    }
    // gpt_oss sinks: cache model is layer-shared, so bind this layer's sinks before cached_values.
    if (_cfg.lm_cfg.uses_attention_sinks()) {
        auto& sinks_buf = get_buffer(fmt::format("sinks_l{}", layer_idx));
        cache_model._bind_ifm(cache_ifm_idx++, &sinks_buf, {0, 0});
    }
    if (_cfg.pipeline_cfg.use_strided_kv_cache) {
        cache_model._bind_ifm(
            cache_ifm_idx++, binding_buffers.value, {0, cache_token_idx_begin, 0}
        );
    } else {
        cache_model._bind_ifm(
            cache_ifm_idx++, binding_buffers.value, {cache_token_idx_begin, 0}
        );
    }
    if (_cfg.pipeline_cfg.quantize_kv_cache) {
        cache_model._bind_ifm(
            cache_ifm_idx, binding_buffers.value_scale,
            {0, cache_token_idx_begin, 0}
        );
    }

    if (post_uses_embedding_scale) {
        post_model._bind_ifm(1, embedding_scale_buf, {embedding_scale_row, 0});
    }

    // Per-layer post input is invariant because post wrappers remain per layer.
    const uint8_t post_ifm_idx = (
        2
        + static_cast<uint8_t>(post_uses_embedding_scale)
        + static_cast<uint8_t>(_uses_per_layer_inputs())
        + static_cast<uint8_t>(_cfg.lm_cfg.attn_cfg.attn_output_gate)
    );
    if (
        _cfg.vm_cfg.has_value()
        && layer_idx < _cfg.vm_cfg.value().deepstack_visual_indexes.size()
        && num_tokens > 1
    ) {
        auto& deepstack = get_buffer(fmt::format("deepstack_feature_l{}_cache", layer_idx));
        post_model._bind_ifm(post_ifm_idx, &deepstack, {token_idx, 0});
    }
    return {&pre_model, &cache_model, &post_model};
}


void LanguageModel::_init_moe_host_cache() {
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t num_experts = moe.num_experts;
    const uint16_t top_k = moe.num_experts_per_tok;

    // Same num_tokens set the MoE buffers were defined for, and the set of moe_nt values
    // _run_moe_post can ask for.
    std::vector<uint16_t> num_tokens_vec{_cfg.lm_cfg.get_single_num_tokens()};
    if (_use_group_token_models) {
        num_tokens_vec.emplace_back(_cfg.pipeline_cfg.input_token_group_size);
    }

    _moe_host.clear();
    _moe_host.reserve(num_tokens_vec.size());
    for (const auto& nt: num_tokens_vec) {
        MoeHostCache mh;
        mh.num_tokens = nt;
        mh.values = &get_buffer(fmt::format("n{}_router_values", nt));
        mh.indices = &get_buffer(fmt::format("n{}_router_indices", nt));
        mh.weights = &get_buffer(fmt::format("n{}_router_weights", nt));
        const uint16_t num_outputs = nt == 1 ? top_k : num_experts;
        mh.expert_out.reserve(num_outputs);
        for (uint16_t e = 0; e < num_outputs; ++e) {
            mh.expert_out.emplace_back(&get_buffer(fmt::format("n{}_expert{}", nt, e)));
        }
        // Only the single-token variant takes the slot-routing path in _run_moe_post.
        if (nt == 1) {
            mh.slot_ofm.resize(top_k);
            for (uint16_t slot = 0; slot < top_k; ++slot) {
                mh.slot_ofm[slot].emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        mh.expert_out[slot],
                        std::vector<uint32_t>{0, 0},
                        std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}
                    )
                );
            }
        }
        mh.values_scratch.resize(static_cast<size_t>(nt) * top_k);
        mh.indices_scratch.resize(static_cast<size_t>(nt) * top_k);
        mh.weights_scratch.resize(static_cast<size_t>(nt) * num_experts);
        mh.activated_scratch.resize(num_experts);
        _moe_host.emplace_back(std::move(mh));
    }
}


LanguageModel::MoeHostCache& LanguageModel::_get_moe_host(uint16_t moe_nt) {
    // At most two entries (single-token and group), so a scan beats any container.
    for (auto& mh: _moe_host) {
        if (mh.num_tokens == moe_nt) return mh;
    }
    throw std::runtime_error(
        fmt::format("No MoE host cache defined for num_tokens = {}", moe_nt)
    );
}


void LanguageModel::_run_moe_post(
    std::map<uint8_t, MLABufferSlice>* ifm_map,
    uint16_t num_tokens, uint8_t layer_idx
) {
    if (_cfg.lm_cfg.is_streamed_moe()) {
        _run_streamed_moe_post(ifm_map, num_tokens, layer_idx);
        return;
    }
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t num_experts = moe.num_experts;
    const uint16_t top_k = moe.num_experts_per_tok;
    const bool is_last = (layer_idx == _cfg.lm_cfg.num_hidden_layers - 1);
    // The last layer processes only the last token (n1), like the non-MoE last post.
    const uint16_t moe_nt = (is_last && !_cfg.lm_cfg.is_spec_decode()) ? 1 : num_tokens;

    const LanguageModelMapKey model_key{num_tokens, layer_idx, 0};

    // Router -> values + indices + residual + norm(h) (TopK+softmax on MLA).
    _router_model_map.at(model_key).add_to_queue(ifm_map);

    // Flush this layer's pre+cache+router (+ prev layer's experts+ws) so indices are ready.
    MLAModelWithBuffer::run_queue();

    // Host: scatter the k weights into dense router_weights (indices are int32 from the MLA).
    MoeHostCache& mh = _get_moe_host(moe_nt);
    auto& values = mh.values_scratch;
    auto& indices = mh.indices_scratch;
    auto& weights = mh.weights_scratch;
    auto& activated = mh.activated_scratch;
    mh.values->download(values.data());
    mh.indices->download(indices.data());
    std::fill(weights.begin(), weights.end(), Eigen::bfloat16(0.0f));
    std::fill(activated.begin(), activated.end(), uint8_t{0});

    // Scatter each row's selections and record the experts needed by prefill.
    for (uint16_t r = 0; r < moe_nt; ++r) {
        for (uint16_t j = 0; j < top_k; ++j) {
            const size_t sel = static_cast<size_t>(r) * top_k + j;
            const int32_t expert = indices[sel];
            if (expert < 0 || expert >= num_experts) {
                throw std::runtime_error(fmt::format(
                    "MoE router emitted out-of-range expert index {} at selection {} "
                    "(layer {}, num_experts {})",
                    expert, sel, layer_idx, num_experts
                ));
            }
            weights[static_cast<size_t>(r) * num_experts + expert] = values[sel];
            activated[expert] = 1;
        }
    }
    mh.weights->upload(weights.data());

    // Experts. Prefill runs the selected experts (rest zeroed); decode runs the top-k,
    // routing each into the first combine slots.
    if (moe_nt > 1) {
        for (uint16_t e = 0; e < num_experts; ++e) {
            if (activated[e]) {
                _expert_model_map.at({num_tokens, layer_idx, e}).add_to_queue();
            } else {
                mh.expert_out[e]->clear();
            }
        }
    } else {
        for (uint16_t slot = 0; slot < top_k; ++slot) {
            const uint16_t e = static_cast<uint16_t>(indices[slot]);  // moe_nt==1 row 0
            // Route this expert's output into combine slot `slot` (prebuilt override).
            _expert_model_map.at({num_tokens, layer_idx, e})
                .add_to_queue(nullptr, &mh.slot_ofm[slot]);
        }
    }

    // Weighted sum -> layer output. No flush: experts+ws ride to the next router flush.
    _weightedsum_model_map.at(model_key).add_to_queue();
}


void LanguageModel::compact_kv_after_accept(
    std::span<const uint16_t> select_indices, uint16_t prev_input_len
) {
    const size_t n = select_indices.size();
    const uint8_t num_layers = _cfg.lm_cfg.num_hidden_layers;
    const auto& layer_types = _cfg.lm_cfg.layer_types;
    const uint32_t max_num_tokens = _cfg.pipeline_cfg.max_num_tokens;
    const uint32_t num_kv_heads = _cfg.lm_cfg.attn_cfg.num_key_value_heads;

    if (static_cast<size_t>(prev_input_len) + n > max_num_tokens) {
        throw std::runtime_error("Accepted EAGLE3 tokens exceed the KV-cache capacity");
    }
    for (const auto index : select_indices) {
        if (index >= max_num_tokens) {
            throw std::runtime_error("EAGLE3 KV selection index exceeds the cache capacity");
        }
    }

    if (n == 0) {
        _kv_cache_len = prev_input_len;
        return;
    }

    const auto [min_src_it, max_src_it] = std::minmax_element(
        select_indices.begin(), select_indices.end()
    );
    const size_t min_src_pos = *min_src_it;
    const size_t max_src_pos = *max_src_it;

    std::vector<uint8_t> tmp;
    auto compact_buffer = [&](const std::string& name) {
        auto& buf = get_buffer(name);
        const auto& shape = buf.get_shape();
        if (
            shape.size() != 3 || shape[0] != num_kv_heads
            || shape[1] != max_num_tokens
        ) {
            throw std::runtime_error(fmt::format(
                "Unsupported EAGLE3 KV buffer shape for {}", name
            ));
        }
        const size_t row_bytes = buf.get_buf_len(
            std::vector<uint32_t>{1, 1, static_cast<uint32_t>(shape[2])}
        );
        const size_t head_stride_bytes = max_num_tokens * row_bytes;
        tmp.resize(n * row_bytes);

        auto* data = reinterpret_cast<uint8_t*>(buf.get_virtual_addr());
        for (uint32_t head = 0; head < num_kv_heads; ++head) {
            const size_t head_offset = static_cast<size_t>(head) * head_stride_bytes;
            auto* head_base = data + head_offset;

            const size_t source_offset = head_offset + min_src_pos * row_bytes;
            const size_t source_size = (max_src_pos - min_src_pos + 1) * row_bytes;
            buf.invalidate_cache(source_offset, source_size);

            for (size_t row = 0; row < n; ++row) {
                std::memcpy(
                    tmp.data() + row * row_bytes,
                    head_base + static_cast<size_t>(select_indices[row]) * row_bytes,
                    row_bytes
                );
            }
            for (size_t row = 0; row < n; ++row) {
                std::memcpy(
                    head_base + (static_cast<size_t>(prev_input_len) + row) * row_bytes,
                    tmp.data() + row * row_bytes,
                    row_bytes
                );
            }

            const size_t destination_offset =
                head_offset + static_cast<size_t>(prev_input_len) * row_bytes;
            buf.flush_cache(destination_offset, n * row_bytes);
        }
    };

    // Gather accepted K/V rows and their quantization scales into contiguous positions.
    for (uint8_t layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        if (
            (layer_types[layer_idx] != "full_attention"
             && layer_types[layer_idx] != "sliding_attention")
            || _cfg.lm_cfg.is_kv_shared_layer(layer_idx)
        ) {
            continue;
        }

        for (const std::string& kind : {"cache_key_l", "cache_val_l"}) {
            compact_buffer(fmt::format("{}{}", kind, layer_idx));
        }
        if (_cfg.pipeline_cfg.quantize_kv_cache) {
            for (const std::string& kind : {"cache_key_scale_l", "cache_val_scale_l"}) {
                compact_buffer(fmt::format("{}{}", kind, layer_idx));
            }
        }
    }

    _kv_cache_len = static_cast<uint16_t>(prev_input_len + n);
}


// update_inference_inputs implementation moved to language_model_eagle3.cpp
// (alongside the other EAGLE3-specific methods).



void LanguageModel::set_reloc(const std::string& reloc_name) {
    // Swap the model weights with the data from the `{_devkit_dir}/../npy_files/{reloc_name}`.
    // Instead of overwrite the dram space allocated by the mla-rt, allocate new buffers populated
    // with the data read from the npy files and relocates the dram addresses of the dma
    // descriptors so that the models use the weights from the new buffers.

    if (_reloc_name == reloc_name) {
        // The model has already been relocated to the same path. Nothing to be done.
        _logger->info("No relocation is needed");
        return;
    }
    // The file list below comes from a directory listing on local disk. A
    // deferred provider has no listing, so the folder is not
    // there: say so, instead of "Relocation directory does not exist".
    if (_files->pulls_files()) {
        throw std::runtime_error(
            "LoRA requires a local model directory; the asset provider cannot list npy_files"
        );
    }

    // Key to access the reloc addr maps.
    struct RelocMapType {
        std::string model_type;
        uint16_t num_tokens;
        uint8_t layer_idx;
        uint16_t expert_idx;
        auto operator<=>(const RelocMapType&) const = default;
    };
    using RelocMap = std::map<std::string, MLABuffer*>;

    // Allocate the memory for the new content to be relocated and collect the maps of the addresses
    // to relocate the models' dma descriptors.
    auto reloc_dir = _devkit_dir / "../npy_files" / reloc_name;
    _logger->info("Relocation with data from: {}", reloc_dir);
    if (!std::filesystem::is_directory(reloc_dir)) {
        throw std::filesystem::filesystem_error(
            "Relocation directory does not exist", reloc_dir,
            std::make_error_code(std::errc::no_such_file_or_directory)
        );
    }
    std::map<RelocMapType, RelocMap> reloc_addr_maps;
    for (const auto& dir_entry: std::filesystem::directory_iterator(reloc_dir)) {
        auto file_name = dir_entry.path();
        auto file_name_str = file_name.string();
        if (file_name.extension() != ".npy")
            continue;

        // Extract the num_tokens and layer_idx from the file name.
        std::regex pattern(R"(_n(\d+)_(pre|post|router)_layer(\d+)(?:_expert(\d+))?_)");
        std::smatch match;
        RelocMapType model_key;
        if (std::regex_search(file_name_str, match, pattern)) {
            uint16_t num_tokens = std::stoi(match[1].str());
            std::string model_type = match[2].str();
            uint8_t layer_idx = std::stoi(match[3].str());
            uint16_t expert_idx = 0;
            if (match[4].matched) {
                model_type = "expert";
                expert_idx = std::stoi(match[4].str());
            }
            model_key = {model_type, num_tokens, layer_idx, expert_idx};
        } else {
            auto msg = fmt::format("Invalid file name for relocation: {}", file_name);
            throw std::runtime_error(msg);
        }

        // Skip the file for group token models if not used.
        if (!_use_group_token_models && model_key.num_tokens > 1)
            continue;

        // Upload the tensor to the buffer. The directory listing above stays on
        // disk (the seam has no listing API yet), but the file read routes
        // through the provider by its model-root-relative name.
        auto tensor = cnpy::npy_load(
            _files->get_path("npy_files/" + reloc_name + "/" + file_name.filename().string())
        );
        auto buffer_name = file_name.stem();

        // If the buffer does not exist, define and allocate it first.
        if (!has_buffer(buffer_name)) {
            define_buffer(buffer_name, tensor.shape, "int8");
        }
        auto& buf = get_buffer(buffer_name);
        buf.try_allocate();

        // Upload the tensor.
        buf.upload(tensor.data<void>());

        // Append the reloc buffer map. The buf_id reloc path imports the
        // adapter's DMA-BUF in update_reloc rather than taking its address.
        reloc_addr_maps[model_key][buffer_name] = &buf;
    }

    // Relocation the dma descriptors
    for (const auto& [reloc_map_type, reloc_addr_map]: reloc_addr_maps) {
        // For each pre/post model, we only need to relocate the unique model once.
        LanguageModelMapKey model_key{
            reloc_map_type.num_tokens, reloc_map_type.layer_idx, reloc_map_type.expert_idx
        };

        MLAModelWithBuffer* model_ptr;
        if (reloc_map_type.model_type == "pre") {
            model_ptr = &_pre_model_map.at(model_key);
        } else if (reloc_map_type.model_type == "post") {
            model_ptr = &_post_model_map.at(model_key);
        } else if (reloc_map_type.model_type == "router") {
            model_ptr = &_router_model_map.at(model_key);
        } else if (reloc_map_type.model_type == "expert") {
            model_ptr = &_expert_model_map.at(model_key);
        } else {
            auto msg = fmt::format(
                "Relocate data for {} is not supported", reloc_map_type.model_type
            );
            throw std::runtime_error(msg);
        }
        model_ptr->update_reloc(reloc_addr_map);
    }

    _cached_token_ids.clear();
    _reloc_name = reloc_name;
    _logger->info("Relocation completed");
}


void LanguageModel::unset_reloc() {
    // Unset the new weignts set by the set_reloc function.
    if (!_reloc_name.has_value()) return;

    // Find the buffers with `reloc` in the name and unset the buffer data.
    for (auto& [name, buffer]: _buf_map) {
        if (name.find("reloc") == std::string::npos) continue;

        // Zero out the buffer data.
        buffer.clear();
    }

    _cached_token_ids.clear();
    _reloc_name = std::nullopt;
    _logger->info("Undo relocation completed");
}



uint16_t LanguageModel::set_max_num_tokens(std::optional<uint16_t> max_num_tokens) {
    auto original_max_num_tokens = _max_num_tokens;
    if (max_num_tokens.has_value()) {
        _max_num_tokens = std::min(max_num_tokens.value(), _cfg.pipeline_cfg.max_num_tokens);
    }
    _logger->info("Setting max_num_tokens: {} -> {}", original_max_num_tokens, _max_num_tokens);
    return original_max_num_tokens;
}


std::set<uint32_t> LanguageModel::set_stop_token_ids(
    std::optional<std::set<uint32_t>> stop_token_ids
) {
    auto original_stop_token_ids = _stop_token_ids;
    if (stop_token_ids.has_value()) {
        _stop_token_ids = stop_token_ids.value();
    }
    _logger->info(
        "Setting stop_token_ids: {} -> {}", original_stop_token_ids, _stop_token_ids
    );
    return original_stop_token_ids;
}



void LanguageModel::_gather_embedding_rows(
    std::span<const uint32_t> ids, MLABuffer& destination,
    MLABuffer* scales, size_t row_begin
) {
    const auto& shape = destination.get_shape();
    const auto dtype = _cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16";
    if (shape.size() != 2 || shape.back() != _cfg.lm_cfg.hidden_size
        || row_begin > shape.front() || ids.size() > shape.front() - row_begin
        || destination.get_dtype() != dtype
        || (_cfg.pipeline_cfg.quantize_embeddings != (scales != nullptr)))
        throw std::runtime_error("Invalid embedding staging shape or dtype");
    const size_t stride = destination.get_buf_len(std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size});
    auto* dst = static_cast<uint8_t*>(destination.get_virtual_addr()) + row_begin * stride;
    if (_embedding_offload) {
        _embedding_offload->normal->gather(ids, dst, stride);
    } else {
        const auto& source = get_buffer("embeddings");
        if (source.get_shape().size() != 2 || source.get_shape().back() != shape.back()
            || source.get_dtype() != destination.get_dtype()
            || source.get_buf_len(std::vector<uint32_t>{1, _cfg.lm_cfg.hidden_size}) != stride)
            throw std::runtime_error("Embedding staging source shape, dtype, or stride mismatch");
        for (auto id : ids) {
            if (id >= source.get_shape().front())
                throw std::out_of_range("Embedding token ID exceeds vocabulary");
        }
        const auto* src = static_cast<const uint8_t*>(source.get_virtual_addr());
        for (size_t i = 0; i < ids.size(); ++i)
            std::memcpy(dst + i * stride, src + ids[i] * stride, stride);
    }
    if (scales) {
        if (scales->get_shape().size() != 2 || scales->get_shape().back() != 1
            || row_begin > scales->get_shape().front() || ids.size() > scales->get_shape().front() - row_begin)
            throw std::runtime_error("Invalid embedding scale staging shape");
        auto& source = get_buffer("embedding_scales");
        const size_t scale_stride = source.get_buf_len(std::vector<uint32_t>{1, 1});
        if (scales->get_buf_len(std::vector<uint32_t>{1, 1}) != scale_stride)
            throw std::runtime_error("Invalid embedding scale stride");
        for (size_t i = 0; i < ids.size(); ++i) {
            std::memcpy(static_cast<uint8_t*>(scales->get_virtual_addr()) + (row_begin + i) * scale_stride,
                static_cast<const uint8_t*>(source.get_virtual_addr()) + ids[i] * scale_stride, scale_stride);
        }
        if (!ids.empty()) scales->flush_cache(row_begin * scale_stride, ids.size() * scale_stride);
    }
    if (!ids.empty()) destination.flush_cache(row_begin * stride, ids.size() * stride);
}

void LanguageModel::_prepare_offloaded_prompt(uint16_t num_tokens, uint16_t token_idx) {
    auto& state = *_embedding_offload;
    auto& destination = get_buffer("input_embeds");
    auto* scales = _cfg.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
    if (state.chunk_staging) {
        destination.clear(false);
        if (scales) scales->clear(false);
    }
    const size_t end = std::min<size_t>(state.prompt_ids.size(), static_cast<size_t>(token_idx) + num_tokens);
    size_t begin = token_idx;
    while (begin < end) {
        if (_image_token_id && state.prompt_ids[begin] == *_image_token_id) {
            ++begin; // Vision has already written this position.
            continue;
        }
        size_t next = begin + 1;
        while (next < end && (!_image_token_id || state.prompt_ids[next] != *_image_token_id)) ++next;
        _gather_embedding_rows(
            std::span<const uint32_t>(state.prompt_ids).subspan(begin, next - begin),
            destination, scales, state.chunk_staging ? begin - token_idx : begin
        );
        begin = next;
    }
    if (state.chunk_staging) {
        destination.flush_cache();
        if (scales) scales->flush_cache();
    }
}

void LanguageModel::_stage_embedding_rows(
    LanguageModel& source_model,
    std::span<const uint32_t> token_ids,
    MLABuffer& destination,
    MLABuffer* destination_scales
) {
    const bool fills_destination = (
        destination.get_shape().size() == 2
        && token_ids.size() == destination.get_shape().front()
        && (
            destination_scales == nullptr
            || (
                destination_scales->get_shape().size() == 2
                && token_ids.size() == destination_scales->get_shape().front()
            )
        )
    );
    if (!fills_destination) {
        destination.clear(false);
        if (destination_scales) destination_scales->clear(false);
    }
    source_model._gather_embedding_rows(token_ids, destination, destination_scales);
    // Speculative batches can have fewer valid rows than their MLA shape.
    // Publish the cleared padding as well as the gathered rows.
    if (!fills_destination) {
        destination.flush_cache();
        if (destination_scales) destination_scales->flush_cache();
    }
}


uint16_t LanguageModel::_set_input_text_embeds(std::span<const uint32_t> input_token_ids) {
    // Log.
    _logger->info("Cached token ids: [{}]", fmt::join(_cached_token_ids, ", "));

    const uint16_t num_input_tokens = input_token_ids.size();
    if (_embedding_offload) _embedding_offload->prompt_ids.assign(input_token_ids.begin(), input_token_ids.end());
    MLABuffer& buf = get_buffer("input_embeds");
    MLABuffer* scales_buf = _cfg.pipeline_cfg.quantize_embeddings
        ? &get_buffer("input_embedding_scales") : nullptr;
    uint32_t token_idx = 0;
    uint32_t num_images = 0;
    uint16_t num_cached_tokens = 0;
    while (token_idx < num_input_tokens) {
        const auto& token_id = input_token_ids[token_idx];
        if (_image_token_id.has_value() && token_id == _image_token_id.value()) {
            const auto grid = visual_grid(_cfg);
            auto next_token_idx = token_idx + (grid ? grid->tokens() : _cfg.mm_cfg.value().mm_tokens_per_image);
            ++num_images;
            token_idx = next_token_idx;
        } else {
            auto next_token_idx = token_idx + 1;
            while (
                next_token_idx < num_input_tokens
                && (!_image_token_id
                    || input_token_ids[next_token_idx] != *_image_token_id)
            )
                ++next_token_idx;
            if (!_embedding_offload)
                _gather_embedding_rows(
                    input_token_ids.subspan(token_idx, next_token_idx - token_idx),
                    buf, scales_buf, token_idx
                );
            for (auto idx = token_idx; idx < next_token_idx; ++idx) {
                if (
                    num_images == 0
                    && idx == num_cached_tokens
                    && idx < _cached_token_ids.size()
                    && input_token_ids[idx] == _cached_token_ids[idx]
                )
                    ++num_cached_tokens;
            }
            token_idx = next_token_idx;
        }
    }
    // Update rope table if needed.
    if (
        _cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope"
        && (_has_image_token || num_images > 0)
    ) {
        // Previous or current input has image.
        _logger->info("Update rope table");
        std::optional<VlmConfig> compact;
        if (const auto grid = visual_grid(_cfg); grid && num_images) {
            compact.emplace(_cfg);
            compact->mm_cfg->mm_tokens_per_image = grid->tokens();
            compact->vm_cfg->num_spatial_patches = {
                static_cast<uint16_t>(2 * grid->rows), static_cast<uint16_t>(2 * grid->columns)
            };
        }
        auto rope_table = calc_mrope_with_image(
            compact ? *compact : _cfg, _master_rope_table, _image_token_id.value(), input_token_ids
        );
        get_buffer("global_freq_real").upload(rope_table.re.data());
        get_buffer("global_freq_imag").upload(rope_table.im.data());
    }
    _has_image_token = num_images > 0;

    _text_streamer.push(
        DecodeCallbackType::CACHED_PROMPT_TOKENS, num_cached_tokens, 0.0
    );
    _logger->info("Number of tokens cached: {:d}", num_cached_tokens);
    return num_cached_tokens;
}


std::vector<uint32_t> LanguageModel::_get_per_layer_token_ids(
    std::span<const uint32_t> input_token_ids
) const {
    // Text-only Gemma4 uses per-layer inputs without defining an image token.
    if (!_image_token_id.has_value())
        return std::vector<uint32_t>(input_token_ids.begin(), input_token_ids.end());

    const uint32_t img_id = _image_token_id.value();
    if (std::find(input_token_ids.begin(), input_token_ids.end(), img_id) == input_token_ids.end()) {
        return std::vector<uint32_t>(input_token_ids.begin(), input_token_ids.end());
    }
    std::vector<uint32_t> token_ids(input_token_ids.begin(), input_token_ids.end());
    const uint32_t pad_id = _pad_token_id.value();
    for (auto& token_id : token_ids) {
        if (token_id == img_id)
            token_id = pad_id;
    }
    return token_ids;
}


void LanguageModel::_load_per_layer_embeddings() {
    const auto file_rel = "devkit/" + _cfg.language_model_name + "_per_layer_embeddings.bin";
    const auto file_name = _files->get_path(file_rel);
    const size_t vocab_size = _cfg.lm_cfg.token_cfg.vocab_size;
    const size_t out_dim = static_cast<size_t>(_cfg.lm_cfg.num_hidden_layers)
                         * _cfg.lm_cfg.hidden_size_per_layer_input;
    const size_t elem_size = _cfg.pipeline_cfg.quantize_embeddings
        ? sizeof(int8_t) : sizeof(Eigen::bfloat16);
    const size_t token_row_size = out_dim * elem_size;
    const size_t expected_size = vocab_size * token_row_size;
    const size_t actual_size = std::filesystem::file_size(file_name);
    if (actual_size != expected_size) {
        throw std::runtime_error(fmt::format(
            "Invalid size for {}: expected {} bytes, got {}",
            file_name, expected_size, actual_size
        ));
    }

    // Resident mode streams complete tables; offload mode has no table shards.
    std::unique_ptr<std::istream> stream;
    if (!_embedding_offload) stream = _files->open_stream(file_rel);
    for (auto* shard : _per_layer_embedding_shards) {
        if (shard->get_buf_len() != shard->get_shape()[0] * token_row_size) {
            throw std::runtime_error(fmt::format(
                "Per-layer embedding rows require unsupported MLA padding: {}",
                shard->get_name()
            ));
        }
        shard->load_stream(*stream);
    }

    if (_cfg.pipeline_cfg.quantize_embeddings) {
        const auto scale_file =
            "devkit/" + _cfg.language_model_name + "_per_layer_embedding_scales.bin";
        load_whole_file(get_buffer("per_layer_embedding_scales"), *_files->open_stream(scale_file),
                        scale_file);
    }
}


void LanguageModel::_upload_per_layer_embedding_rows(
    std::span<const uint32_t> token_ids, uint16_t num_tokens,
    uint16_t valid_tokens
) {
    if (!_uses_per_layer_inputs())
        return;
    if (valid_tokens == 0)
        valid_tokens = num_tokens;
    if (valid_tokens > num_tokens || token_ids.size() < valid_tokens)
        throw std::runtime_error("Invalid per-layer embedding staging row count");
    auto& staging = get_buffer(fmt::format("per_layer_emb_staging_n{}", num_tokens));
    const size_t row_size = staging.get_shape().back() * staging.get_elem_size();
    auto* dst = reinterpret_cast<uint8_t*>(staging.get_virtual_addr());
    MLABuffer* scale_staging = nullptr;
    const uint8_t* scale_src_base = nullptr;
    size_t scale_row_size = 0;
    uint8_t* scale_dst = nullptr;
    if (_cfg.pipeline_cfg.quantize_embeddings) {
        scale_staging = &get_buffer(
            fmt::format("per_layer_emb_staging_scale_n{}", num_tokens)
        );
        scale_row_size = scale_staging->get_buf_len(std::vector<uint32_t>{1, 1});
        scale_dst = reinterpret_cast<uint8_t*>(scale_staging->get_virtual_addr());
        scale_src_base = reinterpret_cast<const uint8_t*>(
            get_buffer("per_layer_embedding_scales").get_virtual_addr()
        );
    }
    if (_embedding_offload) {
        _embedding_offload->per_layer->gather(
            token_ids.first(valid_tokens), dst, row_size
        );
    }
    for (uint16_t i = 0; i < valid_tokens; ++i) {
        if (!_embedding_offload) {
            const size_t shard_idx = token_ids[i] / _per_layer_embedding_rows_per_shard;
            const size_t row_in_shard = token_ids[i] % _per_layer_embedding_rows_per_shard;
            const auto* src = reinterpret_cast<const uint8_t*>(
                _per_layer_embedding_shards[shard_idx]->get_virtual_addr()
            ) + row_in_shard * row_size;
            std::memcpy(dst + i * row_size, src, row_size);
        }
        if (scale_staging != nullptr) {
            const auto* scale_src = scale_src_base
                + static_cast<size_t>(token_ids[i]) * scale_row_size;
            std::memcpy(scale_dst + i * scale_row_size, scale_src, scale_row_size);
        }
    }
    staging.flush_cache();
    if (scale_staging != nullptr) {
        scale_staging->flush_cache();
    }
}


void LanguageModel::_compute_and_upload_per_layer_inputs_prefill(
    uint16_t num_tokens, uint16_t token_idx, uint16_t num_input_tokens
) {
    std::vector<uint32_t> token_ids(num_tokens, 0);
    const auto num_prompt_tokens = std::min<uint16_t>(num_tokens, num_input_tokens - token_idx);
    for (uint16_t i = 0; i < num_prompt_tokens; ++i) {
        token_ids[i] = _prompt_per_layer_token_ids[token_idx + i];
    }
    _upload_per_layer_embedding_rows(token_ids, num_tokens);
}


void LanguageModel::_prepare_lm_head_logit_views(
    uint16_t num_tokens, uint16_t output_rows, std::vector<LMHeadLogitView>& views
) {
    const uint32_t output_size = _cfg.lm_cfg.get_lm_head_output_size();
    const uint16_t num_splits = _cfg.lm_cfg.lm_head_num_splits;
    views.clear();
    views.reserve(num_splits);
    const uint32_t split_dim = _cfg.lm_cfg.lm_head_split_dim;
    for (uint16_t split_idx = 0; split_idx < num_splits; ++split_idx) {
        const uint32_t split_begin = static_cast<uint32_t>(split_idx) * split_dim;
        const uint32_t split_size = (num_splits == 1)
            ? output_size
            : std::min<uint32_t>(split_dim, output_size - split_begin);
        const std::string buf_name = (num_splits == 1)
            ? fmt::format("n{}_buffer4", num_tokens)
            : fmt::format("n{}_lm_split{}", num_tokens, split_idx);
        auto& buf = get_buffer(buf_name);
        if (buf.get_dtype() != "bfloat16" || buf.get_shape().size() != 2
            || buf.get_shape().front() != output_rows || buf.get_shape().back() != split_size) {
            throw std::runtime_error("Invalid lm_head logit buffer");
        }
        views.emplace_back(LMHeadLogitView{
            &buf,
            static_cast<const uint8_t*>(buf.get_virtual_addr()),
            buf.get_buf_len(std::vector<uint32_t>{1, split_size}),
            split_begin,
            split_size
        });
    }
}


uint32_t LanguageModel::_argmax_lm_head_row(
    std::span<const LMHeadLogitView> views, uint16_t row
) {
    uint32_t best_index = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (const auto& view : views) {
        const auto* row_ptr = reinterpret_cast<const Eigen::bfloat16*>(
            view.data + static_cast<size_t>(row) * view.row_bytes
        );
        const auto [value, offset] = argmax_bf16(row_ptr, view.width);
        const uint32_t index = view.vocab_begin + offset;
        if (value > best_value || (value == best_value && index < best_index)) {
            best_value = value;
            best_index = index;
        }
    }
    return best_index;
}


std::vector<uint32_t> LanguageModel::_argmax_lm_head_rows(
    uint16_t num_tokens, uint16_t valid_tokens,
    std::span<const uint32_t> expected_draft_tokens
) {
    if (
        valid_tokens == 0 || valid_tokens > num_tokens
        || expected_draft_tokens.size() + 1 != valid_tokens
    ) {
        throw std::runtime_error(fmt::format(
            "Requested {} lm_head rows from n{} output", valid_tokens, num_tokens
        ));
    }

    const uint16_t num_splits = _cfg.lm_cfg.lm_head_num_splits;
    if (num_splits == 1 && !_cfg.pipeline_cfg.return_logits) {
        auto& buf = get_buffer(fmt::format("n{}_buffer4", num_tokens));
        buf.invalidate_cache();
        const auto* output = static_cast<const uint32_t*>(buf.get_virtual_addr());
        std::vector<uint32_t> token_ids;
        token_ids.reserve(valid_tokens);
        for (uint16_t row = 0; row < valid_tokens; ++row) {
            token_ids.emplace_back(output[row]);
            if (
                row < expected_draft_tokens.size()
                && output[row] != expected_draft_tokens[row]
            ) {
                break;
            }
        }
        return token_ids;
    }

    std::vector<LMHeadLogitView> views;
    _prepare_lm_head_logit_views(num_tokens, num_tokens, views);

    std::vector<uint32_t> best_indices;
    best_indices.reserve(valid_tokens);
    for (uint16_t row = 0; row < valid_tokens; ++row) {
        for (const auto& view : views) {
            view.buffer->invalidate_cache(static_cast<size_t>(row) * view.row_bytes, view.row_bytes);
        }
        const uint32_t best_index = _argmax_lm_head_row(views, row);
        best_indices.emplace_back(best_index);
        if (
            row < expected_draft_tokens.size()
            && best_index != expected_draft_tokens[row]
        ) {
            break;
        }
    }
    return best_indices;
}

uint32_t LanguageModel::_calc_next_token_id(MLABuffer* buf_ptr) {
    const auto* values = reinterpret_cast<const Eigen::bfloat16*>(
        buf_ptr->get_virtual_addr()
    );
    const uint32_t vocab_size = _cfg.lm_cfg.token_cfg.vocab_size;
    float best_value = static_cast<float>(values[0]);
    uint32_t best_index = 0;
    #pragma omp parallel for num_threads(4)
    for (uint32_t part = 0; part < 4; ++part) {
        const uint32_t begin = static_cast<uint64_t>(vocab_size) * part / 4;
        const uint32_t end = static_cast<uint64_t>(vocab_size) * (part + 1) / 4;
        const auto [local_value, local_offset] = argmax_bf16(
            values + begin, end - begin
        );
        const uint32_t local_index = begin + local_offset;
        #pragma omp critical
        {
            if (local_value > best_value
                || (local_value == best_value && local_index < best_index)) {
                best_value = local_value;
                best_index = local_index;
            }
        }
    }
    return best_index;
}


void LanguageModel::_notify_first_token(uint32_t token_id, double duration) {
    _logger->info("Time to the first token: {:d} in {:.5f}s", token_id, duration);
    _text_streamer.push(DecodeCallbackType::TTFT, token_id, duration);
}


void LanguageModel::_notify_new_token(
    uint32_t token_id, double duration, bool from_draft
) {
    _logger->info("Got token: {:d} in {:.5f}s", token_id, duration);
    _text_streamer.push(DecodeCallbackType::TPS, token_id, duration, from_draft);
}


void LanguageModel::_notify_cache_full() const {
    // Use negative token id to indicate that the cache is full.
    _logger->info("Cache full");
    // _py_decode_callback_func(-1, 0);
    _text_streamer.push(DecodeCallbackType::CACHE_FULL, 0, 0);
}


void LanguageModel::_notify_stop() const {
    _logger->info("Got stop token");
    _text_streamer.push(DecodeCallbackType::STOP, 0, 0);
}


void LanguageModel::_notify_interrupt() const {
    _logger->info("Interrupted by user");
    _text_streamer.push(DecodeCallbackType::STOP, 0, 0);
}


}
}


namespace simaai {
namespace llima {

void LanguageModel::_init_expert_streaming() {
    const auto shared_budget_text = get_env_var("SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES", std::string{});
    const bool preload = get_env_var("SIMA_LLIMA_EXPERT_PRELOAD_ALL", false);
    const bool progress = get_env_var("SIMA_LLIMA_EXPERT_LOAD_PROGRESS", false);
    _batched_dispatch = get_env_var("SIMA_LLIMA_BATCHED_DISPATCH", false);
    const auto kernels = get_env_var("SIMA_LLIMA_EXPERT_GROUPED_DIR", std::string{});
    const auto policy = get_env_var("SIMA_LLIMA_EXPERT_DECODE_POLICY", std::string{"full"});
    if (policy != "full" && policy != "4-2-4") {
        throw std::invalid_argument("SIMA_LLIMA_EXPERT_DECODE_POLICY must be full or 4-2-4");
    }
    if (policy != "full" && kernels.empty()) {
        throw std::invalid_argument("4-2-4 routing requires SIMA_LLIMA_EXPERT_GROUPED_DIR");
    }
    if (!kernels.empty()) {
        const auto& moe = _cfg.lm_cfg.moe_cfg.value();
        if (!preload || shared_budget_text.empty() || _batched_dispatch || (_expert_packed_tokens != 16 && _expert_packed_tokens != 8)
            || !_expert_widths.contains(128) || !_expert_widths.contains(1) || _expert_widths.size() != 2
            || _cfg.lm_cfg.hidden_size != 2048 || _cfg.lm_cfg.num_hidden_layers != 40
            || moe.num_experts != 256 || moe.num_experts_per_tok != 8 || !moe.host_topk) {
            throw std::invalid_argument(
                "Grouped Qwen3.5-35B-A3B requires n1/n128, host top-8, 8 or 16 packed rows, "
                "shared cache with preload and batched dispatch disabled");
        }
        auto& decode = _expert_widths.at(1);
        auto& prefill = _expert_widths.at(128);
        if (!decode.fused || decode.fused->num_slots() != 8 || decode.slots->num_slots() < 8
            || prefill.index->record_size != 1585152) {
            throw std::invalid_argument("Expected the merged INT4 expert bank and fused top-8 decode template");
        }
        const auto kernel = [&](const char* name) {
            const auto path = std::filesystem::path(kernels) / name;
            if (!std::filesystem::is_regular_file(path) || !std::filesystem::file_size(path)) {
                throw std::invalid_argument("Missing Qwen expert kernel " + path.string());
            }
            return path;
        };
        const std::vector<MLABufferSlice> inputs{
            MLABufferSlice{&get_buffer("n128_norm_hidden")},
            MLABufferSlice{&get_buffer("n128_moe_acc0")},
            MLABufferSlice{&get_buffer("n128_moe_selectors"), {0, 0}, {8u * _expert_packed_tokens, 128}},
            MLABufferSlice{&get_buffer("n128_moe_chain_weights"), {0, 0}, {8u * _expert_packed_tokens, 1}},
        };
        const std::vector<MLABufferSlice> outputs{MLABufferSlice{&get_buffer("n128_moe_acc1")}};
        prefill.grouped_prefill = std::make_unique<FusedExpertTemplate>(
            *prefill.index, kernel(_expert_packed_tokens == 8 ? "prefill8x8.elf" : "prefill8x16.elf"),
            8, ExpertWidthState::prefill_instances, inputs, outputs);
        if (policy == "4-2-4") {
            const auto make_decode = [&](uint32_t count, const char* name) {
                std::vector<MLABufferSlice> ifms{
                    MLABufferSlice{&get_buffer("n1_norm_hidden")}, MLABufferSlice{&get_buffer("n1_moe_acc0")}
                };
                for (uint32_t i = 0; i < count; ++i) {
                    ifms.emplace_back(&get_buffer("n1_moe_wslots"),
                        std::vector<uint32_t>{i, 0}, std::vector<uint32_t>{1, 1});
                }
                const std::vector<MLABufferSlice> ofms{MLABufferSlice{&get_buffer("n1_moe_acc1")}};
                return std::make_unique<FusedExpertTemplate>(*decode.index, kernel(name), count, 2, ifms, ofms);
            };
            decode.decode_two = make_decode(2, "decode2.elf");
            decode.decode_four = make_decode(4, "decode4.elf");
            _logger->warn("Experimental Qwen 4-2-4 routing reduces decode experts and may change outputs");
        }
    }
    std::shared_ptr<ExpertCache> shared_cache;
    if (!shared_budget_text.empty()) {
        const uint64_t shared_budget = std::stoull(shared_budget_text);
        if (!shared_budget || _expert_widths.empty()) {
            throw std::invalid_argument("Shared expert cache needs a positive budget and expert widths");
        }
        // Prefer the prefill index so the existing retained-prefix admission policy is kept.
        const ExpertIndex* reference = nullptr;
        for (const auto& [nt, width] : _expert_widths) {
            if (!reference || nt > reference->num_tokens) reference = width.index.get();
        }
        for (const auto& [nt, width] : _expert_widths) {
            const auto& index = *width.index;
            bool compatible = index.num_layers == reference->num_layers
                && index.num_experts == reference->num_experts
                && index.record_size == reference->record_size
                && index.source_record_size == reference->source_record_size
                && index.record_copies == reference->record_copies
                && index.requantize_config == reference->requantize_config
                && index.alignment == reference->alignment
                && index.sections.size() == reference->sections.size()
                && index.layer_files.size() == reference->layer_files.size();
            for (size_t i = 0; compatible && i < index.sections.size(); ++i) {
                const auto& a = index.sections[i]; const auto& b = reference->sections[i];
                compatible = a.name == b.name && a.offset == b.offset && a.size == b.size;
            }
            for (size_t i = 0; compatible && i < index.layer_files.size(); ++i) {
                compatible = std::filesystem::equivalent(index.layer_files[i], reference->layer_files[i]);
            }
            if (!compatible) {
                throw std::invalid_argument("Shared expert cache requires identical record layouts and the same weight files for every width");
            }
        }
        const auto start = std::chrono::steady_clock::now();
        shared_cache = std::make_shared<ExpertCache>(*reference, shared_budget, _expert_options.slab_bytes);
        if (progress) {
            fmt::print(stderr, "[moe-load] shared cache allocated in {:.3f}s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
    }
    for (auto& [num_tokens, width] : _expert_widths) {
        const auto& index = *width.index;
        const uint64_t all_records = index.record_size * index.num_layers * index.num_experts;
        const uint64_t budget = num_tokens == 1
            ? _expert_options.cache_bytes : _expert_options.prefill_cache_bytes;
        width.cache = shared_cache ? shared_cache : std::make_shared<ExpertCache>(
            index, std::min(budget, all_records), _expert_options.slab_bytes
        );
        width.store = std::make_unique<ExpertStore>(index, _expert_options.io_threads);
        _logger->info(
            "Streamed MoE n{}: records in {}, {} slots, {} read threads, fused decode {}",
            num_tokens, index.dir, width.slots->num_slots(), _expert_options.io_threads,
            width.fused ? "on" : "off"
        );
    }
    if (preload) {
        if (!shared_cache) throw std::invalid_argument("Expert preload requires a shared cache");
        auto& width = _expert_widths.at(1);
        const auto& index = *width.index;
        const uint64_t count = uint64_t(index.num_layers) * index.num_experts;
        if (width.cache->num_entries() != count) {
            throw std::invalid_argument("Expert preload requires capacity for every trained expert");
        }
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t layer = 0; layer < index.num_layers; ++layer) {
            width.cache->begin_batch();
            std::vector<ExpertStore::Request> requests;
            requests.reserve(index.num_experts);
            for (uint32_t expert = 0; expert < index.num_experts; ++expert) {
                bool miss = false;
                const auto entry = width.cache->acquire({layer, expert}, miss);
                if (miss) requests.push_back({{layer, expert}, &width.cache->entry(entry)});
            }
            width.store->read(requests);
            _logger->info("Expert preload: {}/{} layers", layer + 1, index.num_layers);
            if (progress) {
                fmt::print(stderr, "[moe-load] preloaded {}/{} layers in {:.3f}s\n", layer + 1,
                    index.num_layers, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
        }
        _logger->info("Expert preload complete: {} records in {:.3f}s (model initialization)",
            count, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    _expert_trace = get_env_var("SIMA_LLIMA_EXPERT_TRACE", false);
    _prefetch_early = get_env_var("SIMA_LLIMA_EXPERT_PREFETCH_EARLY", true);
    _expert_stats = get_env_var("SIMA_LLIMA_EXPERT_STATS", false);
    {
        const std::string min_weight = get_env_var("SIMA_LLIMA_EXPERT_MIN_WEIGHT", std::string{});
        _expert_min_weight = min_weight.empty() ? 0.0f : std::stof(min_weight);
        // Skipping keeps ~6 of 10 experts per layer; predicting 10 then mostly reads experts
        // that never run (80B, 8 GiB cap: 10.3 tok/s with top-10, 11.3 with top-7).
        if (_expert_min_weight > 0.0f
            && get_env_var("SIMA_LLIMA_EXPERT_PREFETCH_TOPK", std::string{}).empty()) {
            _expert_options.prefetch_topk = std::min<uint32_t>(_expert_options.prefetch_topk, 7);
        }
    }
    MLAModelWithBuffer::batched_dispatch = _batched_dispatch;
    if (_expert_options.prefetch_topk > 0) {
        auto& width = _expert_widths.at(1);
        _expert_predictor = ExpertPredictor::load(
            _expert_options.dir / "router_gates.bin", width.index->num_layers,
            width.index->num_experts, _cfg.lm_cfg.hidden_size
        );
        if (_expert_predictor) {
            width.prefetch.resize(3);
            for (auto& batch : width.prefetch) {
                batch.store = std::make_unique<ExpertStore>(
                    *width.index, _expert_options.prefetch_io_threads
                        ? _expert_options.prefetch_io_threads : _expert_options.io_threads
                );
            }
            // Read-ahead records must survive until their layer runs.
            width.cache->set_pin_batches(1 + _expert_options.prefetch_ahead);
            _logger->info(
                "Streamed MoE: expert prefetch, top {}, {} layer(s) ahead",
                _expert_options.prefetch_topk, _expert_options.prefetch_ahead
            );
        }
    }
    {
        const std::string short_tokens = get_env_var("SIMA_LLIMA_SHORT_PREFILL_TOKENS", std::string{});
        _short_prefill_tokens = short_tokens.empty() ? 0 : static_cast<uint16_t>(std::stoul(short_tokens));
    }
    if (get_env_var("SIMA_LLIMA_EXPERT_SELFTEST", false)) {
        _expert_selftest();
    }
}


void LanguageModel::_expert_selftest() {
    // The template ELF carries expert (layer 0, expert 0)'s weights in its reloc sections, and the
    // record of that expert holds the same bytes. Running the template unbound and then bound to
    // the record must give identical outputs; a difference means the reloc ports were bound in
    // the wrong order or at the wrong offsets.
    auto& width = _expert_widths.at(1);
    MLABuffer& norm_hidden = get_buffer("n1_norm_hidden");
    MLABuffer& weight = get_buffer("n1_moe_w0");
    MLABuffer& acc0 = get_buffer("n1_moe_acc0");
    MLABuffer& acc1 = get_buffer("n1_moe_acc1");
    const uint32_t hidden = _cfg.lm_cfg.hidden_size;
    std::vector<Eigen::bfloat16> x(hidden), zeros(hidden, Eigen::bfloat16(0.0f)), out_a(hidden), out_b(hidden);
    for (uint32_t i = 0; i < hidden; ++i) x[i] = Eigen::bfloat16(std::sin(0.37f * i));
    const Eigen::bfloat16 one(1.0f);
    norm_hidden.upload(x.data());
    weight.upload(&one);
    acc0.upload(zeros.data());
    std::map<uint8_t, MLABufferSlice> ifm{
        {0, MLABufferSlice{&norm_hidden}}, {1, MLABufferSlice{&weight}}, {2, MLABufferSlice{&acc0}},
    };
    std::map<uint8_t, MLABufferSlice> ofm{{0, MLABufferSlice{&acc1}}};
    MLAModelWithBuffer unbound(_get_elf_path_expert_template(1), {}, {}, 9999);
    unbound._ifms = {MLABufferSlice{&norm_hidden}, MLABufferSlice{&weight}, MLABufferSlice{&acc0}};
    unbound._ofms = {MLABufferSlice{&acc1}};
    unbound.run(&ifm, &ofm);
    acc1.download(out_a.data());

    width.cache->begin_batch();
    width.slots->begin_batch();
    bool miss = false;
    const uint32_t id = width.cache->acquire({0, 0}, miss);
    if (miss) {
        const ExpertStore::Request request{{0, 0}, &width.cache->entry(id)};
        width.store->read(std::span<const ExpertStore::Request>(&request, 1));
    }
    acc0.upload(zeros.data());
    width.slots->slot_for(id, *width.cache).run(&ifm, &ofm);
    acc1.download(out_b.data());

    size_t differ = 0;
    for (uint32_t i = 0; i < hidden; ++i) differ += float(out_a[i]) != float(out_b[i]);
    _logger->info(
        "Expert self-test: unbound vs record (0,0): {} of {} outputs differ; out[0..3] = {} {} {} / {} {} {}",
        differ, hidden, float(out_a[0]), float(out_a[1]), float(out_a[2]),
        float(out_b[0]), float(out_b[1]), float(out_b[2])
    );
}


void LanguageModel::_queue_expert_chain(
    uint16_t moe_nt, uint8_t layer_idx,
    std::span<const uint32_t> experts,
    std::span<const MLABufferSlice> weights,
    const MLABufferSlice& output,
    const std::function<void()>& while_reading,
    std::span<const MLABufferSlice> selectors
) {
    // Experts run in batches of one slot each. Within a batch, experts already in the cache are
    // queued and submitted first, so the MLA runs them while the misses are read from storage.
    // While a batch executes, the next batch's misses are already being read. The cache keeps
    // the current and previous batch resident, so read-ahead never evicts a pending expert.
    if (experts.empty()) {
        throw std::logic_error("Streamed MoE expert chain is empty");
    }
    auto& width = _expert_widths.at(moe_nt);
    auto& pool = *width.slots;
    auto& cache = *width.cache;
    auto& stats = _moe_stats[_moe_phase];
    const auto ns_since = [](std::chrono::steady_clock::time_point t) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t).count());
    };
    const uint64_t rebinds_before = pool.rebinds();
    const uint64_t rebind_ns_before = pool.rebind_ns();
    // Experts read ahead for this layer may still be in flight; they are queued only after the
    // prefetch reads finish, everything else goes first.
    // This layer's read-ahead batch (decode only). The prediction thread writes other slots only.
    auto* prefetch = width.prefetch.empty() ? nullptr
        : &width.prefetch[layer_idx % width.prefetch.size()];
    if (prefetch && prefetch->layer != layer_idx) prefetch = nullptr;
    std::vector<uint32_t> in_prefetch;
    if (prefetch) {
        for (const auto& key : prefetch->keys) in_prefetch.push_back(key.expert);
    }
    const auto is_prefetched = [&](uint32_t e) {
        return std::find(in_prefetch.begin(), in_prefetch.end(), e) != in_prefetch.end();
    };
    // Index of this layer's prefetched expert e in its read-ahead batch (keys[i] is reads[i]).
    const auto prefetch_request = [&](uint32_t e) {
        for (size_t i = 0; i < prefetch->keys.size(); ++i) {
            if (prefetch->keys[i].expert == e) return i;
        }
        throw std::logic_error("Expert is not in the prefetch batch");
    };
    bool prefetch_done = in_prefetch.empty();
    MLABuffer* acc[2] = {
        &get_buffer(fmt::format("n{}_moe_acc0", moe_nt)),
        &get_buffer(fmt::format("n{}_moe_acc1", moe_nt)),
    };
    MLABuffer* norm_hidden = &get_buffer(fmt::format("n{}_norm_hidden", moe_nt));

    struct Batch {
        size_t begin = 0;
        size_t end = 0;
        std::vector<uint32_t> entries;
        std::vector<bool> miss;
        std::vector<ExpertStore::Request> reads;
    };
    const auto prepare = [&](size_t begin) {
        cache.begin_batch();
        Batch batch;
        batch.begin = begin;
        // Decode runs one token's experts in one batch; prefill flushes every prefill_batch.
        const size_t batch_size = moe_nt == 1 ? pool.num_slots() : _expert_options.prefill_batch;
        batch.end = std::min(experts.size(), begin + std::min<size_t>(batch_size, pool.num_slots()));
        for (size_t j = batch.begin; j < batch.end; ++j) {
            bool miss = false;
            const uint32_t id = cache.acquire({layer_idx, experts[j]}, miss);
            batch.entries.push_back(id);
            batch.miss.push_back(miss);
            if (miss) batch.reads.push_back({{layer_idx, experts[j]}, &cache.entry(id)});
            ++(miss ? stats.misses : stats.hits);
        }
        if (!batch.reads.empty()) width.store->start(batch.reads);
        return batch;
    };

    if (width.grouped_prefill) {
        auto& fused = *width.grouped_prefill;
        const uint32_t group = fused.num_slots();
        const uint32_t rows = group * _expert_packed_tokens;
        if (experts.size() % group || while_reading) {
            throw std::logic_error("Expected complete, resident prefill groups");
        }
        auto* selector = &get_buffer("n128_moe_selectors");
        auto* scales = &get_buffer("n128_moe_chain_weights");
        const auto start_ns = fused.rebind_ns();
        const auto start_count = fused.rebinds();
        cache.begin_batch();
        std::vector<uint32_t> entries;
        entries.reserve(experts.size());
        for (auto expert : experts) {
            bool miss = false;
            entries.push_back(cache.acquire({layer_idx, expert}, miss));
            if (miss) throw std::logic_error("Grouped prefill requires all expert records resident");
            ++stats.hits;
        }
        for (uint32_t begin = 0; begin < experts.size(); begin += group) {
            const uint32_t job = begin / group;
            // Do not relocate an instance while its previous submission is in flight.
            if (job && job % ExpertWidthState::prefill_instances == 0) _flush(stats);
            auto& model = fused.bind(std::span<const uint32_t>(entries).subspan(begin, group), cache);
            const uint32_t offset = begin * _expert_packed_tokens;
            std::map<uint8_t, MLABufferSlice> ifm{
                {0, MLABufferSlice{norm_hidden}}, {1, MLABufferSlice{acc[job % 2]}},
                {2, MLABufferSlice{selector, {offset, 0}, {rows, moe_nt}}},
                {3, MLABufferSlice{scales, {offset, 0}, {rows, 1}}}
            };
            const bool last = begin + group == experts.size();
            std::map<uint8_t, MLABufferSlice> ofm{{0, last ? output : MLABufferSlice{acc[1 - job % 2]}}};
            model.add_to_queue(&ifm, &ofm);
            MLAModelWithBuffer::submit_queue();
            if (!begin) stats.first_submit_ns += ns_since(_router_done);
        }
        stats.expert_jobs += experts.size() / group;
        stats.rebinds += fused.rebinds() - start_count;
        stats.rebind_ns += fused.rebind_ns() - start_ns;
        return;
    }

    auto* decode = width.fused.get();
    if (width.decode_two && experts.size() == 2) decode = width.decode_two.get();
    if (width.decode_four && experts.size() == 4) decode = width.decode_four.get();
    if (moe_nt == 1 && decode && experts.size() % decode->num_slots() == 0
        && pool.num_slots() >= experts.size()) {
        // Fused decode keeps every selected expert in order, using one or more groups.
        // All records are pinned before any group is queued.
        Batch batch = prepare(0);
        if (while_reading) while_reading();
        bool any_prefetched = false;
        for (size_t j = 0; j < experts.size(); ++j) {
            if (!batch.miss[j] && is_prefetched(experts[j])) {
                any_prefetched = true;
                ++stats.prefetch_used;
            }
        }
        if (any_prefetched && !prefetch_done) {
            const auto wait_start = std::chrono::steady_clock::now();
            prefetch->store->wait();
            stats.prefetch_wait_ns += ns_since(wait_start);
        }
        if (!batch.reads.empty()) {
            const auto read_start = std::chrono::steady_clock::now();
            width.store->wait();
            stats.read_ns += ns_since(read_start);
        }
        auto& fused = *decode;
        const uint64_t fused_rebinds = fused.rebinds();
        const uint64_t fused_rebind_ns = fused.rebind_ns();
        const size_t group = fused.num_slots();
        int current = 0;
        for (size_t begin = 0; begin < experts.size(); begin += group) {
            auto& model = fused.bind(std::span<const uint32_t>(batch.entries).subspan(begin, group), cache);
            std::map<uint8_t, MLABufferSlice> ifm{{0, MLABufferSlice{norm_hidden}}, {1, MLABufferSlice{acc[current]}}};
            for (size_t j = 0; j < group; ++j) ifm.emplace(static_cast<uint8_t>(j + 2), weights[begin + j]);
            const bool last = begin + group == experts.size();
            std::map<uint8_t, MLABufferSlice> ofm{{0, last ? MLABufferSlice{output} : MLABufferSlice{acc[1 - current]}}};
            model.add_to_queue(&ifm, &ofm);
            if (!_batched_dispatch) MLAModelWithBuffer::submit_queue();
            current = 1 - current;
        }
        stats.first_submit_ns += ns_since(_router_done);
        stats.expert_jobs += experts.size();
        stats.rebinds += fused.rebinds() - fused_rebinds;
        stats.rebind_ns += fused.rebind_ns() - fused_rebind_ns;
        return;
    }

    size_t queued = 0;
    int current = 0;  // the router seeded acc0
    const auto queue_job = [&](const Batch& batch, size_t j) {
        const bool last = ++queued == experts.size();
        std::map<uint8_t, MLABufferSlice> ifm{
            {0, MLABufferSlice{norm_hidden}},
            {1, weights[j]},
            {2, MLABufferSlice{acc[current]}},
        };
        if (!selectors.empty()) {
            if (selectors.size() != experts.size()) throw std::logic_error("Packed selector/job mismatch");
            ifm.emplace(3, selectors[j]);
        }
        std::map<uint8_t, MLABufferSlice> ofm{
            {0, last ? output : MLABufferSlice{acc[1 - current]}},
        };
        if (_expert_trace) {
            spdlog::info(
                "expert job n{} layer {} expert {} entry {} chain {}/{} miss {}", moe_nt, layer_idx,
                experts[j], batch.entries[j - batch.begin], queued - 1, experts.size(),
                static_cast<bool>(batch.miss[j - batch.begin])
            );
        }
        pool.slot_for(batch.entries[j - batch.begin], cache).add_to_queue(&ifm, &ofm);
        // Async mode submits at once, so the MLA runs this expert while the next is prepared.
        // Batched mode leaves it queued for the next batched dispatch.
        if (!_batched_dispatch) MLAModelWithBuffer::submit_queue();
        if (queued == 1) stats.first_submit_ns += ns_since(_router_done);
        current = 1 - current;
    };

    Batch batch = prepare(0);
    while (true) {
        pool.begin_batch();
        for (size_t j = batch.begin; j < batch.end; ++j) {
            if (!batch.miss[j - batch.begin] && !is_prefetched(experts[j])) queue_job(batch, j);
        }
        bool any_prefetched = false;
        for (size_t j = batch.begin; j < batch.end; ++j) {
            any_prefetched |= !batch.miss[j - batch.begin] && is_prefetched(experts[j]);
        }
        if (any_prefetched) {
            // Wait only for the prefetched records this layer uses, each queued as soon as it
            // lands; mispredicted reads keep running (the next _issue_prefetch waits for them).
            // Earlier, a full wait() here often waited for the next layer's batch instead, since
            // the prediction thread had already replaced it.
            for (size_t j = batch.begin; j < batch.end; ++j) {
                if (batch.miss[j - batch.begin] || !is_prefetched(experts[j])) continue;
                if (!prefetch_done) {
                    const auto wait_start = std::chrono::steady_clock::now();
                    prefetch->store->wait_for(prefetch_request(experts[j]));
                    stats.prefetch_wait_ns += ns_since(wait_start);
                }
                ++stats.prefetch_used;
                queue_job(batch, j);
            }
            prefetch_done = true;
        }
        // Next-layer prediction starts only now: its first step waits for and then replaces the
        // prefetch batch, so this layer's prefetched records must be consumed first.
        if (while_reading && batch.begin == 0) while_reading();
        if (!batch.reads.empty()) {
            const auto read_start = std::chrono::steady_clock::now();
            width.store->wait();
            stats.read_ns += ns_since(read_start);
        }
        for (size_t j = batch.begin; j < batch.end; ++j) {
            if (batch.miss[j - batch.begin]) queue_job(batch, j);
        }
        if (batch.end == experts.size()) break;
        // Start reading the next batch, then let this one finish before its slots are rebound.
        Batch next = prepare(batch.end);
        _flush(stats);
        batch = std::move(next);
    }
    stats.expert_jobs += experts.size();
    stats.rebinds += pool.rebinds() - rebinds_before;
    stats.rebind_ns += pool.rebind_ns() - rebind_ns_before;
}


std::vector<Eigen::bfloat16> LanguageModel::_host_topk(std::vector<int32_t>& indices) {
    // Same selection as the MLA router: the top_k largest logits in descending order (ties keep
    // the lower expert id), weighted by the softmax over those logits when norm_topk_prob
    // (renormalized top-k), else by the softmax over all experts.
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t num_experts = moe.num_experts;
    const uint16_t top_k = moe.num_experts_per_tok;
    std::vector<Eigen::bfloat16> raw(num_experts);
    get_buffer("n1_router_logits").download(raw.data());
    std::vector<float> logits(raw.begin(), raw.end());
    std::vector<int32_t> order(num_experts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    const float top = logits[order[0]];
    double denom = 0.0;
    if (moe.norm_topk_prob) {
        for (uint16_t j = 0; j < top_k; ++j) denom += std::exp(double(logits[order[j]]) - top);
    } else {
        for (const float l : logits) denom += std::exp(double(l) - top);
    }
    std::vector<Eigen::bfloat16> weights(top_k);
    for (uint16_t j = 0; j < top_k; ++j) {
        indices[j] = order[j];
        weights[j] = Eigen::bfloat16(float(std::exp(double(logits[order[j]]) - top) / denom));
    }
    return weights;
}


void LanguageModel::_run_streamed_moe_post(
    std::map<uint8_t, MLABufferSlice>* ifm_map,
    uint16_t num_tokens, uint8_t layer_idx
) {
    const auto& moe = _cfg.lm_cfg.moe_cfg.value();
    const uint16_t num_experts = moe.num_experts;
    const uint16_t top_k = moe.num_experts_per_tok;
    const bool is_last = (layer_idx == _cfg.lm_cfg.num_hidden_layers - 1);
    const uint16_t moe_nt = is_last ? 1 : num_tokens;
    const LanguageModelMapKey model_key{num_tokens, layer_idx, 0};

    // Router: attention projection (attention layers), residual, norm, top-k and the
    // shared-expert accumulator seed. Flush so the selected experts can be read back.
    auto& stats = _moe_stats[_moe_phase];
    const auto step_start = std::chrono::steady_clock::now();
    const uint64_t accounted_before = stats.mla_wait_ns + stats.read_ns + stats.rebind_ns;
    _router_model_map.at(model_key).add_to_queue(ifm_map);
    // Run the previous layer's experts, this layer's mixing unit and the router. The helper
    // thread started by the previous layer predicts this layer's experts and issues their
    // prefetch reads meanwhile; it is joined before the cache is used again.
    _flush(stats);
    if (_prediction_worker.busy()) {
        const auto predict_start = std::chrono::steady_clock::now();
        _prediction_worker.join();
        stats.predict_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - predict_start).count();
    }
    _router_done = std::chrono::steady_clock::now();
    ++stats.layers;

    // Opt-in diagnostics for comparing grouped and token-wise prefill. Disabled
    // during benchmarks; downloads synchronize the accelerator queue.
    const char* trace_directory = std::getenv("COUPANG_MOE_TRACE_DIR");
    static std::map<std::pair<int, int>, uint64_t> trace_steps;
    const uint64_t trace_step = trace_directory
        ? trace_steps[{_moe_phase, layer_idx}]++ : 0;
    const auto trace_buffer = [&](const char* label, MLABuffer& buffer) {
        if (!trace_directory) return;
        std::filesystem::create_directories(trace_directory);
        std::vector<uint8_t> bytes(buffer.get_num_elems() * buffer.get_elem_size());
        buffer.download(bytes.data());
        const auto path = std::filesystem::path(trace_directory) / fmt::format(
            "phase{}_step{}_n{}_layer{}_{}.bin", _moe_phase,
            trace_step,
            num_tokens, layer_idx, label
        );
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (!file) throw std::runtime_error("Failed to write MoE diagnostic trace");
    };
    if (trace_directory) {
        trace_buffer("norm", get_buffer(fmt::format("n{}_norm_hidden", moe_nt)));
        trace_buffer("seed", get_buffer(fmt::format("n{}_moe_acc0", moe_nt)));
        if (is_last) {
            trace_buffer("last_input", get_buffer(fmt::format("n{}_buffer1", num_tokens)));
            trace_buffer("last_attention", get_buffer(fmt::format("n{}_buffer3", num_tokens)));
            trace_buffer("last_gate", get_buffer(fmt::format("n{}_buffer_gate", num_tokens)));
        }
    }

    std::vector<int32_t> indices(static_cast<size_t>(moe_nt) * top_k);
    uint16_t route_count = top_k;
    std::vector<Eigen::bfloat16> slot_values;  // decode: the selected experts' weights
    if (moe_nt == 1 && moe.host_topk) {
        // Top-k on the host: it is ~86% of the router's MLA time, and the host waits here anyway.
        const auto route_start = std::chrono::steady_clock::now();
        slot_values = _host_topk(indices);
        // The last prefill layer also uses n1. Never prune that row or token-wise prefill.
        if (_moe_phase == 1 && _expert_widths.at(1).decode_two) {
            route_count = (layer_idx < 4 || layer_idx >= 32) ? 4 : 2;
            float mass = 0.0f;
            for (uint16_t j = 0; j < route_count; ++j) mass += float(slot_values[j]);
            if (!(mass > 0.0f)) throw std::runtime_error("Invalid retained router mass");
            const float divisor = std::pow(mass, 0.65f);
            for (uint16_t j = 0; j < route_count; ++j) {
                slot_values[j] = Eigen::bfloat16(float(slot_values[j]) / divisor);
            }
        }
        get_buffer("n1_moe_wslots").upload(slot_values.data());
        stats.route_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - route_start).count();
    } else {
        get_buffer(fmt::format("n{}_router_indices", moe_nt)).download(indices.data());
    }
    for (const int32_t e : indices) {
        if (e < 0 || e >= num_experts) {
            throw std::runtime_error(fmt::format(
                "MoE router emitted out-of-range expert index {} (layer {})", e, layer_idx
            ));
        }
    }

    std::vector<uint32_t> experts;
    std::vector<MLABufferSlice> weights;
    std::vector<MLABufferSlice> selectors;
    if (moe_nt == 1) {
        if (_expert_min_weight > 0.0f && slot_values.empty()) {
            slot_values.resize(top_k);
            get_buffer("n1_router_values").download(slot_values.data());
        }
        for (uint16_t j = 0; j < route_count; ++j) {
            // Values are sorted descending; always keep the top expert.
            if (j > 0 && !slot_values.empty() && float(slot_values[j]) < _expert_min_weight) break;
            experts.push_back(static_cast<uint32_t>(indices[j]));
            if (moe.host_topk) {
                weights.emplace_back(
                    &get_buffer("n1_moe_wslots"), std::vector<uint32_t>{j, 0},
                    std::vector<uint32_t>{1, 1}
                );
            } else {
                weights.emplace_back(&get_buffer(fmt::format("n1_moe_w{}", j)));
            }
        }
    } else {
        // Prefill: one job per expert activated by a real prompt row, weighted per token (0
        // where unrouted). Padding rows of the last chunk keep only the shared expert; their
        // outputs are never used, so their routing would only add experts to run.
        std::vector<Eigen::bfloat16> values(static_cast<size_t>(moe_nt) * top_k);
        get_buffer(fmt::format("n{}_router_values", moe_nt)).download(values.data());
        const uint16_t valid_rows = std::min<uint16_t>(_moe_valid_rows, moe_nt);
        std::vector<int32_t> position(num_experts, -1);
        for (size_t sel = 0; sel < static_cast<size_t>(valid_rows) * top_k; ++sel) {
            const int32_t e = indices[sel];
            if (e < 0 || e >= num_experts)
                throw std::runtime_error("Router returned an invalid expert index");
            if (position[e] < 0) {
                position[e] = static_cast<int32_t>(experts.size());
                experts.push_back(static_cast<uint32_t>(e));
            }
        }
        MLABuffer& chain = get_buffer(fmt::format("n{}_moe_chain_weights", moe_nt));
        const auto& grouped = _expert_widths.at(moe_nt).grouped_prefill;
        if (grouped) {
            // The router barrier released the preceding layer's selector buffer.
            // Group by first appearance and preserve token order within each expert.
            using BF = Eigen::bfloat16;
            auto& selector = get_buffer("n128_moe_selectors");
            if (selector.get_buf_len() != selector.get_num_elems() * sizeof(BF) ||
                !selector.get_virtual_addr())
                throw std::logic_error("Expected contiguous BF16 selectors");
            std::vector<std::vector<size_t>> by_expert(experts.size());
            for (size_t i = 0; i < static_cast<size_t>(valid_rows) * top_k; ++i) {
                if (float(values[i]) != 0.0f)
                    by_expert[position[indices[i]]].push_back(i);
            }
            const size_t width = _expert_packed_tokens;
            const size_t group = grouped->num_slots();
            size_t slots = 0;
            for (const auto& rows : by_expert) slots += (rows.size() + width - 1) / width;
            slots = (slots + group - 1) / group * group;
            const size_t count = slots * width * moe_nt;
            if (!slots || count > selector.get_num_elems() || slots * width > chain.get_num_elems())
                throw std::logic_error("Grouped prefill exceeds selector or scale capacity");

            std::vector<uint32_t> packed;
            packed.reserve(slots);
            std::vector<BF> scales(chain.get_num_elems(), BF(0.0f));
            auto* dst = static_cast<BF*>(selector.get_virtual_addr());
            std::fill_n(dst, count, BF(0.0f));
            for (size_t k = 0; k < by_expert.size(); ++k) {
                const auto& rows = by_expert[k];
                const size_t start = packed.size() * width;
                for (size_t r = 0; r < rows.size(); ++r) {
                    if (r % width == 0) packed.push_back(experts[k]);
                    dst[(start + r) * moe_nt + rows[r] / top_k] = BF(1.0f);
                    scales[start + r] = values[rows[r]];
                }
            }
            // Inactive slots share a resident record and have zero selectors and scales.
            packed.resize(slots, packed.back());
            selector.flush_cache(0, count * sizeof(BF));
            chain.upload(scales.data());
            experts = std::move(packed);
        } else {
            std::vector<Eigen::bfloat16> token_weights(
                static_cast<size_t>(num_experts) * moe_nt, Eigen::bfloat16(0.0f)
            );
            for (uint16_t t = 0; t < valid_rows; ++t) {
                for (uint16_t j = 0; j < top_k; ++j) {
                    const size_t sel = static_cast<size_t>(t) * top_k + j;
                    token_weights[static_cast<size_t>(position[indices[sel]]) * moe_nt + t] = values[sel];
                }
            }
            chain.upload(token_weights.data());
            for (size_t k = 0; k < experts.size(); ++k) {
                weights.emplace_back(
                    &chain,
                    std::vector<uint32_t>{static_cast<uint32_t>(k * moe_nt), 0},
                    std::vector<uint32_t>{moe_nt, 1}
                );
            }
            if (_expert_packed_tokens) {
                auto& selector_buffer = get_buffer(fmt::format("n{}_moe_selectors", moe_nt));
                std::vector<Eigen::bfloat16> selection(selector_buffer.get_num_elems(), Eigen::bfloat16(0.0f));
                std::vector<uint32_t> packed_experts;
                std::vector<MLABufferSlice> packed_weights;
                for (size_t k = 0; k < experts.size(); ++k) {
                    std::vector<uint16_t> rows;
                    for (uint16_t t = 0; t < valid_rows; ++t) {
                        if (float(token_weights[k * moe_nt + t]) != 0.0f) rows.push_back(t);
                    }
                    for (size_t begin = 0; begin < rows.size(); begin += _expert_packed_tokens) {
                        const size_t job = packed_experts.size();
                        const size_t end = std::min(rows.size(), begin + _expert_packed_tokens);
                        if ((job + 1) * _expert_packed_tokens * moe_nt > selection.size()) {
                            throw std::logic_error("Packed expert selector capacity exceeded");
                        }
                        for (size_t r = begin; r < end; ++r) {
                            const size_t row = job * _expert_packed_tokens + r - begin;
                            selection[row * moe_nt + rows[r]] = Eigen::bfloat16(1.0f);
                        }
                        packed_experts.push_back(experts[k]);
                        packed_weights.push_back(weights[k]);
                        selectors.emplace_back(&selector_buffer,
                            std::vector<uint32_t>{static_cast<uint32_t>(job * _expert_packed_tokens), 0},
                            std::vector<uint32_t>{_expert_packed_tokens, moe_nt});
                    }
                }
                selector_buffer.upload(selection.data());
                experts = std::move(packed_experts);
                weights = std::move(packed_weights);
            }
        }
    }

    // Decode read-ahead: from this layer's normalized hidden state, predict the experts of the
    // next prefetch_ahead layers on a helper thread and read the uncached ones. With
    // SIMA_LLIMA_EXPERT_PREFETCH_EARLY (default 1) this starts right after the router readback,
    // concurrently with queuing this layer's experts (the cache is locked; each layer has its
    // own read-ahead batch); with 0 it starts once this layer's cached experts are queued.
    const bool prefetch = moe_nt == 1 && _moe_phase == 1 && _expert_predictor
        && layer_idx + 1 < _cfg.lm_cfg.num_hidden_layers;
    const auto start_prediction = [&] {
        _pending_prediction_layer = static_cast<uint8_t>(layer_idx + 1);
        const uint32_t last = std::min<uint32_t>(
            layer_idx + _expert_options.prefetch_ahead, _cfg.lm_cfg.num_hidden_layers - 1
        );
        _prediction_worker.submit([this, layer_idx, last] {
            // n1_norm_hidden is final once the router finished, and expert jobs only read it.
            std::vector<Eigen::bfloat16> hidden_bf16(_cfg.lm_cfg.hidden_size);
            get_buffer("n1_norm_hidden").download(hidden_bf16.data());
            const std::vector<float> hidden(hidden_bf16.begin(), hidden_bf16.end());
            for (uint32_t target = layer_idx + 1u; target <= last; ++target) {
                const auto predicted = _expert_predictor->predict(
                    target, hidden, _expert_options.prefetch_topk
                );
                _issue_prefetch(static_cast<uint8_t>(target), predicted);
            }
        });
    };
    if (prefetch && _prefetch_early) start_prediction();
    _queue_expert_chain(
        moe_nt, layer_idx, experts, weights, _streamed_moe_output.at(model_key),
        prefetch && !_prefetch_early ? std::function<void()>(start_prediction) : std::function<void()>{},
        selectors
    );
    if (trace_directory) {
        _flush(stats);
        trace_buffer("output", *_streamed_moe_output.at(model_key).get_buf_ptr());
    }
    if (is_last) {
        _final_head_model_map.at(model_key).add_to_queue();
    }
    const uint64_t step_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - step_start).count();
    const uint64_t accounted = stats.mla_wait_ns + stats.read_ns + stats.rebind_ns - accounted_before;
    stats.host_ns += step_ns > accounted ? step_ns - accounted : 0;
}


void LanguageModel::_flush(ExpertPhaseStats& stats) {
    const auto wait_start = std::chrono::steady_clock::now();
    if (_batched_dispatch) {
        MLAModelWithBuffer::run_queue_batched();
    } else {
        MLAModelWithBuffer::run_queue();
    }
    stats.mla_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - wait_start).count();
}


void LanguageModel::_issue_prefetch(uint8_t layer_idx, const std::vector<uint32_t>& predicted) {
    auto& width = _expert_widths.at(1);
    auto& stats = _moe_stats[_moe_phase];
    auto& batch = width.prefetch[layer_idx % width.prefetch.size()];
    // The slot's previous batch (an earlier layer, or an earlier prediction for this layer) must
    // finish before the store is reused; its records are then ordinary cache entries.
    const auto wait_start = std::chrono::steady_clock::now();
    batch.store->wait();
    stats.prefetch_reuse_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - wait_start).count();
    batch.layer = layer_idx;
    batch.keys.clear();
    batch.reads.clear();
    for (const uint32_t e : predicted) {
        const ExpertKey key{layer_idx, e};
        if (width.cache->contains(key)) continue;
        bool miss = false;
        const uint32_t id = width.cache->acquire(key, miss, _expert_options.prefetch_low_priority);
        if (miss) {
            batch.reads.push_back({key, &width.cache->entry(id)});
            batch.keys.push_back(key);
        }
    }
    stats.prefetches += batch.reads.size();
    batch.store->start(batch.reads);
}


void LanguageModel::_report_moe_stats(int phase, double seconds, uint64_t tokens) {
    const auto& s = _moe_stats[phase];
    const auto ms = [](uint64_t ns) { return ns / 1e6; };
    uint64_t add_now = 0, submit_now = 0, reap_now = 0, jobs_now = 0;
    MLAModelWithBuffer::host_counters(add_now, submit_now, reap_now, jobs_now);
    const double lookups = double(s.hits + s.misses);
    const uint64_t record = _expert_widths.at(phase == 0 && _use_group_token_models ? _cfg.pipeline_cfg.input_token_group_size : 1).index->source_record_size;
    const std::string line = fmt::format(
        "[moe-stats] {} tokens={} time={:.3f}s | layers={} expert_jobs={} hits={} misses={} "
        "hit_rate={:.1f}% nvme={:.2f}GB | mla_wait={:.0f}ms nvme_read={:.0f}ms rebind={:.0f}ms "
        "({} rebinds, {:.1f}us each) host_other={:.0f}ms | mla_tile={:.0f}ms ({:.1f}ms/token) | "
        "prefetch={} used={} predict={:.0f}ms prefetch_wait={:.0f}ms prefetch_reuse_wait={:.0f}ms "
        "first_submit_gap={:.0f}ms route={:.0f}ms | "
        "jobs={} add_to_queue={:.0f}ms submit={:.0f}ms reap={:.0f}ms",
        phase == 0 ? "prefill" : "decode", tokens, seconds, s.layers, s.expert_jobs, s.hits,
        s.misses, lookups ? 100.0 * s.hits / lookups : 0.0, s.misses * double(record) / 1e9,
        ms(s.mla_wait_ns), ms(s.read_ns), ms(s.rebind_ns), s.rebinds,
        s.rebinds ? s.rebind_ns / 1e3 / s.rebinds : 0.0, ms(s.host_ns),
        (MLAModelWithBuffer::total_tile_us() - s.tile_start_us) / 1e3,
        tokens ? (MLAModelWithBuffer::total_tile_us() - s.tile_start_us) / 1e3 / tokens : 0.0,
        s.prefetches, s.prefetch_used, ms(s.predict_ns), ms(s.prefetch_wait_ns),
        ms(s.prefetch_reuse_wait_ns),
        ms(s.first_submit_ns), ms(s.route_ns), jobs_now - s.jobs0, ms(add_now - s.add0), ms(submit_now - s.submit0),
        ms(reap_now - s.reap0)
    );
    _logger->info("{}", line);
    std::cerr << line << std::endl;
    if (MLAModelWithBuffer::unit_profile_enabled()) {
        std::cerr << MLAModelWithBuffer::unit_profile_report(tokens) << std::flush;
    }
}

}
}
