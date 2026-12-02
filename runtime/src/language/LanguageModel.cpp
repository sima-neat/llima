#include "language/EmbeddingOffload.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <string_view>

#include <Eigen/Dense>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "language/speculative/EagleHelpers.hpp"
#include "language/LanguageModel.hpp"
#include "language/LayerExecutor.hpp"
#include "language/LanguageModelState.hpp"
#include "language/RequestScope.hpp"
#include "Utils.hpp"

namespace simaai {
namespace llima {

LanguageModel::~LanguageModel() { _finalize(); }

void LanguageModel::stop_model() { _request_control->interrupts.fetch_add(1, std::memory_order_relaxed); }

const std::set<uint32_t>& LanguageModel::get_stop_token_ids() const { return _request_control->GetLimits().stop_token_ids; }

void LanguageModel::set_kv_cache_len(uint16_t len) { _active_cache->kv_cache_len = len; }


LanguageModel::LanguageModel(
    std::filesystem::path model_path,
    std::set<uint32_t> stop_token_ids,
    std::optional<uint32_t> image_token_id,
    std::optional<uint32_t> pad_token_id,
    TextStreamer& text_streamer,
    std::shared_ptr<FileProvider> file_provider,
    size_t max_cache_slots
) : _assets(LanguageAssets::acquire(model_path, std::move(file_provider))),
    _cfg(_assets->cfg),
    _elf_dir(_assets->package->elf_dir),
    _devkit_dir(_assets->package->devkit_dir),
    _files(_assets->package->files),
    _logger(_assets->package->logger),
    _cache_layout(std::make_unique<CacheLayout>()),
    _cache_slots(1),
    _active_cache(nullptr),
    _cache_ids(_cfg.lm_cfg.is_speculative_draft() ? std::nullopt
                                               : std::optional<CacheSlots>(std::in_place, max_cache_slots)),
    _workspace(std::make_unique<LanguageWorkspace>()),
    _request_control(std::make_unique<RequestControl>(std::move(stop_token_ids),
        _cfg.pipeline_cfg.max_num_tokens, text_streamer)),
    _image_token_id(image_token_id),
    _pad_token_id(pad_token_id)
{
    std::lock_guard execution_lock(RuntimeContext::GetInstance().execution_mutex);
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
    );
    // The compiler emits logits for all drafts and MTP targets, regardless of return_logits.
    _lm_head_returns_logits = _cfg.lm_cfg.lm_head_num_splits != 1
        || _cfg.pipeline_cfg.return_logits || _cfg.lm_cfg.is_speculative_draft()
        || _cfg.lm_cfg.is_gemma4_mtp_target();

    _initialize();
    _workspace->publish_buffer_bytes();
}


void LanguageModel::_initialize() {
    _logger->info("Language model initialize starting ...");
    _assets->prepare_embeddings();
    _define_buffers();
    _init_cache_layout();
    _cache_slots.front() = std::make_unique<SequenceCache>(*_cache_layout);
    _active_cache = _cache_slots.front().get();
    _init_attention_bindings();
    for (auto* buffers : {&_assets->buffers, &_workspace->buffers}) {
        for (auto& [name, buffer] : *buffers) buffer.try_allocate();
    }

    // Define and load the models in parallel.
    _define_models();
    MlaModelWithBuffer::load_all_models(_elf_dir / _cfg.language_model_name, _files.get());

    // Resolve the MoE host round-trip handles once (buffers allocated above).
    if (_cfg.lm_cfg.is_moe()) {
        _init_moe_host_cache();
    }

    _assets->load();

    get_buffer("global_freq_real").upload(_assets->global_freq_host.re.data());
    get_buffer("global_freq_imag").upload(_assets->global_freq_host.im.data());
    if (_cfg.lm_cfg.attn_cfg.swa_enable) {
        get_buffer("local_freq_real").upload(_assets->local_freq_host.re.data());
        get_buffer("local_freq_imag").upload(_assets->local_freq_host.im.data());
    }

    // Upload the future token mask.
    const uint16_t max_future_token_mask_size = _get_max_future_token_mask_size();
    if (max_future_token_mask_size > 1) {
        std::vector<Eigen::bfloat16> future_token_mask(
            max_future_token_mask_size - 1,
            std::numeric_limits<Eigen::bfloat16>::lowest()
        );
        MlaBuffer& future_token_mask_buf = get_buffer("future_token_mask");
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
    _logger->info("Language model initialize completed");
}

bool LanguageModel::_has_linear_attention_layers() const {
    return std::find(
        _cfg.lm_cfg.layer_types.begin(),
        _cfg.lm_cfg.layer_types.end(),
        LayerType::LinearAttention
    ) != _cfg.lm_cfg.layer_types.end();
}


const LinearAttentionConfig& LanguageModel::GetLinearAttnCfg() const {
    if (!_cfg.lm_cfg.linear_attn_cfg.has_value()) {
        throw std::runtime_error("linear_attention layers require linear_attn_cfg");
    }
    const auto& linear_cfg = _cfg.lm_cfg.linear_attn_cfg.value();
    if (linear_cfg.conv_kernel_dim <= 1) {
        throw std::runtime_error("linear_attn_cfg.conv_kernel_dim must be greater than 1");
    }
    return linear_cfg;
}


std::optional<std::vector<uint32_t>> LanguageModel::run_model(
    std::span<const uint32_t> input_token_ids, const TokenRunOptions& options, LanguageModel* draft
) {
    if (options.stop.stop_requested()) {
        if (options.performance) *options.performance = {};
        return std::nullopt;
    }
    RequestScope request(*this, draft, {}, options.stop);
    request.start();
    create_input_buffers(input_token_ids);
    auto output = _generate_tokens(request, input_token_ids, options.max_total_tokens,
        std::nullopt, options.performance, 0);
    request.finish(options.performance);
    return request.IsCancelled() ? std::nullopt : output;
}

std::optional<std::vector<uint32_t>> LanguageModel::_generate_tokens(
    RequestScope& request, std::span<const uint32_t> ids, std::optional<uint16_t> limit,
    std::optional<ChronoTimer> timer, GenerationPerformanceResult* performance, uint16_t stable_prefix
) {
    if (request.IsCancelled()) {
        if (performance) *performance = {};
        return std::nullopt;
    }
    auto& state = _request_control->require_active_request();
    auto& max_tokens = state.limits.max_num_tokens;
    if (limit) max_tokens = std::min(*limit, _cfg.pipeline_cfg.max_num_tokens);
    auto* draft = request.GetDraft();
    if (!draft) return _run_model_ordinary(ids, timer, stable_prefix, performance);
    draft->_request_control->require_active_request();
    if (performance) {
        *performance = {};
        performance->accepted_draft_tokens = 0;
    }
    if (!timer) timer.emplace(true);
    const auto& spec = *_cfg.lm_cfg.speculative_decoding_cfg;
    if (spec.is_gemma4_mtp())
        return _run_model_gemma4_mtp(*draft, ids, max_tokens, *timer, performance);
    if (spec.is_dflash())
        return _run_model_dflash_speculative_decoding(*draft, ids, max_tokens, *timer,
                                                      performance, stable_prefix);
    return _run_model_eagle3_speculative_decoding(*draft, ids, max_tokens, *timer, performance);
}

std::optional<std::vector<uint32_t>> LanguageModel::_run_model_ordinary(
    std::span<const uint32_t> input_token_ids, std::optional<ChronoTimer> timer_ttft,
    uint16_t stable_prefix_token_count, GenerationPerformanceResult* performance
) {
    _request_control->require_active_request();
    if (performance) *performance = {};
    auto* durations = performance ? &performance->token_durations : nullptr;

    std::optional<std::vector<uint32_t>> output_token_ids{};

    // If the input is already greater than the cache size, no need to run the model.
    if (input_token_ids.size() > _request_control->GetLimits().max_num_tokens) {
        _notify_cache_full();
        output_token_ids = std::vector<uint32_t>();
    } else {
        _init_state_checkpoint_capture(input_token_ids.size(), stable_prefix_token_count);

        // Create input embeds from input token ids and image embeds.
        auto num_cached_tokens = _set_input_text_embeds(input_token_ids);

        // Prefill.
        auto token_id = _prefill(input_token_ids, num_cached_tokens, timer_ttft, durations,
                                 performance ? &performance->cached_prompt_tokens : nullptr);
        const auto output_token_id_begin = input_token_ids.size();
        if (_request_control->IsCancelled()) {
            return std::nullopt;
        }
        if (input_token_ids.size() == _request_control->GetLimits().max_num_tokens) {
            _notify_cache_full();
            output_token_ids = std::vector<uint32_t>();
        } else if (_request_control->GetLimits().stop_token_ids.contains(token_id)) {
            _notify_stop();
            output_token_ids = std::vector<uint32_t>{token_id};
        } else {
            // Decode.
            _decode(input_token_ids.size(), token_id, durations);
            output_token_ids = std::vector<uint32_t>(
                _active_cache->cached_token_ids.begin() + output_token_id_begin, _active_cache->cached_token_ids.end()
            );
        }
    }

    if (performance) performance->generated_tokens = durations->size();
    return output_token_ids;
}


bool LanguageModel::_is_paired_with(const LanguageModel& draft) const {
    return this != &draft && _workspace->speculative_pair &&
        _workspace->speculative_pair == draft._workspace->speculative_pair;
}

void LanguageModel::attach_draft(LanguageModel& draft_lm) {
    std::lock_guard lock(RuntimeContext::GetInstance().execution_mutex);
    if (!_is_paired_with(draft_lm))
        _commit_pair(draft_lm, _validate_pair(draft_lm));
}

std::vector<uint8_t> LanguageModel::_validate_pair(const LanguageModel& draft_lm) const {
    if (_request_control->active || draft_lm._request_control->active)
        throw std::logic_error("Cannot change the target/draft pair during generation");
    if (!_cfg.lm_cfg.speculative_decoding_cfg || !draft_lm._cfg.lm_cfg.speculative_decoding_cfg)
        throw std::invalid_argument("Both models must contain speculative-decoding configuration");
    const auto& target = *_cfg.lm_cfg.speculative_decoding_cfg;
    const auto& draft = *draft_lm._cfg.lm_cfg.speculative_decoding_cfg;
    if (target.is_draft || !draft.is_draft)
        throw std::invalid_argument("Speculative decoding requires a target paired with a draft");
    if (target.method != draft.method)
        throw std::invalid_argument("Target and draft speculative methods do not match");

    if (target.is_gemma4_mtp()) {
        return _validate_mtp_pair(draft_lm);
    } else {
        if (_cfg.lm_cfg.hidden_size != draft_lm._cfg.lm_cfg.hidden_size ||
            _cfg.lm_cfg.token_cfg.vocab_size != draft_lm._cfg.lm_cfg.token_cfg.vocab_size)
            throw std::invalid_argument("Target and draft hidden or vocabulary sizes do not match");
        if (target.method == "dflash")
            _validate_dflash_pair(draft_lm);
        else if (target.is_eagle3())
            _validate_eagle3_target();
        else
            throw std::invalid_argument("Unsupported speculative-decoding method: " + target.method);
    }
    return {};
}

void LanguageModel::_commit_pair(LanguageModel& draft_lm, std::vector<uint8_t> mtp_layers) {
    auto pair = std::make_shared<LanguageWorkspace::SpeculativePairTag>();
    invalidate_all_prompt_reuse();
    draft_lm.invalidate_all_prompt_reuse();
    _workspace->gemma4_mtp.target_kv_layers = std::move(mtp_layers);
    _workspace->speculative_pair = pair;
    draft_lm._workspace->speculative_pair = std::move(pair);
}

uint32_t LanguageModel::_prefill(
    std::span<const uint32_t> input_token_ids, uint16_t num_cached_tokens,
    std::optional<ChronoTimer> timer_ttft, std::vector<double>* durations,
    uint32_t* cached_prompt_tokens
) {
    _request_control->require_active_request();
    if (UsesPerLayerInputs())
        _workspace->prompt_per_layer_token_ids = _get_per_layer_token_ids(input_token_ids);
    if (!timer_ttft.has_value())
        timer_ttft = ChronoTimer{true};
    const uint16_t num_input_tokens = input_token_ids.size();
    const uint16_t group_size = _cfg.pipeline_cfg.input_token_group_size;
    uint16_t token_idx{};
    uint32_t next_token_id{};
    uint16_t last_group_valid_tokens = 0;
    num_cached_tokens = _prepare_state_checkpoints_for_prefill(num_cached_tokens);

    if (num_input_tokens == num_cached_tokens) {
        if (cached_prompt_tokens) *cached_prompt_tokens = num_cached_tokens;
        // All input tokens are already cached.
        if (num_cached_tokens < _active_cache->cached_token_ids.size())
            next_token_id = _active_cache->cached_token_ids[num_cached_tokens];
        else
            next_token_id = _active_cache->cached_first_generated_token;
    } else if (_use_group_token_models) {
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

        if (cached_prompt_tokens) *cached_prompt_tokens = token_idx;
        while (token_idx < num_input_tokens) {
            if (it != offsets.end()) {
                assert(token_idx >= *it && token_idx < *it + num_tokens);
                token_idx = *it;
                last_group_valid_tokens = std::min(
                    num_input_tokens, static_cast<uint16_t>(token_idx + num_tokens)
                ) - token_idx;
                if (UsesPerLayerInputs()) {
                    _compute_and_upload_per_layer_inputs_prefill(
                        num_tokens, token_idx, num_input_tokens
                    );
                }
                next_token_id = run_model_once(num_tokens, token_idx, num_input_tokens, 0);
                ++it;
                token_idx += num_tokens;
            } else {
                if (UsesPerLayerInputs()) {
                    _compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
                }
                next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
                token_idx += 1;
            }
            if (_request_control->IsCancelled()) {
                if (!_cfg.lm_cfg.is_gemma4_mtp_target()) _notify_interrupt();
                return next_token_id;
            }
        }
        if (
            !_active_cache->cached_states.empty()
            && last_group_valid_tokens > 0
            && last_group_valid_tokens < group_size
        ) {
            _move_state_tail_for_decode(last_group_valid_tokens);
        }
    } else {
        if (cached_prompt_tokens) *cached_prompt_tokens = num_cached_tokens;
        for (token_idx = num_cached_tokens; token_idx < num_input_tokens; ++token_idx) {
            if (UsesPerLayerInputs()) {
                _compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
            }
            next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
            if (_request_control->IsCancelled()) {
                if (!_cfg.lm_cfg.is_gemma4_mtp_target()) _notify_interrupt();
                return next_token_id;
            }
        }
    }
    _active_cache->cached_token_ids.assign(input_token_ids.begin(), input_token_ids.end());
    auto duration = timer_ttft.value().stop();
    if (num_input_tokens < _request_control->GetLimits().max_num_tokens) {
        if (durations) durations->push_back(duration);
        _notify_first_token(next_token_id, duration);
    }
    _active_cache->cached_first_generated_token = next_token_id;
    return next_token_id;
}


void LanguageModel::_decode(uint16_t num_input_tokens, uint32_t token_id,
                            std::vector<double>* durations) {
    _request_control->require_active_request();
    ChronoTimer timer_tps(true);
    uint16_t token_idx;
    for (token_idx = num_input_tokens; token_idx < _request_control->GetLimits().max_num_tokens; ++token_idx ) {
        if (_request_control->IsCancelled()) {
            _notify_interrupt();
            return;
        }
        auto next_token_id = run_model_once(1, token_idx, num_input_tokens, token_id);
        if (_request_control->IsCancelled()) {
            _notify_interrupt();
            return;
        }
        _active_cache->cached_token_ids.emplace_back(token_id);
        token_id = next_token_id;

        auto duration = timer_tps.stop(true);
        if (token_idx + 1 < _request_control->GetLimits().max_num_tokens) {
            _notify_new_token(next_token_id, duration);
            if (durations) durations->push_back(duration);
            if (_request_control->GetLimits().stop_token_ids.contains(token_id)) {
                _notify_stop();
                return;
            }
        }
    }

    // Check if cache is full.
    if (token_idx == _request_control->GetLimits().max_num_tokens) {
        _notify_cache_full();
    }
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
        LayerType layer_type,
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
        "group_future_token_mask", LayerType::FullAttention, 0
    );
    if (_cfg.lm_cfg.attn_cfg.swa_enable) {
        const uint16_t cache_token_idx_begin = _get_cache_token_idx_begin(
            num_tokens, token_idx, LayerType::SlidingAttention
        );
        upload_group_mask(
            "group_sliding_future_token_mask", LayerType::SlidingAttention, cache_token_idx_begin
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
    _request_control->require_active_request();
    auto execution = LayerExecutor::lock_execution();
    if (token_idx == 0 && logits_ptr)
        _prepare_state_checkpoints_for_prefill(0);

    uint16_t next_token_idx;
    if (num_tokens > 1) {
        next_token_idx = std::min(num_input_tokens, uint16_t(token_idx + num_tokens));
    } else {
        next_token_idx = token_idx + 1;
    }
    auto use_input_tokens = token_idx < num_input_tokens;
    // GenerationTrace tests parse this message prefix.
    _logger->info("Processing token no. {}-{}", token_idx, next_token_idx);

    _upload_group_future_token_masks(num_tokens, token_idx);

    const auto input = _select_step_input(num_tokens, token_idx, use_input_tokens, token_id);
    _queue_step_layers(num_tokens, token_idx, next_token_idx, num_input_tokens, token_id, input);
    _finish_step(num_tokens, token_idx, next_token_idx, use_input_tokens);

    if (logits_ptr) {
        assert(num_tokens == 1 && _cfg.pipeline_cfg.return_logits);
        _append_step_logits(*logits_ptr);
        return 0;
    }
    if (num_input_tokens > next_token_idx) return 0;
    return _read_step_token(num_tokens, next_token_idx - token_idx - 1);
}

LanguageModel::StepInput LanguageModel::_select_step_input(
    uint16_t num_tokens, uint16_t token_idx, bool use_input_tokens, uint32_t token_id
) {
    if (!use_input_tokens) return _decode_embedding(token_id);

    auto& values = get_buffer("input_embeds");
    auto* scales = _cfg.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
    if (_assets->OffloadedEmbeddings) _prepare_offloaded_prompt(num_tokens, token_idx);
    const uint32_t row = _assets->OffloadedEmbeddings && _workspace->offload_chunk_staging ? 0 : token_idx;
    return {&values, scales, row, num_tokens};
}

void LanguageModel::_queue_step_layers(
    uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx,
    uint16_t num_input_tokens, uint32_t token_id, const StepInput& input
) {
    const bool use_input_tokens = token_idx < num_input_tokens;
    if (UsesPerLayerInputs()) {
        auto inputs = LayerExecutor::MakePerLayerInputs(*this, input.values,
            input.scales, input.row, input.rows,
            use_input_tokens ? std::nullopt : std::optional<uint32_t>(token_id));
        _workspace->stages.per_layer.at({num_tokens, 0}).add_to_queue(&inputs);
    }

    if (num_tokens > 1 && _has_linear_attention_layers()) {
        const uint16_t valid_tokens = next_token_idx - token_idx;
        std::vector<Eigen::bfloat16> valid_mask(num_tokens, Eigen::bfloat16(0.0f));
        std::fill_n(valid_mask.begin(), valid_tokens, Eigen::bfloat16(1.0f));
        get_buffer("linear_valid_mask").upload(valid_mask.data());
    }

    const bool direct_dflash_capture = CapturesDflashPrefill(num_tokens);
    const auto& spec = _cfg.lm_cfg.speculative_decoding_cfg;
    const bool capture_eagle3 = spec && !spec->is_draft && spec->is_eagle3();
    MlaBuffer* dflash_layer_input = nullptr;
    const auto final_output = num_input_tokens > next_token_idx
        ? LayerExecutor::LayerOutput::CacheOnly : LayerExecutor::LayerOutput::LogitsRow;
    const uint16_t last_row = next_token_idx - token_idx - 1;
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        const bool last_layer = layer_idx + 1 == _cfg.lm_cfg.num_hidden_layers;
        LayerExecutor::Overrides inputs;
        if (layer_idx == 0) {
            inputs.emplace(0, MlaBufferSlice{input.values, {input.row, 0},
                                             {input.rows, _cfg.lm_cfg.hidden_size}});
        } else if (dflash_layer_input) {
            inputs.emplace(0, MlaBufferSlice{dflash_layer_input, {0, 0},
                                             {num_tokens, _cfg.lm_cfg.hidden_size}});
        }

        MlaBuffer* dflash_capture_buffer = direct_dflash_capture && !last_layer
            ? _get_dflash_hidden_buffer(num_tokens, layer_idx) : nullptr;
        LayerExecutor::Overrides outputs;
        if (dflash_capture_buffer) {
            outputs.emplace(0, MlaBufferSlice{dflash_capture_buffer, {0, 0},
                                              {num_tokens, _cfg.lm_cfg.hidden_size}});
        }
        LayerExecutor::queue_layer(*this, num_tokens, token_idx, layer_idx, input.scales,
            input.row, {.input = &inputs, .post_input = &inputs, .output = &outputs},
            last_layer ? final_output : LayerExecutor::LayerOutput::AllRows, last_row);
        dflash_layer_input = dflash_capture_buffer;

        if (capture_eagle3 && !last_layer)
            _capture_eagle3_layer(num_tokens, layer_idx);
    }
}

void LanguageModel::_finish_step(
    uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx, bool use_input_tokens
) {
    // Run all the queued models.
    MlaModelWithBuffer::run_queue();
    for (uint8_t layer_idx = 0; layer_idx < _cfg.lm_cfg.num_hidden_layers; ++layer_idx) {
        if (_cfg.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention) {
            get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).swap_storage(
                get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx))
            );
        }
    }
    // If this run landed exactly on a checkpoint boundary, save the tail.
    const bool save_checkpoint = (
        _workspace->checkpoints.enabled
        && std::binary_search(
            _cache_layout->checkpoint_boundaries.begin(), _cache_layout->checkpoint_boundaries.end(), next_token_idx
        )
    );
    if (save_checkpoint) {
        // A partial prefill group can land exactly on a checkpoint boundary.
        _save_state_checkpoint(
            next_token_idx, num_tokens, next_token_idx - token_idx,
            use_input_tokens
        );
    }
}


void LanguageModel::_finalize() {
    if (!_workspace) return;
    _logger->info("Language model finalize starting ...");
    // Destroy bindings before their cache and workspace buffers and shared resources.
    _workspace.reset();
    _cache_slots.clear();
    _active_cache = nullptr;
    _assets.reset();
    _logger->info("Language model finalize completed");
}


uint16_t LanguageModel::_get_cache_token_idx_begin(
    uint16_t num_tokens, uint16_t token_idx, LayerType layer_type
) const {
    if (layer_type != LayerType::SlidingAttention) {
        return 0;
    }
    // Retain the first query's full window for prefill and verification.
    return std::max(
        0, token_idx + 1 - static_cast<int>(_cfg.lm_cfg.attn_cfg.sliding_window.value())
    );
}


CacheProgramKey LanguageModel::_get_cache_model_key(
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
        layer_type == LayerType::SlidingAttention
        && _cfg.lm_cfg.attn_cfg.sliding_head_dim.has_value()
        && _cfg.lm_cfg.attn_cfg.sliding_head_dim.value() != _cfg.lm_cfg.attn_cfg.head_dim
    );
    // Bucket differences matter only when the sliding window truncates the context.
    const bool sliding_cache_mask_differs = (
        layer_type == LayerType::SlidingAttention
        && !separate_sliding_cache
        && sliding_window < _cfg.pipeline_cfg.max_num_tokens
        && (
            _get_cache_mask_size(LayerType::FullAttention, sliding_window, true)
                != _get_cache_mask_size(LayerType::SlidingAttention, sliding_window, true)
            || _get_cache_mask_size(LayerType::FullAttention, sliding_window, false)
                != _get_cache_mask_size(LayerType::SlidingAttention, sliding_window, false)
        )
    );
    const bool use_sliding_cache = (
        separate_sliding_cache
        || (layer_type == LayerType::SlidingAttention
            && (!is_single_model || _cfg.lm_cfg.is_spec_decode())
            && token_idx + num_tokens > sliding_window)
        || (is_single_model && sliding_cache_mask_differs
            && eff_num_cached_tokens >= sliding_window)
    );
    const LayerType cache_layer_type = (
        use_sliding_cache ? LayerType::SlidingAttention : LayerType::FullAttention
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

    return {num_tokens, use_sliding_cache, aligned_eff_token_idx};
}


void LanguageModel::invalidate_prompt_reuse() {
    _active_cache->invalidate_reuse();
    _workspace->reset_speculative_scratch();
}

void LanguageModel::set_image_identity(std::string identity) {
    if (_active_cache->image_identity != identity) {
        invalidate_prompt_reuse();
        _active_cache->image_identity = std::move(identity);
    }
}

uint32_t LanguageModel::_calc_next_token_id(MlaBuffer* buf_ptr) {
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
        const auto [local_value, local_offset] = ArgmaxBf16(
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
    // GenerationTrace tests cancel when the first token is ready.
    _logger->info("Time to the first token: {:d} in {:.5f}s", token_id, duration);
    _request_control->Streamer.push(DecodeCallbackType::Ttft, token_id, duration);
}


void LanguageModel::_notify_new_token(
    uint32_t token_id, double duration, bool from_draft
) {
    _logger->info("Got token: {:d} in {:.5f}s", token_id, duration);
    _request_control->Streamer.push(DecodeCallbackType::Tps, token_id, duration, from_draft);
}


void LanguageModel::_notify_cache_full() const {
    if (_request_control->active) _request_control->active->length_limit_reached = true;
    _logger->info("Cache full");
    _request_control->Streamer.push(DecodeCallbackType::CACHE_FULL, 0, 0);
}


void LanguageModel::_notify_stop() const {
    _logger->info("Got stop token");
    _request_control->Streamer.push(DecodeCallbackType::Stop, 0, 0);
}


void LanguageModel::_notify_interrupt() const {
    _logger->info("Interrupted by user");
    _request_control->Streamer.push(DecodeCallbackType::Stop, 0, 0);
}


}
}
