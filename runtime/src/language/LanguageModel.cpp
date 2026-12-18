#include "language/EmbeddingOffload.hpp"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <Eigen/Dense>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "Utils.hpp"
#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"
#include "language/RequestScope.hpp"
#include "language/VisualGridMerge.hpp"
#include "language/speculative/EagleHelpers.hpp"


namespace simaai::llima
{

    LanguageModel::~LanguageModel()
    {
        finalize();
    }

    void LanguageModel::stop_model()
    {
        request_control_->interrupts.fetch_add(1, std::memory_order_relaxed);
    }

    const std::set<uint32_t>& LanguageModel::get_stop_token_ids() const
    {
        return request_control_->get_limits().stop_token_ids;
    }

    void LanguageModel::set_kv_cache_len(uint16_t len)
    {
        active_cache_->kv_cache_len = len;
    }


    LanguageModel::LanguageModel(const std::filesystem::path& model_path,
                                 std::set<uint32_t> stop_token_ids,
                                 std::optional<uint32_t> image_token_id,
                                 std::optional<uint32_t> pad_token_id,
                                 TextStreamer& text_streamer,
                                 std::shared_ptr<FileProvider> file_provider,
                                 size_t max_cache_slots,
                                 std::optional<uint32_t> audio_token_id) :
        assets_(LanguageAssets::acquire(model_path, std::move(file_provider))), cfg_(assets_->cfg),
        elf_dir_(assets_->package->elf_dir), devkit_dir_(assets_->package->devkit_dir), files_(assets_->package->files),
        logger_(assets_->package->logger), cache_layout_(std::make_unique<CacheLayout>()), cache_slots_(1),

        cache_ids_(cfg_.lm_cfg.is_speculative_draft() ? std::nullopt :
                                                        std::optional<CacheSlots>(std::in_place, max_cache_slots)),
        workspace_(std::make_unique<LanguageWorkspace>()),
        request_control_(std::make_unique<RequestControl>(std::move(stop_token_ids),
                                                          cfg_.pipeline_cfg.max_num_tokens,
                                                          text_streamer)),
        image_token_id_(image_token_id), pad_token_id_(pad_token_id), audio_token_id_(audio_token_id)
    {
        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        if (cfg_.pipeline_cfg.max_num_tokens == 0 || cfg_.pipeline_cfg.max_num_tokens % MaxNumTokensAlignment)
        {
            throw std::runtime_error("max_num_tokens must be a positive multiple of 1024");
        }
        if (cfg_.lm_cfg.is_spec_decode() && cfg_.lm_cfg.speculative_decoding_cfg.value().is_eagle3()
            && cfg_.lm_cfg.attn_cfg.swa_enable)
        {
            throw std::runtime_error("EAGLE3 speculative decoding does not support sliding-window attention");
        }

        use_group_token_models_ =
            (cfg_.pipeline_cfg.input_token_group_offsets.has_value()
             && !cfg_.pipeline_cfg.input_token_group_offsets.value().empty()
             // Gemma4 MTP assistants only execute their speculative-width path. Their
             // serialized pipeline config retains target group offsets, but the compiler
             // intentionally does not emit grouped assistant pre/cache/post models.
             && !cfg_.lm_cfg.is_gemma4_mtp_draft()
             && !(cfg_.lm_cfg.is_streamed_moe() && get_env_flag("SIMA_LLIMA_TOKEN_PREFILL_ONLY")));
        // The compiler emits logits for all drafts and MTP targets, regardless of return_logits.
        lm_head_returns_logits_ = cfg_.lm_cfg.lm_head_num_splits != 1 || cfg_.pipeline_cfg.return_logits
                                  || cfg_.lm_cfg.is_speculative_draft() || cfg_.lm_cfg.is_gemma4_mtp_target();

        if (cfg_.lm_cfg.is_streamed_moe())
        {
            const auto& moe = *cfg_.lm_cfg.moe_cfg;
            if (!moe.num_experts_per_tok || moe.num_experts_per_tok > moe.num_experts || cfg_.lm_cfg.is_spec_decode()
                || cfg_.lm_cfg.layer_types.empty() || cfg_.lm_cfg.layer_types.back() != LayerType::FullAttention)
            {
                throw std::invalid_argument(
                    "Streamed MoE requires valid top-k, ordinary decoding and a final attention layer");
            }
        }
        initialize();
        workspace_->publish_buffer_bytes();
    }


    void LanguageModel::initialize()
    {
        const auto init_start = std::chrono::steady_clock::now();
        logger_->info("Language model initialize starting ...");
        assets_->prepare_embeddings();
        define_buffers();
        init_cache_layout();
        cache_slots_.front() = std::make_unique<SequenceCache>(*cache_layout_);
        active_cache_        = cache_slots_.front().get();
        init_attention_bindings();
        for (auto* buffers : { &assets_->buffers, &workspace_->buffers })
        {
            for (auto& [name, buffer] : *buffers) { buffer.try_allocate(); }
        }

        // Define and load the models in parallel.
        define_models();
        MlaModelWithBuffer::load_all_models(elf_dir_ / cfg_.language_model_name, files_.get());

        // Resolve the MoE host round-trip handles once (buffers allocated above).
        if (cfg_.lm_cfg.is_streamed_moe()) { init_expert_streaming(); }
        else if (cfg_.lm_cfg.is_moe()) { init_moe_host_cache(); }

        assets_->load();

        upload_rope_tables(assets_->global_freq_host,
                           cfg_.lm_cfg.attn_cfg.swa_enable ? &assets_->local_freq_host : nullptr);

        // Upload the future token mask.
        const uint16_t max_future_token_mask_size = get_max_future_token_mask_size();
        if (max_future_token_mask_size > 1)
        {
            std::vector<Eigen::bfloat16> future_token_mask(max_future_token_mask_size - 1,
                                                           std::numeric_limits<Eigen::bfloat16>::lowest());
            MlaBuffer& future_token_mask_buf = get_buffer("future_token_mask");
            future_token_mask_buf.clear();
            // The pointwise Gemma4 MTP draft has exactly one max_num_tokens-wide
            // mask row, with no legacy tail space. Its runtime mask is populated
            // immediately before every draft execution.
            if (!cfg_.lm_cfg.is_gemma4_mtp_draft())
            {
                future_token_mask_buf.upload_raw(future_token_mask.data(), cfg_.pipeline_cfg.max_num_tokens * 2,
                                                 future_token_mask.size() * 2);
            }
        }
        logger_->info("Language model initialize completed in {:.3f}s",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - init_start).count());
    }

    bool LanguageModel::has_linear_attention_layers() const
    {
        return std::find(cfg_.lm_cfg.layer_types.begin(), cfg_.lm_cfg.layer_types.end(), LayerType::LinearAttention)
               != cfg_.lm_cfg.layer_types.end();
    }


    const LinearAttentionConfig& LanguageModel::get_linear_attn_cfg() const
    {
        if (!cfg_.lm_cfg.linear_attn_cfg.has_value())
        {
            throw std::runtime_error("linear_attention layers require linear_attn_cfg");
        }
        const auto& linear_cfg = cfg_.lm_cfg.linear_attn_cfg.value();
        if (linear_cfg.conv_kernel_dim <= 1)
        {
            throw std::runtime_error("linear_attn_cfg.conv_kernel_dim must be greater than 1");
        }
        return linear_cfg;
    }


    std::optional<std::vector<uint32_t>> LanguageModel::run_model(std::span<const uint32_t> input_token_ids,
                                                                  const TokenRunOptions& options,
                                                                  LanguageModel* draft)
    {
        if (options.stop.stop_requested())
        {
            if (options.performance) { *options.performance = {}; }
            return std::nullopt;
        }
        RequestScope request(*this, draft, {}, options.stop);
        request.start();
        create_input_buffers(input_token_ids);
        auto output =
            generate_tokens(request, input_token_ids, options.max_total_tokens, std::nullopt, options.performance, 0);
        request.finish(options.performance);
        return request.is_cancelled() ? std::nullopt : output;
    }

    std::optional<std::vector<uint32_t>> LanguageModel::generate_tokens(RequestScope& request,
                                                                        std::span<const uint32_t> ids,
                                                                        std::optional<uint16_t> limit,
                                                                        std::optional<ChronoTimer> timer,
                                                                        GenerationPerformanceResult* performance,
                                                                        uint16_t stable_prefix)
    {
        if (request.is_cancelled())
        {
            if (performance) { *performance = {}; }
            return std::nullopt;
        }
        auto& state      = request_control_->require_active_request();
        auto& max_tokens = state.limits.max_num_tokens;
        if (limit) { max_tokens = std::min(*limit, cfg_.pipeline_cfg.max_num_tokens); }
        auto* draft = request.get_draft();
        std::vector<uint32_t> pooled;
        if (image_token_id_ && std::getenv("COUPANG_VISUAL_GRID")
            && std::find(ids.begin(), ids.end(), *image_token_id_) != ids.end())
        {
            if (const auto side = visual_grid_side(cfg_))
            {
                if (!workspace_->image_layouts.empty())
                {
                    throw std::invalid_argument("Unset COUPANG_VISUAL_GRID before using image token merging");
                }
                if (draft) { throw std::invalid_argument("Spatial pooling requires ordinary generation"); }
                if (max_tokens < ids.size()) { throw std::invalid_argument("Visual prompt exceeds original context"); }
                pooled.assign(ids.begin(), ids.end());
                merge_visual_grid(pooled, *image_token_id_, &get_buffer("input_embeds"), side);
                if (limit) { max_tokens -= ids.size() - pooled.size(); }
                workspace_->pooled_grid_side = side;
                ids                          = pooled;
                stable_prefix                = 0;
                request.invalidate_prompt_reuse();
            }
        }
        if (!draft) { return run_model_ordinary(ids, timer, stable_prefix, performance); }
        draft->request_control_->require_active_request();
        if (performance)
        {
            *performance                       = {};
            performance->accepted_draft_tokens = 0;
        }
        if (!timer) { timer.emplace(true); }
        const auto& spec = *cfg_.lm_cfg.speculative_decoding_cfg;
        if (spec.is_gemma4_mtp()) { return run_model_gemma4_mtp(*draft, ids, max_tokens, *timer, performance); }
        if (spec.is_dflash())
        {
            return run_model_dflash_speculative_decoding(*draft, ids, max_tokens, *timer, performance, stable_prefix);
        }
        return run_model_eagle3_speculative_decoding(*draft, ids, max_tokens, *timer, performance);
    }

    std::optional<std::vector<uint32_t>> LanguageModel::run_model_ordinary(std::span<const uint32_t> input_token_ids,
                                                                           std::optional<ChronoTimer> timer_ttft,
                                                                           uint16_t stable_prefix_token_count,
                                                                           GenerationPerformanceResult* performance)
    {
        request_control_->require_active_request();
        if (performance) { *performance = {}; }
        auto* durations = performance ? &performance->token_durations : nullptr;

        std::optional<std::vector<uint32_t>> output_token_ids {};

        // If the input is already greater than the cache size, no need to run the model.
        if (input_token_ids.size() > request_control_->get_limits().max_num_tokens)
        {
            notify_cache_full();
            output_token_ids = std::vector<uint32_t>();
        }
        else
        {
            init_state_checkpoint_capture(input_token_ids.size(), stable_prefix_token_count);

            // Create input embeds from input token ids and image embeds.
            auto num_cached_tokens = set_input_text_embeds(input_token_ids);

            // Prefill.
            auto token_id                    = prefill(input_token_ids, num_cached_tokens, timer_ttft, durations,
                                    performance ? &performance->cached_prompt_tokens : nullptr);
            const auto output_token_id_begin = input_token_ids.size();
            if (request_control_->is_cancelled()) { return std::nullopt; }
            if (input_token_ids.size() == request_control_->get_limits().max_num_tokens)
            {
                notify_cache_full();
                output_token_ids = std::vector<uint32_t>();
            }
            else if (request_control_->get_limits().stop_token_ids.contains(token_id))
            {
                notify_stop();
                output_token_ids = std::vector<uint32_t> { token_id };
            }
            else
            {
                // Decode.
                const auto started = std::chrono::steady_clock::now();
                const auto tail    = decode(input_token_ids.size(), token_id, durations);
                if (expert_stats_)
                {
                    report_moe_stats(1,
                                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                                     active_cache_->cached_token_ids.size() - output_token_id_begin);
                }
                output_token_ids =
                    std::vector<uint32_t>(active_cache_->cached_token_ids.begin() + output_token_id_begin,
                                          active_cache_->cached_token_ids.end());
                if (tail) { output_token_ids->push_back(*tail); }
            }
        }

        if (performance) { performance->generated_tokens = durations->size(); }
        return output_token_ids;
    }


    bool LanguageModel::is_paired_with(const LanguageModel& draft) const
    {
        return this != &draft && workspace_->speculative_pair
               && workspace_->speculative_pair == draft.workspace_->speculative_pair;
    }

    void LanguageModel::attach_draft(LanguageModel& draft_lm)
    {
        std::lock_guard lock(RuntimeContext::get_instance().execution_mutex);
        if (!is_paired_with(draft_lm)) { commit_pair(draft_lm, validate_pair(draft_lm)); }
    }

    std::vector<uint8_t> LanguageModel::validate_pair(const LanguageModel& draft_lm) const
    {
        if (request_control_->active || draft_lm.request_control_->active)
        {
            throw std::logic_error("Cannot change the target/draft pair during generation");
        }
        if (!cfg_.lm_cfg.speculative_decoding_cfg || !draft_lm.cfg_.lm_cfg.speculative_decoding_cfg)
        {
            throw std::invalid_argument("Both models must contain speculative-decoding configuration");
        }
        const auto& target = *cfg_.lm_cfg.speculative_decoding_cfg;
        const auto& draft  = *draft_lm.cfg_.lm_cfg.speculative_decoding_cfg;
        if (target.is_draft || !draft.is_draft)
        {
            throw std::invalid_argument("Speculative decoding requires a target paired with a draft");
        }
        if (target.method != draft.method)
        {
            throw std::invalid_argument("Target and draft speculative methods do not match");
        }

        if (target.is_gemma4_mtp()) { return validate_mtp_pair(draft_lm); }
        else
        {
            if (cfg_.lm_cfg.hidden_size != draft_lm.cfg_.lm_cfg.hidden_size
                || cfg_.lm_cfg.token_cfg.vocab_size != draft_lm.cfg_.lm_cfg.token_cfg.vocab_size)
            {
                throw std::invalid_argument("Target and draft hidden or vocabulary sizes do not match");
            }
            if (target.method == "dflash") { validate_dflash_pair(draft_lm); }
            else if (target.is_eagle3()) { validate_eagle3_target(); }
            else { throw std::invalid_argument("Unsupported speculative-decoding method: " + target.method); }
        }
        return {};
    }

    void LanguageModel::commit_pair(LanguageModel& draft_lm, std::vector<uint8_t> mtp_layers)
    {
        auto pair = std::make_shared<LanguageWorkspace::SpeculativePairTag>();
        invalidate_all_prompt_reuse();
        draft_lm.invalidate_all_prompt_reuse();
        workspace_->gemma4_mtp.target_kv_layers = std::move(mtp_layers);
        workspace_->speculative_pair            = pair;
        draft_lm.workspace_->speculative_pair   = std::move(pair);
    }

    uint32_t LanguageModel::prefill(std::span<const uint32_t> input_token_ids,
                                    uint16_t num_cached_tokens,
                                    std::optional<ChronoTimer> timer_ttft,
                                    std::vector<double>* durations,
                                    uint32_t* cached_prompt_tokens)
    {
        request_control_->require_active_request();
        if (uses_per_layer_inputs())
        {
            workspace_->prompt_per_layer_token_ids = get_per_layer_token_ids(input_token_ids);
        }
        if (!timer_ttft.has_value()) { timer_ttft = ChronoTimer { true }; }
        const uint16_t num_input_tokens = input_token_ids.size();
        const uint16_t group_size       = cfg_.pipeline_cfg.input_token_group_size;
        uint16_t token_idx {};
        uint32_t next_token_id {};
        uint16_t last_group_valid_tokens = 0;
        num_cached_tokens                = prepare_state_checkpoints_for_prefill(num_cached_tokens);
        const auto prefill_start         = std::chrono::steady_clock::now();
        moe_phase_                       = 0;
        moe_stats_[0].reset();

        if (num_input_tokens == num_cached_tokens)
        {
            if (cached_prompt_tokens) { *cached_prompt_tokens = num_cached_tokens; }
            // All input tokens are already cached.
            if (num_cached_tokens < active_cache_->cached_token_ids.size())
            {
                next_token_id = active_cache_->cached_token_ids[num_cached_tokens];
            }
            else { next_token_id = active_cache_->cached_first_generated_token; }
        }
        else if (use_group_token_models_ && !use_token_prefill(num_input_tokens - num_cached_tokens))
        {
            const auto& offsets    = cfg_.pipeline_cfg.input_token_group_offsets.value();
            const auto& num_tokens = cfg_.pipeline_cfg.input_token_group_size;
            auto it                = offsets.end();
            while (it != offsets.begin())
            {
                --it;
                token_idx = *it;
                if (*it > num_cached_tokens) { continue; }
                if (token_idx <= num_cached_tokens && token_idx + num_tokens > num_cached_tokens) { break; }
                // Number of cached tokens are greater than the supported group offsets.
                token_idx = num_cached_tokens;
                it        = offsets.end();
                break;
            }

            if (cached_prompt_tokens) { *cached_prompt_tokens = token_idx; }
            while (token_idx < num_input_tokens)
            {
                if (it != offsets.end())
                {
                    assert(token_idx >= *it && token_idx < *it + num_tokens);
                    token_idx = *it;
                    last_group_valid_tokens =
                        std::min(num_input_tokens, static_cast<uint16_t>(token_idx + num_tokens)) - token_idx;
                    if (uses_per_layer_inputs())
                    {
                        compute_and_upload_per_layer_inputs_prefill(num_tokens, token_idx, num_input_tokens);
                    }
                    next_token_id = run_model_once(num_tokens, token_idx, num_input_tokens, 0);
                    ++it;
                    token_idx += num_tokens;
                }
                else
                {
                    if (uses_per_layer_inputs())
                    {
                        compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
                    }
                    next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
                    token_idx += 1;
                }
                if (request_control_->is_cancelled())
                {
                    if (!cfg_.lm_cfg.is_gemma4_mtp_target()) { notify_interrupt(); }
                    return next_token_id;
                }
            }
            if (!active_cache_->cached_states.empty() && last_group_valid_tokens > 0
                && last_group_valid_tokens < group_size)
            {
                move_state_tail_for_decode(last_group_valid_tokens);
            }
        }
        else
        {
            if (cached_prompt_tokens) { *cached_prompt_tokens = num_cached_tokens; }
            for (token_idx = num_cached_tokens; token_idx < num_input_tokens; ++token_idx)
            {
                if (uses_per_layer_inputs())
                {
                    compute_and_upload_per_layer_inputs_prefill(1, token_idx, num_input_tokens);
                }
                next_token_id = run_model_once(1, token_idx, num_input_tokens, 0);
                if (request_control_->is_cancelled())
                {
                    if (!cfg_.lm_cfg.is_gemma4_mtp_target()) { notify_interrupt(); }
                    return next_token_id;
                }
            }
        }
        active_cache_->cached_token_ids.assign(input_token_ids.begin(), input_token_ids.end());
        if (expert_stats_ && cfg_.lm_cfg.is_streamed_moe())
        {
            report_moe_stats(0, std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count(),
                             num_input_tokens - num_cached_tokens);
        }
        moe_phase_ = 1;
        moe_stats_[1].reset();
        auto duration = timer_ttft.value().stop();
        if (num_input_tokens < request_control_->get_limits().max_num_tokens)
        {
            if (durations) { durations->push_back(duration); }
            notify_first_token(next_token_id, duration);
        }
        active_cache_->cached_first_generated_token = next_token_id;
        return next_token_id;
    }


    std::optional<uint32_t>
    LanguageModel::decode(uint16_t num_input_tokens, uint32_t token_id, std::vector<double>* durations)
    {
        request_control_->require_active_request();
        ChronoTimer timer_tps(true);
        const bool skip_unused = cfg_.lm_cfg.is_streamed_moe() && get_env_flag("SIMA_LLIMA_SKIP_UNUSED_LAST_DECODE");
        uint16_t token_idx;
        for (token_idx = num_input_tokens; token_idx < request_control_->get_limits().max_num_tokens; ++token_idx)
        {
            if (request_control_->is_cancelled())
            {
                notify_interrupt();
                return std::nullopt;
            }
            // Only tokens actually passed through the model belong in the KV cache.
            if (skip_unused && token_idx + 1 == request_control_->get_limits().max_num_tokens)
            {
                notify_cache_full();
                return token_id;
            }
            auto next_token_id = run_model_once(1, token_idx, num_input_tokens, token_id);
            if (request_control_->is_cancelled())
            {
                notify_interrupt();
                return std::nullopt;
            }
            active_cache_->cached_token_ids.emplace_back(token_id);
            token_id = next_token_id;

            auto duration = timer_tps.stop(true);
            if (token_idx + 1 < request_control_->get_limits().max_num_tokens)
            {
                notify_new_token(next_token_id, duration);
                if (durations) { durations->push_back(duration); }
                if (request_control_->get_limits().stop_token_ids.contains(token_id))
                {
                    notify_stop();
                    return std::nullopt;
                }
            }
        }

        // Check if cache is full.
        if (token_idx == request_control_->get_limits().max_num_tokens) { notify_cache_full(); }
        return std::nullopt;
    }


    void LanguageModel::upload_group_future_token_masks(uint16_t num_tokens, uint16_t token_idx)
    {
        if (num_tokens != cfg_.pipeline_cfg.input_token_group_size || num_tokens == cfg_.lm_cfg.get_single_num_tokens())
        {
            return;
        }

        auto upload_group_mask = [&](const std::string& name, LayerType layer_type, uint16_t cache_token_idx_begin) {
            const uint16_t effective_context = token_idx + num_tokens - cache_token_idx_begin;
            const uint16_t mask_size         = get_cache_mask_size(layer_type, effective_context, true);
            if (mask_size <= num_tokens) { return; }
            const uint16_t effective_token_idx = token_idx - cache_token_idx_begin;
            const uint16_t aligned_context =
                std::min<uint16_t>(round_up_to(effective_context, mask_size), cfg_.pipeline_cfg.max_num_tokens);
            std::vector<Eigen::bfloat16> mask(num_tokens * aligned_context,
                                              std::numeric_limits<Eigen::bfloat16>::lowest());
            for (uint16_t row = 0; row < num_tokens; ++row)
            {
                std::fill_n(mask.begin() + row * aligned_context, effective_token_idx + row + 1,
                            Eigen::bfloat16 { 0.0f });
            }
            get_buffer(name).upload_raw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
        };

        upload_group_mask("group_future_token_mask", LayerType::FullAttention, 0);
        if (cfg_.lm_cfg.attn_cfg.swa_enable)
        {
            const uint16_t cache_token_idx_begin =
                get_cache_token_idx_begin(num_tokens, token_idx, LayerType::SlidingAttention);
            upload_group_mask("group_sliding_future_token_mask", LayerType::SlidingAttention, cache_token_idx_begin);
        }
    }


    uint32_t LanguageModel::run_model_once(uint16_t num_tokens,
                                           uint16_t token_idx,
                                           uint16_t num_input_tokens,
                                           uint32_t token_id,
                                           std::vector<Eigen::bfloat16>* logits_ptr)
    {
        request_control_->require_active_request();
        auto execution = LayerExecutor::lock_execution();
        if (token_idx == 0 && logits_ptr) { prepare_state_checkpoints_for_prefill(0); }

        uint16_t next_token_idx;
        if (num_tokens > 1)
        {
            next_token_idx = std::min(num_input_tokens, static_cast<uint16_t>(token_idx + num_tokens));
        }
        else { next_token_idx = token_idx + 1; }
        auto use_input_tokens = token_idx < num_input_tokens;
        // GenerationTrace tests parse this message prefix.
        logger_->info("Processing token no. {}-{}", token_idx, next_token_idx);

        upload_group_future_token_masks(num_tokens, token_idx);
        // A compacted image can end inside a group. Never route its padding through experts.
        moe_valid_rows_ = num_tokens > 1 ? next_token_idx - token_idx : 1;

        const auto input = select_step_input(num_tokens, token_idx, use_input_tokens, token_id);
        queue_step_layers(num_tokens, token_idx, next_token_idx, num_input_tokens, token_id, input);
        finish_step(num_tokens, token_idx, next_token_idx, use_input_tokens);

        if (logits_ptr)
        {
            assert(num_tokens == 1 && cfg_.pipeline_cfg.return_logits);
            append_step_logits(*logits_ptr);
            return 0;
        }
        if (num_input_tokens > next_token_idx) { return 0; }
        return read_step_token(num_tokens, next_token_idx - token_idx - 1);
    }

    LanguageModel::StepInput
    LanguageModel::select_step_input(uint16_t num_tokens, uint16_t token_idx, bool use_input_tokens, uint32_t token_id)
    {
        if (!use_input_tokens) { return decode_embedding(token_id); }

        auto& values = get_buffer("input_embeds");
        auto* scales = cfg_.pipeline_cfg.quantize_embeddings ? &get_buffer("input_embedding_scales") : nullptr;
        if (assets_->offloaded_embeddings) { prepare_offloaded_prompt(num_tokens, token_idx); }
        const uint32_t row = assets_->offloaded_embeddings && workspace_->offload_chunk_staging ? 0 : token_idx;
        return { &values, scales, row, num_tokens };
    }

    void LanguageModel::queue_step_layers(uint16_t num_tokens,
                                          uint16_t token_idx,
                                          uint16_t next_token_idx,
                                          uint16_t num_input_tokens,
                                          uint32_t token_id,
                                          const StepInput& input)
    {
        const bool use_input_tokens = token_idx < num_input_tokens;
        if (uses_per_layer_inputs())
        {
            auto inputs = LayerExecutor::make_per_layer_inputs(*this, input.values, input.scales, input.row, input.rows,
                                                               use_input_tokens ? std::nullopt :
                                                                                  std::optional<uint32_t>(token_id));
            workspace_->stages.per_layer.at({ num_tokens, 0 }).add_to_queue(&inputs);
        }

        if (num_tokens > 1 && has_linear_attention_layers())
        {
            const uint16_t valid_tokens = next_token_idx - token_idx;
            std::vector<Eigen::bfloat16> valid_mask(num_tokens, Eigen::bfloat16(0.0f));
            std::fill_n(valid_mask.begin(), valid_tokens, Eigen::bfloat16(1.0f));
            get_buffer("linear_valid_mask").upload(valid_mask.data());
        }

        const bool direct_dflash_capture = captures_dflash_prefill(num_tokens);
        const bool capture_eagle3        = cfg_.lm_cfg.is_eagle3_target();
        MlaBuffer* dflash_layer_input    = nullptr;
        const auto final_output          = num_input_tokens > next_token_idx ? LayerExecutor::LayerOutput::CacheOnly :
                                                                               LayerExecutor::LayerOutput::LogitsRow;
        const uint16_t last_row          = next_token_idx - token_idx - 1;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const bool last_layer = layer_idx + 1 == cfg_.lm_cfg.num_hidden_layers;
            LayerExecutor::Overrides inputs;
            if (layer_idx == 0)
            {
                inputs.emplace(
                    0, MlaBufferSlice { input.values, { input.row, 0 }, { input.rows, cfg_.lm_cfg.hidden_size } });
            }
            else if (dflash_layer_input)
            {
                inputs.emplace(
                    0, MlaBufferSlice { dflash_layer_input, { 0, 0 }, { num_tokens, cfg_.lm_cfg.hidden_size } });
            }

            MlaBuffer* dflash_capture_buffer =
                direct_dflash_capture && !last_layer ? get_dflash_hidden_buffer(num_tokens, layer_idx) : nullptr;
            LayerExecutor::Overrides outputs;
            if (dflash_capture_buffer)
            {
                outputs.emplace(
                    0, MlaBufferSlice { dflash_capture_buffer, { 0, 0 }, { num_tokens, cfg_.lm_cfg.hidden_size } });
            }
            LayerExecutor::queue_layer(*this, num_tokens, token_idx, layer_idx, input.scales, input.row,
                                       { .input = &inputs, .post_input = &inputs, .output = &outputs },
                                       last_layer ? final_output : LayerExecutor::LayerOutput::AllRows, last_row);
            dflash_layer_input = dflash_capture_buffer;

            if (capture_eagle3 && !last_layer) { capture_eagle3_layer(num_tokens, layer_idx); }
        }
    }

    void
    LanguageModel::finish_step(uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx, bool use_input_tokens)
    {
        // Run all the queued models.
        MlaModelWithBuffer::run_queue();
        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            if (cfg_.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
            {
                get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx))
                    .swap_storage(get_buffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)));
            }
        }
        // If this run landed exactly on a checkpoint boundary, save the tail.
        const bool save_checkpoint =
            (workspace_->checkpoints.enabled
             && std::binary_search(cache_layout_->checkpoint_boundaries.begin(),
                                   cache_layout_->checkpoint_boundaries.end(), next_token_idx));
        if (save_checkpoint)
        {
            // A partial prefill group can land exactly on a checkpoint boundary.
            save_state_checkpoint(next_token_idx, num_tokens, next_token_idx - token_idx, use_input_tokens);
        }
    }


    void LanguageModel::finalize()
    {
        if (!workspace_) { return; }
        logger_->info("Language model finalize starting ...");
        // Destroy bindings before their cache and workspace buffers and shared resources.
        prediction_worker_.reset();
        expert_widths_.clear();
        final_head_model_map_.clear();
        workspace_.reset();
        cache_slots_.clear();
        active_cache_ = nullptr;
        assets_.reset();
        logger_->info("Language model finalize completed");
    }


    uint16_t
    LanguageModel::get_cache_token_idx_begin(uint16_t num_tokens, uint16_t token_idx, LayerType layer_type) const
    {
        if (layer_type != LayerType::SlidingAttention) { return 0; }
        // Retain the first query's full window for prefill and verification.
        return std::max(0, token_idx + 1 - static_cast<int>(cfg_.lm_cfg.attn_cfg.sliding_window.value()));
    }


    CacheProgramKey LanguageModel::get_cache_model_key(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx) const
    {
        const auto& layer_type               = cfg_.lm_cfg.layer_types[layer_idx];
        const uint16_t cache_token_idx_begin = get_cache_token_idx_begin(num_tokens, token_idx, layer_type);

        const uint16_t eff_token_idx         = token_idx - cache_token_idx_begin;
        const uint16_t eff_num_cached_tokens = token_idx + num_tokens - cache_token_idx_begin;
        const uint16_t single_num_tokens     = cfg_.lm_cfg.get_single_num_tokens();
        const bool is_single_model           = num_tokens == single_num_tokens;
        const uint16_t sliding_window        = cfg_.lm_cfg.attn_cfg.sliding_window.value_or(0);
        const bool separate_sliding_cache =
            (layer_type == LayerType::SlidingAttention && cfg_.lm_cfg.attn_cfg.sliding_head_dim.has_value()
             && cfg_.lm_cfg.attn_cfg.sliding_head_dim.value() != cfg_.lm_cfg.attn_cfg.head_dim);
        // Bucket differences matter only when the sliding window truncates the context.
        const bool sliding_cache_mask_differs =
            (layer_type == LayerType::SlidingAttention && !separate_sliding_cache
             && sliding_window < cfg_.pipeline_cfg.max_num_tokens
             && (get_cache_mask_size(LayerType::FullAttention, sliding_window, true)
                     != get_cache_mask_size(LayerType::SlidingAttention, sliding_window, true)
                 || get_cache_mask_size(LayerType::FullAttention, sliding_window, false)
                        != get_cache_mask_size(LayerType::SlidingAttention, sliding_window, false)));
        const bool use_sliding_cache =
            (separate_sliding_cache
             || (layer_type == LayerType::SlidingAttention && (!is_single_model || cfg_.lm_cfg.is_spec_decode())
                 && token_idx + num_tokens > sliding_window)
             || (is_single_model && sliding_cache_mask_differs && eff_num_cached_tokens >= sliding_window));
        const LayerType cache_layer_type = (use_sliding_cache ? LayerType::SlidingAttention : LayerType::FullAttention);
        const uint16_t cache_mask_size = get_cache_mask_size(cache_layer_type, eff_num_cached_tokens, !is_single_model);
        const bool use_single_future_token_mask = is_single_model && cache_mask_size > 1;
        const bool use_group_future_token_mask  = (!is_single_model && cache_mask_size > num_tokens);

        uint16_t aligned_eff_token_idx;
        if (use_single_future_token_mask)
        {
            aligned_eff_token_idx =
                std::min(round_up_to(eff_num_cached_tokens, cache_mask_size) - 1, cfg_.pipeline_cfg.max_num_tokens - 1);
        }
        else if (use_group_future_token_mask)
        {
            const uint16_t aligned_eff_num_cached_tokens = std::min<uint16_t>(
                round_up_to(eff_num_cached_tokens, cache_mask_size), cfg_.pipeline_cfg.max_num_tokens);
            aligned_eff_token_idx = aligned_eff_num_cached_tokens - num_tokens;
        }
        else { aligned_eff_token_idx = eff_token_idx; }
        if (use_sliding_cache && is_single_model && cfg_.lm_cfg.is_spec_decode())
        {
            aligned_eff_token_idx = std::min<uint16_t>(aligned_eff_token_idx, sliding_window + num_tokens - 2);
        }

        return { num_tokens, use_sliding_cache, aligned_eff_token_idx };
    }


    void LanguageModel::invalidate_prompt_reuse()
    {
        active_cache_->invalidate_reuse();
        workspace_->reset_speculative_scratch();
    }

    uint32_t LanguageModel::calc_next_token_id(MlaBuffer* buf_ptr)
    {
        const auto* values        = reinterpret_cast<const Eigen::bfloat16*>(buf_ptr->get_virtual_addr());
        const uint32_t vocab_size = cfg_.lm_cfg.token_cfg.vocab_size;
        float best_value          = static_cast<float>(values[0]);
        uint32_t best_index       = 0;
#pragma omp parallel for num_threads(4)
        for (uint32_t part = 0; part < 4; ++part)
        {
            const uint32_t begin                   = static_cast<uint64_t>(vocab_size) * part / 4;
            const uint32_t end                     = static_cast<uint64_t>(vocab_size) * (part + 1) / 4;
            const auto [local_value, local_offset] = argmax_bf16(values + begin, end - begin);
            const uint32_t local_index             = begin + local_offset;
#pragma omp critical
            {
                if (local_value > best_value || (local_value == best_value && local_index < best_index))
                {
                    best_value = local_value;
                    best_index = local_index;
                }
            }
        }
        return best_index;
    }


    void LanguageModel::notify_first_token(uint32_t token_id, double duration)
    {
        // GenerationTrace tests cancel when the first token is ready.
        logger_->info("Time to the first token: {:d} in {:.5f}s", token_id, duration);
        request_control_->streamer.push(DecodeCallbackType::Ttft, token_id, duration);
    }


    void LanguageModel::notify_new_token(uint32_t token_id, double duration, bool from_draft)
    {
        logger_->info("Got token: {:d} in {:.5f}s", token_id, duration);
        request_control_->streamer.push(DecodeCallbackType::Tps, token_id, duration, from_draft);
    }


    void LanguageModel::notify_cache_full() const
    {
        if (request_control_->active) { request_control_->active->length_limit_reached = true; }
        logger_->info("Cache full");
        request_control_->streamer.push(DecodeCallbackType::CacheFull, 0, 0);
    }


    void LanguageModel::notify_stop() const
    {
        logger_->info("Got stop token");
        request_control_->streamer.push(DecodeCallbackType::Stop, 0, 0);
    }


    void LanguageModel::notify_interrupt() const
    {
        logger_->info("Interrupted by user");
        request_control_->streamer.push(DecodeCallbackType::Stop, 0, 0);
    }


} // namespace simaai::llima
