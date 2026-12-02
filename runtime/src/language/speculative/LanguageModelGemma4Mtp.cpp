#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"
#include "language/speculative/Gemma4MtpHelpers.hpp"


namespace simaai::llima
{

    // Target predictions and hidden states for a batch of Gemma 4 MTP candidate tokens.
    struct LanguageModel::Gemma4MtpTargetBatchResult
    {
        std::vector<uint32_t>        next_token_ids;
        std::vector<Eigen::bfloat16> hidden_states;
    };

    // One MTP draft token and its projected hidden state for the next draft step.
    struct LanguageModel::Gemma4MtpDraftStepResult
    {
        uint32_t                     token_id;
        std::vector<Eigen::bfloat16> projected_hidden_state; // (backbone_hidden_size)
    };

    namespace
    {

        uint16_t checked_u16(size_t value, std::string_view name)
        {
            if (value > std::numeric_limits<uint16_t>::max())
            {
                throw std::runtime_error(fmt::format("{} exceeds uint16_t range", name));
            }
            return static_cast<uint16_t>(value);
        }

        std::map<uint8_t, MlaBufferSlice> make_mtp_cache_inputs(
            const CachePorts&        ports,
            const CacheLayerBuffers& buffers,
            const VlmConfig&         cfg,
            LayerType                type,
            CacheWindow              window,
            MlaBuffer*               mask)
        {
            std::map<uint8_t, MlaBufferSlice> inputs;
            auto                              bind = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions shape) {
                inputs.try_emplace(port, buffer, begin, shape);
            };
            ports.bind_layer(buffers, cfg, type, window, bind);
            ports.bind_mask(mask, window, cfg.pipeline_cfg.max_num_tokens, true, bind);
            return inputs;
        }

    } // namespace

    std::vector<uint8_t> LanguageModel::validate_mtp_pair(const LanguageModel& draft_lm) const
    {
        const auto& draft = *draft_lm.cfg_.lm_cfg.speculative_decoding_cfg;
        if (!cfg_.lm_cfg.is_gemma4_mtp_target() || !draft_lm.cfg_.lm_cfg.is_gemma4_mtp_draft())
        {
            throw std::invalid_argument("Gemma4 MTP requires a target and an assistant");
        }
        if (cfg_.lm_cfg.hidden_size != draft.backbone_hidden_size)
        {
            throw std::invalid_argument("Gemma4 MTP target hidden size must match assistant backbone size");
        }
        const auto width = cfg_.lm_cfg.get_single_num_tokens();
        if (!draft.speculative_budget || width != draft.speculative_budget + 1
            || draft_lm.cfg_.lm_cfg.get_single_num_tokens() != 1)
        {
            throw std::invalid_argument("Gemma4 MTP requires an N1 assistant and budget-plus-one target width");
        }
        return gemma4_mtp_helpers::resolve_target_kv_layers(cfg_, draft_lm.cfg_);
    }

    uint32_t LanguageModel::argmax_gemma4_mtp_masked_row(
        uint16_t num_tokens,
        uint16_t row)
    {
        const uint32_t output_size = cfg_.lm_cfg.get_lm_head_output_size();
        if (assets_->gemma4_token_ordering.size() != output_size)
        {
            throw std::runtime_error("Gemma4 token_ordering is not loaded");
        }

        const uint32_t num_centroids = cfg_.lm_cfg.speculative_decoding_cfg->num_centroids;
        auto&          centroid_buf  = get_buffer(
            fmt::format("n{}_gemma4_mtp_centroid_logits", num_tokens));
        const size_t centroid_row_bytes = centroid_buf.get_buf_len(
            std::vector<uint32_t> { 1, num_centroids });
        const size_t centroid_offset = static_cast<size_t>(row) * centroid_row_bytes;
        centroid_buf.invalidate_cache(centroid_offset, centroid_row_bytes);
        const auto* centroid_logits = reinterpret_cast<const Eigen::bfloat16*>(
            static_cast<const uint8_t*>(centroid_buf.get_virtual_addr()) + centroid_offset);
        const auto candidate_tokens = gemma4_mtp_helpers::select_candidate_tokens(
            std::span<const Eigen::bfloat16>(centroid_logits, num_centroids),
            assets_->gemma4_token_ordering,
            cfg_.lm_cfg.speculative_decoding_cfg->centroid_intermediate_top_k);

        uint32_t                     best_token = std::numeric_limits<uint32_t>::max();
        float                        best_value = -std::numeric_limits<float>::infinity();
        std::vector<LmHeadLogitView> views;
        prepare_lm_head_logit_views(num_tokens, num_tokens, views);
        for (const auto& view : views)
        {
            const size_t row_offset = static_cast<size_t>(row) * view.row_bytes;
            view.buffer->invalidate_cache(row_offset, view.row_bytes);
            const auto* row_ptr     = reinterpret_cast<const Eigen::bfloat16*>(view.data + row_offset);
            const auto  split_begin = view.vocab_begin;
            const auto  split_end   = split_begin + view.width;
            for (const uint32_t token : candidate_tokens)
            {
                if (token < split_begin || token >= split_end)
                {
                    continue;
                }
                const float value = static_cast<float>(row_ptr[token - split_begin]);
                if (value > best_value
                    || (value == best_value && token < best_token))
                {
                    best_value = value;
                    best_token = token;
                }
            }
        }
        if (best_token == std::numeric_limits<uint32_t>::max())
        {
            throw std::runtime_error("Gemma4 masked lm_head selected no token");
        }
        return best_token;
    }

    std::vector<Eigen::bfloat16> LanguageModel::read_gemma4_mtp_target_hidden_rows(
        uint16_t num_tokens,
        uint16_t valid_tokens)
    {
        if (valid_tokens == 0 || valid_tokens > num_tokens)
        {
            throw std::runtime_error(fmt::format(
                "Requested {} Gemma4 MTP hidden rows from n{} output",
                valid_tokens,
                num_tokens));
        }
        auto&          buf         = get_buffer(fmt::format("n{}_target_hidden_states", num_tokens));
        const uint32_t hidden_size = cfg_.lm_cfg.hidden_size;
        const size_t   row_bytes   = buf.get_buf_len(
            std::vector<uint32_t> { 1, hidden_size });
        buf.invalidate_cache(0, static_cast<size_t>(valid_tokens) * row_bytes);
        std::vector<Eigen::bfloat16> hidden_states(
            static_cast<size_t>(valid_tokens) * hidden_size);
        const auto* source = static_cast<const uint8_t*>(buf.get_virtual_addr());
        for (uint16_t row = 0; row < valid_tokens; ++row)
        {
            std::memcpy(
                hidden_states.data() + static_cast<size_t>(row) * hidden_size,
                source + static_cast<size_t>(row) * row_bytes,
                static_cast<size_t>(hidden_size) * sizeof(Eigen::bfloat16));
        }
        return hidden_states;
    }

    void LanguageModel::capture_mtp_prefill_hidden_row(uint16_t width, uint16_t row)
    {
        auto       hidden_rows = read_gemma4_mtp_target_hidden_rows(width, row + 1);
        const auto hidden_size = cfg_.lm_cfg.hidden_size;
        const auto begin       = hidden_rows.begin() + static_cast<size_t>(row) * hidden_size;
        workspace_->gemma4_mtp.prefill_hidden_state.emplace(begin, begin + hidden_size);
    }

    void LanguageModel::upload_gemma4_mtp_freq_rows(
        uint16_t num_tokens,
        uint16_t position_id,
        uint16_t valid_tokens)
    {
        if (valid_tokens == 0 || valid_tokens > num_tokens)
        {
            throw std::runtime_error("Invalid Gemma4 MTP RoPE row count");
        }
        std::vector<int32_t> positions(valid_tokens);
        std::iota(positions.begin(), positions.end(), static_cast<int32_t>(position_id));
        const auto& rope = workspace_->rope;
        upload_rope_rows(assets_->global_freq_host, positions, num_tokens, *rope.global_real, *rope.global_imag);
        if (rope.local_real)
        {
            upload_rope_rows(assets_->local_freq_host, positions, num_tokens, *rope.local_real, *rope.local_imag);
        }
    }

    void LanguageModel::upload_gemma4_mtp_causal_mask(
        MlaBuffer& buffer,
        uint16_t   num_tokens,
        uint16_t   first_visible_token_count,
        uint16_t   valid_tokens,
        uint16_t   cache_token_idx_begin,
        uint16_t   context_length,
        uint16_t   sliding_window)
    {
        const auto mask = gemma4_mtp_helpers::build_causal_mask(
            num_tokens,
            first_visible_token_count,
            valid_tokens,
            cache_token_idx_begin,
            context_length,
            sliding_window);
        // MLA reads packed rows at the cache ELF's compiled context width.
        // upload() would insert padding for the allocation's full-context shape.
        buffer.upload_raw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
    }

    LanguageModel::Gemma4MtpTargetBatchResult LanguageModel::run_gemma4_mtp_target_batch(
        uint16_t                  token_idx,
        std::span<const uint32_t> token_ids)
    {
        auto           execution          = LayerExecutor::lock_execution();
        const uint16_t verification_width = cfg_.lm_cfg.get_single_num_tokens();
        const uint16_t valid_tokens       = checked_u16(token_ids.size(), "Gemma4 MTP target batch");
        const uint16_t num_tokens         = verification_width;
        const uint32_t hidden_size        = cfg_.lm_cfg.hidden_size;
        if (valid_tokens == 0 || valid_tokens > verification_width)
        {
            throw std::runtime_error(fmt::format(
                "Gemma4 MTP target expects at most n{} input, got n{}",
                verification_width,
                valid_tokens));
        }
        if (static_cast<size_t>(token_idx) + num_tokens
            > cfg_.pipeline_cfg.max_num_tokens)
        {
            throw std::runtime_error("Gemma4 MTP target batch exceeds cache capacity");
        }

        upload_gemma4_mtp_freq_rows(num_tokens, token_idx, num_tokens);
        std::array<bool, 2> mask_uploaded {};

        const auto embedding                  = LayerExecutor::stage_tokens(*this, *this, token_ids, num_tokens);
        auto&      input_embeds_buf           = *embedding.values;
        auto*      input_embedding_scales_buf = embedding.scales;

        if (uses_per_layer_inputs())
        {
            upload_per_layer_embedding_rows(token_ids, num_tokens, valid_tokens);

            auto inputs = LayerExecutor::make_per_layer_inputs(*this, &input_embeds_buf, input_embedding_scales_buf, 0, num_tokens);
            workspace_->stages.per_layer.at({ num_tokens, 0 }).run(&inputs);
        }

        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const auto& layer_type = cfg_.lm_cfg.layer_types[layer_idx];
            if (!is_attention_layer(layer_type))
            {
                throw std::runtime_error(
                    "Gemma4 MTP target supports attention-only language layers");
            }

            const LayerProgramKey model_key { num_tokens, layer_idx };
            const auto            cache_key = get_cache_model_key(
                num_tokens,
                token_idx,
                layer_idx);
            auto& pre_model   = workspace_->stages.pre.at(model_key);
            auto& cache_model = workspace_->stages.cache.at(cache_key);
            auto& post_model  = workspace_->stages.post.at(model_key);

            const bool is_sliding = layer_type == LayerType::SlidingAttention;
            LayerExecutor::bind_attention_inputs(*this, pre_model, post_model, layer_idx, input_embedding_scales_buf, 0, 0);
            LayerExecutor::bind_kv_outputs(*this, pre_model, layer_idx, token_idx);

            const uint16_t cache_token_idx_begin = get_cache_token_idx_begin(
                num_tokens,
                token_idx,
                layer_type);
            const auto&    ports                         = workspace_->stages.cache_ports_by_key.at(cache_key);
            const uint16_t aligned_eff_num_cached_tokens = cache_key.aligned_position + 1;
            MlaBuffer*     mask_buffer                   = nullptr;
            if (ports.mask)
            {
                mask_buffer = &get_buffer(is_sliding ? "gemma4_mtp_sliding_future_token_mask" : "future_token_mask");
                if (!mask_uploaded[is_sliding])
                {
                    upload_gemma4_mtp_causal_mask(
                        *mask_buffer,
                        num_tokens,
                        static_cast<uint16_t>(token_idx + 1),
                        valid_tokens,
                        cache_token_idx_begin,
                        aligned_eff_num_cached_tokens,
                        is_sliding ? cfg_.lm_cfg.attn_cfg.sliding_window.value() : 0);
                    mask_uploaded[is_sliding] = true;
                }
            }
            auto cache_ifm_map = make_mtp_cache_inputs(
                ports,
                workspace_->attention_binding_buffers.at(layer_idx),
                cfg_,
                layer_type,
                { cache_token_idx_begin, aligned_eff_num_cached_tokens, static_cast<uint32_t>(token_idx) + num_tokens - cache_token_idx_begin, num_tokens },
                mask_buffer);

            std::map<uint8_t, MlaBufferSlice> ifm_map;
            if (layer_idx == 0)
            {
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        &input_embeds_buf,
                        std::vector<uint32_t> { 0, 0 },
                        std::vector<uint32_t> { num_tokens, hidden_size }));
            }

            LayerExecutor::queue_attention({ pre_model, cache_model, post_model },
                                           { .input = &ifm_map, .cache = &cache_ifm_map, .post_input = &ifm_map });
        }

        MlaModelWithBuffer::run_queue();
        active_cache_->kv_cache_len = static_cast<uint16_t>(token_idx + valid_tokens);
        auto next_token_ids         = argmax_lm_head_rows(
            num_tokens,
            valid_tokens,
            token_ids.subspan(1));
        auto hidden_states = read_gemma4_mtp_target_hidden_rows(
            num_tokens,
            checked_u16(next_token_ids.size(), "Gemma4 MTP verified rows"));
        return Gemma4MtpTargetBatchResult {
            std::move(next_token_ids),
            std::move(hidden_states)
        };
    }

    LanguageModel::Gemma4MtpDraftStepResult LanguageModel::run_gemma4_mtp_draft_step(
        LanguageModel&                      target_lm,
        uint32_t                            token_id,
        const std::vector<Eigen::bfloat16>& hidden_state,
        uint16_t                            query_position_id,
        uint16_t                            shared_kv_len)
    {
        auto           execution            = LayerExecutor::lock_execution();
        const uint32_t backbone_hidden_size = cfg_.lm_cfg.speculative_decoding_cfg->backbone_hidden_size;
        if (hidden_state.size() != backbone_hidden_size)
        {
            throw std::runtime_error(fmt::format(
                "Gemma4 MTP hidden state size {} does not match backbone hidden size {}",
                hidden_state.size(),
                backbone_hidden_size));
        }

        const uint16_t num_tokens            = cfg_.lm_cfg.get_single_num_tokens();
        const uint16_t cache_model_token_idx = shared_kv_len > num_tokens ? static_cast<uint16_t>(shared_kv_len - num_tokens) : 0;

        const auto embedding_row = target_lm.read_embedding_row_bf16(token_id);
        if (embedding_row.size() != backbone_hidden_size)
        {
            throw std::runtime_error("Gemma4 MTP target embedding width does not match assistant backbone width");
        }

        auto&                        mtp_input_buf = get_buffer(fmt::format("gemma4_mtp_input_n{}", num_tokens));
        std::vector<Eigen::bfloat16> mtp_input(
            static_cast<size_t>(num_tokens) * 2 * backbone_hidden_size,
            Eigen::bfloat16 { 0.0f });
        std::memcpy(
            mtp_input.data(),
            embedding_row.data(),
            backbone_hidden_size * sizeof(Eigen::bfloat16));
        std::memcpy(
            mtp_input.data() + backbone_hidden_size,
            hidden_state.data(),
            backbone_hidden_size * sizeof(Eigen::bfloat16));
        mtp_input_buf.upload(mtp_input.data());

        upload_gemma4_mtp_freq_rows(num_tokens, query_position_id, 1);
        std::array<bool, 2> mask_uploaded {};

        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const auto& layer_type = cfg_.lm_cfg.layer_types[layer_idx];

            const LayerProgramKey model_key { num_tokens, layer_idx };
            const auto            cache_key = get_cache_model_key(
                num_tokens,
                cache_model_token_idx,
                layer_idx);
            auto& pre_model   = workspace_->stages.pre.at(model_key);
            auto& cache_model = workspace_->stages.cache.at(cache_key);
            auto& post_model  = workspace_->stages.post.at(model_key);

            const bool is_sliding = layer_type == LayerType::SlidingAttention;
            LayerExecutor::bind_attention_inputs(*this, pre_model, post_model, layer_idx, nullptr, 0, 0);

            const uint16_t cache_token_idx_begin = get_cache_token_idx_begin(
                num_tokens,
                cache_model_token_idx,
                layer_type);
            const auto&    ports                         = workspace_->stages.cache_ports_by_key.at(cache_key);
            const uint16_t aligned_eff_num_cached_tokens = cache_key.aligned_position + 1;
            MlaBuffer*     mask_buffer                   = nullptr;
            if (ports.mask)
            {
                mask_buffer = &get_buffer(is_sliding ? "gemma4_mtp_sliding_future_token_mask" : "future_token_mask");
                if (!mask_uploaded[is_sliding])
                {
                    upload_gemma4_mtp_causal_mask(
                        *mask_buffer,
                        num_tokens,
                        shared_kv_len,
                        1,
                        cache_token_idx_begin,
                        aligned_eff_num_cached_tokens,
                        is_sliding ? cfg_.lm_cfg.attn_cfg.sliding_window.value() : 0);
                    mask_uploaded[is_sliding] = true;
                }
            }
            const auto& target_workspace = *target_lm.workspace_;
            const auto  source_layer     = target_workspace.gemma4_mtp.target_kv_layers.at(layer_idx);
            auto        cache_ifm_map    = make_mtp_cache_inputs(
                ports,
                target_workspace.attention_binding_buffers.at(source_layer),
                cfg_,
                layer_type,
                { cache_token_idx_begin, aligned_eff_num_cached_tokens, static_cast<uint32_t>(cache_model_token_idx) + num_tokens - cache_token_idx_begin, num_tokens },
                mask_buffer);

            std::map<uint8_t, MlaBufferSlice>  layer0_ifm_map;
            std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr = nullptr;
            if (layer_idx == 0)
            {
                layer0_ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        &mtp_input_buf,
                        std::vector<uint32_t> { 0, 0 },
                        std::vector<uint32_t> { num_tokens, 2 * backbone_hidden_size }));
                ifm_map_ptr = &layer0_ifm_map;
            }

            LayerExecutor::queue_attention({ pre_model, cache_model, post_model },
                                           { .input = ifm_map_ptr, .cache = &cache_ifm_map, .post_input = ifm_map_ptr });
        }

        MlaModelWithBuffer::run_queue();

        auto&                        hidden_buf = get_buffer(fmt::format("n{}_buffer5", num_tokens));
        std::vector<Eigen::bfloat16> projected(
            static_cast<size_t>(num_tokens) * backbone_hidden_size);
        hidden_buf.download(projected.data());
        projected.resize(backbone_hidden_size);

        const uint32_t next_token = cfg_.lm_cfg.speculative_decoding_cfg->use_ordered_embeddings ? argmax_gemma4_mtp_masked_row(num_tokens, 0) : argmax_lm_head_rows(num_tokens, 1, {}).front();
        return Gemma4MtpDraftStepResult { next_token, std::move(projected) };
    }

    std::optional<uint32_t> LanguageModel::prefill_gemma4_mtp(
        std::span<const uint32_t>    ids,
        ChronoTimer                  timer_ttft,
        GenerationPerformanceResult* performance)
    {
        // MTP verification overwrites the first RoPE rows with its own positions.
        const auto width = cfg_.lm_cfg.get_single_num_tokens();
        upload_gemma4_mtp_freq_rows(width, 0, width);
        const auto cached = set_input_text_embeds(ids);

        // Recompute the final prefill row even on a complete prefix match. The
        // assistant needs that row's hidden state, and the saved token may come
        // from an earlier, shorter prompt.
        const auto prefill_cached = std::min<uint16_t>(cached, static_cast<uint16_t>(ids.size() - 1));
        workspace_->gemma4_mtp.prefill_hidden_state.reset();
        const auto   begin    = std::chrono::steady_clock::now();
        const auto   token    = prefill(ids, prefill_cached, timer_ttft, nullptr, performance ? &performance->cached_prompt_tokens : nullptr);
        const double duration = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (request_control_->is_cancelled())
        {
            return std::nullopt;
        }

        active_cache_->kv_cache_len = checked_u16(ids.size(), "Gemma4 MTP prompt length");
        if (performance)
        {
            performance->token_durations.emplace_back(duration);
            performance->generated_tokens = 1;
        }
        return token;
    }

    std::optional<std::vector<uint32_t>> LanguageModel::run_model_gemma4_mtp(
        LanguageModel&               draft_lm,
        std::span<const uint32_t>    input_token_ids,
        uint16_t                     max_length,
        ChronoTimer                  timer_ttft,
        GenerationPerformanceResult* performance_result)
    {
        if (input_token_ids.empty())
        {
            throw std::runtime_error("Gemma4 MTP generation requires at least one input token");
        }
        const auto draft_budget       = draft_lm.cfg_.lm_cfg.speculative_decoding_cfg->speculative_budget;
        const auto verification_width = cfg_.lm_cfg.get_single_num_tokens();

        std::vector<uint32_t>                       input_ids(input_token_ids.begin(), input_token_ids.end());
        std::vector<uint32_t>                       output_token_ids;
        std::optional<std::vector<Eigen::bfloat16>> predecessor_hidden_state;
        bool                                        cache_full = false;
        bool                                        stopped    = false;

        // Only committed target rows can be matched on the next request. The
        // physical buffers can also contain rejected drafts or prefill padding.
        if (active_cache_->cached_token_ids.size() > active_cache_->kv_cache_len)
        {
            active_cache_->cached_token_ids.resize(active_cache_->kv_cache_len);
        }
        // The assistant consumes the selected target's KV; it has no reusable
        // private KV or hidden state to restore between requests.
        draft_lm.active_cache_->kv_cache_len = 0;

        if (input_ids.size() >= max_length)
        {
            cache_full = true;
        }
        else
        {
            if (const auto token = prefill_gemma4_mtp(input_token_ids, timer_ttft, performance_result))
            {
                const auto first_token = *token;
                output_token_ids.push_back(first_token);
                input_ids.push_back(first_token);
                if (request_control_->get_limits().stop_token_ids.contains(first_token))
                {
                    stopped = true;
                }

                if (!stopped && input_ids.size() < max_length)
                {
                    if (!workspace_->gemma4_mtp.prefill_hidden_state.has_value())
                    {
                        throw std::runtime_error(
                            "Gemma4 MTP prefill did not capture the final target hidden state");
                    }
                    predecessor_hidden_state = std::move(
                        workspace_->gemma4_mtp.prefill_hidden_state.value());
                    workspace_->gemma4_mtp.prefill_hidden_state.reset();
                }
            }
        }

        auto commit_processed_prefix = [&](size_t processed_tokens) {
            const auto processed_end = input_ids.begin()
                                       + static_cast<std::ptrdiff_t>(processed_tokens);
            active_cache_->cached_token_ids.assign(input_ids.begin(), processed_end);
            active_cache_->kv_cache_len = checked_u16(
                processed_tokens,
                "Gemma4 MTP committed KV length");
            draft_lm.active_cache_->kv_cache_len = 0;
        };

        uint16_t target_shared_kv_available_len = active_cache_->kv_cache_len;

        while (!cache_full && !stopped
               && !request_control_->is_cancelled()
               && input_ids.size() < max_length)
        {
            const auto     round_begin = std::chrono::steady_clock::now();
            const uint16_t current_pos = checked_u16(
                input_ids.size() - 1,
                "Gemma4 MTP current position");
            const uint32_t current_token           = input_ids.back();
            const size_t   remaining_output_tokens = max_length - input_ids.size();
            // Reserve one output slot for the target mismatch or bonus token.
            // With one slot remaining, verify the anchor without drafting.
            const uint16_t round_draft_tokens = static_cast<uint16_t>(std::min<size_t>(
                draft_budget,
                remaining_output_tokens - 1));

            const bool verification_fits = (static_cast<size_t>(current_pos) + verification_width
                                            <= cfg_.pipeline_cfg.max_num_tokens);
            if (!verification_fits)
            {
                cache_full = true;
                break;
            }

            // Propose tokens using the preceding hidden state and the target's shared KV.
            std::vector<uint32_t> draft_token_ids;
            draft_token_ids.reserve(round_draft_tokens);
            if (round_draft_tokens > 0)
            {
                if (!predecessor_hidden_state.has_value())
                {
                    throw std::runtime_error(
                        "Gemma4 MTP is missing the preceding target hidden state");
                }
                uint32_t                     draft_input_token = current_token;
                std::vector<Eigen::bfloat16> draft_hidden      = std::move(
                    predecessor_hidden_state.value());
                predecessor_hidden_state.reset();
                const uint16_t query_position_id =
                    gemma4_mtp_helpers::get_draft_query_position(
                        input_ids.size(),
                        cfg_.pipeline_cfg.max_num_tokens);
                const uint16_t shared_kv_len =
                    gemma4_mtp_helpers::get_draft_visible_shared_kv_len(
                        input_ids.size(),
                        target_shared_kv_available_len,
                        cfg_.pipeline_cfg.max_num_tokens);
                while (draft_token_ids.size() < round_draft_tokens
                       && !request_control_->is_cancelled())
                {
                    auto draft_step = draft_lm.run_gemma4_mtp_draft_step(
                        *this,
                        draft_input_token,
                        draft_hidden,
                        query_position_id,
                        shared_kv_len);
                    draft_input_token = draft_step.token_id;
                    draft_hidden      = std::move(draft_step.projected_hidden_state);
                    draft_token_ids.emplace_back(draft_step.token_id);
                }
            }

            if (request_control_->is_cancelled())
            {
                break;
            }

            // Verify the current token and its proposals in one target batch.
            std::vector<uint32_t> verification_tokens;
            verification_tokens.reserve(verification_width);
            verification_tokens.emplace_back(current_token);
            verification_tokens.insert(
                verification_tokens.end(),
                draft_token_ids.begin(),
                draft_token_ids.end());
            auto verification = run_gemma4_mtp_target_batch(
                current_pos,
                verification_tokens);
            if (request_control_->is_cancelled())
            {
                break;
            }
            target_shared_kv_available_len            = active_cache_->kv_cache_len;
            const size_t meaningful_verification_rows = draft_token_ids.size() + 1;
            if (verification.next_token_ids.empty()
                || verification.next_token_ids.size() > meaningful_verification_rows
                || verification.hidden_states.size()
                       != verification.next_token_ids.size() * cfg_.lm_cfg.hidden_size)
            {
                throw std::runtime_error(
                    "Invalid Gemma4 MTP target verification output");
            }

            // Apply the stop token and output limit before committing the reusable prefix.
            auto emitted_tokens = gemma4_mtp_helpers::resolve_draft_tokens(
                draft_token_ids,
                verification.next_token_ids);

            uint16_t accepted_this_round = 0;
            size_t   emitted_count       = 0;
            for (const auto& [emitted, accepted] : emitted_tokens)
            {
                if (input_ids.size() >= max_length)
                {
                    cache_full = true;
                    break;
                }
                output_token_ids.emplace_back(emitted);
                input_ids.emplace_back(emitted);
                ++emitted_count;
                if (accepted)
                {
                    ++accepted_this_round;
                }

                if (request_control_->get_limits().stop_token_ids.contains(emitted))
                {
                    stopped = true;
                    break;
                }
                if (input_ids.size() >= max_length)
                {
                    cache_full = true;
                    break;
                }
            }
            emitted_tokens.resize(emitted_count);

            // Save the accepted prefix and its final hidden row for the next round.
            const size_t processed_tokens = static_cast<size_t>(current_pos) + 1
                                            + accepted_this_round;
            commit_processed_prefix(processed_tokens);
            const size_t predecessor_hidden_begin = static_cast<size_t>(
                                                        accepted_this_round)
                                                    * cfg_.lm_cfg.hidden_size;
            predecessor_hidden_state = std::vector<Eigen::bfloat16>(
                verification.hidden_states.begin() + predecessor_hidden_begin,
                verification.hidden_states.begin()
                    + predecessor_hidden_begin + cfg_.lm_cfg.hidden_size);

            // Emit the selected tokens after the KV updates succeed.
            const double round_duration = std::chrono::duration<double>(
                                              std::chrono::steady_clock::now() - round_begin)
                                              .count();
            const double per_token = round_duration
                                     / static_cast<double>(emitted_tokens.size());
            for (const auto& [token, from_draft] : emitted_tokens)
            {
                if (request_control_->is_cancelled())
                {
                    break;
                }
                notify_new_token(token, per_token, from_draft);
                if (performance_result != nullptr)
                {
                    performance_result->token_durations.emplace_back(per_token);
                    ++performance_result->generated_tokens;
                    if (from_draft)
                    {
                        ++performance_result->accepted_draft_tokens.value();
                    }
                }
            }
        }

        if (request_control_->is_cancelled())
        {
            notify_interrupt();
            return std::nullopt;
        }

        if (cache_full || (!stopped && input_ids.size() >= max_length))
        {
            notify_cache_full();
        }
        else
        {
            notify_stop();
        }
        return output_token_ids;
    }

} // namespace simaai::llima
