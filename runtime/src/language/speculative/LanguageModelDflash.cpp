#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"
#include <fmt/format.h>


namespace simaai::llima
{

    void LanguageModel::validate_dflash_pair(const LanguageModel& other) const
    {
        const auto& target_cfg = cfg_;
        const auto& draft_cfg  = other.cfg_;
        const auto& target     = *target_cfg.lm_cfg.speculative_decoding_cfg;
        const auto& draft      = *draft_cfg.lm_cfg.speculative_decoding_cfg;
        if (target.speculative_budget != draft.speculative_budget || target.target_layer_ids != draft.target_layer_ids)
        {
            throw std::invalid_argument("DFlash target and draft block configuration does not match");
        }
        if (target_cfg.pipeline_cfg.input_token_group_size != draft_cfg.pipeline_cfg.input_token_group_size)
        {
            throw std::invalid_argument("DFlash target and draft language group sizes do not match");
        }
        if (target_cfg.pipeline_cfg.input_token_group_size <= target.speculative_budget)
        {
            throw std::invalid_argument("DFlash language group size must exceed the block size");
        }
        if (draft_cfg.pipeline_cfg.max_num_tokens < target_cfg.pipeline_cfg.max_num_tokens)
        {
            throw std::invalid_argument("DFlash draft cache is smaller than the target cache");
        }
        if (target_cfg.pipeline_cfg.quantize_embeddings != draft_cfg.pipeline_cfg.quantize_embeddings)
        {
            throw std::invalid_argument("DFlash target and draft embedding quantization modes do not match");
        }
        if (target_cfg.pipeline_cfg.future_token_mask_size <= 1 || draft_cfg.pipeline_cfg.future_token_mask_size <= 1)
        {
            throw std::invalid_argument("DFlash models require a multi-token future-mask configuration");
        }
        if (target.mask_token_id != draft.mask_token_id || draft.mask_token_id < 0
            || static_cast<uint32_t>(draft.mask_token_id) >= target_cfg.lm_cfg.token_cfg.vocab_size)
        {
            throw std::invalid_argument("DFlash target and draft mask token IDs do not match");
        }
    }

    bool LanguageModel::captures_dflash_prefill(uint16_t num_tokens) const
    {
        return cfg_.lm_cfg.is_dflash_target() && num_tokens == cfg_.pipeline_cfg.input_token_group_size;
    }

    MlaBuffer* LanguageModel::get_dflash_hidden_buffer(uint16_t num_tokens, uint8_t layer_idx)
    {
        const auto& layers = cfg_.lm_cfg.speculative_decoding_cfg->target_layer_ids;
        const auto layer   = std::find(layers.begin(), layers.end(), layer_idx);
        return layer == layers.end() ? nullptr :
                                       &get_buffer(fmt::format("dflash_target_hidden_n{}_{}", num_tokens,
                                                               std::distance(layers.begin(), layer)));
    }

    void LanguageModel::resolve_dflash_linear_state(uint16_t prefix_tokens)
    {
        auto execution            = LayerExecutor::lock_execution();
        const uint16_t block_size = cfg_.lm_cfg.get_single_num_tokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash linear-state prefix length");
        }
        if (!has_linear_attention_layers() || workspace_->dflash.resolved_prefix == prefix_tokens) { return; }
        if (prefix_tokens == 1)
        {
            workspace_->dflash.resolved_prefix = prefix_tokens;
            return;
        }

        const uint32_t decay_row = prefix_tokens - 1;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            if (cfg_.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention) { continue; }
            auto& model = workspace_->stages.dflash_state_resolver.at(LayerProgramKey { block_size, layer_idx });
            model.bind_ifm(3, &get_buffer(fmt::format("linear_delta_resolver_decay_mask_l{}", layer_idx)),
                           { 0, decay_row, 0 });
            model.add_to_queue();
        }
        MlaModelWithBuffer::run_queue();
        workspace_->dflash.resolved_prefix = prefix_tokens;
    }

    void LanguageModel::commit_dflash_linear_state(uint16_t prefix_tokens)
    {
        const uint16_t block_size = cfg_.lm_cfg.get_single_num_tokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash linear-state prefix length");
        }
        if (!has_linear_attention_layers()) { return; }
        resolve_dflash_linear_state(prefix_tokens);

        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            if (cfg_.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention) { continue; }

            auto& delta_state            = get_buffer(fmt::format("linear_delta_state_history_l{}", layer_idx));
            const auto delta_source_name = prefix_tokens == 1 ?
                                               fmt::format("linear_delta_state_history_alt_l{}", layer_idx) :
                                               fmt::format("linear_delta_resolver_output_l{}", layer_idx);
            auto& delta_source           = get_buffer(delta_source_name);
            // Workspace and slot allocations are interchangeable and must have the same size.
            delta_state.swap_storage(delta_source);
        }
    }

    void LanguageModel::save_dflash_state_checkpoint(uint16_t token_count, uint16_t prefix_tokens)
    {
        const uint16_t block_size = cfg_.lm_cfg.get_single_num_tokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash checkpoint prefix length");
        }
        if (active_cache_->cached_states.empty()) { return; }

        const auto checkpoint_slot = select_state_checkpoint_slot(token_count, false);
        if (!checkpoint_slot.has_value()) { return; }
        resolve_dflash_linear_state(prefix_tokens);
        const uint32_t prefix_index = prefix_tokens - 1;
        for (auto& state : active_cache_->cached_states)
        {
            std::string source_prefix;
            std::vector<uint32_t> source_begin;
            if (state.layout.buffer_name_prefix == "linear_conv_cache_history_l")
            {
                source_prefix = "linear_conv_prefix_states_l";
                source_begin  = { prefix_index, 0 };
            }
            else if (state.layout.buffer_name_prefix == "linear_delta_state_history_l")
            {
                source_prefix =
                    prefix_tokens == 1 ? "linear_delta_state_history_alt_l" : "linear_delta_resolver_output_l";
                source_begin = { 0, 0 };
            }
            else { throw std::runtime_error("Unsupported state family in DFlash checkpoint capture"); }

            for (size_t layer_slot = 0; layer_slot < state.layout.layer_indices.size(); ++layer_slot)
            {
                const auto layer_idx       = state.layout.layer_indices[layer_slot];
                auto& source               = get_buffer(fmt::format("{}{}", source_prefix, layer_idx));
                const size_t source_offset = source.get_buf_addr_offset(source_begin);
                source.invalidate_cache(source_offset, state.layout.tail_bytes);
                auto* source_ptr = reinterpret_cast<const uint8_t*>(source.get_virtual_addr());
                auto& snapshot   = state.checkpoints[layer_slot][*checkpoint_slot];
                snapshot.assign(source_ptr + source_offset, source_ptr + source_offset + state.layout.tail_bytes);
            }
        }
        active_cache_->state_checkpoint_positions[*checkpoint_slot] = token_count;
    }

    void LanguageModel::upload_dflash_attention_mask(uint16_t num_tokens,
                                                     uint16_t token_idx,
                                                     uint8_t layer_idx,
                                                     bool bidirectional,
                                                     std::vector<Eigen::bfloat16>& mask)
    {
        const auto& layer_type         = cfg_.lm_cfg.layer_types.at(layer_idx);
        const uint16_t cache_begin     = get_cache_token_idx_begin(num_tokens, token_idx, layer_type);
        const auto cache_key           = get_cache_model_key(num_tokens, token_idx, layer_idx);
        const uint16_t aligned_context = cache_key.aligned_position + 1;
        const Eigen::bfloat16 neg_inf { -std::numeric_limits<float>::infinity() };
        mask.assign(static_cast<size_t>(num_tokens) * aligned_context, neg_inf);

        for (uint16_t query = 0; query < num_tokens; ++query)
        {
            const uint16_t query_position = token_idx + query;
            const uint16_t causal_end     = query_position + 1;
            uint16_t end                  = bidirectional ? token_idx + num_tokens : causal_end;
            uint16_t begin                = 0;
            if (layer_type == LayerType::SlidingAttention)
            {
                // The window limits keys on both sides of the query.
                const uint32_t window = cfg_.lm_cfg.attn_cfg.sliding_window.value();
                begin                 = std::max<uint16_t>(cache_begin,
                                                           static_cast<uint16_t>(causal_end - std::min<uint32_t>(causal_end, window)));
                end                   = static_cast<uint16_t>(std::min<uint32_t>(end, query_position + window));
            }
            std::fill(mask.begin() + static_cast<size_t>(query) * aligned_context + begin - cache_begin,
                      mask.begin() + static_cast<size_t>(query) * aligned_context + end - cache_begin,
                      Eigen::bfloat16 { 0.0f });
        }
        get_buffer("future_token_mask").upload_raw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
    }

    void LanguageModel::append_dflash_context(LanguageModel& target_lm,
                                              uint16_t num_tokens,
                                              uint16_t token_idx,
                                              uint16_t valid_tokens)
    {
        auto execution      = LayerExecutor::lock_execution();
        const auto expected = cfg_.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
        if (token_idx + num_tokens > cfg_.pipeline_cfg.max_num_tokens)
        {
            throw std::runtime_error("DFlash context write exceeds the draft cache");
        }

        auto& fc_model = workspace_->stages.fc.at(num_tokens);
        for (size_t index = 0; index < expected; ++index)
        {
            fc_model.bind_ifm(static_cast<uint8_t>(index),
                              &target_lm.get_buffer(fmt::format("dflash_target_hidden_n{}_{}", num_tokens, index)),
                              { 0, 0 });
        }
        fc_model.add_to_queue();

        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const auto& layer_type = cfg_.lm_cfg.layer_types[layer_idx];
            auto& model            = workspace_->stages.dflash_context.at(LayerProgramKey { num_tokens, layer_idx });
            model.bind_ifm(1, &workspace_->rope.get_real(layer_type), { token_idx, 0 });
            model.bind_ifm(2, &workspace_->rope.get_imag(layer_type), { token_idx, 0 });
            uint8_t output = 0;
            auto bind_kv   = [&](const char* kind) {
                auto& buffer = get_buffer(fmt::format("cache_{}_l{}", kind, layer_idx));
                if (cfg_.pipeline_cfg.use_strided_kv_cache) { model.bind_ofm(output++, &buffer, { 0, token_idx, 0 }); }
                else { model.bind_ofm(output++, &buffer, { token_idx, 0 }); }
            };
            bind_kv("key");
            if (cfg_.pipeline_cfg.quantize_kv_cache)
            {
                model.bind_ofm(output++, &get_buffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                               { 0, token_idx, 0 });
            }
            bind_kv("val");
            if (cfg_.pipeline_cfg.quantize_kv_cache)
            {
                model.bind_ofm(output, &get_buffer(fmt::format("cache_val_scale_l{}", layer_idx)), { 0, token_idx, 0 });
            }
            model.add_to_queue();
        }
        MlaModelWithBuffer::run_queue();
        active_cache_->kv_cache_len = token_idx + valid_tokens;
    }

    void LanguageModel::select_dflash2_path(uint32_t anchor_token, uint16_t num_tokens, DflashScratch& scratch)
    {
        // Keep each proposal row's top-k logits, then trace one path through them:
        // score(k) = unary(logit(k)) + sum_r pred[prev][r] * hidden[row][r] * succ[cand(k)][r].
        const auto& spec     = cfg_.lm_cfg.speculative_decoding_cfg.value();
        const uint32_t rank  = spec.dflash_selector_rank;
        const uint32_t top_k = spec.dflash_selector_top_k;
        // The draft's scale and soft cap keep the logit order, so they apply after the top-k.
        const float multiplier = spec.dflash_output_multiplier;
        const float softcap    = spec.dflash_final_logit_softcapping;
        const auto unary       = [multiplier, softcap](float logit) {
            const float scaled = logit * multiplier;
            return softcap > 0.0f ? std::tanh(scaled / softcap) * softcap : scaled;
        };
        auto& proposals = scratch.proposals;
        const int rows  = static_cast<int>(proposals.size());
        auto& ids       = scratch.candidate_ids;
        auto& logits    = scratch.candidate_logits;
        ids.resize(static_cast<size_t>(rows) * top_k);
        logits.resize(static_cast<size_t>(rows) * top_k);
        const auto& views = scratch.logit_views;

#pragma omp parallel for schedule(static)
        for (int row = 0; row < rows; ++row)
        {
            // A min-heap of (logit, token) holds the best top_k seen so far.
            std::vector<std::pair<float, uint32_t>> heap;
            heap.reserve(top_k + 1);
            const auto worse = [](const auto& lhs, const auto& rhs) {
                return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
            };
            for (const auto& view : views)
            {
                const auto* values =
                    reinterpret_cast<const Eigen::bfloat16*>(view.data + static_cast<size_t>(row) * view.row_bytes);
                for (uint32_t offset = 0; offset < view.width; ++offset)
                {
                    const std::pair<float, uint32_t> candidate { static_cast<float>(values[offset]),
                                                                 view.vocab_begin + offset };
                    // A full heap admits only a better entry; equal logits keep the lower token id.
                    if (heap.size() == top_k && !worse(candidate, heap.front())) { continue; }
                    heap.push_back(candidate);
                    std::push_heap(heap.begin(), heap.end(), worse);
                    if (heap.size() > top_k)
                    {
                        std::pop_heap(heap.begin(), heap.end(), worse);
                        heap.pop_back();
                    }
                }
            }
            for (size_t k = 0; k < heap.size(); ++k)
            {
                logits[static_cast<size_t>(row) * top_k + k] = unary(heap[k].first);
                ids[static_cast<size_t>(row) * top_k + k]    = heap[k].second;
            }
        }

        auto& hidden_buffer = get_buffer(fmt::format("n{}_dflash2_selector_hidden", num_tokens));
        hidden_buffer.invalidate_cache();
        const auto* hidden_base       = static_cast<const uint8_t*>(hidden_buffer.get_virtual_addr());
        const size_t hidden_row_bytes = hidden_buffer.get_buf_len(std::vector<uint32_t> { 1, rank });
        uint32_t predecessor          = anchor_token;
        for (int row = 0; row < rows; ++row)
        {
            const auto* hidden =
                reinterpret_cast<const Eigen::bfloat16*>(hidden_base + static_cast<size_t>(row) * hidden_row_bytes);
            const auto* previous =
                assets_->dflash2_predecessor_codebook.data() + static_cast<size_t>(predecessor) * rank;
            float best_score    = -std::numeric_limits<float>::infinity();
            uint32_t best_token = ids[static_cast<size_t>(row) * top_k];
            for (uint32_t k = 0; k < top_k; ++k)
            {
                const uint32_t token = ids[static_cast<size_t>(row) * top_k + k];
                const auto* next     = assets_->dflash2_successor_codebook.data() + static_cast<size_t>(token) * rank;
                float score          = logits[static_cast<size_t>(row) * top_k + k];
                for (uint32_t r = 0; r < rank; ++r)
                {
                    score +=
                        static_cast<float>(previous[r]) * static_cast<float>(hidden[r]) * static_cast<float>(next[r]);
                }
                if (score > best_score || (score == best_score && token < best_token))
                {
                    best_score = score;
                    best_token = token;
                }
            }
            proposals[row] = best_token;
            predecessor    = best_token;
        }
    }

    const std::vector<uint32_t>& LanguageModel::run_dflash_draft(LanguageModel& target_lm,
                                                                 uint32_t anchor_token,
                                                                 uint16_t token_idx,
                                                                 DflashScratch& scratch)
    {
        auto execution             = LayerExecutor::lock_execution();
        const uint16_t num_tokens  = cfg_.lm_cfg.get_single_num_tokens();
        const uint32_t hidden_size = cfg_.lm_cfg.hidden_size;
        const auto mask_token      = cfg_.lm_cfg.speculative_decoding_cfg.value().mask_token_id;
        auto& input_ids            = scratch.draft_input_ids;
        input_ids.assign(num_tokens, static_cast<uint32_t>(mask_token));
        input_ids.front() = anchor_token;

        const auto embedding = LayerExecutor::stage_tokens(*this, target_lm, input_ids, num_tokens);
        auto& input          = *embedding.values;
        auto* input_scale    = embedding.scales;

        std::optional<LayerType> active_mask_type;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const auto& layer_type   = cfg_.lm_cfg.layer_types[layer_idx];
            const bool bidirectional = !cfg_.lm_cfg.speculative_decoding_cfg->is_dflash_causal(layer_type);
            if (!active_mask_type.has_value() || *active_mask_type != layer_type)
            {
                MlaModelWithBuffer::run_queue();
                upload_dflash_attention_mask(num_tokens, token_idx, layer_idx, bidirectional, scratch.attention_mask);
                active_mask_type = layer_type;
            }
            std::map<uint8_t, MlaBufferSlice> pre_inputs;
            if (layer_idx == 0)
            {
                pre_inputs.emplace(0, MlaBufferSlice { &input, { 0, 0 }, { num_tokens, hidden_size } });
            }
            LayerExecutor::queue_layer(*this, num_tokens, token_idx, layer_idx, input_scale, 0,
                                       { .input = &pre_inputs, .post_input = layer_idx == 0 ? &pre_inputs : nullptr });
        }
        MlaModelWithBuffer::run_queue();

        auto& proposals = scratch.proposals;
        proposals.resize(num_tokens - 1);
        auto& views = scratch.logit_views;
        prepare_lm_head_logit_views(num_tokens, proposals.size(), views);
        for (const auto& view : views) { view.buffer->invalidate_cache(); }

        if (cfg_.lm_cfg.speculative_decoding_cfg.value().is_dflash2())
        {
            select_dflash2_path(anchor_token, num_tokens, scratch);
        }
        else
        {
#pragma omp parallel for schedule(static)
            for (int row = 0; row < static_cast<int>(proposals.size()); ++row)
            {
                proposals[row] = argmax_lm_head_row(views, row);
            }
        }

        // Drop the noisy block. The next accepted target context overwrites its rows.
        active_cache_->kv_cache_len = token_idx;
        return proposals;
    }

    std::pair<uint16_t, uint32_t> LanguageModel::run_dflash_target_verify(std::span<const uint32_t> input_ids,
                                                                          uint16_t token_idx,
                                                                          uint16_t conv_prefix_tokens,
                                                                          DflashScratch& scratch)
    {
        auto execution            = LayerExecutor::lock_execution();
        const uint16_t num_tokens = cfg_.lm_cfg.get_single_num_tokens();
        if (input_ids.size() != num_tokens)
        {
            throw std::invalid_argument("DFlash verification input must match the block size");
        }
        workspace_->dflash.resolved_prefix = 0;
        const auto embedding               = LayerExecutor::stage_tokens(*this, *this, input_ids, num_tokens);
        auto& input                        = *embedding.values;
        auto* input_scale                  = embedding.scales;

        MlaBuffer* layer_input = nullptr;
        std::optional<LayerType> active_mask_type;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            std::map<uint8_t, MlaBufferSlice> inputs;
            if (layer_idx == 0)
            {
                inputs.emplace(0, MlaBufferSlice { &input, { 0, 0 }, { num_tokens, cfg_.lm_cfg.hidden_size } });
            }
            else if (layer_input != nullptr)
            {
                inputs.emplace(0, MlaBufferSlice { layer_input, { 0, 0 }, { num_tokens, cfg_.lm_cfg.hidden_size } });
            }
            MlaBuffer* capture_buffer = get_dflash_hidden_buffer(num_tokens, layer_idx);
            std::map<uint8_t, MlaBufferSlice> outputs;
            if (capture_buffer != nullptr)
            {
                outputs.emplace(0,
                                MlaBufferSlice { capture_buffer, { 0, 0 }, { num_tokens, cfg_.lm_cfg.hidden_size } });
            }
            const auto& layer_type = cfg_.lm_cfg.layer_types[layer_idx];
            if (layer_type == LayerType::LinearAttention && conv_prefix_tokens != 0)
            {
                const auto& linear = get_linear_attn_cfg();
                const uint8_t port = 1 + (cfg_.pipeline_cfg.quantize_embeddings && layer_idx == 0);
                inputs.emplace(port,
                               MlaBufferSlice { &get_buffer(fmt::format("linear_conv_prefix_states_l{}", layer_idx)),
                                                { static_cast<uint32_t>(conv_prefix_tokens - 1), 0 },
                                                { linear.conv_kernel_dim - 1u, linear.get_conv_dim() } });
            }
            auto* input_overrides  = inputs.empty() ? nullptr : &inputs;
            auto* output_overrides = outputs.empty() ? nullptr : &outputs;
            if (is_attention_layer(layer_type))
            {
                if (!active_mask_type.has_value() || *active_mask_type != layer_type)
                {
                    MlaModelWithBuffer::run_queue();
                    upload_dflash_attention_mask(num_tokens, token_idx, layer_idx, false, scratch.attention_mask);
                    active_mask_type = layer_type;
                }
            }
            if (!is_attention_layer(layer_type) && layer_type != LayerType::LinearAttention)
            {
                throw std::runtime_error(
                    fmt::format("Unsupported DFlash target layer type: {}", get_layer_type_name(layer_type)));
            }
            LayerExecutor::queue_layer(
                *this, num_tokens, token_idx, layer_idx, input_scale, 0,
                { .input = input_overrides, .post_input = input_overrides, .output = output_overrides });

            layer_input = capture_buffer;
        }
        MlaModelWithBuffer::run_queue();

        const auto token_ids = argmax_lm_head_rows(num_tokens, num_tokens, input_ids.subspan(1));
        return { static_cast<uint16_t>(token_ids.size() - 1), token_ids.back() };
    }

    std::optional<std::vector<uint32_t>>
    LanguageModel::run_model_dflash_speculative_decoding(LanguageModel& draft_lm,
                                                         std::span<const uint32_t> input_token_ids,
                                                         uint16_t max_length,
                                                         ChronoTimer timer_ttft,
                                                         GenerationPerformanceResult* performance_result,
                                                         uint16_t stable_prefix_token_count)
    {
        const uint16_t block_size = cfg_.lm_cfg.get_single_num_tokens();
        if (input_token_ids.empty() || input_token_ids.size() >= max_length
            || input_token_ids.size() > cfg_.pipeline_cfg.max_num_tokens)
        {
            notify_cache_full();
            return std::nullopt;
        }

        const auto cancelled = [this] {
            return request_control_->is_cancelled();
        };

        // Find the shared reusable prefix and prefill the remaining prompt.
        init_state_checkpoint_capture(input_token_ids.size(), stable_prefix_token_count);
        uint16_t cached_tokens       = set_input_text_embeds(input_token_ids);
        uint16_t draft_cached_tokens = 0;
        while (draft_cached_tokens < input_token_ids.size()
               && draft_cached_tokens < draft_lm.active_cache_->cached_token_ids.size()
               && input_token_ids[draft_cached_tokens] == draft_lm.active_cache_->cached_token_ids[draft_cached_tokens])
        {
            ++draft_cached_tokens;
        }
        cached_tokens = prepare_state_checkpoints_for_prefill(std::min(cached_tokens, draft_cached_tokens));
        if (use_group_token_models_ && cached_tokens < input_token_ids.size())
        {
            const auto& offsets    = cfg_.pipeline_cfg.input_token_group_offsets.value();
            const auto next_offset = std::upper_bound(offsets.begin(), offsets.end(), cached_tokens);
            cached_tokens          = next_offset == offsets.begin() ? 0 : *std::prev(next_offset);
        }
        if (performance_result) { performance_result->cached_prompt_tokens = cached_tokens; }
        active_cache_->kv_cache_len          = cached_tokens;
        draft_lm.active_cache_->kv_cache_len = cached_tokens;

        const uint16_t prompt_len    = input_token_ids.size();
        const uint16_t prefill_width = use_group_token_models_ ? cfg_.pipeline_cfg.input_token_group_size : block_size;
        uint32_t anchor              = 0;
        if (cached_tokens == prompt_len)
        {
            anchor = cached_tokens < active_cache_->cached_token_ids.size() ?
                         active_cache_->cached_token_ids[cached_tokens] :
                         active_cache_->cached_first_generated_token;
        }
        for (uint16_t offset = cached_tokens; offset < prompt_len; offset += prefill_width)
        {
            const uint16_t valid = std::min<uint16_t>(prefill_width, prompt_len - offset);
            anchor               = run_model_once(prefill_width, offset, prompt_len, 0);
            if (cancelled())
            {
                notify_interrupt();
                return std::nullopt;
            }
            draft_lm.append_dflash_context(*this, prefill_width, offset, valid);
            if (valid < prefill_width && prefill_width != block_size && has_linear_attention_layers())
            {
                move_state_tail_for_decode(valid);
            }
        }
        if (cancelled())
        {
            notify_interrupt();
            return std::nullopt;
        }
        active_cache_->kv_cache_len          = prompt_len;
        draft_lm.active_cache_->kv_cache_len = prompt_len;
        active_cache_->cached_token_ids.assign(input_token_ids.begin(), input_token_ids.end());
        draft_lm.active_cache_->cached_token_ids             = active_cache_->cached_token_ids;
        active_cache_->cached_first_generated_token          = anchor;
        draft_lm.active_cache_->cached_first_generated_token = anchor;

        std::vector<uint32_t> output { anchor };
        const double first_duration = timer_ttft.stop();
        notify_first_token(anchor, first_duration);
        if (performance_result != nullptr)
        {
            performance_result->token_durations.push_back(first_duration);
            performance_result->generated_tokens = 1;
        }
        bool stopped    = request_control_->get_limits().stop_token_ids.contains(anchor);
        bool cache_full = false;
        auto& scratch   = workspace_->dflash;
        scratch.verify_input.resize(block_size);
        scratch.emitted.reserve(block_size);

        uint16_t conv_prefix_tokens = 0;
        while (!stopped && !cancelled() && output.size() + prompt_len < max_length)
        {
            if (active_cache_->kv_cache_len + block_size > cfg_.pipeline_cfg.max_num_tokens)
            {
                // A fixed-width DFlash package cannot safely run a partial final block.
                cache_full = true;
                break;
            }
            ChronoTimer iteration_timer(true);
            const uint16_t verify_start = active_cache_->kv_cache_len;
            const auto& proposals       = draft_lm.run_dflash_draft(*this, anchor, verify_start, scratch);
            if (cancelled()) { break; }
            auto& verify_input   = scratch.verify_input;
            verify_input.front() = anchor;
            std::copy(proposals.begin(), proposals.end(), verify_input.begin() + 1);
            const auto [accepted, bonus_token] =
                run_dflash_target_verify(verify_input, verify_start, conv_prefix_tokens, scratch);
            // GenerationTrace tests cancel here before verification results are committed.
            logger_->debug("DFlash target verification completed at position {}", verify_start);
            if (cancelled()) { break; }
            // Apply the stop token and output limit before advancing either model's KV.
            auto& emitted = scratch.emitted;
            emitted.assign(proposals.begin(), proposals.begin() + accepted);
            emitted.push_back(bonus_token);
            size_t produced = std::min<size_t>(emitted.size(), max_length - prompt_len - output.size());
            for (size_t index = 0; index < produced; ++index)
            {
                if (request_control_->get_limits().stop_token_ids.contains(emitted[index]))
                {
                    produced = index + 1;
                    stopped  = true;
                    break;
                }
            }
            const uint16_t committed_rows = static_cast<uint16_t>(produced);
            if (workspace_->checkpoints.enabled)
            {
                auto boundary =
                    std::upper_bound(cache_layout_->checkpoint_boundaries.begin(),
                                     cache_layout_->checkpoint_boundaries.end(), verify_start + committed_rows);
                if (boundary != cache_layout_->checkpoint_boundaries.begin())
                {
                    --boundary;
                    if (*boundary > verify_start) { save_dflash_state_checkpoint(*boundary, *boundary - verify_start); }
                }
            }
            if (cancelled()) { break; }
            commit_dflash_linear_state(committed_rows);
            conv_prefix_tokens                   = committed_rows;
            active_cache_->kv_cache_len          = verify_start + committed_rows;
            draft_lm.active_cache_->kv_cache_len = verify_start;
            draft_lm.append_dflash_context(*this, block_size, verify_start, committed_rows);
            // Emit the selected tokens after the KV updates succeed.
            const double duration = iteration_timer.stop();
            for (size_t index = 0; index < produced && !cancelled(); ++index)
            {
                const auto token = emitted[index];
                output.push_back(token);
                notify_new_token(token, duration / produced, index < accepted);
                if (performance_result != nullptr)
                {
                    performance_result->token_durations.push_back(duration / produced);
                    ++performance_result->generated_tokens;
                    if (index < accepted) { ++performance_result->accepted_draft_tokens.value(); }
                }
            }
            // Record the committed rows for prefix reuse.
            for (auto* model : { this, &draft_lm })
            {
                model->active_cache_->cached_token_ids.insert(model->active_cache_->cached_token_ids.end(),
                                                              verify_input.begin(),
                                                              verify_input.begin() + committed_rows);
            }
            active_cache_->cached_first_generated_token          = emitted[produced - 1];
            draft_lm.active_cache_->cached_first_generated_token = active_cache_->cached_first_generated_token;
            anchor                                               = emitted[produced - 1];
            if (produced < emitted.size()) { cache_full = true; }
        }

        if (cancelled())
        {
            notify_interrupt();
            return std::nullopt;
        }
        if (stopped) { notify_stop(); }
        else if (cache_full || prompt_len + output.size() >= max_length) { notify_cache_full(); }
        return output;
    }

} // namespace simaai::llima
