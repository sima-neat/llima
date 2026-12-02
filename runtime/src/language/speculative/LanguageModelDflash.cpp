#include <algorithm>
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

    namespace
    {

        bool IsAttention(LayerType layer_type)
        {
            return layer_type == LayerType::FullAttention || layer_type == LayerType::SlidingAttention;
        }


    } // namespace


    void LanguageModel::ValidateDflashPair(const LanguageModel& other) const
    {
        const auto& target_cfg = m_Cfg;
        const auto& draft_cfg  = other.m_Cfg;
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
        if (target.mask_token_id != draft.mask_token_id || draft.mask_token_id < 0 || static_cast<uint32_t>(draft.mask_token_id) >= target_cfg.lm_cfg.token_cfg.vocab_size)
        {
            throw std::invalid_argument("DFlash target and draft mask token IDs do not match");
        }
    }

    bool LanguageModel::CapturesDflashPrefill(uint16_t num_tokens) const
    {
        return m_Cfg.lm_cfg.IsDflash() && !m_Cfg.lm_cfg.speculative_decoding_cfg->is_draft
               && num_tokens == m_Cfg.pipeline_cfg.input_token_group_size;
    }

    MlaBuffer* LanguageModel::GetDflashHiddenBuffer(uint16_t num_tokens, uint8_t layer_idx)
    {
        const auto& layers = m_Cfg.lm_cfg.speculative_decoding_cfg->target_layer_ids;
        const auto  layer  = std::find(layers.begin(), layers.end(), layer_idx);
        return layer == layers.end() ? nullptr : &GetBuffer(fmt::format("dflash_target_hidden_n{}_{}", num_tokens, std::distance(layers.begin(), layer)));
    }

    void LanguageModel::ResolveDflashLinearState(uint16_t prefix_tokens)
    {
        auto           execution  = LayerExecutor::LockExecution();
        const uint16_t block_size = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash linear-state prefix length");
        }
        if (!HasLinearAttentionLayers() || m_Workspace->Dflash.ResolvedPrefix == prefix_tokens)
        {
            return;
        }
        if (prefix_tokens == 1)
        {
            m_Workspace->Dflash.ResolvedPrefix = prefix_tokens;
            return;
        }

        const uint32_t decay_row = prefix_tokens - 1;
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
             ++layer_idx)
        {
            if (m_Cfg.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention)
            {
                continue;
            }
            auto& model = m_Workspace->Stages.DflashStateResolver.at(
                LayerProgramKey { block_size, layer_idx });
            model.BindIfm(
                3,
                &GetBuffer(fmt::format("linear_delta_resolver_decay_mask_l{}",
                                       layer_idx)),
                { 0, decay_row, 0 });
            model.AddToQueue();
        }
        MlaModelWithBuffer::RunQueue();
        m_Workspace->Dflash.ResolvedPrefix = prefix_tokens;
    }

    void LanguageModel::CommitDflashLinearState(uint16_t prefix_tokens)
    {
        const uint16_t block_size = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash linear-state prefix length");
        }
        if (!HasLinearAttentionLayers())
        {
            return;
        }
        ResolveDflashLinearState(prefix_tokens);

        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
             ++layer_idx)
        {
            if (m_Cfg.lm_cfg.layer_types[layer_idx] != LayerType::LinearAttention)
            {
                continue;
            }

            auto& delta_state =
                GetBuffer(fmt::format("linear_delta_state_history_l{}", layer_idx));
            const auto delta_source_name =
                prefix_tokens == 1 ? fmt::format("linear_delta_state_history_alt_l{}", layer_idx) : fmt::format("linear_delta_resolver_output_l{}", layer_idx);
            auto& delta_source = GetBuffer(delta_source_name);
            // Workspace and slot allocations are interchangeable and must have the same size.
            delta_state.SwapStorage(delta_source);
        }
    }

    void LanguageModel::SaveDflashStateCheckpoint(uint16_t token_count,
                                                  uint16_t prefix_tokens)
    {
        const uint16_t block_size = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (prefix_tokens == 0 || prefix_tokens > block_size)
        {
            throw std::invalid_argument("Invalid DFlash checkpoint prefix length");
        }
        if (m_ActiveCache->CachedStates.empty())
        {
            return;
        }

        const auto checkpoint_slot =
            SelectStateCheckpointSlot(token_count, false);
        if (!checkpoint_slot.has_value())
        {
            return;
        }
        ResolveDflashLinearState(prefix_tokens);
        const uint32_t prefix_index = prefix_tokens - 1;
        for (auto& state : m_ActiveCache->CachedStates)
        {
            std::string           source_prefix;
            std::vector<uint32_t> source_begin;
            if (state.Layout.BufferNamePrefix == "linear_conv_cache_history_l")
            {
                source_prefix = "linear_conv_prefix_states_l";
                source_begin  = { prefix_index, 0 };
            }
            else if (state.Layout.BufferNamePrefix == "linear_delta_state_history_l")
            {
                source_prefix = prefix_tokens == 1 ? "linear_delta_state_history_alt_l" : "linear_delta_resolver_output_l";
                source_begin  = { 0, 0 };
            }
            else
            {
                throw std::runtime_error(
                    "Unsupported state family in DFlash checkpoint capture");
            }

            for (size_t layer_slot = 0; layer_slot < state.Layout.LayerIndices.size();
                 ++layer_slot)
            {
                const auto   layer_idx     = state.Layout.LayerIndices[layer_slot];
                auto&        source        = GetBuffer(fmt::format("{}{}", source_prefix, layer_idx));
                const size_t source_offset = source.GetBufAddrOffset(source_begin);
                source.InvalidateCache(source_offset, state.Layout.TailBytes);
                auto* source_ptr = reinterpret_cast<const uint8_t*>(
                    source.GetVirtualAddr());
                auto& snapshot = state.Checkpoints[layer_slot][*checkpoint_slot];
                snapshot.assign(source_ptr + source_offset, source_ptr + source_offset + state.Layout.TailBytes);
            }
        }
        m_ActiveCache->StateCheckpointPositions[*checkpoint_slot] = token_count;
    }

    void LanguageModel::UploadDflashAttentionMask(uint16_t                      num_tokens,
                                                  uint16_t                      token_idx,
                                                  uint8_t                       layer_idx,
                                                  bool                          bidirectional,
                                                  std::vector<Eigen::bfloat16>& mask)
    {
        const auto&    layer_type = m_Cfg.lm_cfg.layer_types.at(layer_idx);
        const uint16_t cache_begin =
            GetCacheTokenIdxBegin(num_tokens, token_idx, layer_type);
        const auto            cache_key       = GetCacheModelKey(num_tokens, token_idx, layer_idx);
        const uint16_t        aligned_context = cache_key.AlignedPosition + 1;
        const Eigen::bfloat16 neg_inf { -std::numeric_limits<float>::infinity() };
        mask.assign(static_cast<size_t>(num_tokens) * aligned_context, neg_inf);

        for (uint16_t query = 0; query < num_tokens; ++query)
        {
            const uint16_t query_position = token_idx + query;
            const uint16_t end            = bidirectional ? token_idx + num_tokens : static_cast<uint16_t>(query_position + 1);
            const uint16_t begin =
                layer_type == LayerType::SlidingAttention ? std::max<uint16_t>(
                                                                cache_begin,
                                                                end - std::min<uint16_t>(end, m_Cfg.lm_cfg.attn_cfg.sliding_window.value())) :
                                                            0;
            std::fill(mask.begin() + static_cast<size_t>(query) * aligned_context + begin - cache_begin,
                      mask.begin() + static_cast<size_t>(query) * aligned_context + end - cache_begin,
                      Eigen::bfloat16 { 0.0f });
        }
        GetBuffer("future_token_mask")
            .UploadRaw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
    }

    void LanguageModel::AppendDflashContext(LanguageModel& target_lm,
                                            uint16_t       num_tokens,
                                            uint16_t       token_idx,
                                            uint16_t       valid_tokens)
    {
        auto       execution = LayerExecutor::LockExecution();
        const auto expected =
            m_Cfg.lm_cfg.speculative_decoding_cfg.value().target_layer_ids.size();
        if (token_idx + num_tokens > m_Cfg.pipeline_cfg.max_num_tokens)
        {
            throw std::runtime_error("DFlash context write exceeds the draft cache");
        }

        auto& fc_model = m_Workspace->Stages.Fc.at(num_tokens);
        for (size_t index = 0; index < expected; ++index)
        {
            fc_model.BindIfm(
                static_cast<uint8_t>(index),
                &target_lm.GetBuffer(fmt::format(
                    "dflash_target_hidden_n{}_{}",
                    num_tokens,
                    index)),
                { 0, 0 });
        }
        fc_model.AddToQueue();

        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
             ++layer_idx)
        {
            const auto& layer_type = m_Cfg.lm_cfg.layer_types[layer_idx];
            const char* freq_prefix =
                layer_type == LayerType::SlidingAttention ? "local" : "global";
            auto& model = m_Workspace->Stages.DflashContext.at(
                LayerProgramKey { num_tokens, layer_idx });
            model.BindIfm(1, &GetBuffer(fmt::format("{}_freq_real", freq_prefix)), { token_idx, 0 });
            model.BindIfm(2, &GetBuffer(fmt::format("{}_freq_imag", freq_prefix)), { token_idx, 0 });
            uint8_t output  = 0;
            auto    bind_kv = [&](const char* kind) {
                auto& buffer = GetBuffer(fmt::format("cache_{}_l{}", kind, layer_idx));
                if (m_Cfg.pipeline_cfg.use_strided_kv_cache)
                {
                    model.BindOfm(output++, &buffer, { 0, token_idx, 0 });
                }
                else
                {
                    model.BindOfm(output++, &buffer, { token_idx, 0 });
                }
            };
            bind_kv("key");
            if (m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                model.BindOfm(
                    output++,
                    &GetBuffer(fmt::format("cache_key_scale_l{}", layer_idx)),
                    { 0, token_idx, 0 });
            }
            bind_kv("val");
            if (m_Cfg.pipeline_cfg.quantize_kv_cache)
            {
                model.BindOfm(
                    output,
                    &GetBuffer(fmt::format("cache_val_scale_l{}", layer_idx)),
                    { 0, token_idx, 0 });
            }
            model.AddToQueue();
        }
        MlaModelWithBuffer::RunQueue();
        m_ActiveCache->KvCacheLen = token_idx + valid_tokens;
    }

    const std::vector<uint32_t>& LanguageModel::RunDflashDraft(
        LanguageModel& target_lm,
        uint32_t       anchor_token,
        uint16_t       token_idx,
        DflashScratch& scratch)
    {
        auto           execution   = LayerExecutor::LockExecution();
        const uint16_t num_tokens  = m_Cfg.lm_cfg.GetSingleNumTokens();
        const uint32_t hidden_size = m_Cfg.lm_cfg.hidden_size;
        const auto     mask_token =
            m_Cfg.lm_cfg.speculative_decoding_cfg.value().mask_token_id;
        auto& input_ids = scratch.DraftInputIds;
        input_ids.assign(num_tokens, static_cast<uint32_t>(mask_token));
        input_ids.front() = anchor_token;

        const auto embedding   = LayerExecutor::StageTokens(*this, target_lm, input_ids, num_tokens);
        auto&      input       = *embedding.Values;
        auto*      input_scale = embedding.Scales;

        std::optional<LayerType> active_mask_type;
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
             ++layer_idx)
        {
            const auto& layer_type    = m_Cfg.lm_cfg.layer_types[layer_idx];
            const bool  bidirectional = layer_type == LayerType::FullAttention;
            if (!active_mask_type.has_value() || *active_mask_type != layer_type)
            {
                MlaModelWithBuffer::RunQueue();
                UploadDflashAttentionMask(num_tokens, token_idx, layer_idx, bidirectional, scratch.AttentionMask);
                active_mask_type = layer_type;
            }
            std::map<uint8_t, MlaBufferSlice> pre_inputs;
            if (layer_idx == 0)
            {
                pre_inputs.emplace(0, MlaBufferSlice { &input, { 0, 0 }, { num_tokens, hidden_size } });
            }
            LayerExecutor::QueueLayer(*this, num_tokens, token_idx, layer_idx, input_scale, 0, { .Input = &pre_inputs, .PostInput = layer_idx == 0 ? &pre_inputs : nullptr });
        }
        MlaModelWithBuffer::RunQueue();

        auto& proposals = scratch.Proposals;
        proposals.resize(num_tokens - 1);
        auto& views = scratch.LogitViews;
        PrepareLmHeadLogitViews(num_tokens, proposals.size(), views);
        for (const auto& view : views)
        {
            view.Buffer->InvalidateCache();
        }

#pragma omp parallel for schedule(static)
        for (int row = 0; row < static_cast<int>(proposals.size()); ++row)
        {
            proposals[row] = ArgmaxLmHeadRow(views, row);
        }

        // Drop the noisy block. The next accepted target context overwrites its rows.
        m_ActiveCache->KvCacheLen = token_idx;
        return proposals;
    }

    std::pair<uint16_t, uint32_t>
    LanguageModel::RunDflashTargetVerify(std::span<const uint32_t> input_ids,
                                         uint16_t                  token_idx,
                                         uint16_t                  conv_prefix_tokens,
                                         DflashScratch&            scratch)
    {
        auto           execution  = LayerExecutor::LockExecution();
        const uint16_t num_tokens = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (input_ids.size() != num_tokens)
        {
            throw std::invalid_argument(
                "DFlash verification input must match the block size");
        }
        m_Workspace->Dflash.ResolvedPrefix = 0;
        const auto embedding               = LayerExecutor::StageTokens(*this, *this, input_ids, num_tokens);
        auto&      input                   = *embedding.Values;
        auto*      input_scale             = embedding.Scales;

        MlaBuffer*               layer_input = nullptr;
        std::optional<LayerType> active_mask_type;
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers;
             ++layer_idx)
        {
            std::map<uint8_t, MlaBufferSlice> inputs;
            if (layer_idx == 0)
            {
                inputs.emplace(0, MlaBufferSlice { &input, { 0, 0 }, { num_tokens, m_Cfg.lm_cfg.hidden_size } });
            }
            else if (layer_input != nullptr)
            {
                inputs.emplace(0, MlaBufferSlice { layer_input, { 0, 0 }, { num_tokens, m_Cfg.lm_cfg.hidden_size } });
            }
            MlaBuffer*                        capture_buffer = GetDflashHiddenBuffer(num_tokens, layer_idx);
            std::map<uint8_t, MlaBufferSlice> outputs;
            if (capture_buffer != nullptr)
            {
                outputs.emplace(0, MlaBufferSlice { capture_buffer, { 0, 0 }, { num_tokens, m_Cfg.lm_cfg.hidden_size } });
            }
            const auto& layer_type = m_Cfg.lm_cfg.layer_types[layer_idx];
            if (layer_type == LayerType::LinearAttention && conv_prefix_tokens != 0)
            {
                const auto&   linear = GetLinearAttnCfg();
                const uint8_t port   = 1 + (m_Cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0);
                inputs.emplace(port, MlaBufferSlice { &GetBuffer(fmt::format("linear_conv_prefix_states_l{}", layer_idx)), { static_cast<uint32_t>(conv_prefix_tokens - 1), 0 }, { linear.conv_kernel_dim - 1u, linear.GetConvDim() } });
            }
            auto* input_overrides  = inputs.empty() ? nullptr : &inputs;
            auto* output_overrides = outputs.empty() ? nullptr : &outputs;
            if (IsAttention(layer_type))
            {
                if (!active_mask_type.has_value() || *active_mask_type != layer_type)
                {
                    MlaModelWithBuffer::RunQueue();
                    UploadDflashAttentionMask(num_tokens, token_idx, layer_idx, false, scratch.AttentionMask);
                    active_mask_type = layer_type;
                }
            }
            if (!IsAttention(layer_type) && layer_type != LayerType::LinearAttention)
            {
                throw std::runtime_error(fmt::format("Unsupported DFlash target layer type: {}", GetLayerTypeName(layer_type)));
            }
            LayerExecutor::QueueLayer(*this, num_tokens, token_idx, layer_idx, input_scale, 0, { .Input = input_overrides, .PostInput = input_overrides, .Output = output_overrides });

            layer_input = capture_buffer;
        }
        MlaModelWithBuffer::RunQueue();

        const auto token_ids = ArgmaxLmHeadRows(num_tokens, num_tokens, input_ids.subspan(1));
        return { static_cast<uint16_t>(token_ids.size() - 1), token_ids.back() };
    }

    std::optional<std::vector<uint32_t>>
    LanguageModel::RunModelDflashSpeculativeDecoding(
        LanguageModel&               draft_lm,
        std::span<const uint32_t>    input_token_ids,
        uint16_t                     max_length,
        ChronoTimer                  timer_ttft,
        GenerationPerformanceResult* performance_result,
        uint16_t                     stable_prefix_token_count)
    {
        const uint16_t block_size = m_Cfg.lm_cfg.GetSingleNumTokens();
        if (input_token_ids.empty() || input_token_ids.size() >= max_length || input_token_ids.size() > m_Cfg.pipeline_cfg.max_num_tokens)
        {
            NotifyCacheFull();
            return std::nullopt;
        }

        const auto cancelled = [this] {
            return m_RequestControl->IsCancelled();
        };

        // Find the shared reusable prefix and prefill the remaining prompt.
        InitStateCheckpointCapture(input_token_ids.size(), stable_prefix_token_count);
        uint16_t cached_tokens       = SetInputTextEmbeds(input_token_ids);
        uint16_t draft_cached_tokens = 0;
        while (draft_cached_tokens < input_token_ids.size() && draft_cached_tokens < draft_lm.m_ActiveCache->CachedTokenIds.size() && input_token_ids[draft_cached_tokens] == draft_lm.m_ActiveCache->CachedTokenIds[draft_cached_tokens])
        {
            ++draft_cached_tokens;
        }
        cached_tokens = PrepareStateCheckpointsForPrefill(
            std::min(cached_tokens, draft_cached_tokens));
        if (m_UseGroupTokenModels && cached_tokens < input_token_ids.size())
        {
            const auto& offsets = m_Cfg.pipeline_cfg.input_token_group_offsets.value();
            const auto  next_offset =
                std::upper_bound(offsets.begin(), offsets.end(), cached_tokens);
            cached_tokens = next_offset == offsets.begin() ? 0 : *std::prev(next_offset);
        }
        if (performance_result)
        {
            performance_result->CachedPromptTokens = cached_tokens;
        }
        m_ActiveCache->KvCacheLen          = cached_tokens;
        draft_lm.m_ActiveCache->KvCacheLen = cached_tokens;

        const uint16_t prompt_len = input_token_ids.size();
        const uint16_t prefill_width =
            m_UseGroupTokenModels ? m_Cfg.pipeline_cfg.input_token_group_size : block_size;
        uint32_t anchor = 0;
        if (cached_tokens == prompt_len)
        {
            anchor = cached_tokens < m_ActiveCache->CachedTokenIds.size() ? m_ActiveCache->CachedTokenIds[cached_tokens] : m_ActiveCache->CachedFirstGeneratedToken;
        }
        for (uint16_t offset = cached_tokens; offset < prompt_len;
             offset += prefill_width)
        {
            const uint16_t valid =
                std::min<uint16_t>(prefill_width, prompt_len - offset);
            anchor = RunModelOnce(prefill_width, offset, prompt_len, 0);
            if (cancelled())
            {
                NotifyInterrupt();
                return std::nullopt;
            }
            draft_lm.AppendDflashContext(*this, prefill_width, offset, valid);
            if (valid < prefill_width && prefill_width != block_size && HasLinearAttentionLayers())
            {
                MoveStateTailForDecode(valid);
            }
        }
        if (cancelled())
        {
            NotifyInterrupt();
            return std::nullopt;
        }
        m_ActiveCache->KvCacheLen          = prompt_len;
        draft_lm.m_ActiveCache->KvCacheLen = prompt_len;
        m_ActiveCache->CachedTokenIds.assign(input_token_ids.begin(), input_token_ids.end());
        draft_lm.m_ActiveCache->CachedTokenIds            = m_ActiveCache->CachedTokenIds;
        m_ActiveCache->CachedFirstGeneratedToken          = anchor;
        draft_lm.m_ActiveCache->CachedFirstGeneratedToken = anchor;

        std::vector<uint32_t> output { anchor };
        const double          first_duration = timer_ttft.Stop();
        NotifyFirstToken(anchor, first_duration);
        if (performance_result != nullptr)
        {
            performance_result->TokenDurations.push_back(first_duration);
            performance_result->GeneratedTokens = 1;
        }
        bool  stopped    = m_RequestControl->GetLimits().StopTokenIds.contains(anchor);
        bool  cache_full = false;
        auto& scratch    = m_Workspace->Dflash;
        scratch.VerifyInput.resize(block_size);
        scratch.Emitted.reserve(block_size);

        uint16_t conv_prefix_tokens = 0;
        while (!stopped && !cancelled() && output.size() + prompt_len < max_length)
        {
            if (m_ActiveCache->KvCacheLen + block_size > m_Cfg.pipeline_cfg.max_num_tokens)
            {
                // A fixed-width DFlash package cannot safely run a partial final block.
                cache_full = true;
                break;
            }
            ChronoTimer    iteration_timer(true);
            const uint16_t verify_start = m_ActiveCache->KvCacheLen;
            const auto&    proposals =
                draft_lm.RunDflashDraft(*this, anchor, verify_start, scratch);
            if (cancelled())
            {
                break;
            }
            auto& verify_input   = scratch.VerifyInput;
            verify_input.front() = anchor;
            std::copy(proposals.begin(), proposals.end(), verify_input.begin() + 1);
            const auto [accepted, bonus_token] =
                RunDflashTargetVerify(verify_input, verify_start, conv_prefix_tokens, scratch);
            // GenerationTrace tests cancel here before verification results are committed.
            m_Logger->debug("DFlash target verification completed at position {}", verify_start);
            if (cancelled())
            {
                break;
            }
            // Apply the stop token and output limit before advancing either model's KV.
            auto& emitted = scratch.Emitted;
            emitted.assign(proposals.begin(), proposals.begin() + accepted);
            emitted.push_back(bonus_token);
            size_t produced = std::min<size_t>(
                emitted.size(),
                max_length - prompt_len - output.size());
            for (size_t index = 0; index < produced; ++index)
            {
                if (m_RequestControl->GetLimits().StopTokenIds.contains(emitted[index]))
                {
                    produced = index + 1;
                    stopped  = true;
                    break;
                }
            }
            const uint16_t committed_rows = static_cast<uint16_t>(produced);
            if (m_Workspace->Checkpoints.Enabled)
            {
                auto boundary = std::upper_bound(m_CacheLayout->CheckpointBoundaries.begin(),
                                                 m_CacheLayout->CheckpointBoundaries.end(),
                                                 verify_start + committed_rows);
                if (boundary != m_CacheLayout->CheckpointBoundaries.begin())
                {
                    --boundary;
                    if (*boundary > verify_start)
                    {
                        SaveDflashStateCheckpoint(*boundary, *boundary - verify_start);
                    }
                }
            }
            if (cancelled())
            {
                break;
            }
            CommitDflashLinearState(committed_rows);
            conv_prefix_tokens                 = committed_rows;
            m_ActiveCache->KvCacheLen          = verify_start + committed_rows;
            draft_lm.m_ActiveCache->KvCacheLen = verify_start;
            draft_lm.AppendDflashContext(*this, block_size, verify_start, committed_rows);
            // Emit the selected tokens after the KV updates succeed.
            const double duration = iteration_timer.Stop();
            for (size_t index = 0; index < produced && !cancelled(); ++index)
            {
                const auto token = emitted[index];
                output.push_back(token);
                NotifyNewToken(token, duration / produced, index < accepted);
                if (performance_result != nullptr)
                {
                    performance_result->TokenDurations.push_back(duration / produced);
                    ++performance_result->GeneratedTokens;
                    if (index < accepted)
                    {
                        ++performance_result->AcceptedDraftTokens.value();
                    }
                }
            }
            // Record the committed rows for prefix reuse.
            for (auto* model : { this, &draft_lm })
            {
                model->m_ActiveCache->CachedTokenIds.insert(model->m_ActiveCache->CachedTokenIds.end(), verify_input.begin(), verify_input.begin() + committed_rows);
            }
            m_ActiveCache->CachedFirstGeneratedToken          = emitted[produced - 1];
            draft_lm.m_ActiveCache->CachedFirstGeneratedToken = m_ActiveCache->CachedFirstGeneratedToken;
            anchor                                            = emitted[produced - 1];
            if (produced < emitted.size())
            {
                cache_full = true;
            }
        }

        if (cancelled())
        {
            NotifyInterrupt();
            return std::nullopt;
        }
        if (stopped)
        {
            NotifyStop();
        }
        else if (cache_full || prompt_len + output.size() >= max_length)
        {
            NotifyCacheFull();
        }
        return output;
    }

} // namespace simaai::llima
