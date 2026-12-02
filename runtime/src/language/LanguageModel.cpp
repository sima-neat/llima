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
#include "language/speculative/EagleHelpers.hpp"


namespace simaai::llima
{

    LanguageModel::~LanguageModel()
    {
        Finalize();
    }

    void LanguageModel::StopModel()
    {
        m_RequestControl->Interrupts.fetch_add(1, std::memory_order_relaxed);
    }

    const std::set<uint32_t>& LanguageModel::GetStopTokenIds() const
    {
        return m_RequestControl->GetLimits().StopTokenIds;
    }

    void LanguageModel::SetKvCacheLen(uint16_t len)
    {
        m_ActiveCache->KvCacheLen = len;
    }


    LanguageModel::LanguageModel(
        const std::filesystem::path&  model_path,
        std::set<uint32_t>            stop_token_ids,
        std::optional<uint32_t>       image_token_id,
        std::optional<uint32_t>       pad_token_id,
        TextStreamer&                 text_streamer,
        std::shared_ptr<FileProvider> file_provider,
        size_t                        max_cache_slots) :
        m_Assets(LanguageAssets::Acquire(model_path, std::move(file_provider))),
        m_Cfg(m_Assets->Cfg),
        m_ElfDir(m_Assets->Package->ElfDir),
        m_DevkitDir(m_Assets->Package->DevkitDir),
        m_Files(m_Assets->Package->Files),
        m_Logger(m_Assets->Package->Logger),
        m_CacheLayout(std::make_unique<CacheLayout>()),
        m_CacheSlots(1),

        m_CacheIds(m_Cfg.lm_cfg.IsSpeculativeDraft() ? std::nullopt : std::optional<CacheSlots>(std::in_place, max_cache_slots)),
        m_Workspace(std::make_unique<LanguageWorkspace>()),
        m_RequestControl(std::make_unique<RequestControl>(std::move(stop_token_ids),
                                                          m_Cfg.pipeline_cfg.max_num_tokens,
                                                          text_streamer)),
        m_ImageTokenId(image_token_id),
        m_PadTokenId(pad_token_id)
    {
        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        if (m_Cfg.pipeline_cfg.max_num_tokens == 0
            || m_Cfg.pipeline_cfg.max_num_tokens % MaxNumTokensAlignment)
        {
            throw std::runtime_error(
                "max_num_tokens must be a positive multiple of 1024");
        }
        if (m_Cfg.lm_cfg.IsSpecDecode()
            && m_Cfg.lm_cfg.speculative_decoding_cfg.value().IsEagle3()
            && m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            throw std::runtime_error(
                "EAGLE3 speculative decoding does not support sliding-window attention");
        }

        m_UseGroupTokenModels = (m_Cfg.pipeline_cfg.input_token_group_offsets.has_value()
                                 && !m_Cfg.pipeline_cfg.input_token_group_offsets.value().empty()
                                 // Gemma4 MTP assistants only execute their speculative-width path. Their
                                 // serialized pipeline config retains target group offsets, but the compiler
                                 // intentionally does not emit grouped assistant pre/cache/post models.
                                 && !m_Cfg.lm_cfg.IsGemma4MtpDraft());
        // The compiler emits logits for all drafts and MTP targets, regardless of return_logits.
        m_LmHeadReturnsLogits = m_Cfg.lm_cfg.lm_head_num_splits != 1
                                || m_Cfg.pipeline_cfg.return_logits || m_Cfg.lm_cfg.IsSpeculativeDraft()
                                || m_Cfg.lm_cfg.IsGemma4MtpTarget();

        Initialize();
        m_Workspace->PublishBufferBytes();
    }


    void LanguageModel::Initialize()
    {
        m_Logger->info("Language model initialize starting ...");
        m_Assets->PrepareEmbeddings();
        DefineBuffers();
        InitCacheLayout();
        m_CacheSlots.front() = std::make_unique<SequenceCache>(*m_CacheLayout);
        m_ActiveCache        = m_CacheSlots.front().get();
        InitAttentionBindings();
        for (auto* buffers : { &m_Assets->Buffers, &m_Workspace->Buffers })
        {
            for (auto& [name, buffer] : *buffers)
            {
                buffer.TryAllocate();
            }
        }

        // Define and load the models in parallel.
        DefineModels();
        MlaModelWithBuffer::LoadAllModels(m_ElfDir / m_Cfg.language_model_name, m_Files.get());

        // Resolve the MoE host round-trip handles once (buffers allocated above).
        if (m_Cfg.lm_cfg.IsMoe())
        {
            InitMoeHostCache();
        }

        m_Assets->Load();

        GetBuffer("global_freq_real").Upload(m_Assets->GlobalFreqHost.Re.data());
        GetBuffer("global_freq_imag").Upload(m_Assets->GlobalFreqHost.Im.data());
        if (m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            GetBuffer("local_freq_real").Upload(m_Assets->LocalFreqHost.Re.data());
            GetBuffer("local_freq_imag").Upload(m_Assets->LocalFreqHost.Im.data());
        }

        // Upload the future token mask.
        const uint16_t max_future_token_mask_size = GetMaxFutureTokenMaskSize();
        if (max_future_token_mask_size > 1)
        {
            std::vector<Eigen::bfloat16> future_token_mask(
                max_future_token_mask_size - 1,
                std::numeric_limits<Eigen::bfloat16>::lowest());
            MlaBuffer& future_token_mask_buf = GetBuffer("future_token_mask");
            future_token_mask_buf.Clear();
            // The pointwise Gemma4 MTP draft has exactly one max_num_tokens-wide
            // mask row, with no legacy tail space. Its runtime mask is populated
            // immediately before every draft execution.
            if (!m_Cfg.lm_cfg.IsGemma4MtpDraft())
            {
                future_token_mask_buf.UploadRaw(
                    future_token_mask.data(),
                    m_Cfg.pipeline_cfg.max_num_tokens * 2,
                    future_token_mask.size() * 2);
            }
        }
        m_Logger->info("Language model initialize completed");
    }

    bool LanguageModel::HasLinearAttentionLayers() const
    {
        return std::find(
                   m_Cfg.lm_cfg.layer_types.begin(),
                   m_Cfg.lm_cfg.layer_types.end(),
                   LayerType::LinearAttention)
               != m_Cfg.lm_cfg.layer_types.end();
    }


    const LinearAttentionConfig& LanguageModel::GetLinearAttnCfg() const
    {
        if (!m_Cfg.lm_cfg.linear_attn_cfg.has_value())
        {
            throw std::runtime_error("linear_attention layers require linear_attn_cfg");
        }
        const auto& linear_cfg = m_Cfg.lm_cfg.linear_attn_cfg.value();
        if (linear_cfg.conv_kernel_dim <= 1)
        {
            throw std::runtime_error("linear_attn_cfg.conv_kernel_dim must be greater than 1");
        }
        return linear_cfg;
    }


    std::optional<std::vector<uint32_t>> LanguageModel::RunModel(
        std::span<const uint32_t> input_token_ids,
        const TokenRunOptions&    options,
        LanguageModel*            draft)
    {
        if (options.Stop.stop_requested())
        {
            if (options.Performance)
            {
                *options.Performance = {};
            }
            return std::nullopt;
        }
        RequestScope request(*this, draft, {}, options.Stop);
        request.Start();
        CreateInputBuffers(input_token_ids);
        auto output = GenerateTokens(request, input_token_ids, options.MaxTotalTokens, std::nullopt, options.Performance, 0);
        request.Finish(options.Performance);
        return request.IsCancelled() ? std::nullopt : output;
    }

    std::optional<std::vector<uint32_t>> LanguageModel::GenerateTokens(
        RequestScope&                request,
        std::span<const uint32_t>    ids,
        std::optional<uint16_t>      limit,
        std::optional<ChronoTimer>   timer,
        GenerationPerformanceResult* performance,
        uint16_t                     stable_prefix)
    {
        if (request.IsCancelled())
        {
            if (performance)
            {
                *performance = {};
            }
            return std::nullopt;
        }
        auto& state      = m_RequestControl->RequireActiveRequest();
        auto& max_tokens = state.Limits.MaxNumTokens;
        if (limit)
        {
            max_tokens = std::min(*limit, m_Cfg.pipeline_cfg.max_num_tokens);
        }
        auto* draft = request.GetDraft();
        if (!draft)
        {
            return RunModelOrdinary(ids, timer, stable_prefix, performance);
        }
        draft->m_RequestControl->RequireActiveRequest();
        if (performance)
        {
            *performance                     = {};
            performance->AcceptedDraftTokens = 0;
        }
        if (!timer)
        {
            timer.emplace(true);
        }
        const auto& spec = *m_Cfg.lm_cfg.speculative_decoding_cfg;
        if (spec.IsGemma4Mtp())
        {
            return RunModelGemma4Mtp(*draft, ids, max_tokens, *timer, performance);
        }
        if (spec.IsDflash())
        {
            return RunModelDflashSpeculativeDecoding(*draft, ids, max_tokens, *timer, performance, stable_prefix);
        }
        return RunModelEagle3SpeculativeDecoding(*draft, ids, max_tokens, *timer, performance);
    }

    std::optional<std::vector<uint32_t>> LanguageModel::RunModelOrdinary(
        std::span<const uint32_t>    input_token_ids,
        std::optional<ChronoTimer>   timer_ttft,
        uint16_t                     stable_prefix_token_count,
        GenerationPerformanceResult* performance)
    {
        m_RequestControl->RequireActiveRequest();
        if (performance)
        {
            *performance = {};
        }
        auto* durations = performance ? &performance->TokenDurations : nullptr;

        std::optional<std::vector<uint32_t>> output_token_ids {};

        // If the input is already greater than the cache size, no need to run the model.
        if (input_token_ids.size() > m_RequestControl->GetLimits().MaxNumTokens)
        {
            NotifyCacheFull();
            output_token_ids = std::vector<uint32_t>();
        }
        else
        {
            InitStateCheckpointCapture(input_token_ids.size(), stable_prefix_token_count);

            // Create input embeds from input token ids and image embeds.
            auto num_cached_tokens = SetInputTextEmbeds(input_token_ids);

            // Prefill.
            auto       token_id              = Prefill(input_token_ids, num_cached_tokens, timer_ttft, durations, performance ? &performance->CachedPromptTokens : nullptr);
            const auto output_token_id_begin = input_token_ids.size();
            if (m_RequestControl->IsCancelled())
            {
                return std::nullopt;
            }
            if (input_token_ids.size() == m_RequestControl->GetLimits().MaxNumTokens)
            {
                NotifyCacheFull();
                output_token_ids = std::vector<uint32_t>();
            }
            else if (m_RequestControl->GetLimits().StopTokenIds.contains(token_id))
            {
                NotifyStop();
                output_token_ids = std::vector<uint32_t> { token_id };
            }
            else
            {
                // Decode.
                Decode(input_token_ids.size(), token_id, durations);
                output_token_ids = std::vector<uint32_t>(
                    m_ActiveCache->CachedTokenIds.begin() + output_token_id_begin,
                    m_ActiveCache->CachedTokenIds.end());
            }
        }

        if (performance)
        {
            performance->GeneratedTokens = durations->size();
        }
        return output_token_ids;
    }


    bool LanguageModel::IsPairedWith(const LanguageModel& draft) const
    {
        return this != &draft && m_Workspace->SpeculativePair && m_Workspace->SpeculativePair == draft.m_Workspace->SpeculativePair;
    }

    void LanguageModel::AttachDraft(LanguageModel& draft_lm)
    {
        std::lock_guard lock(RuntimeContext::GetInstance().ExecutionMutex);
        if (!IsPairedWith(draft_lm))
        {
            CommitPair(draft_lm, ValidatePair(draft_lm));
        }
    }

    std::vector<uint8_t> LanguageModel::ValidatePair(const LanguageModel& draft_lm) const
    {
        if (m_RequestControl->Active || draft_lm.m_RequestControl->Active)
        {
            throw std::logic_error("Cannot change the target/draft pair during generation");
        }
        if (!m_Cfg.lm_cfg.speculative_decoding_cfg || !draft_lm.m_Cfg.lm_cfg.speculative_decoding_cfg)
        {
            throw std::invalid_argument("Both models must contain speculative-decoding configuration");
        }
        const auto& target = *m_Cfg.lm_cfg.speculative_decoding_cfg;
        const auto& draft  = *draft_lm.m_Cfg.lm_cfg.speculative_decoding_cfg;
        if (target.is_draft || !draft.is_draft)
        {
            throw std::invalid_argument("Speculative decoding requires a target paired with a draft");
        }
        if (target.method != draft.method)
        {
            throw std::invalid_argument("Target and draft speculative methods do not match");
        }

        if (target.IsGemma4Mtp())
        {
            return ValidateMtpPair(draft_lm);
        }
        else
        {
            if (m_Cfg.lm_cfg.hidden_size != draft_lm.m_Cfg.lm_cfg.hidden_size || m_Cfg.lm_cfg.token_cfg.vocab_size != draft_lm.m_Cfg.lm_cfg.token_cfg.vocab_size)
            {
                throw std::invalid_argument("Target and draft hidden or vocabulary sizes do not match");
            }
            if (target.method == "dflash")
            {
                ValidateDflashPair(draft_lm);
            }
            else if (target.IsEagle3())
            {
                ValidateEagle3Target();
            }
            else
            {
                throw std::invalid_argument("Unsupported speculative-decoding method: " + target.method);
            }
        }
        return {};
    }

    void LanguageModel::CommitPair(LanguageModel& draft_lm, std::vector<uint8_t> mtp_layers)
    {
        auto pair = std::make_shared<LanguageWorkspace::SpeculativePairTag>();
        InvalidateAllPromptReuse();
        draft_lm.InvalidateAllPromptReuse();
        m_Workspace->Gemma4Mtp.TargetKvLayers = std::move(mtp_layers);
        m_Workspace->SpeculativePair          = pair;
        draft_lm.m_Workspace->SpeculativePair = std::move(pair);
    }

    uint32_t LanguageModel::Prefill(
        std::span<const uint32_t>  input_token_ids,
        uint16_t                   num_cached_tokens,
        std::optional<ChronoTimer> timer_ttft,
        std::vector<double>*       durations,
        uint32_t*                  cached_prompt_tokens)
    {
        m_RequestControl->RequireActiveRequest();
        if (UsesPerLayerInputs())
        {
            m_Workspace->PromptPerLayerTokenIds = GetPerLayerTokenIds(input_token_ids);
        }
        if (!timer_ttft.has_value())
        {
            timer_ttft = ChronoTimer { true };
        }
        const uint16_t num_input_tokens = input_token_ids.size();
        const uint16_t group_size       = m_Cfg.pipeline_cfg.input_token_group_size;
        uint16_t       token_idx {};
        uint32_t       next_token_id {};
        uint16_t       last_group_valid_tokens = 0;
        num_cached_tokens                      = PrepareStateCheckpointsForPrefill(num_cached_tokens);

        if (num_input_tokens == num_cached_tokens)
        {
            if (cached_prompt_tokens)
            {
                *cached_prompt_tokens = num_cached_tokens;
            }
            // All input tokens are already cached.
            if (num_cached_tokens < m_ActiveCache->CachedTokenIds.size())
            {
                next_token_id = m_ActiveCache->CachedTokenIds[num_cached_tokens];
            }
            else
            {
                next_token_id = m_ActiveCache->CachedFirstGeneratedToken;
            }
        }
        else if (m_UseGroupTokenModels)
        {
            const auto& offsets    = m_Cfg.pipeline_cfg.input_token_group_offsets.value();
            const auto& num_tokens = m_Cfg.pipeline_cfg.input_token_group_size;
            auto        it         = offsets.end();
            while (it != offsets.begin())
            {
                --it;
                token_idx = *it;
                if (*it > num_cached_tokens)
                {
                    continue;
                }
                if (token_idx <= num_cached_tokens && token_idx + num_tokens > num_cached_tokens)
                {
                    break;
                }
                // Number of cached tokens are greater than the supported group offsets.
                token_idx = num_cached_tokens;
                it        = offsets.end();
                break;
            }

            if (cached_prompt_tokens)
            {
                *cached_prompt_tokens = token_idx;
            }
            while (token_idx < num_input_tokens)
            {
                if (it != offsets.end())
                {
                    assert(token_idx >= *it && token_idx < *it + num_tokens);
                    token_idx               = *it;
                    last_group_valid_tokens = std::min(
                                                  num_input_tokens,
                                                  static_cast<uint16_t>(token_idx + num_tokens))
                                              - token_idx;
                    if (UsesPerLayerInputs())
                    {
                        ComputeAndUploadPerLayerInputsPrefill(
                            num_tokens,
                            token_idx,
                            num_input_tokens);
                    }
                    next_token_id = RunModelOnce(num_tokens, token_idx, num_input_tokens, 0);
                    ++it;
                    token_idx += num_tokens;
                }
                else
                {
                    if (UsesPerLayerInputs())
                    {
                        ComputeAndUploadPerLayerInputsPrefill(1, token_idx, num_input_tokens);
                    }
                    next_token_id = RunModelOnce(1, token_idx, num_input_tokens, 0);
                    token_idx += 1;
                }
                if (m_RequestControl->IsCancelled())
                {
                    if (!m_Cfg.lm_cfg.IsGemma4MtpTarget())
                    {
                        NotifyInterrupt();
                    }
                    return next_token_id;
                }
            }
            if (!m_ActiveCache->CachedStates.empty()
                && last_group_valid_tokens > 0
                && last_group_valid_tokens < group_size)
            {
                MoveStateTailForDecode(last_group_valid_tokens);
            }
        }
        else
        {
            if (cached_prompt_tokens)
            {
                *cached_prompt_tokens = num_cached_tokens;
            }
            for (token_idx = num_cached_tokens; token_idx < num_input_tokens; ++token_idx)
            {
                if (UsesPerLayerInputs())
                {
                    ComputeAndUploadPerLayerInputsPrefill(1, token_idx, num_input_tokens);
                }
                next_token_id = RunModelOnce(1, token_idx, num_input_tokens, 0);
                if (m_RequestControl->IsCancelled())
                {
                    if (!m_Cfg.lm_cfg.IsGemma4MtpTarget())
                    {
                        NotifyInterrupt();
                    }
                    return next_token_id;
                }
            }
        }
        m_ActiveCache->CachedTokenIds.assign(input_token_ids.begin(), input_token_ids.end());
        auto duration = timer_ttft.value().Stop();
        if (num_input_tokens < m_RequestControl->GetLimits().MaxNumTokens)
        {
            if (durations)
            {
                durations->push_back(duration);
            }
            NotifyFirstToken(next_token_id, duration);
        }
        m_ActiveCache->CachedFirstGeneratedToken = next_token_id;
        return next_token_id;
    }


    void LanguageModel::Decode(uint16_t num_input_tokens, uint32_t token_id, std::vector<double>* durations)
    {
        m_RequestControl->RequireActiveRequest();
        ChronoTimer timer_tps(true);
        uint16_t    token_idx;
        for (token_idx = num_input_tokens; token_idx < m_RequestControl->GetLimits().MaxNumTokens; ++token_idx)
        {
            if (m_RequestControl->IsCancelled())
            {
                NotifyInterrupt();
                return;
            }
            auto next_token_id = RunModelOnce(1, token_idx, num_input_tokens, token_id);
            if (m_RequestControl->IsCancelled())
            {
                NotifyInterrupt();
                return;
            }
            m_ActiveCache->CachedTokenIds.emplace_back(token_id);
            token_id = next_token_id;

            auto duration = timer_tps.Stop(true);
            if (token_idx + 1 < m_RequestControl->GetLimits().MaxNumTokens)
            {
                NotifyNewToken(next_token_id, duration);
                if (durations)
                {
                    durations->push_back(duration);
                }
                if (m_RequestControl->GetLimits().StopTokenIds.contains(token_id))
                {
                    NotifyStop();
                    return;
                }
            }
        }

        // Check if cache is full.
        if (token_idx == m_RequestControl->GetLimits().MaxNumTokens)
        {
            NotifyCacheFull();
        }
    }


    void LanguageModel::UploadGroupFutureTokenMasks(
        uint16_t num_tokens,
        uint16_t token_idx)
    {
        if (num_tokens != m_Cfg.pipeline_cfg.input_token_group_size
            || num_tokens == m_Cfg.lm_cfg.GetSingleNumTokens())
        {
            return;
        }

        auto upload_group_mask = [&](
                                     const std::string& name,
                                     LayerType          layer_type,
                                     uint16_t           cache_token_idx_begin) {
            const uint16_t effective_context = token_idx + num_tokens - cache_token_idx_begin;
            const uint16_t mask_size         = GetCacheMaskSize(
                layer_type,
                effective_context,
                true);
            if (mask_size <= num_tokens)
            {
                return;
            }
            const uint16_t effective_token_idx = token_idx - cache_token_idx_begin;
            const uint16_t aligned_context     = std::min<uint16_t>(
                RoundUpTo(effective_context, mask_size),
                m_Cfg.pipeline_cfg.max_num_tokens);
            std::vector<Eigen::bfloat16> mask(
                num_tokens * aligned_context,
                std::numeric_limits<Eigen::bfloat16>::lowest());
            for (uint16_t row = 0; row < num_tokens; ++row)
            {
                std::fill_n(
                    mask.begin() + row * aligned_context,
                    effective_token_idx + row + 1,
                    Eigen::bfloat16 { 0.0f });
            }
            GetBuffer(name).UploadRaw(mask.data(), 0, mask.size() * sizeof(Eigen::bfloat16));
        };

        upload_group_mask(
            "group_future_token_mask",
            LayerType::FullAttention,
            0);
        if (m_Cfg.lm_cfg.attn_cfg.swa_enable)
        {
            const uint16_t cache_token_idx_begin = GetCacheTokenIdxBegin(
                num_tokens,
                token_idx,
                LayerType::SlidingAttention);
            upload_group_mask(
                "group_sliding_future_token_mask",
                LayerType::SlidingAttention,
                cache_token_idx_begin);
        }
    }


    uint32_t LanguageModel::RunModelOnce(
        uint16_t                      num_tokens,
        uint16_t                      token_idx,
        uint16_t                      num_input_tokens,
        uint32_t                      token_id,
        std::vector<Eigen::bfloat16>* logits_ptr)
    {
        m_RequestControl->RequireActiveRequest();
        auto execution = LayerExecutor::LockExecution();
        if (token_idx == 0 && logits_ptr)
        {
            PrepareStateCheckpointsForPrefill(0);
        }

        uint16_t next_token_idx;
        if (num_tokens > 1)
        {
            next_token_idx = std::min(num_input_tokens, static_cast<uint16_t>(token_idx + num_tokens));
        }
        else
        {
            next_token_idx = token_idx + 1;
        }
        auto use_input_tokens = token_idx < num_input_tokens;
        // GenerationTrace tests parse this message prefix.
        m_Logger->info("Processing token no. {}-{}", token_idx, next_token_idx);

        UploadGroupFutureTokenMasks(num_tokens, token_idx);

        const auto input = SelectStepInput(num_tokens, token_idx, use_input_tokens, token_id);
        QueueStepLayers(num_tokens, token_idx, next_token_idx, num_input_tokens, token_id, input);
        FinishStep(num_tokens, token_idx, next_token_idx, use_input_tokens);

        if (logits_ptr)
        {
            assert(num_tokens == 1 && m_Cfg.pipeline_cfg.return_logits);
            AppendStepLogits(*logits_ptr);
            return 0;
        }
        if (num_input_tokens > next_token_idx)
        {
            return 0;
        }
        return ReadStepToken(num_tokens, next_token_idx - token_idx - 1);
    }

    LanguageModel::StepInput LanguageModel::SelectStepInput(
        uint16_t num_tokens,
        uint16_t token_idx,
        bool     use_input_tokens,
        uint32_t token_id)
    {
        if (!use_input_tokens)
        {
            return DecodeEmbedding(token_id);
        }

        auto& values = GetBuffer("input_embeds");
        auto* scales = m_Cfg.pipeline_cfg.quantize_embeddings ? &GetBuffer("input_embedding_scales") : nullptr;
        if (m_Assets->OffloadedEmbeddings)
        {
            PrepareOffloadedPrompt(num_tokens, token_idx);
        }
        const uint32_t row = m_Assets->OffloadedEmbeddings && m_Workspace->OffloadChunkStaging ? 0 : token_idx;
        return { &values, scales, row, num_tokens };
    }

    void LanguageModel::QueueStepLayers(
        uint16_t         num_tokens,
        uint16_t         token_idx,
        uint16_t         next_token_idx,
        uint16_t         num_input_tokens,
        uint32_t         token_id,
        const StepInput& input)
    {
        const bool use_input_tokens = token_idx < num_input_tokens;
        if (UsesPerLayerInputs())
        {
            auto inputs = LayerExecutor::MakePerLayerInputs(*this, input.Values, input.Scales, input.Row, input.Rows, use_input_tokens ? std::nullopt : std::optional<uint32_t>(token_id));
            m_Workspace->Stages.PerLayer.at({ num_tokens, 0 }).AddToQueue(&inputs);
        }

        if (num_tokens > 1 && HasLinearAttentionLayers())
        {
            const uint16_t               valid_tokens = next_token_idx - token_idx;
            std::vector<Eigen::bfloat16> valid_mask(num_tokens, Eigen::bfloat16(0.0f));
            std::fill_n(valid_mask.begin(), valid_tokens, Eigen::bfloat16(1.0f));
            GetBuffer("linear_valid_mask").Upload(valid_mask.data());
        }

        const bool     direct_dflash_capture = CapturesDflashPrefill(num_tokens);
        const auto&    spec                  = m_Cfg.lm_cfg.speculative_decoding_cfg;
        const bool     capture_eagle3        = spec && !spec->is_draft && spec->IsEagle3();
        MlaBuffer*     dflash_layer_input    = nullptr;
        const auto     final_output          = num_input_tokens > next_token_idx ? LayerExecutor::LayerOutput::CacheOnly : LayerExecutor::LayerOutput::LogitsRow;
        const uint16_t last_row              = next_token_idx - token_idx - 1;
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            const bool               last_layer = layer_idx + 1 == m_Cfg.lm_cfg.num_hidden_layers;
            LayerExecutor::Overrides inputs;
            if (layer_idx == 0)
            {
                inputs.emplace(0, MlaBufferSlice { input.Values, { input.Row, 0 }, { input.Rows, m_Cfg.lm_cfg.hidden_size } });
            }
            else if (dflash_layer_input)
            {
                inputs.emplace(0, MlaBufferSlice { dflash_layer_input, { 0, 0 }, { num_tokens, m_Cfg.lm_cfg.hidden_size } });
            }

            MlaBuffer*               dflash_capture_buffer = direct_dflash_capture && !last_layer ? GetDflashHiddenBuffer(num_tokens, layer_idx) : nullptr;
            LayerExecutor::Overrides outputs;
            if (dflash_capture_buffer)
            {
                outputs.emplace(0, MlaBufferSlice { dflash_capture_buffer, { 0, 0 }, { num_tokens, m_Cfg.lm_cfg.hidden_size } });
            }
            LayerExecutor::QueueLayer(*this, num_tokens, token_idx, layer_idx, input.Scales, input.Row, { .Input = &inputs, .PostInput = &inputs, .Output = &outputs }, last_layer ? final_output : LayerExecutor::LayerOutput::AllRows, last_row);
            dflash_layer_input = dflash_capture_buffer;

            if (capture_eagle3 && !last_layer)
            {
                CaptureEagle3Layer(num_tokens, layer_idx);
            }
        }
    }

    void LanguageModel::FinishStep(
        uint16_t num_tokens,
        uint16_t token_idx,
        uint16_t next_token_idx,
        bool     use_input_tokens)
    {
        // Run all the queued models.
        MlaModelWithBuffer::RunQueue();
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.lm_cfg.num_hidden_layers; ++layer_idx)
        {
            if (m_Cfg.lm_cfg.layer_types[layer_idx] == LayerType::LinearAttention)
            {
                GetBuffer(fmt::format("linear_delta_state_history_l{}", layer_idx)).SwapStorage(GetBuffer(fmt::format("linear_delta_state_history_alt_l{}", layer_idx)));
            }
        }
        // If this run landed exactly on a checkpoint boundary, save the tail.
        const bool save_checkpoint = (m_Workspace->Checkpoints.Enabled
                                      && std::binary_search(
                                          m_CacheLayout->CheckpointBoundaries.begin(),
                                          m_CacheLayout->CheckpointBoundaries.end(),
                                          next_token_idx));
        if (save_checkpoint)
        {
            // A partial prefill group can land exactly on a checkpoint boundary.
            SaveStateCheckpoint(
                next_token_idx,
                num_tokens,
                next_token_idx - token_idx,
                use_input_tokens);
        }
    }


    void LanguageModel::Finalize()
    {
        if (!m_Workspace)
        {
            return;
        }
        m_Logger->info("Language model finalize starting ...");
        // Destroy bindings before their cache and workspace buffers and shared resources.
        m_Workspace.reset();
        m_CacheSlots.clear();
        m_ActiveCache = nullptr;
        m_Assets.reset();
        m_Logger->info("Language model finalize completed");
    }


    uint16_t LanguageModel::GetCacheTokenIdxBegin(
        uint16_t  num_tokens,
        uint16_t  token_idx,
        LayerType layer_type) const
    {
        if (layer_type != LayerType::SlidingAttention)
        {
            return 0;
        }
        // Retain the first query's full window for prefill and verification.
        return std::max(
            0,
            token_idx + 1 - static_cast<int>(m_Cfg.lm_cfg.attn_cfg.sliding_window.value()));
    }


    CacheProgramKey LanguageModel::GetCacheModelKey(
        uint16_t num_tokens,
        uint16_t token_idx,
        uint8_t  layer_idx) const
    {
        const auto&    layer_type            = m_Cfg.lm_cfg.layer_types[layer_idx];
        const uint16_t cache_token_idx_begin = GetCacheTokenIdxBegin(
            num_tokens,
            token_idx,
            layer_type);

        const uint16_t eff_token_idx          = token_idx - cache_token_idx_begin;
        const uint16_t eff_num_cached_tokens  = token_idx + num_tokens - cache_token_idx_begin;
        const uint16_t single_num_tokens      = m_Cfg.lm_cfg.GetSingleNumTokens();
        const bool     is_single_model        = num_tokens == single_num_tokens;
        const uint16_t sliding_window         = m_Cfg.lm_cfg.attn_cfg.sliding_window.value_or(0);
        const bool     separate_sliding_cache = (layer_type == LayerType::SlidingAttention
                                             && m_Cfg.lm_cfg.attn_cfg.sliding_head_dim.has_value()
                                             && m_Cfg.lm_cfg.attn_cfg.sliding_head_dim.value() != m_Cfg.lm_cfg.attn_cfg.head_dim);
        // Bucket differences matter only when the sliding window truncates the context.
        const bool      sliding_cache_mask_differs = (layer_type == LayerType::SlidingAttention
                                                 && !separate_sliding_cache
                                                 && sliding_window < m_Cfg.pipeline_cfg.max_num_tokens
                                                 && (GetCacheMaskSize(LayerType::FullAttention, sliding_window, true)
                                                         != GetCacheMaskSize(LayerType::SlidingAttention, sliding_window, true)
                                                     || GetCacheMaskSize(LayerType::FullAttention, sliding_window, false)
                                                            != GetCacheMaskSize(LayerType::SlidingAttention, sliding_window, false)));
        const bool      use_sliding_cache          = (separate_sliding_cache
                                        || (layer_type == LayerType::SlidingAttention
                                            && (!is_single_model || m_Cfg.lm_cfg.IsSpecDecode())
                                            && token_idx + num_tokens > sliding_window)
                                        || (is_single_model && sliding_cache_mask_differs
                                            && eff_num_cached_tokens >= sliding_window));
        const LayerType cache_layer_type           = (use_sliding_cache ? LayerType::SlidingAttention : LayerType::FullAttention);
        const uint16_t  cache_mask_size            = GetCacheMaskSize(
            cache_layer_type,
            eff_num_cached_tokens,
            !is_single_model);
        const bool use_single_future_token_mask = is_single_model && cache_mask_size > 1;
        const bool use_group_future_token_mask  = (!is_single_model && cache_mask_size > num_tokens);

        uint16_t aligned_eff_token_idx;
        if (use_single_future_token_mask)
        {
            aligned_eff_token_idx = std::min(
                RoundUpTo(eff_num_cached_tokens, cache_mask_size) - 1,
                m_Cfg.pipeline_cfg.max_num_tokens - 1);
        }
        else if (use_group_future_token_mask)
        {
            const uint16_t aligned_eff_num_cached_tokens = std::min<uint16_t>(
                RoundUpTo(eff_num_cached_tokens, cache_mask_size),
                m_Cfg.pipeline_cfg.max_num_tokens);
            aligned_eff_token_idx = aligned_eff_num_cached_tokens - num_tokens;
        }
        else
        {
            aligned_eff_token_idx = eff_token_idx;
        }
        if (use_sliding_cache && is_single_model && m_Cfg.lm_cfg.IsSpecDecode())
        {
            aligned_eff_token_idx = std::min<uint16_t>(
                aligned_eff_token_idx,
                sliding_window + num_tokens - 2);
        }

        return { num_tokens, use_sliding_cache, aligned_eff_token_idx };
    }


    void LanguageModel::InvalidatePromptReuse()
    {
        m_ActiveCache->InvalidateReuse();
        m_Workspace->ResetSpeculativeScratch();
    }

    void LanguageModel::SetImageIdentity(std::string identity)
    {
        if (m_ActiveCache->ImageIdentity != identity)
        {
            InvalidatePromptReuse();
            m_ActiveCache->ImageIdentity = std::move(identity);
        }
    }

    uint32_t LanguageModel::CalcNextTokenId(MlaBuffer* buf_ptr)
    {
        const auto* values = reinterpret_cast<const Eigen::bfloat16*>(
            buf_ptr->GetVirtualAddr());
        const uint32_t vocab_size = m_Cfg.lm_cfg.token_cfg.vocab_size;
        float          best_value = static_cast<float>(values[0]);
        uint32_t       best_index = 0;
#pragma omp parallel for num_threads(4)
        for (uint32_t part = 0; part < 4; ++part)
        {
            const uint32_t begin                   = static_cast<uint64_t>(vocab_size) * part / 4;
            const uint32_t end                     = static_cast<uint64_t>(vocab_size) * (part + 1) / 4;
            const auto [local_value, local_offset] = ArgmaxBf16(
                values + begin,
                end - begin);
            const uint32_t local_index = begin + local_offset;
#pragma omp critical
            {
                if (local_value > best_value
                    || (local_value == best_value && local_index < best_index))
                {
                    best_value = local_value;
                    best_index = local_index;
                }
            }
        }
        return best_index;
    }


    void LanguageModel::NotifyFirstToken(uint32_t token_id, double duration)
    {
        // GenerationTrace tests cancel when the first token is ready.
        m_Logger->info("Time to the first token: {:d} in {:.5f}s", token_id, duration);
        m_RequestControl->Streamer.Push(DecodeCallbackType::Ttft, token_id, duration);
    }


    void LanguageModel::NotifyNewToken(
        uint32_t token_id,
        double   duration,
        bool     from_draft)
    {
        m_Logger->info("Got token: {:d} in {:.5f}s", token_id, duration);
        m_RequestControl->Streamer.Push(DecodeCallbackType::Tps, token_id, duration, from_draft);
    }


    void LanguageModel::NotifyCacheFull() const
    {
        if (m_RequestControl->Active)
        {
            m_RequestControl->Active->LengthLimitReached = true;
        }
        m_Logger->info("Cache full");
        m_RequestControl->Streamer.Push(DecodeCallbackType::CacheFull, 0, 0);
    }


    void LanguageModel::NotifyStop() const
    {
        m_Logger->info("Got stop token");
        m_RequestControl->Streamer.Push(DecodeCallbackType::Stop, 0, 0);
    }


    void LanguageModel::NotifyInterrupt() const
    {
        m_Logger->info("Interrupted by user");
        m_RequestControl->Streamer.Push(DecodeCallbackType::Stop, 0, 0);
    }


} // namespace simaai::llima
