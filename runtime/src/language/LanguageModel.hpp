#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <compare>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include "FileProvider.hpp"
#include "GenerationTypes.hpp"
#include "MlaModel.hpp"
#include "TextStreamer.hpp"
#include "VlmConfig.hpp"
#include "language/CacheSlots.hpp"
#include "language/RopeUtils.hpp"
#include "language/speculative/EagleHelpers.hpp"
#include <spdlog/logger.h>


namespace simaai::llima
{

    struct EmbeddingOffload;
    struct EagleProposalTree;
    struct LanguageAssets;
    struct LoraAdapter;
    struct CacheLayout;
    struct SequenceCache;
    struct LanguageWorkspace;
    struct RequestControl;
    class LayerExecutor;
    class RequestScope;
    // Identifies a compiled program for a layer and query width.
    struct LayerProgramKey
    {
        uint16_t Width;
        uint8_t  Layer;
        auto     operator<=>(const LayerProgramKey&) const = default;
    };

    // Identifies a cache program shared by layers with the same attention layout.
    struct CacheProgramKey
    {
        uint16_t Width;
        bool     Sliding;
        uint16_t AlignedPosition;
        auto     operator<=>(const CacheProgramKey&) const = default;
    };

    // Identifies one compiled MoE expert within a layer and query width.
    struct ExpertProgramKey
    {
        uint16_t Width;
        uint8_t  Layer;
        uint16_t Expert;
        auto     operator<=>(const ExpertProgramKey&) const = default;
    };

    using LayerPrograms = std::map<LayerProgramKey, MlaModelWithBuffer>;

    // Options for raw-token execution. The token limit includes the input prompt.
    struct TokenRunOptions
    {
        std::optional<uint16_t>      MaxTotalTokens;
        std::stop_token              Stop;
        GenerationPerformanceResult* Performance = nullptr;
    };

    // Runs token prefill, decoding and scoring with shared model data.
    // Owns cache slots and reusable working buffers. The caller serializes model execution.
    class LanguageModel
    {
    public:

        // Reads the model files through file_provider (nullptr = from disk).
        LanguageModel(
            const std::filesystem::path&  model_path,
            std::set<uint32_t>            stop_token_ids,
            std::optional<uint32_t>       image_token_id,
            std::optional<uint32_t>       pad_token_id,
            TextStreamer&                 text_streamer,
            std::shared_ptr<FileProvider> file_provider   = nullptr,
            size_t                        max_cache_slots = 1);
        ~LanguageModel();

        // Stages raw input tokens for ordinary or speculative decoding. Callers serialize access.
        std::optional<std::vector<uint32_t>> RunModel(
            std::span<const uint32_t> input_token_ids,
            const TokenRunOptions&    options = {},
            LanguageModel*            draft   = nullptr);
        LogLikelihoodResult RunModelForLoglikelihood(
            std::span<const uint32_t> input_token_ids,
            size_t                    continuation_start,
            std::span<const uint32_t> continuation_token_ids,
            bool                      use_group_prefill = true);
        void                 AttachDraft(LanguageModel& draft);
        [[nodiscard]] size_t GetSharedResourceBytes() const;
        [[nodiscard]] size_t GetWorkspaceMemoryBytes() const;
        [[nodiscard]] size_t GetCacheCount() const;
        [[nodiscard]] size_t GetCacheBytesPerSlot() const;
        void                 ClearCaches(LanguageModel* draft = nullptr);

        void StopModel();

        void SetReloc(const std::string& reloc_name);
        void UnsetReloc();

    private:

        friend struct LanguageAssets;
        friend struct LanguageWorkspace;
        friend class VisionLanguageModel;
        friend class RequestScope;
        friend class LayerExecutor;
        friend struct LanguageModelTestAccess;

        std::vector<std::map<uint8_t, MlaBufferSlice>> CreateInputBuffers(
            std::span<const uint32_t> input_token_ids);
        uint32_t RunModelOnce(
            uint16_t                      num_tokens,
            uint16_t                      token_idx,
            uint16_t                      num_input_tokens,
            uint32_t                      token_id,
            std::vector<Eigen::bfloat16>* logits_ptr = nullptr);
        // Layer-zero embedding and scale rows for one prefill or decode step.
        struct StepInput
        {
            MlaBuffer* Values;
            MlaBuffer* Scales;
            uint32_t   Row;
            uint32_t   Rows;
        };
        StepInput                               DecodeEmbedding(uint32_t token_id);
        StepInput                               SelectStepInput(uint16_t num_tokens, uint16_t token_idx, bool use_input_tokens, uint32_t token_id);
        void                                    QueueStepLayers(uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx, uint16_t num_input_tokens, uint32_t token_id, const StepInput& input);
        void                                    FinishStep(uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx, bool use_input_tokens);
        uint32_t                                ReadStepToken(uint16_t num_tokens, uint16_t last_row);
        uint32_t                                ReadTokenRow(uint16_t width, uint16_t row);
        void                                    AppendStepLogits(std::vector<Eigen::bfloat16>& logits);
        [[nodiscard]] bool                      CapturesDflashPrefill(uint16_t num_tokens) const;
        void                                    CaptureEagle3Layer(uint16_t num_tokens, uint8_t layer_idx);
        void                                    CaptureMtpPrefillHiddenRow(uint16_t width, uint16_t row);
        [[nodiscard]] const std::set<uint32_t>& GetStopTokenIds() const;
        void                                    SetKvCacheLen(uint16_t len);

        // Result of initialize_tree.
        struct InitTreeResult;

        // Draft-side tree expansion. `hidden_states` is (seq_length × 3*hidden_size)
        // target captures for prefill, or (K × hidden_size) per-iter for decode.
        EagleProposalTree GenerateTopK(
            LanguageModel&               target_lm,
            std::vector<uint32_t>        input_ids,
            std::vector<Eigen::bfloat16> hidden_states,
            int                          num_cached_tokens,
            bool                         is_prefill);

        // Result of run_eagle3_draft_model (lm_head is fused into post_model).
        struct DraftForwardResult;

        struct Gemma4MtpTargetBatchResult;

        struct Gemma4MtpDraftStepResult;

        // Draft model forward with lm_head fused. is_prefill picks n128 (with FC
        // fusion on 3*hidden_size captures) vs n5 (single-layer hidden_size input).
        DraftForwardResult RunEagle3DraftModel(
            LanguageModel&                      target_lm,
            std::vector<Eigen::bfloat16>        hidden_states,
            std::vector<uint32_t>               input_ids,
            std::optional<std::vector<uint8_t>> attention_mask,
            std::optional<std::vector<int32_t>> position_ids,
            int                                 num_cached_tokens,
            bool                                is_prefill);

        // Result of run_eagle3_target_verify.
        struct TargetVerifyResult;

        // Target verify (n16). position_ids are absolute. Captures hidden states
        // at layers 2, N/2, N-3. KV write offset is baked via model_key.
        TargetVerifyResult RunEagle3TargetVerify(
            std::vector<uint32_t> input_ids,
            std::vector<int32_t>  position_ids,
            uint16_t              start_position);

        // Result of tree_decoding.
        struct TreeDecodingResult;

        // Tree decoding: target verify + retrieve_indices logit gather +
        // concat of the 3 layer captures.
        TreeDecodingResult DecodeTree(
            const EagleProposalTree&  tree,
            std::span<const uint32_t> input_ids);

        // Target prefill + initial topk_generate. input_ids is by-value so the
        // body can append the root token before passing to topk_generate.
        InitTreeResult InitializeTree(
            LanguageModel&               draft_lm,
            std::vector<uint32_t>        input_ids,
            ChronoTimer                  timer_ttft,
            GenerationPerformanceResult* performance);

        // Gather the accepted path's scattered KVs (at select_indices) and move
        // them to contiguous positions starting at prev_input_len. Updates
        // _active_cache->kv_cache_len. Operates on all layers' cache_{key,val}_l{i} buffers.
        void CompactKvAfterAccept(
            std::span<const uint16_t> select_indices,
            uint16_t                  prev_input_len);

        // Per-iter update after target verify + accept/reject: compacts KV to the
        // accepted path and builds the next tree from the target bonus token.
        EagleProposalTree UpdateInferenceInputs(
            LanguageModel&                           draft_lm,
            std::vector<uint32_t>&                   input_ids,
            const std::vector<std::vector<int32_t>>& candidates,
            size_t                                   best_candidate,
            int32_t                                  accept_length,
            const std::vector<std::vector<int32_t>>& retrieve_indices,
            const std::vector<Eigen::bfloat16>&      hidden_state_new,
            uint32_t                                 bonus_token);

        std::optional<std::vector<uint32_t>> GenerateTokens(
            RequestScope&                request,
            std::span<const uint32_t>    ids,
            std::optional<uint16_t>      limit,
            std::optional<ChronoTimer>   timer,
            GenerationPerformanceResult* performance,
            uint16_t                     stable_prefix);
        std::optional<std::vector<uint32_t>> RunModelOrdinary(
            std::span<const uint32_t>    ids,
            std::optional<ChronoTimer>   timer,
            uint16_t                     stable_prefix,
            GenerationPerformanceResult* performance);
        std::optional<uint32_t> PrefillGemma4Mtp(
            std::span<const uint32_t>    ids,
            ChronoTimer                  timer_ttft,
            GenerationPerformanceResult* performance);
        std::optional<std::vector<uint32_t>> RunModelGemma4Mtp(
            LanguageModel&               draft,
            std::span<const uint32_t>    ids,
            uint16_t                     limit,
            ChronoTimer                  timer,
            GenerationPerformanceResult* performance);
        LogLikelihoodResult                Score(std::span<const uint32_t> ids, size_t continuation_start, std::span<const uint32_t> continuation_ids, bool use_group_prefill);
        void                               InvalidatePromptReuse();
        void                               InvalidateAllPromptReuse();
        CacheSlots::Selection              SelectCache(const std::optional<std::string>& id, LanguageModel* draft);
        void                               PrepareCacheSlot(size_t index);
        void                               BindCache(size_t index);
        bool                               RemoveCache(const std::optional<std::string>& id, LanguageModel* draft);
        void                               ResetCacheSlot(size_t index);
        [[nodiscard]] bool                 IsPairedWith(const LanguageModel& draft) const;
        [[nodiscard]] std::vector<uint8_t> ValidatePair(const LanguageModel& draft) const;
        void                               CommitPair(LanguageModel& draft, std::vector<uint8_t> mtp_layers);
        void                               InvalidateCacheSlots(bool reset_slots);
        void                               ValidateEagle3Target() const;
        void                               ValidateDflashPair(const LanguageModel& draft) const;
        [[nodiscard]] std::vector<uint8_t> ValidateMtpPair(const LanguageModel& draft) const;
        void                               BindAdapter(const std::shared_ptr<LoraAdapter>& adapter);
        void                               SetImageIdentity(std::string identity);

        std::shared_ptr<LanguageAssets>      m_Assets;
        const VlmConfig&                     m_Cfg;
        const std::filesystem::path&         m_ElfDir;
        const std::filesystem::path&         m_DevkitDir;
        const std::shared_ptr<FileProvider>& m_Files;
        std::shared_ptr<spdlog::logger>      m_Logger;
        std::unique_ptr<CacheLayout>         m_CacheLayout;
        // Slots own their buffers. _active_cache selects which slot the workspace uses.
        std::vector<std::unique_ptr<SequenceCache>> m_CacheSlots;
        SequenceCache*                              m_ActiveCache { nullptr };
        std::optional<CacheSlots>                   m_CacheIds;
        std::unique_ptr<LanguageWorkspace>          m_Workspace;
        std::unique_ptr<RequestControl>             m_RequestControl;

        void               DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16", bool align_last_dim = true);
        void               DefineResourceBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16", bool align_last_dim = true);
        void               DefineCacheBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16");
        MlaBuffer&         GetBuffer(const std::string& name);
        [[nodiscard]] bool HasBuffer(const std::string& name) const;
        void               InitAttentionBindings();
        void               GatherEmbeddingRows(
                          std::span<const uint32_t> ids,
                          MlaBuffer&                destination,
                          MlaBuffer*                scales,
                          size_t                    row_begin = 0);
        void PrepareOffloadedPrompt(uint16_t num_tokens, uint16_t token_idx);
        void DefineDraftFcModels();
        void DefineDflashModels();
        void AppendDflashContext(
            LanguageModel& target_lm,
            uint16_t       num_tokens,
            uint16_t       token_idx,
            uint16_t       valid_tokens);
        struct DflashScratch;
        MlaBuffer* GetDflashHiddenBuffer(uint16_t num_tokens, uint8_t layer_idx);
        void       ResolveDflashLinearState(uint16_t prefix_tokens);
        void       CommitDflashLinearState(uint16_t prefix_tokens);
        void       SaveDflashStateCheckpoint(
                  uint16_t token_count,
                  uint16_t prefix_tokens);
        void UploadDflashAttentionMask(
            uint16_t                      num_tokens,
            uint16_t                      token_idx,
            uint8_t                       layer_idx,
            bool                          bidirectional,
            std::vector<Eigen::bfloat16>& mask);
        std::pair<uint16_t, uint32_t> RunDflashTargetVerify(
            std::span<const uint32_t> input_ids,
            uint16_t                  token_idx,
            uint16_t                  conv_prefix_tokens,
            DflashScratch&            scratch);
        const std::vector<uint32_t>& RunDflashDraft(
            LanguageModel& target_lm,
            uint32_t       anchor_token,
            uint16_t       token_idx,
            DflashScratch& scratch);
        std::optional<std::vector<uint32_t>> RunModelDflashSpeculativeDecoding(
            LanguageModel&               draft_lm,
            std::span<const uint32_t>    input_token_ids,
            uint16_t                     max_length,
            ChronoTimer                  timer_ttft,
            GenerationPerformanceResult* performance_result,
            uint16_t                     stable_prefix_token_count);
        void                                 StopEagle3AtCacheLimit(LanguageModel& draft);
        std::optional<std::vector<uint32_t>> RunModelEagle3SpeculativeDecoding(
            LanguageModel&               draft_lm,
            std::span<const uint32_t>    input_token_ids,
            uint16_t                     max_length,
            ChronoTimer                  timer_ttft,
            GenerationPerformanceResult* performance_result);
        void                                       Initialize();
        void                                       Finalize();
        void                                       DefineBufferFreqTable(const std::string& name, uint32_t rope_dimension_count);
        [[nodiscard]] bool                         HasLinearAttentionLayers() const;
        [[nodiscard]] const LinearAttentionConfig& GetLinearAttnCfg() const;
        void                                       DefineBuffers();
        void                                       DefineEmbeddingAndPositionBuffers();
        void                                       DefineSequenceBuffers();
        void                                       DefineWorkspaceBuffers();
        void                                       DefineOutputBuffers(std::span<const uint16_t> widths);
        template <class T_Key>
        void DefineModel(
            std::map<T_Key, MlaModelWithBuffer>& models,
            const T_Key&                         key,
            const std::filesystem::path&         model_path,
            const std::vector<MlaBufferSlice>&   ifms,
            const std::vector<MlaBufferSlice>&   ofms);
        void DefineAttnModelsIter(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx);
        // Pre outputs consumed by the attention-cache and post stages.
        struct AttentionPreOutput
        {
            MlaBufferSlice Query;
            MlaBufferSlice Residual;
            bool           UsesScales;
        };
        AttentionPreOutput DefineAttentionPre(LayerProgramKey key, uint16_t token_idx, bool define_pre);
        void               DefineAttentionCache(CacheProgramKey key, uint8_t layer_idx, uint16_t token_idx, const MlaBufferSlice& query, const MlaBufferSlice& output);
        void               DefineAttentionPost(LayerProgramKey key, uint16_t token_idx, const MlaBufferSlice& residual, const MlaBufferSlice& cache_output, bool post_uses_embedding_scale);
        // Mixture-of-Experts post block: router + experts + weighted-sum (replaces post).
        void DefineMoePostModels(
            uint16_t                           num_tokens,
            uint8_t                            layer_idx,
            const std::vector<MlaBufferSlice>& post_ifms,
            const std::vector<MlaBufferSlice>& post_ofms);
        // Runtime for one MoE post block: router -> host weight scatter -> experts ->
        // weighted-sum. Gated on _cfg.lm_cfg.is_moe().
        void RunMoePost(
            std::map<uint8_t, MlaBufferSlice>* ifm_map,
            uint16_t                           num_tokens,
            uint8_t                            layer_idx);
        [[nodiscard]] CacheProgramKey GetCacheModelKey(
            uint16_t num_tokens,
            uint16_t token_idx,
            uint8_t  layer_idx) const;
        [[nodiscard]] uint16_t GetCacheTokenIdxBegin(
            uint16_t  num_tokens,
            uint16_t  token_idx,
            LayerType layer_type) const;
        void DefineStateModelsIter(uint16_t num_tokens, uint8_t layer_idx);
        void DefineConvModelsIter(uint16_t num_tokens, uint8_t layer_idx);
        void DefineLinearModelsIter(uint16_t num_tokens, uint8_t layer_idx);
        void DefineModels();
        void DefinePerLayerModels();

        // Stage programs are elf_files/<language_model_name>_<stage>_stage1_mla.elf.
        [[nodiscard]] std::string GetElfName(std::string_view stage) const;
        [[nodiscard]] bool        HasElf(std::string_view stage) const;
        std::filesystem::path     ReserveElf(std::string_view stage);
        std::filesystem::path     ReserveCacheElf(uint16_t num_tokens, uint16_t token_idx, bool use_sliding_cache);
        // Widths with compiled stage programs: the single-step width, plus the group width when
        // group models are in use and it differs.
        [[nodiscard]] std::vector<uint16_t> GetCompiledWidths() const;
        // Per-layer-input projection widths: the speculative width for MTP targets and DFlash,
        // 1 otherwise, plus the group width when group models are in use.
        [[nodiscard]] std::vector<uint16_t> GetPerLayerWidths() const;

        static constexpr uint16_t LongContextMinTokens  = 2048;
        static constexpr uint16_t MaxNumTokensAlignment = 1024;
        [[nodiscard]] uint16_t    GetCacheMaskSize(
               LayerType layer_type,
               uint16_t  context_length,
               bool      is_group) const
        {
            if (layer_type != LayerType::SlidingAttention
                && m_Cfg.pipeline_cfg.long_context_future_token_mask_size.has_value()
                && context_length > LongContextMinTokens)
            {
                return m_Cfg.pipeline_cfg.long_context_future_token_mask_size.value();
            }
            return is_group ? m_Cfg.pipeline_cfg.input_token_group_size : m_Cfg.pipeline_cfg.future_token_mask_size;
        }
        [[nodiscard]] uint16_t GetMaxFutureTokenMaskSize() const
        {
            return std::max(
                m_Cfg.pipeline_cfg.future_token_mask_size,
                m_Cfg.pipeline_cfg.long_context_future_token_mask_size.value_or(0));
        }
        [[nodiscard]] bool UsesPerLayerInputs() const
        {
            return m_Cfg.model_type == "vlm-gemma4" && m_Cfg.lm_cfg.hidden_size_per_layer_input > 0;
        }
        // Layer 0's pre stage takes the quantized-embedding scales, except on Gemma4 MTP drafts.
        [[nodiscard]] bool UsesPreEmbeddingScale(uint8_t layer_idx) const
        {
            return m_Cfg.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !m_Cfg.lm_cfg.IsGemma4MtpDraft();
        }
        void InitStateCheckpointCapture(
            size_t   input_token_count,
            uint16_t stable_prefix_token_count);
        uint16_t PrepareStateCheckpointsForPrefill(uint16_t num_cached_tokens);
        void     UploadGroupFutureTokenMasks(uint16_t num_tokens, uint16_t token_idx);
        void     SaveStateCheckpoint(
                uint16_t token_count,
                uint16_t num_tokens,
                uint16_t valid_tokens,
                bool     is_prefill);
        std::optional<size_t> SelectStateCheckpointSlot(
            uint16_t token_count,
            bool     is_prefill);
        void MoveStateTailForDecode(uint16_t valid_tokens);

        uint16_t SetInputTextEmbeds(std::span<const uint32_t> input_token_ids);
        void     StageEmbeddingRows(
                LanguageModel&            source_model,
                std::span<const uint32_t> token_ids,
                MlaBuffer&                destination,
                MlaBuffer*                destination_scales = nullptr);
        void RunModelOnceForLoglikelihoodLogits(
            uint16_t token_idx,
            uint32_t input_token_id);
        LogLikelihoodResult RunModelOnceForLoglikelihood(
            uint16_t token_idx,
            uint32_t input_token_id,
            uint32_t target_token_id);
        [[nodiscard]] std::vector<uint32_t> GetPerLayerTokenIds(
            std::span<const uint32_t> input_token_ids) const;
        void UploadPerLayerEmbeddingRows(
            std::span<const uint32_t> token_ids,
            uint16_t                  num_tokens,
            uint16_t                  valid_tokens = 0);
        void InitCacheLayout();
        void ComputeAndUploadPerLayerInputsPrefill(
            uint16_t num_tokens,
            uint16_t token_idx,
            uint16_t num_input_tokens);
        uint32_t CalcNextTokenId(MlaBuffer* buf_ptr);
        struct LmHeadLogitView;
        void PrepareLmHeadLogitViews(
            uint16_t                      num_tokens,
            uint16_t                      output_rows,
            std::vector<LmHeadLogitView>& views);
        static uint32_t ArgmaxLmHeadRow(
            std::span<const LmHeadLogitView> views,
            uint16_t                         row);
        static uint32_t       ReadLmHeadLogitRow(std::span<const LmHeadLogitView> views, uint16_t row);
        uint32_t              ArgmaxGemma4MtpMaskedRow(uint16_t num_tokens, uint16_t row);
        std::vector<uint32_t> ArgmaxLmHeadRows(
            uint16_t                  num_tokens,
            uint16_t                  valid_tokens,
            std::span<const uint32_t> expected_draft_tokens);
        std::vector<Eigen::bfloat16> ReadEmbeddingRowBf16(uint32_t token_id);
        std::vector<Eigen::bfloat16> ReadGemma4MtpTargetHiddenRows(
            uint16_t num_tokens,
            uint16_t valid_tokens);
        // Uploads whole tables to the workspace's global (and, when given, local) RoPE buffers.
        void        UploadRopeTables(const RopeTable& global, const RopeTable* local = nullptr);
        static void UploadRopeRows(const RopeTable& host, std::span<const int32_t> positions, uint16_t width, MlaBuffer& real, MlaBuffer& imag);
        void        UploadGemma4MtpFreqRows(
                   uint16_t num_tokens,
                   uint16_t position_id,
                   uint16_t valid_tokens);
        void UploadGemma4MtpCausalMask(
            MlaBuffer& buffer,
            uint16_t   num_tokens,
            uint16_t   first_visible_token_count,
            uint16_t   valid_tokens,
            uint16_t   cache_token_idx_begin,
            uint16_t   context_length,
            uint16_t   sliding_window = 0);
        Gemma4MtpTargetBatchResult RunGemma4MtpTargetBatch(
            uint16_t                  token_idx,
            std::span<const uint32_t> token_ids);
        Gemma4MtpDraftStepResult RunGemma4MtpDraftStep(
            LanguageModel&                      target_lm,
            uint32_t                            token_id,
            const std::vector<Eigen::bfloat16>& hidden_state,
            uint16_t                            query_position_id,
            uint16_t                            shared_kv_len);

        uint32_t Prefill(std::span<const uint32_t> input_token_ids, uint16_t num_cached_tokens, std::optional<ChronoTimer> timer_ttft, std::vector<double>* durations, uint32_t* cached_prompt_tokens = nullptr);
        void     Decode(uint16_t num_input_tokens, uint32_t token_id, std::vector<double>* durations);
        void     NotifyFirstToken(uint32_t token_id, double duration);
        void     NotifyNewToken(
                uint32_t token_id,
                double   duration,
                bool     from_draft = false);
        void NotifyCacheFull() const;
        void NotifyStop() const;
        void NotifyInterrupt() const;

        std::optional<uint32_t> m_ImageTokenId;
        std::optional<uint32_t> m_PadTokenId;
        bool                    m_UseGroupTokenModels;
        bool                    m_LmHeadReturnsLogits;

        // Preresolved handles + staging for the MoE host round-trip, one per MoE variant.
        struct MoeHostCache;
        std::vector<MoeHostCache> m_MoeHost;
        void                      InitMoeHostCache();
        MoeHostCache&             GetMoeHost(uint16_t moe_nt);
    };

} // namespace simaai::llima
