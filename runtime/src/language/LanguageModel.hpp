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
        uint16_t width;
        uint8_t layer;
        auto operator<=>(const LayerProgramKey&) const = default;
    };

    // Identifies a cache program shared by layers with the same attention layout.
    struct CacheProgramKey
    {
        uint16_t width;
        bool sliding;
        uint16_t aligned_position;
        auto operator<=>(const CacheProgramKey&) const = default;
    };

    // Identifies one compiled MoE expert within a layer and query width.
    struct ExpertProgramKey
    {
        uint16_t width;
        uint8_t layer;
        uint16_t expert;
        auto operator<=>(const ExpertProgramKey&) const = default;
    };

    using LayerPrograms = std::map<LayerProgramKey, MlaModelWithBuffer>;

    // Options for raw-token execution. The token limit includes the input prompt.
    struct TokenRunOptions
    {
        std::optional<uint16_t> max_total_tokens;
        std::stop_token stop;
        GenerationPerformanceResult* performance = nullptr;
    };

    // Runs token prefill, decoding and scoring with shared model data.
    // Owns cache slots and reusable working buffers. The caller serializes model execution.
    class LanguageModel
    {
    public:

        // Reads the model files through file_provider (nullptr = from disk).
        LanguageModel(const std::filesystem::path& model_path,
                      std::set<uint32_t> stop_token_ids,
                      std::optional<uint32_t> image_token_id,
                      std::optional<uint32_t> pad_token_id,
                      TextStreamer& text_streamer,
                      std::shared_ptr<FileProvider> file_provider = nullptr,
                      size_t max_cache_slots                      = 1,
                      std::optional<uint32_t> audio_token_id      = {});
        ~LanguageModel();

        // Stages raw input tokens for ordinary or speculative decoding. Callers serialize access.
        std::optional<std::vector<uint32_t>> run_model(std::span<const uint32_t> input_token_ids,
                                                       const TokenRunOptions& options = {},
                                                       LanguageModel* draft           = nullptr);
        void attach_draft(LanguageModel& draft);
        [[nodiscard]] size_t get_shared_resource_bytes() const;
        [[nodiscard]] size_t get_workspace_memory_bytes() const;
        [[nodiscard]] size_t get_cache_count() const;
        [[nodiscard]] size_t get_cache_bytes_per_slot() const;
        void clear_caches(LanguageModel* draft = nullptr);

        void stop_model();

        void set_reloc(const std::string& reloc_name);
        void unset_reloc();

    private:

        friend struct LanguageAssets;
        friend struct LanguageWorkspace;
        friend class VisionLanguageModel;
        friend class ActionModel;
        friend class RequestScope;
        friend class LayerExecutor;
        friend struct LanguageModelTestAccess;

        struct MediaOutputMaps
        {
            std::vector<std::map<uint8_t, MlaBufferSlice>> images;
            std::vector<std::map<uint8_t, MlaBufferSlice>> audio;
        };
        MediaOutputMaps create_input_buffers(std::span<const uint32_t> input_token_ids);
        uint32_t run_model_once(uint16_t num_tokens,
                                uint16_t token_idx,
                                uint16_t num_input_tokens,
                                uint32_t token_id,
                                std::vector<Eigen::bfloat16>* logits_ptr = nullptr);
        // Layer-zero embedding and scale rows for one prefill or decode step.
        struct StepInput
        {
            MlaBuffer* values;
            MlaBuffer* scales;
            uint32_t row;
            uint32_t rows;
        };
        StepInput decode_embedding(uint32_t token_id);
        StepInput select_step_input(uint16_t num_tokens, uint16_t token_idx, bool use_input_tokens, uint32_t token_id);
        void queue_step_layers(uint16_t num_tokens,
                               uint16_t token_idx,
                               uint16_t next_token_idx,
                               uint16_t num_input_tokens,
                               uint32_t token_id,
                               const StepInput& input);
        void finish_step(uint16_t num_tokens, uint16_t token_idx, uint16_t next_token_idx, bool use_input_tokens);
        uint32_t read_step_token(uint16_t num_tokens, uint16_t last_row);
        uint32_t read_token_row(uint16_t width, uint16_t row);
        void append_step_logits(std::vector<Eigen::bfloat16>& logits);
        [[nodiscard]] bool captures_dflash_prefill(uint16_t num_tokens) const;
        void capture_eagle3_layer(uint16_t num_tokens, uint8_t layer_idx);
        void capture_mtp_prefill_hidden_row(uint16_t width, uint16_t row);
        [[nodiscard]] const std::set<uint32_t>& get_stop_token_ids() const;
        void set_kv_cache_len(uint16_t len);

        // Result of InitializeTree.
        struct InitTreeResult;

        // Draft-side tree expansion. `hidden_states` is (seq_length × 3*hidden_size)
        // target captures for prefill, or (K × hidden_size) per-iter for decode.
        EagleProposalTree generate_top_k(LanguageModel& target_lm,
                                         std::vector<uint32_t> input_ids,
                                         std::vector<Eigen::bfloat16> hidden_states,
                                         int num_cached_tokens,
                                         bool is_prefill);

        // Result of RunEagle3DraftModel (lm_head is fused into post_model).
        struct DraftForwardResult;

        struct Gemma4MtpTargetBatchResult;

        struct Gemma4MtpDraftStepResult;

        // Draft model forward with lm_head fused. is_prefill picks n128 (with FC
        // fusion on 3*hidden_size captures) vs n5 (single-layer hidden_size input).
        DraftForwardResult run_eagle3_draft_model(LanguageModel& target_lm,
                                                  std::vector<Eigen::bfloat16> hidden_states,
                                                  std::vector<uint32_t> input_ids,
                                                  std::optional<std::vector<uint8_t>> attention_mask,
                                                  std::optional<std::vector<int32_t>> position_ids,
                                                  int num_cached_tokens,
                                                  bool is_prefill);

        // Result of RunEagle3TargetVerify.
        struct TargetVerifyResult;

        // Target verify (n16). position_ids are absolute. Captures hidden states
        // at layers 2, N/2, N-3. KV write offset is baked via model_key.
        TargetVerifyResult run_eagle3_target_verify(std::vector<uint32_t> input_ids,
                                                    std::vector<int32_t> position_ids,
                                                    uint16_t start_position);

        // Result of DecodeTree.
        struct TreeDecodingResult;

        // Tree decoding: target verify + retrieve_indices logit gather +
        // concat of the 3 layer captures.
        TreeDecodingResult decode_tree(const EagleProposalTree& tree, std::span<const uint32_t> input_ids);

        // Target prefill + initial GenerateTopK. input_ids is by-value so the
        // body can append the root token before passing to GenerateTopK.
        InitTreeResult initialize_tree(LanguageModel& draft_lm,
                                       std::vector<uint32_t> input_ids,
                                       ChronoTimer timer_ttft,
                                       GenerationPerformanceResult* performance);

        // Gather the accepted path's scattered KVs (at select_indices) and move
        // them to contiguous positions starting at prev_input_len. Updates
        // active_cache_->kv_cache_len. Operates on all layers' cache_{key,val}_l{i} buffers.
        void compact_kv_after_accept(std::span<const uint16_t> select_indices, uint16_t prev_input_len);

        // Per-iter update after target verify + accept/reject: compacts KV to the
        // accepted path and builds the next tree from the target bonus token.
        EagleProposalTree update_inference_inputs(LanguageModel& draft_lm,
                                                  std::vector<uint32_t>& input_ids,
                                                  const std::vector<std::vector<int32_t>>& candidates,
                                                  size_t best_candidate,
                                                  int32_t accept_length,
                                                  const std::vector<std::vector<int32_t>>& retrieve_indices,
                                                  const std::vector<Eigen::bfloat16>& hidden_state_new,
                                                  uint32_t bonus_token);

        std::optional<std::vector<uint32_t>> generate_tokens(RequestScope& request,
                                                             std::span<const uint32_t> ids,
                                                             std::optional<uint16_t> limit,
                                                             std::optional<ChronoTimer> timer,
                                                             GenerationPerformanceResult* performance,
                                                             uint16_t stable_prefix);
        std::optional<std::vector<uint32_t>> run_model_ordinary(std::span<const uint32_t> ids,
                                                                std::optional<ChronoTimer> timer,
                                                                uint16_t stable_prefix,
                                                                GenerationPerformanceResult* performance);
        std::optional<uint32_t> prefill_gemma4_mtp(std::span<const uint32_t> ids,
                                                   ChronoTimer timer_ttft,
                                                   GenerationPerformanceResult* performance);
        std::optional<std::vector<uint32_t>> run_model_gemma4_mtp(LanguageModel& draft,
                                                                  std::span<const uint32_t> ids,
                                                                  uint16_t limit,
                                                                  ChronoTimer timer,
                                                                  GenerationPerformanceResult* performance);
        LogLikelihoodResult score(std::span<const uint32_t> ids,
                                  size_t continuation_start,
                                  std::span<const uint32_t> continuation_ids,
                                  bool use_group_prefill);
        void invalidate_prompt_reuse();
        void invalidate_all_prompt_reuse();
        CacheSlots::Selection select_cache(const std::optional<std::string>& id, LanguageModel* draft);
        void prepare_cache_slot(size_t index);
        void bind_cache(size_t index);
        bool remove_cache(const std::optional<std::string>& id, LanguageModel* draft);
        void reset_cache_slot(size_t index);
        [[nodiscard]] bool is_paired_with(const LanguageModel& draft) const;
        [[nodiscard]] std::vector<uint8_t> validate_pair(const LanguageModel& draft) const;
        void commit_pair(LanguageModel& draft, std::vector<uint8_t> mtp_layers);
        void validate_eagle3_target() const;
        void validate_dflash_pair(const LanguageModel& draft) const;
        [[nodiscard]] std::vector<uint8_t> validate_mtp_pair(const LanguageModel& draft) const;
        void bind_adapter(const std::shared_ptr<LoraAdapter>& adapter);

        std::shared_ptr<LanguageAssets> assets_;
        const VlmConfig& cfg_;
        const std::filesystem::path& elf_dir_;
        const std::filesystem::path& devkit_dir_;
        const std::shared_ptr<FileProvider>& files_;
        std::shared_ptr<spdlog::logger> logger_;
        std::unique_ptr<CacheLayout> cache_layout_;
        // Slots own their buffers. active_cache_ selects which slot the workspace uses.
        std::vector<std::unique_ptr<SequenceCache>> cache_slots_;
        SequenceCache* active_cache_ { nullptr };
        std::optional<CacheSlots> cache_ids_;
        std::unique_ptr<LanguageWorkspace> workspace_;
        std::unique_ptr<RequestControl> request_control_;

        void define_buffer(const std::string& name,
                           const std::vector<size_t>& shape,
                           const std::string& dtype = "bfloat16",
                           bool align_last_dim      = true);
        void define_resource_buffer(const std::string& name,
                                    const std::vector<size_t>& shape,
                                    const std::string& dtype = "bfloat16",
                                    bool align_last_dim      = true);
        void define_cache_buffer(const std::string& name,
                                 const std::vector<size_t>& shape,
                                 const std::string& dtype = "bfloat16");
        MlaBuffer& get_buffer(const std::string& name);
        [[nodiscard]] bool has_buffer(const std::string& name) const;
        void init_attention_bindings();
        void gather_embedding_rows(std::span<const uint32_t> ids,
                                   MlaBuffer& destination,
                                   MlaBuffer* scales,
                                   size_t row_begin = 0);
        void prepare_offloaded_prompt(uint16_t num_tokens, uint16_t token_idx);
        void define_draft_fc_models();
        void define_dflash_models();
        void
        append_dflash_context(LanguageModel& target_lm, uint16_t num_tokens, uint16_t token_idx, uint16_t valid_tokens);
        struct DflashScratch;
        MlaBuffer* get_dflash_hidden_buffer(uint16_t num_tokens, uint8_t layer_idx);
        void resolve_dflash_linear_state(uint16_t prefix_tokens);
        void commit_dflash_linear_state(uint16_t prefix_tokens);
        void save_dflash_state_checkpoint(uint16_t token_count, uint16_t prefix_tokens);
        void upload_dflash_attention_mask(uint16_t num_tokens,
                                          uint16_t token_idx,
                                          uint8_t layer_idx,
                                          bool bidirectional,
                                          std::vector<Eigen::bfloat16>& mask);
        std::pair<uint16_t, uint32_t> run_dflash_target_verify(std::span<const uint32_t> input_ids,
                                                               uint16_t token_idx,
                                                               uint16_t conv_prefix_tokens,
                                                               DflashScratch& scratch);
        const std::vector<uint32_t>&
        run_dflash_draft(LanguageModel& target_lm, uint32_t anchor_token, uint16_t token_idx, DflashScratch& scratch);
        std::optional<std::vector<uint32_t>>
        run_model_dflash_speculative_decoding(LanguageModel& draft_lm,
                                              std::span<const uint32_t> input_token_ids,
                                              uint16_t max_length,
                                              ChronoTimer timer_ttft,
                                              GenerationPerformanceResult* performance_result,
                                              uint16_t stable_prefix_token_count);
        void stop_eagle3_at_cache_limit(LanguageModel& draft);
        std::optional<std::vector<uint32_t>>
        run_model_eagle3_speculative_decoding(LanguageModel& draft_lm,
                                              std::span<const uint32_t> input_token_ids,
                                              uint16_t max_length,
                                              ChronoTimer timer_ttft,
                                              GenerationPerformanceResult* performance_result);
        void initialize();
        void finalize();

        // Prefix-only mode (action-model backbones): one group, layers [0, k), no decode programs.
        void validate_prefix_config() const;
        // Rows and RoPE positions of one prefix. Rows of input_embeds that neither token_ids nor a
        // queued producer writes keep earlier contents and must be masked.
        struct PrefixInputs
        {
            std::span<const uint32_t> token_ids; // Embedded at token_row.
            uint16_t token_row = 0;
            // Per row of the width, 1 for a real token and 0 for padding; empty keeps the RoPE rows.
            // Plain RoPE positions the rows at cumsum(valid) - 1; M-RoPE also needs `image`.
            std::span<const uint8_t> valid;
            std::span<const uint8_t> image; // Per row, 1 for an image row; empty: no image rows.
        };
        // Writes the embeddings of `ids` at prefix row `row`; rows the requests never rewrite (fixed
        // tokens) are written once.
        void write_prefix_embeddings(std::span<const uint32_t> ids, uint16_t row);
        // The [width, width] additive prefix attention mask, mapped for writing in place. Rows start
        // every row_bytes (MLA rows are padded to 16 bytes); flush_prefix_mask() publishes the writes.
        struct PrefixMaskView
        {
            std::span<std::byte> bytes;
            size_t row_bytes;
        };
        PrefixMaskView map_prefix_mask();
        void flush_prefix_mask();
        // Stages the inputs and queues layers [0, k); the caller runs the MLA queue.
        void queue_prefix(const PrefixInputs& inputs);
        // Output bindings that let an image encoder write its rows starting at `row`.
        std::map<uint8_t, MlaBufferSlice> make_prefix_image_outputs(uint32_t row);
        [[nodiscard]] uint16_t get_prefix_width() const { return cfg_.pipeline_cfg.input_token_group_size; }
        // The last layer of a prefix that keeps only K/V runs its pre stage alone.
        [[nodiscard]] bool is_prefix_kv_only_layer(uint8_t layer) const
        {
            return cfg_.prefix && !cfg_.prefix->keeps_hidden() && layer + 1 == cfg_.lm_cfg.num_hidden_layers;
        }
        void define_buffer_freq_table(const std::string& name, LayerType layer_type);
        [[nodiscard]] bool has_linear_attention_layers() const;
        [[nodiscard]] const LinearAttentionConfig& get_linear_attn_cfg() const;
        void define_buffers();
        void define_embedding_and_position_buffers();
        void define_sequence_buffers();
        void define_workspace_buffers();
        void define_output_buffers(std::span<const uint16_t> widths);
        template <class T_Key>
        void define_model(std::map<T_Key, MlaModelWithBuffer>& models,
                          const T_Key& key,
                          const std::filesystem::path& model_path,
                          const std::vector<MlaBufferSlice>& ifms,
                          const std::vector<MlaBufferSlice>& ofms);
        void define_attn_models_iter(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx);
        // Pre outputs consumed by the attention-cache and post stages.
        struct AttentionPreOutput
        {
            MlaBufferSlice query;
            MlaBufferSlice residual;
            bool uses_scales;
        };
        AttentionPreOutput define_attention_pre(LayerProgramKey key, uint16_t token_idx, bool define_pre);
        void define_attention_cache(CacheProgramKey key,
                                    uint8_t layer_idx,
                                    uint16_t token_idx,
                                    const MlaBufferSlice& query,
                                    const MlaBufferSlice& output);
        void define_attention_post(LayerProgramKey key,
                                   uint16_t token_idx,
                                   const MlaBufferSlice& residual,
                                   const MlaBufferSlice& cache_output,
                                   bool post_uses_embedding_scale);
        // Mixture-of-Experts post block: router + experts + weighted-sum (replaces post).
        void define_moe_post_models(uint16_t num_tokens,
                                    uint8_t layer_idx,
                                    const std::vector<MlaBufferSlice>& post_ifms,
                                    const std::vector<MlaBufferSlice>& post_ofms);
        // Runtime for one MoE post block: router -> host weight scatter -> experts ->
        // weighted-sum. Gated on cfg_.lm_cfg.is_moe().
        void run_moe_post(std::map<uint8_t, MlaBufferSlice>* ifm_map, uint16_t num_tokens, uint8_t layer_idx);
        [[nodiscard]] CacheProgramKey
        get_cache_model_key(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx) const;
        [[nodiscard]] uint16_t
        get_cache_token_idx_begin(uint16_t num_tokens, uint16_t token_idx, LayerType layer_type) const;
        void define_state_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        void define_conv_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        void define_linear_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        // After load: prefix-only linear-attention programs compiled without state ports bind without them.
        void fit_linear_state_ports();
        void define_models();
        void define_per_layer_models();

        // Stage programs are elf_files/<language_model_name>_<stage>_stage1_mla.elf.
        [[nodiscard]] std::string get_elf_name(std::string_view stage) const;
        [[nodiscard]] bool has_elf(std::string_view stage) const;
        std::filesystem::path reserve_elf(std::string_view stage);
        std::filesystem::path reserve_cache_elf(uint16_t num_tokens, uint16_t token_idx, bool use_sliding_cache);
        // Widths with compiled stage programs: the single-step width, plus the group width when
        // group models are in use and it differs.
        [[nodiscard]] std::vector<uint16_t> get_compiled_widths() const;
        // Per-layer-input projection widths: the speculative width for MTP targets and DFlash,
        // 1 otherwise, plus the group width when group models are in use.
        [[nodiscard]] std::vector<uint16_t> get_per_layer_widths() const;

        static constexpr uint16_t LongContextMinTokens  = 2048;
        static constexpr uint16_t MaxNumTokensAlignment = 1024;
        [[nodiscard]] uint16_t get_cache_mask_size(LayerType layer_type, uint16_t context_length, bool is_group) const
        {
            if (layer_type != LayerType::SlidingAttention
                && cfg_.pipeline_cfg.long_context_future_token_mask_size.has_value()
                && context_length > LongContextMinTokens)
            {
                return cfg_.pipeline_cfg.long_context_future_token_mask_size.value();
            }
            return is_group ? cfg_.pipeline_cfg.input_token_group_size : cfg_.pipeline_cfg.future_token_mask_size;
        }
        [[nodiscard]] uint16_t get_max_future_token_mask_size() const
        {
            return std::max(cfg_.pipeline_cfg.future_token_mask_size,
                            cfg_.pipeline_cfg.long_context_future_token_mask_size.value_or(0));
        }
        [[nodiscard]] bool uses_per_layer_inputs() const
        {
            return cfg_.model_type == "vlm-gemma4" && cfg_.lm_cfg.hidden_size_per_layer_input > 0;
        }
        // Layer 0's pre stage takes the quantized-embedding scales, except on Gemma4 MTP drafts.
        [[nodiscard]] bool uses_pre_embedding_scale(uint8_t layer_idx) const
        {
            return cfg_.pipeline_cfg.quantize_embeddings && layer_idx == 0 && !cfg_.lm_cfg.is_gemma4_mtp_draft();
        }
        void init_state_checkpoint_capture(size_t input_token_count, uint16_t stable_prefix_token_count);
        uint16_t prepare_state_checkpoints_for_prefill(uint16_t num_cached_tokens);
        void upload_group_future_token_masks(uint16_t num_tokens, uint16_t token_idx);
        void save_state_checkpoint(uint16_t token_count, uint16_t num_tokens, uint16_t valid_tokens, bool is_prefill);
        std::optional<size_t> select_state_checkpoint_slot(uint16_t token_count, bool is_prefill);
        void move_state_tail_for_decode(uint16_t valid_tokens);

        uint16_t set_input_text_embeds(std::span<const uint32_t> input_token_ids);
        void stage_embedding_rows(LanguageModel& source_model,
                                  std::span<const uint32_t> token_ids,
                                  MlaBuffer& destination,
                                  MlaBuffer* destination_scales = nullptr);
        void run_model_once_for_loglikelihood_logits(uint16_t token_idx, uint32_t input_token_id);
        LogLikelihoodResult
        run_model_once_for_loglikelihood(uint16_t token_idx, uint32_t input_token_id, uint32_t target_token_id);
        [[nodiscard]] std::vector<uint32_t> get_per_layer_token_ids(std::span<const uint32_t> input_token_ids) const;
        void upload_per_layer_embedding_rows(std::span<const uint32_t> token_ids,
                                             uint16_t num_tokens,
                                             uint16_t valid_tokens = 0);
        void init_cache_layout();
        void
        compute_and_upload_per_layer_inputs_prefill(uint16_t num_tokens, uint16_t token_idx, uint16_t num_input_tokens);
        uint32_t calc_next_token_id(MlaBuffer* buf_ptr);
        struct LmHeadLogitView;
        void
        prepare_lm_head_logit_views(uint16_t num_tokens, uint16_t output_rows, std::vector<LmHeadLogitView>& views);
        static uint32_t argmax_lm_head_row(std::span<const LmHeadLogitView> views, uint16_t row);
        static uint32_t read_lm_head_logit_row(std::span<const LmHeadLogitView> views, uint16_t row);
        uint32_t argmax_gemma4_mtp_masked_row(uint16_t num_tokens, uint16_t row);
        std::vector<uint32_t> argmax_lm_head_rows(uint16_t num_tokens,
                                                  uint16_t valid_tokens,
                                                  std::span<const uint32_t> expected_draft_tokens);
        std::vector<Eigen::bfloat16> read_embedding_row_bf16(uint32_t token_id);
        std::vector<Eigen::bfloat16> read_gemma4_mtp_target_hidden_rows(uint16_t num_tokens, uint16_t valid_tokens);
        // Uploads whole tables to the workspace's global (and, when given, local) RoPE buffers.
        void upload_rope_tables(const RopeTable& global, const RopeTable* local = nullptr);
        static void upload_rope_rows(const RopeTable& host,
                                     std::span<const int32_t> positions,
                                     uint16_t width,
                                     MlaBuffer& real,
                                     MlaBuffer& imag);
        void upload_gemma4_mtp_freq_rows(uint16_t num_tokens, uint16_t position_id, uint16_t valid_tokens);
        void upload_gemma4_mtp_causal_mask(MlaBuffer& buffer,
                                           uint16_t num_tokens,
                                           uint16_t first_visible_token_count,
                                           uint16_t valid_tokens,
                                           uint16_t cache_token_idx_begin,
                                           uint16_t context_length,
                                           uint16_t sliding_window = 0);
        Gemma4MtpTargetBatchResult run_gemma4_mtp_target_batch(uint16_t token_idx, std::span<const uint32_t> token_ids);
        Gemma4MtpDraftStepResult run_gemma4_mtp_draft_step(LanguageModel& target_lm,
                                                           uint32_t token_id,
                                                           const std::vector<Eigen::bfloat16>& hidden_state,
                                                           uint16_t query_position_id,
                                                           uint16_t shared_kv_len);

        uint32_t prefill(std::span<const uint32_t> input_token_ids,
                         uint16_t num_cached_tokens,
                         std::optional<ChronoTimer> timer_ttft,
                         std::vector<double>* durations,
                         uint32_t* cached_prompt_tokens = nullptr);
        void decode(uint16_t num_input_tokens, uint32_t token_id, std::vector<double>* durations);
        void notify_first_token(uint32_t token_id, double duration);
        void notify_new_token(uint32_t token_id, double duration, bool from_draft = false);
        void notify_cache_full() const;
        void notify_stop() const;
        void notify_interrupt() const;

        std::optional<uint32_t> image_token_id_;
        std::optional<uint32_t> pad_token_id_;
        std::optional<uint32_t> audio_token_id_;

        bool is_media_token(uint32_t token) const { return token == image_token_id_ || token == audio_token_id_; }
        bool use_group_token_models_;
        bool lm_head_returns_logits_;

        // Preresolved handles + staging for the MoE host round-trip, one per MoE variant.
        struct MoeHostCache;
        std::vector<MoeHostCache> moe_host_;
        void init_moe_host_cache();
        MoeHostCache& get_moe_host(uint16_t moe_nt);
    };

} // namespace simaai::llima
