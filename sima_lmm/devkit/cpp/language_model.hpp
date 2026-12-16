#ifndef _SIMA_LLIMA_LANGUAGE_MODEL_
#define _SIMA_LLIMA_LANGUAGE_MODEL_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

#include "base_model.hpp"
#include "eagle_helpers.hpp"
#include "expert_streaming.hpp"
#include "rope_utils.hpp"
#include "text_streamer.hpp"

namespace simaai {
namespace llima {

struct EmbeddingOffload;

struct LogLikelihoodResult {
    double logprob;
    bool is_greedy;
};

struct GenerationPerformanceResult {
    std::vector<double> token_durations;
    uint32_t generated_tokens = 0;
    std::optional<uint32_t> accepted_draft_tokens;
};

// Pre/post maps use (num_tokens, layer_idx, 0). Cache maps use
// (num_tokens, cache_kind, aligned_cache_token_idx).
using LanguageModelMapKey = std::tuple<uint16_t, uint8_t, uint16_t>;
using LanguageModelMap = std::map<LanguageModelMapKey, MLAModelWithBuffer>;

class LanguageModel : public BaseModel<VlmConfig> {
    public:
        // Existing disk-loading overload; preserves source compatibility.
        LanguageModel(
            std::filesystem::path model_path,
            std::set<uint32_t> stop_token_ids,
            std::optional<uint32_t> image_token_id,
            std::optional<uint32_t> pad_token_id,
            TextStreamer& text_streamer
        );
        // Reads the model files through file_provider (nullptr = from disk).
        LanguageModel(
            std::filesystem::path model_path,
            std::set<uint32_t> stop_token_ids,
            std::optional<uint32_t> image_token_id,
            std::optional<uint32_t> pad_token_id,
            TextStreamer& text_streamer,
            std::shared_ptr<FileProvider> file_provider
        );
        virtual ~LanguageModel() override { _finalize(); }

        std::vector<std::map<uint8_t, MLABufferSlice>> create_input_buffers(
            std::span<const uint32_t> input_token_ids
        );
        std::optional<std::vector<uint32_t>> run_model(
            std::span<const uint32_t> input_token_ids,
            std::optional<ChronoTimer> timer_ttft = std::nullopt,
            std::optional<uint16_t> override_max_num_tokens = std::nullopt,
            std::optional<std::set<uint32_t>> override_stop_token_ids = std::nullopt,
            uint16_t stable_prefix_token_count = 0
        );
        uint32_t run_model_prefill(
            std::span<const uint32_t> input_token_ids,
            uint16_t num_cached_tokens,
            std::optional<ChronoTimer> = std::nullopt
        );
        void run_model_decode(uint16_t num_input_tokens, uint32_t token_id);
        uint32_t run_model_once(
            uint16_t num_tokens,
            uint16_t token_idx,
            uint16_t num_input_tokens,
            uint32_t token_id,
            std::vector<Eigen::bfloat16>* logits_ptr = nullptr
        );
        LogLikelihoodResult run_model_for_loglikelihood(
            std::span<const uint32_t> input_token_ids,
            size_t continuation_start,
            std::span<const uint32_t> continuation_token_ids,
            bool use_group_prefill = true
        );
        // Speculative-decoding entry point: target invokes this, passing the
        // draft as a reference. Returns the newly generated token IDs, or
        // std::nullopt when generation aborted (e.g. cache full pre-init).
        // Caller is responsible for serializing concurrent invocations.
        std::optional<std::vector<uint32_t>> run_model_speculative_decoding(
            LanguageModel& draft_lm,
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens = std::nullopt,
            std::optional<ChronoTimer> timer_ttft = std::nullopt,
            GenerationPerformanceResult* performance_result = nullptr
        );
        std::optional<std::vector<uint32_t>> run_model_speculative_decoding(
            LanguageModel& draft_lm,
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens,
            std::optional<ChronoTimer> timer_ttft,
            GenerationPerformanceResult* performance_result,
            uint16_t stable_prefix_token_count
        );
        std::optional<std::vector<uint32_t>> run_model_gemma4_mtp(
            LanguageModel& draft_lm,
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens = std::nullopt,
            std::optional<ChronoTimer> timer_ttft = std::nullopt,
            GenerationPerformanceResult* performance_result = nullptr
        );
        void stop_model() { _is_running = false; }

        void set_reloc(const std::string& reloc_name);
        void unset_reloc();

        LanguageModelMap& get_model_map(const std::string& model_type);
        uint16_t set_max_num_tokens(std::optional<uint16_t> max_num_tokens);
        auto get_max_num_tokens() const { return _max_num_tokens; }
        std::set<uint32_t> set_stop_token_ids(std::optional<std::set<uint32_t>> stop_token_ids);
        const auto& get_stop_token_ids() const { return _stop_token_ids; }
        void clear_cached_token_ids() { _cached_token_ids.clear(); }
        uint32_t get_cached_first_generated_token() const {
            return _cached_first_generated_token;
        }

        // Captured hidden states from layers 2, N/2, N-3 during prefill (spec decoding).
        // Populated by run_model_once when queue is disabled and spec mode is active.
        const std::vector<std::vector<Eigen::bfloat16>>& get_eagle3_intermediate_hidden_states() const {
            return _eagle3_intermediate_hidden_states;
        }

        // Result of initialize_tree.
        struct InitTreeResult {
            std::vector<uint32_t> draft_tokens;
            std::vector<std::vector<int32_t>> retrieve_indices;
            eagle_helpers::EagleTreeMask tree_mask;  // 4D (1, 1, N, N)
            std::vector<int32_t> tree_position_ids;
            std::vector<std::vector<Eigen::bfloat16>> hidden_states;  // 3 captured layers
            uint32_t token;                                            // root token
            std::chrono::steady_clock::time_point root_ready_time;
            double time_to_first_token;
        };

        // Result of topk_generate.
        struct TopkGenerateResult {
            std::vector<uint32_t> draft_tokens;
            std::vector<std::vector<int32_t>> retrieve_indices;
            eagle_helpers::EagleTreeMask tree_mask;  // 4D (1, 1, N, N)
            std::vector<int32_t> tree_position_ids;
        };

        // Draft-side tree expansion. `hidden_states` is (seq_length × 3*hidden_size)
        // target captures for prefill, or (K × hidden_size) per-iter for decode.
        TopkGenerateResult topk_generate(
            LanguageModel& target_lm,
            std::vector<uint32_t> input_ids,
            std::vector<Eigen::bfloat16> hidden_states,
            int num_cached_tokens,
            bool is_prefill
        );

        // Result of run_eagle3_draft_model (lm_head is fused into post_model).
        struct DraftForwardResult {
            std::vector<Eigen::bfloat16> hidden_states;  // (seq_length, hidden_size)
            std::vector<Eigen::bfloat16> logits;         // (num_tokens, draft_vocab_size)
        };

        struct Gemma4MtpTargetBatchResult {
            std::vector<uint32_t> next_token_ids;
            std::vector<Eigen::bfloat16> hidden_states;
        };

        struct Gemma4MtpDraftStepResult {
            uint32_t token_id;
            std::vector<Eigen::bfloat16> projected_hidden_state;  // (backbone_hidden_size)
        };

        // Draft model forward with lm_head fused. is_prefill picks n128 (with FC
        // fusion on 3*hidden_size captures) vs n5 (single-layer hidden_size input).
        DraftForwardResult run_eagle3_draft_model(
            LanguageModel& target_lm,
            std::vector<Eigen::bfloat16> hidden_states,
            std::vector<uint32_t> input_ids,
            std::optional<std::vector<uint8_t>> attention_mask,
            std::optional<std::vector<int32_t>> position_ids,
            int num_cached_tokens,
            bool is_prefill
        );

        // Result of run_eagle3_target_verify.
        struct TargetVerifyResult {
            std::vector<uint32_t> next_token_ids;                     // target argmax per node
            std::vector<std::vector<Eigen::bfloat16>> hidden_states;   // 3 captures, each (num_tokens, hidden_size)
        };

        // Target verify (n16). position_ids are absolute. Captures hidden states
        // at layers 2, N/2, N-3. KV write offset is baked via model_key.
        TargetVerifyResult run_eagle3_target_verify(
            std::vector<uint32_t> input_ids,
            std::vector<int32_t> position_ids
        );

        // Result of tree_decoding.
        struct TreeDecodingResult {
            std::vector<int32_t> next_token_ids;          // flat (n_paths × max_depth)
            std::vector<Eigen::bfloat16> hidden_states;   // flat (K × 3 × hidden_size)
        };

        // Tree decoding: target verify + retrieve_indices logit gather +
        // concat of the 3 layer captures.
        TreeDecodingResult tree_decoding(
            std::vector<uint32_t> tree_candidates,
            std::vector<int32_t> tree_position_ids,
            std::span<const uint32_t> input_ids,
            const std::vector<std::vector<int32_t>>& retrieve_indices
        );

        // Target prefill + initial topk_generate. input_ids is by-value so the
        // body can append the root token before passing to topk_generate.
        InitTreeResult initialize_tree(
            LanguageModel& draft_lm,
            std::vector<uint32_t> input_ids,
            int num_cached_tokens,
            ChronoTimer timer_ttft
        );

        // Gather the accepted path's scattered KVs (at select_indices) and move
        // them to contiguous positions starting at prev_input_len. Updates
        // _kv_cache_len. Operates on all layers' cache_{key,val}_l{i} buffers.
        void compact_kv_after_accept(
            std::span<const uint16_t> select_indices,
            uint16_t prev_input_len
        );

        // Per-iter update after target verify + accept/reject: compacts KV to the
        // accepted path and builds the next tree from the target bonus token.
        struct UpdateInferenceInputsResult {
            std::vector<uint32_t> input_ids;                       // old + accepted + bonus
            std::vector<uint32_t> draft_tokens;                    // next round's tree tokens
            std::vector<std::vector<int32_t>> retrieve_indices;    // next round
            eagle_helpers::EagleTreeMask tree_mask;                // next round
            std::vector<int32_t> tree_position_ids;                // next round
            int32_t new_token;                                     // accumulated generated-token count
            uint32_t bonus_token;
        };

        UpdateInferenceInputsResult update_inference_inputs(
            LanguageModel& draft_lm,
            std::vector<uint32_t> input_ids,
            const std::vector<std::vector<int32_t>>& candidates,
            size_t best_candidate,
            int32_t accept_length,
            const std::vector<std::vector<int32_t>>& retrieve_indices,
            int32_t new_token,
            const std::vector<Eigen::bfloat16>& hidden_state_new,
            uint32_t bonus_token
        );

        // Number of tokens currently in the KV cache (set by prefill, advanced by decode).
        uint16_t get_kv_cache_len() const { return _kv_cache_len; }
        void set_kv_cache_len(uint16_t len) { _kv_cache_len = len; }

        // Current spec round's tree mask, shared between target and draft via
        // shared_ptr. nullptr = "no tree active". Cleared on both at round start.
        std::shared_ptr<eagle_helpers::EagleTreeMask> _eagle3_tree_mask;

        // eye(topk) identity, built once (draft only). Depth-loop seed.
        eagle_helpers::EagleTreeMask _eagle3_tree_mask_init;

        // zeros(topk); used in depth loop as position_ids = len_posi + offsets.
        std::vector<int32_t> _eagle3_position_ids;

        // Cumulative draft KV position. Reset per round; advanced by hidden_rows
        // after each first draft_forward in topk_generate.
        size_t _eagle3_stable_kv = 0;

    private:
        std::optional<uint32_t> _run_model_decode_with_tail(uint16_t num_input_tokens, uint32_t token_id);
        std::shared_ptr<EmbeddingOffload> _embedding_offload;
        void _gather_embedding_rows(
            std::span<const uint32_t> ids, MLABuffer& destination,
            MLABuffer* scales, size_t row_begin = 0
        );
        void _prepare_offloaded_prompt(uint16_t num_tokens, uint16_t token_idx);
        void _define_draft_fc_models();
        void _define_dflash_models();
        void _append_dflash_context(
            LanguageModel& target_lm, uint16_t num_tokens,
            uint16_t token_idx, uint16_t valid_tokens
        );
        struct DFlashScratch;
        MLABuffer* _get_dflash_hidden_buffer(uint16_t num_tokens, uint8_t layer_idx);
        void _bind_dflash_linear_conv_state(uint16_t prefix_tokens);
        void _resolve_dflash_linear_state(uint16_t prefix_tokens);
        void _commit_dflash_linear_state(uint16_t prefix_tokens);
        void _save_dflash_state_checkpoint(
            uint16_t token_count, uint16_t prefix_tokens
        );
        void _upload_dflash_attention_mask(
            uint16_t num_tokens, uint16_t token_idx,
            uint8_t layer_idx, bool bidirectional,
            std::vector<Eigen::bfloat16>& mask
        );
        std::pair<uint16_t, uint32_t> _run_dflash_target_verify(
            std::span<const uint32_t> input_ids, uint16_t token_idx,
            DFlashScratch& scratch
        );
        const std::vector<uint32_t>& _run_dflash_draft(
            LanguageModel& target_lm, uint32_t anchor_token, uint16_t token_idx,
            DFlashScratch& scratch
        );
        std::optional<std::vector<uint32_t>> _run_model_dflash_speculative_decoding(
            LanguageModel& draft_lm,
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens,
            std::optional<ChronoTimer> timer_ttft,
            GenerationPerformanceResult* performance_result,
            uint16_t stable_prefix_token_count
        );
        std::optional<std::vector<uint32_t>> _run_model_eagle3_speculative_decoding(
            LanguageModel& draft_lm,
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens,
            std::optional<ChronoTimer> timer_ttft,
            GenerationPerformanceResult* performance_result
        );
        struct CachedState {
            // Hidden-layer indices belonging to this stateful family.
            std::vector<uint8_t> layer_indices;
            // MLA buffer name prefix; full name is `{prefix}{layer_idx}`.
            std::string buffer_name_prefix;
            // Sequence positions in one tail snapshot (e.g. conv_L_cache - 1).
            uint16_t tail_len;
            // Elements per sequence position (e.g. hidden_size).
            uint32_t num_elems;
            // Bytes per element.
            size_t elem_size;
            // Bytes per tail snapshot = tail_len * num_elems * elem_size.
            size_t tail_bytes;
            // Group prefill models output only one final state row, not per-token state history.
            bool prefill_single_output = false;
            // Tail snapshots indexed as [layer_slot][checkpoint_slot][byte_offset].
            std::vector<std::vector<std::vector<uint8_t>>> checkpoints;
        };
        struct AttentionBindingBuffers {
            MLABuffer* key = nullptr;
            MLABuffer* value = nullptr;
            MLABuffer* key_scale = nullptr;
            MLABuffer* value_scale = nullptr;
        };
        struct BoundAttentionModels {
            MLAModelWithBuffer* pre;
            MLAModelWithBuffer* cache;
            MLAModelWithBuffer* post;
        };

        virtual void _initialize() override;
        virtual void _finalize() override;
        void _define_buffer_freq_table(const std::string& name, uint32_t rope_dimension_count);
        bool _has_linear_attention_layers() const;
        const LinearAttentionConfig& _linear_attn_cfg() const;
        virtual void _define_buffers() override;
        void _define_model(
            const std::string& model_type,
            const LanguageModelMapKey& key,
            const std::filesystem::path& model_path,
            const std::vector<MLABufferSlice>& ifms,
            const std::vector<MLABufferSlice>& ofms
        );
        void _define_attn_models_iter(uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx);
        // Mixture-of-Experts post block: router + experts + weighted-sum (replaces post).
        void _define_moe_post_models(
            uint16_t num_tokens, uint8_t layer_idx,
            const std::vector<MLABufferSlice>& post_ifms,
            const std::vector<MLABufferSlice>& post_ofms
        );
        // Runtime for one MoE post block: router -> host weight scatter -> experts ->
        // weighted-sum. Gated on _cfg.lm_cfg.is_moe().
        void _run_moe_post(
            std::map<uint8_t, MLABufferSlice>* ifm_map,
            uint16_t num_tokens, uint8_t layer_idx
        );
        // Streamed MoE (Qwen3-Next): router (+ shared expert) seeds an accumulator, then one
        // expert-template job per selected expert adds weight * expert(norm_hidden). The last
        // job writes the layer output; the last layer adds the final head.
        void _define_streamed_moe_models(
            uint16_t num_tokens, uint8_t layer_idx,
            const std::vector<MLABufferSlice>& router_ifms,
            const std::vector<MLABufferSlice>& post_ofms
        );
        void _run_streamed_moe_post(
            std::map<uint8_t, MLABufferSlice>* ifm_map,
            uint16_t num_tokens, uint8_t layer_idx
        );
        // Queues one accumulate job per expert in chain order (rebinding template slots
        // between queue flushes when the chain is longer than the slot pool).
        // while_reading runs once, after the cached experts are submitted and before waiting
        // for this layer's storage reads (idle host time).
        void _queue_expert_chain(
            uint16_t moe_nt, uint8_t layer_idx,
            std::span<const uint32_t> experts,
            std::span<const MLABufferSlice> weights,
            const MLABufferSlice& output,
            const std::function<void()>& while_reading = {},
            std::span<const MLABufferSlice> selectors = {}
        );
        void _init_expert_streaming();
        void _expert_selftest();
        bool _expert_trace = false;
        bool _expert_stats = false;
        std::chrono::steady_clock::time_point _router_done;
        // Next-layer prediction started during a decode layer, consumed while the next layer's
        // router runs on the MLA.
        BackgroundWorker _prediction_worker;    // predicts and issues the prefetch reads
        bool _batched_dispatch = false;          // SIMA_LLIMA_BATCHED_DISPATCH
        // Approximation, off by default: decode skips experts whose routing weight is below
        // this (SIMA_LLIMA_EXPERT_MIN_WEIGHT); the remaining weights are not renormalized.
        float _expert_min_weight = 0.0f;
        uint8_t _pending_prediction_layer = 0;
        void _issue_prefetch(uint8_t layer_idx, const std::vector<uint32_t>& predicted);
        void _flush(ExpertPhaseStats& stats);  // run queued jobs (batched or async), timed
        std::unique_ptr<ExpertPredictor> _expert_predictor;
        int _moe_phase = 0;                   // 0 prefill, 1 decode
        bool _prefetch_early = true;          // SIMA_LLIMA_EXPERT_PREFETCH_EARLY
        uint16_t _moe_valid_rows = 1;         // prompt rows in the current chunk
        uint16_t _short_prefill_tokens = 0;   // SIMA_LLIMA_SHORT_PREFILL_TOKENS
        // Streamed MoE: prompts this short run token by token on the decode models, which use
        // the larger decode expert cache, instead of a padded 128-token chunk.
        bool _use_token_prefill(int new_tokens) const {
            return _cfg.lm_cfg.is_streamed_moe() && new_tokens > 0
                && new_tokens <= _short_prefill_tokens;
        }
        ExpertPhaseStats _moe_stats[2];
        void _report_moe_stats(int phase, double seconds, uint64_t tokens);
        LanguageModelMapKey _get_cache_model_key(
            uint16_t num_tokens, uint16_t token_idx, uint8_t layer_idx
        ) const;
        uint16_t _get_cache_token_idx_begin(
            uint16_t num_tokens, uint16_t token_idx, const std::string& layer_type
        ) const;
        BoundAttentionModels _bind_attn_models(
            uint16_t num_tokens,
            uint16_t token_idx,
            uint8_t layer_idx,
            MLABuffer* embedding_scale_buf = nullptr,
            uint32_t embedding_scale_row = 0
        );
        void _define_state_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        void _define_conv_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        void _define_linear_models_iter(uint16_t num_tokens, uint8_t layer_idx);
        void _define_models();
        void _define_per_layer_models();
        std::filesystem::path _get_elf_path_pre(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_cache(
            uint16_t num_tokens,
            uint16_t token_idx,
            bool use_sliding_cache
        );
        std::filesystem::path _get_elf_path_post(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_router(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_expert(
            uint16_t num_tokens, uint8_t layer_idx, uint16_t expert_idx
        );
        std::filesystem::path _get_elf_path_weightedsum(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_expert_template(uint16_t num_tokens);
        std::optional<std::filesystem::path> _get_elf_path_expert_fused_template();
        // Decode routing on the host (MixtureOfExpertsConfig::host_topk): fills indices with the
        // top_k experts from n1_router_logits and returns their weights.
        std::vector<Eigen::bfloat16> _host_topk(std::vector<int32_t>& indices);
        std::filesystem::path _get_elf_path_final_head(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_conv(uint16_t num_tokens, uint8_t layer_idx);
        std::filesystem::path _get_elf_path_conv_final(uint8_t layer_idx);
        std::filesystem::path _get_elf_path_per_layer(uint16_t num_tokens);
        std::filesystem::path _get_elf_path_linear(uint16_t num_tokens, uint8_t layer_idx);
        static constexpr uint16_t LONG_CONTEXT_MIN_TOKENS = 2048;
        static constexpr uint16_t MAX_NUM_TOKENS_ALIGNMENT = 1024;
        uint16_t _get_cache_mask_size(
            std::string_view layer_type, uint16_t context_length, bool is_group
        ) const {
            if (
                layer_type != "sliding_attention"
                && _cfg.pipeline_cfg.long_context_future_token_mask_size.has_value()
                && context_length > LONG_CONTEXT_MIN_TOKENS
            ) {
                return _cfg.pipeline_cfg.long_context_future_token_mask_size.value();
            }
            return is_group
                ? _cfg.pipeline_cfg.input_token_group_size
                : _cfg.pipeline_cfg.future_token_mask_size;
        }
        uint16_t _get_max_future_token_mask_size() const {
            return std::max(
                _cfg.pipeline_cfg.future_token_mask_size,
                _cfg.pipeline_cfg.long_context_future_token_mask_size.value_or(0)
            );
        }
        bool _uses_per_layer_inputs() const {
            return _cfg.model_type == "vlm-gemma4" && _cfg.lm_cfg.hidden_size_per_layer_input > 0;
        }
        void _init_state_checkpoint_capture(
            size_t input_token_count, uint16_t stable_prefix_token_count
        );
        uint16_t _prepare_state_checkpoints_for_prefill(uint16_t num_cached_tokens);
        void _upload_group_future_token_masks(uint16_t num_tokens, uint16_t token_idx);
        void _save_state_checkpoint(
            uint16_t token_count, uint16_t num_tokens, uint16_t valid_tokens, bool is_prefill
        );
        std::optional<size_t> _select_state_checkpoint_slot(
            uint16_t token_count, bool is_prefill
        );
        void _move_state_tail_for_decode(uint16_t valid_tokens);

        uint16_t _set_input_text_embeds(std::span<const uint32_t> input_token_ids);
        void _stage_embedding_rows(
            LanguageModel& source_model,
            std::span<const uint32_t> token_ids,
            MLABuffer& destination,
            MLABuffer* destination_scales = nullptr
        );
        void _run_model_once_for_loglikelihood_logits(
            uint16_t token_idx, uint32_t input_token_id
        );
        LogLikelihoodResult _run_model_once_for_loglikelihood(
            uint16_t token_idx, uint32_t input_token_id, uint32_t target_token_id
        );
        std::vector<uint32_t> _get_per_layer_token_ids(
            std::span<const uint32_t> input_token_ids
        ) const;
        void _upload_per_layer_embedding_rows(
            std::span<const uint32_t> token_ids, uint16_t num_tokens,
            uint16_t valid_tokens = 0
        );
        void _load_per_layer_embeddings();
        void _compute_and_upload_per_layer_inputs_prefill(
            uint16_t num_tokens, uint16_t token_idx, uint16_t num_input_tokens
        );
        uint32_t _calc_next_token_id(MLABuffer* buf_ptr);
        struct LMHeadLogitView {
            MLABuffer* buffer;
            const uint8_t* data;
            size_t row_bytes;
            uint32_t vocab_begin;
            uint32_t width;
        };
        void _prepare_lm_head_logit_views(
            uint16_t num_tokens, uint16_t output_rows, std::vector<LMHeadLogitView>& views
        );
        static uint32_t _argmax_lm_head_row(
            std::span<const LMHeadLogitView> views, uint16_t row
        );
        uint32_t _argmax_gemma4_mtp_masked_row(uint16_t num_tokens, uint16_t row);
        std::vector<uint32_t> _argmax_lm_head_rows(
            uint16_t num_tokens, uint16_t valid_tokens,
            std::span<const uint32_t> expected_draft_tokens
        );
        std::vector<Eigen::bfloat16> _read_embedding_row_bf16(uint32_t token_id);
        std::vector<Eigen::bfloat16> _read_gemma4_mtp_target_hidden_rows(
            uint16_t num_tokens, uint16_t valid_tokens
        );
        void _upload_gemma4_mtp_freq_rows(
            uint16_t num_tokens, uint16_t position_id, uint16_t valid_tokens
        );
        void _upload_gemma4_mtp_causal_mask(
            MLABuffer& buffer,
            uint16_t num_tokens,
            uint16_t first_visible_token_count,
            uint16_t valid_tokens,
            uint16_t cache_token_idx_begin,
            uint16_t context_length,
            uint16_t sliding_window = 0
        );
        uint8_t _find_gemma4_mtp_target_kv_layer(std::string_view layer_type) const;
        std::vector<uint8_t> _prepare_gemma4_mtp_shared_kv_layers(
            const LanguageModel& target_lm
        ) const;
        void _bind_kv_cache_inputs(
            LanguageModel& kv_owner,
            uint8_t source_layer,
            std::map<uint8_t, MLABufferSlice>& cache_ifm_map,
            uint8_t cache_ifm_idx,
            uint16_t cache_token_idx_begin,
            uint16_t aligned_eff_num_cached_tokens,
            bool has_future_token_mask
        );
        Gemma4MtpTargetBatchResult _run_gemma4_mtp_target_batch(
            uint16_t token_idx, std::span<const uint32_t> token_ids
        );
        Gemma4MtpDraftStepResult _run_gemma4_mtp_draft_step(
            LanguageModel& target_lm,
            std::span<const uint8_t> shared_kv_layers,
            uint32_t token_id,
            const std::vector<Eigen::bfloat16>& hidden_state,
            uint16_t query_position_id,
            uint16_t shared_kv_len
        );

        void _notify_first_token(uint32_t token_id, double duration);
        void _notify_new_token(
            uint32_t token_id, double duration, bool from_draft = false
        );
        void _notify_cache_full() const;
        void _notify_stop() const;
        void _notify_interrupt() const;

        std::set<uint32_t> _stop_token_ids;
        std::optional<uint32_t> _image_token_id;
        std::optional<uint32_t> _pad_token_id;
        uint16_t _max_num_tokens;
        TextStreamer& _text_streamer;
        bool _use_group_token_models;
        bool _need_argmax;

        LanguageModelMap _pre_model_map;
        LanguageModelMap _cache_model_map;
        LanguageModelMap _post_model_map;
        LanguageModelMap _conv_model_map;
        LanguageModelMap _conv_final_model_map;
        LanguageModelMap _per_layer_model_map;
        LanguageModelMap _linear_model_map;
        // Mixture-of-Experts maps. router/weightedsum are keyed like post
        // ({num_tokens, layer_idx, 0}); the expert map repurposes the third key slot
        // as the expert index ({num_tokens, layer_idx, expert_idx}).
        LanguageModelMap _router_model_map;
        LanguageModelMap _expert_model_map;
        LanguageModelMap _weightedsum_model_map;
        // Preresolved handles + staging for the MoE host round-trip, one per MoE variant.
        struct MoeHostCache {
            uint16_t num_tokens = 0;             // the moe_nt this entry serves
            MLABuffer* values = nullptr;         // n{nt}_router_values
            MLABuffer* indices = nullptr;        // n{nt}_router_indices
            MLABuffer* weights = nullptr;        // n{nt}_router_weights
            std::vector<MLABuffer*> expert_out;  // top_k decode slots or num_experts prefill outputs
            // Decode only: top_k OFM overrides routing each expert into its combine slot.
            std::vector<std::map<uint8_t, MLABufferSlice>> slot_ofm;
            // Host staging, sized once; never reallocated on the critical path.
            std::vector<Eigen::bfloat16> values_scratch;   // nt * top_k
            std::vector<int32_t> indices_scratch;          // nt * top_k
            std::vector<Eigen::bfloat16> weights_scratch;  // nt * num_experts
            std::vector<uint8_t> activated_scratch;        // num_experts (prefill only)
        };
        std::vector<MoeHostCache> _moe_host;
        // Streamed MoE state. Slot pools are keyed by token width; the final head by
        // {1, last_layer, 0}; the layer output of each router is kept for its expert chain.
        std::map<uint16_t, ExpertWidthState> _expert_widths;
        bool _expert_options_loaded = false;
        LanguageModelMap _final_head_model_map;
        std::map<LanguageModelMapKey, MLABufferSlice> _streamed_moe_output;
        ExpertStreamingOptions _expert_options;
        uint16_t _expert_packed_tokens = 0;
        void _init_moe_host_cache();
        MoeHostCache& _get_moe_host(uint16_t moe_nt);

        // Draft-only context-fusion models indexed by their compiled width.
        std::map<uint16_t, MLAModelWithBuffer> _fc_model_map;
        LanguageModelMap _dflash_context_model_map;
        LanguageModelMap _dflash_state_resolver_model_map;
        uint16_t _dflash_resolved_prefix = 0;

        std::vector<AttentionBindingBuffers> _attention_binding_buffers;
        MLABuffer* _global_freq_real = nullptr;
        MLABuffer* _global_freq_imag = nullptr;
        MLABuffer* _local_freq_real = nullptr;
        MLABuffer* _local_freq_imag = nullptr;

        RopeTable _master_rope_table;
        RopeTable _global_freq_host;  // pristine CPU copy; source for tree-RoPE rows
        RopeTable _local_freq_host;   // empty if SWA not enabled

        bool _has_image_token;

        Eigen::bfloat16* _embeddings_tensor_ptr;
        size_t _per_layer_embedding_rows_per_shard = 0;
        std::vector<MLABuffer*> _per_layer_embedding_shards;
        std::vector<uint32_t> _prompt_per_layer_token_ids;
        std::vector<uint32_t> _cached_token_ids;
        uint32_t _cached_first_generated_token;
        // Full-match cache: prior turn's tree state. Restored only when the
        // matching token prefix also has the same prompt length.
        std::vector<uint32_t> _cached_draft_tokens;
        std::vector<std::vector<int32_t>> _cached_retrieve_indices;
        eagle_helpers::EagleTreeMask _cached_tree_mask;
        std::vector<int32_t> _cached_tree_position_ids;
        uint16_t _cached_eagle3_prompt_len = 0;
        size_t _cached_eagle3_stable_kv = 0;
        uint16_t _kv_cache_len = 0;  // tokens in KV cache; set by prefill, advanced by decode
        std::vector<int32_t> _d2t;   // draft-to-target vocab offsets (draft only)
        std::vector<uint32_t> _gemma4_token_ordering;
        std::vector<uint16_t> _checkpoint_boundaries;
        std::vector<CachedState> _cached_states;
        // Positions are zero for unused slots. Slot 0 is reserved only for a system/tool prefix.
        std::array<uint16_t, 4> _state_checkpoint_positions{};
        bool _capture_state_checkpoints = false;
        uint8_t _writable_checkpoint_slots = 0;
        uint16_t _system_checkpoint_position = 0;
        size_t _rolling_checkpoint_slot = 0;

        std::vector<std::vector<Eigen::bfloat16>> _eagle3_intermediate_hidden_states;
        std::optional<std::vector<Eigen::bfloat16>> _gemma4_mtp_prefill_hidden_state;

        std::atomic<bool> _is_running;
        std::optional<std::string> _reloc_name;
};

}
}

#endif
