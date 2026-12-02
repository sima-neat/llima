#include <cstring>
//**************************************************************************
//||                        SiMa.ai CONFIDENTIAL                          ||
//||   Unpublished Copyright (c) 2022-2026 SiMa.ai, All Rights Reserved.  ||
//**************************************************************************
// NOTICE:  All information contained herein is, and remains the property of
// SiMa.ai. The intellectual and technical concepts contained herein are
// proprietary to SiMa and may be covered by U.S. and Foreign Patents,
// patents in process, and are protected by trade secret or copyright law.
//
// Dissemination of this information or reproduction of this material is
// strictly forbidden unless prior written permission is obtained from
// SiMa.ai.  Access to the source code contained herein is hereby forbidden
// to anyone except current SiMa.ai employees, managers or contractors who
// have executed Confidentiality and Non-disclosure agreements explicitly
// covering such access.
//
// The copyright notice above does not evidence any actual or intended
// publication or disclosure  of  this source code, which includes information
// that is confidential and/or proprietary, and is a trade secret, of SiMa.ai.
//
// ANY REPRODUCTION, MODIFICATION, DISTRIBUTION, PUBLIC PERFORMANCE, OR PUBLIC
// DISPLAY OF OR THROUGH USE OF THIS SOURCE CODE WITHOUT THE EXPRESS WRITTEN
// CONSENT OF SiMa.ai IS STRICTLY PROHIBITED, AND IN VIOLATION OF APPLICABLE
// LAWS AND INTERNATIONAL TREATIES. THE RECEIPT OR POSSESSION OF THIS SOURCE
// CODE AND/OR RELATED INFORMATION DOES NOT CONVEY OR IMPLY ANY RIGHTS TO
// REPRODUCE, DISCLOSE OR DISTRIBUTE ITS CONTENTS, OR TO MANUFACTURE, USE, OR
// SELL ANYTHING THAT IT  MAY DESCRIBE, IN WHOLE OR IN PART.
//
//**************************************************************************

#include <algorithm>
#include <array>
#include <cstdlib>
#include <numeric>
#include <set>

#include <fmt/ranges.h>

#include "Utils.hpp"
#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"


namespace simaai::llima
{

    // Initial EAGLE3 proposal tree and first-token timing.
    struct LanguageModel::InitTreeResult
    {
        EagleProposalTree                     tree;
        std::chrono::steady_clock::time_point root_ready_time;
        double                                time_to_first_token = 0;
    };

    // Hidden states and vocabulary logits produced by one EAGLE3 draft forward pass.
    struct LanguageModel::DraftForwardResult
    {
        std::vector<Eigen::bfloat16> hidden_states; // (seq_length, hidden_size)
        std::vector<Eigen::bfloat16> logits;        // (num_tokens, draft_vocab_size)
    };

    // Target predictions and captured features for all nodes in an EAGLE3 proposal tree.
    struct LanguageModel::TargetVerifyResult
    {
        std::vector<uint32_t>                     next_token_ids; // target argmax per node
        std::vector<std::vector<Eigen::bfloat16>> hidden_states;  // 3 captures, each (num_tokens, hidden_size)
    };

    // Target predictions rearranged by candidate path, with the captured tree hidden states.
    struct LanguageModel::TreeDecodingResult
    {
        std::vector<int32_t>         next_token_ids; // flat (n_paths × max_depth)
        std::vector<Eigen::bfloat16> hidden_states;  // flat (K × 3 × hidden_size)
    };


    namespace
    {
        std::array<uint8_t, 3> get_eagle_capture_layers(uint8_t layers)
        {
            return { 2, static_cast<uint8_t>(layers / 2), static_cast<uint8_t>(layers - 3) };
        }

        std::vector<Eigen::bfloat16> pad_eagle_mask(std::span<const Eigen::bfloat16> mask,
                                                    size_t                           rows,
                                                    size_t                           cols,
                                                    size_t                           compiled_rows,
                                                    size_t                           compiled_cols)
        {
            if (rows > compiled_rows)
            {
                throw std::invalid_argument("EAGLE3 mask rows exceed the compiled width");
            }
            const Eigen::bfloat16        neg_inf { -std::numeric_limits<float>::infinity() };
            std::vector<Eigen::bfloat16> padded(compiled_rows * compiled_cols, neg_inf);
            for (size_t row = 0; row < rows; ++row)
            {
                std::copy_n(mask.data() + row * cols, std::min(cols, compiled_cols), padded.data() + row * compiled_cols);
            }
            return padded;
        }
    } // namespace

    void LanguageModel::capture_eagle3_layer(uint16_t num_tokens, uint8_t layer_idx)
    {
        const auto layers = get_eagle_capture_layers(cfg_.lm_cfg.num_hidden_layers);
        const auto layer  = std::find(layers.begin(), layers.end(), layer_idx);
        if (layer == layers.end())
        {
            return;
        }

        MlaModelWithBuffer::run_queue();
        auto& captures = workspace_->eagle3.intermediate_hidden_states;
        if (captures.size() < layers.size())
        {
            captures.resize(layers.size());
        }
        auto& capture = captures[std::distance(layers.begin(), layer)];
        capture.resize(static_cast<size_t>(num_tokens) * cfg_.lm_cfg.hidden_size);
        get_buffer(fmt::format("n{}_buffer1", num_tokens)).download(capture.data());
    }

    // Draft model forward pass. `this` is the draft LanguageModel. Two input
    // shapes: stacked target captures (prefill, triggers FC fusion) or already-
    // projected hidden_size hidden_states (decode, FC skipped).
    LanguageModel::DraftForwardResult LanguageModel::run_eagle3_draft_model(
        LanguageModel&                      target_lm,
        std::vector<Eigen::bfloat16>        hidden_states,
        std::vector<uint32_t>               input_ids,
        std::optional<std::vector<uint8_t>> attention_mask,
        std::optional<std::vector<int32_t>> position_ids,
        int                                 num_cached_tokens,
        bool                                is_prefill)
    {
        auto           execution              = LayerExecutor::lock_execution();
        const size_t   seq_length             = input_ids.size();
        const uint16_t num_tokens             = is_prefill ? cfg_.pipeline_cfg.input_token_group_size : cfg_.lm_cfg.get_single_num_tokens();
        size_t         seq_len_with_past      = seq_length;
        int            past_key_values_length = 0;
        if (num_cached_tokens > 0)
        {
            past_key_values_length = num_cached_tokens;
            seq_len_with_past      = seq_length + past_key_values_length;
        }

        // Freq upload: sliced at position_ids if given, else pristine linear host copy.
        auto& freq_real_buf = *workspace_->rope.global_real;
        auto& freq_imag_buf = *workspace_->rope.global_imag;
        if (position_ids.has_value())
        {
            upload_rope_rows(assets_->global_freq_host, *position_ids, num_tokens, freq_real_buf, freq_imag_buf);
        }
        else
        {
            const size_t freq_bytes =
                static_cast<size_t>(num_tokens) * freq_real_buf.get_shape().back()
                * sizeof(Eigen::bfloat16);
            freq_real_buf.upload_raw(assets_->global_freq_host.re.data(), 0, freq_bytes);
            freq_imag_buf.upload_raw(assets_->global_freq_host.im.data(), 0, freq_bytes);
        }

        // Default mask is all-ones; tree overlay applied by PrepareAttentionMask.
        if (!attention_mask.has_value())
        {
            attention_mask = std::vector<uint8_t>(seq_len_with_past, 1);
        }
        auto mask = eagle_helpers::prepare_attention_mask(
            attention_mask,
            seq_length,
            past_key_values_length,
            workspace_->eagle3.tree_mask);

        // Decode mask stride must match the cache ELF's compiled bucket; a wider
        // stride misaligns rows >= 1 and collapses the tree. Prefill group masks
        // are prepared separately before cache dispatch, so this local buffer is unused.
        const uint16_t mask_bucket = get_cache_mask_size(
            LayerType::FullAttention,
            seq_len_with_past,
            false);
        const size_t pad_rows    = num_tokens;
        const size_t pad_cols    = is_prefill ? static_cast<size_t>(num_tokens) : static_cast<size_t>(round_up_to(static_cast<uint32_t>(seq_len_with_past), mask_bucket));
        const auto   padded_mask = pad_eagle_mask(mask, seq_length, seq_len_with_past, pad_rows, pad_cols);
        // Decode (n5) uses this runtime mask; prefill (n128) uses the group-mask buffer.
        if (!is_prefill)
        {
            get_buffer("future_token_mask").upload_raw(padded_mask.data(), 0, padded_mask.size() * sizeof(Eigen::bfloat16));
        }

        // Drafts share the target's embedding table — read rows from target's buffer.
        const uint32_t embed_size = target_lm.cfg_.lm_cfg.hidden_size;

        // FC fusion: folds (seq_length, 3*hidden_size) stacked target captures down
        // to (seq_length, hidden_size). Skipped when input is already hidden_size wide.
        const size_t hidden_cols = hidden_states.size() / seq_length;
        if (hidden_cols != embed_size)
        {
            const size_t fc_in_elems = static_cast<size_t>(num_tokens) * 3 * embed_size;
            // Copy only what hidden_states holds — cross-round has fewer rows than
            // input_ids (trailing bonus_token's FC input row stays zero-padded).
            const size_t                 valid_bytes = hidden_states.size() * sizeof(Eigen::bfloat16);
            std::vector<Eigen::bfloat16> hidden_states_padded(fc_in_elems, Eigen::bfloat16 { 0.0f });
            std::memcpy(hidden_states_padded.data(), hidden_states.data(), valid_bytes);

            auto& fc_input = get_buffer(fmt::format("fc_n{}_input", num_tokens));
            fc_input.upload(hidden_states_padded.data());

            auto it = workspace_->stages.fc.find(num_tokens);
            if (it == workspace_->stages.fc.end())
            {
                throw std::runtime_error(
                    "run_eagle3_draft_model: FC model not defined for n="
                    + std::to_string(num_tokens));
            }
            // IFM override forces the ELF to read the full (num_tokens, 3*hidden_size)
            // shape instead of its static default (which may be smaller).
            std::map<uint8_t, MlaBufferSlice> ifm_map;
            ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(0),
                std::forward_as_tuple(
                    &fc_input,
                    std::vector<uint32_t> { 0, 0 },
                    std::vector<uint32_t> { num_tokens, 3 * embed_size }));

            it->second.add_to_queue(&ifm_map);
        }
        else
        {
            // FC skipped, but pre_model IFM[1] is statically wired to
            // fc_n{N}_output — upload hidden_states there to overwrite stale data.
            std::vector<Eigen::bfloat16> hidden_states_padded(
                static_cast<size_t>(num_tokens) * embed_size,
                Eigen::bfloat16 { 0.0f });
            std::memcpy(
                hidden_states_padded.data(),
                hidden_states.data(),
                seq_length * embed_size * sizeof(Eigen::bfloat16));
            auto& fc_output = get_buffer(fmt::format("fc_n{}_output", num_tokens));
            fc_output.upload(hidden_states_padded.data());
        }
        // Stage token embeds and, when quantized, their per-row dynamic-dequant scales.
        const bool use_int8_embedding_staging = cfg_.pipeline_cfg.quantize_embeddings;
        const auto embedding                  = LayerExecutor::stage_tokens(*this, target_lm, input_ids, num_tokens);
        auto&      token_embeds_buf           = *embedding.values;
        auto*      token_embedding_scales_buf = embedding.scales;

        const uint8_t  layer_idx     = 0;
        const uint16_t token_idx     = static_cast<uint16_t>(past_key_values_length);
        auto&          fc_output_buf = get_buffer(fmt::format("fc_n{}_output", num_tokens));

        if (is_prefill)
        {
            upload_group_future_token_masks(num_tokens, token_idx);
        }

        // pre_model dispatch with explicit IFM begins/shapes for token embeds and FC output.
        // Quantized models insert the embedding scale between those two inputs.
        std::map<uint8_t, MlaBufferSlice> pre_ifm_map;
        pre_ifm_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(0),
            std::forward_as_tuple(
                &token_embeds_buf,
                std::vector<uint32_t> { 0, 0 },
                std::vector<uint32_t> { num_tokens, embed_size }));
        pre_ifm_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(use_int8_embedding_staging ? 2 : 1),
            std::forward_as_tuple(
                &fc_output_buf,
                std::vector<uint32_t> { 0, 0 },
                std::vector<uint32_t> { num_tokens, embed_size }));
        // Override freq IFMs to read from row 0 — both the sliced and the pristine
        // linear paths upload starting at row 0.
        {
            const uint8_t  freq_ifm_idx = use_int8_embedding_staging ? 3 : 2;
            const uint32_t freq_dim     = freq_real_buf.get_shape().back();
            pre_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(freq_ifm_idx),
                std::forward_as_tuple(
                    &freq_real_buf,
                    std::vector<uint32_t> { 0, 0 },
                    std::vector<uint32_t> { num_tokens, freq_dim }));
            pre_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(freq_ifm_idx + 1),
                std::forward_as_tuple(
                    &freq_imag_buf,
                    std::vector<uint32_t> { 0, 0 },
                    std::vector<uint32_t> { num_tokens, freq_dim }));
        }
        // post_model dispatch (lm_head fused in). Override IFM[0] to fc_n{N}_output
        // (same buffer pre_model used as IFM[1]); IFM[1] is statically wired.
        std::map<uint8_t, MlaBufferSlice> post_ifm_map;
        post_ifm_map.emplace(0, MlaBufferSlice { &fc_output_buf });
        LayerExecutor::queue_layer(*this, num_tokens, token_idx, layer_idx, token_embedding_scales_buf, 0, { .input = &pre_ifm_map, .post_input = &post_ifm_map });

        // Download both outputs: hidden_states (n{N}_buffer5) and logits
        // (n{N}_buffer4, lm_head fused into post_model; single split for draft).
        MlaModelWithBuffer::run_queue();
        const uint32_t     draft_vocab_size = cfg_.lm_cfg.get_lm_head_output_size();
        DraftForwardResult result;
        {
            auto&        hidden_buf   = get_buffer(fmt::format("n{}_buffer5", num_tokens));
            const size_t hidden_elems = static_cast<size_t>(num_tokens) * embed_size;
            result.hidden_states.resize(hidden_elems);
            hidden_buf.download(result.hidden_states.data());
            // Slice to seq_length rows (drop padded rows).
            result.hidden_states.resize(seq_length * embed_size);
        }
        {
            auto&        logits_buf   = get_buffer(fmt::format("n{}_buffer4", num_tokens));
            const size_t logits_elems = static_cast<size_t>(num_tokens) * draft_vocab_size;
            result.logits.resize(logits_elems);
            logits_buf.download(result.logits.data());
        }

        return result;
    }


    void LanguageModel::validate_eagle3_target() const
    {
        const auto& layers = cfg_.lm_cfg.layer_types;
        if (layers.size() != cfg_.lm_cfg.num_hidden_layers)
        {
            throw std::invalid_argument("EAGLE3 target layer count does not match its configuration");
        }
        for (const auto& type : layers)
        {
            if (type != LayerType::FullAttention)
            {
                throw std::invalid_argument(fmt::format("EAGLE3 target verification requires full attention, found {}", get_layer_type_name(type)));
            }
        }
    }

    // Target verify forward pass. K tree candidates with absolute position_ids
    // (= tree_position_ids + input_ids.shape[-1]). `this` is the target. Loops
    // through all target layers, captures hidden states at layers 2, N/2, N-3,
    // downloads fused lm_head logits at the end.
    LanguageModel::TargetVerifyResult LanguageModel::run_eagle3_target_verify(
        std::vector<uint32_t> input_ids,
        std::vector<int32_t>  position_ids,
        uint16_t              start_position)
    {
        auto execution = LayerExecutor::lock_execution();
        if (request_control_->is_cancelled())
        {
            return {};
        }

        // Direct verification can also be called without first attaching a draft.
        validate_eagle3_target();

        // num_tokens = 16 for target verify; seq_length is the valid candidate count.
        const uint16_t num_tokens             = cfg_.lm_cfg.get_single_num_tokens();
        const uint8_t  num_layers             = cfg_.lm_cfg.num_hidden_layers;
        const uint32_t hidden_size            = cfg_.lm_cfg.hidden_size;
        const size_t   seq_length             = input_ids.size();
        const int      past_key_values_length = start_position;
        const size_t   seq_len_with_past      = seq_length + past_key_values_length;

        if (position_ids.size() != seq_length)
        {
            throw std::runtime_error(fmt::format(
                "run_eagle3_target_verify: position_ids size {} != input_ids size {}",
                position_ids.size(),
                seq_length));
        }

        if (seq_length > num_tokens || seq_len_with_past > cfg_.pipeline_cfg.max_num_tokens || std::ranges::any_of(position_ids, [&](int32_t pos) { return pos < 0 || pos >= cfg_.pipeline_cfg.max_num_tokens; }))
        {
            throw std::invalid_argument("EAGLE3 verification tree exceeds the compiled context or width");
        }

        // Gather rotary rows in tree order and zero-pad to the compiled verification width.
        auto& freq_real_buf = *workspace_->rope.global_real;
        auto& freq_imag_buf = *workspace_->rope.global_imag;
        upload_rope_rows(assets_->global_freq_host, position_ids, num_tokens, freq_real_buf, freq_imag_buf);
        const auto freq_dim = static_cast<uint32_t>(freq_real_buf.get_shape().back());

        // Attention mask: ones over seq_len_with_past, overlay tree_mask, pad to
        // (16, aligned_cols), upload to future_token_mask.
        auto attention_mask = std::optional<std::vector<uint8_t>> {
            std::vector<uint8_t>(seq_len_with_past, 1)
        };
        auto mask = eagle_helpers::prepare_attention_mask(
            attention_mask,
            seq_length,
            past_key_values_length,
            workspace_->eagle3.tree_mask);

        // pad_cols must match the cache ELF's compiled stride: rounding up
        // seq_len_with_past to mask_bucket. Wider strides misalign rows >= 1.
        const uint16_t mask_bucket = get_cache_mask_size(
            LayerType::FullAttention,
            seq_len_with_past,
            false);
        const size_t pad_rows = num_tokens;
        const size_t pad_cols = static_cast<size_t>(
            round_up_to(static_cast<uint32_t>(seq_len_with_past), mask_bucket));
        const auto padded_mask = pad_eagle_mask(mask, seq_length, seq_len_with_past, pad_rows, pad_cols);
        get_buffer("future_token_mask").upload_raw(padded_mask.data(), 0, padded_mask.size() * sizeof(Eigen::bfloat16));

        // Stage arbitrary candidate rows into the dtype expected by layer 0.
        const bool use_int8_embedding_staging = cfg_.pipeline_cfg.quantize_embeddings;
        const auto embedding                  = LayerExecutor::stage_tokens(*this, *this, input_ids, num_tokens, &get_buffer("input_embeds"));
        auto&      input_embeds_buf           = *embedding.values;
        auto*      input_embedding_scales_buf = embedding.scales;

        // Per-layer loop; capture hidden states at layers {2, N/2, N-3}.
        const uint16_t     token_idx      = static_cast<uint16_t>(past_key_values_length);
        const auto         capture_layers = get_eagle_capture_layers(num_layers);
        TargetVerifyResult result;
        result.hidden_states.resize(capture_layers.size());

        for (uint8_t layer_idx = 0; layer_idx < num_layers; ++layer_idx)
        {
            // Slot 0 (input_embeds for layer 0) is shared between pre and post —
            // both have empty-placeholder bindings, so build the override once.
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

            // Freq IFMs need pre-only overrides — redirect static
            // (past_kv_len, 0) read to row 0. Leaking these into post would
            // corrupt its scale/cache/per-layer inputs.
            const uint8_t freq_ifm_idx = (use_int8_embedding_staging && layer_idx == 0 ? 2 : 1);
            auto          pre_ifm_map  = ifm_map;
            pre_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(freq_ifm_idx),
                std::forward_as_tuple(
                    &freq_real_buf,
                    std::vector<uint32_t> { 0, 0 },
                    std::vector<uint32_t> { num_tokens, freq_dim }));
            pre_ifm_map.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(freq_ifm_idx + 1),
                std::forward_as_tuple(
                    &freq_imag_buf,
                    std::vector<uint32_t> { 0, 0 },
                    std::vector<uint32_t> { num_tokens, freq_dim }));

            LayerExecutor::queue_layer(*this, num_tokens, token_idx, layer_idx, input_embedding_scales_buf, 0, { .input = &pre_ifm_map, .post_input = &ifm_map });

            // post_model.ofms[0] writes n{N}_buffer1 (next layer's IFM[0]), so
            // reading it here yields this layer's output.
            auto it = std::find(capture_layers.begin(), capture_layers.end(), layer_idx);
            if (it != capture_layers.end())
            {
                MlaModelWithBuffer::run_queue();
                if (request_control_->is_cancelled())
                {
                    return result;
                }
                const size_t                 cap_idx   = std::distance(capture_layers.begin(), it);
                auto&                        buf       = get_buffer(fmt::format("n{}_buffer1", num_tokens));
                const size_t                 num_elems = static_cast<size_t>(num_tokens) * hidden_size;
                std::vector<Eigen::bfloat16> full_cap(num_elems);
                buf.download(full_cap.data());
                // Slice to seq_length rows (drop padding).
                result.hidden_states[cap_idx].assign(
                    full_cap.begin(),
                    full_cap.begin() + seq_length * hidden_size);
            }
        }

        MlaModelWithBuffer::run_queue();
        if (request_control_->is_cancelled())
        {
            result.next_token_ids.resize(num_tokens, 0);
            return result;
        }
        result.next_token_ids = argmax_lm_head_rows(num_tokens, num_tokens, {});

        return result;
    }


    // Wraps RunEagle3TargetVerify with the position_ids shift and the
    // retrieve_indices logit gather. `this` is the target.
    LanguageModel::TreeDecodingResult LanguageModel::decode_tree(
        const EagleProposalTree&  tree,
        std::span<const uint32_t> input_ids)
    {
        // Absolute position_ids = tree_position_ids + input_ids length.
        const int32_t        shift = static_cast<int32_t>(input_ids.size());
        std::vector<int32_t> position_ids(tree.tree_position_ids.size());
        for (size_t i = 0; i < tree.tree_position_ids.size(); ++i)
        {
            position_ids[i] = tree.tree_position_ids[i] + shift;
        }

        auto target_out = run_eagle3_target_verify(
            tree.draft_tokens,
            std::move(position_ids),
            tree.start_position);
        if (request_control_->is_cancelled())
        {
            return {};
        }

        // Gather target predictions for each candidate path. -1 entries
        // (path-padding) map to the last tree row.
        const auto&    retrieve_indices = tree.retrieve_indices;
        const uint16_t k                = cfg_.lm_cfg.get_single_num_tokens();
        const size_t   n_paths          = retrieve_indices.size();
        const size_t   max_depth        = n_paths ? retrieve_indices[0].size() : 0;

        TreeDecodingResult result;
        result.next_token_ids.resize(n_paths * max_depth);
        for (size_t p = 0; p < n_paths; ++p)
        {
            for (size_t d = 0; d < max_depth; ++d)
            {
                int32_t idx = retrieve_indices[p][d];
                if (idx < 0)
                {
                    idx = static_cast<int32_t>(k) - 1;
                }
                result.next_token_ids[p * max_depth + d] = static_cast<int32_t>(
                    target_out.next_token_ids[static_cast<size_t>(idx)]);
            }
        }

        // Concat the 3 layer captures along the feature axis:
        // row i = [cap0[i], cap1[i], cap2[i]].
        const uint32_t hidden_size = cfg_.lm_cfg.hidden_size;
        const size_t   valid_k     = target_out.hidden_states.empty() ? 0 : target_out.hidden_states[0].size() / hidden_size;
        result.hidden_states.resize(valid_k * 3 * hidden_size);
        for (size_t i = 0; i < valid_k; ++i)
        {
            for (size_t cap = 0; cap < target_out.hidden_states.size(); ++cap)
            {
                std::memcpy(
                    result.hidden_states.data() + (i * 3 + cap) * hidden_size,
                    target_out.hidden_states[cap].data() + i * hidden_size,
                    hidden_size * sizeof(Eigen::bfloat16));
            }
        }

        return result;
    }


    // Per-iteration update after target verify + accept/reject. `this` is the
    // target; `draft_lm` is the draft (for the next GenerateTopK call).
    EagleProposalTree LanguageModel::update_inference_inputs(
        LanguageModel&                           draft_lm,
        std::vector<uint32_t>&                   input_ids,
        const std::vector<std::vector<int32_t>>& candidates,
        size_t                                   best_candidate,
        int32_t                                  accept_length,
        const std::vector<std::vector<int32_t>>& retrieve_indices,
        const std::vector<Eigen::bfloat16>&      hidden_state_new,
        uint32_t                                 bonus_token)
    {
        const uint32_t hidden_size    = cfg_.lm_cfg.hidden_size;
        const size_t   prev_input_len = input_ids.size();
        const size_t   take           = static_cast<size_t>(accept_length) + 1;

        // Absolute KV positions of the accepted path.
        std::vector<uint16_t> select_indices(take);
        for (size_t i = 0; i < take; ++i)
        {
            select_indices[i] = static_cast<uint16_t>(
                retrieve_indices[best_candidate][i] + static_cast<int32_t>(prev_input_len));
        }

        // Extend input_ids with the accepted path.
        input_ids.reserve(prev_input_len + take + 1);
        for (size_t i = 0; i < take; ++i)
        {
            input_ids.push_back(
                static_cast<uint32_t>(candidates[best_candidate][i]));
        }

        // Move accepted-path KVs to contiguous positions [prev_input_len, +take).
        compact_kv_after_accept(select_indices, static_cast<uint16_t>(prev_input_len));

        // Gather `take` rows from hidden_state_new (K × 3*hidden_size, row-major).
        std::vector<Eigen::bfloat16> accept_hidden_state_new(
            take * 3 * hidden_size);
        for (size_t i = 0; i < take; ++i)
        {
            const int32_t src_row = retrieve_indices[best_candidate][i];
            std::memcpy(
                accept_hidden_state_new.data() + i * 3 * hidden_size,
                hidden_state_new.data() + static_cast<size_t>(src_row) * 3 * hidden_size,
                3 * hidden_size * sizeof(Eigen::bfloat16));
        }

        // Inject bonus_token into GenerateTopK only; persisting it in input_ids
        // would shift next DecodeTree's RoPE and break GenerateTopK's slice.
        std::vector<uint32_t> input_ids_with_bonus = input_ids;
        input_ids_with_bonus.push_back(bonus_token);

        // Build the next tree from the accepted hidden states.
        auto next_tree = draft_lm.generate_top_k(
            *this,
            std::move(input_ids_with_bonus),
            std::move(accept_hidden_state_new),
            /*num_cached_tokens=*/static_cast<int>(draft_lm.active_cache_->kv_cache_len),
            /*is_prefill=*/false);

        // Cache for next-turn prefix matching. input_ids excludes the bonus, so
        // it matches target's active_cache_->kv_cache_len after compact_kv_after_accept.
        active_cache_->cached_token_ids.assign(input_ids.begin(), input_ids.end());
        draft_lm.active_cache_->cached_token_ids.assign(input_ids.begin(), input_ids.end());

        return next_tree;
    }


    // EAGLE3 draft-side tree expansion. One draft prefill (or cross-round decode)
    // seeded by target captures, then `depth - 1` topk + cumulative-score growth
    // iterations, then final tree-mask / position-ids / retrieve-indices assembly.
    // `this` is the draft.
    namespace
    {
        EagleProposalTree finalize_eagle_tree(
            const std::vector<std::vector<std::vector<float>>>&    scores_list,
            const std::vector<std::vector<std::vector<uint32_t>>>& ss_token,
            const std::vector<std::vector<int32_t>>&               parents_list,
            int                                                    topk,
            int                                                    depth,
            int                                                    total_tokens,
            uint32_t                                               sample_token,
            uint16_t                                               start_position)
        {
            // Flatten each expansion in tree order before selecting the survivors.
            const size_t       flattened_size = topk + (depth - 1) * topk * topk;
            std::vector<float> scores_list_flat;
            scores_list_flat.reserve(flattened_size);
            for (const auto& entry : scores_list)
            {
                for (const auto& row : entry)
                {
                    scores_list_flat.insert(scores_list_flat.end(), row.begin(), row.end());
                }
            }

            std::vector<uint32_t> ss_token_list;
            ss_token_list.reserve(flattened_size);
            for (const auto& entry : ss_token)
            {
                for (const auto& row : entry)
                {
                    ss_token_list.insert(ss_token_list.end(), row.begin(), row.end());
                }
            }

            // Top `total_tokens` (= speculative_budget - 1) of the flat scores.
            auto top_scores = simaai::llima::top_k<float>(
                scores_list_flat.data(),
                /*rows=*/1,
                /*cols=*/scores_list_flat.size(),
                total_tokens);
            std::vector<int32_t> top_scores_index = std::move(top_scores.indices[0]);

            std::sort(top_scores_index.begin(), top_scores_index.end());

            // Build the surviving draft tokens: gather ss_token_list by top_scores_index,
            // then prepend the root sample_token.
            std::vector<uint32_t> draft_tokens(top_scores_index.size());
            for (size_t i = 0; i < top_scores_index.size(); ++i)
            {
                draft_tokens[i] = ss_token_list[top_scores_index[i]];
            }
            draft_tokens.insert(draft_tokens.begin(), sample_token);

            // Flatten parents_list: size = 1 + (depth-1)*K.
            std::vector<int32_t> draft_parents_flat;
            draft_parents_flat.reserve(1 + (depth - 1) * topk);
            for (const auto& entry : parents_list)
            {
                draft_parents_flat.insert(draft_parents_flat.end(), entry.begin(), entry.end());
            }

            // For each survivor, look up its parent index (integer-div by topk).
            std::vector<int64_t> draft_parents(top_scores_index.size());
            for (size_t i = 0; i < top_scores_index.size(); ++i)
            {
                draft_parents[i] = static_cast<int64_t>(
                    draft_parents_flat[top_scores_index[i] / topk]);
            }

            // For each parent, find its position in the sorted top_scores_index —
            // a back-pointer into the surviving entries.
            std::vector<int32_t> queries(draft_parents.size());
            for (size_t i = 0; i < draft_parents.size(); ++i)
            {
                queries[i] = static_cast<int32_t>(draft_parents[i] - 1);
            }
            auto                 mask_index_raw = eagle_helpers::search_sorted<int32_t>(top_scores_index, queries);
            std::vector<int64_t> mask_index(mask_index_raw.size());
            for (size_t i = 0; i < mask_index_raw.size(); ++i)
            {
                mask_index[i] = static_cast<int64_t>(mask_index_raw[i]);
            }

            // Root-parent (draft_parents == 0) sentinel: shift so mask_index[i] = 0 means
            // root. Set -1 first, then +1 across the board.
            for (size_t i = 0; i < draft_parents.size(); ++i)
            {
                if (draft_parents[i] == 0)
                {
                    mask_index[i] = -1;
                }
            }
            for (size_t i = 0; i < mask_index.size(); ++i)
            {
                mask_index[i] += 1;
            }

            // Build tree_mask: identity + col 0 = 1, then for each non-root i propagate
            // its parent's row via OR.
            const int                     n = total_tokens + 1;
            std::vector<std::vector<int>> tree_mask_2d(n, std::vector<int>(n, 0));
            for (int i = 0; i < n; ++i)
            {
                tree_mask_2d[i][i] = 1; // identity
            }
            for (int i = 0; i < n; ++i)
            {
                tree_mask_2d[i][0] = 1; // col 0 = 1
            }
            for (int i = 0; i < total_tokens; ++i)
            {
                const int src = static_cast<int>(mask_index[i]);
                for (int j = 0; j < n; ++j)
                {
                    tree_mask_2d[i + 1][j] = tree_mask_2d[i + 1][j] | tree_mask_2d[src][j];
                }
            }

            // Per-row count of 1s minus 1 → node depth in the tree.
            std::vector<int32_t> tree_position_ids(n);
            for (int r = 0; r < n; ++r)
            {
                int sum = 0;
                for (int c = 0; c < n; ++c)
                {
                    sum += tree_mask_2d[r][c];
                }
                tree_position_ids[r] = sum - 1;
            }

            // Wrap as 4D (1, 1, N, N) float tensor.
            eagle_helpers::EagleTreeMask final_tree_mask;
            final_tree_mask.data = std::vector<std::vector<std::vector<std::vector<float>>>>(
                1,
                std::vector<std::vector<std::vector<float>>>(
                    1,
                    std::vector<std::vector<float>>(n, std::vector<float>(n, 0.0f))));
            for (int r = 0; r < n; ++r)
            {
                for (int c = 0; c < n; ++c)
                {
                    final_tree_mask.data[0][0][r][c] = static_cast<float>(tree_mask_2d[r][c]);
                }
            }

            // Build retrieve_indices: for each leaf node, walk back to the root via
            // mask_index and fill in the path right-to-left.
            const int max_depth = *std::max_element(
                                      tree_position_ids.begin(),
                                      tree_position_ids.end())
                                  + 1;
            std::set<int64_t> noleaf_set(mask_index.begin(), mask_index.end());
            const int         noleaf_num = static_cast<int>(noleaf_set.size()) - 1;
            const int         leaf_num   = total_tokens - noleaf_num;

            std::vector<std::vector<int32_t>> retrieve_indices(
                leaf_num,
                std::vector<int32_t>(max_depth, -1));

            int rid = 0;
            for (int i = 0; i < total_tokens + 1; ++i)
            {
                if (noleaf_set.find(static_cast<int64_t>(i)) != noleaf_set.end())
                {
                    continue;
                }
                int       cid     = i;
                const int depth_i = tree_position_ids[i];
                for (int j = depth_i; j >= 0; --j)
                {
                    retrieve_indices[rid][j] = cid;
                    if (cid > 0)
                    {
                        cid = static_cast<int>(mask_index[cid - 1]);
                    }
                }
                ++rid;
            }

            EagleProposalTree result;
            result.start_position    = start_position;
            result.draft_tokens      = std::move(draft_tokens);
            result.retrieve_indices  = std::move(retrieve_indices);
            result.tree_mask         = std::move(final_tree_mask);
            result.tree_position_ids = std::move(tree_position_ids);

            return result;
        }
    } // namespace

    EagleProposalTree LanguageModel::generate_top_k(
        LanguageModel&               target_lm,
        std::vector<uint32_t>        input_ids,
        std::vector<Eigen::bfloat16> hidden_states,
        int                          num_cached_tokens,
        bool                         is_prefill)
    {
        EagleProposalTree result;
        if (target_lm.request_control_->is_cancelled())
        {
            return result;
        }

        // total_tokens = target's speculative_budget - 1 (typically 15 from 16).
        // topk = draft's speculative_budget (typically 5). Depth controls proposal expansion.
        const int total_tokens = static_cast<int>(
                                     target_lm.cfg_.lm_cfg.speculative_decoding_cfg.value().speculative_budget)
                                 - 1;
        constexpr int depth = 4;
        const int     topk  = static_cast<int>(
            cfg_.lm_cfg.speculative_decoding_cfg.value().speculative_budget);

        const uint32_t sample_token = input_ids.back();

        // Per-iter rows: first append is 1×K from the prefill topk, depth iters
        // append K×K cu_scores. Concatenated below for tree finalization.
        std::vector<std::vector<std::vector<float>>>    scores_list;
        std::vector<std::vector<int32_t>>               parents_list;
        std::vector<std::vector<std::vector<uint32_t>>> ss_token;

        // EAGLE shift: drop input_ids[0]; draft K cache row i corresponds to
        // input position i+1.
        input_ids.erase(input_ids.begin());

        // Tracks the position of the most recent K candidates; the depth loop
        // increments by 1 per iter.
        size_t len_posi = input_ids.size();

        // Clear stale tree mask on both target and draft (shared shared_ptr).
        workspace_->eagle3.tree_mask.reset();
        target_lm.workspace_->eagle3.tree_mask.reset();

        // Cross-round input_ids has one MORE entry than hidden_states (bonus_token
        // has no hidden state yet). Use hidden_rows, not input_ids.size(), for
        // stable_kv advance and last_hidden indexing.
        const uint32_t embed_size_for_kv = cfg_.lm_cfg.hidden_size;
        const size_t   hidden_rows       = hidden_states.size() / (3 * embed_size_for_kv);
        const size_t   stable_kv_before  = active_cache_->kv_cache_len;
        input_ids.erase(input_ids.begin(), input_ids.begin() + active_cache_->kv_cache_len);

        DraftForwardResult draft_out;
        size_t             last_row;

        if (is_prefill)
        {
            // Multi-group draft prefill: input_ids can exceed the n=128 batch. Each
            // chunk writes K-cache at row `offset`; only the LAST chunk's outputs
            // are consumed. Per-chunk position_ids pick the correct freq slice.
            const auto&    offsets             = cfg_.pipeline_cfg.input_token_group_offsets.value();
            const uint16_t group_size          = cfg_.pipeline_cfg.input_token_group_size;
            const uint16_t total_tokens        = static_cast<uint16_t>(input_ids.size());
            const size_t   row_stride_3h       = static_cast<size_t>(3) * embed_size_for_kv;
            uint16_t       last_valid_in_chunk = 0;

            for (const uint16_t offset : offsets)
            {
                if (offset >= total_tokens)
                {
                    break;
                }
                // Skip chunks fully covered by the prefix cache; the partial chunk
                // straddling the boundary is the last one we run.
                if (offset + group_size <= static_cast<uint16_t>(num_cached_tokens))
                {
                    continue;
                }
                const uint16_t valid = std::min<uint16_t>(group_size, total_tokens - offset);

                std::vector<uint32_t> chunk_input_ids(
                    input_ids.begin() + offset,
                    input_ids.begin() + offset + valid);
                std::vector<Eigen::bfloat16> chunk_hidden(
                    hidden_states.begin() + static_cast<size_t>(offset) * row_stride_3h,
                    hidden_states.begin() + static_cast<size_t>(offset + valid) * row_stride_3h);
                std::vector<int32_t> chunk_position_ids(valid);
                for (uint16_t j = 0; j < valid; ++j)
                {
                    chunk_position_ids[j] = static_cast<int32_t>(offset + j);
                }

                draft_out = run_eagle3_draft_model(
                    target_lm,
                    std::move(chunk_hidden),
                    chunk_input_ids,
                    /*attention_mask=*/std::nullopt,
                    /*position_ids=*/chunk_position_ids,
                    /*num_cached_tokens=*/static_cast<int>(offset),
                    /*is_prefill=*/true);
                if (target_lm.request_control_->is_cancelled())
                {
                    return result;
                }
                last_valid_in_chunk = valid;
            }

            hidden_states = std::move(draft_out.hidden_states);
            // Last valid row of the last chunk = where lm_head logits for the
            // final input position live.
            last_row = static_cast<size_t>(last_valid_in_chunk) - 1;
            active_cache_->kv_cache_len += hidden_rows;
        }
        else
        {
            // Cross-round single dispatch (n=5). Absolute position_ids are required
            // so the per-token freq slice matches stable_kv+1..+K, not 0..K-1.
            std::vector<int32_t> pos(input_ids.size());
            for (size_t i = 0; i < pos.size(); ++i)
            {
                pos[i] = static_cast<int32_t>(stable_kv_before + 1 + i);
            }
            std::optional<std::vector<int32_t>> first_call_position_ids = std::move(pos);

            draft_out = run_eagle3_draft_model(
                target_lm,
                std::move(hidden_states),
                input_ids,
                /*attention_mask=*/std::nullopt,
                /*position_ids=*/first_call_position_ids,
                /*num_cached_tokens=*/static_cast<int>(active_cache_->kv_cache_len),
                /*is_prefill=*/false);
            if (target_lm.request_control_->is_cancelled())
            {
                return result;
            }
            hidden_states = std::move(draft_out.hidden_states);
            // Trim trailing bonus_token row (zero-FC slot, uninformative).
            hidden_states.resize(hidden_rows * embed_size_for_kv);
            last_row = hidden_rows - 1;
            active_cache_->kv_cache_len += hidden_rows;
        }

        // lm_head logits row for the final input position.
        const uint32_t         draft_vocab_size = cfg_.lm_cfg.get_lm_head_output_size();
        const Eigen::bfloat16* lm_output_draft =
            draft_out.logits.data() + last_row * draft_vocab_size;

        // Top-K over the lm_head logits row, then logsoftmax. Both shapes are
        // (1, topk) — leading 1 mirrors lm_output_draft's (1, vocab_size).
        auto topk_result = simaai::llima::top_k<Eigen::bfloat16>(
            lm_output_draft,
            /*rows=*/1,
            /*cols=*/draft_vocab_size,
            topk);
        std::vector<std::vector<int32_t>>         topk_index = std::move(topk_result.indices);
        std::vector<std::vector<Eigen::bfloat16>> topk_p_raw = std::move(topk_result.values);

        std::vector<std::vector<float>> topk_p(topk_p_raw.size());
        for (size_t r = 0; r < topk_p_raw.size(); ++r)
        {
            topk_p[r] = log_softmax<Eigen::bfloat16>(
                topk_p_raw[r].data(),
                topk_p_raw[r].size());
        }

        // scores must be a copy, not a reference: the depth loop rebinds it later
        // and we don't want to mutate topk_p[0].
        auto scores = topk_p[0];

        scores_list.push_back({ scores }); // (1, K)
        parents_list.push_back({ 0 });     // (1,)

        // Map draft-vocab top-K indices to target-vocab tokens via d2t.
        std::vector<uint32_t> target_tokens(topk_index[0].size());
        for (size_t i = 0; i < topk_index[0].size(); ++i)
        {
            const int32_t draft_idx = topk_index[0][i];
            target_tokens[i]        = static_cast<uint32_t>(draft_idx + assets_->d2t[draft_idx]);
        }
        ss_token.push_back({ target_tokens });
        input_ids = std::move(target_tokens); // (K,) for next draft_forward

        // last_hidden = last row of the draft forward's hidden_states.
        const uint32_t               hidden_size = cfg_.lm_cfg.hidden_size;
        const size_t                 hs_rows     = hidden_states.size() / hidden_size;
        std::vector<Eigen::bfloat16> last_hidden(
            hidden_states.begin() + (hs_rows - 1) * hidden_size,
            hidden_states.end());

        // Broadcast last_hidden across all K rows for the depth loop.
        std::vector<Eigen::bfloat16> input_hidden(
            static_cast<size_t>(topk) * hidden_size);
        for (int i = 0; i < topk; ++i)
        {
            std::memcpy(
                input_hidden.data() + i * hidden_size,
                last_hidden.data(),
                hidden_size * sizeof(Eigen::bfloat16));
        }

        // Copy because the depth-loop concat rebinds `tree_mask` later.
        auto tree_mask = assets_->eagle3_initial_mask;

        std::vector<int32_t> topk_cs_index(topk);
        std::iota(topk_cs_index.begin(), topk_cs_index.end(), 0);

        // Reuse the function parameter slot; the depth loop advances it by topk
        // each iter.
        num_cached_tokens = static_cast<int>(active_cache_->kv_cache_len);

        for (int i = 0; i < depth - 1; ++i)
        {
            // Share the current tree mask with the target via shared_ptr.
            workspace_->eagle3.tree_mask           = std::make_shared<eagle_helpers::EagleTreeMask>(tree_mask);
            target_lm.workspace_->eagle3.tree_mask = workspace_->eagle3.tree_mask;

            std::vector<int32_t> position_ids(topk, static_cast<int32_t>(len_posi));

            auto draft_out_d = run_eagle3_draft_model(
                target_lm,
                std::move(input_hidden),
                input_ids,
                /*attention_mask=*/std::nullopt,
                /*position_ids=*/position_ids,
                /*num_cached_tokens=*/num_cached_tokens,
                /*is_prefill=*/false);
            if (target_lm.request_control_->is_cancelled())
            {
                return result;
            }
            auto out_hidden = std::move(draft_out_d.hidden_states);

            len_posi += 1;
            num_cached_tokens += topk;

            // Per-candidate top-K + logsoftmax. lm_head is fused into post_model,
            // so logits live in draft_out_d.logits at shape (topk, draft_vocab).
            auto last_p_topk = simaai::llima::top_k<Eigen::bfloat16>(
                draft_out_d.logits.data(),
                /*rows=*/static_cast<size_t>(topk),
                /*cols=*/draft_vocab_size,
                topk);
            std::vector<std::vector<int32_t>>         topk_index_d = std::move(last_p_topk.indices);
            std::vector<std::vector<Eigen::bfloat16>> topk_p_raw_d = std::move(last_p_topk.values);

            std::vector<std::vector<float>> topk_p_d(topk_p_raw_d.size());
            for (size_t r = 0; r < topk_p_raw_d.size(); ++r)
            {
                topk_p_d[r] = log_softmax<Eigen::bfloat16>(
                    topk_p_raw_d[r].data(),
                    topk_p_raw_d[r].size());
            }

            // cu_scores[r][k] = topk_p_d[r][k] + scores[r]. Shape (topk, topk).
            std::vector<std::vector<float>> cu_scores(topk_p_d.size());
            for (size_t r = 0; r < topk_p_d.size(); ++r)
            {
                cu_scores[r].resize(topk_p_d[r].size());
                for (size_t k = 0; k < topk_p_d[r].size(); ++k)
                {
                    cu_scores[r][k] = topk_p_d[r][k] + scores[r];
                }
            }

            // Top-K over flattened (topk × topk) cu_scores — the K best
            // candidate continuations across all K parent rows.
            std::vector<float> flat_cu(static_cast<size_t>(topk) * topk);
            for (int r = 0; r < topk; ++r)
            {
                for (int k = 0; k < topk; ++k)
                {
                    flat_cu[r * topk + k] = cu_scores[r][k];
                }
            }
            auto cs_topk = simaai::llima::top_k<float>(
                flat_cu.data(),
                /*rows=*/1,
                /*cols=*/static_cast<size_t>(topk) * topk,
                topk);
            eagle_helpers::advance_tree_beams(
                topk_cs_index,
                std::move(cs_topk.indices[0]),
                topk,
                i,
                parents_list);
            std::vector<float> topk_cs_p = std::move(cs_topk.values[0]);
            scores                       = topk_cs_p;

            // out_ids[k] = parent row in cu_scores for the k-th selected candidate.
            std::vector<int32_t> out_ids(topk_cs_index.size());
            for (size_t k = 0; k < topk_cs_index.size(); ++k)
            {
                out_ids[k] = topk_cs_index[k] / topk;
            }

            // Gather hidden rows by out_ids → shape (topk, hidden_size).
            std::vector<Eigen::bfloat16> new_input_hidden(
                static_cast<size_t>(topk) * embed_size_for_kv);
            for (size_t k = 0; k < topk_cs_index.size(); ++k)
            {
                const size_t src_row = static_cast<size_t>(out_ids[k]);
                std::memcpy(
                    new_input_hidden.data() + k * embed_size_for_kv,
                    out_hidden.data() + src_row * embed_size_for_kv,
                    embed_size_for_kv * sizeof(Eigen::bfloat16));
            }
            input_hidden = std::move(new_input_hidden);

            // Next-iter input_ids: gather draft top-K by topk_cs_index, then d2t.
            input_ids.resize(topk_cs_index.size());
            for (size_t k = 0; k < topk_cs_index.size(); ++k)
            {
                const size_t  flat_idx  = static_cast<size_t>(topk_cs_index[k]);
                const int32_t draft_idx = topk_index_d[flat_idx / topk][flat_idx % topk];
                input_ids[k]            = static_cast<uint32_t>(draft_idx + assets_->d2t[draft_idx]);
            }

            // Map all (K, K) draft indices to target tokens via d2t.
            std::vector<std::vector<uint32_t>> ss_token_entry_d(topk_index_d.size());
            for (size_t r = 0; r < topk_index_d.size(); ++r)
            {
                ss_token_entry_d[r].resize(topk_index_d[r].size());
                for (size_t k = 0; k < topk_index_d[r].size(); ++k)
                {
                    const int32_t draft_idx = topk_index_d[r][k];
                    ss_token_entry_d[r][k]  = static_cast<uint32_t>(draft_idx + assets_->d2t[draft_idx]);
                }
            }
            ss_token.push_back(ss_token_entry_d);
            scores_list.push_back(cu_scores);

            tree_mask = eagle_helpers::grow_tree_mask(tree_mask, assets_->eagle3_initial_mask, out_ids);
        }

        return finalize_eagle_tree(scores_list, ss_token, parents_list, topk, depth, total_tokens, sample_token, active_cache_->kv_cache_len);
    }


    // Target prefill (per-layer loop with hidden-state captures at layers
    // 2, N/2, N-3) followed by GenerateTopK to seed the initial draft tree.
    // `this` is the target; `draft_lm` is the draft.
    LanguageModel::InitTreeResult LanguageModel::initialize_tree(
        LanguageModel&               draft_lm,
        std::vector<uint32_t>        input_ids,
        ChronoTimer                  timer_ttft,
        GenerationPerformanceResult* performance)
    {
        InitTreeResult result;

        const uint16_t num_tokens       = cfg_.pipeline_cfg.input_token_group_size;
        const uint16_t num_input_tokens = static_cast<uint16_t>(input_ids.size());

        upload_rope_tables(assets_->global_freq_host);

        // Uploads token embeds and returns the prefix-match length against
        // active_cache_->cached_token_ids.
        uint16_t prefix_cached = set_input_text_embeds(input_ids);

        // Full-match early-out: every input token and the prompt length match the
        // tree state saved last turn.
        if (prefix_cached == num_input_tokens
            && active_cache_->cached_eagle3_prompt_len == num_input_tokens
            && !active_cache_->cached_eagle3_tree.draft_tokens.empty())
        {
            if (performance)
            {
                performance->cached_prompt_tokens = num_input_tokens;
            }
            result.tree                          = active_cache_->cached_eagle3_tree;
            draft_lm.active_cache_->kv_cache_len = result.tree.start_position;
            result.root_ready_time               = std::chrono::steady_clock::now();
            result.time_to_first_token           = timer_ttft.stop();
            notify_first_token(active_cache_->cached_first_generated_token, result.time_to_first_token);
            return result;
        }

        // A token-prefix match alone does not validate the cached EAGLE tree.
        // Back up one token so the final prefill group rebuilds the root and tree.
        if (prefix_cached == num_input_tokens && prefix_cached > 0)
        {
            --prefix_cached;
        }

        // Multi-group target prefill. Per-group capture of intermediate hidden
        // states (layers 2, N/2, N-3) must be copied out before the next dispatch
        // overwrites the buffer.
        const uint32_t hidden_size = cfg_.lm_cfg.hidden_size;
        const auto&    offsets     = cfg_.pipeline_cfg.input_token_group_offsets.value();

        // Pre-allocate the 3 capture buffers at full input length; each group's
        // memcpy fills its slice.
        std::array<std::vector<Eigen::bfloat16>, 3> hidden_states;
        for (auto& cap : hidden_states)
        {
            cap.assign(static_cast<size_t>(num_input_tokens) * hidden_size, Eigen::bfloat16 { 0.0f });
        }

        uint16_t skipped    = 0;
        uint32_t root_token = 0;
        for (const uint16_t offset : offsets)
        {
            if (offset >= num_input_tokens)
            {
                break;
            }
            // Skip chunks fully covered by the prefix cache; lm_head row comes
            // from the last RUN chunk (draft mirrors this in GenerateTopK).
            if (static_cast<size_t>(offset) + num_tokens
                <= static_cast<size_t>(prefix_cached))
            {
                skipped = offset + num_tokens;
                continue;
            }
            const uint16_t valid_rows = std::min<uint16_t>(num_tokens, num_input_tokens - offset);

            // The root token is only meaningful at the last group; earlier ones get
            // overwritten by subsequent dispatches.
            root_token = run_model_once(num_tokens, offset, num_input_tokens, 0);
            if (request_control_->is_cancelled())
            {
                return result;
            }

            // Copy this group's captures into the accumulator before next dispatch.
            for (size_t cap_idx = 0; cap_idx < hidden_states.size(); ++cap_idx)
            {
                std::memcpy(
                    hidden_states[cap_idx].data()
                        + static_cast<size_t>(offset) * hidden_size,
                    workspace_->eagle3.intermediate_hidden_states[cap_idx].data(),
                    static_cast<size_t>(valid_rows) * hidden_size * sizeof(Eigen::bfloat16));
            }
        }

        if (performance)
        {
            performance->cached_prompt_tokens = skipped;
        }
        logger_->info("root token: {}", root_token);
        result.root_ready_time     = std::chrono::steady_clock::now();
        result.time_to_first_token = timer_ttft.stop();
        notify_first_token(root_token, result.time_to_first_token);

        // Cache for next-turn prefix matching. Must run BEFORE push_back so
        // input_ids still matches the pre-root-token prefill length.
        active_cache_->cached_token_ids.assign(input_ids.begin(), input_ids.end());
        draft_lm.active_cache_->cached_token_ids.assign(input_ids.begin(), input_ids.end());
        active_cache_->cached_first_generated_token = root_token;

        input_ids.push_back(root_token);

        // Concat the 3 layer captures along the feature axis:
        // row i = [cap0[i], cap1[i], cap2[i]].
        std::vector<Eigen::bfloat16> hidden_states_concat(
            static_cast<size_t>(num_input_tokens) * 3 * hidden_size);
        for (uint16_t i = 0; i < num_input_tokens; ++i)
        {
            for (size_t c = 0; c < 3; ++c)
            {
                std::memcpy(
                    hidden_states_concat.data() + (i * 3 + c) * hidden_size,
                    hidden_states[c].data() + i * hidden_size,
                    hidden_size * sizeof(Eigen::bfloat16));
            }
        }

        // The draft skips the same cached chunks the target just skipped.
        result.tree = draft_lm.generate_top_k(
            *this,
            std::move(input_ids),
            std::move(hidden_states_concat),
            static_cast<int>(prefix_cached),
            /*is_prefill=*/true);
        if (request_control_->is_cancelled())
        {
            return result;
        }
        // Cache tree state for the next turn's full-match early-out.
        active_cache_->cached_eagle3_tree       = result.tree;
        active_cache_->cached_eagle3_prompt_len = num_input_tokens;

        return result;
    }


    void LanguageModel::stop_eagle3_at_cache_limit(LanguageModel& draft)
    {
        active_cache_->cached_token_ids.clear();
        draft.active_cache_->cached_token_ids.clear();
        active_cache_->cached_eagle3_tree       = {};
        active_cache_->cached_eagle3_prompt_len = 0;
        notify_cache_full();
    }

    // EAGLE3 speculative-decoding driver. Loops InitializeTree → DecodeTree →
    // UpdateInferenceInputs while streaming accepted tokens. Caller serializes
    // invocations (VLM wrapper holds the run mutex).
    std::optional<std::vector<uint32_t>> LanguageModel::run_model_eagle3_speculative_decoding(
        LanguageModel&               draft_lm,
        std::span<const uint32_t>    input_token_ids,
        uint16_t                     max_length,
        ChronoTimer                  timer_ttft,
        GenerationPerformanceResult* performance_result)
    {
        std::vector<uint32_t> input_ids(input_token_ids.begin(), input_token_ids.end());
        const size_t          input_len = input_ids.size();

        const size_t spec_budget =
            cfg_.lm_cfg.speculative_decoding_cfg.value().speculative_budget;

        // Pre-check: if the input itself already leaves no room for a verify
        // dispatch, bail out before InitializeTree. Going further would lead to
        // GenerateTopK's cross-round decode using a token_idx beyond the
        // registered range, throwing map::at.
        if (input_len + spec_budget > max_length)
        {
            logger_->info(
                "stop (pre-init): input_len {} + spec_budget {} > max_length {}",
                input_len,
                spec_budget,
                max_length);
            stop_eagle3_at_cache_limit(draft_lm);
            return std::nullopt;
        }

        draft_lm.active_cache_->kv_cache_len = 0;

        // Paired-clear keeps target and draft shared_ptr both null so neither
        // sees a stale mask from a previous run.
        workspace_->eagle3.tree_mask.reset();
        draft_lm.workspace_->eagle3.tree_mask.reset();

        std::vector<uint16_t> total_generated_tokens;

        auto init = initialize_tree(draft_lm, input_ids, timer_ttft, performance_result);
        if (request_control_->is_cancelled())
        {
            notify_interrupt();
            return std::nullopt;
        }

        if (performance_result != nullptr)
        {
            performance_result->token_durations.emplace_back(init.time_to_first_token);
            performance_result->generated_tokens = 1;
        }

        // Loop-carried state: seeded from InitializeTree, rebound each iter by
        // UpdateInferenceInputs.
        auto tree = std::move(init.tree);

        // The root was already streamed by InitializeTree. Include the initial
        // draft-tree construction in the time to the next streamed token.
        const auto run_model_begin = init.root_ready_time;
        auto       iter_begin      = run_model_begin;
        bool       first_round     = true;
        bool       cache_full      = false;

        size_t idx = 0;
        for (; idx < max_length; ++idx)
        {
            // Cache-full guard up front: DecodeTree would otherwise dispatch
            // with token_idx >= max_num_tokens for which no model_key is
            // registered, leading to a map::at throw.
            if (input_ids.size() + spec_budget > max_length)
            {
                logger_->info(
                    "[iter {}] stop (pre-verify): input_ids.size + spec_budget > max_length",
                    idx);
                cache_full = true;
                break;
            }
            // Share the current tree_mask across target and draft via shared_ptr.
            workspace_->eagle3.tree_mask          = std::make_shared<eagle_helpers::EagleTreeMask>(tree.tree_mask);
            draft_lm.workspace_->eagle3.tree_mask = workspace_->eagle3.tree_mask;

            auto td = decode_tree(tree, input_ids);
            if (request_control_->is_cancelled())
            {
                break;
            }

            // candidates[p][d] = draft_tokens[retrieve_indices[p][d]]; -1 entries
            // mean "path padding" and stay as -1 in the output.
            const auto&                       retrieve_indices = tree.retrieve_indices;
            const size_t                      n_paths          = retrieve_indices.size();
            const size_t                      max_depth        = retrieve_indices[0].size();
            std::vector<std::vector<int32_t>> candidates_2d(
                n_paths,
                std::vector<int32_t>(max_depth, -1));
            std::vector<int32_t> candidates_flat(n_paths * max_depth, -1);
            for (size_t p = 0; p < n_paths; ++p)
            {
                for (size_t d = 0; d < max_depth; ++d)
                {
                    const int32_t r_idx = retrieve_indices[p][d];
                    if (r_idx >= 0)
                    {
                        const int32_t tok =
                            static_cast<int32_t>(tree.draft_tokens[r_idx]);
                        candidates_2d[p][d]                = tok;
                        candidates_flat[p * max_depth + d] = tok;
                    }
                }
            }

            auto post = eagle_helpers::evaluate_posterior(
                td.next_token_ids.data(),
                candidates_flat.data(),
                n_paths,
                max_depth);
            const size_t accepted_count = static_cast<size_t>(post.accept_length) + 1;
            const bool   final_batch    = input_ids.size() + accepted_count + spec_budget > max_length;
            if (final_batch)
            {
                logger_->info(
                    "[iter {}] commit accepted path and stop: no room for next tree",
                    idx);
                cache_full = true;
            }
            total_generated_tokens.push_back(static_cast<uint16_t>(accepted_count));

            const size_t prev_size = input_ids.size();
            // When only the accepted path fits, append it as the final batch.
            if (final_batch)
            {
                for (size_t i = 0; i < accepted_count; ++i)
                {
                    input_ids.push_back(
                        static_cast<uint32_t>(candidates_2d[post.best_candidate][i]));
                }
            }
            else
            {
                auto next_tree = update_inference_inputs(
                    draft_lm,
                    input_ids,
                    candidates_2d,
                    post.best_candidate,
                    post.accept_length,
                    retrieve_indices,
                    td.hidden_states,
                    post.bonus_token);
                if (request_control_->is_cancelled())
                {
                    break;
                }

                tree = std::move(next_tree);
            }

            // Stream the newly-accepted tokens. The first round's root was already
            // emitted by InitializeTree, so skip it here.
            const auto   iter_end      = std::chrono::steady_clock::now();
            const double iter_duration = std::chrono::duration<double>(
                                             iter_end - iter_begin)
                                             .count();
            const size_t stream_begin = prev_size + (first_round ? 1 : 0);
            const size_t streamed     = input_ids.size() - stream_begin;
            const double per_token    = streamed > 0 ? iter_duration / static_cast<double>(streamed) : 0.0;
            for (size_t i = stream_begin; i < input_ids.size(); ++i)
            {
                // Offset 0 is the target-generated tree seed. It is skipped in
                // round 1 because InitializeTree already emitted that root;
                // offsets 1..accept_length are draft-accepted tokens.
                const size_t offset     = i - prev_size;
                const bool   from_draft = (offset > 0) && (offset <= post.accept_length);
                request_control_->streamer.push(DecodeCallbackType::Tps, input_ids[i], per_token, from_draft);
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
            if (streamed > 0)
            {
                iter_begin = iter_end;
            }
            first_round = false;

            if (final_batch)
            {
                break;
            }

            // Stop when any configured stop token appears in the generated tail.
            // Cache-overflow is checked at the top of the next iteration.
            const auto& stop_token_ids = get_stop_token_ids();
            if (std::any_of(
                    input_ids.begin() + input_len,
                    input_ids.end(),
                    [&](uint32_t t) { return stop_token_ids.contains(t); }))
            {
                logger_->info("[iter {}] stop: stop token in generated tokens", idx);
                break;
            }
        }

        if (request_control_->is_cancelled())
        {
            notify_interrupt();
            return std::nullopt;
        }

        // TPS summary.
        const auto run_model_duration = std::chrono::duration<double>(
                                            std::chrono::steady_clock::now() - run_model_begin)
                                            .count();
        const size_t rounds       = idx + 1;
        const size_t total_tokens = std::accumulate(
            total_generated_tokens.begin(),
            total_generated_tokens.end(),
            size_t { 0 });
        logger_->info(
            "EAGLE generated {} tokens in {:.2f}s. TPS = {:.2f}",
            total_tokens,
            run_model_duration,
            run_model_duration > 0.0 ? static_cast<double>(total_tokens) / run_model_duration : 0.0);
        logger_->info(
            "DECODING completed in {} rounds ({:.2f} tokens generated per round) | {:.2f}s per round",
            rounds,
            static_cast<double>(total_tokens) / static_cast<double>(rounds),
            run_model_duration / static_cast<double>(rounds));

        // Signal end-of-stream; the request boundary waits for the streamer to flush.
        // Use CACHE_FULL when generation stopped because the K-cache was exhausted,
        // mirroring non-spec; the streamer prints the "Cache full" notice.
        if (cache_full)
        {
            stop_eagle3_at_cache_limit(draft_lm);
        }
        else
        {
            notify_stop();
        }

        return std::vector<uint32_t>(input_ids.begin() + input_len, input_ids.end());
    }


    void LanguageModel::compact_kv_after_accept(
        std::span<const uint16_t> select_indices,
        uint16_t                  prev_input_len)
    {
        const size_t   n              = select_indices.size();
        const uint8_t  num_layers     = cfg_.lm_cfg.num_hidden_layers;
        const auto&    layer_types    = cfg_.lm_cfg.layer_types;
        const uint32_t max_num_tokens = cfg_.pipeline_cfg.max_num_tokens;
        const uint32_t num_kv_heads   = cfg_.lm_cfg.attn_cfg.num_key_value_heads;

        if (static_cast<size_t>(prev_input_len) + n > max_num_tokens)
        {
            throw std::runtime_error("Accepted EAGLE3 tokens exceed the KV-cache capacity");
        }
        for (const auto index : select_indices)
        {
            if (index >= max_num_tokens)
            {
                throw std::runtime_error("EAGLE3 KV selection index exceeds the cache capacity");
            }
        }

        if (n == 0)
        {
            active_cache_->kv_cache_len = prev_input_len;
            return;
        }

        const auto [min_src_it, max_src_it] = std::minmax_element(
            select_indices.begin(),
            select_indices.end());
        const size_t min_src_pos = *min_src_it;
        const size_t max_src_pos = *max_src_it;

        std::vector<uint8_t> tmp;
        auto                 compact_buffer = [&](const std::string& name) {
            auto&       buf   = get_buffer(name);
            const auto& shape = buf.get_shape();
            if (shape.size() != 3 || shape[0] != num_kv_heads
                || shape[1] != max_num_tokens)
            {
                throw std::runtime_error(fmt::format(
                    "Unsupported EAGLE3 KV buffer shape for {}",
                    name));
            }
            const size_t row_bytes = buf.get_buf_len(
                std::vector<uint32_t> { 1, 1, static_cast<uint32_t>(shape[2]) });
            const size_t head_stride_bytes = max_num_tokens * row_bytes;
            tmp.resize(n * row_bytes);

            auto* data = reinterpret_cast<uint8_t*>(buf.get_virtual_addr());
            for (uint32_t head = 0; head < num_kv_heads; ++head)
            {
                const size_t head_offset = static_cast<size_t>(head) * head_stride_bytes;
                auto*        head_base   = data + head_offset;

                const size_t source_offset = head_offset + min_src_pos * row_bytes;
                const size_t source_size   = (max_src_pos - min_src_pos + 1) * row_bytes;
                buf.invalidate_cache(source_offset, source_size);

                for (size_t row = 0; row < n; ++row)
                {
                    std::memcpy(
                        tmp.data() + row * row_bytes,
                        head_base + static_cast<size_t>(select_indices[row]) * row_bytes,
                        row_bytes);
                }
                for (size_t row = 0; row < n; ++row)
                {
                    std::memcpy(
                        head_base + (static_cast<size_t>(prev_input_len) + row) * row_bytes,
                        tmp.data() + row * row_bytes,
                        row_bytes);
                }

                const size_t destination_offset =
                    head_offset + static_cast<size_t>(prev_input_len) * row_bytes;
                buf.flush_cache(destination_offset, n * row_bytes);
            }
        };

        // Gather accepted K/V rows and their quantization scales into contiguous positions.
        for (uint8_t layer_idx = 0; layer_idx < num_layers; ++layer_idx)
        {
            if (!is_attention_layer(layer_types[layer_idx])
                || cfg_.lm_cfg.is_kv_shared_layer(layer_idx))
            {
                continue;
            }

            for (const std::string& kind : { "cache_key_l", "cache_val_l" })
            {
                compact_buffer(fmt::format("{}{}", kind, layer_idx));
            }
            if (cfg_.pipeline_cfg.quantize_kv_cache)
            {
                for (const std::string& kind : { "cache_key_scale_l", "cache_val_scale_l" })
                {
                    compact_buffer(fmt::format("{}{}", kind, layer_idx));
                }
            }
        }

        active_cache_->kv_cache_len = static_cast<uint16_t>(prev_input_len + n);
    }

} // namespace simaai::llima
