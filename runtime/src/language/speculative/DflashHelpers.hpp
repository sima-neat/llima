#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>


namespace simaai::llima::dflash_helpers
{

    // A DFlash 2 selector candidate as (logit, token id).
    using SelectorCandidate = std::pair<float, uint32_t>;

    // True when lhs ranks above rhs: a higher logit, or an equal logit and a lower token id.
    inline bool is_better_candidate(const SelectorCandidate& lhs, const SelectorCandidate& rhs)
    {
        return lhs.first > rhs.first || (lhs.first == rhs.first && lhs.second < rhs.second);
    }

    // Offers tokens [vocab_begin, vocab_begin + logits.size()) to a heap of the best top_k candidates.
    // The heap is ordered by is_better_candidate, so its front is the worst entry kept.
    void offer_top_k_candidates(std::vector<SelectorCandidate>& heap,
                                uint32_t top_k,
                                std::span<const Eigen::bfloat16> logits,
                                uint32_t vocab_begin);

    // Applies the draft's output multiplier, then its soft cap when softcap is positive.
    float scale_selector_logit(float logit, float multiplier, float softcap);

    // Stores the heap's tokens and scaled logits, in heap order, into one row of top_k slots.
    void store_top_k_candidates(std::span<const SelectorCandidate> heap,
                                float multiplier,
                                float softcap,
                                std::span<uint32_t> candidate_ids,
                                std::span<float> candidate_logits);

    // Row-major selector inputs for one draft block; the codebooks hold vocab_size rows of rank values.
    struct SelectorPathInputs
    {
        std::span<const uint32_t> candidate_ids;
        std::span<const float> candidate_logits;
        std::span<const Eigen::bfloat16> hidden_rows;
        size_t hidden_row_stride = 0;
        std::span<const Eigen::bfloat16> predecessor_codebook;
        std::span<const Eigen::bfloat16> successor_codebook;
        uint32_t rank  = 0;
        uint32_t top_k = 0;
    };

    // Picks one candidate per row, left to right, starting from anchor_token:
    // score = logit + sum_r pred[prev][r] * hidden[row][r] * succ[cand][r], ties to the lower token id.
    void trace_selector_path(const SelectorPathInputs& inputs, uint32_t anchor_token, std::span<uint32_t> proposals);

    // Mask columns [begin, end) one draft query attends, relative to cache_begin.
    struct DraftMaskColumns
    {
        uint16_t begin = 0;
        uint16_t end   = 0;
    };

    // sliding_window is empty for a full-attention layer.
    DraftMaskColumns get_draft_mask_columns(uint16_t token_idx,
                                            uint16_t num_tokens,
                                            uint16_t query,
                                            bool bidirectional,
                                            std::optional<uint32_t> sliding_window,
                                            uint16_t cache_begin);

} // namespace simaai::llima::dflash_helpers
