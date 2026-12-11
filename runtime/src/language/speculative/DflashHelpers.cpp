#include "language/speculative/DflashHelpers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>


namespace simaai::llima::dflash_helpers
{

    void offer_top_k_candidates(std::vector<SelectorCandidate>& heap,
                                uint32_t top_k,
                                std::span<const Eigen::bfloat16> logits,
                                uint32_t vocab_begin)
    {
        for (uint32_t offset = 0; offset < logits.size(); ++offset)
        {
            const SelectorCandidate candidate { static_cast<float>(logits[offset]), vocab_begin + offset };
            // A full heap admits only a better entry; equal logits keep the lower token id.
            if (heap.size() == top_k && !is_better_candidate(candidate, heap.front())) { continue; }
            heap.push_back(candidate);
            std::push_heap(heap.begin(), heap.end(), is_better_candidate);
            if (heap.size() > top_k)
            {
                std::pop_heap(heap.begin(), heap.end(), is_better_candidate);
                heap.pop_back();
            }
        }
    }

    float scale_selector_logit(float logit, float multiplier, float softcap)
    {
        const float scaled = logit * multiplier;
        return softcap > 0.0f ? std::tanh(scaled / softcap) * softcap : scaled;
    }

    void store_top_k_candidates(std::span<const SelectorCandidate> heap,
                                float multiplier,
                                float softcap,
                                std::span<uint32_t> candidate_ids,
                                std::span<float> candidate_logits)
    {
        for (size_t slot = 0; slot < heap.size(); ++slot)
        {
            candidate_logits[slot] = scale_selector_logit(heap[slot].first, multiplier, softcap);
            candidate_ids[slot]    = heap[slot].second;
        }
    }

    void trace_selector_path(const SelectorPathInputs& inputs, uint32_t anchor_token, std::span<uint32_t> proposals)
    {
        const uint32_t rank  = inputs.rank;
        const uint32_t top_k = inputs.top_k;
        uint32_t predecessor = anchor_token;
        for (size_t row = 0; row < proposals.size(); ++row)
        {
            const auto* hidden     = inputs.hidden_rows.data() + row * inputs.hidden_row_stride;
            const auto* previous   = inputs.predecessor_codebook.data() + static_cast<size_t>(predecessor) * rank;
            const size_t row_begin = row * top_k;
            float best_score       = -std::numeric_limits<float>::infinity();
            uint32_t best_token    = inputs.candidate_ids[row_begin];
            for (uint32_t slot = 0; slot < top_k; ++slot)
            {
                const uint32_t token = inputs.candidate_ids[row_begin + slot];
                const auto* next     = inputs.successor_codebook.data() + static_cast<size_t>(token) * rank;
                float score          = inputs.candidate_logits[row_begin + slot];
                for (uint32_t dim = 0; dim < rank; ++dim)
                {
                    score += static_cast<float>(previous[dim]) * static_cast<float>(hidden[dim])
                             * static_cast<float>(next[dim]);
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

    DraftMaskColumns get_draft_mask_columns(uint16_t token_idx,
                                            uint16_t num_tokens,
                                            uint16_t query,
                                            bool bidirectional,
                                            std::optional<uint32_t> sliding_window,
                                            uint16_t cache_begin)
    {
        const uint16_t query_position = token_idx + query;
        const uint16_t causal_end     = query_position + 1;
        uint16_t end                  = bidirectional ? token_idx + num_tokens : causal_end;
        uint16_t begin                = 0;
        if (sliding_window.has_value())
        {
            // The window limits keys on both sides of the query.
            const uint32_t window = *sliding_window;
            begin                 = std::max<uint16_t>(cache_begin,
                                                       static_cast<uint16_t>(causal_end - std::min<uint32_t>(causal_end, window)));
            end                   = static_cast<uint16_t>(std::min<uint32_t>(end, query_position + window));
        }
        return { static_cast<uint16_t>(begin - cache_begin), static_cast<uint16_t>(end - cache_begin) };
    }

} // namespace simaai::llima::dflash_helpers
