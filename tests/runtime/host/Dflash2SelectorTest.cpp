#include "language/speculative/DflashHelpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace
{

    using simaai::llima::dflash_helpers::get_draft_mask_columns;
    using simaai::llima::dflash_helpers::offer_top_k_candidates;
    using simaai::llima::dflash_helpers::scale_selector_logit;
    using simaai::llima::dflash_helpers::SelectorCandidate;
    using simaai::llima::dflash_helpers::SelectorPathInputs;
    using simaai::llima::dflash_helpers::store_top_k_candidates;
    using simaai::llima::dflash_helpers::trace_selector_path;

    // Test values are multiples of 1/4 in [-2, 2], exact in bfloat16, so every codebook product is exact.
    constexpr float ValueStep = 0.25f;

    void require(bool condition, const std::string& message)
    {
        if (!condition) { throw std::runtime_error(message); }
    }

    std::vector<Eigen::bfloat16> to_bfloat16(const std::vector<float>& values)
    {
        return std::vector<Eigen::bfloat16>(values.begin(), values.end());
    }

    std::vector<float> make_values(std::mt19937& generator, size_t count)
    {
        std::uniform_int_distribution<int> steps(-8, 8);
        std::vector<float> values(count);
        for (auto& value : values) { value = static_cast<float>(steps(generator)) * ValueStep; }
        return values;
    }

    // Reference top-k: sort every (logit, token) by logit, then token id, and keep the first top_k.
    std::vector<SelectorCandidate> sort_top_k(std::span<const float> row_logits, uint32_t top_k)
    {
        std::vector<SelectorCandidate> candidates;
        for (uint32_t token = 0; token < row_logits.size(); ++token)
        {
            candidates.emplace_back(row_logits[token], token);
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
        });
        candidates.resize(std::min<size_t>(top_k, candidates.size()));
        return candidates;
    }

    // Feeds one row to the heap as consecutive LM-head views of the given widths.
    std::vector<SelectorCandidate> offer_row(std::span<const Eigen::bfloat16> row,
                                             std::span<const uint32_t> view_widths,
                                             uint32_t top_k,
                                             bool reverse_views)
    {
        std::vector<std::pair<uint32_t, uint32_t>> views;
        uint32_t vocab_begin = 0;
        for (const uint32_t width : view_widths)
        {
            views.emplace_back(vocab_begin, width);
            vocab_begin += width;
        }
        require(vocab_begin == row.size(), "test views must cover the row");
        if (reverse_views) { std::reverse(views.begin(), views.end()); }

        std::vector<SelectorCandidate> heap;
        heap.reserve(top_k + 1);
        for (const auto& [view_begin, width] : views)
        {
            offer_top_k_candidates(heap, top_k, row.subspan(view_begin, width), view_begin);
        }
        return heap;
    }

    void check_top_k_matches_sort()
    {
        std::mt19937 generator(384);
        const std::vector<uint32_t> view_widths { 5, 0, 11, 8 };
        for (const uint32_t top_k : { 1U, 3U, 8U, 24U })
        {
            for (int trial = 0; trial < 50; ++trial)
            {
                const auto row_logits = make_values(generator, 24);
                const auto expected   = sort_top_k(row_logits, top_k);
                for (const bool reverse_views : { false, true })
                {
                    const auto row = to_bfloat16(row_logits);
                    auto heap      = offer_row(row, view_widths, top_k, reverse_views);
                    require(!heap.empty() && heap.front() == expected.back(),
                            "DFlash 2 top-k heap front is not the worst kept candidate");
                    std::sort(heap.begin(), heap.end(), [](const auto& lhs, const auto& rhs) {
                        return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second < rhs.second;
                    });
                    require(heap == expected, "DFlash 2 top-k differs from the sorted reference");
                }
            }
        }

        // Equal logits across a view boundary keep the lowest token ids.
        const std::vector<float> equal_logits { 1.0f, 0.5f, 1.0f, 1.0f, 2.0f, 1.0f };
        const std::vector<uint32_t> two_views { 3, 3 };
        auto heap = offer_row(to_bfloat16(equal_logits), two_views, 3, true);
        std::sort(heap.begin(), heap.end());
        const std::vector<SelectorCandidate> lowest_ids { { 1.0f, 0 }, { 1.0f, 2 }, { 2.0f, 4 } };
        require(heap == lowest_ids, "DFlash 2 top-k did not keep the lower token ids on equal logits");
    }

    void check_scaled_candidates()
    {
        // Upstream compute_logits: multiply, then tanh(logits / softcap) * softcap.
        const auto upstream_scale = [](float logit, float multiplier, float softcap) {
            const float scaled = logit * multiplier;
            return softcap > 0.0f ? std::tanh(scaled / softcap) * softcap : scaled;
        };
        for (const float logit : { -6.0f, -0.5f, 0.0f, 1.25f, 4.0f, 40.0f })
        {
            for (const float multiplier : { 1.0f, 0.5f, 2.0f })
            {
                for (const float softcap : { 0.0f, 3.0f, 8.0f })
                {
                    const float expected = upstream_scale(logit, multiplier, softcap);
                    const float actual   = scale_selector_logit(logit, multiplier, softcap);
                    require(std::fabs(actual - expected) <= 1e-6f * std::max(1.0f, std::fabs(expected)),
                            "DFlash 2 logit scale differs from multiply then soft cap");
                }
            }
        }

        const std::vector<SelectorCandidate> heap { { 1.0f, 9 }, { 4.0f, 2 }, { 2.0f, 5 } };
        std::vector<uint32_t> ids(4, 77);
        std::vector<float> logits(4, -1.0f);
        store_top_k_candidates(heap, 2.0f, 8.0f, ids, logits);
        require(ids == std::vector<uint32_t> { 9, 2, 5, 77 }, "DFlash 2 stored ids do not follow the heap order");
        for (size_t slot = 0; slot < heap.size(); ++slot)
        {
            const float expected = upstream_scale(heap[slot].first, 2.0f, 8.0f);
            require(std::fabs(logits[slot] - expected) <= 1e-6f * std::max(1.0f, std::fabs(expected)),
                    "DFlash 2 stored logits are not the scaled heap logits");
        }
        require(logits[3] == -1.0f, "DFlash 2 stored past the heap's entries");
    }

    // One draft block: logits are rows x vocab_size, hidden rows x rank, the codebooks vocab_size x rank.
    struct SelectorCase
    {
        uint32_t vocab_size = 0;
        uint32_t rank       = 0;
        uint32_t top_k      = 0;
        float multiplier    = 1.0f;
        float softcap       = 0.0f;
        uint32_t anchor     = 0;
        std::vector<float> logits {};
        std::vector<float> hidden {};
        std::vector<float> predecessor {};
        std::vector<float> successor {};
    };

    // Brute force: score every sorted top-k candidate of each row from the formula and keep the best.
    std::vector<uint32_t> trace_reference_path(const SelectorCase& selector)
    {
        const size_t rows = selector.logits.size() / selector.vocab_size;
        std::vector<uint32_t> path;
        uint32_t predecessor = selector.anchor;
        for (size_t row = 0; row < rows; ++row)
        {
            const auto row_logits = std::span(selector.logits).subspan(row * selector.vocab_size, selector.vocab_size);
            std::optional<std::pair<float, uint32_t>> best;
            for (const auto& [logit, token] : sort_top_k(row_logits, selector.top_k))
            {
                float score = logit * selector.multiplier;
                if (selector.softcap > 0.0f) { score = std::tanh(score / selector.softcap) * selector.softcap; }
                for (uint32_t dim = 0; dim < selector.rank; ++dim)
                {
                    score += selector.predecessor[predecessor * selector.rank + dim]
                             * selector.hidden[row * selector.rank + dim]
                             * selector.successor[token * selector.rank + dim];
                }
                if (!best || score > best->first || (score == best->first && token < best->second))
                {
                    best = std::pair { score, token };
                }
            }
            path.push_back(best->second);
            predecessor = best->second;
        }
        return path;
    }

    // Runs the runtime's helpers: two LM-head views, the stored top-k, then the path trace.
    std::vector<uint32_t> trace_helper_path(const SelectorCase& selector)
    {
        const size_t rows       = selector.logits.size() / selector.vocab_size;
        const auto logits       = to_bfloat16(selector.logits);
        const uint32_t first    = selector.vocab_size / 2;
        const auto view_widths  = std::vector<uint32_t> { first, selector.vocab_size - first };
        const size_t row_stride = selector.rank + 2;
        std::vector<uint32_t> candidate_ids(rows * selector.top_k);
        std::vector<float> candidate_logits(rows * selector.top_k);
        // Padding past each hidden row holds a large value the trace must not read.
        std::vector<Eigen::bfloat16> hidden(rows * row_stride, Eigen::bfloat16 { 64.0f });
        for (size_t row = 0; row < rows; ++row)
        {
            const auto heap = offer_row(std::span(logits).subspan(row * selector.vocab_size, selector.vocab_size),
                                        view_widths, selector.top_k, false);
            store_top_k_candidates(heap, selector.multiplier, selector.softcap,
                                   std::span(candidate_ids).subspan(row * selector.top_k, selector.top_k),
                                   std::span(candidate_logits).subspan(row * selector.top_k, selector.top_k));
            for (uint32_t dim = 0; dim < selector.rank; ++dim)
            {
                hidden[row * row_stride + dim] = Eigen::bfloat16 { selector.hidden[row * selector.rank + dim] };
            }
        }
        const auto predecessor = to_bfloat16(selector.predecessor);
        const auto successor   = to_bfloat16(selector.successor);
        const SelectorPathInputs inputs {
            .candidate_ids        = candidate_ids,
            .candidate_logits     = candidate_logits,
            .hidden_rows          = hidden,
            .hidden_row_stride    = row_stride,
            .predecessor_codebook = predecessor,
            .successor_codebook   = successor,
            .rank                 = selector.rank,
            .top_k                = selector.top_k,
        };
        std::vector<uint32_t> proposals(rows);
        trace_selector_path(inputs, selector.anchor, proposals);
        return proposals;
    }

    void require_path(const SelectorCase& selector, const std::vector<uint32_t>& expected, const std::string& what)
    {
        require(trace_reference_path(selector) == expected, what + ": the brute-force reference disagrees");
        require(trace_helper_path(selector) == expected, what);
    }

    void check_path_matches_brute_force()
    {
        std::mt19937 generator(2);
        for (const uint32_t top_k : { 1U, 4U, 24U })
        {
            for (const auto& [multiplier, softcap] : { std::pair { 1.0f, 0.0f }, { 0.5f, 3.0f }, { 2.0f, 8.0f } })
            {
                for (int trial = 0; trial < 40; ++trial)
                {
                    SelectorCase selector { .vocab_size = 24,
                                            .rank       = 3,
                                            .top_k      = top_k,
                                            .multiplier = multiplier,
                                            .softcap    = softcap,
                                            .anchor     = static_cast<uint32_t>(trial % 24) };
                    selector.logits      = make_values(generator, 5 * 24);
                    selector.hidden      = make_values(generator, 5 * 3);
                    selector.predecessor = make_values(generator, 24 * 3);
                    selector.successor   = make_values(generator, 24 * 3);
                    require(trace_helper_path(selector) == trace_reference_path(selector),
                            "DFlash 2 path differs from the brute-force reference");
                }
            }
        }
    }

    void check_path_choices()
    {
        // Token 2 has the best logit and token 1 gains 2 from the codebooks. Token 3 would win on its
        // codebook term, but the top-2 drops it.
        SelectorCase selector { .vocab_size  = 4,
                                .rank        = 1,
                                .top_k       = 2,
                                .logits      = { -2.0f, 4.0f, 8.0f, -1.0f },
                                .hidden      = { 1.0f },
                                .predecessor = { 1.0f, 0.0f, 0.0f, 0.0f },
                                .successor   = { 0.0f, 2.0f, 0.0f, 16.0f } };
        require_path(selector, { 2 }, "DFlash 2 path did not keep the best logit");
        selector.successor[1] = 6.0f;
        require_path(selector, { 1 }, "DFlash 2 codebook term did not change the choice");
        selector.successor[1] = 2.0f;
        selector.softcap      = 4.0f;
        require_path(selector, { 1 }, "DFlash 2 soft cap did not narrow the logit gap");
        selector.softcap    = 0.0f;
        selector.multiplier = 0.25f;
        require_path(selector, { 1 }, "DFlash 2 multiplier did not scale the logit term");
        // Multiplying first scores token 2 at 7.71 and token 1 at 8.09; capping first would pick token 2.
        selector.multiplier = 2.0f;
        selector.softcap    = 8.0f;
        require_path(selector, { 1 }, "DFlash 2 applied the soft cap before the multiplier");

        // Equal scores go to the lower token id, whatever the heap order.
        SelectorCase tie { .vocab_size  = 8,
                           .rank        = 1,
                           .top_k       = 3,
                           .logits      = { -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 2.0f, 1.0f, -1.0f },
                           .hidden      = { 1.0f },
                           .predecessor = std::vector<float>(8, 1.0f),
                           .successor   = { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f } };
        require_path(tie, { 3 }, "DFlash 2 path did not break an equal score toward the lower token id");

        // The second row follows the first row's choice, not the anchor.
        SelectorCase chain { .vocab_size  = 4,
                             .rank        = 1,
                             .top_k       = 2,
                             .anchor      = 0,
                             .logits      = { -2.0f, 1.0f, 2.0f, -2.0f, -2.0f, 1.0f, -2.0f, 1.0f },
                             .hidden      = { 0.0f, 1.0f },
                             .predecessor = { -2.0f, -1.0f, 1.0f, 0.0f },
                             .successor   = { 0.0f, -1.0f, 0.0f, 1.0f } };
        require_path(chain, { 2, 3 }, "DFlash 2 path did not condition on the previous choice");
        // With a codebook term in the first row too, the anchor decides the whole path.
        chain.hidden = { 1.0f, 1.0f };
        require_path(chain, { 1, 1 }, "DFlash 2 first row did not use the anchor's codebook row");
        chain.anchor = 2;
        require_path(chain, { 2, 3 }, "DFlash 2 path did not follow a different anchor");
    }

    // Port of upstream z-lab/dflash _attention_mask for one (query, key) pair.
    bool
    is_upstream_visible(int query_position, int key_position, bool is_causal, std::optional<uint32_t> sliding_window)
    {
        bool visible = true;
        if (is_causal) { visible = visible && key_position <= query_position; }
        if (sliding_window.has_value())
        {
            const int window = static_cast<int>(*sliding_window);
            visible          = visible && query_position - key_position < window;
            if (!is_causal) { visible = visible && key_position - query_position < window; }
        }
        return visible;
    }

    void check_mask_matches_upstream()
    {
        constexpr uint16_t num_tokens = 16;
        for (const bool is_causal : { true, false })
        {
            for (const auto sliding_window : { std::optional<uint32_t> {}, std::optional<uint32_t> { 4 },
                                               std::optional<uint32_t> { 16 }, std::optional<uint32_t> { 40 } })
            {
                for (const uint16_t token_idx : { 0, 7, 100 })
                {
                    // Sliding layers keep keys from the first query's window, as get_cache_token_idx_begin does.
                    const int key_count = token_idx + num_tokens;
                    const uint16_t cache_begin =
                        sliding_window.has_value() ?
                            static_cast<uint16_t>(std::max(0, token_idx + 1 - static_cast<int>(*sliding_window))) :
                            0;
                    const int columns_count = key_count - cache_begin + 3;
                    for (uint16_t query = 0; query < num_tokens; ++query)
                    {
                        const int query_position = key_count - num_tokens + query;
                        const auto columns       = get_draft_mask_columns(token_idx, num_tokens, query, !is_causal,
                                                                          sliding_window, cache_begin);
                        for (int key = 0; key < cache_begin; ++key)
                        {
                            require(!is_upstream_visible(query_position, key, is_causal, sliding_window),
                                    "DFlash test cache begin drops a visible key");
                        }
                        for (int column = 0; column < columns_count; ++column)
                        {
                            const int key = cache_begin + column;
                            const bool expected =
                                key < key_count && is_upstream_visible(query_position, key, is_causal, sliding_window);
                            const bool actual = column >= columns.begin && column < columns.end;
                            require(actual == expected, "DFlash draft mask row differs from upstream _attention_mask");
                        }
                    }
                }
            }
        }
    }

} // namespace

int main()
{
    try
    {
        check_top_k_matches_sort();
        check_scaled_candidates();
        check_path_matches_brute_force();
        check_path_choices();
        check_mask_matches_upstream();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
