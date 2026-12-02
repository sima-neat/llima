#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "language/speculative/Gemma4MtpHelpers.hpp"

namespace
{

    using simaai::llima::gemma4_mtp_helpers::BuildCausalMask;
    using simaai::llima::gemma4_mtp_helpers::GetDraftQueryPosition;
    using simaai::llima::gemma4_mtp_helpers::GetDraftVisibleSharedKvLen;
    using simaai::llima::gemma4_mtp_helpers::ResolveDraftTokens;
    using simaai::llima::gemma4_mtp_helpers::SelectCandidateTokens;

    int s_Failures = 0;

    void Expect(bool condition, const std::string& message)
    {
        if (condition)
        {
            return;
        }
        std::cerr << "FAIL: " << message << '\n';
        ++s_Failures;
    }

    template <typename T_Callable>
    void ExpectRuntimeError(T_Callable&& callable, const std::string& message)
    {
        try
        {
            callable();
            Expect(false, message);
        }
        catch (const std::runtime_error&)
        {
        }
    }

    void ExpectMaskRow(
        const std::vector<Eigen::bfloat16>& mask,
        size_t                              columns,
        size_t                              row,
        size_t                              visible_columns,
        size_t                              first_visible_column = 0)
    {
        for (size_t column = 0; column < columns; ++column)
        {
            const float value = static_cast<float>(mask[row * columns + column]);
            Expect(
                column >= first_visible_column && column < visible_columns ? value == 0.0f : std::isinf(value) && value < 0.0f,
                "mask visibility must match the causal prefix at the compiled row stride");
        }
    }

    void TestCausalMaskUsesCompiledContextStride()
    {
        // The allocation may cover 4096 positions, but this cache ELF consumes
        // seven compact 128-column rows. Full-context packing misreads rows 1..6.
        const auto mask = BuildCausalMask(7, 40, 7, 0, 128);
        Expect(mask.size() == 7 * 128, "short-context mask must use the compiled width");
        const size_t visible[] = { 40, 41, 42, 43, 44, 45, 46 };
        for (size_t row = 0; row < 7; ++row)
        {
            ExpectMaskRow(mask, 128, row, visible[row]);
        }
    }

    void TestCausalMaskSpansAContextBucketBoundary()
    {
        const auto mask = BuildCausalMask(7, 127, 7, 0, 256);
        Expect(mask.size() == 7 * 256, "verification crossing 128 must use the next bucket");
        ExpectMaskRow(mask, 256, 0, 127);
        ExpectMaskRow(mask, 256, 6, 133);
    }

    void TestCausalMaskUsesRelativeSlidingColumns()
    {
        const auto mask = BuildCausalMask(7, 1201, 7, 689, 518, 512);
        for (size_t row = 0; row < 7; ++row)
        {
            ExpectMaskRow(mask, 518, row, 512 + row, row);
        }

        // The pointwise assistant can expose a complete shared-KV window.
        const auto draft_mask = BuildCausalMask(1, 1201, 1, 689, 512, 512);
        ExpectMaskRow(draft_mask, 512, 0, 512);
    }

    void TestCausalMaskKeepsPaddingMaskedAndRejectsInvalidRanges()
    {
        const auto mask = BuildCausalMask(7, 40, 1, 0, 128);
        ExpectMaskRow(mask, 128, 0, 40);
        for (size_t row = 1; row < 7; ++row)
        {
            ExpectMaskRow(mask, 128, row, 0);
        }
        ExpectRuntimeError([] { BuildCausalMask(7, 40, 0, 0, 128); }, "empty batch");
        ExpectRuntimeError([] { BuildCausalMask(7, 40, 8, 0, 128); }, "too many rows");
        ExpectRuntimeError([] { BuildCausalMask(7, 40, 7, 40, 128); }, "empty visible prefix");
        ExpectRuntimeError([] { BuildCausalMask(7, 127, 7, 0, 128); }, "insufficient compiled width");
    }

    void TestSelectsTokensFromTheHighestScoringCentroids()
    {
        const std::vector<Eigen::bfloat16> centroid_logits = {
            Eigen::bfloat16 { 1.0f },
            Eigen::bfloat16 { 10.0f },
            Eigen::bfloat16 { 2.0f },
            Eigen::bfloat16 { 9.0f },
        };
        const std::vector<uint32_t> token_ordering = { 0, 1, 4, 5, 2, 3, 6, 7 };

        const std::vector<uint32_t> expected = { 4, 5, 6, 7 };
        Expect(SelectCandidateTokens(centroid_logits, token_ordering, 2) == expected,
               "candidate tokens must follow the highest-scoring centroids");
    }

    void TestCentroidTiesUseTheLowerIndexFirst()
    {
        const std::vector<Eigen::bfloat16> centroid_logits = {
            Eigen::bfloat16 { 1.0f },
            Eigen::bfloat16 { 10.0f },
            Eigen::bfloat16 { 2.0f },
            Eigen::bfloat16 { 10.0f },
        };
        const std::vector<uint32_t> token_ordering = { 0, 1, 7, 5, 2, 3, 6, 4 };

        const std::vector<uint32_t> expected = { 7, 5, 6, 4 };
        Expect(SelectCandidateTokens(centroid_logits, token_ordering, 2) == expected,
               "equal centroid logits must use the lower centroid index first");
    }

    void TestRejectsInvalidMetadata()
    {
        const std::vector<Eigen::bfloat16> centroid_logits(4, Eigen::bfloat16 { 0.0f });
        const std::vector<uint32_t>        ordering = { 0, 1, 2, 3, 4, 5, 6, 7 };

        ExpectRuntimeError(
            [&] { SelectCandidateTokens(centroid_logits, ordering, 0); },
            "zero centroid top-k must be rejected");
        auto out_of_range = ordering;
        out_of_range[0]   = 8;
        ExpectRuntimeError(
            [&] {
                SelectCandidateTokens(
                    centroid_logits,
                    out_of_range,
                    centroid_logits.size());
            },
            "out-of-range canonical token IDs must be rejected");
    }

    void TestDraftQueryPositionFollowsTheInputLength()
    {
        Expect(
            GetDraftQueryPosition(124, 2048) == 123,
            "the draft query must use input_length minus one");
        ExpectRuntimeError(
            [] { GetDraftQueryPosition(0, 2048); },
            "an empty input must be rejected");
        ExpectRuntimeError(
            [] { GetDraftQueryPosition(2049, 2048); },
            "a draft query outside cache capacity must be rejected");
    }

    void TestPartialRejectionExposesOneMoreSharedKvRowThanQueryPosition()
    {
        const uint16_t query_position        = GetDraftQueryPosition(124, 2048);
        const uint16_t visible_shared_kv_len = GetDraftVisibleSharedKvLen(
            124,
            130,
            2048);
        Expect(query_position == 123, "partial rejection keeps the query on the last input");
        Expect(
            visible_shared_kv_len == 124,
            "partial rejection exposes target KV through the current input length");
        Expect(
            visible_shared_kv_len == query_position + 1,
            "query position and visible shared KV length must remain independent");
    }

    void TestSharedKvVisibilityNeverExceedsComputedTargetRows()
    {
        Expect(
            GetDraftVisibleSharedKvLen(124, 123, 2048) == 123,
            "the initial or full-match round must not expose an uncomputed bonus row");
        ExpectRuntimeError(
            [] { GetDraftVisibleSharedKvLen(124, 0, 2048); },
            "an empty target KV cache must be rejected");
        ExpectRuntimeError(
            [] { GetDraftVisibleSharedKvLen(124, 2049, 2048); },
            "target KV availability outside cache capacity must be rejected");
    }

    void TestVerificationEmitsTheFirstTargetMismatch()
    {
        const std::vector<uint32_t> drafts  = { 10, 11, 12, 13, 14, 15 };
        const std::vector<uint32_t> target  = { 10, 21, 22, 23, 24, 25, 26 };
        const auto                  emitted = ResolveDraftTokens(drafts, target);

        Expect(emitted.size() == 2, "verification must stop at the first mismatch");
        Expect(
            emitted[0] == std::pair<uint32_t, bool> { 10, true },
            "the matching prefix is accepted");
        Expect(
            emitted[1] == std::pair<uint32_t, bool> { 21, false },
            "the mismatch uses the target token");
    }

    void TestVerificationEmitsTargetTokenWithoutDrafts()
    {
        const std::vector<uint32_t> drafts;
        const std::vector<uint32_t> target  = { 21 };
        const auto                  emitted = ResolveDraftTokens(drafts, target);

        Expect(
            emitted == std::vector<std::pair<uint32_t, bool>> { { 21, false } },
            "target-only verification must emit its token");
    }

    void TestVerificationAcceptsAnEarlyExitResult()
    {
        const std::vector<uint32_t> drafts  = { 10, 11, 12, 13, 14, 15 };
        const std::vector<uint32_t> target  = { 10, 21 };
        const auto                  emitted = ResolveDraftTokens(drafts, target);

        Expect(emitted.size() == 2, "early verification must stop at its mismatch");
        Expect(emitted[0] == std::pair<uint32_t, bool> { 10, true }, "prefix accepted");
        Expect(emitted[1] == std::pair<uint32_t, bool> { 21, false }, "target mismatch emitted");
    }

    void TestVerificationEmitsBonusAfterAFullMatch()
    {
        const std::vector<uint32_t> drafts  = { 10, 11, 12, 13, 14, 15 };
        const std::vector<uint32_t> target  = { 10, 11, 12, 13, 14, 15, 16 };
        const auto                  emitted = ResolveDraftTokens(drafts, target);

        Expect(emitted.size() == 7, "a full match must also emit the target bonus token");
        for (size_t index = 0; index < drafts.size(); ++index)
        {
            Expect(
                emitted[index] == std::pair<uint32_t, bool> { drafts[index], true },
                "every matching draft token must be marked accepted");
        }
        Expect(
            emitted.back() == std::pair<uint32_t, bool> { 16, false },
            "the bonus token comes from target");
    }

    void TestVerificationRejectsAnIncompleteTargetResult()
    {
        const std::vector<uint32_t> drafts = { 10, 11 };
        const std::vector<uint32_t> target = { 10, 11 };
        ExpectRuntimeError(
            [&] { ResolveDraftTokens(drafts, target); },
            "verification requires one more target result than draft tokens");
    }

} // namespace

int main()
{
    TestCausalMaskUsesCompiledContextStride();
    TestCausalMaskSpansAContextBucketBoundary();
    TestCausalMaskUsesRelativeSlidingColumns();
    TestCausalMaskKeepsPaddingMaskedAndRejectsInvalidRanges();
    TestSelectsTokensFromTheHighestScoringCentroids();
    TestCentroidTiesUseTheLowerIndexFirst();
    TestRejectsInvalidMetadata();
    TestDraftQueryPositionFollowsTheInputLength();
    TestPartialRejectionExposesOneMoreSharedKvRowThanQueryPosition();
    TestSharedKvVisibilityNeverExceedsComputedTargetRows();
    TestVerificationEmitsTheFirstTargetMismatch();
    TestVerificationEmitsTargetTokenWithoutDrafts();
    TestVerificationAcceptsAnEarlyExitResult();
    TestVerificationEmitsBonusAfterAFullMatch();
    TestVerificationRejectsAnIncompleteTargetResult();
    return s_Failures == 0 ? 0 : 1;
}
