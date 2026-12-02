#include "Utils.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <fmt/format.h>

namespace simaai::llima
{

    void LanguageModel::AppendStepLogits(std::vector<Eigen::bfloat16>& logits)
    {
        auto&      buffer     = GetBuffer("n1_buffer4");
        const auto vocab_size = m_Cfg.lm_cfg.token_cfg.vocab_size;
        buffer.InvalidateCache(0, static_cast<size_t>(vocab_size) * sizeof(Eigen::bfloat16));
        const auto* values = static_cast<const Eigen::bfloat16*>(buffer.GetVirtualAddr());
        logits.insert(logits.end(), values, values + vocab_size);
    }

    uint32_t LanguageModel::ReadStepToken(uint16_t num_tokens, uint16_t last_row)
    {
        if (!m_Cfg.lm_cfg.IsSpecDecode())
        {
            auto&        buffer       = GetBuffer("n1_buffer4");
            const size_t result_bytes = m_LmHeadReturnsLogits ? static_cast<size_t>(m_Cfg.lm_cfg.token_cfg.vocab_size) * sizeof(Eigen::bfloat16) : sizeof(uint32_t);
            buffer.InvalidateCache(0, result_bytes);
            return m_LmHeadReturnsLogits ? CalcNextTokenId(&buffer) : *static_cast<const uint32_t*>(buffer.GetVirtualAddr());
        }

        const auto     window = LayerExecutor::MakeLogitsWindow(m_Cfg.lm_cfg, num_tokens, last_row);
        const uint16_t row    = last_row - window.First;
        const auto     token  = ReadTokenRow(window.Width, row);
        if (m_Cfg.lm_cfg.IsGemma4MtpTarget())
        {
            CaptureMtpPrefillHiddenRow(window.Width, row);
        }
        return token;
    }

    uint32_t LanguageModel::ReadTokenRow(uint16_t width, uint16_t row)
    {
        if (!m_LmHeadReturnsLogits)
        {
            auto&      buffer    = GetBuffer(fmt::format("n{}_buffer4", width));
            const auto row_bytes = buffer.GetBufLen(std::vector<uint32_t> { 1, 1 });
            const auto offset    = static_cast<size_t>(row) * row_bytes;
            buffer.InvalidateCache(offset, row_bytes);
            return *reinterpret_cast<const uint32_t*>(
                static_cast<const uint8_t*>(buffer.GetVirtualAddr()) + offset);
        }
        std::vector<LmHeadLogitView> views;
        PrepareLmHeadLogitViews(width, width, views);
        return ReadLmHeadLogitRow(views, row);
    }

    void LanguageModel::PrepareLmHeadLogitViews(uint16_t num_tokens, uint16_t output_rows, std::vector<LmHeadLogitView>& views)
    {
        const uint32_t output_size = m_Cfg.lm_cfg.GetLmHeadOutputSize();
        const uint16_t num_splits  = m_Cfg.lm_cfg.lm_head_num_splits;
        views.clear();
        views.reserve(num_splits);
        const uint32_t split_dim = m_Cfg.lm_cfg.lm_head_split_dim;
        for (uint16_t split_idx = 0; split_idx < num_splits; ++split_idx)
        {
            const uint32_t    split_begin = static_cast<uint32_t>(split_idx) * split_dim;
            const uint32_t    split_size  = (num_splits == 1) ? output_size : std::min<uint32_t>(split_dim, output_size - split_begin);
            const std::string buf_name    = (num_splits == 1) ? fmt::format("n{}_buffer4", num_tokens) : fmt::format("n{}_lm_split{}", num_tokens, split_idx);
            auto&             buf         = GetBuffer(buf_name);
            if (buf.GetDtype() != "bfloat16" || buf.GetShape().size() != 2 || buf.GetShape().front() != output_rows || buf.GetShape().back() != split_size)
            {
                throw std::runtime_error("Invalid lm_head logit buffer");
            }
            views.emplace_back(LmHeadLogitView {
                &buf,
                static_cast<const uint8_t*>(buf.GetVirtualAddr()),
                buf.GetBufLen(std::vector<uint32_t> { 1, split_size }),
                split_begin,
                split_size });
        }
    }

    uint32_t LanguageModel::ArgmaxLmHeadRow(std::span<const LmHeadLogitView> views, uint16_t row)
    {
        uint32_t best_index = 0;
        float    best_value = -std::numeric_limits<float>::infinity();
        for (const auto& view : views)
        {
            const auto* row_ptr = reinterpret_cast<const Eigen::bfloat16*>(
                view.Data + static_cast<size_t>(row) * view.RowBytes);
            const auto [value, offset] = ArgmaxBf16(row_ptr, view.Width);
            const uint32_t index       = view.VocabBegin + offset;
            if (value > best_value || (value == best_value && index < best_index))
            {
                best_value = value;
                best_index = index;
            }
        }
        return best_index;
    }

    uint32_t LanguageModel::ReadLmHeadLogitRow(std::span<const LmHeadLogitView> views, uint16_t row)
    {
        for (const auto& view : views)
        {
            view.Buffer->InvalidateCache(static_cast<size_t>(row) * view.RowBytes, view.RowBytes);
        }
        return ArgmaxLmHeadRow(views, row);
    }

    std::vector<uint32_t>
    LanguageModel::ArgmaxLmHeadRows(uint16_t num_tokens, uint16_t valid_tokens, std::span<const uint32_t> expected_draft_tokens)
    {
        if (valid_tokens == 0 || valid_tokens > num_tokens || (!expected_draft_tokens.empty() && expected_draft_tokens.size() + 1 != valid_tokens))
        {
            throw std::runtime_error(
                fmt::format("Requested {} lm_head rows from n{} output", valid_tokens, num_tokens));
        }

        if (!m_LmHeadReturnsLogits)
        {
            std::vector<uint32_t> token_ids;
            token_ids.reserve(valid_tokens);
            for (uint16_t row = 0; row < valid_tokens; ++row)
            {
                const auto token = ReadTokenRow(num_tokens, row);
                token_ids.emplace_back(token);
                if (row < expected_draft_tokens.size() && token != expected_draft_tokens[row])
                {
                    break;
                }
            }
            return token_ids;
        }

        std::vector<LmHeadLogitView> views;
        PrepareLmHeadLogitViews(num_tokens, num_tokens, views);

        std::vector<uint32_t> best_indices;
        best_indices.reserve(valid_tokens);
        for (uint16_t row = 0; row < valid_tokens; ++row)
        {
            const auto best_index = ReadLmHeadLogitRow(views, row);
            best_indices.emplace_back(best_index);
            if (row < expected_draft_tokens.size() && best_index != expected_draft_tokens[row])
            {
                break;
            }
        }
        return best_indices;
    }

} // namespace simaai::llima
