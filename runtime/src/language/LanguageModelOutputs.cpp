#include "Utils.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include <fmt/format.h>

namespace simaai::llima
{

    void LanguageModel::append_step_logits(std::vector<Eigen::bfloat16>& logits)
    {
        auto& buffer          = get_buffer("n1_buffer4");
        const auto vocab_size = cfg_.lm_cfg.token_cfg.vocab_size;
        buffer.invalidate_cache(0, static_cast<size_t>(vocab_size) * sizeof(Eigen::bfloat16));
        const auto* values = static_cast<const Eigen::bfloat16*>(buffer.get_virtual_addr());
        logits.insert(logits.end(), values, values + vocab_size);
    }

    uint32_t LanguageModel::read_step_token(uint16_t num_tokens, uint16_t last_row)
    {
        if (!cfg_.lm_cfg.is_spec_decode())
        {
            auto& buffer              = get_buffer("n1_buffer4");
            const size_t result_bytes = lm_head_returns_logits_ ? static_cast<size_t>(cfg_.lm_cfg.token_cfg.vocab_size)
                                                                      * sizeof(Eigen::bfloat16) :
                                                                  sizeof(uint32_t);
            buffer.invalidate_cache(0, result_bytes);
            return lm_head_returns_logits_ ? calc_next_token_id(&buffer) :
                                             *static_cast<const uint32_t*>(buffer.get_virtual_addr());
        }

        const auto window  = LayerExecutor::make_logits_window(cfg_.lm_cfg, num_tokens, last_row);
        const uint16_t row = last_row - window.first;
        const auto token   = read_token_row(window.width, row);
        if (cfg_.lm_cfg.is_gemma4_mtp_target()) { capture_mtp_prefill_hidden_row(window.width, row); }
        return token;
    }

    uint32_t LanguageModel::read_token_row(uint16_t width, uint16_t row)
    {
        if (!lm_head_returns_logits_)
        {
            auto& buffer         = get_buffer(fmt::format("n{}_buffer4", width));
            const auto row_bytes = buffer.get_buf_len(std::vector<uint32_t> { 1, 1 });
            const auto offset    = static_cast<size_t>(row) * row_bytes;
            buffer.invalidate_cache(offset, row_bytes);
            return *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buffer.get_virtual_addr()) + offset);
        }
        std::vector<LmHeadLogitView> views;
        prepare_lm_head_logit_views(width, width, views);
        return read_lm_head_logit_row(views, row);
    }

    void LanguageModel::prepare_lm_head_logit_views(uint16_t num_tokens,
                                                    uint16_t output_rows,
                                                    std::vector<LmHeadLogitView>& views)
    {
        const uint32_t output_size = cfg_.lm_cfg.get_lm_head_output_size();
        const uint16_t num_splits  = cfg_.lm_cfg.lm_head_num_splits;
        views.clear();
        views.reserve(num_splits);
        const uint32_t split_dim = cfg_.lm_cfg.lm_head_split_dim;
        for (uint16_t split_idx = 0; split_idx < num_splits; ++split_idx)
        {
            const uint32_t split_begin = static_cast<uint32_t>(split_idx) * split_dim;
            const uint32_t split_size =
                (num_splits == 1) ? output_size : std::min<uint32_t>(split_dim, output_size - split_begin);
            const std::string buf_name = (num_splits == 1) ? fmt::format("n{}_buffer4", num_tokens) :
                                                             fmt::format("n{}_lm_split{}", num_tokens, split_idx);
            auto& buf                  = get_buffer(buf_name);
            if (buf.get_dtype() != "bfloat16" || buf.get_shape().size() != 2 || buf.get_shape().front() != output_rows
                || buf.get_shape().back() != split_size)
            {
                throw std::runtime_error("Invalid lm_head logit buffer");
            }
            views.emplace_back(LmHeadLogitView { &buf, static_cast<const uint8_t*>(buf.get_virtual_addr()),
                                                 buf.get_buf_len(std::vector<uint32_t> { 1, split_size }), split_begin,
                                                 split_size });
        }
    }

    std::pair<float, uint32_t>
    LanguageModel::argmax_token_range(const Eigen::bfloat16* logits, uint32_t begin, uint32_t count) const
    {
        const auto [maximum, offset] = argmax_bf16(logits, count);
        const auto& suppressed       = assets_->suppressed_tokens;
        if (suppressed.empty() || !suppressed[begin + offset]) { return { maximum, begin + offset }; }

        float best     = -std::numeric_limits<float>::infinity();
        uint32_t index = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0; i < count; ++i)
        {
            const float value = static_cast<float>(logits[i]);
            if (!suppressed[begin + i] && (value > best || (value == best && begin + i < index)))
            {
                best  = value;
                index = begin + i;
            }
        }
        return { best, index };
    }

    uint32_t LanguageModel::argmax_lm_head_row(std::span<const LmHeadLogitView> views, uint16_t row) const
    {
        uint32_t best_index = std::numeric_limits<uint32_t>::max();
        float best_value    = -std::numeric_limits<float>::infinity();
        for (const auto& view : views)
        {
            const auto* row_ptr =
                reinterpret_cast<const Eigen::bfloat16*>(view.data + static_cast<size_t>(row) * view.row_bytes);
            const auto [value, index] = argmax_token_range(row_ptr, view.vocab_begin, view.width);
            if (value > best_value || (value == best_value && index < best_index))
            {
                best_value = value;
                best_index = index;
            }
        }
        return best_index;
    }

    uint32_t LanguageModel::read_lm_head_logit_row(std::span<const LmHeadLogitView> views, uint16_t row) const
    {
        for (const auto& view : views)
        {
            view.buffer->invalidate_cache(static_cast<size_t>(row) * view.row_bytes, view.row_bytes);
        }
        return argmax_lm_head_row(views, row);
    }

    std::vector<uint32_t> LanguageModel::argmax_lm_head_rows(uint16_t num_tokens,
                                                             uint16_t valid_tokens,
                                                             std::span<const uint32_t> expected_draft_tokens)
    {
        if (valid_tokens == 0 || valid_tokens > num_tokens
            || (!expected_draft_tokens.empty() && expected_draft_tokens.size() + 1 != valid_tokens))
        {
            throw std::runtime_error(
                fmt::format("Requested {} lm_head rows from n{} output", valid_tokens, num_tokens));
        }

        if (!lm_head_returns_logits_)
        {
            std::vector<uint32_t> token_ids;
            token_ids.reserve(valid_tokens);
            for (uint16_t row = 0; row < valid_tokens; ++row)
            {
                const auto token = read_token_row(num_tokens, row);
                token_ids.emplace_back(token);
                if (row < expected_draft_tokens.size() && token != expected_draft_tokens[row]) { break; }
            }
            return token_ids;
        }

        std::vector<LmHeadLogitView> views;
        prepare_lm_head_logit_views(num_tokens, num_tokens, views);

        std::vector<uint32_t> best_indices;
        best_indices.reserve(valid_tokens);
        for (uint16_t row = 0; row < valid_tokens; ++row)
        {
            const auto best_index = read_lm_head_logit_row(views, row);
            best_indices.emplace_back(best_index);
            if (row < expected_draft_tokens.size() && best_index != expected_draft_tokens[row]) { break; }
        }
        return best_indices;
    }

} // namespace simaai::llima
