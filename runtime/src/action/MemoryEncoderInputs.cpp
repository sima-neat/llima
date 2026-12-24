#include "action/MemoryEncoderInputs.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>

namespace simaai::llima::action
{

    MemoryEncoderInputs::MemoryEncoderInputs(const MemoryEncoderShape& shape,
                                             std::vector<float> age_table,
                                             std::vector<float> prompt,
                                             float closed) :
        shape_(shape), age_table_(std::move(age_table)), prompt_(std::move(prompt)), closed_(Eigen::bfloat16(closed))
    {
        const auto& s = shape_;
        if (s.events == 0 || s.segment_rows < 2 || s.action_dim == 0 || s.anchor_rows == 0 || s.anchor_width == 0
            || s.tokens_per_event == 0 || s.width == 0)
        {
            throw std::invalid_argument("A memory encoder needs slots, segment rows, actions, anchors and tokens");
        }
        if (age_table_.empty() || age_table_.size() % s.width != 0)
        {
            throw std::invalid_argument(
                fmt::format("The memory age table holds {} values, not rows of {}", age_table_.size(), s.width));
        }
        if (prompt_.size() != static_cast<size_t>(s.prompt_rows) * s.width)
        {
            throw std::invalid_argument(fmt::format("The memory prompt table holds {} values, not [{}, {}]",
                                                    prompt_.size(), s.prompt_rows, s.width));
        }
        for (size_t input = 0; input < Count; ++input)
        {
            if (input == Anchors || input == Mask) { continue; }
            size_t count = 1;
            for (const auto dim : dimensions(shape_, static_cast<Input>(input))) { count *= dim; }
            values_[input].assign(count, 0.0f);
        }
        {
            const auto dims = dimensions(shape_, Mask);
            mask_.assign(dims[0] * dims[1], closed_);
        }
        zero_block_.assign(anchor_block_values(), Eigen::bfloat16 { 0.0f });
        block_features_.assign(static_cast<size_t>(2) * s.events, nullptr);
        for (size_t input = 0; input < Count; ++input)
        {
            const auto dims = dimensions(shape_, static_cast<Input>(input));
            size_t rows     = 1;
            for (size_t d = 0; d + 1 < dims.size(); ++d) { rows *= dims[d]; }
            changed_rows_[input].assign(rows, 0);
        }
        slot_codes_.assign(s.events, 0);
        row_codes_.assign(s.slot_rows(), 0);
        changed_blocks_.assign(static_cast<size_t>(2) * s.events, 0);
        block_frames_.assign(static_cast<size_t>(2) * s.events, Empty);
    }


    std::vector<size_t> MemoryEncoderInputs::dimensions(const MemoryEncoderShape& shape, Input input)
    {
        const size_t events = shape.events;
        const size_t two    = 2 * static_cast<size_t>(shape.anchor_rows);
        const size_t rows   = static_cast<size_t>(events) * shape.tokens_per_event;
        switch (input)
        {
            case Segments: return { events, shape.segment_rows, shape.action_dim };
            case Pool: return { events, events * shape.segment_rows };
            case Anchors: return { events * two, shape.anchor_width };
            case Mask: return { rows, events * two };
            case Slot: return { shape.slot_rows(), shape.width };
            case Gate: return { shape.slot_rows(), 1 };
            case Count: break;
        }
        throw std::invalid_argument("No such memory encoder input");
    }


    std::span<const float> MemoryEncoderInputs::values(Input input) const
    {
        if (input == Anchors || input == Mask || input >= Count)
        {
            throw std::invalid_argument("The anchors and the mask are BF16");
        }
        return values_[input];
    }


    std::span<const Eigen::bfloat16> MemoryEncoderInputs::anchor_block(size_t block) const
    {
        if (block >= changed_blocks_.size() || !changed_blocks_[block])
        {
            throw std::logic_error(fmt::format("Anchor block {} did not change in the last build", block));
        }
        const auto* features = block_features_[block];
        return features ? std::span<const Eigen::bfloat16>(*features) : std::span<const Eigen::bfloat16>(zero_block_);
    }


    void MemoryEncoderInputs::forget()
    {
        built_events_ = Unbuilt;
        std::fill(block_frames_.begin(), block_frames_.end(), Empty);
    }


    uint32_t MemoryEncoderInputs::build(const MemoryUpdate& update, std::span<const MemoryFeatures* const> anchors)
    {
        const auto& s       = shape_;
        const uint32_t n    = static_cast<uint32_t>(update.segments.size());
        const uint32_t used = s.events - std::min(n, s.events);
        if (n > s.events)
        {
            throw std::invalid_argument(fmt::format("{} events; the memory encoder has {} slots", n, s.events));
        }
        if (anchors.size() != update.anchors.size()) { throw std::invalid_argument("One set of features per anchor"); }
        const size_t two   = 2 * static_cast<size_t>(s.anchor_rows);
        const size_t block = anchor_block_values();
        const bool first   = built_events_ == Unbuilt;
        changed_.fill(0);

        // Segments and pool: the segments grow with the live tail, so they are rewritten every time.
        auto& segments = values_[Segments];
        auto& pool     = values_[Pool];
        std::fill(segments.begin(), segments.end(), 0.0f);
        std::fill(pool.begin(), pool.end(), 0.0f);
        for (uint32_t k = 0; k < n; ++k)
        {
            const size_t slot = used + k;
            const auto rows   = update.segment_rows(k, s.action_dim);
            const size_t len  = rows.size() / s.action_dim;
            if (len == 0 || len >= s.segment_rows)
            {
                throw std::invalid_argument(
                    fmt::format("Event {} has {} steps; the memory encoder takes 1 .. {}", k, len, s.segment_rows - 1));
            }
            std::copy(rows.begin(), rows.end(), segments.begin() + slot * s.segment_rows * s.action_dim);
            const float mean = 1.0f / static_cast<float>(len);
            std::fill_n(pool.begin() + slot * s.events * s.segment_rows + slot * s.segment_rows, len, mean);
        }
        changed_[Segments] = changed_[Pool] = 1;
        std::fill(changed_rows_[Segments].begin(), changed_rows_[Segments].end(), 1);
        std::fill(changed_rows_[Pool].begin(), changed_rows_[Pool].end(), 1);

        // Anchor pair positions: an event keeps the position that holds its frames, the live tail the one that
        // holds its start (its end moved), a new event takes the first free position.
        const auto event_frames = [&](uint32_t k) {
            const auto& ends = update.event_anchors.at(k);
            return std::array<uint64_t, 2> { update.anchors.at(ends[0]).frame, update.anchors.at(ends[1]).frame };
        };
        next_positions_.assign(n, Unbuilt);
        claimed_.assign(s.events, 0);
        const auto place = [&](uint32_t k, uint32_t position) {
            next_positions_[k] = position;
            claimed_[position] = 1;
        };
        for (uint32_t k = 0; k < n; ++k)
        {
            const auto frames = event_frames(k);
            for (uint32_t p = 0; p < s.events; ++p)
            {
                if (!claimed_[p] && block_frames_[2 * p] == frames[0] && block_frames_[2 * p + 1] == frames[1])
                {
                    place(k, p);
                    break;
                }
            }
        }
        for (uint32_t k = 0; k < n; ++k)
        {
            if (next_positions_[k] != Unbuilt) { continue; }
            const auto start = event_frames(k)[0];
            for (uint32_t p = 0; p < s.events; ++p)
            {
                if (!claimed_[p] && block_frames_[2 * p] == start)
                {
                    place(k, p);
                    break;
                }
            }
        }
        for (uint32_t k = 0; k < n; ++k)
        {
            if (next_positions_[k] != Unbuilt) { continue; }
            place(k, static_cast<uint32_t>(std::find(claimed_.begin(), claimed_.end(), 0) - claimed_.begin()));
        }

        // Anchor blocks: a block is rewritten only when its frame changed; a free position keeps what it holds.
        std::fill(changed_blocks_.begin(), changed_blocks_.end(), 0);
        for (uint32_t k = 0; k < n; ++k)
        {
            const auto& ends = update.event_anchors.at(k);
            for (size_t end = 0; end < 2; ++end)
            {
                const auto index           = ends[end];
                const MemoryFeatures* from = anchors[index];
                const auto& source         = update.anchors[index];
                if (!from || from->size() != block)
                {
                    throw std::invalid_argument(fmt::format("Anchor at step {}: features of {} values, not {}",
                                                            source.step, from ? from->size() : 0, block));
                }
                const size_t b = 2 * static_cast<size_t>(next_positions_[k]) + end;
                if (!first && source.kind == AnchorSource::Kind::Kept && source.frame == block_frames_[b]) { continue; }
                block_features_[b] = from;
                block_frames_[b]   = source.frame;
                changed_blocks_[b] = 1;
                changed_[Anchors]  = 1;
            }
        }
        if (first)
        {
            for (uint32_t p = 0; p < s.events; ++p)
            {
                if (claimed_[p]) { continue; }
                for (size_t b = 2 * static_cast<size_t>(p); b < 2 * static_cast<size_t>(p) + 2; ++b)
                {
                    block_features_[b] = nullptr;
                    block_frames_[b]   = Empty;
                    changed_blocks_[b] = 1;
                }
            }
            changed_[Anchors] = 1;
        }

        // Mask: each slot's rows see its event's pair position; an empty slot's rows the first column of the
        // first free position. Only the rows of a slot whose position or state changed are rewritten, and of
        // them only the span the slot closed and the one it opened (the first build writes every value).
        const auto free_position =
            static_cast<uint32_t>(std::find(claimed_.begin(), claimed_.end(), 0) - claimed_.begin());
        auto& mask_rows      = changed_rows_[Mask];
        const size_t columns = s.events * two;
        const auto open_span = [&](uint32_t code) {
            // A slot's state: its position, and whether its event is valid (its pair) or not (one column).
            return std::pair<size_t, size_t> { (code / 2) * two, code % 2 ? 1 : two };
        };
        std::fill(mask_rows.begin(), mask_rows.end(), 0);
        for (uint32_t slot = 0; slot < s.events; ++slot)
        {
            const uint32_t code = slot < used ? 2 * free_position + 1 : 2 * next_positions_[slot - used];
            if (!first && slot_codes_[slot] == code) { continue; }
            const auto [closing, closing_size] = open_span(slot_codes_[slot]);
            const auto [opening, opening_size] = open_span(code);
            slot_codes_[slot]                  = code;
            const size_t first_row             = static_cast<size_t>(slot) * s.tokens_per_event;
            for (size_t q = 0; q < s.tokens_per_event; ++q)
            {
                auto* row = mask_.data() + (first_row + q) * columns;
                if (first) { std::fill_n(row, columns, closed_); }
                else { std::fill_n(row + closing, closing_size, closed_); }
                std::fill_n(row + opening, opening_size, Eigen::bfloat16 { 0.0f });
                mask_rows[first_row + q] = 1;
            }
            changed_[Mask] = 1;
        }

        // Slot rows and gate: per row the prompt row, the age row of an event or nothing; a row is rewritten
        // only when that changes.
        const size_t max_age = age_table_.size() / s.width;
        const size_t lead    = static_cast<size_t>(used) * s.tokens_per_event;
        auto& rows           = values_[Slot];
        auto& gate           = values_[Gate];
        auto& slot_rows      = changed_rows_[Slot];
        auto& gate_rows      = changed_rows_[Gate];
        std::fill(slot_rows.begin(), slot_rows.end(), 0);
        std::fill(gate_rows.begin(), gate_rows.end(), 0);
        for (size_t row = 0; row < s.slot_rows(); ++row)
        {
            // Codes: 0 nothing, 1 + p prompt row p, 1 + P + age an event's row of that age.
            uint32_t code = 0;
            if (n > 0 && row >= lead && row < lead + s.prompt_rows) { code = static_cast<uint32_t>(1 + row - lead); }
            else if (row >= s.prompt_rows && (row - s.prompt_rows) / s.tokens_per_event >= used)
            {
                const size_t slot = (row - s.prompt_rows) / s.tokens_per_event;
                code = static_cast<uint32_t>(1 + s.prompt_rows + std::min<size_t>(s.events - 1 - slot, max_age - 1));
            }
            if (!first && row_codes_[row] == code) { continue; }
            const auto out = rows.begin() + static_cast<std::ptrdiff_t>(row * s.width);
            if (code == 0) { std::fill_n(out, s.width, 0.0f); }
            else if (code <= s.prompt_rows)
            {
                std::copy_n(prompt_.begin() + static_cast<std::ptrdiff_t>((code - 1) * s.width), s.width, out);
            }
            else
            {
                const size_t age = code - 1 - s.prompt_rows;
                std::copy_n(age_table_.begin() + static_cast<std::ptrdiff_t>(age * s.width), s.width, out);
            }
            slot_rows[row]   = 1;
            changed_[Slot]   = 1;
            const float open = code > s.prompt_rows ? 1.0f : 0.0f;
            if (first || gate[row] != open)
            {
                gate[row]      = open;
                gate_rows[row] = 1;
                changed_[Gate] = 1;
            }
            row_codes_[row] = code;
        }
        built_events_ = n;
        return n == 0 ? 0 : s.prompt_rows + n * s.tokens_per_event;
    }

} // namespace simaai::llima::action
