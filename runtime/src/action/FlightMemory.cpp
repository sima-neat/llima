#include "action/FlightMemory.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <fmt/format.h>

#include "action/ActionHost.hpp"

namespace simaai::llima::action
{

    namespace
    {
        struct Closes
        {
            std::vector<uint64_t> steps; // Ascending; the first step of the rows first.
            bool tail = false;           // The last entry is only the live tail.
        };

        Closes find_closes(std::span<const float> rows, uint32_t dim, uint64_t first_step, const EventRule& rule)
        {
            Closes closes;
            if (dim == 0 || rows.size() % dim != 0)
            {
                throw std::invalid_argument(fmt::format("{} executed values are not rows of {}", rows.size(), dim));
            }
            const size_t count = rows.size() / dim;
            if (count == 0) { return closes; }
            const uint64_t min_gap     = std::max<uint32_t>(1, rule.min_gap);
            const uint64_t max_segment = std::max<uint32_t>(1, rule.max_segment);
            closes.steps.push_back(first_step);
            for (size_t i = 1; i < count; ++i)
            {
                const uint64_t step = first_step + i;
                const uint64_t gap  = step - closes.steps.back();
                if (gap < min_gap) { continue; }
                // The difference in FP32 as the rows are stored; its norm accumulated in double.
                double squares = 0.0;
                for (uint32_t d = 0; d < dim; ++d)
                {
                    const float difference = rows[i * dim + d] - rows[(i - 1) * dim + d];
                    squares += static_cast<double>(difference) * difference;
                }
                if (std::sqrt(squares) > static_cast<double>(rule.threshold) || gap >= max_segment)
                {
                    closes.steps.push_back(step);
                }
            }
            const uint64_t last = first_step + count - 1;
            if (rule.live_tail && closes.steps.back() != last)
            {
                closes.steps.push_back(last);
                closes.tail = true;
            }
            return closes;
        }

        std::vector<Segment> to_segments(const Closes& closes, uint32_t max_events)
        {
            std::vector<Segment> segments;
            for (size_t k = 0; k < closes.steps.size(); ++k)
            {
                segments.push_back({ closes.steps[k > 0 ? k - 1 : 0], closes.steps[k] });
            }
            // Whole segments are dropped by age, so a kept segment's ends never change.
            if (segments.size() > max_events)
            {
                segments.erase(segments.begin(), segments.end() - static_cast<std::ptrdiff_t>(max_events));
            }
            return segments;
        }

    } // namespace


    std::vector<Segment>
    detect_segments(std::span<const float> rows, uint32_t dim, uint64_t first_step, const EventRule& rule)
    {
        return to_segments(find_closes(rows, dim, first_step, rule), rule.max_events);
    }


    uint64_t nearest_frame(uint64_t step, std::span<const uint64_t> frame_steps)
    {
        if (frame_steps.empty()) { throw std::invalid_argument("No frame to snap an anchor to"); }
        const auto after = std::lower_bound(frame_steps.begin(), frame_steps.end(), step);
        if (after == frame_steps.end()) { return frame_steps.back(); }
        if (*after == step || after == frame_steps.begin()) { return *after; }
        const uint64_t before = *(after - 1);
        return step - before <= *after - step ? before : *after;
    }


    std::span<const float> MemoryUpdate::segment_rows(size_t event, uint32_t dim) const
    {
        const auto& segment = segments.at(event);
        return std::span<const float>(window).subspan((segment.start - window_start) * dim,
                                                      (segment.end - segment.start + 1) * dim);
    }


    FlightMemory::FlightMemory(EventRule rule, uint32_t action_dim) : rule_(rule), dim_(action_dim)
    {
        if (dim_ == 0 || rule_.window == 0 || rule_.max_events == 0)
        {
            throw std::invalid_argument("A flight memory needs actions, a window and events");
        }
    }


    void FlightMemory::clear()
    {
        steps_   = 0;
        snapped_ = 0;
        window_.clear();
        pending_.clear();
        kept_.clear();
    }


    MemoryUpdate FlightMemory::begin(std::span<const float> executed) const
    {
        if (executed.size() % dim_ != 0)
        {
            throw std::invalid_argument(
                fmt::format("History actions: {} values are not rows of {}", executed.size(), dim_));
        }
        MemoryUpdate update;
        update.assumed               = executed.empty();
        std::span<const float> added = update.assumed ? std::span<const float>(pending_) : executed;
        const uint64_t added_rows    = added.size() / dim_;
        update.request_step          = steps_ + added_rows;

        update.window.reserve(window_.size() + added.size());
        update.window.assign(window_.begin(), window_.end());
        update.window.insert(update.window.end(), added.begin(), added.end());
        const size_t limit = static_cast<size_t>(rule_.window) * dim_;
        if (update.window.size() > limit)
        {
            update.window.erase(update.window.begin(), update.window.end() - static_cast<std::ptrdiff_t>(limit));
        }
        update.window_start = update.request_step - update.window.size() / dim_;

        const auto closes = find_closes(update.window, dim_, update.window_start, rule_);
        update.segments   = to_segments(closes, rule_.max_events);
        if (!closes.steps.empty()) { update.last_close = closes.steps[closes.steps.size() - (closes.tail ? 2 : 1)]; }
        if (update.segments.empty()) { return update; }

        // Frames a missing anchor may use: the kept ones, this request's history or, without history, its own.
        std::vector<uint64_t> frames;
        for (const auto& kept : kept_) { frames.push_back(kept.first); }
        if (update.assumed) { frames.push_back(update.request_step); }
        else
        {
            for (uint64_t step = steps_; step < update.request_step; ++step) { frames.push_back(step); }
        }
        std::sort(frames.begin(), frames.end());
        frames.erase(std::unique(frames.begin(), frames.end()), frames.end());

        const auto source_of = [&](uint64_t frame) {
            AnchorSource source;
            source.frame = frame;
            if (frame == update.request_step && update.assumed) { source.kind = AnchorSource::Kind::Request; }
            else if (!update.assumed && frame >= steps_ && frame < update.request_step)
            {
                source.kind          = AnchorSource::Kind::History;
                source.history_index = frame - steps_;
            }
            else { source.kind = AnchorSource::Kind::Kept; }
            return source;
        };
        const auto anchor_of = [&](uint64_t step) -> uint32_t {
            for (size_t i = 0; i < update.anchors.size(); ++i)
            {
                if (update.anchors[i].step == step) { return static_cast<uint32_t>(i); }
            }
            const bool exact = std::binary_search(frames.begin(), frames.end(), step);
            auto source      = source_of(exact ? step : nearest_frame(step, frames));
            source.step      = step;
            if (!exact && !update.assumed) { ++update.snapped; }
            update.anchors.push_back(source);
            return static_cast<uint32_t>(update.anchors.size() - 1);
        };
        for (const auto& segment : update.segments)
        {
            const auto start = anchor_of(segment.start);
            update.event_anchors.push_back({ start, anchor_of(segment.end) });
        }
        return update;
    }


    void FlightMemory::commit(MemoryUpdate&& update, std::vector<float> answer_rows)
    {
        if (answer_rows.size() % dim_ != 0)
        {
            throw std::invalid_argument(fmt::format("{} answer values are not rows of {}", answer_rows.size(), dim_));
        }
        for (auto& [step, features] : update.new_features)
        {
            const auto at = std::lower_bound(kept_.begin(), kept_.end(), step,
                                             [](const auto& kept, uint64_t s) { return kept.first < s; });
            if (at != kept_.end() && at->first == step) { at->second = std::move(features); }
            else { kept_.insert(at, { step, std::move(features) }); }
        }
        // Keep what the current events use, and every frame a later event could snap to: from the last kept
        // frame at or before the last close (not the live tail) on. A later close is after that close.
        std::vector<uint64_t> used;
        for (const auto& anchor : update.anchors) { used.push_back(anchor.frame); }
        uint64_t from = update.window_start;
        if (!update.segments.empty())
        {
            for (const auto& kept : kept_)
            {
                if (kept.first <= update.last_close) { from = std::max(from, kept.first); }
            }
        }
        std::erase_if(kept_, [&](const auto& kept) {
            return kept.first < from && std::find(used.begin(), used.end(), kept.first) == used.end();
        });
        steps_ = update.request_step;
        snapped_ += update.snapped;
        window_  = std::move(update.window);
        pending_ = std::move(answer_rows);
    }


    const MemoryFeatures* FlightMemory::features(uint64_t step) const
    {
        const auto at = std::lower_bound(kept_.begin(), kept_.end(), step,
                                         [](const auto& kept, uint64_t s) { return kept.first < s; });
        return at != kept_.end() && at->first == step ? &at->second : nullptr;
    }


    std::vector<float> executed_rows(std::span<const float> robot_actions, const ActionConfig& config)
    {
        const uint32_t dim = config.action_dim;
        if (dim == 0 || robot_actions.size() % dim != 0)
        {
            throw std::invalid_argument(fmt::format("{} actions are not rows of {}", robot_actions.size(), dim));
        }
        if (config.action_normalization.rows > 1)
        {
            throw std::invalid_argument("A flight memory needs one row of action statistics");
        }
        std::vector<float> rows;
        rows.reserve(robot_actions.size());
        for (size_t first = 0; first < robot_actions.size(); first += dim)
        {
            const auto row = normalize(robot_actions.subspan(first, dim), config.action_normalization);
            rows.insert(rows.end(), row.begin(), row.end());
        }
        return rows;
    }

} // namespace simaai::llima::action
