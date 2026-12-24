#include "action/EpisodeMemory.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <fmt/format.h>

#include "action/ActionHost.hpp"

namespace simaai::llima::action
{

    namespace
    {
        // The steps the rule closes an event at, ascending, the first row's step first, into `steps`.
        void find_closes(std::span<const float> rows,
                         uint32_t dim,
                         uint64_t first_step,
                         const EventRule& rule,
                         std::vector<uint64_t>& steps)
        {
            steps.clear();
            if (dim == 0 || rows.size() % dim != 0)
            {
                throw std::invalid_argument(fmt::format("{} executed values are not rows of {}", rows.size(), dim));
            }
            const size_t count = rows.size() / dim;
            if (count == 0) { return; }
            const uint64_t min_gap     = std::max<uint32_t>(1, rule.min_gap);
            const uint64_t max_segment = std::max<uint32_t>(1, rule.max_segment);
            steps.push_back(first_step);
            for (size_t i = 1; i < count; ++i)
            {
                const uint64_t step = first_step + i;
                const uint64_t gap  = step - steps.back();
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
                    steps.push_back(step);
                }
            }
            const uint64_t last = first_step + count - 1;
            if (rule.live_tail && steps.back() != last) { steps.push_back(last); }
        }

        void to_segments(std::span<const uint64_t> closes, uint32_t max_events, std::vector<Segment>& segments)
        {
            segments.clear();
            for (size_t k = 0; k < closes.size(); ++k) { segments.push_back({ closes[k > 0 ? k - 1 : 0], closes[k] }); }
            // Whole segments are dropped by age, so a kept segment's ends never change.
            if (segments.size() > max_events)
            {
                segments.erase(segments.begin(), segments.end() - static_cast<std::ptrdiff_t>(max_events));
            }
        }

    } // namespace


    std::vector<Segment>
    detect_segments(std::span<const float> rows, uint32_t dim, uint64_t first_step, const EventRule& rule)
    {
        std::vector<uint64_t> closes;
        find_closes(rows, dim, first_step, rule, closes);
        std::vector<Segment> segments;
        to_segments(closes, rule.max_events, segments);
        return segments;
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


    EpisodeMemory::EpisodeMemory(EventRule rule, uint32_t action_dim) : rule_(rule), dim_(action_dim)
    {
        if (dim_ == 0 || rule_.window == 0 || rule_.max_events == 0)
        {
            throw std::invalid_argument("An episode memory needs actions, a window and events");
        }
        // At most a frame per step of the window, the one before it and the request's own.
        kept_.reserve(static_cast<size_t>(rule_.window) + 2);
    }


    void EpisodeMemory::clear()
    {
        steps_ = 0;
        window_.clear();
        pending_.clear();
        for (auto& kept : kept_) { spare_.push_back(std::move(kept.second)); }
        kept_.clear();
    }


    void EpisodeMemory::begin(std::span<const float> executed, MemoryUpdate& update) const
    {
        if (executed.size() % dim_ != 0)
        {
            throw std::invalid_argument(
                fmt::format("History actions: {} values are not rows of {}", executed.size(), dim_));
        }
        update.assumed               = executed.empty();
        std::span<const float> added = update.assumed ? std::span<const float>(pending_) : executed;
        const uint64_t added_rows    = added.size() / dim_;
        update.request_step          = steps_ + added_rows;
        update.segments.clear();
        update.anchors.clear();
        update.event_anchors.clear();
        update.new_features.clear();

        update.window.assign(window_.begin(), window_.end());
        update.window.insert(update.window.end(), added.begin(), added.end());
        const size_t limit = static_cast<size_t>(rule_.window) * dim_;
        if (update.window.size() > limit)
        {
            update.window.erase(update.window.begin(), update.window.end() - static_cast<std::ptrdiff_t>(limit));
        }
        update.window_start = update.request_step - update.window.size() / dim_;

        find_closes(update.window, dim_, update.window_start, rule_, update.closes);
        to_segments(update.closes, rule_.max_events, update.segments);
        if (update.segments.empty()) { return; }

        // The frames an anchor may use: the kept ones and this request's own (after every kept one).
        auto& frames = update.frames;
        frames.clear();
        for (const auto& kept : kept_) { frames.push_back(kept.first); }
        if (frames.empty() || frames.back() != update.request_step) { frames.push_back(update.request_step); }

        const auto anchor_of = [&](uint64_t step) -> uint32_t {
            for (size_t i = 0; i < update.anchors.size(); ++i)
            {
                if (update.anchors[i].step == step) { return static_cast<uint32_t>(i); }
            }
            AnchorSource source;
            source.step  = step;
            source.frame = nearest_frame(step, frames);
            source.kind  = source.frame == update.request_step ? AnchorSource::Kind::Request : AnchorSource::Kind::Kept;
            update.anchors.push_back(source);
            return static_cast<uint32_t>(update.anchors.size() - 1);
        };
        for (const auto& segment : update.segments)
        {
            const auto start = anchor_of(segment.start);
            update.event_anchors.push_back({ start, anchor_of(segment.end) });
        }
    }


    void EpisodeMemory::keep(uint64_t step, MemoryFeatures&& features)
    {
        const auto at = std::lower_bound(kept_.begin(), kept_.end(), step,
                                         [](const auto& kept, uint64_t s) { return kept.first < s; });
        if (at != kept_.end() && at->first == step) { at->second = std::move(features); }
        else { kept_.insert(at, { step, std::move(features) }); }
    }


    MemoryFeatures EpisodeMemory::take_storage()
    {
        if (spare_.empty()) { return {}; }
        auto storage = std::move(spare_.back());
        spare_.pop_back();
        return storage;
    }


    void EpisodeMemory::commit(MemoryUpdate& update, std::span<const float> answer_rows)
    {
        if (answer_rows.size() % dim_ != 0)
        {
            throw std::invalid_argument(fmt::format("{} answer values are not rows of {}", answer_rows.size(), dim_));
        }
        for (auto& [step, features] : update.new_features) { keep(step, std::move(features)); }
        update.new_features.clear();
        // Keep every frame a later event could snap to. A later request's window starts at or after this one's,
        // and the rule cuts its events afresh from that start (an event's ends can move back to an older
        // frame), so its anchors are steps from this window's start on: keep the last frame at or before
        // that start and every frame after it.
        uint64_t from = 0;
        for (const auto& kept : kept_)
        {
            if (kept.first <= update.window_start) { from = kept.first; }
        }
        const auto dropped = [&](const auto& kept) {
            return kept.first < from
                   && std::none_of(update.anchors.begin(), update.anchors.end(),
                                   [&](const AnchorSource& a) { return a.frame == kept.first; });
        };
        for (auto& kept : kept_)
        {
            if (dropped(kept)) { spare_.push_back(std::move(kept.second)); }
        }
        std::erase_if(kept_, dropped);
        steps_ = update.request_step;
        std::swap(window_, update.window);
        pending_.assign(answer_rows.begin(), answer_rows.end());
    }


    const MemoryFeatures* EpisodeMemory::features(uint64_t step) const
    {
        const auto at = std::lower_bound(kept_.begin(), kept_.end(), step,
                                         [](const auto& kept, uint64_t s) { return kept.first < s; });
        return at != kept_.end() && at->first == step ? &at->second : nullptr;
    }


    std::vector<float> executed_rows(std::span<const float> robot_actions, const ActionConfig& config)
    {
        std::vector<float> rows;
        executed_rows(robot_actions, config, rows);
        return rows;
    }


    void executed_rows(std::span<const float> robot_actions, const ActionConfig& config, std::vector<float>& rows)
    {
        const uint32_t dim = config.action_dim;
        if (dim == 0 || robot_actions.size() % dim != 0)
        {
            throw std::invalid_argument(fmt::format("{} actions are not rows of {}", robot_actions.size(), dim));
        }
        if (config.action_normalization.rows > 1)
        {
            throw std::invalid_argument("An episode memory needs one row of action statistics");
        }
        rows.assign(robot_actions.begin(), robot_actions.end());
        for (size_t first = 0; first < rows.size(); first += dim)
        {
            normalize_in_place(std::span(rows).subspan(first, dim), config.action_normalization);
        }
    }

} // namespace simaai::llima::action
