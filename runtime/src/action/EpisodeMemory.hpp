#pragma once
// The episode memory of a policy whose requests are not independent: the actions executed since the episode
// began, the events cut from them (segments between the moments the motion changed) and the vision features
// of the frames at the ends of those events. The engine keeps one per model; clear_caches() starts a new
// episode. Host code only; the engine runs the vision and the memory encoder on what an update asks for.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "action/ActionConfig.hpp"

namespace simaai::llima::action
{

    // Executed steps [start, end], absolute in the episode, inclusive.
    struct Segment
    {
        uint64_t start                                         = 0;
        uint64_t end                                           = 0;
        friend bool operator==(const Segment&, const Segment&) = default;
    };

    // The events of the executed rows [n, dim] (normalized) of steps first_step .. first_step + n - 1, oldest
    // first, at most rule.max_events. The first step always starts an event; a later step closes one when it is
    // at least min_gap steps after the last close and its action differs from the previous one by more than
    // the threshold (Euclidean), or when the segment has reached max_segment steps; with live_tail the last
    // step closes one too. Event k runs from close k-1 to close k (the first: from its own close).
    std::vector<Segment>
    detect_segments(std::span<const float> rows, uint32_t dim, uint64_t first_step, const EventRule& rule);

    // The step in `frame_steps` (ascending, not empty) nearest to `step`; the earlier one on a tie.
    uint64_t nearest_frame(uint64_t step, std::span<const uint64_t> frame_steps);

    // Vision features of one frame, as the memory encoder reads them.
    using MemoryFeatures = std::vector<Eigen::bfloat16>;

    // Where one anchor's features come from in a request.
    struct AnchorSource
    {
        enum class Kind
        {
            Kept,    // Features the memory kept from an earlier frame.
            Request, // The request's own frame: the features of its vision run.
        };
        uint64_t step  = 0; // The executed step the anchor stands for.
        uint64_t frame = 0; // The step of the nearest request frame, the frame used.
        Kind kind      = Kind::Kept;
    };

    // One request's view of the episode. Building it changes nothing; EpisodeMemory::commit applies it after the
    // request succeeded, so a failed or cancelled request leaves the episode as it was. An update is reused
    // from request to request: its storage stays allocated.
    struct MemoryUpdate
    {
        uint64_t request_step = 0;     // Executed steps before this request: the step of the request's frame.
        bool assumed          = false; // No history given: the previous answer counts as executed.
        uint64_t window_start = 0;
        std::vector<float> window;                          // Normalized executed rows of the window, [steps, dim].
        std::vector<Segment> segments;                      // Oldest first; empty: the request has no memory block.
        std::vector<AnchorSource> anchors;                  // Distinct anchors in order of first use.
        std::vector<std::array<uint32_t, 2>> event_anchors; // Per segment: its start and end in `anchors`.
        // Filled by the engine before commit: the features of the Request anchor.
        std::vector<std::pair<uint64_t, MemoryFeatures>> new_features;
        // Working storage of EpisodeMemory::begin: the event closes and the frames an anchor may use.
        std::vector<uint64_t> closes;
        std::vector<uint64_t> frames;

        [[nodiscard]] bool present() const { return !segments.empty(); }
        // Age of event k: 0 for the newest.
        [[nodiscard]] uint32_t age(size_t event) const { return static_cast<uint32_t>(segments.size() - 1 - event); }
        // The executed rows of segment k, [end - start + 1, dim].
        [[nodiscard]] std::span<const float> segment_rows(size_t event, uint32_t dim) const;
    };

    class EpisodeMemory
    {
    public:

        EpisodeMemory(EventRule rule, uint32_t action_dim);

        // A new episode: nothing executed.
        void clear();

        // Fills `update` for a request carrying what was executed since the previous request: rows [n, dim]
        // normalized. Empty rows: the previous answer counts as executed. Anchors use the nearest frame the
        // memory kept or the request's own (the earlier one on a tie).
        void begin(std::span<const float> executed_rows, MemoryUpdate& update) const;

        // Applies a request's update. `answer_rows` [horizon, dim]: the answer as executed rows, assumed
        // executed by a next request without history.
        void commit(MemoryUpdate& update, std::span<const float> answer_rows);

        // Keeps the features of the frame at `step`, a request frame read after its request committed (the
        // engine reads one only when a later request may snap to it).
        void keep(uint64_t step, MemoryFeatures&& features);
        // Storage for one frame's features, reused from the frames the memory dropped (empty: none yet).
        [[nodiscard]] MemoryFeatures take_storage();

        [[nodiscard]] const MemoryFeatures* features(uint64_t step) const;
        [[nodiscard]] uint64_t steps() const { return steps_; }
        [[nodiscard]] size_t kept_frames() const { return kept_.size(); }
        [[nodiscard]] const EventRule& rule() const { return rule_; }

    private:

        EventRule rule_;
        uint32_t dim_   = 0;
        uint64_t steps_ = 0;
        std::vector<float> window_;                             // The last min(steps, window) executed rows.
        std::vector<float> pending_;                            // The previous answer as executed rows.
        std::vector<std::pair<uint64_t, MemoryFeatures>> kept_; // Ascending steps.
        std::vector<MemoryFeatures> spare_;                     // Storage of dropped frames.
    };

    // A returned action chunk [rows, action_dim] in robot units as the memory's executed rows: normalized
    // with the action statistics (the stop rule already applied, as the policy executed it). `rows` keeps
    // its storage.
    void executed_rows(std::span<const float> robot_actions, const ActionConfig& config, std::vector<float>& rows);
    std::vector<float> executed_rows(std::span<const float> robot_actions, const ActionConfig& config);

} // namespace simaai::llima::action
