// The episode memory of a policy whose requests build on each other (action/EpisodeMemory.hpp), the request
// history check, the replay of recorded episodes and the decision checks of `llima run` (action/Fixtures.hpp,
// action/PolicyCheck.hpp). Expected events are derived by hand from the rule. With --package <dir> it also
// replays the recorded episodes of a compiled policy with memory (its fixtures/) through the decision checks.
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <cnpy.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "ActionModel.hpp"
#include "FileProvider.hpp"
#include "TestSupport.hpp"
#include "action/ActionConfig.hpp"
#include "action/ActionHost.hpp"
#include "action/EpisodeMemory.hpp"
#include "action/Fixtures.hpp"
#include "action/PolicyCheck.hpp"

using namespace simaai::llima;
using namespace simaai::llima::action;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

namespace
{
    EventRule rule(uint32_t window = 240, uint32_t max_events = 12, bool live_tail = true)
    {
        return { window, 0.25f, 40, 4, live_tail, max_events, 6 };
    }

    std::vector<Segment> segments_of(const std::vector<float>& rows, const EventRule& r, uint64_t first = 0)
    {
        return detect_segments(rows, 1, first, r);
    }

    std::string text(const std::vector<Segment>& segments)
    {
        std::string out;
        for (const auto& s : segments) { out += "(" + std::to_string(s.start) + "," + std::to_string(s.end) + ")"; }
        return out;
    }

    void test_detect_segments()
    {
        // No change: the first step and the live tail.
        require(text(segments_of(std::vector<float>(10, 0.0f), rule())) == "(0,0)(0,9)", "constant rows");
        require(text(segments_of(std::vector<float>(10, 0.0f), rule(240, 12, false))) == "(0,0)", "no live tail");
        require(segments_of({}, rule()).empty(), "nothing executed: no events");
        // A change of 1 at step 5 (5 steps after the first close) closes an event there.
        std::vector<float> jump(10, 0.0f);
        std::fill(jump.begin() + 5, jump.end(), 1.0f);
        require(text(segments_of(jump, rule())) == "(0,0)(0,5)(5,9)",
                "change closes: " + text(segments_of(jump, rule())));
        // A change 2 steps after a close is inside the gap and is not seen again (the next pairs are equal).
        std::vector<float> early { 0, 0, 1, 1, 1, 1, 1, 1 };
        require(text(segments_of(early, rule())) == "(0,0)(0,7)", "min gap");
        // Exactly the threshold does not close; above it does.
        std::vector<float> edge { 0, 0, 0, 0, 0.25f, 0.25f, 0.25f, 0.25f, 0.5625f, 0.5625f };
        require(text(segments_of(edge, rule())) == "(0,0)(0,8)(8,9)", "threshold: " + text(segments_of(edge, rule())));
        // A segment of 40 steps closes; the oldest whole segments are dropped first.
        const std::vector<float> still(90, 0.0f);
        require(text(segments_of(still, rule())) == "(0,0)(0,40)(40,80)(80,89)", "max segment");
        require(text(segments_of(still, rule(240, 3))) == "(0,40)(40,80)(80,89)", "eviction keeps whole segments");
        // A close on the last step needs no tail.
        std::vector<float> last(10, 0.0f);
        last[9] = 1.0f;
        require(text(segments_of(last, rule())) == "(0,0)(0,9)", "close on the last step");
        // Steps are absolute.
        require(text(segments_of(std::vector<float>(5, 0.0f), rule(), 100)) == "(100,100)(100,104)", "offset");
        // Euclidean over the action values.
        const std::vector<float> plane { 0, 0, 0, 0, 0, 0, 0, 0, 0.2f, 0.2f };
        require(text(detect_segments(plane, 2, 0, rule())) == "(0,0)(0,4)", "norm of a 2-value change");
        require_throws<std::invalid_argument>([] { (void) detect_segments(std::vector<float>(3), 2, 0, rule()); },
                                              "rows of the wrong width were accepted");
    }

    void test_nearest_frame()
    {
        const std::vector<uint64_t> frames { 0, 12, 24 };
        require(nearest_frame(5, frames) == 0 && nearest_frame(6, frames) == 0 && nearest_frame(7, frames) == 12
                    && nearest_frame(12, frames) == 12 && nearest_frame(30, frames) == 24,
                "nearest, the earlier on a tie");
        require_throws<std::invalid_argument>([] { (void) nearest_frame(1, {}); }, "no frames");
    }

    MemoryFeatures features(float value)
    {
        return MemoryFeatures(4, Eigen::bfloat16 { value });
    }

    MemoryUpdate begin(const EpisodeMemory& memory, std::span<const float> rows)
    {
        MemoryUpdate update;
        memory.begin(rows, update);
        return update;
    }

    // The engine's part of an episode: the previous request's frame is still on the device until the next
    // request's vision runs; a request reads it when its memory does not keep it yet, and computes the
    // features of every anchor that is not kept before it commits.
    struct Requests
    {
        EpisodeMemory& memory;
        std::optional<uint64_t> device_frame;

        MemoryUpdate begin(std::span<const float> rows)
        {
            if (device_frame && !memory.features(*device_frame))
            {
                memory.keep(*device_frame, features(static_cast<float>(*device_frame)));
            }
            device_frame.reset();
            return ::begin(memory, rows);
        }

        void finish(MemoryUpdate update, std::span<const float> answer)
        {
            for (const auto& anchor : update.anchors)
            {
                if (anchor.kind != AnchorSource::Kind::Kept)
                {
                    update.new_features.emplace_back(anchor.frame, features(static_cast<float>(anchor.frame)));
                }
                else { require(memory.features(anchor.frame) != nullptr, "a kept anchor has features"); }
            }
            memory.commit(update, answer);
            device_frame = update.request_step;
        }
    };

    void test_assumed_answers()
    {
        EpisodeMemory memory(rule(), 1);
        Requests requests { memory };
        auto first = requests.begin({});
        require(first.assumed && first.request_step == 0 && !first.present(), "first request: no memory block");
        requests.finish(std::move(first), std::vector<float>(12, 0.0f));
        require(memory.kept_frames() == 0, "a first request keeps nothing");

        // The previous answer counts as executed; step 11 snaps to the request frame at step 12.
        auto second = requests.begin({});
        require(second.request_step == 12 && text(second.segments) == "(0,0)(0,11)",
                "second request: " + text(second.segments));
        require(second.anchors.size() == 2 && second.anchors[0].kind == AnchorSource::Kind::Kept
                    && second.anchors[0].frame == 0 && second.anchors[1].step == 11 && second.anchors[1].frame == 12
                    && second.anchors[1].kind == AnchorSource::Kind::Request,
                "anchors snap to the request frames");
        require(second.age(0) == 1 && second.age(1) == 0 && second.segment_rows(1, 1).size() == 12, "ages and rows");
        // Building an update changes nothing.
        require(memory.steps() == 0 && begin(memory, {}).request_step == 12, "begin is pure");
        requests.finish(std::move(second), std::vector<float>(12, 1.0f));
        require(memory.steps() == 12, "the second request's answer is pending");

        // The jump between the answers (step 12) closes an event.
        auto third = requests.begin({});
        require(third.request_step == 24 && text(third.segments) == "(0,0)(0,12)(12,23)", text(third.segments));

        // clear() starts a new episode.
        memory.clear();
        require(memory.steps() == 0 && memory.kept_frames() == 0 && !begin(memory, {}).present(), "new episode");
    }

    void test_executed_rows_without_frames()
    {
        // A first request after executed steps: the only frame is its own, every anchor snaps to it.
        EpisodeMemory memory(rule(), 1);
        Requests requests { memory };
        std::vector<float> executed(10, 0.0f);
        std::fill(executed.begin() + 5, executed.end(), 1.0f);
        auto first = requests.begin(executed);
        require(!first.assumed && first.request_step == 10 && text(first.segments) == "(0,0)(0,5)(5,9)",
                "executed rows: " + text(first.segments));
        for (const auto& anchor : first.anchors)
        {
            require(anchor.kind == AnchorSource::Kind::Request && anchor.frame == 10, "anchors snap to the request");
        }
        requests.finish(std::move(first), std::vector<float>(12, 1.0f));
        // Four of the twelve waypoints executed: rows from the history, the frames from the two requests.
        auto second = requests.begin(std::vector<float>(4, 1.0f));
        require(second.request_step == 14 && text(second.segments) == "(0,0)(0,5)(5,13)",
                "re-planned: " + text(second.segments));
        require(second.anchors[0].kind == AnchorSource::Kind::Kept && second.anchors[0].frame == 10
                    && second.anchors.back().kind == AnchorSource::Kind::Request && second.anchors.back().frame == 14,
                "kept and request frames");
        // A failed request commits nothing: the next one sees the same episode.
        const auto failed = requests.begin(std::vector<float>(4, 1.0f));
        auto retried      = requests.begin(std::vector<float>(4, 1.0f));
        require(memory.steps() == 10 && text(failed.segments) == text(retried.segments)
                    && failed.request_step == retried.request_step,
                "a failed request leaves the episode unchanged");
        requests.finish(std::move(retried), std::vector<float>(12, 1.0f));
        require(memory.steps() == 14, "the retried request commits");
    }

    void test_no_allocation_in_steady_state()
    {
        // The storage of an update, the window and the frames is reused: after a warm-up, requests change
        // no capacity.
        EpisodeMemory memory(rule(), 1);
        Requests requests { memory };
        MemoryUpdate update;
        const std::vector<float> answer(12, 0.5f);
        // The window alternates between the update's storage and the memory's: compare every other request.
        std::array<std::vector<size_t>, 2> capacities;
        for (int request = 0; request < 120; ++request)
        {
            if (requests.device_frame && !memory.features(*requests.device_frame))
            {
                auto storage = memory.take_storage();
                storage.assign(4, Eigen::bfloat16 { 1.0f });
                memory.keep(*requests.device_frame, std::move(storage));
            }
            memory.begin({}, update);
            for (const auto& anchor : update.anchors)
            {
                if (anchor.kind == AnchorSource::Kind::Request)
                {
                    auto storage = memory.take_storage();
                    storage.assign(4, Eigen::bfloat16 { 2.0f });
                    update.new_features.emplace_back(anchor.frame, std::move(storage));
                }
            }
            memory.commit(update, answer);
            requests.device_frame = update.request_step;
            const std::vector<size_t> now { update.window.capacity(),  update.segments.capacity(),
                                            update.anchors.capacity(), update.closes.capacity(),
                                            update.frames.capacity(),  update.new_features.capacity() };
            if (request == 100 || request == 101) { capacities[request % 2] = now; }
            if (request > 101) { require(now == capacities[request % 2], "an update's storage is reused"); }
        }
    }

    void test_history()
    {
        EpisodeMemory memory(rule(10), 1);
        Requests requests { memory };
        requests.finish(requests.begin({}), std::vector<float>(12, 0.0f));
        // 15 executed steps, window 10: steps 5..14; the anchors use the frames of the two requests (0, 15).
        auto update = requests.begin(std::vector<float>(15, 0.0f));
        require(!update.assumed && update.request_step == 15 && update.window_start == 5
                    && text(update.segments) == "(5,5)(5,14)",
                "history: " + text(update.segments));
        require(update.anchors[0].kind == AnchorSource::Kind::Kept && update.anchors[0].frame == 0
                    && update.anchors[1].kind == AnchorSource::Kind::Request && update.anchors[1].frame == 15,
                "history anchors use the nearest request frames");
        requests.finish(std::move(update), {});
        const EpisodeMemory pairs(rule(), 2);
        require_throws<std::invalid_argument>([&] { (void) begin(pairs, std::vector<float>(3, 0.0f)); },
                                              "history rows of another width");
    }

    void test_anchors_against_every_request_frame()
    {
        // The rule cuts a request's events afresh from its window's start, so when the window moves an
        // event's end can move back to an older request frame. The memory keeps fewer frames than every request
        // frame of the episode but must anchor exactly as if it kept them all.
        uint32_t state  = 7;
        const auto next = [&](uint32_t bound) {
            state = state * 1664525u + 1013904223u;
            return (state >> 8) % bound;
        };
        for (int episode = 0; episode < 60; ++episode)
        {
            const EventRule r { 8 + next(40), 0.25f, 3 + next(9), 1 + next(4), next(2) == 1, 1 + next(6), 1 };
            EpisodeMemory memory(r, 1);
            Requests requests { memory };
            std::vector<float> rows;
            std::vector<uint64_t> frames;
            float level = 0.0f;
            for (int request = 0; request < 30; ++request)
            {
                std::vector<float> executed(request == 0 ? next(3) : 1 + next(12));
                for (auto& value : executed)
                {
                    if (next(7) == 0) { level = static_cast<float>(next(5)) * 0.4f - 0.8f; }
                    value = level;
                }
                rows.insert(rows.end(), executed.begin(), executed.end());
                frames.push_back(rows.size());
                const auto update  = requests.begin(executed);
                const size_t first = rows.size() - std::min<size_t>(rows.size(), r.window);
                const auto want    = detect_segments(std::span(rows).subspan(first), 1, first, r);
                require(update.segments == want, "the events of the window");
                for (size_t k = 0; k < want.size(); ++k)
                {
                    const auto& [start, end] = update.event_anchors[k];
                    require(update.anchors[start].frame == nearest_frame(want[k].start, frames)
                                && update.anchors[end].frame == nearest_frame(want[k].end, frames),
                            fmt::format("episode {} request {} event {}: frames {},{} against {},{}", episode, request,
                                        k, update.anchors[start].frame, update.anchors[end].frame,
                                        nearest_frame(want[k].start, frames), nearest_frame(want[k].end, frames)));
                }
                requests.finish(update, std::vector<float>(4, level));
            }
        }
    }

    void test_kept_frames_bounded()
    {
        // One request per executed step without history for a long episode: the memory keeps at most the
        // frames of the window, the one before it and the request's own.
        EpisodeMemory memory(rule(), 1);
        Requests requests { memory };
        for (int request = 0; request < 400; ++request)
        {
            requests.finish(requests.begin({}), std::vector<float> { static_cast<float>(request / 50) });
        }
        require(memory.kept_frames() <= 240 + 2, "kept frames: " + std::to_string(memory.kept_frames()));
    }

    ActionConfig memory_config()
    {
        ActionConfig config;
        config.action_dim                = 1;
        config.state_dim                 = 1;
        config.horizon                   = 2;
        config.output_horizon            = 2;
        config.action_lanes              = 1;
        config.instruction.max_tokens    = 4;
        config.action_normalization.mode = NormalizationMode::MinMax;
        config.action_normalization.low  = { 0.0f };
        config.action_normalization.high = { 2.0f };
        config.memory                    = rule();
        CameraSpec camera;
        camera.key = "front";
        config.cameras.push_back(camera);
        return config;
    }

    void test_executed_rows_and_history_check()
    {
        auto config     = memory_config();
        const auto rows = executed_rows(std::vector<float> { 1.0f, 2.0f }, config);
        require(rows.size() == 2 && rows[0] == 0.0f && rows[1] == 1.0f, "executed rows are normalized");

        const std::vector<float> actions { 0.5f, 0.5f };
        check_history(actions, config);
        check_history({}, config);
        const std::vector<float> bad { 0.5f, NAN };
        require_throws<std::invalid_argument>([&] { check_history(bad, config); }, "non-finite history");
        config.action_dim = 2;
        require_throws<std::invalid_argument>([&] { check_history(std::span(actions).first(1), config); },
                                              "a partial action row");
        config.action_dim = 1;
        config.memory.reset();
        require_throws<std::invalid_argument>([&] { check_history(actions, config); },
                                              "a policy without memory took a history");
        check_history({}, config);
    }

    void save(const std::filesystem::path& path, const std::vector<float>& values, std::vector<size_t> shape)
    {
        std::filesystem::create_directories(path.parent_path());
        cnpy::npy_save(path.string(), values.data(), shape);
    }

    // A fake engine's result: the actions and the mixture component its flow started from.
    ActionResult answer(std::vector<float> actions, std::optional<uint32_t> source_component)
    {
        ActionResult result;
        result.actions          = std::move(actions);
        result.source_component = source_component;
        return result;
    }

    // Two episodes of two steps. Step 1 of each episode carries 3 executed steps (actions 0, 0, 2 in robot units).
    std::filesystem::path write_episodes(const std::filesystem::path& root)
    {
        const auto dir = root / "episode_fixtures";
        std::filesystem::remove_all(dir);
        nlohmann::ordered_json episodes = nlohmann::ordered_json::array();
        for (int f = 0; f < 2; ++f)
        {
            nlohmann::ordered_json steps = nlohmann::ordered_json::array();
            for (int k = 0; k < 2; ++k)
            {
                const std::string id = "s0" + std::to_string(f * 2 + k);
                steps.push_back(id);
                const auto step = dir / id;
                const std::vector<uint8_t> image(4 * 4 * 3, 7);
                std::filesystem::create_directories(step / "request");
                cnpy::npy_save((step / "request/front.npy").string(), image.data(), { 4, 4, 3 });
                save(step / "request/state.npy", { 0.0f }, { 1 });
                std::ofstream(step / "request/instruction.txt") << "go";
                const std::vector<int32_t> tokens { 1, 2 };
                std::filesystem::create_directories(step / "model");
                cnpy::npy_save((step / "model/tokens.npy").string(), tokens.data(), { 2 });
                save(step / "model/state_norm.npy", { 0.0f }, { 1 });
                save(step / "noise.npy", { 0.1f, 0.2f }, { 2, 1 });
                save(step / "expected/actions.npy", { 2.0f, 2.0f }, { 2, 1 });
                save(step / "expected/actions_norm.npy", { 1.0f, 1.0f }, { 2, 1 });
                std::vector<int64_t> segments;
                if (k == 1)
                {
                    save(step / "request/history/actions.npy", { 0.0f, 0.0f, 2.0f }, { 3, 1 });
                    // Normalized -1, -1, 1: no close within the gap; the tail at step 2.
                    segments = { 0, 0, 0, 2 };
                }
                std::filesystem::create_directories(step / "expected");
                // An empty [0, 2] array writes no values, but npy_save must not get a null pointer.
                const int64_t no_segment = 0;
                cnpy::npy_save((step / "expected/segments.npy").string(),
                               segments.empty() ? &no_segment : segments.data(), { segments.size() / 2, 2 });
            }
            episodes.push_back({ { "id", "episode" + std::to_string(f) }, { "steps", steps } });
        }
        std::ofstream(dir / "fixtures.json") << nlohmann::ordered_json {
            { "envelope",
              { { "precision", "BF16" }, { "gate", true }, { "min_cosine", 0.99 }, { "max_mean_abs", 0.05 } } },
            { "samples", nlohmann::ordered_json::array() },
            { "episodes", episodes }
        }.dump();
        return dir;
    }

    void test_episodes(const std::filesystem::path& root)
    {
        const auto config   = memory_config();
        const auto dir      = write_episodes(root);
        const auto fixtures = load_fixtures(dir, config);
        validate_fixtures(fixtures, config, 8);
        require(fixtures.episodes.size() == 2 && fixtures.samples.size() == 4
                    && fixtures.episodes[1].steps.front() == 2,
                "episodes and their steps in order");
        require(fixtures.samples[0].history_actions.empty() && fixtures.samples[1].history_actions.size() == 3,
                "history actions of a step");
        require(fixtures.samples[0].expected_segments.empty() && fixtures.samples[1].expected_segments.size() == 4,
                "an empty set of segments reads back empty");

        // The replay: per pass every episode from a new episode, every step once in order with its history.
        std::vector<std::string> calls;
        const auto run = [&](const ActionRequest& request) {
            std::string call = request.model_coordinates ? "n" : "r";
            call += std::to_string(request.history.size());
            if (!request.history.empty()) { call += ":" + std::to_string(request.history[2]); }
            calls.push_back(call);
            return answer(request.model_coordinates ? std::vector<float> { 1.0f, 1.0f } :
                                                      std::vector<float> { 2.0f, 2.0f },
                          std::nullopt);
        };
        int episodes       = 0;
        const auto results = replay_episodes(fixtures, config, run, [&] {
            ++episodes;
            calls.push_back("|");
        });
        std::string order;
        for (const auto& call : calls) { order += call + " "; }
        require(episodes == 4 && order == "| r0 r3:2.000000 | r0 r3:2.000000 | n0 n3:1.000000 | n0 n3:1.000000 ",
                "replay order: " + order);
        require(results.size() == 4 && results[3].name == "s03" && results[3].robot.mean_abs == 0.0
                    && results[3].model.cosine > 0.9999,
                "one result per step");

        require(event_agreement(fixtures, fixtures.episodes[0], config) == 1.0, "the rule agrees with the recording");
        auto changed                         = fixtures;
        changed.samples[1].expected_segments = { 0, 0, 0, 1 };
        require(event_agreement(changed, changed.episodes[0], config) == 0.5, "a different event is reported");

        PolicyReport report { *fixtures.envelope, results, {}, { 4, 300, 310, 290, 320 } };
        report.verdict   = judge(report.results, report.envelope);
        report.episodes  = { { "episode0", 0, 2, 1.0 }, { "episode1", 2, 2, 0.5 } };
        const auto table = format_report(report);
        require(table.find("2 episodes, every step in order with its recorded history\n") != std::string::npos
                    && table.find("episode1       2   1.00000      0.00000         s02   0.500\n") != std::string::npos
                    && table.find("PASS\n") != std::string::npos,
                "episode report: " + table);

        // Episodes need a policy with memory; old layouts stay independent requests.
        auto plain = config;
        plain.memory.reset();
        require_throws<std::runtime_error>([&] { validate_fixtures(fixtures, plain, 8); },
                                           "episodes for a policy without memory");
    }

    void test_stop_agreement()
    {
        const std::vector<float> actions { 1, 0.9f, 1, 0.1f, 0, 0.8f };
        const std::vector<uint8_t> stops { 1, 0, 0 };
        require(std::abs(stop_agreement(actions, stops, 2, 1, 0.7f) - 2.0 / 3.0) < 1e-12, "stop agreement");
        // 0.8 is within the tie band of 0.7: it agrees with "no stop" too.
        require(stop_agreement(actions, stops, 2, 1, 0.7f, 0.15f) == 1.0, "a tie agrees either way");
        require_throws<std::invalid_argument>([&] { (void) stop_agreement(actions, stops, 3, 1, 0.7f); },
                                              "stops of another length");
    }

    // write_episodes with decisions: every step stops at both waypoints and starts from template 1, but s03
    // anchors its expected values at request frames (1.4 at the second waypoint: no stop there; template 2).
    std::filesystem::path write_decisions(const std::filesystem::path& root, bool stop_gate)
    {
        const auto dir            = write_episodes(root);
        const auto save_decisions = [](const std::filesystem::path& expected, std::vector<uint8_t> stop,
                                       int32_t chosen) {
            std::filesystem::create_directories(expected);
            cnpy::npy_save((expected / "stop.npy").string(), stop.data(), { stop.size() });
            cnpy::npy_save((expected / "template.npy").string(), &chosen, { 1 });
        };
        for (const auto* id : { "s00", "s01", "s02", "s03" }) { save_decisions(dir / id / "expected", { 1, 1 }, 1); }
        save(dir / "s03/expected_request_frames/actions.npy", { 2.0f, 1.4f }, { 2, 1 });
        save(dir / "s03/expected_request_frames/actions_norm.npy", { 1.0f, 0.4f }, { 2, 1 });
        save_decisions(dir / "s03/expected_request_frames", { 1, 0 }, 2);
        auto index                     = nlohmann::ordered_json::parse(std::ifstream(dir / "fixtures.json"));
        index["envelope"]["decisions"] = {
            { "template", { { "min_agreement", 1.0 }, { "gate", false } } },
            { "stop",
              { { "tie_band", 0.1 },
                { "min_agreement", 1.0 },
                { "gate", stop_gate },
                { "lane", 0 },
                { "threshold", 1.5 } } },
            { "endpoint", { { "max_error", 0.5 }, { "gate", false }, { "lanes", { 0 } } } },
        };
        index["samples"] = {
            { { "id", "s01" }, { "template_margin", 0.3 } },
            { { "id", "s03" }, { "template_margin", 0.9 }, { "template_margin_request_frames", 0.2 } }
        };
        std::ofstream(dir / "fixtures.json") << index.dump();
        return dir;
    }

    void test_decisions(const std::filesystem::path& root)
    {
        const auto config   = memory_config();
        const auto fixtures = load_fixtures(write_decisions(root, true), config);
        validate_fixtures(fixtures, config, 8);
        const auto& checks = fixtures.envelope->decisions;
        require(checks.template_choice && !checks.template_choice->gate && checks.stop && checks.stop->gate
                    && checks.stop->lane == 0 && checks.stop->threshold == 1.5f && checks.stop->tie_band == 0.1f
                    && checks.endpoint && checks.endpoint->max_error == 0.5
                    && checks.endpoint->lanes == std::vector<uint32_t> { 0 },
                "the envelope's decisions");
        const auto& samples = fixtures.samples;
        require(!samples[0].template_margin && samples[1].template_margin == 0.3 && samples[1].expected_template == 1
                    && samples[1].expected_stop == std::vector<uint8_t> { 1, 1 },
                "recorded decisions and margins");
        require(samples[3].expected_template == 2 && samples[3].template_margin == 0.2
                    && samples[3].expected_stop == std::vector<uint8_t> { 1, 0 },
                "request-frame decisions take the request-frame margin");

        // Robot answers per step: s01 ends 0.6 away, s02 ends at 1.55 (still a stop), 0.45
        // away; s03 stops at the second waypoint (0.35 away) and starts from template 1 where the reference took 2.
        const std::vector<std::vector<float>> robot { { 2.0f, 2.0f },
                                                      { 2.0f, 2.6f },
                                                      { 2.0f, 1.55f },
                                                      { 2.0f, 1.75f } };
        size_t call    = 0;
        const auto run = [&](const ActionRequest& request) {
            const auto step = call++ % samples.size();
            return request.model_coordinates ? answer(samples[step].expected_norm, 1u) : answer(robot[step], 1u);
        };
        const auto results = replay_episodes(fixtures, config, run, [] {});
        const auto& s03    = results[3].decisions;
        require(results[2].decisions.stop == true && results[3].decisions.stop == false && s03.chosen_template == 1
                    && s03.expected_template == 2 && s03.template_margin == 0.2
                    && std::abs(*results[1].decisions.endpoint - 0.6) < 1e-6,
                "decisions per step");
        require_throws<std::invalid_argument>(
            [&] { (void) judge_decisions(answer(robot[0], std::nullopt), samples[0], checks, 1); },
            "a template check without a chosen template");

        PolicyReport report { *fixtures.envelope, results, {}, { 4, 300, 310, 290, 320 } };
        report.verdict      = judge(report.results, report.envelope);
        report.episodes     = { { "episode0", 0, 2, 1.0 }, { "episode1", 2, 2, 1.0 } };
        const auto& summary = report.verdict.decisions;
        require(summary.stop_agree == 3 && summary.stop_requests == 4 && summary.template_agree == 3
                    && summary.endpoint_within == 3 && summary.endpoint_worst == "s01"
                    && std::abs(summary.endpoint_mean - 0.35) < 1e-6 && report.verdict.within
                    && !report.verdict.decisions_within && check_status(report) == CheckFailed,
                "a gated stop check fails the run");
        const auto table = format_report(report);
        for (const auto* line :
             { "episode    steps    cosine   mean error  worst step  events   stop  template  end point\n",
               "episode1       2   1.00000      0.00000         s02   1.000    1/2       1/2      0.450\n",
               "Decisions of the robot-unit answers against the floating-point policy (the reference)\n",
               "stop       3 of 4 requests stop where the reference does (lane 0 above 1.5, ties within 0.1 agree); "
               "bar "
               "4 of 4\n",
               "template   3 of 4 requests start from the reference's template; report only\n",
               "           s03: template 1, the reference's 2 (recorded margin at the request frames 0.200)\n",
               "end point  3 of 4 requests end within 0.5 robot units of the reference (mean 0.350, max 0.600 at s01); "
               "report only\n",
               "FAIL: 3 of 4 requests stop where the reference does, the bar is 4\n" })
        {
            require(table.find(line) != std::string::npos, fmt::format("report line \"{}\" in:\n{}", line, table));
        }
        require(table.find("PASS") == std::string::npos && table.find("Raise the precision") == std::string::npos,
                "a decision failure is not an accuracy failure: " + table);

        // The same answers with a report-only stop check pass.
        const auto ungated = load_fixtures(write_decisions(root, false), config);
        report.envelope    = *ungated.envelope;
        report.verdict     = judge(report.results, report.envelope);
        require(check_status(report) == CheckPassed && format_report(report).ends_with("PASS\n"),
                "report-only decisions do not gate");

        // A checked decision must be recorded.
        auto unrecorded = fixtures;
        unrecorded.samples[2].expected_stop.clear();
        require_throws<std::runtime_error>([&] { validate_fixtures(unrecorded, config, 8); },
                                           "a stop check without recorded stops");
    }

    // A compiled policy with memory and recorded episodes: answering with the recorded values agrees on every
    // decision; one changed template is reported with its step.
    void test_package_decisions(const std::filesystem::path& package)
    {
        DiskFileProvider files(package);
        const auto config   = load_action_config(files);
        const auto fixtures = load_fixtures(package / "fixtures", config);
        validate_fixtures(fixtures, config, std::numeric_limits<size_t>::max());
        const auto& checks = fixtures.envelope->decisions;
        require(!fixtures.episodes.empty() && checks.template_choice && checks.stop && checks.endpoint,
                "the package's fixtures check the template, the stop and the end point");
        require(config.stop && checks.stop->lane == config.stop->lane
                    && checks.stop->threshold == config.stop->threshold,
                "the stop check uses the policy's stop rule");
        const auto& samples = fixtures.samples;
        for (const int changed : { -1, 1 })
        {
            size_t call    = 0;
            const auto run = [&](const ActionRequest& request) {
                const auto step = call++ % samples.size();
                if (request.model_coordinates) { return answer(samples[step].expected_norm, std::nullopt); }
                const int32_t chosen = *samples[step].expected_template + (static_cast<int>(step) == changed);
                return answer(samples[step].expected, static_cast<uint32_t>(chosen));
            };
            const auto results = replay_episodes(fixtures, config, run, [] {});
            const auto summary = summarize_decisions(results, checks);
            const size_t n     = samples.size();
            require(summary.stop_agree == n && summary.stop_requests == n && summary.endpoint_within == n
                        && summary.endpoint_max == 0.0 && summary.template_requests == n
                        && summary.template_agree == n - (changed >= 0),
                    fmt::format("decisions of the recorded answers (changed step {})", changed));
            if (changed < 0) { continue; }
            PolicyReport report { *fixtures.envelope, results, {}, { n, 60, 61, 59, 62 } };
            report.verdict = judge(report.results, report.envelope);
            for (const auto& episode : fixtures.episodes)
            {
                report.episodes.push_back({ episode.name, episode.steps.front(), episode.steps.size(), 1.0 });
            }
            const auto table = format_report(report);
            const auto line  = fmt::format("           {}: template {}, the reference's {}\n", samples[changed].name,
                                           *samples[changed].expected_template + 1, *samples[changed].expected_template);
            require(table.find(fmt::format(
                        "template   {} of {} requests start from the reference's template; report only\n", n - 1, n))
                            != std::string::npos
                        && table.find(line) != std::string::npos && check_status(report) == CheckPassed,
                    "the package's decision report:\n" + table);
            std::cout << table;
        }
    }

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc == 3 && std::string(argv[1]) == "--package")
        {
            test_package_decisions(argv[2]);
            std::cout << "package decision tests passed\n";
            return 0;
        }
        const auto root = std::filesystem::temp_directory_path() / "sima_lmm_episode_memory_test";
        std::filesystem::create_directories(root);
        test_detect_segments();
        test_nearest_frame();
        test_assumed_answers();
        test_history();
        test_executed_rows_without_frames();
        test_no_allocation_in_steady_state();
        test_anchors_against_every_request_frame();
        test_kept_frames_bounded();
        test_executed_rows_and_history_check();
        test_episodes(root);
        test_stop_agreement();
        test_decisions(root);
        std::filesystem::remove_all(root);
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "episode memory tests passed\n";
    return 0;
}
