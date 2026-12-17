// The flight memory of a policy whose requests build on each other (action/FlightMemory.hpp), the request
// history check and the replay of recorded flights (action/Fixtures.hpp, action/PolicyCheck.hpp). Expected
// events are derived by hand from the rule.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <cnpy.h>
#include <nlohmann/json.hpp>

#include "ActionModel.hpp"
#include "TestSupport.hpp"
#include "action/ActionConfig.hpp"
#include "action/ActionHost.hpp"
#include "action/Fixtures.hpp"
#include "action/FlightMemory.hpp"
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

    // The engine's part of a request: features for every anchor it must compute, then commit.
    void finish(FlightMemory& memory, MemoryUpdate update, std::vector<float> answer)
    {
        for (const auto& anchor : update.anchors)
        {
            if (anchor.kind != AnchorSource::Kind::Kept)
            {
                update.new_features.emplace_back(anchor.frame, features(static_cast<float>(anchor.frame)));
            }
            else { require(memory.features(anchor.frame) != nullptr, "a kept anchor has features"); }
        }
        if (update.assumed) { update.new_features.emplace_back(update.request_step, features(update.request_step)); }
        memory.commit(std::move(update), std::move(answer));
    }

    void test_assumed_answers()
    {
        FlightMemory memory(rule(), 1);
        auto first = memory.begin({});
        require(first.assumed && first.request_step == 0 && !first.present(), "first request: no memory block");
        finish(memory, std::move(first), std::vector<float>(12, 0.0f));

        // The previous answer counts as executed; step 11 snaps to the request frame at step 12.
        auto second = memory.begin({});
        require(second.request_step == 12 && text(second.segments) == "(0,0)(0,11)" && second.snapped == 0,
                "second request: " + text(second.segments));
        require(second.anchors.size() == 2 && second.anchors[0].kind == AnchorSource::Kind::Kept
                    && second.anchors[0].frame == 0 && second.anchors[1].step == 11 && second.anchors[1].frame == 12
                    && second.anchors[1].kind == AnchorSource::Kind::Request,
                "anchors snap to the request frames");
        require(second.age(0) == 1 && second.age(1) == 0 && second.segment_rows(1, 1).size() == 12, "ages and rows");
        // Building an update changes nothing.
        require(memory.steps() == 0 && memory.begin({}).request_step == 12, "begin is pure");
        finish(memory, std::move(second), std::vector<float>(12, 1.0f));
        require(memory.steps() == 12, "the second request's answer is pending");

        // The jump between the answers (step 12) closes an event.
        auto third = memory.begin({});
        require(third.request_step == 24 && text(third.segments) == "(0,0)(0,12)(12,23)", text(third.segments));

        // clear() starts a new flight.
        memory.clear();
        require(memory.steps() == 0 && memory.kept_frames() == 0 && !memory.begin({}).present(), "new flight");
    }

    void test_history()
    {
        FlightMemory memory(rule(10), 1);
        finish(memory, memory.begin({}), std::vector<float>(12, 0.0f));
        // 15 executed steps, window 10: steps 5..14; every anchor is a history frame.
        auto update = memory.begin(std::vector<float>(15, 0.0f));
        require(!update.assumed && update.request_step == 15 && update.window_start == 5
                    && text(update.segments) == "(5,5)(5,14)" && update.snapped == 0,
                "history: " + text(update.segments));
        require(update.anchors[0].kind == AnchorSource::Kind::History && update.anchors[0].history_index == 5
                    && update.anchors[1].history_index == 14,
                "history anchors index the request's frames");
        finish(memory, std::move(update), {});
        // The window moves to 9..18: step 9 was never kept, the nearest kept frame (5) stands in and is counted.
        auto moved = memory.begin(std::vector<float>(4, 0.0f));
        require(text(moved.segments) == "(9,9)(9,18)" && moved.snapped == 1 && moved.anchors[0].frame == 5,
                "a moved window snaps a dropped frame: " + text(moved.segments));
        finish(memory, std::move(moved), {});
        require(memory.snapped() == 1, "snaps are counted over the flight");
        const FlightMemory pairs(rule(), 2);
        require_throws<std::invalid_argument>([&] { (void) pairs.begin(std::vector<float>(3, 0.0f)); },
                                              "history rows of another width");
    }

    void test_kept_frames_bounded()
    {
        // One request per executed step without history for a long flight: the memory keeps a bounded set.
        FlightMemory memory(rule(), 1);
        for (int request = 0; request < 400; ++request)
        {
            finish(memory, memory.begin({}), std::vector<float> { static_cast<float>(request / 50) });
        }
        require(memory.kept_frames() <= 60, "kept frames: " + std::to_string(memory.kept_frames()));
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

        const cv::Mat frame(4, 4, CV_8UC3, cv::Scalar(1, 2, 3));
        const std::vector<cv::Mat> frames { frame, frame };
        const std::vector<float> actions { 0.5f, 0.5f };
        check_history({ frames, actions }, config);
        check_history({}, config);
        require_throws<std::invalid_argument>([&] { check_history({ frames, std::span(actions).first(1) }, config); },
                                              "a frame without its action");
        const std::vector<float> bad { 0.5f, NAN };
        require_throws<std::invalid_argument>([&] { check_history({ frames, bad }, config); }, "non-finite history");
        const std::vector<cv::Mat> gray { cv::Mat(4, 4, CV_8UC1), frame };
        require_throws<std::invalid_argument>([&] { check_history({ gray, actions }, config); }, "a gray frame");
        config.memory.reset();
        require_throws<std::invalid_argument>([&] { check_history({ frames, actions }, config); },
                                              "a policy without memory took a history");
    }

    void save(const std::filesystem::path& path, const std::vector<float>& values, std::vector<size_t> shape)
    {
        std::filesystem::create_directories(path.parent_path());
        cnpy::npy_save(path.string(), values.data(), shape);
    }

    // Two flights of two steps. Step 1 of each flight carries 3 executed steps (actions 0, 0, 2 in robot units).
    std::filesystem::path write_flights(const std::filesystem::path& root)
    {
        const auto dir = root / "flight_fixtures";
        std::filesystem::remove_all(dir);
        nlohmann::ordered_json flights = nlohmann::ordered_json::array();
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
                std::ofstream(step / "request/instruction.txt") << "fly";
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
                    const std::vector<uint8_t> history(3 * 4 * 4 * 3, 9);
                    std::filesystem::create_directories(step / "request/history");
                    cnpy::npy_save((step / "request/history/frames.npy").string(), history.data(), { 3, 4, 4, 3 });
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
            flights.push_back({ { "id", "flight" + std::to_string(f) }, { "steps", steps } });
        }
        std::ofstream(dir / "fixtures.json") << nlohmann::ordered_json {
            { "envelope",
              { { "precision", "BF16" }, { "gate", true }, { "min_cosine", 0.99 }, { "max_mean_abs", 0.05 } } },
            { "samples", nlohmann::ordered_json::array() },
            { "flights", flights }
        }.dump();
        return dir;
    }

    void test_flights(const std::filesystem::path& root)
    {
        const auto config   = memory_config();
        const auto dir      = write_flights(root);
        const auto fixtures = load_fixtures(dir, config);
        validate_fixtures(fixtures, config, 8);
        require(fixtures.flights.size() == 2 && fixtures.samples.size() == 4 && fixtures.flights[1].steps.front() == 2,
                "flights and their steps in order");
        require(!fixtures.samples[0].history_frames && fixtures.samples[1].history_frames
                    && fixtures.samples[1].history_frames->shape[0] == 3,
                "history frames of a step");
        require(fixtures.samples[0].expected_segments.empty() && fixtures.samples[1].expected_segments.size() == 4,
                "an empty set of segments reads back empty");

        // The replay: per pass every flight from a new flight, every step once in order with its history.
        std::vector<std::string> calls;
        const auto run = [&](const ActionRequest& request) {
            std::string call = request.model_coordinates ? "n" : "r";
            call += std::to_string(request.history.images.size());
            if (!request.history.actions.empty()) { call += ":" + std::to_string(request.history.actions[2]); }
            calls.push_back(call);
            return request.model_coordinates ? std::vector<float> { 1.0f, 1.0f } : std::vector<float> { 2.0f, 2.0f };
        };
        int flights        = 0;
        const auto results = replay_flights(fixtures, config, run, [&] {
            ++flights;
            calls.push_back("|");
        });
        std::string order;
        for (const auto& call : calls) { order += call + " "; }
        require(flights == 4 && order == "| r0 r3:2.000000 | r0 r3:2.000000 | n0 n3:1.000000 | n0 n3:1.000000 ",
                "replay order: " + order);
        require(results.size() == 4 && results[3].name == "s03" && results[3].robot.mean_abs == 0.0
                    && results[3].model.cosine > 0.9999,
                "one result per step");

        require(event_agreement(fixtures, fixtures.flights[0], config) == 1.0, "the rule agrees with the recording");
        auto changed                         = fixtures;
        changed.samples[1].expected_segments = { 0, 0, 0, 1 };
        require(event_agreement(changed, changed.flights[0], config) == 0.5, "a different event is reported");

        PolicyReport report { *fixtures.envelope, results, {}, { 4, 300, 310, 290, 320 } };
        report.verdict   = judge(report.results, report.envelope);
        report.flights   = { { "flight0", 0, 2, 1.0 }, { "flight1", 2, 2, 0.5 } };
        const auto table = format_report(report);
        require(table.find("2 flights, every step in order with its recorded history\n") != std::string::npos
                    && table.find("flight1        2   1.00000      0.00000         s02   0.500\n") != std::string::npos
                    && table.find("PASS\n") != std::string::npos,
                "flight report: " + table);

        // Flights need a policy with memory; old layouts stay independent requests.
        auto plain = config;
        plain.memory.reset();
        require_throws<std::runtime_error>([&] { validate_fixtures(fixtures, plain, 8); },
                                           "flights for a policy without memory");
    }

    void test_stop_agreement()
    {
        const std::vector<float> actions { 1, 0.9f, 1, 0.1f, 0, 0.8f };
        const std::vector<uint8_t> stops { 1, 0, 0 };
        require(std::abs(stop_agreement(actions, stops, 2, 1, 0.7f) - 2.0 / 3.0) < 1e-12, "stop agreement");
        require_throws<std::invalid_argument>([&] { (void) stop_agreement(actions, stops, 3, 1, 0.7f); },
                                              "stops of another length");
    }

} // namespace

int main()
{
    try
    {
        const auto root = std::filesystem::temp_directory_path() / "sima_lmm_flight_memory_test";
        std::filesystem::create_directories(root);
        test_detect_segments();
        test_nearest_frame();
        test_assumed_answers();
        test_history();
        test_kept_frames_bounded();
        test_executed_rows_and_history_check();
        test_flights(root);
        test_stop_agreement();
        std::filesystem::remove_all(root);
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "flight memory tests passed\n";
    return 0;
}
