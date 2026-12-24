#pragma once

// How a compiled action model's actions compare with its recorded requests (action/Fixtures.hpp): the
// per-request comparison, the mean over the requests against the package's bar, the latency summary and
// the report `llima run` prints for an action model. It needs no accelerator; frontends/ActionCheck runs
// the requests.
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ActionModel.hpp"
#include "action/Fixtures.hpp"

namespace simaai::llima::action
{

    // Cosine similarity (two zero chunks: 1, one: 0), mean and maximum absolute error over all actions.
    struct Fidelity
    {
        double cosine   = 0.0;
        double mean_abs = 0.0;
        double max_abs  = 0.0;
        size_t max_at   = 0; // Index of the largest error.
    };

    // Throws std::invalid_argument when the two differ in length.
    Fidelity compare(std::span<const float> actual, std::span<const float> expected);

    // One recorded request: the actions of its robot-unit request (instruction text, state and actions in
    // the robot's units) and of its model-coordinate request (tokens, normalized state and actions).
    struct FixtureResult
    {
        std::string name;
        Fidelity robot;
        Fidelity model;
    };

    // Means over the requests; `cosine` and `mean_abs` are those of the envelope's space.
    struct PolicyVerdict
    {
        double robot_cosine   = 0.0;
        double robot_mean_abs = 0.0;
        double model_cosine   = 0.0;
        double model_mean_abs = 0.0;
        double cosine         = 0.0;
        double mean_abs       = 0.0;
        bool within           = false; // The means meet the envelope's bar.
    };

    PolicyVerdict judge(std::span<const FixtureResult> results, const FixtureEnvelope& envelope);

    // Request times in milliseconds.
    struct Latency
    {
        size_t runs = 0;
        double p50  = 0.0;
        double p90  = 0.0;
        double min  = 0.0;
        double max  = 0.0;
    };

    Latency summarize_latency(std::vector<double> milliseconds);

    // Views of a sample's frames, without copying; an empty Mat for an absent camera.
    std::vector<cv::Mat> fixture_images(const FixtureSample& sample);

    // The sample's request with `images`: in robot units (instruction text, state) or in model coordinates
    // (tokens, normalized state). It refers to the sample and `images`, which must outlive it.
    ActionRequest fixture_request(const FixtureSample& sample, std::span<const cv::Mat> images, bool model_coordinates);

    // The recorded flights of a policy with a flight memory (Fixtures::flights).
    struct FlightResult
    {
        std::string name;
        size_t first = 0; // Its steps in PolicyReport::results.
        size_t steps = 0;
        // Fraction of steps whose memory events, as the engine's rule cuts them from the recorded history,
        // equal the recorded ones.
        double events = 0.0;
    };

    // Runs one request and returns its actions.
    using RunPolicy = std::function<std::vector<float>(const ActionRequest&)>;

    // Each flight is replayed twice, in robot units and in model coordinates, each time from `new_flight`
    // with every step once in order and its recorded history; one result per step, in fixture order.
    std::vector<FixtureResult> replay_flights(const Fixtures& fixtures,
                                              const ActionConfig& config,
                                              const RunPolicy& run,
                                              const std::function<void()>& new_flight);

    // The events the engine's rule cuts from a flight's recorded history at each step, against the recorded
    // ones: the fraction of steps that agree.
    double event_agreement(const Fixtures& fixtures, const FixtureFlight& flight, const ActionConfig& config);

    // Fraction of waypoints where the robot-unit actions [horizon, dim] stop (value of `lane` above
    // `threshold`) exactly where the reference did.
    double stop_agreement(std::span<const float> actions,
                          std::span<const uint8_t> expected_stop,
                          uint32_t dim,
                          uint32_t lane,
                          float threshold);

    struct PolicyReport
    {
        FixtureEnvelope envelope;
        std::vector<FixtureResult> results;
        PolicyVerdict verdict;
        Latency latency;
        std::vector<FlightResult> flights; // Empty for independent requests.
    };

    // `llima run` exit status for an action model.
    inline constexpr int CheckPassed = 0; // Within the bar, or a package without a bar.
    inline constexpr int CheckFailed = 1; // Outside the bar.
    inline constexpr int CheckNotRun = 2; // No recorded requests, or the model or a request failed.

    int check_status(const PolicyReport& report);

    // The table and verdict lines `llima run` prints.
    std::string format_report(const PolicyReport& report);

} // namespace simaai::llima::action
