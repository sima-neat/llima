#pragma once

// Reader for the recorded requests an action-model compile writes (llima-compile --data):
//   <dir>/fixtures.json           schema, envelope {precision, gate, space, min_cosine, max_mean_abs}, samples[{id}]
//   <dir>/<id>/request/<camera key>.npy   uint8 HWC RGB (absent file = absent camera)
//   <dir>/<id>/request/state.npy, request/instruction.txt
//   <dir>/<id>/model/tokens.npy (int32 valid IDs), model/state_norm.npy
//   <dir>/<id>/noise.npy [horizon, action_lanes]
//   <dir>/<id>/expected/actions.npy, expected/actions_norm.npy [horizon, action_dim]
//   <dir>/<id>/expected/stop.npy           optional, uint8 or bool [horizon]: waypoints the reference stops at
//   <dir>/<id>/expected/template.npy       optional, int32 scalar: the template the reference starts from
// A policy with a flow source or a stop rule names its decision checks in the envelope's "decisions"
// ({template, stop, endpoint}, see DecisionChecks); a sample's entry in "samples" may record the reference's
// "template_margin" (and "template_margin_request_frames").
// A policy with an episode memory records episodes: fixtures.json "episodes": [{id, steps: [<id>, ...]}] lists
// consecutive requests of one episode from its first; each step adds
//   <dir>/<id>/request/history/actions.npy float32 [n, action_dim], the actions of the n steps executed since
//                                          the previous request in robot units (absent or n = 0 at the first)
//   <dir>/<id>/expected/segments.npy       int64 [m, 2], the memory's events (absolute steps, inclusive)
//   <dir>/<id>/expected_request_frames/    optional: actions.npy, actions_norm.npy, stop.npy, template.npy with
//                                          every event anchored at the nearest request frame, as the engine anchors
//                                          them; when present they replace those of expected/
// It needs no accelerator.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <cnpy.h>

#include "action/ActionConfig.hpp"

namespace simaai::llima::action
{

    // A discrete decision compared per request: the fraction of requests that must agree, and whether
    // falling short fails the run (`gate` false: reported only).
    struct DecisionCheck
    {
        double min_agreement = 1.0;
        bool gate            = false;
    };

    // The stop decision: a waypoint stops when its `lane` is above `threshold`; a value within `tie_band`
    // of the threshold agrees with either recorded decision.
    struct StopCheck : DecisionCheck
    {
        uint32_t lane   = 0;
        float threshold = 0.0f;
        float tie_band  = 0.0f;
    };

    // The end point: distance over `lanes` between the last returned waypoint and the reference's, in robot
    // units; a request agrees when it is at most `max_error`.
    struct EndpointCheck
    {
        double max_error = 0.0;
        bool gate        = false;
        std::vector<uint32_t> lanes;
    };

    // The envelope's "decisions"; each check is absent when the fixtures do not name it.
    struct DecisionChecks
    {
        std::optional<DecisionCheck> template_choice;
        std::optional<StopCheck> stop;
        std::optional<EndpointCheck> endpoint;
    };

    // When a run passes: in which coordinates, and by how much the mean over the samples may differ from
    // the reference. `gate` false: the build's precision has no bar (the numbers are reported only).
    struct FixtureEnvelope
    {
        std::string precision;
        bool gate           = true;
        bool model_space    = true; // "model_coordinates"; otherwise "robot".
        double min_cosine   = 0.0;
        double max_mean_abs = 0.0;
        DecisionChecks decisions;
    };

    struct FixtureSample
    {
        std::string name;
        std::vector<std::optional<cnpy::NpyArray>> images; // Per camera, in contract order.
        std::vector<float> state;
        std::string instruction;
        std::vector<uint32_t> tokens;
        std::vector<float> state_norm;
        std::vector<float> noise;
        std::vector<float> expected;
        std::vector<float> expected_norm;
        std::vector<uint8_t> expected_stop;       // Empty when not recorded.
        std::optional<int32_t> expected_template; // The reference's template, when recorded.
        std::optional<double> template_margin;    // Its margin over the runner-up, when recorded.
        bool at_request_frames = false;           // The expected values are those of expected_request_frames/.
        // Episode steps only.
        std::vector<float> history_actions;
        std::vector<int64_t> expected_segments; // [m, 2]
    };

    struct FixtureEpisode
    {
        std::string name;
        std::vector<size_t> steps; // Indices into Fixtures::samples, in request order.
    };

    struct Fixtures
    {
        std::optional<FixtureEnvelope> envelope; // From fixtures.json; absent when it has none.
        std::vector<FixtureSample> samples;
        std::vector<FixtureEpisode> episodes; // Empty: the samples are independent requests.
    };

    FixtureSample load_fixture_sample(const std::filesystem::path& dir, const ActionConfig& config);

    // Samples in fixtures.json order (sorted sample directories when there is no fixtures.json).
    Fixtures load_fixtures(const std::filesystem::path& dir, const ActionConfig& config);

    // Checks each sample against the compiled model, so a device run fails only on fidelity.
    void validate_fixtures(const Fixtures& fixtures, const ActionConfig& config, size_t vocab_size);

} // namespace simaai::llima::action
