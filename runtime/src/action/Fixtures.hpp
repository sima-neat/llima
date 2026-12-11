#pragma once

// Reader for the recorded requests an action-model compile writes (llima-compile --data):
//   <dir>/fixtures.json           schema, envelope {precision, gate, space, min_cosine, max_mean_abs}, samples[{id}]
//   <dir>/<id>/request/<camera key>.npy   uint8 HWC RGB (absent file = absent camera)
//   <dir>/<id>/request/state.npy, request/instruction.txt
//   <dir>/<id>/model/tokens.npy (int32 valid IDs), model/state_norm.npy
//   <dir>/<id>/noise.npy [horizon, action_lanes]
//   <dir>/<id>/expected/actions.npy, expected/actions_norm.npy [horizon, action_dim]
// A policy with a flight memory records flights: fixtures.json "flights": [{id, steps: [<id>, ...]}] lists
// consecutive requests of one flight from its first; each step adds
//   <dir>/<id>/request/history/frames.npy  uint8 [n, H, W, 3], the frames before the n steps executed since
//                                          the previous request (absent or n = 0 at the first request)
//   <dir>/<id>/request/history/actions.npy float32 [n, action_dim], those steps' actions in robot units
//   <dir>/<id>/expected/segments.npy       int64 [m, 2], the memory's events (absolute steps, inclusive)
//   <dir>/<id>/expected/stop.npy           optional, uint8 or bool [horizon]: waypoints the reference stops at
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

    // When a run passes: in which coordinates, and by how much the mean over the samples may differ from
    // the reference. `gate` false: the build's precision has no bar (the numbers are reported only).
    struct FixtureEnvelope
    {
        std::string precision;
        bool gate           = true;
        bool model_space    = true; // "model_coordinates"; otherwise "robot".
        double min_cosine   = 0.0;
        double max_mean_abs = 0.0;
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
        // Flight steps only.
        std::optional<cnpy::NpyArray> history_frames;
        std::vector<float> history_actions;
        std::vector<int64_t> expected_segments; // [m, 2]
        std::vector<uint8_t> expected_stop;     // Empty when not recorded.
    };

    struct FixtureFlight
    {
        std::string name;
        std::vector<size_t> steps; // Indices into Fixtures::samples, in request order.
    };

    struct Fixtures
    {
        std::optional<FixtureEnvelope> envelope; // From fixtures.json; absent when it has none.
        std::vector<FixtureSample> samples;
        std::vector<FixtureFlight> flights; // Empty: the samples are independent requests.
    };

    FixtureSample load_fixture_sample(const std::filesystem::path& dir, const ActionConfig& config);

    // Samples in fixtures.json order (sorted sample directories when there is no fixtures.json).
    Fixtures load_fixtures(const std::filesystem::path& dir, const ActionConfig& config);

    // Checks each sample against the compiled model, so a device run fails only on fidelity.
    void validate_fixtures(const Fixtures& fixtures, const ActionConfig& config, size_t vocab_size);

} // namespace simaai::llima::action
