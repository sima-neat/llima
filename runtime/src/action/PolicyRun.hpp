#pragma once

// The device side of the policy check (action/PolicyCheck.hpp): runs the recorded requests on the model.
#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include "ActionModel.hpp"
#include "action/Fixtures.hpp"
#include "action/PolicyCheck.hpp"

namespace simaai::llima::action
{

    // Every recorded request in robot units and in model coordinates, then `repeat` timed robot-unit
    // requests after one warm-up request.
    // Recorded episodes (Fixtures::episodes) are replayed episode by episode, see replay_episodes.
    PolicyReport check_policy(ActionModel& model,
                              const ActionConfig& config,
                              const Fixtures& fixtures,
                              const FixtureEnvelope& envelope,
                              size_t repeat);

    // Wall time in milliseconds of `repeat` requests, cycling through `requests`.
    std::vector<double> time_requests(ActionModel& model, std::span<const ActionRequest> requests, size_t repeat);

    // `llima run` for an action model (frontends/ActionCheck): loads the package at `model_path`, replays its
    // recorded requests (fixtures/) with check_policy and prints the report. Returns CheckPassed, CheckFailed or
    // CheckNotRun (no fixtures, or the check could not run; the reason is printed).
    int run_policy_check(const std::filesystem::path& model_path, size_t repeat);

} // namespace simaai::llima::action
