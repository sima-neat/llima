#pragma once

// The image processor of each camera of an action model, built from its contract. Shared by the request
// path and the stage check against a fixture, so both run the same transform.
#include <memory>
#include <utility>
#include <vector>

#include "FileProvider.hpp"
#include "ImageProcessor.hpp"
#include "VlmConfig.hpp"
#include "action/ActionConfig.hpp"

namespace simaai::llima::action
{

    // The mean and std a plain camera normalizes with after scaling to [0, 1]: the contract's, or those of its
    // range (a linear map of [0, 1] onto [low, high]).
    std::pair<std::vector<double>, std::vector<double>> camera_statistics(const CameraSpec& camera);

    // One processor per camera, in contract order. Throws when a camera's patchify is not the layout the
    // backbone's vision graph takes.
    std::vector<std::unique_ptr<ImageProcessor>>
    make_camera_processors(const ActionConfig& config, const VlmConfig& backbone, FileProvider& files);

} // namespace simaai::llima::action
