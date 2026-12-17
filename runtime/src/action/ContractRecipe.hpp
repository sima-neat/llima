#pragma once

// A contract camera's transform as CameraStep values (sima_lmm/CameraRecipe.hpp), computed with the geometry
// the engine's own transform uses (vlm/CameraTransform.hpp), so the two cannot disagree on a size or a place.
#include <optional>
#include <vector>

#include "CameraRecipe.hpp"
#include "VlmConfig.hpp"
#include "action/ActionConfig.hpp"
#include "vlm/ImageProcessorSettings.hpp"

namespace simaai::llima::action
{

    // The steps from a `height` x `width` UInt8 RGB frame to `camera`'s encoder input. `settings` are the
    // backbone's processor settings (needed by shortest_edge_crop cameras). Throws std::invalid_argument for a
    // frame size the contract refuses or a transform without a step form (plain cameras other than bilinear
    // resize-with-pad).
    std::vector<CameraStep> make_camera_recipe(const CameraSpec& camera,
                                               const VlmConfig& backbone,
                                               const std::optional<ImageProcessorSettings>& settings,
                                               uint32_t height,
                                               uint32_t width);

} // namespace simaai::llima::action
