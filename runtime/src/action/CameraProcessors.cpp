#include "action/CameraProcessors.hpp"

#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>

#include "vlm/ImageProcessorSettings.hpp"

namespace simaai::llima::action
{

    std::pair<std::vector<double>, std::vector<double>> camera_statistics(const CameraSpec& camera)
    {
        std::vector<double> mean = camera.mean;
        std::vector<double> std  = camera.std;
        if (mean.empty())
        {
            // A linear map of [0, 1] onto [low, high] is a normalization with these statistics.
            const auto [low, high] = camera.range.value_or(std::pair { 0.0, 1.0 });
            mean.assign(3, -low / (high - low));
            std.assign(3, 1.0 / (high - low));
        }
        return { std::move(mean), std::move(std) };
    }


    std::vector<std::unique_ptr<ImageProcessor>>
    make_camera_processors(const ActionConfig& config, const VlmConfig& backbone, FileProvider& files)
    {
        std::vector<std::unique_ptr<ImageProcessor>> processors;
        std::optional<ImageProcessorSettings> processor_settings;
        for (const auto& camera : config.cameras)
        {
            const auto [mean, std]   = camera_statistics(camera);
            const auto interpolation = camera.interpolation == CameraSpec::Interpolation::Bilinear ? cv::INTER_LINEAR :
                                       camera.interpolation == CameraSpec::Interpolation::Bicubic  ? cv::INTER_CUBIC :
                                                                                                     cv::INTER_AREA;
            // The contract's patchify must be the layout the backbone's vision graph takes.
            const auto layout = ImageProcessor::patch_layout(backbone);
            const auto expected =
                camera.patchify == CameraSpec::Patchify::Qwen    ? ImageProcessor::PatchLayout::Qwen :
                camera.patchify == CameraSpec::Patchify::Siglip2 ? ImageProcessor::PatchLayout::Lfm2Gemma4 :
                                                                   ImageProcessor::PatchLayout::Plain;
            if (layout != expected)
            {
                constexpr std::array names { "none", "qwen", "siglip2" };
                throw std::runtime_error(fmt::format("Camera {}: patchify {} does not match the {} vision encoder",
                                                     camera.key, names[static_cast<size_t>(camera.patchify)],
                                                     backbone.model_type));
            }
            if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop)
            {
                // Rescale, mean and std come from the backbone's processor config; its pad-to-square,
                // centre crop and interpolation do not apply to an action camera.
                if (!processor_settings) { processor_settings = read_image_processor_settings(backbone, files); }
                processors.emplace_back(std::make_unique<ImageProcessor>(
                    backbone,
                    ImageProcessor::ShortestEdgeCrop { camera.shortest_edge, camera.crop_fraction, camera.letter_box },
                    camera.encoder_resize == CameraSpec::EncoderResize::PillowBicubic ?
                        ImageProcessor::BicubicRounding::Pillow :
                        ImageProcessor::BicubicRounding::Torch,
                    processor_settings->rescale_factor, processor_settings->image_mean, processor_settings->image_std));
            }
            else if (camera.resize == CameraSpec::Resize::ResizeWithPad)
            {
                const auto padding =
                    camera.pad_left_top ? ImageProcessor::Padding::LeftTop : ImageProcessor::Padding::Center;
                processors.emplace_back(std::make_unique<ImageProcessor>(
                    backbone, ImageProcessor::ResizeWithPad { padding }, interpolation, 1.0 / 255.0, mean, std));
            }
            else
            {
                processors.emplace_back(
                    std::make_unique<ImageProcessor>(backbone, false, false, interpolation, 1.0 / 255.0, mean, std));
            }
        }
        return processors;
    }

} // namespace simaai::llima::action
