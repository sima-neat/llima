#include "action/ContractRecipe.hpp"

#include <stdexcept>

#include <fmt/format.h>

#include "ImageProcessor.hpp"
#include "action/CameraProcessors.hpp"
#include "vlm/CameraTransform.hpp"

namespace simaai::llima::action
{

    namespace
    {
        ImageRect whole(cv::Size size)
        {
            return { 0, 0, size.width, size.height };
        }

        // A step from `source` on its input to a `size` canvas filled entirely, UInt8 out: the area resize, or
        // an exact copy when the sizes agree.
        CameraStep area_step(ImageRect source, cv::Size size)
        {
            CameraStep step;
            step.sampler     = (source.width == size.width && source.height == size.height) ?
                                   CameraStep::Sampler::Identity :
                                   CameraStep::Sampler::AreaOpenCv;
            step.source      = source;
            step.destination = whole(size);
            step.width       = static_cast<uint32_t>(size.width);
            step.height      = static_cast<uint32_t>(size.height);
            step.output      = CameraStep::Output::UInt8;
            return step;
        }

        std::array<float, 3> floats(const std::vector<double>& values)
        {
            return { static_cast<float>(values.at(0)), static_cast<float>(values.at(1)),
                     static_cast<float>(values.at(2)) };
        }
    } // namespace


    std::vector<CameraStep> make_camera_recipe(const CameraSpec& camera,
                                               const VlmConfig& backbone,
                                               const std::optional<ImageProcessorSettings>& settings,
                                               uint32_t height,
                                               uint32_t width)
    {
        if (height == 0 || width == 0)
        {
            throw std::invalid_argument(
                fmt::format("Camera {}: a frame of {} x {} has no pixels", camera.key, height, width));
        }
        const cv::Size frame(static_cast<int>(width), static_cast<int>(height));
        const cv::Size encoder(static_cast<int>(camera.width), static_cast<int>(camera.height));

        if (camera.resize == CameraSpec::Resize::ResizeWithPad)
        {
            if (camera.interpolation != CameraSpec::Interpolation::Bilinear)
            {
                throw std::invalid_argument(
                    fmt::format("Camera {}: only bilinear resize_with_pad has a step form", camera.key));
            }
            const auto [mean, std] = camera_statistics(camera);
            const cv::Rect placed  = resize_with_pad_placement(frame, encoder, camera.pad_left_top);
            CameraStep step;
            step.sampler = placed.size() == frame ? CameraStep::Sampler::Identity : CameraStep::Sampler::BilinearFp32;
            step.source  = whole(frame);
            step.destination     = { placed.x, placed.y, placed.width, placed.height };
            step.width           = camera.width;
            step.height          = camera.height;
            step.rescale_divisor = 255.0f; // LeRobot's u / 255.0 (ImageProcessor's resize_with_pad_and_cast)
            step.mean            = floats(mean);
            step.divisor         = floats(std);
            step.output          = CameraStep::Output::BFloat16;
            return { step };
        }

        if (camera.resize != CameraSpec::Resize::ShortestEdgeCrop)
        {
            throw std::invalid_argument(fmt::format("Camera {}: resize has no step form", camera.key));
        }
        if (camera.fixed_source_size() && (camera.source_height != height || camera.source_width != width))
        {
            throw std::invalid_argument(fmt::format("Camera {} frames must be {} x {} (height x width), got {} x {}",
                                                    camera.key, camera.source_height, camera.source_width, height,
                                                    width));
        }
        if (!settings) { throw std::logic_error("shortest_edge_crop recipes need the processor settings"); }
        const int edge = static_cast<int>(camera.shortest_edge);
        std::vector<CameraStep> steps;

        // A: the frame (inside a centred square when letterboxed) to its shortest edge.
        ImageRect source = whole(frame);
        cv::Size canvas  = frame;
        if (camera.letter_box && frame.width != frame.height)
        {
            const int side = std::max(frame.width, frame.height);
            source         = { -(side - frame.width) / 2, -(side - frame.height) / 2, side, side };
            canvas         = { side, side };
        }
        const cv::Size first = shortest_edge_size(canvas, edge);
        if (first != frame || source != whole(frame)) { steps.push_back(area_step(source, first)); }

        // B: the centred crop to the shortest edge again.
        const cv::Size crop = crop_size(first, camera.crop_fraction);
        const ImageRect window { (first.width - crop.width) / 2, (first.height - crop.height) / 2, crop.width,
                                 crop.height };
        const cv::Size second = shortest_edge_size(crop, edge);
        if (window != whole(first) || second != first) { steps.push_back(area_step(window, second)); }

        // C: the encoder resize, the normalization (Hugging Face's fused rescale and normalize on byte values,
        // as normalized_bf16_table computes it) and the patch order.
        CameraStep last;
        last.source         = whole(second);
        last.destination    = whole(encoder);
        last.width          = camera.width;
        last.height         = camera.height;
        const float inverse = static_cast<float>(1.0 / settings->rescale_factor);
        std::array<float, 3> mean {}, divisor {};
        for (size_t c = 0; c < 3; ++c)
        {
            mean[c]    = static_cast<float>(settings->image_mean.at(c)) * inverse;
            divisor[c] = static_cast<float>(settings->image_std.at(c)) * inverse;
        }
        last.mean      = mean;
        last.divisor   = divisor;
        last.output    = CameraStep::Output::BFloat16;
        const auto& vm = backbone.vm_cfg.value();
        switch (ImageProcessor::patch_layout(backbone))
        {
            case ImageProcessor::PatchLayout::Qwen:
                last.patches = CameraStep::Patches { vm.spatial_patch_size, vm.spatial_merge_size,
                                                     vm.temporal_patch_size, CameraStep::PatchOrder::ChannelMajor };
                break;
            case ImageProcessor::PatchLayout::Lfm2Gemma4:
                // The only place a recipe states PixelMajor: no merge and one frame (temporal 1), as that order
                // requires, whatever the vision config says (SigLIP2 configs give merge 0).
                last.patches = CameraStep::Patches { vm.spatial_patch_size, 1, 1, CameraStep::PatchOrder::PixelMajor };
                break;
            case ImageProcessor::PatchLayout::Plain: break;
        }
        // At equal sizes the encoder's bicubic skips both axes: a copy, as Identity. A step that writes patches
        // keeps the bicubic there all the same, since Preproc writes patches only with its exact samplers.
        const bool copy = encoder == second && !last.patches;
        last.sampler    = copy ? CameraStep::Sampler::Identity :
                          camera.encoder_resize == CameraSpec::EncoderResize::PillowBicubic ?
                                 CameraStep::Sampler::BicubicAntialiasedQ22 :
                                 CameraStep::Sampler::BicubicAntialiasedQ15;
        steps.push_back(last);
        return steps;
    }

} // namespace simaai::llima::action
