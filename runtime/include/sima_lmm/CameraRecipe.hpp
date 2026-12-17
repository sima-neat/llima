#pragma once

// How one camera frame becomes a vision encoder's input, as a short list of image-processing steps that
// an accelerator can execute (ActionModel::camera_recipe). The engine's own A65 camera transform computes
// the same bytes; the recipe states its arithmetic as data.
//
// A step's input is the previous step's output; the first step's input is the camera frame, UInt8 RGB in
// HWC order. A source rectangle may reach outside its input: those pixels read `padding`.
//
// Sampler, field and option names mirror those of the Preproc kernel's request on purpose, so that a caller
// maps a step onto one Preproc request field by field. Keep them in step with it; do not rename them apart.
// Each sampler stands for one reference definition (specified in vlm/CameraTransform.hpp):
//   Identity               no resampling; the source rectangle has the destination's size
//   BilinearFp32           PyTorch's CPU interpolate(mode="bilinear", align_corners=False) in FP32 on x86-64 AVX2
//   AreaOpenCv             OpenCV's cv::resize(INTER_AREA) on UInt8 as built for x86-64, every regime
//   BicubicAntialiasedQ15  torchvision's UInt8 antialiased bicubic (int16 fixed-point weights)
//   BicubicAntialiasedQ22  Pillow's Image.resize(BICUBIC) (22-bit fixed-point weights)
#include <array>
#include <cstdint>
#include <optional>

namespace simaai::llima
{

    struct ImageRect
    {
        int32_t x = 0, y = 0, width = 0, height = 0;

        bool operator==(const ImageRect&) const = default;
    };

    struct CameraStep
    {
        enum class Sampler
        {
            Identity,
            BilinearFp32,
            AreaOpenCv,
            BicubicAntialiasedQ15,
            BicubicAntialiasedQ22
        };
        enum class Output
        {
            UInt8,
            BFloat16 // Round to nearest even.
        };
        // Order of the values inside one patch row, in the Preproc option's words:
        //   ChannelMajor: (channel, time, y, x), the frame repeated `temporal` times (Qwen-VL's processor);
        //   PixelMajor:   (y, x, channel); `temporal` is always 1 with it.
        // For either order, patch rows follow merge x merge groups of patches in raster order.
        enum class PatchOrder
        {
            ChannelMajor,
            PixelMajor
        };
        struct Patches
        {
            uint32_t size = 0, merge = 1, temporal = 1; // temporal > 1 only with ChannelMajor
            PatchOrder order = PatchOrder::ChannelMajor;

            bool operator==(const Patches&) const = default;
        };

        Sampler sampler = Sampler::Identity;
        ImageRect source;                  // On this step's input; may reach outside it.
        ImageRect destination;             // On the canvas; canvas pixels outside it are `padding`.
        uint32_t height = 0, width = 0;    // The canvas: this step's output size.
        std::array<uint8_t, 3> padding {}; // Input units, before the rescale.
        // One FP32 division of every input value, before the resize (PyTorch's u / 255.0).
        std::optional<float> rescale_divisor;
        // After the resize: one FP32 subtraction of `mean`, then one FP32 division by `divisor`, per channel.
        std::optional<std::array<float, 3>> mean;
        std::optional<std::array<float, 3>> divisor;
        Output output = Output::BFloat16;
        std::optional<Patches> patches; // Absent: H x W x 3 values in HWC order.
    };

} // namespace simaai::llima
