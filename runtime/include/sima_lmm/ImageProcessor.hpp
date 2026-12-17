#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

#include "Utils.hpp"
#include "VlmConfig.hpp"


namespace simaai::llima
{
    struct BicubicPlans;

    // Resizes, normalizes and arranges images into the compiled vision encoder input.
    // The referenced model configuration must outlive this processor.
    class ImageProcessor
    {
    public:

        ImageProcessor(const VlmConfig& vlm_cfg,
                       bool do_pad_to_square,
                       bool do_center_crop,
                       cv::InterpolationFlags interpolation,
                       double rescale_factor,
                       std::vector<double> image_mean,
                       std::vector<double> image_std);

        // Where the zero padding of a resize-with-pad goes (the image sits at the opposite corner).
        enum class Padding
        {
            Center,  // Padding split on both sides, image centred (openpi).
            LeftTop, // Padding on the left and the top, image at the bottom right (LeRobot SmolVLA).
        };
        // Scales to [0, 1], resizes keeping the aspect ratio, clamps to [0, 1], pads with zeros to the
        // encoder size, then normalizes (LeRobot/openpi resize_with_pad).
        struct ResizeWithPad
        {
            Padding padding = Padding::Center;
        };
        ImageProcessor(const VlmConfig& vlm_cfg,
                       ResizeWithPad resize,
                       cv::InterpolationFlags interpolation,
                       double rescale_factor,
                       std::vector<double> image_mean,
                       std::vector<double> image_std);

        // A camera transform on uint8 pixels: an optional letterbox (black, to a centred square), the shortest
        // edge to `shortest_edge` (area), a centre crop of `crop_fraction` of each side (sides floored), and the
        // shortest edge to `shortest_edge` again. Sizes round half to even, as Python's round().
        struct ShortestEdgeCrop
        {
            uint32_t shortest_edge = 0;
            std::optional<double> crop_fraction; // In (0, 1]; none or 1 crops nothing.
            bool letter_box = false;
        };
        // The integer rounding of an antialiased bicubic resize (a = -0.5) of uint8 pixels: torchvision's
        // (16-bit weights at the largest precision that fits) or Pillow's (22-bit weights). Same kernel and
        // coefficients; the outputs differ by at most one level.
        enum class BicubicRounding
        {
            Torch,
            Pillow,
        };
        // `transform` on uint8 pixels, the encoder's antialiased bicubic resize to the encoder size with
        // `encoder_resize`'s rounding, (x - mean / rescale_factor) / (std / rescale_factor) in float (Hugging
        // Face's fused rescale and normalize), then the encoder's patch layout (not the plain one).
        ImageProcessor(const VlmConfig& vlm_cfg,
                       ShortestEdgeCrop transform,
                       BicubicRounding encoder_resize,
                       double rescale_factor,
                       std::vector<double> image_mean,
                       std::vector<double> image_std);

        // How the encoder takes the pixels: plain HWC, or one of the patchify layouts. The one place that
        // maps model types to layouts.
        enum class PatchLayout
        {
            Plain,
            Lfm2Gemma4, // Raster patches, each P rows of P RGB pixels (LFM2-VL, Gemma 4, Eagle's SigLIP2).
            Qwen
        };
        [[nodiscard]] static PatchLayout patch_layout(const VlmConfig& vlm_cfg);
        // The vision graph's input: [patches, features] for a patch layout, otherwise [height, width, 3].
        [[nodiscard]] static std::vector<uint32_t> encoder_input_shape(const VlmConfig& vlm_cfg);

        std::vector<Eigen::bfloat16> preprocess(const std::filesystem::path& image_path);
        std::vector<Eigen::bfloat16> preprocess(const std::vector<uint8_t>& image_path);
        std::vector<Eigen::bfloat16> preprocess(const cv::Mat& rgb_image);

        static void read_env_vars()
        {
            // Set the debug info from env variables.
            s_do_save_preprocessed_images =
                get_env_flag("SIMA_LLIMA_RUN_SAVE_PREPROC_IMAGES", s_do_save_preprocessed_images);
            if (s_do_save_preprocessed_images)
            {
                s_save_image_dir = get_env_string("SIMA_LLIMA_RUN_SAVE_IMAGE_DIR", s_save_image_dir);
            }
        }

    private:

        std::vector<Eigen::bfloat16> preprocess_image(const cv::Mat& source);
        cv::Mat convert_to_rgb(cv::Mat image);
        cv::Mat pad_to_square(const cv::Mat& image);
        cv::Mat resize_and_scale(const cv::Mat& source);
        cv::Mat resize_with_pad(const cv::Mat& image) const;
        // The ShortestEdgeCrop path: the encoder's input in its patch order.
        std::vector<Eigen::bfloat16> shortest_edge_crop_patches(const cv::Mat& source) const;
        [[nodiscard]] PatchLayout patch_layout() const { return patch_layout(vlm_cfg_); }
        // The plain HWC layout in one pass: clip, pad, normalize and cast (same values as the separate passes).
        std::vector<Eigen::bfloat16> normalize_and_cast(const cv::Mat& image) const;
        std::vector<Eigen::bfloat16> resize_with_pad_and_cast(const cv::Mat& source) const;
        std::vector<Eigen::bfloat16> cast_and_patchify(const cv::Mat& image);
        std::vector<Eigen::bfloat16> cast_and_patchify_lfm2_gemma4(const cv::Mat& image);
        std::vector<Eigen::bfloat16> cast_and_patchify_qwen(const cv::Mat& image);

        const VlmConfig& vlm_cfg_;
        size_t target_height_;
        size_t target_width_;
        bool do_pad_to_square_;
        bool do_center_crop_;
        cv::InterpolationFlags interpolation_;
        double rescale_factor_;
        std::vector<double> image_mean_;
        std::vector<double> image_std_;
        std::optional<ResizeWithPad> resize_with_pad_;
        std::optional<ShortestEdgeCrop> shortest_edge_crop_;
        BicubicRounding encoder_resize_ = BicubicRounding::Torch;
        // ShortestEdgeCrop: BF16 bits of the normalized value of each byte, per channel.
        std::array<std::array<Eigen::bfloat16, 256>, 3> byte_table_ {};
        // ShortestEdgeCrop: the encoder resize's tables, one per frame geometry seen, built on its first frame
        // (the cache is replaced atomically, so concurrent requests share it without a lock).
        mutable std::shared_ptr<const BicubicPlans> encoder_plans_;

        inline static bool s_do_save_preprocessed_images     = false;
        inline static std::filesystem::path s_save_image_dir = "debug/preproc_images";
    };

} // namespace simaai::llima
