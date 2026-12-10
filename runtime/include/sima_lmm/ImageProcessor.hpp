#pragma once

#include <filesystem>
#include <vector>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

#include "Utils.hpp"
#include "VlmConfig.hpp"


namespace simaai::llima
{

    struct PreprocessedImage
    {
        std::vector<Eigen::bfloat16> patches;
        // Each Unified patch has an (x, y) coordinate in the resized image.
        std::vector<uint16_t> positions;
    };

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

        std::vector<Eigen::bfloat16> preprocess(const std::filesystem::path& image_path);
        std::vector<Eigen::bfloat16> preprocess(const std::vector<uint8_t>& image_path);
        std::vector<Eigen::bfloat16> preprocess(const cv::Mat& rgb_image);

        PreprocessedImage preprocess_with_positions(const std::filesystem::path& image_path);
        PreprocessedImage preprocess_with_positions(const std::vector<uint8_t>& image_bytes);
        PreprocessedImage preprocess_with_positions(const cv::Mat& rgb_image);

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

        PreprocessedImage preprocess_image(cv::Mat image);
        PreprocessedImage preprocess_unified(const cv::Mat& image);
        cv::Mat convert_to_rgb(cv::Mat image);
        cv::Mat pad_to_square(cv::Mat image);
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

        inline static bool s_do_save_preprocessed_images     = false;
        inline static std::filesystem::path s_save_image_dir = "debug/preproc_images";
    };

} // namespace simaai::llima
