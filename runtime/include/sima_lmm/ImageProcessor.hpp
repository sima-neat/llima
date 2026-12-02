#pragma once

#include <filesystem>
#include <vector>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

#include "Utils.hpp"
#include "VlmConfig.hpp"


namespace simaai::llima
{

    // Resizes, normalizes and arranges images into the compiled vision encoder input.
    // The referenced model configuration must outlive this processor.
    class ImageProcessor
    {
    public:

        ImageProcessor(
            const VlmConfig&       vlm_cfg,
            bool                   do_pad_to_square,
            bool                   do_center_crop,
            cv::InterpolationFlags interpolation,
            double                 rescale_factor,
            std::vector<double>    image_mean,
            std::vector<double>    image_std);

        std::vector<Eigen::bfloat16> Preprocess(const std::filesystem::path& image_path);
        std::vector<Eigen::bfloat16> Preprocess(const std::vector<uint8_t>& image_path);
        std::vector<Eigen::bfloat16> Preprocess(const cv::Mat& rgb_image);

        static void ReadEnvVars()
        {
            // Set the debug info from env variables.
            s_DoSavePreprocessedImages = GetEnvFlag(
                "SIMA_LLIMA_RUN_SAVE_PREPROC_IMAGES",
                s_DoSavePreprocessedImages);
            if (s_DoSavePreprocessedImages)
            {
                s_SaveImageDir = GetEnvString("SIMA_LLIMA_RUN_SAVE_IMAGE_DIR", s_SaveImageDir);
            }
        }

    private:

        std::vector<Eigen::bfloat16> PreprocessImage(cv::Mat image);
        cv::Mat                      ConvertToRgb(cv::Mat image);
        cv::Mat                      PadToSquare(cv::Mat image);
        std::vector<Eigen::bfloat16> CastAndPatchify(const cv::Mat& image);
        std::vector<Eigen::bfloat16> CastAndPatchifyLfm2Gemma4(const cv::Mat& image);
        std::vector<Eigen::bfloat16> CastAndPatchifyQwen(const cv::Mat& image);

        const VlmConfig&       m_VlmCfg;
        size_t                 m_TargetHeight;
        size_t                 m_TargetWidth;
        bool                   m_DoPadToSquare;
        bool                   m_DoCenterCrop;
        cv::InterpolationFlags m_Interpolation;
        double                 m_RescaleFactor;
        std::vector<double>    m_ImageMean;
        std::vector<double>    m_ImageStd;

        inline static bool                  s_DoSavePreprocessedImages = false;
        inline static std::filesystem::path s_SaveImageDir             = "debug/preproc_images";
    };

} // namespace simaai::llima
