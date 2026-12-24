#pragma once

// Image processor settings read from a model package; shared by the VLM and action-model paths.
#include <vector>

#include <opencv2/imgproc.hpp>

#include "FileProvider.hpp"
#include "VlmConfig.hpp"

namespace simaai::llima
{

    // Image processor settings of a package (devkit/preprocessor_config.json, or processor_config.json).
    struct ImageProcessorSettings
    {
        bool do_pad_to_square                = false;
        bool do_center_crop                  = false;
        cv::InterpolationFlags interpolation = cv::INTER_CUBIC;
        double rescale_factor                = 1.0 / 255.0;
        std::vector<double> image_mean;
        std::vector<double> image_std;
    };
    ImageProcessorSettings read_image_processor_settings(const VlmConfig& vlm_cfg, FileProvider& files);

} // namespace simaai::llima
