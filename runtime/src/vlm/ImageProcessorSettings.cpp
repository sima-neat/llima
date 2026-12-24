#include "vlm/ImageProcessorSettings.hpp"

#include <stdexcept>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace simaai::llima
{

    ImageProcessorSettings read_image_processor_settings(const VlmConfig& vlm_cfg, FileProvider& files)
    {
        // preprocessor_config.json is OPTIONAL — models without it use
        // processor_config.json instead. Probe with exists() (GetPath() would
        // throw on the missing file) so the choice does not pull the wrong file.
        const bool use_preprocessor = files.exists("devkit/preprocessor_config.json");
        auto json_root              = nlohmann::json::parse(
            *files.open_stream(use_preprocessor ? "devkit/preprocessor_config.json" : "devkit/processor_config.json"));
        const auto& json = json_root.contains("image_processor") ? json_root["image_processor"] : json_root;

        ImageProcessorSettings settings;
        if (json.contains("do_pad") && json["do_pad"].is_boolean()) { settings.do_pad_to_square = json["do_pad"]; }
        else if (vlm_cfg.model_type.starts_with("vlm-lfm2") || vlm_cfg.model_type.starts_with("vlm-qwen"))
        {
            settings.do_pad_to_square = true;
        }
        else { settings.do_pad_to_square = false; }

        if (json.contains("do_center_crop") && json["do_center_crop"].is_boolean())
        {
            settings.do_center_crop = json["do_center_crop"];
        }
        else { settings.do_center_crop = false; }

        // If resample is not set in the config file, then use INTER_CUBIC by default.
        int resample = json.value("resample", 3);
        switch (resample)
        {
            case 1: settings.interpolation = cv::INTER_LANCZOS4; break;
            case 2: settings.interpolation = cv::INTER_LINEAR; break;
            case 3: settings.interpolation = cv::INTER_CUBIC; break;
            default: throw std::runtime_error(fmt::format("Unsupported resample type: {}", resample));
        }

        settings.rescale_factor = json.value("rescale_factor", 1.0 / 255.0);
        settings.image_mean     = json["image_mean"].get<std::vector<double>>();
        settings.image_std      = json["image_std"].get<std::vector<double>>();
        return settings;
    }

} // namespace simaai::llima
