#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_VLM_MODEL";

} // namespace

int main()
{
    try
    {
        const std::filesystem::path model_dir =
            simaai::llima::test::resolve_model_dir(
                ModelEnv,
                simaai::llima::test::DefaultVlmModelName,
                "LLiMa VLM",
                "devkit/vlm_config.json");
        const std::filesystem::path image =
            simaai::llima::test::resolve_asset("sjc.jpg");
        std::cout << "LLIMA_VLM model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_VLM image=" << image << '\n';

        simaai::llima::test::Connection connection(
            "/tmp/sima_lmm_vision_generation_test.log",
            spdlog::level::info);

        std::string response;
        {
            simaai::llima::VisionLanguageModel model(model_dir);
            if (!model.supports_image())
            {
                throw std::runtime_error("VLM model does not support images");
            }

            auto chat = model.create_chat();
            chat.add_image(image);
            chat.add_query("Describe this image in a short phrase.");
            cv::Mat rgb;
            cv::cvtColor(cv::imread(image.string()), rgb, cv::COLOR_BGR2RGB);
            cv::Mat                                red(rgb.size(), CV_8UC3, cv::Scalar(255, 0, 0));
            std::vector<simaai::llima::ImageInput> images { red };
            simaai::llima::GenerationOptions       options { .max_new_tokens = 48, .images = images };
            const auto                             reference_red = model.generate(chat, options).token_ids;
            images[0]                                            = rgb;
            auto result                                          = model.generate(chat, { .max_new_tokens = 48 });
            if (result.finish == simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("Vision generation was interrupted");
            }
            const auto from_memory = model.generate(chat, options).token_ids;
            if (from_memory != result.token_ids)
            {
                throw std::runtime_error("In-memory image differs from file input");
            }
            const auto encoded = model.encode_images(std::span(&rgb, 1));
            images[0]          = encoded.front();
            if (model.generate(chat, options).token_ids != result.token_ids)
            {
                throw std::runtime_error("Reusable encoded image differs from fresh encoding");
            }

            auto pair_chat = model.create_chat();
            pair_chat.add_image(image);
            pair_chat.add_image(image);
            pair_chat.add_query("Describe these images in a short phrase.");
            const std::vector<cv::Mat> originals { rgb, red };
            const auto                 workspace_bytes = model.get_workspace_memory_bytes();
            auto                       invalid_options = options;
            invalid_options.cache_id                   = "mismatched-images";
            const bool rejected_count                  = simaai::llima::test::throws<std::invalid_argument>(
                [&] { model.generate(pair_chat, invalid_options); });
            if (!rejected_count || model.get_workspace_memory_bytes() != workspace_bytes || model.get_cache_count() != 1)
            {
                throw std::runtime_error("Mismatched image count changed request state");
            }
            const auto pair = model.encode_images(originals);
            if (pair.size() != originals.size() || model.get_workspace_memory_bytes() != workspace_bytes)
            {
                throw std::runtime_error("Encoding images changed the language workspace");
            }
            simaai::llima::GenerationOptions pair_options;
            pair_options.max_new_tokens = 8;
            std::vector<simaai::llima::ImageInput> ordered { pair[0], pair[1] };
            pair_options.images       = ordered;
            const auto pair_reference = model.generate(pair_chat, pair_options).token_ids;
            ordered[0]                = rgb;
            if (pair_reference.empty() || model.generate(pair_chat, pair_options).token_ids != pair_reference)
            {
                throw std::runtime_error("Fresh-before-cached images differ from the encoded reference");
            }
            ordered[0] = pair[0];
            ordered[1] = red;
            if (model.generate(pair_chat, pair_options).token_ids != pair_reference)
            {
                throw std::runtime_error("Cached-before-fresh images differ from the encoded reference");
            }

            images[0] = red;
            if (reference_red.empty() || model.generate(chat, options).token_ids != reference_red)
            {
                throw std::runtime_error("Same placeholder tokens reused another image's cache");
            }
            images[0] = encoded.front();
            if (model.generate(chat, options).token_ids != result.token_ids)
            {
                throw std::runtime_error("Alternating images corrupted encoded-image reuse");
            }

            response = simaai::llima::test::trim(result.text);
            if (response.empty())
            {
                throw std::runtime_error("Vision generation returned empty text");
            }
        }

        connection.close();
        std::cout << "LLIMA_VLM text=" << response << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "Vision generation test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Vision generation test passed\n";
    return 0;
}
