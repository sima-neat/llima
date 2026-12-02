#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "Setup.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_VLM_MODEL";

} // namespace

int main()
{
    bool connected = false;
    try
    {
        const std::filesystem::path model_dir =
            simaai::llima::test::ResolveModelDir(
                ModelEnv,
                simaai::llima::test::DefaultVlmModelName,
                "LLiMa VLM",
                "devkit/vlm_config.json");
        const std::filesystem::path image =
            simaai::llima::test::ResolveAsset("sjc.jpg");
        std::cout << "LLIMA_VLM model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_VLM image=" << image << '\n';

        simaai::llima::Connect(
            {},
            "/tmp/sima_lmm_vision_generation_test.log",
            spdlog::level::info);
        connected = true;

        std::string response;
        {
            simaai::llima::VisionLanguageModel model(model_dir);
            if (!model.SupportsImage())
            {
                throw std::runtime_error("VLM model does not support images");
            }

            auto chat = model.CreateChat();
            chat.AddImage(image);
            chat.AddQuery("Describe this image in a short phrase.");
            cv::Mat rgb;
            cv::cvtColor(cv::imread(image.string()), rgb, cv::COLOR_BGR2RGB);
            cv::Mat                                red(rgb.size(), CV_8UC3, cv::Scalar(255, 0, 0));
            std::vector<simaai::llima::ImageInput> images { red };
            simaai::llima::GenerationOptions       options { .MaxNewTokens = 48, .Images = images };
            const auto                             reference_red = model.Generate(chat, options).TokenIds;
            images[0]                                            = rgb;
            auto result                                          = model.Generate(chat, { .MaxNewTokens = 48 });
            if (result.Finish == simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("Vision generation was interrupted");
            }
            const auto from_memory = model.Generate(chat, options).TokenIds;
            if (from_memory != result.TokenIds)
            {
                throw std::runtime_error("In-memory image differs from file input");
            }
            const auto encoded = model.EncodeImages(std::span(&rgb, 1));
            images[0]          = encoded.front();
            if (model.Generate(chat, options).TokenIds != result.TokenIds)
            {
                throw std::runtime_error("Reusable encoded image differs from fresh encoding");
            }

            auto pair_chat = model.CreateChat();
            pair_chat.AddImage(image);
            pair_chat.AddImage(image);
            pair_chat.AddQuery("Describe these images in a short phrase.");
            const std::vector<cv::Mat> originals { rgb, red };
            const auto                 workspace_bytes = model.GetWorkspaceMemoryBytes();
            auto                       invalid_options = options;
            invalid_options.CacheId                    = "mismatched-images";
            bool rejected_count                        = false;
            try
            {
                model.Generate(pair_chat, invalid_options);
            }
            catch (const std::invalid_argument&)
            {
                rejected_count = true;
            }
            if (!rejected_count || model.GetWorkspaceMemoryBytes() != workspace_bytes || model.GetCacheCount() != 1)
            {
                throw std::runtime_error("Mismatched image count changed request state");
            }
            const auto pair = model.EncodeImages(originals);
            if (pair.size() != originals.size() || model.GetWorkspaceMemoryBytes() != workspace_bytes)
            {
                throw std::runtime_error("Encoding images changed the language workspace");
            }
            simaai::llima::GenerationOptions pair_options;
            pair_options.MaxNewTokens = 8;
            std::vector<simaai::llima::ImageInput> ordered { pair[0], pair[1] };
            pair_options.Images       = ordered;
            const auto pair_reference = model.Generate(pair_chat, pair_options).TokenIds;
            ordered[0]                = rgb;
            if (pair_reference.empty() || model.Generate(pair_chat, pair_options).TokenIds != pair_reference)
            {
                throw std::runtime_error("Fresh-before-cached images differ from the encoded reference");
            }
            ordered[0] = pair[0];
            ordered[1] = red;
            if (model.Generate(pair_chat, pair_options).TokenIds != pair_reference)
            {
                throw std::runtime_error("Cached-before-fresh images differ from the encoded reference");
            }

            images[0] = red;
            if (reference_red.empty() || model.Generate(chat, options).TokenIds != reference_red)
            {
                throw std::runtime_error("Same placeholder tokens reused another image's cache");
            }
            images[0] = encoded.front();
            if (model.Generate(chat, options).TokenIds != result.TokenIds)
            {
                throw std::runtime_error("Alternating images corrupted encoded-image reuse");
            }

            response = simaai::llima::test::Trim(result.Text);
            if (response.empty())
            {
                throw std::runtime_error("Vision generation returned empty text");
            }
        }

        simaai::llima::Disconnect();
        connected = false;
        std::cout << "LLIMA_VLM text=" << response << '\n';
    }
    catch (const std::exception& error)
    {
        if (connected)
        {
            try
            {
                simaai::llima::Disconnect();
            }
            catch (...)
            {
            }
        }
        std::cerr << "Vision generation test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Vision generation test passed\n";
    return 0;
}
