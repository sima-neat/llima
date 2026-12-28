#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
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
        const std::filesystem::path model_dir = simaai::llima::test::resolve_model_dir(
            ModelEnv, simaai::llima::test::DefaultVlmModelName, "LLiMa VLM", "devkit/vlm_config.json");
        const std::filesystem::path image = simaai::llima::test::resolve_asset("sjc.jpg");
        std::cout << "LLIMA_VLM model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_VLM image=" << image << '\n';

        simaai::llima::test::Connection connection("/tmp/sima_lmm_vision_generation_test.log", spdlog::level::info);

        std::string response;
        {
            simaai::llima::VisionLanguageModel model(model_dir);
            if (!model.supports_image()) { throw std::runtime_error("VLM model does not support images"); }

            auto chat                 = model.create_chat();
            std::string system_prompt = "Describe the image accurately.";
            for (int i = 0; i < 96; ++i) { system_prompt += " Choose concrete terms."; }
            chat.set_system_prompt(std::move(system_prompt));
            chat.add_image(image);
            chat.add_query("Describe this image in a short phrase.");
            cv::Mat rgb;
            cv::cvtColor(cv::imread(image.string()), rgb, cv::COLOR_BGR2RGB);
            cv::Mat red(rgb.size(), CV_8UC3, cv::Scalar(255, 0, 0));
            std::vector<simaai::llima::ImageInput> images { red };
            simaai::llima::GenerationOptions options { .max_new_tokens = 48, .images = images };
            const auto reference_red = model.generate(chat, options).token_ids;
            auto prepared_red        = model.prepare_chat(chat, images);
            red.setTo(cv::Scalar(0, 0, 255));
            if (model.generate(*prepared_red, { .max_new_tokens = 48 }).token_ids != reference_red)
            {
                throw std::runtime_error("Prepared chat retained the caller's mutable pixels");
            }
            red.setTo(cv::Scalar(255, 0, 0));
            images[0]   = rgb;
            auto result = model.generate(chat, { .max_new_tokens = 48 });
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

            auto prepared_image = model.prepare_chat(chat, images);
            if (model.generate(*prepared_image, { .max_new_tokens = 48 }).token_ids != result.token_ids)
            {
                throw std::runtime_error("Prepared chat lost the supplied encoded image");
            }

            images[0]          = red;
            const auto swapped = model.generate(chat, options);
            if (reference_red.empty() || swapped.token_ids != reference_red)
            {
                throw std::runtime_error("Image swap changed the output from a cold run");
            }
            // The pinned fixture has a reusable prefill block before the first image.
            if (model_dir.filename() == simaai::llima::test::DefaultVlmModelName
                && swapped.performance.cached_prompt_tokens == 0)
            {
                throw std::runtime_error("Image swap discarded the matching text prefix");
            }
            std::cout << "LLIMA_VLM image_swap_cached_tokens=" << swapped.performance.cached_prompt_tokens << '\n';
            images[0] = encoded.front();
            if (model.generate(chat, options).token_ids != result.token_ids)
            {
                throw std::runtime_error("Alternating images corrupted encoded-image reuse");
            }

            auto pair_chat = model.create_chat();
            pair_chat.add_image(image);
            pair_chat.add_image(image);
            pair_chat.add_query("Describe these images in a short phrase.");
            const std::vector<cv::Mat> originals { rgb, red };
            const auto workspace_bytes = model.get_workspace_memory_bytes();
            auto invalid_options       = options;
            invalid_options.cache_id   = "mismatched-images";
            const bool rejected_count =
                simaai::llima::test::throws<std::invalid_argument>([&] { model.generate(pair_chat, invalid_options); });
            if (!rejected_count || model.get_workspace_memory_bytes() != workspace_bytes
                || model.get_cache_count() != 1)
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
            const auto pair_result    = model.generate(pair_chat, pair_options);
            const auto pair_reference = pair_result.token_ids;
            // The text alone is far shorter than the tokens of the two images.
            const auto config           = nlohmann::json::parse(std::ifstream(model_dir / "devkit/vlm_config.json"));
            const auto tokens_per_image = config.at("mm_cfg").at("mm_tokens_per_image").get<size_t>();
            if (pair_result.performance.prompt_tokens <= originals.size() * tokens_per_image)
            {
                throw std::runtime_error("The prompt count leaves out image tokens");
            }
            ordered[0] = rgb;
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

            response = simaai::llima::test::trim(result.text);
            if (response.empty()) { throw std::runtime_error("Vision generation returned empty text"); }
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
