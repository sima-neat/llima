#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/common.h>

#include "LanguageModelTestAccess.hpp"
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_VLM_MODEL";

    void check_merged_generation(simaai::llima::VisionLanguageModel& model,
                                 const simaai::llima::Chat& chat,
                                 const cv::Mat& rgb,
                                 const cv::Mat& red,
                                 simaai::llima::GenerationTrace* draft_trace)
    {
        using namespace simaai::llima;
        using test::require;
        model.clear_caches();
        auto text = model.create_chat();
        text.add_query("List the first ten prime numbers.");
        const auto text_reference = model.generate(text, { .max_new_tokens = 20 }).token_ids;
        model.set_image_token_merge(0.25);
        const auto encoded = model.encode_images(std::span(&rgb, 1));
        std::vector<ImageInput> images { encoded.front() };
        GenerationOptions options { .max_new_tokens = 20, .stop_token_ids = std::set<uint32_t> {}, .images = images };
        model.clear_caches();
        const auto reference = model.generate(chat, options);
        require(reference.token_ids.size() == 20 && reference.performance.cached_prompt_tokens == 0,
                "Expected a cold merged prompt with 20 generated tokens");
        const auto accepted = reference.performance.accepted_draft_tokens;
        require(draft_trace ? accepted.value_or(0) > 0 : !accepted.has_value(),
                "Unexpected draft acceptance for merged images");

        images.front()     = red;
        const auto swapped = model.generate(chat, options);
        require(swapped.performance.cached_prompt_tokens > 0 && swapped.token_ids != reference.token_ids,
                "Image swap should reuse the text prefix and replace the image");
        model.clear_caches();
        require(model.generate(chat, options).token_ids == swapped.token_ids, "Image swap differs from cold prefill");
        images.front()  = rgb;
        const auto warm = model.generate(chat, options);
        require(warm.performance.cached_prompt_tokens > 0 && warm.token_ids == reference.token_ids
                    && warm.performance.accepted_draft_tokens == accepted,
                "Merged prompt reuse changed output or draft acceptance");

        auto prepared = model.prepare_chat(chat, { encoded.front() });
        model.set_image_token_merge(0.5);
        images.front() = encoded.front();
        test::require_throws<std::invalid_argument>([&] { model.generate(chat, options); },
                                                    "Reused an image encoded at another fraction");
        images.front() = rgb;
        require(model.generate(chat, options).token_ids.size() == 20, "Half-size image generation failed");
        auto replay_options   = options;
        replay_options.images = {};
        require(model.generate(*prepared, replay_options).token_ids == reference.token_ids,
                "Prepared prompt lost its original merge fraction");
        if (draft_trace)
        {
            model.set_image_token_merge(0.25);
            std::stop_source stop;
            draft_trace->cancel_at("DFlash target verification completed", stop);
            auto cancelled     = options;
            cancelled.stop     = stop.get_token();
            cancelled.cache_id = "interrupted";
            require(model.generate(chat, cancelled).finish == FinishReason::Cancelled && stop.stop_requested(),
                    "Merged DFlash verification did not cancel");
            require(model.get_cache_count() == 1, "Cancelled verification retained a new cache slot");
            const auto retry = model.generate(chat, options);
            require(retry.performance.cached_prompt_tokens > 0 && retry.token_ids == reference.token_ids
                        && retry.performance.accepted_draft_tokens == accepted,
                    "DFlash recovery changed merged output or acceptance");
        }
        require(model.generate(text, { .max_new_tokens = 20 }).token_ids == text_reference,
                "Text positions were not restored after image generation");
        model.set_image_token_merge(0.0);
        std::cout << "LLIMA_VLM merged_cached_tokens=" << warm.performance.cached_prompt_tokens
                  << " accepted_draft_tokens=" << accepted.value_or(0) << '\n';
    }

} // namespace

int main(int argc, char** argv)
{
    try
    {
        // The speculative test launcher passes the resolved target and draft directories.
        if (argc != 1 && argc != 3) { throw std::invalid_argument("Expected no arguments or target and draft paths"); }
        const bool speculative = argc == 3;
        const std::filesystem::path model_dir =
            speculative ? std::filesystem::path(argv[1]) :
                          simaai::llima::test::resolve_model_dir(ModelEnv, simaai::llima::test::DefaultVlmModelName,
                                                                 "LLiMa VLM", "devkit/vlm_config.json");
        const std::filesystem::path image = simaai::llima::test::resolve_asset("sjc.jpg");
        std::cout << "LLIMA_VLM model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_VLM image=" << image << '\n';

        simaai::llima::test::Connection connection("/tmp/sima_lmm_vision_generation_test.log", spdlog::level::info);

        std::string response;
        {
            const auto trace = speculative ? simaai::llima::GenerationTrace::install(spdlog::level::debug) : nullptr;
            simaai::llima::VisionLanguageModel model(model_dir, { .max_cache_slots = speculative ? 2u : 1u });
            std::unique_ptr<simaai::llima::VisionLanguageModel> draft;
            if (speculative)
            {
                draft = std::make_unique<simaai::llima::VisionLanguageModel>(argv[2]);
                model.set_image_token_merge(0.25);
                model.set_draft_vlm(draft.get());
                model.set_image_token_merge(0.0);
            }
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

            response = simaai::llima::test::trim(result.text);
            if (response.empty()) { throw std::runtime_error("Vision generation returned empty text"); }
            if (model.get_model_type() == "vlm-qwen3_5")
            {
                check_merged_generation(model, chat, rgb, red, trace.get());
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
