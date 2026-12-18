#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv     = "SIMA_TEST_LLIMA_TEXT_MODEL";
    constexpr const char* ExpectedText = "The capital of Germany is Berlin.";

} // namespace

int main()
{
    try
    {
        const std::filesystem::path model_dir = simaai::llima::test::resolve_model_dir(
            ModelEnv, simaai::llima::test::DefaultTextModelName, "LLiMa text", "devkit/vlm_config.json");
        std::cout << "LLIMA_LLM model_dir=" << model_dir << '\n';

        simaai::llima::test::Connection connection("/tmp/sima_lmm_text_generation_test.log", spdlog::level::info);

        std::string response;
        {
            simaai::llima::VisionLanguageModel model(model_dir);
            if (model.supports_image()) { throw std::runtime_error("Text-only model unexpectedly supports images"); }

            auto chat = model.create_chat();
            chat.set_system_prompt("You are concise.");
            chat.add_query("What is the capital of Germany?");
            using Json = nlohmann::ordered_json;
            for (const auto& part : { Json { { "text", "hi" } }, Json { { "type", 7 } } })
            {
                simaai::llima::test::require_throws<std::invalid_argument>(
                    [&] {
                        chat.set_messages(
                            Json::array({ { { "role", "user" }, { "content", Json::array({ part }) } } }));
                    },
                    "Chat accepted a content item without a string type");
            }
            auto prepared = model.prepare_chat(chat);
            chat.update_last_query("What is the capital of France?");
            auto result = model.generate(*prepared, { .max_new_tokens = 24 });
            simaai::llima::test::require_throws<std::invalid_argument>([&] { model.generate(*prepared); },
                                                                       "Prepared chat ran a second time");
            if (result.finish == simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("Text generation was interrupted");
            }
            response = simaai::llima::test::trim(result.text);
        }

        connection.close();

        std::cout << "LLIMA_LLM text=" << response << '\n';
        if (response != ExpectedText) { throw std::runtime_error("Unexpected generated text: " + response); }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Text generation test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Text generation test passed\n";
    return 0;
}
