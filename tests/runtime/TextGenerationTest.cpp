#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "Setup.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv     = "SIMA_TEST_LLIMA_TEXT_MODEL";
    constexpr const char* ExpectedText = "The capital of Germany is Berlin.";

} // namespace

int main()
{
    bool connected = false;
    try
    {
        const std::filesystem::path model_dir =
            simaai::llima::test::ResolveModelDir(
                ModelEnv,
                simaai::llima::test::DefaultTextModelName,
                "LLiMa text",
                "devkit/vlm_config.json");
        std::cout << "LLIMA_LLM model_dir=" << model_dir << '\n';

        simaai::llima::Connect(
            {},
            "/tmp/sima_lmm_text_generation_test.log",
            spdlog::level::info);
        connected = true;

        std::string response;
        {
            simaai::llima::VisionLanguageModel model(model_dir);
            if (model.SupportsImage())
            {
                throw std::runtime_error("Text-only model unexpectedly supports images");
            }

            auto chat = model.CreateChat();
            chat.SetSystemPrompt("You are concise.");
            chat.AddQuery("What is the capital of Germany?");
            auto result = model.Generate(chat, { .MaxNewTokens = 24 });
            if (result.Finish == simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("Text generation was interrupted");
            }
            response = simaai::llima::test::Trim(result.Text);
        }

        simaai::llima::Disconnect();
        connected = false;

        std::cout << "LLIMA_LLM text=" << response << '\n';
        if (response != ExpectedText)
        {
            throw std::runtime_error(
                "Unexpected generated text: " + response);
        }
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
        std::cerr << "Text generation test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "Text generation test passed\n";
    return 0;
}
