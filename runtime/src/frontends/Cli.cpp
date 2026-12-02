#include <cstdlib>
#include <cstring>
#include <iostream>

#include "ReasoningParser.hpp"
#include "Utils.hpp"
#include "frontends/Cli.hpp"


namespace simaai::llima
{


    const std::string Cli::Commands = R"(
add image <fn>     : add an image.
set system <prompt>: set system prompt.
clear system       : clear system prompt, chat history and images.
clear history      : clear prompts, responses and images; keep system prompt.
print history      : print chat history.
set audio <fn>     : set the audio file to be transcribed as query.
set language <lang>: set transcription language; omit <lang> or use auto to detect it.
set lora           : set the model to use LoRA weights from a npy_files folder.
unset lora         : revert LoRA model to baseline model.
enable-thinking    : enable thinking mode and clear chat history.
disable-thinking   : disable thinking mode and clear chat history.
set effort <level> : set reasoning effort to low, medium or high (gpt-oss).
quit               : quit.
help               : print this page.
)";


    Cli::Cli(
        const std::filesystem::path&         vlm_model_path,
        std::optional<std::filesystem::path> whisper_model_path,
        std::optional<std::filesystem::path> draft_model_path,
        std::optional<std::string>           system_prompt,
        std::optional<std::string>           chat_template) :
        m_VisionLanguageModelPtr(
            std::make_unique<VisionLanguageModel>(vlm_model_path, ModelOptions { .SystemPrompt = system_prompt, .ChatTemplate = chat_template }))
    {
        if (s_SingletonPtr)
        {
            throw std::runtime_error("Only one CLI instance can be created");
        }
        s_SingletonPtr = this;

        if (whisper_model_path.has_value())
        {
            m_WhisperModelPtr = std::make_unique<WhisperModel>(whisper_model_path.value());
            m_WhisperModelPtr->SetPerformanceSummaryEnabled(true);
        }

        if (draft_model_path.has_value())
        {
            m_VisionLanguageDraftModelPtr = std::make_unique<VisionLanguageModel>(
                draft_model_path.value(),
                ModelOptions { .SystemPrompt = std::move(system_prompt),
                               .ChatTemplate = std::move(chat_template) });
            // Hand the draft to the target so VLM::run_model dispatches to
            // speculative decoding automatically.
            m_VisionLanguageModelPtr->SetDraftVlm(m_VisionLanguageDraftModelPtr.get());
        }

        auto llima_logger = spdlog::get("llima");
        m_Logger          = llima_logger ? llima_logger->clone("CLI") : spdlog::default_logger();

        struct sigaction new_sigint_action;
        new_sigint_action.sa_handler = [](int sig) {
            assert(sig == SIGINT);
            if (s_SingletonPtr)
            {
                s_SingletonPtr->Stop();
            }
        };
        sigemptyset(&new_sigint_action.sa_mask);
        new_sigint_action.sa_flags = 0;
        sigaction(SIGINT, &new_sigint_action, &s_OldSigintAction);
    }


    Cli::~Cli()
    {
        Stop();
        sigaction(SIGINT, &s_OldSigintAction, nullptr);
    }


    void Cli::Run()
    {
        std::string language        = "en";
        auto        chat            = m_VisionLanguageModelPtr->CreateChat();
        const bool  highlight_draft = []() {
            const char* value = std::getenv("SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT");
            return value != nullptr && (std::strcmp(value, "true") == 0 || std::strcmp(value, "1") == 0);
        }();
        std::string     command;
        ReadlineSupport readline_support;
        while (true)
        {
            auto maybe_command = ReadlineSupport::ReadLine(">>> ");
            if (!maybe_command)
            {
                break;
            }
            std::string command = std::move(*maybe_command);
            readline_support.AddToHistory(command);

            if (command == "quit")
            {
                break;
            }
            else if (command == "help")
            {
                std::cout << Commands << '\n';
                continue;
            }
            else if (command.starts_with("set lora "))
            {
                constexpr auto pos       = std::string("set lora ").length();
                std::string    lora_name = command.substr(pos);
                try
                {
                    m_VisionLanguageModelPtr->SetReloc(lora_name);
                    chat.ClearHistory();
                    std::cout << "Set LoRA and cleared chat history" << '\n';
                }
                catch (const std::exception& ex)
                {
                    std::cout << "Failed to set LoRA: " << ex.what() << '\n';
                }
                continue;
            }
            else if (command == "unset lora")
            {
                m_VisionLanguageModelPtr->UnsetReloc();
                chat.ClearHistory();
                std::cout << "Un-set LoRA and cleared chat history" << '\n';
                continue;
            }
            else if (command == "enable-thinking")
            {
                if (GetReasoningFormatForModel(m_VisionLanguageModelPtr->GetModelType())
                    == ReasoningFormat::None)
                {
                    std::cout << "Thinking is not supported for this model." << '\n';
                    continue;
                }
                chat.SetEnableThinking(true);
                chat.ClearHistory();
                std::cout << "Enabled thinking and cleared chat history." << '\n';
                continue;
            }
            else if (command == "disable-thinking")
            {
                chat.SetEnableThinking(false);
                chat.ClearHistory();
                std::cout << "Disabled thinking and cleared chat history." << '\n';
                continue;
            }
            else if (command.starts_with("set effort "))
            {
                constexpr auto pos    = std::string("set effort ").length();
                std::string    effort = command.substr(pos);
                if (effort != "low" && effort != "medium" && effort != "high")
                {
                    std::cout << "Reasoning effort must be low, medium or high." << '\n';
                    continue;
                }
                chat.SetReasoningEffort(effort);
                chat.ClearHistory();
                std::cout << "Set reasoning effort to " << effort << " and cleared chat history."
                          << '\n';
                continue;
            }
            else if (command == "set language")
            {
                language.clear();
                continue;
            }
            else if (command.starts_with("set language "))
            {
                constexpr auto pos = std::string("set language ").length();
                language           = command.substr(pos);
                continue;
            }
            else if (command.starts_with("add image "))
            {
                constexpr auto        pos             = std::string("add image ").length();
                std::filesystem::path image_file_name = command.substr(pos);
                if (!m_VisionLanguageModelPtr->SupportsImage())
                {
                    std::cout << "Inference with image is not supported." << '\n';
                }
                else if (!std::filesystem::is_regular_file(image_file_name))
                {
                    std::cout << "Image file not found: " << image_file_name << '\n';
                }
                else
                {
                    chat.AddImage(image_file_name);
                }
                continue;
            }
            else if (command == "clear image")
            {
                std::cout << "The clear image command is not supported; use clear history instead."
                          << '\n';
                continue;
            }
            else if (command.starts_with("set system "))
            {
                constexpr auto pos = std::string("set system ").length();
                chat.SetSystemPrompt(command.substr(pos));
                std::cout << "Set system message and cleared chat history." << '\n';
                continue;
            }
            else if (command == "clear system")
            {
                chat.ClearSystemPrompt();
                std::cout << "Cleared system message and chat history." << '\n';
                continue;
            }
            else if (command == "clear history")
            {
                chat.ClearHistory();
                std::cout << "Cleared chat history." << '\n';
                continue;
            }
            else if (command == "print history")
            {
                chat.PrintHistory();
                continue;
            }
            else if (command.starts_with("set audio "))
            {
                constexpr auto        pos             = std::string("set audio ").length();
                std::filesystem::path audio_file_name = command.substr(pos);
                if (!m_WhisperModelPtr)
                {
                    std::cout << "Audio model not available." << '\n';
                    continue;
                }
                else if (!std::filesystem::is_regular_file(audio_file_name))
                {
                    std::cout << "Audio file not found: " << audio_file_name << '\n';
                    continue;
                }
                std::cout << "Transcribed query: " << std::flush;
                TranscriptionOptions options;
                options.Language       = language;
                options.Callbacks.Text = [](const std::string& text, bool stream_end, bool) {
                    std::cout << text << std::flush;
                    if (stream_end)
                    {
                        std::cout << '\n';
                    }
                };
                auto result = m_WhisperModelPtr->Transcribe(audio_file_name, options);
                if (result.Finish == FinishReason::Cancelled)
                {
                    std::cout << "Transcription interrupted." << '\n';
                    continue;
                }
                chat.AddQuery(result.Text);
            }
            else
            {
                std::cout << "Query: " << command << '\n';
                chat.AddQuery(command);
            }
            ReasoningStreamParser reasoning_parser(
                GetReasoningFormatForModel(m_VisionLanguageModelPtr->GetModelType()),
                chat.IsThinkingEnabled());
            std::string final_response;
            bool        saw_reasoning = false;
            bool        saw_content   = false;

            const auto print_text = [&](const std::string& text, bool from_draft) {
                if (from_draft && highlight_draft && !text.empty())
                {
                    std::cout << "\033[32m" << text << "\033[0m";
                }
                else
                {
                    std::cout << text;
                }
                std::cout << std::flush;
            };

            GenerationOptions options;
            options.PerformanceSummary = true;
            options.Callbacks.Text     = [&](const std::string& text, bool stream_end, bool from_draft) {
                for (auto& event : reasoning_parser.Add(text, stream_end, from_draft))
                {
                    if (event.Reasoning)
                    {
                        if (!saw_reasoning)
                        {
                            std::cout << "Thinking:\n";
                            saw_reasoning = true;
                        }
                        print_text(event.Text, event.FromDraft);
                        continue;
                    }

                    if (!saw_content)
                    {
                        std::cout << (saw_reasoning ? "\nAnswer:\n" : "Assistant: ");
                        saw_content = true;
                    }
                    final_response += event.Text;
                    print_text(event.Text, event.FromDraft);
                }
                if (stream_end)
                {
                    if (!saw_reasoning && !saw_content)
                    {
                        std::cout << "Assistant: ";
                    }
                    std::cout << '\n';
                }
            };
            const auto response = m_VisionLanguageModelPtr->Generate(chat, options);
            if (response.Finish != FinishReason::Cancelled)
            {
                auto answer = Trim(std::move(final_response));
                if (answer.empty())
                {
                    chat.ClearHistory();
                    std::cout << "No final answer generated. Cleared chat history." << '\n';
                }
                else
                {
                    chat.AddResponse(std::move(answer));
                }
            }
            else
            {
                chat.ClearHistory();
                std::cout << '\n'
                          << "User interrupt received. Cleared chat history." << '\n'
                          << "Type quit to quit." << '\n';
            }
        }
    }


    void Cli::Stop()
    {
        m_VisionLanguageModelPtr->StopModel();
    }

} // namespace simaai::llima
