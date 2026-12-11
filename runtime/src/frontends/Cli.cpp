#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "ReasoningParser.hpp"
#include "Utils.hpp"
#include "frontends/Cli.hpp"


namespace simaai::llima
{


    const std::string Cli::Commands = R"(
add image <fn>     : add an image.
add audio <fn>     : attach audio to the next Gemma 4 query.
set system <prompt>: set system prompt.
clear system       : clear system prompt, chat history and images.
clear history      : clear prompts, responses and images; keep system prompt.
print history      : print chat history.
set audio <fn>     : set the audio file to be transcribed as query.
set language <lang>: set transcription language; omit <lang> or use auto to detect it.
set prompt <text>  : set transcription context such as domain terms; omit <text> to clear it.
set lora           : set the model to use LoRA weights from a npy_files folder.
unset lora         : revert LoRA model to baseline model.
enable-thinking    : enable thinking mode and clear chat history.
disable-thinking   : disable thinking mode and clear chat history.
set effort <level> : set reasoning effort to low, medium or high (gpt-oss).
quit               : quit.
help               : print this page.
)";


    Cli::Cli(const std::filesystem::path& vlm_model_path,
             std::optional<std::filesystem::path> whisper_model_path,
             std::optional<std::filesystem::path> draft_model_path,
             std::optional<std::string> system_prompt,
             std::optional<std::string> chat_template,
             std::optional<std::string> stt_prompt) :
        instance_("CLI"),
        models_(vlm_model_path,
                draft_model_path,
                whisper_model_path,
                ModelOptions { .system_prompt = std::move(system_prompt), .chat_template = std::move(chat_template) }),
        default_stt_prompt_(stt_prompt.value_or("")), sigint_(*this)
    {
        if (!default_stt_prompt_.empty() && !models_.whisper)
        {
            throw std::invalid_argument("stt_prompt requires a Whisper model");
        }
        if (models_.whisper)
        {
            models_.whisper->validate_prompt(default_stt_prompt_);
            models_.whisper->set_performance_summary_enabled(true);
        }
    }


    Cli::~Cli()
    {
        stop();
    }


    void Cli::run()
    {
        std::string language       = "en";
        std::string stt_prompt     = default_stt_prompt_;
        auto chat                  = models_.target->create_chat();
        const bool highlight_draft = []() {
            const char* value = std::getenv("SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT");
            return value != nullptr && (std::strcmp(value, "true") == 0 || std::strcmp(value, "1") == 0);
        }();
        std::string command;
        ReadlineSupport readline_support;
        while (true)
        {
            auto maybe_command = ReadlineSupport::read_line(">>> ");
            if (!maybe_command) { break; }
            std::string command = std::move(*maybe_command);
            readline_support.add_to_history(command);

            if (command == "quit") { break; }
            else if (command == "help")
            {
                std::cout << Commands << '\n';
                continue;
            }
            else if (command.starts_with("set lora "))
            {
                constexpr auto pos    = std::string("set lora ").length();
                std::string lora_name = command.substr(pos);
                try
                {
                    models_.target->set_reloc(lora_name);
                    chat.clear_history();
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
                models_.target->unset_reloc();
                chat.clear_history();
                std::cout << "Un-set LoRA and cleared chat history" << '\n';
                continue;
            }
            else if (command == "enable-thinking")
            {
                if (get_reasoning_format_for_model(models_.target->get_model_type()) == ReasoningFormat::None)
                {
                    std::cout << "Thinking is not supported for this model." << '\n';
                    continue;
                }
                chat.set_enable_thinking(true);
                chat.clear_history();
                std::cout << "Enabled thinking and cleared chat history." << '\n';
                continue;
            }
            else if (command == "disable-thinking")
            {
                chat.set_enable_thinking(false);
                chat.clear_history();
                std::cout << "Disabled thinking and cleared chat history." << '\n';
                continue;
            }
            else if (command.starts_with("set effort "))
            {
                constexpr auto pos = std::string("set effort ").length();
                std::string effort = command.substr(pos);
                if (effort != "low" && effort != "medium" && effort != "high")
                {
                    std::cout << "Reasoning effort must be low, medium or high." << '\n';
                    continue;
                }
                chat.set_reasoning_effort(effort);
                chat.clear_history();
                std::cout << "Set reasoning effort to " << effort << " and cleared chat history." << '\n';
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
            else if (command == "set prompt")
            {
                stt_prompt.clear();
                continue;
            }
            else if (command.starts_with("set prompt "))
            {
                constexpr auto pos = std::string("set prompt ").length();
                auto prompt        = command.substr(pos);
                try
                {
                    if (models_.whisper) { models_.whisper->validate_prompt(prompt); }
                }
                catch (const std::invalid_argument& ex)
                {
                    std::cout << "Invalid prompt: " << ex.what() << '\n';
                    continue;
                }
                stt_prompt = std::move(prompt);
                continue;
            }
            else if (command.starts_with("add image "))
            {
                constexpr auto pos                    = std::string("add image ").length();
                std::filesystem::path image_file_name = command.substr(pos);
                if (!models_.target->supports_image())
                {
                    std::cout << "Inference with image is not supported." << '\n';
                }
                else if (!std::filesystem::is_regular_file(image_file_name))
                {
                    std::cout << "Image file not found: " << image_file_name << '\n';
                }
                else { chat.add_image(image_file_name); }
                continue;
            }
            else if (command.starts_with("add audio "))
            {
                const auto path = std::filesystem::path(command.substr(sizeof("add audio ") - 1));
                if (!models_.target->supports_audio()) { std::cout << "This model has no audio frontend." << '\n'; }
                else if (!std::filesystem::is_regular_file(path))
                {
                    std::cout << "Audio file not found: " << path << '\n';
                }
                else { chat.add_audio(path); }
                continue;
            }
            else if (command == "clear image")
            {
                std::cout << "The clear image command is not supported; use clear history instead." << '\n';
                continue;
            }
            else if (command.starts_with("set system "))
            {
                constexpr auto pos = std::string("set system ").length();
                chat.set_system_prompt(command.substr(pos));
                std::cout << "Set system message and cleared chat history." << '\n';
                continue;
            }
            else if (command == "clear system")
            {
                chat.clear_system_prompt();
                std::cout << "Cleared system message and chat history." << '\n';
                continue;
            }
            else if (command == "clear history")
            {
                chat.clear_history();
                std::cout << "Cleared chat history." << '\n';
                continue;
            }
            else if (command == "print history")
            {
                chat.print_history();
                continue;
            }
            else if (command.starts_with("set audio "))
            {
                constexpr auto pos                    = std::string("set audio ").length();
                std::filesystem::path audio_file_name = command.substr(pos);
                if (!models_.whisper)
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
                options.language       = language;
                options.prompt         = stt_prompt;
                options.callbacks.text = [](const std::string& text, bool stream_end, bool) {
                    std::cout << text << std::flush;
                    if (stream_end) { std::cout << '\n'; }
                };
                WhisperModel::TranscriptionResult result;
                try
                {
                    result = models_.whisper->transcribe(audio_file_name, options);
                }
                catch (const std::exception& ex)
                {
                    std::cout << '\n' << "Transcription failed: " << ex.what() << '\n';
                    continue;
                }
                if (result.finish == FinishReason::Cancelled)
                {
                    std::cout << "Transcription interrupted." << '\n';
                    continue;
                }
                chat.add_query(result.text);
            }
            else
            {
                std::cout << "Query: " << command << '\n';
                chat.add_query(command);
            }
            ReasoningStreamParser reasoning_parser(get_reasoning_format_for_model(models_.target->get_model_type()),
                                                   chat.is_thinking_enabled());
            std::string final_response;
            bool saw_reasoning = false;
            bool saw_content   = false;

            const auto print_text = [&](const std::string& text, bool from_draft) {
                if (from_draft && highlight_draft && !text.empty()) { std::cout << "\033[32m" << text << "\033[0m"; }
                else { std::cout << text; }
                std::cout << std::flush;
            };

            GenerationOptions options;
            options.performance_summary = true;
            options.callbacks.text      = [&](const std::string& text, bool stream_end, bool from_draft) {
                for (auto& event : reasoning_parser.add(text, stream_end, from_draft))
                {
                    if (event.reasoning)
                    {
                        if (!saw_reasoning)
                        {
                            std::cout << "Thinking:\n";
                            saw_reasoning = true;
                        }
                        print_text(event.text, event.from_draft);
                        continue;
                    }

                    if (!saw_content)
                    {
                        std::cout << (saw_reasoning ? "\nAnswer:\n" : "Assistant: ");
                        saw_content = true;
                    }
                    final_response += event.text;
                    print_text(event.text, event.from_draft);
                }
                if (stream_end)
                {
                    if (!saw_reasoning && !saw_content) { std::cout << "Assistant: "; }
                    std::cout << '\n';
                }
            };
            ChatResult response;
            try
            {
                response = models_.target->generate(chat, options);
            }
            catch (const std::invalid_argument& error)
            {
                chat.clear_history();
                std::cout << "Invalid input: " << error.what() << ". Cleared chat history." << '\n';
                continue;
            }
            if (response.finish != FinishReason::Cancelled)
            {
                auto answer = trim(std::move(final_response));
                if (answer.empty())
                {
                    chat.clear_history();
                    std::cout << "No final answer generated. Cleared chat history." << '\n';
                }
                else { chat.add_response(std::move(answer)); }
            }
            else
            {
                chat.clear_history();
                std::cout << '\n'
                          << "User interrupt received. Cleared chat history." << '\n'
                          << "Type quit to quit." << '\n';
            }
        }
    }


    void Cli::stop()
    {
        models_.target->stop_model();
    }

} // namespace simaai::llima
