#include <fstream>
#include <utility>
#include <variant>
#include <vector>

#include "frontends/Web.hpp"

#include <fmt/chrono.h>
#include <nlohmann/json.hpp>


#include "ReasoningParser.hpp"
#include "ToolCallParser.hpp"
#include "Utils.hpp"


namespace simaai::llima
{

    namespace
    {
        nlohmann::json MakeCancellationError()
        {
            return { { "error", { { "message", "Request was interrupted" }, { "type", "request_cancelled" } } } };
        }
    } // namespace


    namespace
    {
        std::string GetIsoTimestamp()
        {
            auto now = std::chrono::system_clock::now();
            return fmt::format("{:%FT%T%z}", now);
        }
    } // namespace

    Web::Web(
        const std::filesystem::path&         vlm_model_path,
        std::optional<std::filesystem::path> whisper_model_path,
        std::optional<std::filesystem::path> draft_model_path,
        std::optional<std::string>           system_prompt,
        std::optional<std::string>           chat_template,
        bool                                 enable_thinking) :
        m_VisionLanguageModelPtr(
            std::make_unique<VisionLanguageModel>(vlm_model_path, ModelOptions { .SystemPrompt = system_prompt, .ChatTemplate = chat_template })),
        m_EnableThinking(enable_thinking)
    {
        if (s_SingletonPtr)
        {
            throw std::runtime_error("Only one WEB instance can be created");
        }
        s_SingletonPtr = this;

        if (whisper_model_path.has_value())
        {
            m_WhisperModelPtr = std::make_unique<WhisperModel>(whisper_model_path.value());
        }

        if (draft_model_path.has_value())
        {
            m_VisionLanguageDraftModelPtr = std::make_unique<VisionLanguageModel>(
                draft_model_path.value(),
                ModelOptions { .SystemPrompt = std::move(system_prompt),
                               .ChatTemplate = std::move(chat_template) });
            m_VisionLanguageModelPtr->SetDraftVlm(m_VisionLanguageDraftModelPtr.get());
        }

        auto llima_logger = spdlog::get("llima");
        m_Logger          = llima_logger ? llima_logger->clone("WEB") : spdlog::default_logger();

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


    Web::~Web()
    {
        Stop();
        if (std::filesystem::is_regular_file(AudioFileName))
        {
            std::filesystem::remove(AudioFileName);
        }
        sigaction(SIGINT, &s_OldSigintAction, nullptr);
    }


    void Web::Run()
    {
        m_HttpServer.Post(
            "/stop",
            [this](const httplib::Request& req, httplib::Response& res) {
                this->HandleStop(req, res);
            });

        m_HttpServer.Post(
            "/set_lora",
            [this](const httplib::Request& req, httplib::Response& res) {
                this->HandleSetLora(req, res);
            });

        m_HttpServer.Post(
            "/unset_lora",
            [this](const httplib::Request& req, httplib::Response& res) {
                this->HandleUnsetLora(req, res);
            });

        // OpenAI protocol
        auto openai_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->HandleChatCompletions(req, res, ChatProtocol::OpenAI);
        };
        m_HttpServer.Post("/v1/chat/completions", openai_handler);
        m_HttpServer.Post("/v1/completions", openai_handler);

        // Ollama protocol
        auto ollama_chat_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->HandleChatCompletions(req, res, ChatProtocol::OllamaChat);
        };
        auto ollama_generate_handler = [this](
                                           const httplib::Request& req,
                                           httplib::Response&      res) {
            this->HandleChatCompletions(req, res, ChatProtocol::OllamaGenerate);
        };
        m_HttpServer.Post("/api/chat", ollama_chat_handler);
        m_HttpServer.Post("/api/generate", ollama_generate_handler);

        // Audio transcription endpoints (OpenAI compatible)
        auto audio_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->HandleAudioTranscriptions(req, res, "transcribe");
        };
        auto audio_translation_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->HandleAudioTranscriptions(req, res, "translate");
        };
        m_HttpServer.Post("/v1/audio/transcriptions", audio_handler);
        m_HttpServer.Post("/audio/transcriptions", audio_handler); // Alternative route without /v1
        m_HttpServer.Post("/v1/audio/translations", audio_translation_handler);
        m_HttpServer.Post("/audio/translations", audio_translation_handler);

        auto cors_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->SetCorsHeaders(res);
            res.status = 200;
        };

        m_HttpServer.Options("/v1/chat/completions", cors_handler);
        m_HttpServer.Options("/api/chat", cors_handler);
        m_HttpServer.Options("/api/generate", cors_handler);
        m_HttpServer.Options("/v1/chat", cors_handler);
        m_HttpServer.Options("/v1/audio/transcriptions", cors_handler);
        m_HttpServer.Options("/audio/transcriptions", cors_handler);
        m_HttpServer.Options("/v1/audio/translations", cors_handler);
        m_HttpServer.Options("/audio/translations", cors_handler);
        m_HttpServer.Options("/stop", cors_handler);

        auto msg = fmt::format("Starting the HTTP server and listening on port {}", ServerPort);
        m_Logger->info(msg);
        std::cout << msg << '\n'
                  << std::flush;
        m_HttpServer.listen("0.0.0.0", ServerPort);
    }


    void Web::Stop()
    {
        m_Logger->info("User interrupt received. Stopping the HTTP server.");
        m_HttpServer.stop();
    }


    std::stop_token Web::BeginChat()
    {
        std::stop_source next;
        auto             token = next.get_token();
        {
            std::lock_guard lock(m_StopMutex);
            m_ChatStop.swap(next);
        }
        next.request_stop();
        return token;
    }

    void Web::StopChat()
    {
        std::stop_source current { std::nostopstate };
        {
            std::lock_guard lock(m_StopMutex);
            current = m_ChatStop;
        }
        current.request_stop();
    }

    ChatResult Web::RunChat(const Chat& chat, const GenerationOptions& options)
    {
        std::lock_guard lock(m_GenerationMutex);
        return m_VisionLanguageModelPtr->Generate(chat, options);
    }

    void Web::HandleStop(const httplib::Request& req, httplib::Response& res)
    {
        SetCorsHeaders(res);

        StopChat();

        // Send response immediately
        res.status = 200;
        m_Logger->info("Chat stop requested.");
    }

    void Web::SetCorsHeaders(httplib::Response& res)
    {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
    }

    nlohmann::ordered_json Web::ParseEndpointMessages(const nlohmann::json& messages)
    {
        nlohmann::ordered_json internal_messages = nlohmann::ordered_json::array();

        for (const auto& msg : messages)
        {
            nlohmann::ordered_json internal_msg;
            internal_msg["role"] = msg.value("role", "user");

            // Handle Ollama's images array format first
            bool has_ollama_images = msg.contains("images") && msg["images"].is_array();

            // Prepare content array (may be from content field or constructed from text + images)
            nlohmann::ordered_json internal_content = nlohmann::ordered_json::array();

            if (msg.contains("content"))
            {
                if (msg["content"].is_string())
                {
                    // Simple text content
                    if (has_ollama_images)
                    {
                        // Need to convert to array format to include images
                        internal_content.push_back({ { "type", "text" }, { "text", msg["content"] } });
                    }
                    else
                    {
                        // Just text, no images. Set content and fall through so that
                        // tool_calls / tool_call_id preservation below still runs.
                        internal_msg["content"] = msg["content"];
                    }
                }
                else if (msg["content"].is_array())
                {
                    // OpenAI array format:
                    // [{"type": "text", "text": "..."}, {"type": "image_url", ...}]
                    for (const auto& item : msg["content"])
                    {
                        std::string type = item.value("type", "");

                        if (type == "image_url")
                        {
                            // OpenAI standard format:
                            // {"type": "image_url", "image_url": {"url": "data:..."}}
                            std::string url = item["image_url"].value("url", "");
                            internal_content.push_back({ { "type", "image" }, { "image", url } });
                        }
                        else if (type == "image" && item.contains("image"))
                        {
                            // Internal format: {"type": "image", "image": "data:..."}
                            internal_content.push_back(nlohmann::ordered_json(item));
                        }
                        else
                        {
                            // Other types (text, etc.) - pass through as-is
                            internal_content.push_back(nlohmann::ordered_json(item));
                        }
                    }
                }
            }

            // Handle Ollama's images array: convert base64 to data URI
            if (has_ollama_images)
            {
                for (const auto& image_data : msg["images"])
                {
                    if (image_data.is_string())
                    {
                        std::string base64_data = image_data.get<std::string>();
                        // Ollama sends raw base64, convert to data URI
                        // Default to JPEG, though we could try to detect format
                        std::string data_uri = "data:image/jpeg;base64," + base64_data;
                        internal_content.push_back({ { "type", "image" }, { "image", data_uri } });
                    }
                }
            }

            // Set the content (either original string or constructed array)
            if (internal_content.is_array() && !internal_content.empty())
            {
                // Check if content array contains ONLY text and no images
                bool        has_images = false;
                std::string combined_text;

                for (const auto& item : internal_content)
                {
                    std::string item_type = item.value("type", "");
                    if (item_type == "image")
                    {
                        has_images = true;
                        break;
                    }
                    else if (item_type == "text")
                    {
                        if (!combined_text.empty())
                        {
                            combined_text += " ";
                        }
                        combined_text += item.value("text", "");
                    }
                }

                // If only text (no images), collapse to string for tokenizer compatibility
                if (!has_images && !combined_text.empty())
                {
                    internal_msg["content"] = combined_text;
                }
                else
                {
                    internal_msg["content"] = internal_content;
                }
            }
            else if (!msg.contains("content") || msg["content"].is_null())
            {
                // Assistant messages carrying only tool_calls have null/missing content
                // but must be preserved so the chat template can render the prior tool
                // dispatch.
                const bool has_valid_tool_calls =
                    msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty();
                if (!has_valid_tool_calls)
                {
                    continue;
                }
                internal_msg["content"] = "";
            }

            if (msg.contains("tool_calls") && msg["tool_calls"].is_array())
            {
                internal_msg["tool_calls"] = msg["tool_calls"];
            }
            if (msg.contains("tool_call_id") && msg["tool_call_id"].is_string())
            {
                internal_msg["tool_call_id"] = msg["tool_call_id"];
            }

            internal_messages.push_back(internal_msg);
        }
        return internal_messages;
    }

    std::string Web::FormatOpenaiSseChunk(
        const std::string&                content,
        const std::string&                model,
        const std::string&                completion_id,
        std::time_t                       created,
        bool                              finished,
        const std::optional<std::string>& finish_reason,
        std::optional<double>             ttft,
        std::optional<double>             tps,
        bool                              from_draft,
        bool                              reasoning)
    {
        nlohmann::json chunk;
        chunk["id"]                 = completion_id;
        chunk["object"]             = "chat.completion.chunk";
        chunk["created"]            = created;
        chunk["model"]              = model;
        chunk["system_fingerprint"] = "fp_sima_vlm";

        // Add performance metrics (custom extension)
        if (ttft.has_value())
        {
            chunk["ttft"] = ttft.value(); // in seconds
        }
        if (tps.has_value())
        {
            chunk["tps"] = tps.value(); // tokens per second
        }

        nlohmann::json choice;
        choice["index"] = 0;

        if (finished)
        {
            choice["delta"]         = nlohmann::json::object();
            choice["finish_reason"] = finish_reason.value_or("stop");
        }
        else
        {
            // Custom extension: mark chunks whose tokens were accepted from the
            // draft model during speculative decoding so the client can render
            // them differently.
            choice["delta"] = {
                { reasoning ? "reasoning_content" : "content", content },
                { "from_draft", from_draft }
            };
            choice["finish_reason"] = nullptr;
        }

        chunk["choices"] = nlohmann::json::array({ choice });
        return "data: " + chunk.dump() + "\n\n";
    }

    std::string Web::FormatOllamaNdjsonChunk(
        const std::string&         content,
        const std::string&         model,
        ChatProtocol               protocol,
        bool                       finished,
        std::optional<std::string> finish_reason,
        std::optional<double>      ttft,
        std::optional<double>      tps,
        bool                       from_draft,
        bool                       reasoning)
    {
        nlohmann::json chunk;
        chunk["model"]      = model;
        chunk["created_at"] = GetIsoTimestamp();
        chunk["done"]       = finished;

        // Add performance metrics (custom extension)
        if (ttft.has_value())
        {
            chunk["ttft"] = ttft.value();
        }
        if (tps.has_value())
        {
            chunk["tps"] = tps.value();
        }

        if (finished && finish_reason.has_value())
        {
            chunk["finish_reason"] = finish_reason.value();
        }

        if (protocol == ChatProtocol::OllamaChat)
        {
            nlohmann::json message = { { "role", "assistant" }, { "content", "" } };
            if (!finished)
            {
                if (reasoning)
                {
                    message["thinking"] = content;
                }
                else
                {
                    message["content"] = content;
                }
            }
            chunk["message"] = std::move(message);
        }
        else
        {
            chunk["response"] = reasoning || finished ? std::string("") : content;
            if (!finished && reasoning)
            {
                chunk["thinking"] = content;
            }
        }

        if (!finished)
        {
            // Custom extension: flag draft-accepted chunks for client rendering.
            chunk["from_draft"] = from_draft;
        }

        return chunk.dump() + "\n";
    }

    std::string Web::FormatAudioSseChunk(
        const std::string&                text,
        const std::string&                event_task,
        bool                              finished,
        const std::optional<std::string>& finish_reason,
        std::optional<double>             ttft,
        std::optional<double>             tps,
        std::optional<std::string>        language,
        std::optional<std::string>        task,
        std::optional<float>              no_speech_prob,
        std::optional<float>              avg_logprob)
    {
        nlohmann::json chunk;
        const auto     object_prefix = event_task == "translate" ? "audio.translation" : "audio.transcription";
        chunk["object"]              = object_prefix + std::string(finished ? ".done" : ".chunk");
        chunk["text"]                = text;
        if (finished)
        {
            chunk["finish_reason"] = finish_reason.value_or("stop");
            if (language.has_value())
            {
                chunk["language"] = language.value();
            }
            if (task.has_value())
            {
                chunk["task"] = task.value();
            }
            if (no_speech_prob.has_value())
            {
                chunk["no_speech_prob"] = no_speech_prob.value();
            }
            if (avg_logprob.has_value())
            {
                chunk["avg_logprob"] = avg_logprob.value();
            }
        }
        if (ttft.has_value())
        {
            chunk["ttft"] = ttft.value();
        }
        if (tps.has_value())
        {
            chunk["tps"] = tps.value();
        }
        return "data: " + chunk.dump() + "\n\n";
    }


    void Web::HandleChatCompletions(
        const httplib::Request& req,
        httplib::Response&      res,
        ChatProtocol            protocol)
    {
        const bool is_openai = protocol == ChatProtocol::OpenAI;
        SetCorsHeaders(res);
        try
        {
            std::string model;
            bool        stream = false;

            // 1. Prepare
            std::optional<Chat> chat_opt = PrepareChatContext(
                req,
                res,
                model,
                stream,
                protocol);
            if (!chat_opt.has_value())
            {
                return;
            }
            Chat chat = std::move(chat_opt.value());

            // Register before a streaming response defers execution to its content provider.
            auto stop = BeginChat();

            // 3. Execution
            if (stream)
            {
                ExecuteStreamingChat(res, chat, model, protocol, stop);
            }
            else
            {
                ExecuteNormalChat(res, chat, model, protocol, stop);
            }
        }
        catch (const std::exception& e)
        {
            m_Logger->error("Error in chat handler: {}", e.what());
            res.status                = 500;
            nlohmann::json error_body = { { "error", e.what() } };
            if (is_openai)
            {
                error_body = {
                    { "error", { { "message", e.what() }, { "type", "internal_error" } } }
                };
            }
            res.set_content(error_body.dump(), "application/json");
        }
    }

    void Web::HandleAudioTranscriptions(
        const httplib::Request& req,
        httplib::Response&      res,
        const std::string&      task)
    {
        SetCorsHeaders(res);
        try
        {
            if (!req.has_file("file"))
            {
                res.status = 400;
                res.set_content(R"({"error": "No 'file' part"})", "application/json");
                return;
            }

            // Barge-in check
            StopChat();

            const auto file = req.get_file_value("file");

            std::ofstream output_file(AudioFileName, std::ios::out | std::ios::binary);
            output_file.write(file.content.c_str(), file.content.size());
            output_file.close();

            // Get language from form data
            std::string language = "auto";
            // Older cpp-httplib stores plain multipart fields in params.
            if (req.has_param("language"))
            {
                language = req.get_param_value("language");
            }
            else if (req.has_file("language"))
            {
                const auto lang_file = req.get_file_value("language");
                if (!lang_file.content.empty())
                {
                    language = lang_file.content;
                }
            }

            if (!m_WhisperModelPtr)
            {
                res.status = 503;
                res.set_content(R"({"error": "Whisper model not loaded"})", "application/json");
                return;
            }

            bool stream = false;
            if (req.has_param("stream"))
            {
                auto value = req.get_param_value("stream");
                stream     = value == "true" || value == "1" || value == "True";
            }
            else if (req.has_file("stream"))
            {
                auto value = req.get_file_value("stream").content;
                stream     = value == "true" || value == "1" || value == "True";
            }

            if (stream)
            {
                ExecuteStreamingAudioTranscription(res, language, task);
                return;
            }

            auto result = m_WhisperModelPtr->RunModel(AudioFileName, language, task);
            if (result.Finish == FinishReason::Cancelled)
            {
                res.status = 409;
                res.set_content(MakeCancellationError().dump(), "application/json");
                return;
            }
            nlohmann::json response = {
                { "text", result.Text },
                { "language", result.Language },
                { "task", result.Task },
                { "no_speech_prob", result.NoSpeechProb }
            };
            if (result.AvgLogprob.has_value())
            {
                response["avg_logprob"] = result.AvgLogprob.value();
            }
            res.set_content(response.dump(), "application/json");
        }
        catch (const std::exception& e)
        {
            m_Logger->error("Error in transcription: {}", e.what());
            res.status = 500;
            res.set_content(nlohmann::json({ { "error", e.what() } }).dump(), "application/json");
        }
    }

    void Web::ExecuteStreamingAudioTranscription(
        httplib::Response& res,
        const std::string& language,
        const std::string& task)
    {
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");

        res.set_chunked_content_provider(
            "text/event-stream",
            [this, language, task](size_t offset, httplib::DataSink& sink) {
                (void) offset;
                std::optional<double>      ttft_value;
                std::optional<double>      tps_value;
                std::optional<std::string> finish_reason;

                auto info_callback = [&](const std::string& metric_type, double metric_value) {
                    if (metric_type == "ttft")
                    {
                        ttft_value = metric_value;
                        return;
                    }
                    if (metric_type == "tps")
                    {
                        tps_value = metric_value;
                        return;
                    }
                    if (metric_type == "END" || metric_type == "FULL")
                    {
                        finish_reason = metric_type == "FULL" ? "length" : "stop";
                    }
                };

                auto text_callback = [&](const std::string& text, bool stream_end, bool) {
                    if (text.empty())
                    {
                        return;
                    }
                    std::string chunk = FormatAudioSseChunk(text, task, false);
                    sink.write(chunk.data(), chunk.size());
                };

                try
                {
                    TranscriptionOptions options { language, task };
                    options.Callbacks.Info = info_callback;
                    options.Callbacks.Text = text_callback;
                    auto        result     = m_WhisperModelPtr->Transcribe(AudioFileName, options);
                    std::string chunk      = FormatAudioSseChunk(
                                            "",
                                            task,
                                            true,
                                            result.Finish == FinishReason::Cancelled ? "interrupted" : finish_reason.value_or("stop"),
                                            ttft_value,
                                            tps_value,
                                            result.Language,
                                            result.Task,
                                            result.NoSpeechProb,
                                            result.AvgLogprob)
                                        + "data: [DONE]\n\n";
                    sink.write(chunk.data(), chunk.size());
                }
                catch (const std::exception& e)
                {
                    nlohmann::json error;
                    error["object"]   = task == "translate" ? "audio.translation.error" : "audio.transcription.error";
                    error["error"]    = e.what();
                    std::string chunk = "data: " + error.dump() + "\n\ndata: [DONE]\n\n";
                    sink.write(chunk.data(), chunk.size());
                }

                sink.done();
                return true;
            });
    }


    namespace
    {

        bool GetJsonBool(
            const nlohmann::json& json_data,
            const char*           key,
            bool                  default_value)
        {
            if (!json_data.contains(key))
            {
                return default_value;
            }
            const auto& value = json_data.at(key);
            if (value.is_boolean())
            {
                return value.get<bool>();
            }
            if (value.is_string())
            {
                auto text = value.get<std::string>();
                return text == "true" || text == "1" || text == "True";
            }
            return default_value;
        }

        bool IsThinkingRequested(
            const nlohmann::json& json_data,
            bool                  default_value,
            ChatProtocol          protocol)
        {
            if (protocol != ChatProtocol::OpenAI)
            {
                return GetJsonBool(json_data, "think", default_value);
            }

            bool enable_thinking = GetJsonBool(
                json_data,
                "enable_thinking",
                default_value);
            if (json_data.contains("chat_template_kwargs")
                && json_data.at("chat_template_kwargs").is_object())
            {
                enable_thinking = GetJsonBool(
                    json_data.at("chat_template_kwargs"),
                    "enable_thinking",
                    enable_thinking);
            }
            return enable_thinking;
        }

        // Overwrites value when the key holds a string; leaves it alone when the key is absent or null.
        // Returns false when the key is present with any other type, so the caller can reject the request
        // instead of silently falling back to the default.
        bool TryReadJsonString(
            const nlohmann::json& json_data,
            const std::string&    key,
            std::string&          value)
        {
            if (!json_data.contains(key))
            {
                return true;
            }
            const auto& json_value = json_data.at(key);
            if (json_value.is_null())
            {
                return true;
            }
            if (!json_value.is_string())
            {
                return false;
            }
            value = json_value.get<std::string>();
            return true;
        }

        // OpenAI exposes reasoning_effort at the top level; also honor chat_template_kwargs.
        // Returns nullopt when either location holds a non-string value.
        std::optional<std::string> FindReasoningEffort(
            const nlohmann::json& json_data,
            const std::string&    default_value)
        {
            std::string reasoning_effort = default_value;
            if (!TryReadJsonString(json_data, "reasoning_effort", reasoning_effort))
            {
                return std::nullopt;
            }
            if (json_data.contains("chat_template_kwargs")
                && json_data.at("chat_template_kwargs").is_object())
            {
                if (!TryReadJsonString(
                        json_data.at("chat_template_kwargs"),
                        "reasoning_effort",
                        reasoning_effort))
                {
                    return std::nullopt;
                }
            }
            return reasoning_effort;
        }

    } // namespace

    std::optional<Chat> Web::PrepareChatContext(
        const httplib::Request& req,
        httplib::Response&      res,
        std::string&            model,
        bool&                   stream,
        ChatProtocol            protocol)
    {
        auto json_data = nlohmann::json::parse(req.body);
        model          = json_data.value("model", "default-model");
        stream         = json_data.value("stream", false);

        Chat       chat             = m_VisionLanguageModelPtr->CreateChat();
        const bool enable_thinking  = IsThinkingRequested(json_data, m_EnableThinking, protocol);
        const auto reasoning_format = GetReasoningFormatForModel(
            m_VisionLanguageModelPtr->GetModelType());
        if (enable_thinking && reasoning_format == ReasoningFormat::None)
        {
            res.status = 400;
            res.set_content(
                R"({"error": "Thinking is not supported for this model"})",
                "application/json");
            return std::nullopt;
        }
        chat.SetEnableThinking(enable_thinking);
        const auto reasoning_effort = FindReasoningEffort(
            json_data,
            chat.GetReasoningEffort());
        if (!reasoning_effort.has_value())
        {
            res.status = 400;
            res.set_content(
                R"({"error": "reasoning_effort must be a string"})",
                "application/json");
            return std::nullopt;
        }
        if (*reasoning_effort != "low" && *reasoning_effort != "medium"
            && *reasoning_effort != "high")
        {
            res.status = 400;
            res.set_content(
                R"({"error": "reasoning_effort must be 'low', 'medium' or 'high'"})",
                "application/json");
            return std::nullopt;
        }
        chat.SetReasoningEffort(*reasoning_effort);
        bool tools_enabled = true;
        if (json_data.contains("tool_choice") && !json_data["tool_choice"].is_null())
        {
            if (!json_data["tool_choice"].is_string())
            {
                res.status = 400;
                res.set_content(
                    R"({"error": "Only tool_choice 'auto' or 'none' is supported"})",
                    "application/json");
                return std::nullopt;
            }
            const auto tool_choice = json_data["tool_choice"].get<std::string>();
            if (tool_choice == "none")
            {
                tools_enabled = false;
            }
            else if (tool_choice != "auto")
            {
                res.status = 400;
                res.set_content(
                    R"({"error": "Only tool_choice 'auto' or 'none' is supported"})",
                    "application/json");
                return std::nullopt;
            }
        }
        if (json_data.contains("tools") && !json_data["tools"].is_array())
        {
            res.status = 400;
            res.set_content(R"({"error": "tools must be an array"})", "application/json");
            return std::nullopt;
        }
        if (protocol == ChatProtocol::OllamaGenerate && json_data.contains("tools") && !json_data["tools"].empty())
        {
            res.status = 400;
            res.set_content(
                R"({"error": "tools are not supported by /api/generate"})",
                "application/json");
            return std::nullopt;
        }
        if (tools_enabled && json_data.contains("tools"))
        {
            chat.SetTools(nlohmann::ordered_json(json_data["tools"]));
        }

        if (json_data.contains("messages"))
        {
            auto internal_messages = ParseEndpointMessages(json_data["messages"]);
            chat.SetMessages(internal_messages);
        }
        else if (json_data.contains("prompt"))
        {
            chat.AddQuery(json_data["prompt"]);
        }
        else
        {
            res.status = 400;
            res.set_content(R"({"error": "Missing messages or prompt"})", "application/json");
            return std::nullopt;
        }
        return chat;
    }

    namespace
    {
        nlohmann::json ConvertOpenaiToolCallsToOllama(const nlohmann::json& openai_tool_calls);

        std::vector<std::string> GetToolNames(
            const nlohmann::ordered_json& tools)
        {
            std::vector<std::string> names;
            if (!tools.is_array())
            {
                return names;
            }

            for (const auto& tool : tools)
            {
                if (tool.is_object() && tool.contains("function") && tool["function"].is_object() && tool["function"].contains("name") && tool["function"]["name"].is_string())
                {
                    names.push_back(tool["function"]["name"].get<std::string>());
                }
            }
            return names;
        }
    } // namespace

    void Web::ExecuteStreamingChat(
        httplib::Response&     res,
        Chat&                  chat,
        const std::string&     model,
        ChatProtocol           protocol,
        const std::stop_token& stop)
    {
        const bool is_openai = protocol == ChatProtocol::OpenAI;
        res.set_header("Content-Type", is_openai ? "text/event-stream" : "application/x-ndjson");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");

        res.set_chunked_content_provider(
            is_openai ? "text/event-stream" : "application/x-ndjson",
            [this, chat, model, protocol, stop](size_t offset, httplib::DataSink& sink) {
                (void) offset;
                const bool            is_openai          = protocol == ChatProtocol::OpenAI;
                const auto            created            = std::time(nullptr);
                const auto            completion_id      = "chatcmpl-" + std::to_string(created);
                const bool            has_tools          = chat.HasTools();
                bool                  sent_initial_chunk = false;
                bool                  ttft_sent          = false;
                std::optional<double> ttft_value;
                std::optional<double> tps_value;
                ToolCallStreamParser  tool_parser(
                    m_VisionLanguageModelPtr->GetToolCallFormat(),
                    GetToolNames(chat.GetTools()));
                const auto reasoning_format = GetReasoningFormatForModel(
                    m_VisionLanguageModelPtr->GetModelType());
                const auto&           messages               = chat.GetMessages();
                const bool            prompt_opens_reasoning = reasoning_format == ReasoningFormat::Gemma4 && !messages.empty() && messages.back().value("role", std::string {}) == "tool";
                ReasoningStreamParser reasoning_parser(
                    reasoning_format,
                    chat.IsThinkingEnabled(),
                    prompt_opens_reasoning);
                nlohmann::json pending_ollama_tool_calls = nullptr;

                auto send_openai_initial = [&]() {
                    if (sent_initial_chunk)
                    {
                        return;
                    }
                    nlohmann::json initial_chunk;
                    initial_chunk["id"]                 = completion_id;
                    initial_chunk["object"]             = "chat.completion.chunk";
                    initial_chunk["created"]            = created;
                    initial_chunk["model"]              = model;
                    initial_chunk["system_fingerprint"] = "fp_sima_vlm";
                    initial_chunk["choices"]            = nlohmann::json::array({ { { "index", 0 },
                                                                                    { "delta", { { "role", "assistant" }, { "content", nullptr } } },
                                                                                    { "finish_reason", nullptr } } });
                    std::string initial_output          = "data: " + initial_chunk.dump() + "\n\n";
                    sink.write(initial_output.data(), initial_output.size());
                    sent_initial_chunk = true;
                };

                auto take_ttft_once = [&]() -> std::optional<double> {
                    if (!ttft_sent && ttft_value.has_value())
                    {
                        ttft_sent = true;
                        return ttft_value;
                    }
                    return std::nullopt;
                };

                auto send_text = [&](const std::string& text, bool from_draft, bool reasoning) {
                    if (text.empty())
                    {
                        return;
                    }
                    if (is_openai)
                    {
                        send_openai_initial();
                        auto chunk = FormatOpenaiSseChunk(
                            text,
                            model,
                            completion_id,
                            created,
                            false,
                            std::nullopt,
                            take_ttft_once(),
                            tps_value,
                            from_draft,
                            reasoning);
                        sink.write(chunk.data(), chunk.size());
                    }
                    else
                    {
                        auto chunk = FormatOllamaNdjsonChunk(
                            text,
                            model,
                            protocol,
                            false,
                            std::nullopt,
                            take_ttft_once(),
                            tps_value,
                            from_draft,
                            reasoning);
                        sink.write(chunk.data(), chunk.size());
                    }
                };

                auto send_openai_tool_calls = [&](const nlohmann::json& parsed_tool_calls) {
                    send_openai_initial();
                    nlohmann::json delta_tool_calls = nlohmann::json::array();
                    for (size_t i = 0; i < parsed_tool_calls.size(); ++i)
                    {
                        nlohmann::json tool_call = parsed_tool_calls[i];
                        tool_call["index"]       = static_cast<int>(i);
                        delta_tool_calls.push_back(tool_call);
                    }

                    nlohmann::json tool_chunk;
                    tool_chunk["id"]                 = completion_id;
                    tool_chunk["object"]             = "chat.completion.chunk";
                    tool_chunk["created"]            = created;
                    tool_chunk["model"]              = model;
                    tool_chunk["system_fingerprint"] = "fp_sima_vlm";
                    if (auto ttft_for_chunk = take_ttft_once(); ttft_for_chunk.has_value())
                    {
                        tool_chunk["ttft"] = ttft_for_chunk.value();
                    }
                    if (tps_value.has_value())
                    {
                        tool_chunk["tps"] = tps_value.value();
                    }
                    tool_chunk["choices"]   = nlohmann::json::array({ { { "index", 0 },
                                                                        { "delta", { { "tool_calls", delta_tool_calls } } },
                                                                        { "finish_reason", nullptr } } });
                    std::string tool_output = "data: " + tool_chunk.dump() + "\n\n";
                    sink.write(tool_output.data(), tool_output.size());
                };

                bool saw_tool_calls            = false;
                auto handle_tool_parser_events = [&](std::vector<ToolCallStreamParser::Event> events) {
                    for (auto& event : events)
                    {
                        if (std::holds_alternative<ToolCallStreamParser::Content>(event))
                        {
                            const auto& content =
                                std::get<ToolCallStreamParser::Content>(event);
                            send_text(content.Text, content.FromDraft, false);
                        }
                        else
                        {
                            const auto& calls = std::get<ToolCallStreamParser::ToolCalls>(event).Calls;
                            saw_tool_calls    = true;
                            if (is_openai)
                            {
                                send_openai_tool_calls(calls);
                            }
                            else
                            {
                                pending_ollama_tool_calls = calls;
                            }
                        }
                    }
                };

                auto info_callback = [&](const std::string& metric, double value) {
                    if (metric == "ttft")
                    {
                        ttft_value = value;
                    }
                    if (metric == "tps")
                    {
                        tps_value = value;
                    }
                };

                auto send_completion = [&](FinishReason finish) {
                    const bool interrupted = finish == FinishReason::Cancelled;
                    if (interrupted && is_openai)
                    {
                        const auto error = "data: " + MakeCancellationError().dump() + "\n\ndata: [DONE]\n\n";
                        sink.write(error.data(), error.size());
                        return;
                    }
                    if (!interrupted && has_tools)
                    {
                        handle_tool_parser_events(tool_parser.Add("", true));
                    }
                    const std::string finish_reason = interrupted    ? "interrupted" :
                                                      saw_tool_calls ? "tool_calls" :
                                                                       (finish == FinishReason::Length ? "length" : "stop");
                    if (is_openai)
                    {
                        send_openai_initial();
                        auto formatted_chunk = FormatOpenaiSseChunk(
                                                   "",
                                                   model,
                                                   completion_id,
                                                   created,
                                                   true,
                                                   finish_reason)
                                               + "data: [DONE]\n\n";
                        sink.write(formatted_chunk.data(), formatted_chunk.size());
                    }
                    else
                    {
                        nlohmann::json final_obj = {
                            { "model", model },
                            { "created_at", GetIsoTimestamp() },
                            { "done", true },
                            { "finish_reason", finish_reason },
                        };
                        if (ttft_value.has_value())
                        {
                            final_obj["ttft"] = *ttft_value;
                        }
                        if (tps_value.has_value())
                        {
                            final_obj["tps"] = *tps_value;
                        }
                        if (protocol == ChatProtocol::OllamaChat)
                        {
                            nlohmann::json message = {
                                { "role", "assistant" },
                                { "content", "" }
                            };
                            if (!pending_ollama_tool_calls.is_null())
                            {
                                message["tool_calls"] =
                                    ConvertOpenaiToolCallsToOllama(pending_ollama_tool_calls);
                            }
                            final_obj["message"] = std::move(message);
                        }
                        else
                        {
                            final_obj["response"] = "";
                        }
                        auto formatted_chunk = final_obj.dump() + "\n";
                        sink.write(formatted_chunk.data(), formatted_chunk.size());
                    }
                };

                auto text_callback = [&](
                                         const std::string& text,
                                         bool               stream_end,
                                         bool               from_draft) {
                    for (auto& event : reasoning_parser.Add(text, stream_end, from_draft))
                    {
                        if (event.Reasoning)
                        {
                            send_text(event.Text, event.FromDraft, true);
                            continue;
                        }

                        if (has_tools)
                        {
                            handle_tool_parser_events(
                                tool_parser.Add(event.Text, false, event.FromDraft));
                        }
                        else
                        {
                            send_text(event.Text, event.FromDraft, false);
                        }
                    }
                };

                GenerationOptions options;
                options.Callbacks.Info = info_callback;
                options.Callbacks.Text = text_callback;
                options.Stop           = stop;
                try
                {
                    send_completion(RunChat(chat, options).Finish);
                }
                catch (const std::exception& error)
                {
                    m_Logger->error("Streaming chat failed: {}", error.what());
                    return false;
                }
                sink.done();
                return true;
            });
    }

    namespace
    {
        nlohmann::json ConvertOpenaiToolCallsToOllama(const nlohmann::json& openai_tool_calls)
        {
            nlohmann::json out = nlohmann::json::array();
            if (!openai_tool_calls.is_array())
            {
                return out;
            }
            for (const auto& tool_call : openai_tool_calls)
            {
                if (!tool_call.contains("function") || !tool_call["function"].is_object())
                {
                    continue;
                }
                const auto&    function = tool_call["function"];
                nlohmann::json args     = nlohmann::json::object();
                if (function.contains("arguments"))
                {
                    if (function["arguments"].is_string())
                    {
                        try
                        {
                            args = nlohmann::json::parse(function["arguments"].get<std::string>());
                        }
                        catch (...)
                        {
                            args = nlohmann::json::object();
                        }
                    }
                    else if (function["arguments"].is_object())
                    {
                        args = function["arguments"];
                    }
                }
                out.push_back({
                    { "function", {
                                      { "name", function.value("name", std::string {}) },
                                      { "arguments", args },
                                  } },
                });
            }
            return out;
        }
    } // namespace


    void Web::ExecuteNormalChat(
        httplib::Response& res,
        Chat&              chat,
        const std::string& model,
        ChatProtocol       protocol,
        std::stop_token    stop)
    {
        std::string reasoning_response;
        std::string full_response;
        const auto  reasoning_format = GetReasoningFormatForModel(
            m_VisionLanguageModelPtr->GetModelType());
        const auto&           messages               = chat.GetMessages();
        const bool            prompt_opens_reasoning = reasoning_format == ReasoningFormat::Gemma4 && !messages.empty() && messages.back().value("role", std::string {}) == "tool";
        ReasoningStreamParser reasoning_parser(
            reasoning_format,
            chat.IsThinkingEnabled(),
            prompt_opens_reasoning);

        auto info_callback = [](const std::string&, double) {
        };

        auto text_callback = [&](const std::string& text, bool stream_end, bool from_draft) {
            for (auto& event : reasoning_parser.Add(text, stream_end, from_draft))
            {
                if (event.Reasoning)
                {
                    reasoning_response += event.Text;
                }
                else
                {
                    full_response += event.Text;
                }
            }
        };

        GenerationOptions options;
        options.Callbacks.Info = info_callback;
        options.Callbacks.Text = text_callback;
        options.Stop           = std::move(stop);
        const auto finish      = RunChat(chat, options).Finish;
        const bool interrupted = finish == FinishReason::Cancelled;
        if (interrupted && protocol == ChatProtocol::OpenAI)
        {
            res.status = 409;
            res.set_content(MakeCancellationError().dump(), "application/json");
            return;
        }

        std::string    finish_reason = finish == FinishReason::Length ? "length" : "stop";
        nlohmann::json tool_calls    = nullptr;
        if (interrupted)
        {
            finish_reason = "interrupted";
            full_response.clear();
            reasoning_response.clear();
        }
        else if (chat.HasTools())
        {
            tool_calls = TryParseToolCalls(
                m_VisionLanguageModelPtr->GetToolCallFormat(),
                full_response,
                GetToolNames(chat.GetTools()));
            if (!tool_calls.is_null())
            {
                full_response.clear();
                finish_reason = "tool_calls";
            }
        }

        nlohmann::json response;
        if (protocol == ChatProtocol::OpenAI)
        {
            nlohmann::json message = { { "role", "assistant" } };
            if (!tool_calls.is_null())
            {
                message["content"]    = nullptr;
                message["tool_calls"] = tool_calls;
            }
            else
            {
                message["content"] = full_response;
            }
            if (!reasoning_response.empty())
            {
                message["reasoning_content"] = reasoning_response;
            }
            response = {
                { "id", "chatcmpl-" + std::to_string(std::time(nullptr)) },
                { "object", "chat.completion" },
                { "created", std::time(nullptr) },
                { "model", model },
                { "choices", { { { "index", 0 }, { "message", message }, { "finish_reason", finish_reason } } } }
            };
        }
        else if (protocol == ChatProtocol::OllamaChat)
        {
            nlohmann::json message = { { "role", "assistant" } };
            if (!tool_calls.is_null())
            {
                message["content"]    = "";
                message["tool_calls"] = ConvertOpenaiToolCallsToOllama(tool_calls);
            }
            else
            {
                message["content"] = full_response;
            }
            if (!reasoning_response.empty())
            {
                message["thinking"] = reasoning_response;
            }
            response = {
                { "model", model },
                { "created_at", GetIsoTimestamp() },
                { "message", message },
                { "done", true },
                { "finish_reason", finish_reason }
            };
        }
        else
        {
            response = {
                { "model", model },
                { "created_at", GetIsoTimestamp() },
                { "response", tool_calls.is_null() ? full_response : std::string("") },
                { "done", true },
                { "finish_reason", finish_reason }
            };
            if (!reasoning_response.empty())
            {
                response["thinking"] = reasoning_response;
            }
        }
        res.set_content(response.dump(), "application/json");
    }


    void Web::HandleSetLora(const httplib::Request& req, httplib::Response& res)
    {
        SetCorsHeaders(res);

        auto json_data = nlohmann::json::parse(req.body);
        if (!json_data.contains("name"))
        {
            res.status = 400;
            res.set_content(R"({"error": "Missing name"})", "application/json");
            return;
        }

        StopChat();

        try
        {
            std::lock_guard lock(m_GenerationMutex);
            m_VisionLanguageModelPtr->SetReloc(json_data["name"]);
            res.status = 200;
            m_Logger->info("Set LoRA weights completed.");
        }
        catch (const std::exception& e)
        {
            m_Logger->error("Failed to set LoRA weights");
            res.status                = 500;
            nlohmann::json error_body = { { "error", e.what() } };
            res.set_content(error_body.dump(), "application/json");
        }
    }


    void Web::HandleUnsetLora(const httplib::Request& req, httplib::Response& res)
    {
        SetCorsHeaders(res);

        StopChat();
        std::lock_guard lock(m_GenerationMutex);
        m_VisionLanguageModelPtr->UnsetReloc();

        // Send response immediately
        res.status = 200;
        m_Logger->info("Set LoRA weights completed.");
    }


} // namespace simaai::llima
