#include <algorithm>
#include <cctype>

extern "C"
{
#include <libavformat/avformat.h>
}
#include <utility>
#include <variant>
#include <vector>

#include "frontends/Web.hpp"

#include <fmt/chrono.h>
#include <nlohmann/json.hpp>


#include "AudioDecode.hpp"
#include "ReasoningParser.hpp"
#include "ToolCallParser.hpp"
#include "Utils.hpp"


namespace simaai::llima
{

    namespace
    {
        nlohmann::json make_cancellation_error()
        {
            return { { "error", { { "message", "Request was interrupted" }, { "type", "request_cancelled" } } } };
        }
    } // namespace


    namespace
    {
        std::string get_iso_timestamp()
        {
            auto now = std::chrono::system_clock::now();
            return fmt::format("{:%FT%T%z}", now);
        }
    } // namespace

    Web::Web(const std::filesystem::path& vlm_model_path,
             std::optional<std::filesystem::path> whisper_model_path,
             std::optional<std::filesystem::path> draft_model_path,
             std::optional<std::string> system_prompt,
             std::optional<std::string> chat_template,
             bool enable_thinking) :
        instance_("WEB"),
        models_(vlm_model_path,
                draft_model_path,
                whisper_model_path,
                ModelOptions { .system_prompt = std::move(system_prompt), .chat_template = std::move(chat_template) }),
        enable_thinking_(enable_thinking), logger_(make_component_logger("WEB")), sigint_(*this)
    {}


    Web::~Web()
    {
        stop();
    }


    void Web::run()
    {
        http_server_.Post("/stop",
                          [this](const httplib::Request& req, httplib::Response& res) { this->handle_stop(req, res); });

        http_server_.Post("/set_lora", [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_set_lora(req, res);
        });

        http_server_.Post("/unset_lora", [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_unset_lora(req, res);
        });

        // OpenAI protocol
        auto openai_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_chat_completions(req, res, ChatProtocol::OpenAI);
        };
        http_server_.Post("/v1/chat/completions", openai_handler);
        http_server_.Post("/v1/completions", openai_handler);

        // Ollama protocol
        auto ollama_chat_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_chat_completions(req, res, ChatProtocol::OllamaChat);
        };
        auto ollama_generate_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_chat_completions(req, res, ChatProtocol::OllamaGenerate);
        };
        http_server_.Post("/api/chat", ollama_chat_handler);
        http_server_.Post("/api/generate", ollama_generate_handler);

        // Audio transcription endpoints (OpenAI compatible)
        auto audio_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_audio_transcriptions(req, res, "transcribe");
        };
        auto audio_translation_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->handle_audio_transcriptions(req, res, "translate");
        };
        http_server_.Post("/v1/audio/transcriptions", audio_handler);
        http_server_.Post("/audio/transcriptions", audio_handler); // Alternative route without /v1
        http_server_.Post("/v1/audio/translations", audio_translation_handler);
        http_server_.Post("/audio/translations", audio_translation_handler);

        auto cors_handler = [this](const httplib::Request& req, httplib::Response& res) {
            this->set_cors_headers(res);
            res.status = 200;
        };

        http_server_.Options("/v1/chat/completions", cors_handler);
        http_server_.Options("/api/chat", cors_handler);
        http_server_.Options("/api/generate", cors_handler);
        http_server_.Options("/v1/chat", cors_handler);
        http_server_.Options("/v1/audio/transcriptions", cors_handler);
        http_server_.Options("/audio/transcriptions", cors_handler);
        http_server_.Options("/v1/audio/translations", cors_handler);
        http_server_.Options("/audio/translations", cors_handler);
        http_server_.Options("/stop", cors_handler);

        auto msg = fmt::format("Starting the HTTP server and listening on port {}", ServerPort);
        logger_->info(msg);
        std::cout << msg << '\n' << std::flush;
        http_server_.listen("0.0.0.0", ServerPort);
    }


    void Web::stop()
    {
        logger_->info("User interrupt received. Stopping the HTTP server.");
        http_server_.stop();
    }


    std::stop_token Web::begin_chat()
    {
        std::stop_source next;
        auto token = next.get_token();
        {
            std::lock_guard lock(stop_mutex_);
            chat_stop_.swap(next);
        }
        next.request_stop();
        return token;
    }

    void Web::stop_chat()
    {
        std::stop_source current { std::nostopstate };
        {
            std::lock_guard lock(stop_mutex_);
            current = chat_stop_;
        }
        current.request_stop();
    }

    ChatResult Web::run_chat(const Chat& chat, const GenerationOptions& options, PreprocessedChat* prepared)
    {
        std::lock_guard lock(generation_mutex_);
        return models_.target->generate_chat(chat, options, nullptr, prepared);
    }

    void Web::handle_stop(const httplib::Request& req, httplib::Response& res)
    {
        set_cors_headers(res);

        stop_chat();

        // Send response immediately
        res.status = 200;
        logger_->info("Chat stop requested.");
    }

    void Web::set_cors_headers(httplib::Response& res)
    {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
    }

    static nlohmann::ordered_json parse_ollama_media(const nlohmann::json& attachment)
    {
        if (!attachment.is_string()) { throw std::invalid_argument("images must contain base64 strings"); }
        const auto& encoded = attachment.get_ref<const std::string&>();
        const auto padding  = encoded.find('=');
        if (encoded.empty() || encoded.size() % 4
            || encoded.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
                   != std::string::npos
            || (padding != std::string::npos
                && (encoded.size() - padding > 2 || encoded.find_first_not_of('=', padding) != std::string::npos)))
        {
            throw std::invalid_argument("images must contain valid base64 media");
        }
        auto bytes = decode_base64(encoded);

        AVProbeData probe {};
        probe.filename = "";
        probe.buf_size = bytes.size();
        bytes.resize(bytes.size() + AVPROBE_PADDING_SIZE, 0);
        probe.buf          = bytes.data();
        const auto* format = av_probe_input_format(&probe, 1);
        if (format && (std::string_view(format->name) == "wav" || std::string_view(format->name) == "mp3"))
        {
            return { { "type", "audio" }, { "audio", { { "data", encoded }, { "format", format->name } } } };
        }
        // Keep the existing image representation; ImageProcessor decodes the actual format.
        return { { "type", "image" }, { "image", "data:image/jpeg;base64," + encoded } };
    }


    nlohmann::ordered_json Web::parse_endpoint_messages(const nlohmann::json& messages)
    {
        nlohmann::ordered_json internal_messages = nlohmann::ordered_json::array();

        for (const auto& msg : messages)
        {
            nlohmann::ordered_json internal_msg;
            internal_msg["role"] = msg.value("role", "user");

            // Handle Ollama's images array format first
            if (msg.contains("images") && !msg["images"].is_null() && !msg["images"].is_array())
            {
                throw std::invalid_argument("images must be an array of base64 media");
            }
            const bool has_ollama_images = msg.contains("images") && msg["images"].is_array();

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
                        else if (type == "input_audio")
                        {
                            if (!models_.target->supports_audio())
                            {
                                throw std::invalid_argument("This model has no compiled audio frontend");
                            }
                            const auto audio = item.value("input_audio", nlohmann::json::object());
                            if (!audio.is_object() || !audio.contains("data") || !audio["data"].is_string()
                                || !audio.contains("format") || (audio["format"] != "wav" && audio["format"] != "mp3"))
                            {
                                throw std::invalid_argument("input_audio requires base64 data and wav or mp3 format");
                            }
                            internal_content.push_back({ { "type", "audio" }, { "audio", audio } });
                        }
                        else if (type == "audio")
                        {
                            throw std::invalid_argument("Use input_audio for audio attachments");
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
                for (const auto& data : msg["images"])
                {
                    auto media = parse_ollama_media(data);
                    if (media["type"] == "audio" && !models_.target->supports_audio())
                    {
                        throw std::invalid_argument("This model has no compiled audio frontend");
                    }
                    if (media["type"] == "image" && !models_.target->supports_image())
                    {
                        throw std::invalid_argument("This model has no compiled image frontend");
                    }
                    internal_content.push_back(std::move(media));
                }
            }

            // Set the content (either original string or constructed array)
            if (internal_content.is_array() && !internal_content.empty())
            {
                const bool has_media =
                    std::any_of(internal_content.begin(), internal_content.end(),
                                [](const auto& item) { return item["type"] == "image" || item["type"] == "audio"; });
                std::string combined_text;
                if (!has_media)
                {
                    for (const auto& item : internal_content)
                    {
                        if (item["type"] != "text") { continue; }
                        if (!combined_text.empty()) { combined_text += ' '; }
                        combined_text += item.value("text", "");
                    }
                }
                if (!has_media && !combined_text.empty()) { internal_msg["content"] = combined_text; }
                else { internal_msg["content"] = internal_content; }
            }
            else if (!msg.contains("content") || msg["content"].is_null())
            {
                // Assistant messages carrying only tool_calls have null/missing content
                // but must be preserved so the chat template can render the prior tool
                // dispatch.
                const bool has_valid_tool_calls =
                    msg.contains("tool_calls") && msg["tool_calls"].is_array() && !msg["tool_calls"].empty();
                if (!has_valid_tool_calls) { continue; }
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

    std::string Web::format_openai_sse_chunk(const std::string& content,
                                             const std::string& model,
                                             const std::string& completion_id,
                                             std::time_t created,
                                             bool finished,
                                             const std::optional<std::string>& finish_reason,
                                             std::optional<double> ttft,
                                             std::optional<double> tps,
                                             bool from_draft,
                                             bool reasoning)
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
            choice["delta"]         = { { reasoning ? "reasoning_content" : "content", content },
                                        { "from_draft", from_draft } };
            choice["finish_reason"] = nullptr;
        }

        chunk["choices"] = nlohmann::json::array({ choice });
        return "data: " + chunk.dump() + "\n\n";
    }

    std::string Web::format_ollama_ndjson_chunk(const std::string& content,
                                                const std::string& model,
                                                ChatProtocol protocol,
                                                bool finished,
                                                std::optional<std::string> finish_reason,
                                                std::optional<double> ttft,
                                                std::optional<double> tps,
                                                bool from_draft,
                                                bool reasoning)
    {
        nlohmann::json chunk;
        chunk["model"]      = model;
        chunk["created_at"] = get_iso_timestamp();
        chunk["done"]       = finished;

        // Add performance metrics (custom extension)
        if (ttft.has_value()) { chunk["ttft"] = ttft.value(); }
        if (tps.has_value()) { chunk["tps"] = tps.value(); }

        if (finished && finish_reason.has_value()) { chunk["finish_reason"] = finish_reason.value(); }

        if (protocol == ChatProtocol::OllamaChat)
        {
            nlohmann::json message = { { "role", "assistant" }, { "content", "" } };
            if (!finished)
            {
                if (reasoning) { message["thinking"] = content; }
                else { message["content"] = content; }
            }
            chunk["message"] = std::move(message);
        }
        else
        {
            chunk["response"] = reasoning || finished ? std::string("") : content;
            if (!finished && reasoning) { chunk["thinking"] = content; }
        }

        if (!finished)
        {
            // Custom extension: flag draft-accepted chunks for client rendering.
            chunk["from_draft"] = from_draft;
        }

        return chunk.dump() + "\n";
    }

    std::string Web::format_audio_sse_chunk(const std::string& text,
                                            const std::string& event_task,
                                            bool finished,
                                            const std::optional<std::string>& finish_reason,
                                            std::optional<double> ttft,
                                            std::optional<double> tps,
                                            std::optional<std::string> language,
                                            std::optional<std::string> task,
                                            std::optional<float> no_speech_prob,
                                            std::optional<float> avg_logprob)
    {
        nlohmann::json chunk;
        const auto object_prefix = event_task == "translate" ? "audio.translation" : "audio.transcription";
        chunk["object"]          = object_prefix + std::string(finished ? ".done" : ".chunk");
        chunk["text"]            = text;
        if (finished)
        {
            chunk["finish_reason"] = finish_reason.value_or("stop");
            if (language.has_value()) { chunk["language"] = language.value(); }
            if (task.has_value()) { chunk["task"] = task.value(); }
            if (no_speech_prob.has_value()) { chunk["no_speech_prob"] = no_speech_prob.value(); }
            if (avg_logprob.has_value()) { chunk["avg_logprob"] = avg_logprob.value(); }
        }
        if (ttft.has_value()) { chunk["ttft"] = ttft.value(); }
        if (tps.has_value()) { chunk["tps"] = tps.value(); }
        return "data: " + chunk.dump() + "\n\n";
    }


    void Web::handle_chat_completions(const httplib::Request& req, httplib::Response& res, ChatProtocol protocol)
    {
        const bool is_openai = protocol == ChatProtocol::OpenAI;
        set_cors_headers(res);
        try
        {
            std::string model;
            bool stream = false;

            // 1. Prepare
            std::optional<Chat> chat_opt = prepare_chat_context(req, res, model, stream, protocol);
            if (!chat_opt.has_value()) { return; }
            Chat chat = std::move(chat_opt.value());

            // Register before a streaming response defers execution to its content provider.
            auto stop = begin_chat();

            // 3. Execution
            if (stream) { execute_streaming_chat(res, chat, model, protocol, stop); }
            else { execute_normal_chat(res, chat, model, protocol, stop); }
        }
        catch (const std::invalid_argument& error)
        {
            res.status = 400;
            const auto body =
                is_openai ?
                    nlohmann::json { { "error",
                                       { { "message", error.what() }, { "type", "invalid_request_error" } } } } :
                    nlohmann::json { { "error", error.what() } };
            res.set_content(body.dump(), "application/json");
        }
        catch (const std::exception& e)
        {
            logger_->error("Error in chat handler: {}", e.what());
            res.status                = 500;
            nlohmann::json error_body = { { "error", e.what() } };
            if (is_openai) { error_body = { { "error", { { "message", e.what() }, { "type", "internal_error" } } } }; }
            res.set_content(error_body.dump(), "application/json");
        }
    }

    namespace
    {
        std::string multipart_field(const httplib::Request& req, const char* field, const char* fallback)
        {
            if (req.has_param(field)) { return req.get_param_value(field); }
            if (req.has_file(field)) { return req.get_file_value(field).content; }
            return fallback;
        }

        bool multipart_stream(const httplib::Request& req)
        {
            const auto value = multipart_field(req, "stream", "");
            return value == "true" || value == "1" || value == "True";
        }

        std::shared_ptr<FILE> read_audio_upload(const httplib::Request& req)
        {
            const auto file = req.get_file_value("file");
            return open_audio_upload({ reinterpret_cast<const uint8_t*>(file.content.data()), file.content.size() });
        }
    } // namespace

    void Web::handle_audio_transcriptions(const httplib::Request& req, httplib::Response& res, const std::string& task)
    {
        set_cors_headers(res);
        try
        {
            if (!req.has_file("file")) { throw std::invalid_argument("No 'file' part"); }
            if (!models_.whisper)
            {
                if (models_.target->supports_audio() && task == "transcribe")
                {
                    handle_gemma_transcription(req, res);
                    return;
                }
                res.status = 503;
                res.set_content(R"({"error": "Whisper model not loaded"})", "application/json");
                return;
            }

            auto upload   = read_audio_upload(req);
            auto language = multipart_field(req, "language", "auto");
            if (language.empty()) { language = "auto"; }
            TranscriptionOptions options { std::move(language), task };
            options.stop = begin_chat();
            if (multipart_stream(req))
            {
                execute_streaming_audio_transcription(res, std::move(upload), std::move(options));
                return;
            }

            std::lock_guard lock(generation_mutex_);
            auto result = models_.whisper->transcribe(audio_upload_path(upload.get()), options);
            if (result.finish == FinishReason::Cancelled)
            {
                res.status = 409;
                res.set_content(make_cancellation_error().dump(), "application/json");
                return;
            }
            nlohmann::json response = { { "text", result.text },
                                        { "language", result.language },
                                        { "task", result.task },
                                        { "no_speech_prob", result.no_speech_prob } };
            if (result.avg_logprob) { response["avg_logprob"] = *result.avg_logprob; }
            res.set_content(response.dump(), "application/json");
        }
        catch (const std::invalid_argument& error)
        {
            res.status = 400;
            res.set_content(nlohmann::json { { "error", error.what() } }.dump(), "application/json");
        }
        catch (const std::exception& error)
        {
            logger_->error("Error in transcription: {}", error.what());
            res.status = 500;
            res.set_content(nlohmann::json { { "error", error.what() } }.dump(), "application/json");
        }
    }

    void Web::handle_gemma_transcription(const httplib::Request& req, httplib::Response& res)
    {
        const auto format = multipart_field(req, "response_format", "json");
        const bool stream = multipart_stream(req);
        if ((format != "json" && format != "text") || (stream && format != "json"))
        {
            throw std::invalid_argument("Gemma transcription supports json or text, and requires json to stream");
        }

        auto language = multipart_field(req, "language", "auto");
        if (language == "auto") { language.clear(); }
        if (!language.empty())
        {
            if (language.size() != 2
                || language.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                       != std::string::npos)
            {
                throw std::invalid_argument("language must be a two-letter ISO-639-1 code or 'auto'");
            }
            for (auto& ch : language) { ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); }
        }
        std::string instruction = language.empty() ? "Transcribe this speech in its original language." :
                                                     fmt::format("Transcribe this speech in the language identified by "
                                                                 "ISO-639-1 code '{}' into text in that same language.",
                                                                 language);
        instruction += " Return only the transcription on one line, without explanations. Write numbers using digits "
                       "rather than spelling them out.";
        const auto context = multipart_field(req, "prompt", "");
        if (!context.empty()) { instruction += "\nTranscription context: " + context; }

        auto upload = read_audio_upload(req);
        auto chat   = models_.target->create_chat();
        chat.set_enable_thinking(false);
        auto messages = chat.get_messages();
        messages.push_back({ { "role", "user" },
                             { "content",
                               { { { "type", "text" }, { "text", instruction } },
                                 { { "type", "audio" }, { "audio", audio_upload_path(upload.get()) } } } } });
        chat.set_messages(std::move(messages));
        const auto stop = begin_chat();

        auto prepared = stream ? models_.target->prepare_streaming_chat(chat) : nullptr;
        auto execute  = [this, chat = std::move(chat), upload = std::move(upload), language, stop,
                        prepared = std::move(prepared)](httplib::DataSink* sink) {
            GenerationOptions options;
            options.reject_oversized_prompt = true;
            std::stop_source stream_stop;
            std::stop_callback upstream(stop, [&] { stream_stop.request_stop(); });
            options.stop = stream_stop.get_token();
            std::optional<double> ttft, tps;
            if (sink)
            {
                options.callbacks.info = [&](const std::string& metric, double value) {
                    if (metric == "ttft") { ttft = value; }
                    else if (metric == "tps") { tps = value; }
                };
                options.callbacks.text = [&](const std::string& text, bool, bool) {
                    if (text.empty()) { return; }
                    const auto chunk = format_audio_sse_chunk(text, "transcribe", false);
                    if (!sink->write(chunk.data(), chunk.size())) { stream_stop.request_stop(); }
                };
            }
            auto result = run_chat(chat, options, prepared.get());
            std::optional<std::string> requested_language;
            if (!language.empty()) { requested_language = language; }
            if (sink)
            {
                std::string finish = "stop";
                if (result.finish == FinishReason::Cancelled) { finish = "cancelled"; }
                if (result.finish == FinishReason::Length) { finish = "length"; }
                const auto chunk =
                    format_audio_sse_chunk("", "transcribe", true, finish, ttft, tps, requested_language, "transcribe")
                    + "data: [DONE]\n\n";
                sink->write(chunk.data(), chunk.size());
            }
            return result;
        };

        if (!stream)
        {
            auto result = execute(nullptr);
            if (result.finish == FinishReason::Cancelled)
            {
                res.status = 409;
                res.set_content(make_cancellation_error().dump(), "application/json");
                return;
            }
            auto text               = trim(std::move(result.text));
            nlohmann::json response = { { "text", text }, { "task", "transcribe" } };
            if (!language.empty()) { response["language"] = language; }
            res.set_content(format == "text" ? text : response.dump(),
                            format == "text" ? "text/plain; charset=utf-8" : "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [execute](size_t, httplib::DataSink& sink) {
            try
            {
                execute(&sink);
            }
            catch (const std::exception& error)
            {
                const auto body =
                    nlohmann::json { { "object", "audio.transcription.error" }, { "error", error.what() } };
                const auto chunk = "data: " + body.dump() + "\n\ndata: [DONE]\n\n";
                sink.write(chunk.data(), chunk.size());
            }
            sink.done();
            return true;
        });
    }

    void Web::execute_streaming_audio_transcription(httplib::Response& res,
                                                    std::shared_ptr<FILE> upload,
                                                    TranscriptionOptions options)
    {
        const auto task = options.task;
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");

        res.set_chunked_content_provider("text/event-stream", [this, upload = std::move(upload),
                                                               options = std::move(options),
                                                               task](size_t offset, httplib::DataSink& sink) mutable {
            (void) offset;
            std::optional<double> ttft_value;
            std::optional<double> tps_value;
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
                if (text.empty()) { return; }
                std::string chunk = format_audio_sse_chunk(text, task, false);
                sink.write(chunk.data(), chunk.size());
            };

            try
            {
                options.callbacks.info = info_callback;
                options.callbacks.text = text_callback;
                std::lock_guard lock(generation_mutex_);
                auto result = models_.whisper->transcribe(audio_upload_path(upload.get()), options);
                std::string chunk =
                    format_audio_sse_chunk(
                        "", task, true,
                        result.finish == FinishReason::Cancelled ? "interrupted" : finish_reason.value_or("stop"),
                        ttft_value, tps_value, result.language, result.task, result.no_speech_prob, result.avg_logprob)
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

        bool get_json_bool(const nlohmann::json& json_data, const char* key, bool default_value)
        {
            if (!json_data.contains(key)) { return default_value; }
            const auto& value = json_data.at(key);
            if (value.is_boolean()) { return value.get<bool>(); }
            if (value.is_string())
            {
                auto text = value.get<std::string>();
                return text == "true" || text == "1" || text == "True";
            }
            return default_value;
        }

        bool is_thinking_requested(const nlohmann::json& json_data, bool default_value, ChatProtocol protocol)
        {
            if (protocol != ChatProtocol::OpenAI) { return get_json_bool(json_data, "think", default_value); }

            bool enable_thinking = get_json_bool(json_data, "enable_thinking", default_value);
            if (json_data.contains("chat_template_kwargs") && json_data.at("chat_template_kwargs").is_object())
            {
                enable_thinking =
                    get_json_bool(json_data.at("chat_template_kwargs"), "enable_thinking", enable_thinking);
            }
            return enable_thinking;
        }

        // Overwrites value when the key holds a string; leaves it alone when the key is absent or null.
        // Returns false when the key is present with any other type, so the caller can reject the request
        // instead of silently falling back to the default.
        bool try_read_json_string(const nlohmann::json& json_data, const std::string& key, std::string& value)
        {
            if (!json_data.contains(key)) { return true; }
            const auto& json_value = json_data.at(key);
            if (json_value.is_null()) { return true; }
            if (!json_value.is_string()) { return false; }
            value = json_value.get<std::string>();
            return true;
        }

        // OpenAI exposes reasoning_effort at the top level; also honor chat_template_kwargs.
        // Returns nullopt when either location holds a non-string value.
        std::optional<std::string> find_reasoning_effort(const nlohmann::json& json_data,
                                                         const std::string& default_value)
        {
            std::string reasoning_effort = default_value;
            if (!try_read_json_string(json_data, "reasoning_effort", reasoning_effort)) { return std::nullopt; }
            if (json_data.contains("chat_template_kwargs") && json_data.at("chat_template_kwargs").is_object())
            {
                if (!try_read_json_string(json_data.at("chat_template_kwargs"), "reasoning_effort", reasoning_effort))
                {
                    return std::nullopt;
                }
            }
            return reasoning_effort;
        }

    } // namespace

    std::optional<Chat> Web::prepare_chat_context(const httplib::Request& req,
                                                  httplib::Response& res,
                                                  std::string& model,
                                                  bool& stream,
                                                  ChatProtocol protocol)
    {
        auto json_data = nlohmann::json::parse(req.body);
        model          = json_data.value("model", "default-model");
        stream         = json_data.value("stream", false);

        Chat chat                   = models_.target->create_chat();
        const bool enable_thinking  = is_thinking_requested(json_data, enable_thinking_, protocol);
        const auto reasoning_format = get_reasoning_format_for_model(models_.target->get_model_type());
        if (enable_thinking && reasoning_format == ReasoningFormat::None)
        {
            res.status = 400;
            res.set_content(R"({"error": "Thinking is not supported for this model"})", "application/json");
            return std::nullopt;
        }
        chat.set_enable_thinking(enable_thinking);
        const auto reasoning_effort = find_reasoning_effort(json_data, chat.get_reasoning_effort());
        if (!reasoning_effort.has_value())
        {
            res.status = 400;
            res.set_content(R"({"error": "reasoning_effort must be a string"})", "application/json");
            return std::nullopt;
        }
        if (*reasoning_effort != "low" && *reasoning_effort != "medium" && *reasoning_effort != "high")
        {
            res.status = 400;
            res.set_content(R"({"error": "reasoning_effort must be 'low', 'medium' or 'high'"})", "application/json");
            return std::nullopt;
        }
        chat.set_reasoning_effort(*reasoning_effort);
        bool tools_enabled = true;
        if (json_data.contains("tool_choice") && !json_data["tool_choice"].is_null())
        {
            if (!json_data["tool_choice"].is_string())
            {
                res.status = 400;
                res.set_content(R"({"error": "Only tool_choice 'auto' or 'none' is supported"})", "application/json");
                return std::nullopt;
            }
            const auto tool_choice = json_data["tool_choice"].get<std::string>();
            if (tool_choice == "none") { tools_enabled = false; }
            else if (tool_choice != "auto")
            {
                res.status = 400;
                res.set_content(R"({"error": "Only tool_choice 'auto' or 'none' is supported"})", "application/json");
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
            res.set_content(R"({"error": "tools are not supported by /api/generate"})", "application/json");
            return std::nullopt;
        }
        if (tools_enabled && json_data.contains("tools"))
        {
            chat.set_tools(nlohmann::ordered_json(json_data["tools"]));
        }

        if (json_data.contains("messages"))
        {
            auto internal_messages = parse_endpoint_messages(json_data["messages"]);
            chat.set_messages(internal_messages);
        }
        else if (json_data.contains("prompt"))
        {
            chat.add_query(json_data["prompt"]);
            if (protocol == ChatProtocol::OllamaGenerate && json_data.contains("images"))
            {
                auto messages             = chat.get_messages();
                messages.back()["images"] = json_data["images"];
                chat.set_messages(parse_endpoint_messages(messages));
            }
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
        nlohmann::json convert_openai_tool_calls_to_ollama(const nlohmann::json& openai_tool_calls);

        std::vector<std::string> get_tool_names(const nlohmann::ordered_json& tools)
        {
            std::vector<std::string> names;
            if (!tools.is_array()) { return names; }

            for (const auto& tool : tools)
            {
                if (tool.is_object() && tool.contains("function") && tool["function"].is_object()
                    && tool["function"].contains("name") && tool["function"]["name"].is_string())
                {
                    names.push_back(tool["function"]["name"].get<std::string>());
                }
            }
            return names;
        }
    } // namespace

    void Web::execute_streaming_chat(httplib::Response& res,
                                     Chat& chat,
                                     const std::string& model,
                                     ChatProtocol protocol,
                                     const std::stop_token& stop)
    {
        const bool is_openai = protocol == ChatProtocol::OpenAI;
        res.set_header("Content-Type", is_openai ? "text/event-stream" : "application/x-ndjson");
        res.set_header("Cache-Control", "no-cache");
        res.set_header("Connection", "keep-alive");

        res.set_chunked_content_provider(
            is_openai ? "text/event-stream" : "application/x-ndjson",
            [this, chat, model, protocol, stop,
             prepared = models_.target->prepare_streaming_chat(chat)](size_t offset, httplib::DataSink& sink) {
                (void) offset;
                const bool is_openai     = protocol == ChatProtocol::OpenAI;
                const auto created       = std::time(nullptr);
                const auto completion_id = "chatcmpl-" + std::to_string(created);
                const bool has_tools     = chat.has_tools();
                bool sent_initial_chunk  = false;
                bool ttft_sent           = false;
                std::optional<double> ttft_value;
                std::optional<double> tps_value;
                ToolCallStreamParser tool_parser(models_.target->get_tool_call_format(),
                                                 get_tool_names(chat.get_tools()));
                const auto reasoning_format       = get_reasoning_format_for_model(models_.target->get_model_type());
                const auto& messages              = chat.get_messages();
                const bool prompt_opens_reasoning = reasoning_format == ReasoningFormat::Gemma4 && !messages.empty()
                                                    && messages.back().value("role", std::string {}) == "tool";
                ReasoningStreamParser reasoning_parser(reasoning_format, chat.is_thinking_enabled(),
                                                       prompt_opens_reasoning);
                nlohmann::json pending_ollama_tool_calls = nullptr;

                auto send_openai_initial = [&]() {
                    if (sent_initial_chunk) { return; }
                    nlohmann::json initial_chunk;
                    initial_chunk["id"]                 = completion_id;
                    initial_chunk["object"]             = "chat.completion.chunk";
                    initial_chunk["created"]            = created;
                    initial_chunk["model"]              = model;
                    initial_chunk["system_fingerprint"] = "fp_sima_vlm";
                    initial_chunk["choices"] =
                        nlohmann::json::array({ { { "index", 0 },
                                                  { "delta", { { "role", "assistant" }, { "content", nullptr } } },
                                                  { "finish_reason", nullptr } } });
                    std::string initial_output = "data: " + initial_chunk.dump() + "\n\n";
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
                    if (text.empty()) { return; }
                    if (is_openai)
                    {
                        send_openai_initial();
                        auto chunk = format_openai_sse_chunk(text, model, completion_id, created, false, std::nullopt,
                                                             take_ttft_once(), tps_value, from_draft, reasoning);
                        sink.write(chunk.data(), chunk.size());
                    }
                    else
                    {
                        auto chunk = format_ollama_ndjson_chunk(text, model, protocol, false, std::nullopt,
                                                                take_ttft_once(), tps_value, from_draft, reasoning);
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
                    if (tps_value.has_value()) { tool_chunk["tps"] = tps_value.value(); }
                    tool_chunk["choices"] =
                        nlohmann::json::array({ { { "index", 0 },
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
                            const auto& content = std::get<ToolCallStreamParser::Content>(event);
                            send_text(content.text, content.from_draft, false);
                        }
                        else
                        {
                            const auto& calls = std::get<ToolCallStreamParser::ToolCalls>(event).calls;
                            saw_tool_calls    = true;
                            if (is_openai) { send_openai_tool_calls(calls); }
                            else { pending_ollama_tool_calls = calls; }
                        }
                    }
                };

                auto info_callback = [&](const std::string& metric, double value) {
                    if (metric == "ttft") { ttft_value = value; }
                    if (metric == "tps") { tps_value = value; }
                };

                auto send_completion = [&](FinishReason finish) {
                    const bool interrupted = finish == FinishReason::Cancelled;
                    if (interrupted && is_openai)
                    {
                        const auto error = "data: " + make_cancellation_error().dump() + "\n\ndata: [DONE]\n\n";
                        sink.write(error.data(), error.size());
                        return;
                    }
                    if (!interrupted && has_tools) { handle_tool_parser_events(tool_parser.add("", true)); }
                    const std::string finish_reason =
                        interrupted    ? "interrupted" :
                        saw_tool_calls ? "tool_calls" :
                                         (finish == FinishReason::Length ? "length" : "stop");
                    if (is_openai)
                    {
                        send_openai_initial();
                        auto formatted_chunk =
                            format_openai_sse_chunk("", model, completion_id, created, true, finish_reason)
                            + "data: [DONE]\n\n";
                        sink.write(formatted_chunk.data(), formatted_chunk.size());
                    }
                    else
                    {
                        nlohmann::json final_obj = {
                            { "model", model },
                            { "created_at", get_iso_timestamp() },
                            { "done", true },
                            { "finish_reason", finish_reason },
                        };
                        if (ttft_value.has_value()) { final_obj["ttft"] = *ttft_value; }
                        if (tps_value.has_value()) { final_obj["tps"] = *tps_value; }
                        if (protocol == ChatProtocol::OllamaChat)
                        {
                            nlohmann::json message = { { "role", "assistant" }, { "content", "" } };
                            if (!pending_ollama_tool_calls.is_null())
                            {
                                message["tool_calls"] = convert_openai_tool_calls_to_ollama(pending_ollama_tool_calls);
                            }
                            final_obj["message"] = std::move(message);
                        }
                        else { final_obj["response"] = ""; }
                        auto formatted_chunk = final_obj.dump() + "\n";
                        sink.write(formatted_chunk.data(), formatted_chunk.size());
                    }
                };

                auto text_callback = [&](const std::string& text, bool stream_end, bool from_draft) {
                    for (auto& event : reasoning_parser.add(text, stream_end, from_draft))
                    {
                        if (event.reasoning)
                        {
                            send_text(event.text, event.from_draft, true);
                            continue;
                        }

                        if (has_tools)
                        {
                            handle_tool_parser_events(tool_parser.add(event.text, false, event.from_draft));
                        }
                        else { send_text(event.text, event.from_draft, false); }
                    }
                };

                GenerationOptions options;
                options.callbacks.info = info_callback;
                options.callbacks.text = text_callback;
                options.stop           = stop;
                try
                {
                    send_completion(run_chat(chat, options, prepared.get()).finish);
                }
                catch (const std::exception& error)
                {
                    logger_->error("Streaming chat failed: {}", error.what());
                    return false;
                }
                sink.done();
                return true;
            });
    }

    namespace
    {
        nlohmann::json convert_openai_tool_calls_to_ollama(const nlohmann::json& openai_tool_calls)
        {
            nlohmann::json out = nlohmann::json::array();
            if (!openai_tool_calls.is_array()) { return out; }
            for (const auto& tool_call : openai_tool_calls)
            {
                if (!tool_call.contains("function") || !tool_call["function"].is_object()) { continue; }
                const auto& function = tool_call["function"];
                nlohmann::json args  = nlohmann::json::object();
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
                    else if (function["arguments"].is_object()) { args = function["arguments"]; }
                }
                out.push_back({
                    { "function",
                      {
                          { "name", function.value("name", std::string {}) },
                          { "arguments", args },
                      } },
                });
            }
            return out;
        }
    } // namespace


    void Web::execute_normal_chat(httplib::Response& res,
                                  Chat& chat,
                                  const std::string& model,
                                  ChatProtocol protocol,
                                  std::stop_token stop)
    {
        std::string reasoning_response;
        std::string full_response;
        const auto reasoning_format       = get_reasoning_format_for_model(models_.target->get_model_type());
        const auto& messages              = chat.get_messages();
        const bool prompt_opens_reasoning = reasoning_format == ReasoningFormat::Gemma4 && !messages.empty()
                                            && messages.back().value("role", std::string {}) == "tool";
        ReasoningStreamParser reasoning_parser(reasoning_format, chat.is_thinking_enabled(), prompt_opens_reasoning);

        auto info_callback = [](const std::string&, double) {
        };

        auto text_callback = [&](const std::string& text, bool stream_end, bool from_draft) {
            for (auto& event : reasoning_parser.add(text, stream_end, from_draft))
            {
                if (event.reasoning) { reasoning_response += event.text; }
                else { full_response += event.text; }
            }
        };

        GenerationOptions options;
        options.callbacks.info = info_callback;
        options.callbacks.text = text_callback;
        options.stop           = std::move(stop);
        const auto finish      = run_chat(chat, options).finish;
        const bool interrupted = finish == FinishReason::Cancelled;
        if (interrupted && protocol == ChatProtocol::OpenAI)
        {
            res.status = 409;
            res.set_content(make_cancellation_error().dump(), "application/json");
            return;
        }

        std::string finish_reason = finish == FinishReason::Length ? "length" : "stop";
        nlohmann::json tool_calls = nullptr;
        if (interrupted)
        {
            finish_reason = "interrupted";
            full_response.clear();
            reasoning_response.clear();
        }
        else if (chat.has_tools())
        {
            tool_calls = try_parse_tool_calls(models_.target->get_tool_call_format(), full_response,
                                              get_tool_names(chat.get_tools()));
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
            else { message["content"] = full_response; }
            if (!reasoning_response.empty()) { message["reasoning_content"] = reasoning_response; }
            response = { { "id", "chatcmpl-" + std::to_string(std::time(nullptr)) },
                         { "object", "chat.completion" },
                         { "created", std::time(nullptr) },
                         { "model", model },
                         { "choices",
                           { { { "index", 0 }, { "message", message }, { "finish_reason", finish_reason } } } } };
        }
        else if (protocol == ChatProtocol::OllamaChat)
        {
            nlohmann::json message = { { "role", "assistant" } };
            if (!tool_calls.is_null())
            {
                message["content"]    = "";
                message["tool_calls"] = convert_openai_tool_calls_to_ollama(tool_calls);
            }
            else { message["content"] = full_response; }
            if (!reasoning_response.empty()) { message["thinking"] = reasoning_response; }
            response = { { "model", model },
                         { "created_at", get_iso_timestamp() },
                         { "message", message },
                         { "done", true },
                         { "finish_reason", finish_reason } };
        }
        else
        {
            response = { { "model", model },
                         { "created_at", get_iso_timestamp() },
                         { "response", tool_calls.is_null() ? full_response : std::string("") },
                         { "done", true },
                         { "finish_reason", finish_reason } };
            if (!reasoning_response.empty()) { response["thinking"] = reasoning_response; }
        }
        res.set_content(response.dump(), "application/json");
    }


    void Web::handle_set_lora(const httplib::Request& req, httplib::Response& res)
    {
        set_cors_headers(res);

        auto json_data = nlohmann::json::parse(req.body);
        if (!json_data.contains("name"))
        {
            res.status = 400;
            res.set_content(R"({"error": "Missing name"})", "application/json");
            return;
        }

        stop_chat();

        try
        {
            std::lock_guard lock(generation_mutex_);
            models_.target->set_reloc(json_data["name"]);
            res.status = 200;
            logger_->info("Set LoRA weights completed.");
        }
        catch (const std::exception& e)
        {
            logger_->error("Failed to set LoRA weights");
            res.status                = 500;
            nlohmann::json error_body = { { "error", e.what() } };
            res.set_content(error_body.dump(), "application/json");
        }
    }


    void Web::handle_unset_lora(const httplib::Request& req, httplib::Response& res)
    {
        set_cors_headers(res);

        stop_chat();
        std::lock_guard lock(generation_mutex_);
        models_.target->unset_reloc();

        // Send response immediately
        res.status = 200;
        logger_->info("Set LoRA weights completed.");
    }


} // namespace simaai::llima
