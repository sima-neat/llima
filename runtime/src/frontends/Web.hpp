
#pragma once

#include <atomic>
#include <ctime>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>

#include "Chat.hpp"
#include "Utils.hpp"
#include "VisionLanguageModel.hpp"
#include "WhisperModel.hpp"
#include "ZonosModel.hpp"
#include "frontends/FrontendSupport.hpp"

#include <httplib.h>


#include "Export.hpp"


namespace simaai::llima
{

    enum class ChatProtocol
    {
        OpenAI,
        OllamaChat,
        OllamaGenerate,
    };

    // HTTP frontend that owns models and adapts OpenAI/Ollama requests and streaming responses.
    class SIMA_LLIMA_EXPORT Web
    {
    public:

        Web(const std::optional<std::filesystem::path>& vlm_model_path,
            std::optional<std::filesystem::path> whisper_model_path,
            std::optional<std::filesystem::path> draft_model_path,
            std::optional<std::string> system_prompt,
            std::optional<std::string> chat_template,
            bool enable_thinking                                = false,
            std::optional<std::filesystem::path> tts_model_path = std::nullopt);
        ~Web();

        void run();
        void stop();

    private:

        std::stop_token begin_chat();
        void stop_chat();
        ChatResult run_chat(const Chat& chat, const GenerationOptions& options);
        bool require_chat_model(httplib::Response& res);
        void handle_stop(const httplib::Request& req, httplib::Response& res);
        void handle_set_lora(const httplib::Request& req, httplib::Response& res);
        void handle_unset_lora(const httplib::Request& req, httplib::Response& res);

        // Endpoints Handlers
        void handle_chat_completions(const httplib::Request& req, httplib::Response& res, ChatProtocol protocol);
        void handle_speech(const httplib::Request& req, httplib::Response& res);
        void handle_audio_transcriptions(const httplib::Request& req, httplib::Response& res, const std::string& task);

        // Helpers
        void set_cors_headers(httplib::Response& res);
        nlohmann::ordered_json parse_endpoint_messages(const nlohmann::json& messages);
        std::string format_openai_sse_chunk(const std::string& content,
                                            const std::string& model,
                                            const std::string& completion_id,
                                            std::time_t created,
                                            bool finished,
                                            const std::optional<std::string>& finish_reason = std::nullopt,
                                            std::optional<double> ttft                      = std::nullopt,
                                            std::optional<double> tps                       = std::nullopt,
                                            bool from_draft                                 = false,
                                            bool reasoning                                  = false);
        std::string format_ollama_ndjson_chunk(const std::string& content,
                                               const std::string& model,
                                               ChatProtocol protocol,
                                               bool finished,
                                               std::optional<std::string> finish_reason = std::nullopt,
                                               std::optional<double> ttft               = std::nullopt,
                                               std::optional<double> tps                = std::nullopt,
                                               bool from_draft                          = false,
                                               bool reasoning                           = false);
        std::string format_audio_sse_chunk(const std::string& text,
                                           const std::string& event_task,
                                           bool finished,
                                           const std::optional<std::string>& finish_reason = std::nullopt,
                                           std::optional<double> ttft                      = std::nullopt,
                                           std::optional<double> tps                       = std::nullopt,
                                           std::optional<std::string> language             = std::nullopt,
                                           std::optional<std::string> task                 = std::nullopt,
                                           std::optional<float> no_speech_prob             = std::nullopt,
                                           std::optional<float> avg_logprob                = std::nullopt);

        // Helpers for chat completion
        std::optional<Chat> prepare_chat_context(const httplib::Request& req,
                                                 httplib::Response& res,
                                                 std::string& model,
                                                 bool& stream,
                                                 ChatProtocol protocol);

        void execute_streaming_chat(httplib::Response& res,
                                    Chat& chat,
                                    const std::string& model,
                                    ChatProtocol protocol,
                                    const std::stop_token& stop);

        void execute_normal_chat(httplib::Response& res,
                                 Chat& chat,
                                 const std::string& model,
                                 ChatProtocol protocol,
                                 std::stop_token stop);
        void execute_streaming_audio_transcription(httplib::Response& res,
                                                   const std::string& language,
                                                   const std::string& task);
        SingleInstance<Web> instance_; // First: claimed before any model loads.
        FrontendModels models_;
        std::unique_ptr<ZonosModel> speech_;
        std::atomic<uint64_t> speech_interrupts_ { 0 };
        bool enable_thinking_;
        std::mutex stop_mutex_;
        std::stop_source chat_stop_ { std::nostopstate };
        std::mutex generation_mutex_; // Serialize generation with HTTP adapter changes.

        // HTTP server. For HTTPS, use SSLServer and define CPPHTTPLIB_OPENSSL_SUPPORT before
        // including the httplib.h header.
        httplib::Server http_server_;

        // Logging.
        std::shared_ptr<spdlog::logger> logger_;

        inline static const uint32_t ServerPort       = 9998;
        inline static const std::string AudioFileName = "/tmp/audio.webm";

        SigintStop<Web> sigint_; // Last: see SigintStop.
    };


} // namespace simaai::llima
