
#pragma once

#include <csignal>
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

        Web(
            const std::filesystem::path&         vlm_model_path,
            std::optional<std::filesystem::path> whisper_model_path,
            std::optional<std::filesystem::path> draft_model_path,
            std::optional<std::string>           system_prompt,
            std::optional<std::string>           chat_template,
            bool                                 enable_thinking = false);
        ~Web();

        void Run();
        void Stop();

    private:

        std::stop_token BeginChat();
        void            StopChat();
        ChatResult      RunChat(const Chat& chat, const GenerationOptions& options);
        void            HandleStop(const httplib::Request& req, httplib::Response& res);
        void            HandleSetLora(const httplib::Request& req, httplib::Response& res);
        void            HandleUnsetLora(const httplib::Request& req, httplib::Response& res);

        // Endpoints Handlers
        void HandleChatCompletions(
            const httplib::Request& req,
            httplib::Response&      res,
            ChatProtocol            protocol);
        void HandleAudioTranscriptions(
            const httplib::Request& req,
            httplib::Response&      res,
            const std::string&      task);

        // Helpers
        void                   SetCorsHeaders(httplib::Response& res);
        nlohmann::ordered_json ParseEndpointMessages(const nlohmann::json& messages);
        std::string            FormatOpenaiSseChunk(
                       const std::string&                content,
                       const std::string&                model,
                       const std::string&                completion_id,
                       std::time_t                       created,
                       bool                              finished,
                       const std::optional<std::string>& finish_reason = std::nullopt,
                       std::optional<double>             ttft          = std::nullopt,
                       std::optional<double>             tps           = std::nullopt,
                       bool                              from_draft    = false,
                       bool                              reasoning     = false);
        std::string FormatOllamaNdjsonChunk(
            const std::string&         content,
            const std::string&         model,
            ChatProtocol               protocol,
            bool                       finished,
            std::optional<std::string> finish_reason = std::nullopt,
            std::optional<double>      ttft          = std::nullopt,
            std::optional<double>      tps           = std::nullopt,
            bool                       from_draft    = false,
            bool                       reasoning     = false);
        std::string FormatAudioSseChunk(
            const std::string&                text,
            const std::string&                event_task,
            bool                              finished,
            const std::optional<std::string>& finish_reason  = std::nullopt,
            std::optional<double>             ttft           = std::nullopt,
            std::optional<double>             tps            = std::nullopt,
            std::optional<std::string>        language       = std::nullopt,
            std::optional<std::string>        task           = std::nullopt,
            std::optional<float>              no_speech_prob = std::nullopt,
            std::optional<float>              avg_logprob    = std::nullopt);

        // Helpers for chat completion
        std::optional<Chat> PrepareChatContext(
            const httplib::Request& req,
            httplib::Response&      res,
            std::string&            model,
            bool&                   stream,
            ChatProtocol            protocol);

        void ExecuteStreamingChat(
            httplib::Response&     res,
            Chat&                  chat,
            const std::string&     model,
            ChatProtocol           protocol,
            const std::stop_token& stop);

        void ExecuteNormalChat(
            httplib::Response& res,
            Chat&              chat,
            const std::string& model,
            ChatProtocol       protocol,
            std::stop_token    stop);
        void ExecuteStreamingAudioTranscription(
            httplib::Response& res,
            const std::string& language,
            const std::string& task);
        std::unique_ptr<VisionLanguageModel> m_VisionLanguageModelPtr;
        std::unique_ptr<VisionLanguageModel> m_VisionLanguageDraftModelPtr;
        std::unique_ptr<WhisperModel>        m_WhisperModelPtr;
        bool                                 m_EnableThinking;
        std::mutex                           m_StopMutex;
        std::stop_source                     m_ChatStop { std::nostopstate };
        std::mutex                           m_GenerationMutex; // Serialize generation with HTTP adapter changes.

        // HTTP server. For HTTPS, use SSLServer and define CPPHTTPLIB_OPENSSL_SUPPORT before
        // including the httplib.h header.
        httplib::Server m_HttpServer;

        // Logging.
        std::shared_ptr<spdlog::logger> m_Logger;

        inline static const uint32_t    ServerPort        = 9998;
        inline static const std::string AudioFileName     = "/tmp/audio.webm";
        inline static Web*              s_SingletonPtr    = nullptr;
        inline static struct sigaction  s_OldSigintAction = {};
    };


} // namespace simaai::llima
