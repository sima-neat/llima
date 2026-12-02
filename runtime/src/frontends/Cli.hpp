#pragma once

#include <csignal>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "Chat.hpp"
#include "Utils.hpp"
#include "VisionLanguageModel.hpp"
#include "WhisperModel.hpp"
#include "frontends/ReadlineHelper.hpp"


#include "Export.hpp"


namespace simaai::llima
{

    // Interactive frontend that owns its loaded models and conversation.
    // Translates terminal commands into generation, transcription and adapter operations.
    class SIMA_LLIMA_EXPORT Cli
    {
    public:

        Cli(
            const std::filesystem::path&         vlm_model_path,
            std::optional<std::filesystem::path> whisper_model_path,
            std::optional<std::filesystem::path> draft_model_path,
            std::optional<std::string>           system_prompt,
            std::optional<std::string>           chat_template);
        ~Cli();

        void Run();
        void Stop();

    private:

        std::unique_ptr<VisionLanguageModel> m_VisionLanguageModelPtr;
        std::unique_ptr<WhisperModel>        m_WhisperModelPtr;
        std::unique_ptr<VisionLanguageModel> m_VisionLanguageDraftModelPtr;

        // Logging.
        std::shared_ptr<spdlog::logger> m_Logger;

        static const std::string Commands;

        inline static Cli*             s_SingletonPtr    = nullptr;
        inline static struct sigaction s_OldSigintAction = {};
    };


} // namespace simaai::llima
