#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "Chat.hpp"
#include "Utils.hpp"
#include "VisionLanguageModel.hpp"
#include "WhisperModel.hpp"
#include "frontends/FrontendSupport.hpp"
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

        static const std::string Commands;

        SingleInstance<Cli> m_Instance; // First: claimed before any model loads.
        FrontendModels      m_Models;
        SigintStop<Cli>     m_Sigint; // Last: see SigintStop.
    };


} // namespace simaai::llima
