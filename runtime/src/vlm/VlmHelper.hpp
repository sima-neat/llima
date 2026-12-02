#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <minja/chat-template.hpp>

#include "Chat.hpp"
#include "FileProvider.hpp"
#include "ImageProcessor.hpp"
#include "Tokenizer.hpp"
#include "VlmConfig.hpp"


namespace simaai::llima
{


    // Prepared prompt text, token IDs, reusable-prefix length and image tensors for one request.
    struct PreprocessedChat
    {
        std::string                               FormattedPrompt;
        std::vector<uint32_t>                     InputTokenIds;
        uint16_t                                  StablePrefixTokenCount;
        std::vector<std::vector<Eigen::bfloat16>> ImageTensors;
        uint32_t                                  ImageCount = 0;
    };

    // Formats and tokenizes chat prompts and preprocesses media for execution.
    class VlmHelper
    {
    public:

        // Existing devkit-directory overload; preserves source compatibility.
        VlmHelper(
            const VlmConfig&                  vlm_cfg,
            const std::filesystem::path&      devkit_dir,
            const std::optional<std::string>& system_prompt,
            std::optional<std::string>        chat_template,
            bool                              enable_thinking  = false,
            std::string                       reasoning_effort = "low");
        // Reads "devkit/..." names through files, relative to the model root.
        VlmHelper(
            const VlmConfig&                  vlm_cfg,
            FileProvider&                     files,
            const std::optional<std::string>& system_prompt,
            std::optional<std::string>        chat_template,
            bool                              enable_thinking  = false,
            std::string                       reasoning_effort = "low");
        void                                     SetSystemPrompt(const std::optional<std::string>& system_prompt);
        [[nodiscard]] std::optional<std::string> GetSystemPrompt() const { return m_SystemPrompt; }
        void                                     SetEnableThinking(bool enable_thinking) { m_EnableThinking = enable_thinking; }
        [[nodiscard]] bool                       IsThinkingEnabled() const { return m_EnableThinking; }
        void                                     SetReasoningEffort(std::string reasoning_effort)
        {
            m_ReasoningEffort = std::move(reasoning_effort);
        }
        [[nodiscard]] const std::string& GetReasoningEffort() const { return m_ReasoningEffort; }
        PreprocessedChat                 Preprocess(const Chat& chat);
        PreprocessedChat                 Preprocess(const Chat& chat, bool load_images);
        std::vector<Eigen::bfloat16>     PreprocessImage(const cv::Mat& image);

        [[nodiscard]] bool                    IsMultimodal() const { return m_VlmCfg.IsMultimodal(); }
        [[nodiscard]] bool                    SupportsImage() const { return m_VlmCfg.SupportsImage(); }
        Tokenizer*                            GetTokenizer() { return m_TokenizerPtr.get(); }
        [[nodiscard]] std::set<uint32_t>      GetStopTokenIds() const { return m_StopTokenIds; }
        [[nodiscard]] std::optional<uint32_t> GetImageTokenId() const { return m_ImageTokenId; }
        [[nodiscard]] std::optional<uint32_t> GetPadTokenId() const { return m_PadTokenId; }

    private:

        void InitChatTemplate(
            FileProvider&              files,
            const nlohmann::json&      tokenizer_config_json,
            std::optional<std::string> override_chat_template);
        void InitStopTokenIds(
            FileProvider&         files,
            const nlohmann::json* tokenizer_config_json = nullptr);
        void InitImageTokenId(const nlohmann::json& tokenizer_config_json);
        void InitPadTokenId(const nlohmann::json& tokenizer_config_json);
        void InitImageProcessor(FileProvider& files);

        const VlmConfig&                      m_VlmCfg;
        std::unique_ptr<Tokenizer>            m_TokenizerPtr;
        std::unique_ptr<minja::chat_template> m_ChatTemplatePtr;
        std::unique_ptr<ImageProcessor>       m_ImageProcessorPtr;
        std::optional<std::string>            m_SystemPrompt;
        bool                                  m_EnableThinking;
        std::string                           m_ReasoningEffort;
        std::string                           m_BosToken;
        std::set<uint32_t>                    m_StopTokenIds;
        std::optional<uint32_t>               m_ImageTokenId;
        std::optional<uint32_t>               m_PadTokenId;
    };

} // namespace simaai::llima
