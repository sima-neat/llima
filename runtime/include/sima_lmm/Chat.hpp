#pragma once

#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>


namespace simaai::llima
{

    class VlmHelper;

    // Caller-owned conversation messages, tools, image paths and thinking settings.
    // Pass it to generate() and add responses to retain conversation history.
    class Chat
    {
    public:

        explicit Chat(VlmHelper& vlm_helper);
        void SetSystemPrompt(std::string system_prompt);
        void ClearSystemPrompt();

        void                      AddQuery(std::string query);
        [[nodiscard]] std::string GetLastQuery() const;
        void                      UpdateLastQuery(std::string query);

        void AddResponse(std::string response);

        void                                        SetMessages(nlohmann::ordered_json messages);
        [[nodiscard]] const nlohmann::ordered_json& GetMessages() const { return m_Messages; }
        void                                        ClearMessages();

        void                                        SetTools(nlohmann::ordered_json tools);
        [[nodiscard]] const nlohmann::ordered_json& GetTools() const { return m_Tools; }
        [[nodiscard]] bool                          HasTools() const { return m_Tools.is_array() && !m_Tools.empty(); }

        void               SetEnableThinking(bool enable_thinking) { m_EnableThinking = enable_thinking; }
        [[nodiscard]] bool IsThinkingEnabled() const { return m_EnableThinking; }

        void SetReasoningEffort(std::string reasoning_effort)
        {
            m_ReasoningEffort = std::move(reasoning_effort);
        }
        [[nodiscard]] const std::string& GetReasoningEffort() const { return m_ReasoningEffort; }

        void                                                    AddImage(std::filesystem::path image_path);
        void                                                    ClearImages();
        [[nodiscard]] const std::vector<std::filesystem::path>& GetImages() const { return m_Images; }

        void ClearHistory()
        {
            ClearMessages();
            ClearImages();
        }
        void PrintHistory() const { std::cout << m_Messages << '\n'
                                              << std::flush; }

    protected:

        bool                               m_IsMultimodal;
        nlohmann::ordered_json             m_Messages;
        nlohmann::ordered_json             m_Tools;
        std::vector<std::filesystem::path> m_Images;
        bool                               m_EnableThinking  = false;
        std::string                        m_ReasoningEffort = "low";
    };


} // namespace simaai::llima
