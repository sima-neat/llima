#include <fmt/ranges.h>

#include "Chat.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{


    Chat::Chat(VlmHelper& vlm_helper) :
        m_IsMultimodal(vlm_helper.IsMultimodal()),
        m_EnableThinking(vlm_helper.IsThinkingEnabled()),
        m_ReasoningEffort(vlm_helper.GetReasoningEffort())
    {
        auto system_prompt = vlm_helper.GetSystemPrompt().value_or("");
        if (!system_prompt.empty())
        {
            SetSystemPrompt(system_prompt);
        }
    }


    void Chat::SetSystemPrompt(std::string system_prompt)
    {
        if (system_prompt.empty())
        {
            ClearSystemPrompt();
            return;
        }

        // System/developer content is consumed as a plain string by Gemma4 and other chat templates.
        nlohmann::ordered_json system_message;
        system_message["role"]    = "system";
        system_message["content"] = std::move(system_prompt);
        m_Messages                = nlohmann::ordered_json::array({ system_message });
    }


    void Chat::ClearSystemPrompt()
    {
        if (!m_Messages.empty() && m_Messages[0]["role"] == "system")
        {
            m_Messages.erase(m_Messages.begin());
        }
        ClearHistory();
    }


    void Chat::AddQuery(std::string query)
    {
        if (!m_IsMultimodal)
        {
            m_Messages.push_back({ { "role", "user" }, { "content", std::move(query) } });
            return;
        }

        // Check how many images need to be added to this message in addition to the query.
        uint32_t num_images_in_messages = 0;
        for (const auto& message : m_Messages)
        {
            const auto& content = message["content"];
            if (!content.is_array())
            {
                continue;
            }
            for (const auto& item : content)
            {
                if (item.at("type") == "image")
                {
                    ++num_images_in_messages;
                }
            }
        }

        nlohmann::ordered_json content;
        if (!m_Images.empty())
        {
            for (uint32_t i = num_images_in_messages; i < m_Images.size(); ++i)
            {
                content.push_back({ { "type", "image" }, { "image", m_Images[i].string() } });
            }
        }
        content.push_back({ { "type", "text" }, { "text", std::move(query) } });
        m_Messages.push_back({ { "role", "user" }, { "content", std::move(content) } });
    }


    std::string Chat::GetLastQuery() const
    {
        if (!m_Messages.empty() && m_Messages.back()["role"] == "user")
        {
            if (m_IsMultimodal)
            {
                for (const auto& item : m_Messages.back()["content"])
                {
                    if (item["type"] == "text")
                    {
                        return item["text"];
                    }
                }
            }
            else
            {
                return m_Messages.back()["content"];
            }
        }
        throw std::runtime_error("Unable to find the last query");
    }


    void Chat::UpdateLastQuery(std::string query)
    {
        if (!m_Messages.empty() && m_Messages.back()["role"] == "user")
        {
            if (m_IsMultimodal)
            {
                for (auto& item : m_Messages.back()["content"])
                {
                    if (item["type"] == "text")
                    {
                        item["text"] = std::move(query);
                        return;
                    }
                }
            }
            else
            {
                m_Messages.back()["content"] = std::move(query);
                return;
            }
        }
        throw std::runtime_error("Unable to find the last query");
    }


    void Chat::AddResponse(std::string response)
    {
        nlohmann::ordered_json message;
        message["role"] = "assistant";
        if (m_IsMultimodal)
        {
            message["content"].push_back({ { "type", "text" }, { "text", std::move(response) } });
        }
        else
        {
            message["content"] = std::move(response);
        }
        m_Messages.push_back(message);
    }


    void Chat::SetMessages(nlohmann::ordered_json messages)
    {
        if (messages.is_string())
        {
            ClearHistory();
            AddQuery(messages);
        }
        else
        {
            assert(m_Images.empty());
            m_Messages = std::move(messages);
        }
    }


    void Chat::ClearMessages()
    {
        if (m_Messages.empty() || m_Messages[0]["role"] != "system")
        {
            m_Messages.clear();
        }
        else
        {
            m_Messages.erase(m_Messages.begin() + 1, m_Messages.end());
        }
    }


    void Chat::SetTools(nlohmann::ordered_json tools)
    {
        m_Tools = std::move(tools);
    }


    void Chat::AddImage(std::filesystem::path image_path)
    {
        m_Images.emplace_back(std::move(image_path));
    }


    void Chat::ClearImages()
    {
        m_Images.clear();
    }


} // namespace simaai::llima
