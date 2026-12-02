#include <fmt/ranges.h>

#include "Chat.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{


    Chat::Chat(VlmHelper& vlm_helper) :
        is_multimodal_(vlm_helper.is_multimodal()),
        enable_thinking_(vlm_helper.is_thinking_enabled()),
        reasoning_effort_(vlm_helper.get_reasoning_effort())
    {
        auto system_prompt = vlm_helper.get_system_prompt().value_or("");
        if (!system_prompt.empty())
        {
            set_system_prompt(system_prompt);
        }
    }


    void Chat::set_system_prompt(std::string system_prompt)
    {
        if (system_prompt.empty())
        {
            clear_system_prompt();
            return;
        }

        // System/developer content is consumed as a plain string by Gemma4 and other chat templates.
        nlohmann::ordered_json system_message;
        system_message["role"]    = "system";
        system_message["content"] = std::move(system_prompt);
        messages_                 = nlohmann::ordered_json::array({ system_message });
    }


    void Chat::clear_system_prompt()
    {
        if (!messages_.empty() && messages_[0]["role"] == "system")
        {
            messages_.erase(messages_.begin());
        }
        clear_history();
    }


    void Chat::add_query(std::string query)
    {
        if (!is_multimodal_)
        {
            messages_.push_back({ { "role", "user" }, { "content", std::move(query) } });
            return;
        }

        // Check how many images need to be added to this message in addition to the query.
        uint32_t num_images_in_messages = 0;
        for (const auto& message : messages_)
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
        if (!images_.empty())
        {
            for (uint32_t i = num_images_in_messages; i < images_.size(); ++i)
            {
                content.push_back({ { "type", "image" }, { "image", images_[i].string() } });
            }
        }
        content.push_back({ { "type", "text" }, { "text", std::move(query) } });
        messages_.push_back({ { "role", "user" }, { "content", std::move(content) } });
    }


    std::string Chat::get_last_query() const
    {
        if (!messages_.empty() && messages_.back()["role"] == "user")
        {
            if (is_multimodal_)
            {
                for (const auto& item : messages_.back()["content"])
                {
                    if (item["type"] == "text")
                    {
                        return item["text"];
                    }
                }
            }
            else
            {
                return messages_.back()["content"];
            }
        }
        throw std::runtime_error("Unable to find the last query");
    }


    void Chat::update_last_query(std::string query)
    {
        if (!messages_.empty() && messages_.back()["role"] == "user")
        {
            if (is_multimodal_)
            {
                for (auto& item : messages_.back()["content"])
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
                messages_.back()["content"] = std::move(query);
                return;
            }
        }
        throw std::runtime_error("Unable to find the last query");
    }


    void Chat::add_response(std::string response)
    {
        nlohmann::ordered_json message;
        message["role"] = "assistant";
        if (is_multimodal_)
        {
            message["content"].push_back({ { "type", "text" }, { "text", std::move(response) } });
        }
        else
        {
            message["content"] = std::move(response);
        }
        messages_.push_back(message);
    }


    void Chat::set_messages(nlohmann::ordered_json messages)
    {
        if (messages.is_string())
        {
            clear_history();
            add_query(messages);
        }
        else
        {
            assert(images_.empty());
            messages_ = std::move(messages);
        }
    }


    void Chat::clear_messages()
    {
        if (messages_.empty() || messages_[0]["role"] != "system")
        {
            messages_.clear();
        }
        else
        {
            messages_.erase(messages_.begin() + 1, messages_.end());
        }
    }


    void Chat::set_tools(nlohmann::ordered_json tools)
    {
        tools_ = std::move(tools);
    }


    void Chat::add_image(std::filesystem::path image_path)
    {
        images_.emplace_back(std::move(image_path));
    }


    void Chat::clear_images()
    {
        images_.clear();
    }


} // namespace simaai::llima
