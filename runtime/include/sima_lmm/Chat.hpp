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
        void set_system_prompt(std::string system_prompt);
        void clear_system_prompt();

        void                      add_query(std::string query);
        [[nodiscard]] std::string get_last_query() const;
        void                      update_last_query(std::string query);

        void add_response(std::string response);

        void                                        set_messages(nlohmann::ordered_json messages);
        [[nodiscard]] const nlohmann::ordered_json& get_messages() const { return messages_; }
        void                                        clear_messages();

        void                                        set_tools(nlohmann::ordered_json tools);
        [[nodiscard]] const nlohmann::ordered_json& get_tools() const { return tools_; }
        [[nodiscard]] bool                          has_tools() const { return tools_.is_array() && !tools_.empty(); }

        void               set_enable_thinking(bool enable_thinking) { enable_thinking_ = enable_thinking; }
        [[nodiscard]] bool is_thinking_enabled() const { return enable_thinking_; }

        void set_reasoning_effort(std::string reasoning_effort)
        {
            reasoning_effort_ = std::move(reasoning_effort);
        }
        [[nodiscard]] const std::string& get_reasoning_effort() const { return reasoning_effort_; }

        void                                                    add_image(std::filesystem::path image_path);
        void                                                    clear_images();
        [[nodiscard]] const std::vector<std::filesystem::path>& get_images() const { return images_; }

        void clear_history()
        {
            clear_messages();
            clear_images();
        }
        void print_history() const { std::cout << messages_ << '\n'
                                               << std::flush; }

    protected:

        bool                               is_multimodal_;
        nlohmann::ordered_json             messages_;
        nlohmann::ordered_json             tools_;
        std::vector<std::filesystem::path> images_;
        bool                               enable_thinking_  = false;
        std::string                        reasoning_effort_ = "low";
    };


} // namespace simaai::llima
