#pragma once

#include <chrono>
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
#include "vlm/AudioPreprocessing.hpp"


namespace simaai::llima
{


    // Prepared prompt text, token IDs, reusable-prefix length and image tensors for one request.
    struct PreprocessedChat
    {
        std::string formatted_prompt;
        std::vector<uint32_t> input_token_ids;
        uint16_t stable_prefix_token_count;
        std::vector<std::vector<Eigen::bfloat16>> image_tensors;
        uint32_t image_count     = 0;
        double image_token_merge = 0.0; // Merge fraction the image placeholders were expanded with.
        std::vector<AudioInput> audio_tensors;
        std::chrono::steady_clock::duration preprocessing_time {};
    };

    // Formats and tokenizes chat prompts and preprocesses media for execution.
    class VlmHelper
    {
    public:

        // Existing devkit-directory overload; preserves source compatibility.
        VlmHelper(const VlmConfig& vlm_cfg,
                  const std::filesystem::path& devkit_dir,
                  const std::optional<std::string>& system_prompt,
                  std::optional<std::string> chat_template,
                  bool enable_thinking         = false,
                  std::string reasoning_effort = "low");
        // Reads "devkit/..." names through files, relative to the model root.
        VlmHelper(const VlmConfig& vlm_cfg,
                  FileProvider& files,
                  const std::optional<std::string>& system_prompt,
                  std::optional<std::string> chat_template,
                  bool enable_thinking         = false,
                  std::string reasoning_effort = "low");
        void set_system_prompt(const std::optional<std::string>& system_prompt);
        [[nodiscard]] std::optional<std::string> get_system_prompt() const { return system_prompt_; }
        void set_enable_thinking(bool enable_thinking) { enable_thinking_ = enable_thinking; }
        [[nodiscard]] bool is_thinking_enabled() const { return enable_thinking_; }
        void set_reasoning_effort(std::string reasoning_effort) { reasoning_effort_ = std::move(reasoning_effort); }
        [[nodiscard]] const std::string& get_reasoning_effort() const { return reasoning_effort_; }
        // Fraction of each image's tokens merged away after the vision encoder.
        void set_image_token_merge(double fraction) { image_token_merge_ = fraction; }
        [[nodiscard]] double get_image_token_merge() const { return image_token_merge_; }
        PreprocessedChat preprocess(const Chat& chat);
        PreprocessedChat preprocess(const Chat& chat, bool load_images);
        std::vector<Eigen::bfloat16> preprocess_image(const cv::Mat& image);

        [[nodiscard]] bool is_multimodal() const { return vlm_cfg_.is_multimodal() || supports_audio(); }
        [[nodiscard]] bool supports_image() const { return vlm_cfg_.supports_image(); }
        [[nodiscard]] bool supports_audio() const { return vlm_cfg_.supports_audio(); }
        Tokenizer* get_tokenizer() { return tokenizer_ptr_.get(); }
        [[nodiscard]] std::set<uint32_t> get_stop_token_ids() const { return stop_token_ids_; }
        [[nodiscard]] std::optional<uint32_t> get_image_token_id() const { return image_token_id_; }
        [[nodiscard]] std::optional<uint32_t> get_audio_token_id() const { return audio_token_id_; }
        [[nodiscard]] std::optional<uint32_t> get_pad_token_id() const { return pad_token_id_; }

    private:

        void init_chat_template(FileProvider& files,
                                const nlohmann::json& tokenizer_config_json,
                                std::optional<std::string> override_chat_template);
        void init_stop_token_ids(FileProvider& files, const nlohmann::json* tokenizer_config_json = nullptr);
        void init_image_token_id(const nlohmann::json& tokenizer_config_json);
        void init_pad_token_id(const nlohmann::json& tokenizer_config_json);
        void init_image_processor(FileProvider& files);

        const VlmConfig& vlm_cfg_;
        std::unique_ptr<Tokenizer> tokenizer_ptr_;
        std::unique_ptr<minja::chat_template> chat_template_ptr_;
        std::unique_ptr<ImageProcessor> image_processor_ptr_;
        std::optional<std::string> system_prompt_;
        bool enable_thinking_;
        std::string reasoning_effort_;
        double image_token_merge_ = 0.0;
        std::string bos_token_;
        std::set<uint32_t> stop_token_ids_;
        std::optional<uint32_t> image_token_id_;
        std::optional<uint32_t> pad_token_id_;
        std::optional<uint32_t> audio_token_id_;
        std::string audio_token_;
        std::string audio_begin_token_;
        std::string audio_end_token_;
        std::unique_ptr<Gemma4AudioPreprocessor> audio_processor_ptr_;
    };

} // namespace simaai::llima
