#ifndef _SIMA_LLIMA_VLM_HELPER_
#define _SIMA_LLIMA_VLM_HELPER_

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Dense>
#include <minja/chat-template.hpp>

#include "chat.hpp"
#include "file_provider.hpp"
#include "image_processor.hpp"
#include "image_token_merge.hpp"
#include "tokenizer.hpp"
#include "vlm_config.hpp"

namespace simaai {
namespace llima {


struct PreprocessedChat {
    std::string formatted_prompt;
    std::vector<uint32_t> input_token_ids;
    uint16_t stable_prefix_token_count;
    // Empty for an image whose vision embeddings are cached (see CachedImageResolution).
    std::vector<std::vector<Eigen::bfloat16>> image_tensors;
    // Compiled vision resolution of each image tensor (0 unless the model has several).
    std::vector<size_t> image_resolution_indices = {};
    // The file of each image; empty for an image given as data.
    std::vector<std::filesystem::path> image_files = {};
};


// An image of a chat: a file, or the encoded bytes of a data: URL.
using ImageSource = std::variant<std::filesystem::path, std::vector<uint8_t>>;

// The compiled vision resolution of an image file whose vision embeddings are cached, or nullopt
// when the file has to be preprocessed.
using CachedImageResolution = std::function<std::optional<size_t>(const std::filesystem::path&)>;

// Preprocesses images on up to max_threads threads (0: one per CPU core). Returns the tensors in
// order, and each image's compiled vision resolution in resolution_indices.
std::vector<std::vector<Eigen::bfloat16>> preprocess_images(
    ImageProcessor& processor,
    std::span<const ImageSource> images,
    std::vector<size_t>& resolution_indices,
    size_t max_threads = 0
);


// Replace the i-th occurrence of placeholder with token_counts[i] copies of it, in prompt order.
// Returns the number of placeholders found; only the first token_counts.size() are expanded.
uint32_t expand_image_placeholders(
    std::string& text, const std::string& placeholder, const std::vector<uint32_t>& token_counts
);

class Chat;
class VlmHelper {
    public:
        // Existing devkit-directory overload; preserves source compatibility.
        VlmHelper(
            const VlmConfig& vlm_cfg,
            const std::filesystem::path& devkit_dir,
            std::optional<std::string> system_prompt,
            std::optional<std::string> chat_template,
            bool enable_thinking = false,
            std::string reasoning_effort = "low"
        );
        // Reads "devkit/..." names through files, relative to the model root.
        VlmHelper(
            const VlmConfig& vlm_cfg,
            FileProvider& files,
            std::optional<std::string> system_prompt,
            std::optional<std::string> chat_template,
            bool enable_thinking = false,
            std::string reasoning_effort = "low"
        );
        ~VlmHelper() {};

        void set_system_prompt(const std::optional<std::string>& system_prompt);
        std::optional<std::string> get_system_prompt() const { return _system_prompt; }
        void set_enable_thinking(bool enable_thinking) { _enable_thinking = enable_thinking; }
        bool get_enable_thinking() const { return _enable_thinking; }
        void set_reasoning_effort(std::string reasoning_effort) {
            _reasoning_effort = std::move(reasoning_effort);
        }
        const std::string& get_reasoning_effort() const { return _reasoning_effort; }
        // Fraction of each image's tokens merged away after the vision encoder (see
        // VisionLanguageModel::set_image_token_merge); the prompt keeps merged_token_count of them.
        void set_image_token_merge(double fraction) { _image_token_merge = fraction; }
        double get_image_token_merge() const { return _image_token_merge; }
        // Images are preprocessed in parallel; image files for which cached_resolution returns a
        // resolution are not (their tensors stay empty).
        PreprocessedChat preprocess(
            const Chat& chat, const CachedImageResolution& cached_resolution = {}
        );
        std::vector<std::vector<Eigen::bfloat16>> preprocess_images(
            std::span<const ImageSource> images, std::vector<size_t>& resolution_indices
        ) {
            return llima::preprocess_images(*_image_processor_ptr, images, resolution_indices);
        }

        bool is_multimodal() const { return _vlm_cfg.is_multimodal(); }
        bool support_image() const { return _vlm_cfg.support_image(); }
        Tokenizer* get_tokenizer() { return _tokenizer_ptr.get(); }
        std::set<uint32_t> get_stop_token_ids() const { return _stop_token_ids; }
        std::optional<uint32_t> get_image_token_id() const { return _image_token_id; }
        std::optional<uint32_t> get_pad_token_id() const { return _pad_token_id; }

    private:
        void _init_chat_template(
            FileProvider& files,
            const nlohmann::json& tokenizer_config_json,
            std::optional<std::string> override_chat_template
        );
        void _init_stop_token_ids(
            FileProvider& files,
            const nlohmann::json* tokenizer_config_json = nullptr
        );
        void _init_image_token_id(const nlohmann::json& tokenizer_config_json);
        void _init_pad_token_id(const nlohmann::json& tokenizer_config_json);
        void _init_image_processor(FileProvider& files);
        std::vector<std::vector<Eigen::bfloat16>> _preprocess_images(
            const Chat& chat,
            std::vector<size_t>& resolution_indices,
            std::vector<std::filesystem::path>& image_files,
            const CachedImageResolution& cached_resolution
        );

        const VlmConfig& _vlm_cfg;
        std::unique_ptr<Tokenizer> _tokenizer_ptr;
        std::unique_ptr<minja::chat_template> _chat_template_ptr;
        std::unique_ptr<ImageProcessor> _image_processor_ptr;
        std::optional<std::string> _system_prompt;
        bool _enable_thinking;
        std::string _reasoning_effort;
        double _image_token_merge = 0.0;
        std::string _bos_token;
        std::set<uint32_t> _stop_token_ids;
        std::optional<uint32_t> _image_token_id;
        std::optional<uint32_t> _pad_token_id;
};

}
}
#endif
