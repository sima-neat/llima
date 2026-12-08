#ifndef _SIMA_LLIMA_VISION_LANGUAGE_MODEL_
#define _SIMA_LLIMA_VISION_LANGUAGE_MODEL_

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include "base_model.hpp"
#include "chat.hpp"
#include "image_embedding_cache.hpp"
#include "language_model.hpp"
#include "tool_call_parser.hpp"
#include "vision_model.hpp"
#include "vlm_helper.hpp"

namespace simaai {
namespace llima {

class CLI;
class WEB;

class VisionLanguageModel : public BaseModel<VlmConfig> {
    public:
        // Existing disk-loading overload; preserves source compatibility.
        VisionLanguageModel(
            std::filesystem::path model_path,
            std::optional<std::string> system_prompt = std::nullopt,
            std::optional<std::string> chat_template = std::nullopt
        );
        // Reads the model files through file_provider (nullptr = from disk).
        VisionLanguageModel(
            std::filesystem::path model_path,
            std::optional<std::string> system_prompt,
            std::optional<std::string> chat_template,
            std::shared_ptr<FileProvider> file_provider
        );
        ~VisionLanguageModel() {}

        std::optional<std::string> run_model(
            const Chat& chat,
            std::optional<uint16_t> max_new_tokens = std::nullopt
        );
        std::vector<uint32_t> run_model(
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens = std::nullopt,
            std::optional<std::set<uint32_t>> override_stop_token_ids = std::nullopt
        );
        std::vector<Eigen::bfloat16> run_model_for_logits(
            std::span<const uint32_t> input_token_ids
        );
        LogLikelihoodResult run_model_for_loglikelihood(
            std::span<const uint32_t> input_token_ids,
            size_t continuation_start,
            std::span<const uint32_t> continuation_token_ids,
            bool use_group_prefill = true
        );
        GenerationPerformanceResult run_model_for_ttnt(
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> override_max_num_tokens = std::nullopt,
            std::optional<std::set<uint32_t>> override_stop_token_ids = std::nullopt
        );
        void stop_model();

        // Action expert (Alpamayo2-Edge): after run_model generated a chain of thought that stopped
        // at the expert's anchor token, integrates the action flow from noise. See
        // LanguageModel::run_action_expert.
        bool has_action_expert() const { return _cfg.action_cfg.has_value(); }
        std::vector<float> run_action_expert(
            std::span<const float> noise, std::optional<uint16_t> num_steps = std::nullopt
        );

        // Vision embedding cache (ImageEmbeddingCache): keeps the embeddings of up to max_images
        // image files, so that a chat showing a cached file skips its preprocessing and vision
        // encoder. 0, the default, disables the cache.
        void set_image_cache_size(size_t max_images);
        // Encodes image files into the cache ahead of a chat, e.g. camera frames as they arrive
        // while the MLA is idle. Returns how many were encoded; the others were cached already.
        size_t encode_images(std::span<const std::filesystem::path> images);
        // Image token merging (ToMe, merge_image_tokens): after the vision encoder, merges the given
        // fraction of each image's tokens into their most similar neighbours, so the prompt is
        // shorter; the kept tokens keep their grid positions. At most 0.5; 0, the default, disables it.
        // Multi-resolution Cosmos3-Edge with quantized embeddings only. Clears the image cache.
        void set_image_token_merge(double fraction);

        // Configure a non-owning draft VLM for speculative decoding. When set,
        // run_model dispatches through the spec path automatically.
        void set_draft_vlm(VisionLanguageModel* draft_vlm) { _draft_vlm_ptr = draft_vlm; }

        Chat create_chat() { return Chat(_vlm_helper); }
        bool support_image() const { return _cfg.support_image(); }
        ToolCallFormat tool_call_format() const { return _tool_call_format; }

        void set_info_callback(TextStreamer::InfoCallback callback) {
            _text_streamer.set_info_callback(callback);
        }

        void set_text_callback(TextStreamer::TextCallback callback) {
            _text_streamer.set_text_callback(callback);
        }

        void wait_for_streamer_completion() {
            _text_streamer.wait_streaming();
        }

        void set_reloc(const std::string& reloc_name) {
             _language_model_ptr->set_reloc(reloc_name);
        }
        void unset_reloc() { _language_model_ptr->unset_reloc(); }
        void set_enable_thinking(bool enable_thinking) {
            _vlm_helper.set_enable_thinking(enable_thinking);
        }
        bool get_enable_thinking() const {
            return _vlm_helper.get_enable_thinking();
        }

    private:
        friend class CLI;
        friend class WEB;
        friend class ZMQServer;
        std::optional<std::vector<uint32_t>> _run_chat_model(
            const Chat& chat,
            std::optional<uint16_t> max_new_tokens,
            std::optional<uint16_t> strict_max_context = std::nullopt,
            PreprocessedChat* prepared = nullptr,
            GenerationPerformanceResult* performance_result = nullptr
        );
        std::string_view model_type() const { return _cfg.model_type; }
        std::optional<std::vector<uint32_t>> _run_language_model(
            std::span<const uint32_t> input_token_ids,
            std::optional<uint16_t> max_num_tokens,
            std::optional<ChronoTimer> timer_ttft = std::nullopt,
            GenerationPerformanceResult* performance_result = nullptr,
            uint16_t stable_prefix_token_count = 0
        );

        std::map<uint8_t, MLABufferSlice>& _image_cache_outputs(size_t resolution_idx);
        // Runs the vision encoder on one preprocessed image and returns its image cache entry, with
        // its tokens merged if set_image_token_merge is set (adding the merge time to merge_s).
        ImageEmbeddingCache::Entry _encode_image(
            const std::vector<Eigen::bfloat16>& tensor, size_t resolution_idx, double* merge_s = nullptr
        );

        VlmHelper _vlm_helper;
        TextStreamer _text_streamer;
        ToolCallFormat _tool_call_format = ToolCallFormat::GenericJson;
        std::unique_ptr<VisionModel> _vision_model_ptr;
        std::unique_ptr<LanguageModel> _language_model_ptr;
        std::mutex _run_mutex;  // Protects run_model from concurrent access
        ImageEmbeddingCache _image_cache;
        // Where encode_images has the vision model write, per resolution.
        std::vector<std::unique_ptr<MLABuffer>> _image_cache_buffers;
        std::map<size_t, std::map<uint8_t, MLABufferSlice>> _image_cache_output_maps;
        // Non-owning pointer to the draft VLM for speculative decoding;
        // nullptr in non-spec mode. The owner (CLI) outlives this target VLM.
        VisionLanguageModel* _draft_vlm_ptr = nullptr;
};

}
}

#endif
