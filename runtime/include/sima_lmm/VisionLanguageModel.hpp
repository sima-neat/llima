#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core/mat.hpp>

#include "Chat.hpp"
#include "FileProvider.hpp"
#include "GenerationTypes.hpp"
#include "ToolCallParser.hpp"


namespace simaai::llima
{

    struct LanguageRuntime;
    class RequestScope;
    struct VlmConfig;
    struct PreprocessedChat;
    struct PreparedChat;
    class VisionModel;
    class AudioModel;

    struct EncodedImageData;
    // Shared handle to reusable vision-encoder output.
    // It can be supplied only to a model with the matching vision package.
    class EncodedImage
    {
    public:

        EncodedImage() = default;

    private:

        std::shared_ptr<const EncodedImageData> data_;
        friend class VisionLanguageModel;
    };

    // Supplies one chat image as pixels or as reusable encoder output.
    using ImageInput = std::variant<cv::Mat, EncodedImage>;

    // Limits, callbacks, cancellation and optional images for one generation request.
    // The caller must keep the supplied image storage alive until the call returns.
    struct GenerationOptions
    {
        std::optional<uint16_t> max_new_tokens; // Output budget, excluding the input tokens.
        std::optional<std::set<uint32_t>> stop_token_ids;
        std::stop_token stop; // The caller owns cancellation for this request.
        // Text and status events arrive on the streamer thread.
        StreamCallbacks callbacks;
        std::span<const ImageInput> images; // In chat placeholder order.
        bool performance_summary        = false;
        bool preserve_structural_tokens = true;  // Keep active tool/reasoning markers in text and chunks.
        bool reject_oversized_prompt    = false; // Throw when the prompt cannot fit a generated token.
        std::optional<std::string> cache_id;     // Omitted selects the unnamed context, which consumes one slot.
    };

    // Generation settings when the caller provides token IDs instead of a chat.
    struct TokenGenerationOptions
    {
        std::optional<uint16_t> max_new_tokens;
        std::optional<std::set<uint32_t>> stop_token_ids;
        std::stop_token stop;
        StreamCallbacks callbacks;
        std::optional<std::string> cache_id;
    };

    // Scores a continuation, optionally batching the prefix with the grouped prefill graphs.
    struct LogLikelihoodOptions
    {
        std::stop_token stop;
        bool use_group_prefill = true;
    };

    // Measures cold token generation in the unnamed context.
    struct TimingOptions
    {
        std::optional<uint16_t> max_new_tokens;
        std::optional<std::set<uint32_t>> stop_token_ids;
        std::stop_token stop;
    };

    // Each slot owns full model-specific KV/recurrent storage. Weights and workspace are shared.
    struct ModelOptions
    {
        std::optional<std::string> system_prompt;
        std::optional<std::string> chat_template;
        std::shared_ptr<FileProvider> files; // Empty loads from disk.
        size_t max_cache_slots = 1;
    };

    // Public entry point for text and image/text generation, scoring and image encoding.
    // Coordinates the language runtime and optional vision encoder. Runs one inference call at a time.
    class VisionLanguageModel
    {
    public:

        explicit VisionLanguageModel(std::filesystem::path model_path, ModelOptions options = {});
        ~VisionLanguageModel();
        VisionLanguageModel(const VisionLanguageModel&)            = delete;
        VisionLanguageModel& operator=(const VisionLanguageModel&) = delete;

        // Returns generated token IDs, decoded text, metrics and the finish reason.
        ChatResult generate(const Chat& chat, const GenerationOptions& options = {});
        // Tokenize the chat and preprocess its media before starting a response.
        // The returned prompt can be consumed once by this model. Supply external images here.
        [[nodiscard]] std::shared_ptr<PreparedChat> prepare_chat(const Chat& chat, std::vector<ImageInput> images = {});
        ChatResult generate(PreparedChat& prepared, const GenerationOptions& options = {});
        // Streams when callbacks are supplied. Throws RequestCancelledError on cancellation.
        std::vector<uint32_t> run_model(std::span<const uint32_t> input_token_ids,
                                        const TokenGenerationOptions& options = {});
        // Scoring and timing discard the unnamed context's reusable state.
        // Throws RequestCancelledError on cancellation.
        std::vector<Eigen::bfloat16> run_model_for_logits(std::span<const uint32_t> input_token_ids,
                                                          std::stop_token stop = {});
        LogLikelihoodResult run_model_for_loglikelihood(std::span<const uint32_t> input_token_ids,
                                                        size_t continuation_start,
                                                        std::span<const uint32_t> continuation_token_ids,
                                                        const LogLikelihoodOptions& options = {});
        // Profiles sampled tokens, including the stop token.
        GenerationPerformanceResult run_model_for_ttnt(std::span<const uint32_t> input_token_ids,
                                                       const TimingOptions& options = {});

        std::vector<EncodedImage> encode_images(std::span<const cv::Mat> images);
        // Merges this fraction of each image's tokens (ToMe) in subsequently prepared chats and encoded images.
        // Range 0 to 0.5, disabled by default. Supports Qwen2.5-VL, Qwen3-VL and multimodal Qwen3.5.
        // With a draft, only Qwen3.5 DFlash is supported. Set the fraction on the target.
        void set_image_token_merge(double fraction);
        // These size and cache queries are available during generation.
        [[nodiscard]] size_t get_shared_resource_bytes() const;
        [[nodiscard]] size_t get_workspace_memory_bytes() const;
        [[nodiscard]] size_t get_cache_count() const;
        [[nodiscard]] size_t get_cache_bytes_per_slot() const;
        bool remove_cache(const std::string& cache_id);
        void clear_caches();

        void stop_model();

        // Retain the draft's runtime state; RunModel dispatches automatically.
        // The caller may release the draft wrapper after attachment.
        void set_draft_vlm(VisionLanguageModel* draft_vlm);

        Chat create_chat();
        [[nodiscard]] bool supports_image() const;
        [[nodiscard]] bool supports_audio() const;
        [[nodiscard]] std::string_view get_model_type() const;
        [[nodiscard]] ToolCallFormat get_tool_call_format() const;

        void set_reloc(const std::string& reloc_name);
        void unset_reloc();

    private:

        std::shared_ptr<LanguageRuntime> language_;
        std::unique_ptr<VisionModel> vision_model_;
        std::unique_ptr<AudioModel> audio_model_;
        // ZMQ also uses the model configuration and chat benchmark metadata.
        friend class ZmqServer;

        // Settings and prompt details for an internal benchmark that starts without cached tokens.
        struct ChatBenchmark
        {
            uint16_t max_context;
            size_t input_tokens = 0;
            std::string formatted_prompt;
        };
        [[nodiscard]] const VlmConfig& get_config() const;
        using ChatSource = std::variant<std::reference_wrapper<const Chat>, std::reference_wrapper<PreparedChat>>;
        ChatResult generate_chat(ChatSource source, const GenerationOptions& options, ChatBenchmark* benchmark);
        void check_chat_prompt(PreprocessedChat& prompt, const GenerationOptions& options, ChatBenchmark* benchmark);
        void prepare_external_images(PreprocessedChat& prompt,
                                     std::span<const ImageInput> images,
                                     const RequestScope* request = nullptr);
        void stage_chat_inputs(const RequestScope& request,
                               const PreprocessedChat& prompt,
                               std::span<const ImageInput> images);
    };

} // namespace simaai::llima
