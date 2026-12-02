#pragma once

#include <cstddef>
#include <filesystem>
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
    class VisionModel;

    struct EncodedImageData;
    // Shared handle to reusable vision-encoder output.
    // It can be supplied only to a model with the matching vision package.
    class EncodedImage
    {
    public:

        EncodedImage() = default;

    private:

        std::shared_ptr<const EncodedImageData> m_Data;
        friend class VisionLanguageModel;
    };

    // Supplies one chat image as pixels or as reusable encoder output.
    using ImageInput = std::variant<cv::Mat, EncodedImage>;

    // Limits, callbacks, cancellation and optional images for one generation request.
    // The caller must keep the supplied image storage alive until the call returns.
    struct GenerationOptions
    {
        std::optional<uint16_t>           MaxNewTokens; // Output budget, excluding the input tokens.
        std::optional<std::set<uint32_t>> StopTokenIds;
        std::stop_token                   Stop; // The caller owns cancellation for this request.
        // Text and status events arrive on the streamer thread.
        StreamCallbacks             Callbacks;
        std::span<const ImageInput> Images; // In chat placeholder order.
        bool                        PerformanceSummary       = false;
        bool                        PreserveStructuralTokens = true;  // Keep active tool/reasoning markers in text and chunks.
        bool                        RejectOversizedPrompt    = false; // Throw when the prompt cannot fit a generated token.
        std::optional<std::string>  CacheId;                          // Omitted selects the unnamed context, which consumes one slot.
    };

    // Generation settings when the caller provides token IDs instead of a chat.
    struct TokenGenerationOptions
    {
        std::optional<uint16_t>           MaxNewTokens;
        std::optional<std::set<uint32_t>> StopTokenIds;
        std::stop_token                   Stop;
        StreamCallbacks                   Callbacks;
        std::optional<std::string>        CacheId;
    };

    // Scores a continuation, optionally batching the prefix with the grouped prefill graphs.
    struct LogLikelihoodOptions
    {
        std::stop_token Stop;
        bool            UseGroupPrefill = true;
    };

    // Measures cold token generation in the unnamed context.
    struct TimingOptions
    {
        std::optional<uint16_t>           MaxNewTokens;
        std::optional<std::set<uint32_t>> StopTokenIds;
        std::stop_token                   Stop;
    };

    // Each slot owns full model-specific KV/recurrent storage. Weights and workspace are shared.
    struct ModelOptions
    {
        std::optional<std::string>    SystemPrompt;
        std::optional<std::string>    ChatTemplate;
        std::shared_ptr<FileProvider> Files; // Empty loads from disk.
        size_t                        MaxCacheSlots = 1;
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
        ChatResult Generate(const Chat& chat, const GenerationOptions& options = {});
        // Streams when callbacks are supplied. Throws RequestCancelledError on cancellation.
        std::vector<uint32_t> RunModel(std::span<const uint32_t>     input_token_ids,
                                       const TokenGenerationOptions& options = {});
        // Scoring and timing discard the unnamed context's reusable state.
        // Throws RequestCancelledError on cancellation.
        std::vector<Eigen::bfloat16> RunModelForLogits(std::span<const uint32_t> input_token_ids,
                                                       std::stop_token           stop = {});
        LogLikelihoodResult          RunModelForLoglikelihood(
                     std::span<const uint32_t>   input_token_ids,
                     size_t                      continuation_start,
                     std::span<const uint32_t>   continuation_token_ids,
                     const LogLikelihoodOptions& options = {});
        // Profiles sampled tokens, including the stop token.
        GenerationPerformanceResult RunModelForTtnt(std::span<const uint32_t> input_token_ids,
                                                    const TimingOptions&      options = {});

        std::vector<EncodedImage> EncodeImages(std::span<const cv::Mat> images);
        // These size and cache queries are available during generation.
        [[nodiscard]] size_t GetSharedResourceBytes() const;
        [[nodiscard]] size_t GetWorkspaceMemoryBytes() const;
        [[nodiscard]] size_t GetCacheCount() const;
        [[nodiscard]] size_t GetCacheBytesPerSlot() const;
        bool                 RemoveCache(const std::string& cache_id);
        void                 ClearCaches();

        void StopModel();

        // Retain the draft's runtime state; run_model dispatches automatically.
        // The caller may release the draft wrapper after attachment.
        void SetDraftVlm(VisionLanguageModel* draft_vlm);

        Chat                           CreateChat();
        [[nodiscard]] bool             SupportsImage() const;
        [[nodiscard]] std::string_view GetModelType() const;
        [[nodiscard]] ToolCallFormat   GetToolCallFormat() const;

        void SetReloc(const std::string& reloc_name);
        void UnsetReloc();

    private:

        std::shared_ptr<LanguageRuntime> m_Language;
        std::unique_ptr<VisionModel>     m_VisionModel;
        // ZMQ also uses the model configuration and chat benchmark metadata.
        friend class ZmqServer;

        // Settings and prompt details for an internal benchmark that starts without cached tokens.
        struct ChatBenchmark
        {
            uint16_t    MaxContext;
            size_t      InputTokens = 0;
            std::string FormattedPrompt;
        };
        [[nodiscard]] const VlmConfig& GetConfig() const;
        ChatResult                     GenerateChat(
                                const Chat&              chat,
                                const GenerationOptions& options,
                                ChatBenchmark*           benchmark);
        struct PreparedChatInputs;
        PreparedChatInputs PrepareChatInputs(
            const RequestScope&      request,
            const Chat&              chat,
            const GenerationOptions& options,
            ChatBenchmark*           benchmark);
        void StageChatInputs(const RequestScope& request, const PreparedChatInputs& input, std::span<const ImageInput> images);
    };

} // namespace simaai::llima
