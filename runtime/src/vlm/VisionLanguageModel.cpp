#include <openssl/sha.h>
#include <spdlog/spdlog.h>

#include <mutex>
#include <stdexcept>
#include <utility>

#include "ReasoningParser.hpp"
#include "TextStreamer.hpp"
#include "Utils.hpp"
#include "VisionLanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/RequestScope.hpp"
#include "vlm/VisionModel.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{

    // Owns encoded image bytes and their identity.
    // A weak reference to the vision package validates later reuse.
    struct EncodedImageData
    {
        std::weak_ptr<ModelResources<VlmConfig>> Resources;
        std::string                              Identity;
        std::vector<std::vector<std::byte>>      Outputs;
    };

    // CPU-prepared prompt and the image identity associated with its cached state.
    struct VisionLanguageModel::PreparedChatInputs
    {
        PreprocessedChat Prompt;
        std::string      ImageIdentity;
    };

    // Shared language model, prompt helper, streamer and request lock.
    // Targets retain an attached draft's runtime after the draft wrapper is destroyed.
    struct LanguageRuntime
    {
        LanguageRuntime(const std::filesystem::path& path, std::shared_ptr<FileProvider> provider, const std::optional<std::string>& system, std::optional<std::string> chat_template) :
            Resources(ModelResources<VlmConfig>::Acquire(path, std::move(provider))),
            Helper(Resources->Cfg, *Resources->Files, system, std::move(chat_template)),
            Streamer(Helper.GetTokenizer(), std::nullopt, [](const std::string&, bool, bool) {}) {}
        PreservedTokens                            GetStructuralTokens(const Chat& chat);
        std::shared_ptr<ModelResources<VlmConfig>> Resources;
        VlmHelper                                  Helper;
        TextStreamer                               Streamer;
        ToolCallFormat                             ToolFormat = ToolCallFormat::GenericJson;
        std::unique_ptr<LanguageModel>             Model;
        std::mutex                                 RunMutex;
        std::shared_ptr<LanguageRuntime>           Draft;
    };

    namespace
    {

        // Keeps the target and any attached draft alive and locks them for this call.
        class ModelLock
        {
        public:

            explicit ModelLock(std::shared_ptr<LanguageRuntime> target);
            [[nodiscard]] LanguageModel& GetTarget() const { return *m_Target->Model; }
            [[nodiscard]] LanguageModel* GetDraft() const { return m_Draft ? m_Draft->Model.get() : nullptr; }

        private:

            std::shared_ptr<LanguageRuntime> m_Target;
            std::shared_ptr<LanguageRuntime> m_Draft;
            std::unique_lock<std::mutex>     m_TargetLock;
            std::unique_lock<std::mutex>     m_DraftLock;
        };

        ModelLock::ModelLock(std::shared_ptr<LanguageRuntime> target) :
            m_Target(std::move(target)), m_TargetLock(m_Target->RunMutex, std::defer_lock)
        {
            for (;;)
            {
                m_TargetLock.lock();
                m_Draft = m_Target->Draft;
                if (!m_Draft)
                {
                    break;
                }
                m_DraftLock = std::unique_lock(m_Draft->RunMutex, std::defer_lock);
                m_TargetLock.unlock();
                std::lock(m_TargetLock, m_DraftLock);
                if (m_Target->Draft == m_Draft)
                {
                    break;
                }
                m_DraftLock.unlock();
                m_TargetLock.unlock();
            }
        }

        std::optional<uint16_t> GetContextLimit(size_t prompt_size, std::optional<uint16_t> max_new_tokens, uint16_t capacity)
        {
            if (!max_new_tokens)
            {
                return std::nullopt;
            }
            return std::min<size_t>(capacity, prompt_size + *max_new_tokens);
        }

        std::unique_lock<std::mutex> AcquireIdleLock(std::mutex& mutex)
        {
            std::unique_lock lock(mutex, std::try_to_lock);
            if (!lock.owns_lock())
            {
                throw std::logic_error("Model settings cannot change during a request");
            }
            return lock;
        }
    } // namespace

    namespace
    {
        std::string ComputeImageDigest(const std::vector<Eigen::bfloat16>& tensor)
        {
            unsigned char digest[SHA256_DIGEST_LENGTH];
            SHA256(reinterpret_cast<const unsigned char*>(tensor.data()),
                   tensor.size() * sizeof(Eigen::bfloat16),
                   digest);
            return { reinterpret_cast<const char*>(digest), sizeof(digest) };
        }
    } // namespace


    bool VisionLanguageModel::SupportsImage() const
    {
        return m_Language->Resources->Cfg.SupportsImage();
    }
    std::string_view VisionLanguageModel::GetModelType() const
    {
        return m_Language->Resources->Cfg.model_type;
    }

    Chat VisionLanguageModel::CreateChat()
    {
        return Chat(m_Language->Helper);
    }

    ToolCallFormat VisionLanguageModel::GetToolCallFormat() const
    {
        return m_Language->ToolFormat;
    }

    void VisionLanguageModel::SetReloc(const std::string& name)
    {
        auto lock = AcquireIdleLock(m_Language->RunMutex);
        m_Language->Model->SetReloc(name);
    }

    void VisionLanguageModel::UnsetReloc()
    {
        auto lock = AcquireIdleLock(m_Language->RunMutex);
        m_Language->Model->UnsetReloc();
    }

    VisionLanguageModel::~VisionLanguageModel() = default;

    VisionLanguageModel::VisionLanguageModel(std::filesystem::path model_path, ModelOptions options) :
        m_Language([&] {
            if (!options.MaxCacheSlots)
            {
                throw std::invalid_argument("max_cache_slots must be positive");
            }
            return std::make_shared<LanguageRuntime>(model_path, options.Files, options.SystemPrompt, options.ChatTemplate);
        }())
    {
        m_Language->ToolFormat = GetToolCallFormatForModel(m_Language->Resources->Cfg.model_type);
        if (m_Language->Resources->Cfg.SupportsImage())
        {
            // VisionModel loads its stage1 ELFs and vlm_config.json through the
            // same FileProvider as the language path, so over PCIe they are pulled
            // (fetch -> load -> evict), one ELF on disk at a time.
            m_VisionModel = std::make_unique<VisionModel>(model_path, m_Language->Resources->Files);
        }
        m_Language->Model = std::make_unique<LanguageModel>(
            model_path,
            m_Language->Helper.GetStopTokenIds(),
            m_Language->Helper.GetImageTokenId(),
            m_Language->Helper.GetPadTokenId(),
            m_Language->Streamer,
            m_Language->Resources->Files,
            options.MaxCacheSlots);

        // Dummy-query warmup. Skipped in spec mode: drafts have no standalone
        // run_model path.
        if (!m_Language->Resources->Cfg.lm_cfg.IsSpecDecode())
        {
            Chat chat = CreateChat();
            if (m_Language->Resources->Cfg.SupportsImage() && s_SampleImageFileName.has_value())
            {
                chat.AddImage(s_SampleImageFileName.value());
                chat.AddQuery("Describe what's in the image");
            }
            else
            {
                chat.AddQuery("Hi");
            }
            Generate(chat, { .MaxNewTokens = 2 });
        }

        // Pre-warm OMP thread pool to avoid libgomp first-call cost.
        WarmupOmp();
        // Constructor warmup is not an application cache association.
        m_Language->Model->ClearCaches();
    }


    std::vector<EncodedImage> VisionLanguageModel::EncodeImages(std::span<const cv::Mat> images)
    {
        if (!m_VisionModel)
        {
            throw std::logic_error("Model does not support images");
        }
        std::lock_guard           lock(m_Language->RunMutex);
        std::vector<EncodedImage> encoded;
        encoded.reserve(images.size());
        for (const auto& pixels : images)
        {
            auto tensor     = m_Language->Helper.PreprocessImage(pixels);
            auto data       = std::make_shared<EncodedImageData>();
            data->Resources = m_VisionModel->m_Resources;
            data->Identity  = ComputeImageDigest(tensor);
            data->Outputs   = m_VisionModel->Encode(tensor);
            EncodedImage image;
            image.m_Data = std::move(data);
            encoded.emplace_back(std::move(image));
        }
        return encoded;
    }

    ChatResult VisionLanguageModel::Generate(const Chat& chat, const GenerationOptions& options)
    {
        return GenerateChat(chat, options, nullptr);
    }

    ChatResult VisionLanguageModel::GenerateChat(
        const Chat&              chat,
        const GenerationOptions& options,
        ChatBenchmark*           benchmark)
    {
        ChatResult result;
        ModelLock  models(m_Language);
        if (options.Stop.stop_requested())
        {
            result.Finish = FinishReason::Cancelled;
            return result;
        }

        auto markers = m_Language->GetStructuralTokens(chat);
        if (!options.PreserveStructuralTokens)
        {
            markers.clear();
        }
        const bool   streaming = options.Callbacks.Info || options.Callbacks.Text || options.PerformanceSummary;
        RequestScope request(models.GetTarget(), models.GetDraft(), { options.Callbacks, markers, options.PerformanceSummary, streaming }, options.Stop, options.StopTokenIds, options.CacheId);

        ChronoTimer timer_ttft(true);
        auto        input = PrepareChatInputs(request, chat, options, benchmark);
        if (request.IsCancelled())
        {
            result.Finish = FinishReason::Cancelled;
            return result;
        }

        request.Start();
        if (benchmark)
        {
            // Each benchmark sample measures cold prefill for the selected pair.
            request.InvalidatePromptReuse();
        }
        request.SetImageIdentity(std::move(input.ImageIdentity));
        StageChatInputs(request, input, options.Images);

        const auto limit = GetContextLimit(input.Prompt.InputTokenIds.size(), options.MaxNewTokens, GetConfig().pipeline_cfg.max_num_tokens);
        auto       ids   = models.GetTarget().GenerateTokens(request, input.Prompt.InputTokenIds, limit, timer_ttft, &result.Performance, input.Prompt.StablePrefixTokenCount);
        request.Finish(&result.Performance);

        if (request.IsCancelled())
        {
            result.Finish      = FinishReason::Cancelled;
            result.Performance = {};
            return result;
        }
        if (request.IsLengthLimitReached() || !ids)
        {
            result.Finish = FinishReason::Length;
        }
        if (ids)
        {
            result.TokenIds                    = std::move(*ids);
            result.Performance.GeneratedTokens = result.TokenIds.size();
            // Profiling measures sampled tokens. Chat reports only returned tokens.
            auto& timings = result.Performance.TokenDurations;
            if (timings.size() > result.TokenIds.size())
            {
                timings.resize(result.TokenIds.size());
            }
            if (!benchmark)
            {
                auto& tokenizer = *m_Language->Helper.GetTokenizer();
                result.Text     = markers.empty() ? tokenizer.Decode(result.TokenIds, true) : DecodeToolCallOutput(tokenizer, result.TokenIds, markers);
            }
        }
        return result;
    }

    const VlmConfig& VisionLanguageModel::GetConfig() const
    {
        return m_Language->Resources->Cfg;
    }

    PreservedTokens LanguageRuntime::GetStructuralTokens(const Chat& chat)
    {
        PreservedTokens preserved_tokens;
        auto*           tokenizer = Helper.GetTokenizer();
        if (chat.HasTools())
        {
            preserved_tokens = ResolveToolCallSpecialTokens(ToolFormat, *tokenizer);
        }
        const auto& model_type       = Resources->Cfg.model_type;
        const auto  reasoning_format = GetReasoningFormatForModel(model_type);
        if (chat.IsThinkingEnabled() && reasoning_format == ReasoningFormat::None)
        {
            throw std::invalid_argument(
                "Thinking is not supported for model type '" + model_type + "'");
        }
        // gpt_oss always emits harmony channel tokens; preserve them even with
        // thinking off so the parser can strip to the final channel.
        if (chat.IsThinkingEnabled() || reasoning_format == ReasoningFormat::GptOss)
        {
            for (const auto marker : GetReasoningSpecialTokens(reasoning_format))
            {
                try
                {
                    preserved_tokens.emplace_back(
                        tokenizer->TokenToId(std::string(marker)),
                        marker);
                }
                catch (const std::exception&)
                {
                    throw std::runtime_error(
                        "Reasoning token '" + std::string(marker) + "' is missing from the tokenizer");
                }
            }
        }
        return preserved_tokens;
    }

    VisionLanguageModel::PreparedChatInputs VisionLanguageModel::PrepareChatInputs(
        const RequestScope&      request,
        const Chat&              chat,
        const GenerationOptions& options,
        ChatBenchmark*           benchmark)
    {
        if (request.IsCancelled())
        {
            return {};
        }
        ChronoTimer timer_preprocess(true);
        if (!benchmark)
        {
            m_Language->Resources->Logger->info("Chat:\n{}", chat.GetMessages().dump(4));
        }
        const bool         supplied_images = !options.Images.empty();
        PreparedChatInputs input { m_Language->Helper.Preprocess(chat, !supplied_images), {} };
        auto&              prompt      = input.Prompt;
        const auto         prompt_size = prompt.InputTokenIds.size();
        if (options.RejectOversizedPrompt)
        {
            const auto context_size = m_Language->Resources->Cfg.pipeline_cfg.max_num_tokens;
            if (prompt_size >= context_size)
            {
                throw std::length_error(fmt::format(
                    "Prompt uses {} tokens; model context is {}. Start a new conversation or shorten the input.",
                    prompt_size,
                    context_size));
            }
            if (options.MaxNewTokens && prompt_size + *options.MaxNewTokens > UINT16_MAX)
            {
                throw std::length_error("Requested token budget exceeds the LLiMa token limit");
            }
        }
        if (supplied_images)
        {
            if (options.Images.size() != prompt.ImageCount)
            {
                throw std::invalid_argument("Supplied image count must match the chat image placeholders");
            }
            if (!m_VisionModel)
            {
                throw std::invalid_argument("Model does not support images");
            }
            prompt.ImageTensors.resize(options.Images.size());
        }
        if (benchmark)
        {
            if (benchmark->MaxContext > m_Language->Resources->Cfg.pipeline_cfg.max_num_tokens)
            {
                throw std::invalid_argument("Requested context exceeds the compiled model context");
            }
            const size_t input_tokens = prompt.InputTokenIds.size();
            if (!options.MaxNewTokens || *options.MaxNewTokens == 0 || input_tokens == 0 || input_tokens + *options.MaxNewTokens > benchmark->MaxContext)
            {
                throw std::invalid_argument("Image/text prompt plus output budget exceeds context; no truncation applied");
            }
            benchmark->InputTokens     = input_tokens;
            benchmark->FormattedPrompt = std::move(prompt.FormattedPrompt);
            m_Language->Resources->Logger->info("Benchmark prompt: {} input tokens, {} images", input_tokens, prompt.ImageCount);
        }
        else
        {
            m_Language->Resources->Logger->info("Formatted prompt: {}", prompt.FormattedPrompt);
        }
        // Placeholder IDs alone do not identify the pixels encoded into the cache.
        for (size_t i = 0; i < prompt.ImageTensors.size(); ++i)
        {
            if (request.IsCancelled())
            {
                return input;
            }
            auto& tensor = prompt.ImageTensors[i];
            if (!supplied_images)
            {
                input.ImageIdentity += ComputeImageDigest(tensor);
            }
            else if (const auto* pixels = std::get_if<cv::Mat>(&options.Images[i]))
            {
                tensor = m_Language->Helper.PreprocessImage(*pixels);
                input.ImageIdentity += ComputeImageDigest(tensor);
            }
            else
            {
                const auto& image = std::get<EncodedImage>(options.Images[i]);
                if (!image.m_Data || image.m_Data->Resources.lock() != m_VisionModel->m_Resources)
                {
                    throw std::invalid_argument("Encoded image belongs to a different model package");
                }
                input.ImageIdentity += image.m_Data->Identity;
            }
        }
        m_Language->Resources->Logger->info("Preprocess time: {:.2f}s", timer_preprocess.Stop());
        return input;
    }

    void VisionLanguageModel::StageChatInputs(
        const RequestScope&         request,
        const PreparedChatInputs&   input,
        std::span<const ImageInput> images)
    {
        if (request.IsCancelled())
        {
            return;
        }
        const auto& prompt = input.Prompt;

        // Create buffers for the input embeds and deepstack features (for qwen3) and ofm maps for
        // vision models.
        auto vision_ofm_maps = m_Language->Model->CreateInputBuffers(
            prompt.InputTokenIds);

        // Encode the image tensors to embeddings. The image embeddings are directly written to the
        // input embeddings for the language models.
        ChronoTimer timer_image_encode(true);
        for (size_t i = 0; i < prompt.ImageTensors.size(); ++i)
        {
            if (request.IsCancelled())
            {
                return;
            }
            auto&       destinations = vision_ofm_maps.at(i);
            const auto* encoded      = images.empty() ? nullptr : std::get_if<EncodedImage>(&images[i]);
            if (!encoded)
            {
                m_VisionModel->RunModel(prompt.ImageTensors[i], &destinations);
                continue;
            }
            const auto& outputs = encoded->m_Data->Outputs;
            if (outputs.size() != destinations.size())
            {
                throw std::invalid_argument("Encoded image output count mismatch");
            }
            for (const auto& [port, slice] : destinations)
            {
                auto*       buffer = slice.GetBufPtr();
                const auto& bytes  = outputs.at(port);
                if (bytes.size() != buffer->GetBufLen(slice.GetBufShapes()))
                {
                    throw std::invalid_argument("Encoded image output shape mismatch");
                }
                buffer->UploadRaw(bytes.data(), buffer->GetBufAddrOffset(slice.GetBufBegins()), bytes.size());
            }
        }
        m_Language->Resources->Logger->info("Image encode time: {:.2f}s", timer_image_encode.Stop());
    }


    std::vector<uint32_t> VisionLanguageModel::RunModel(
        std::span<const uint32_t>     input_token_ids,
        const TokenGenerationOptions& options)
    {
        ModelLock    models(m_Language);
        const bool   streaming = options.Callbacks.Info.has_value() || options.Callbacks.Text.has_value();
        RequestScope request(models.GetTarget(), models.GetDraft(), { options.Callbacks, {}, false, streaming }, options.Stop, options.StopTokenIds, options.CacheId);
        request.StartTokenRequest();
        auto& language = models.GetTarget();
        language.CreateInputBuffers(input_token_ids);
        const auto limit  = GetContextLimit(input_token_ids.size(), options.MaxNewTokens, GetConfig().pipeline_cfg.max_num_tokens);
        auto       output = language.GenerateTokens(request, input_token_ids, limit, {}, nullptr, 0);
        request.Finish();
        request.ThrowIfCancelled();
        return output.value_or(std::vector<uint32_t>());
    }


    std::vector<Eigen::bfloat16> VisionLanguageModel::RunModelForLogits(
        std::span<const uint32_t> input_token_ids,
        std::stop_token           stop)
    {
        ModelLock    models(m_Language);
        RequestScope request(models.GetTarget(), models.GetDraft(), { .Streaming = false }, std::move(stop));
        request.StartTokenRequest();
        auto& language = models.GetTarget();
        request.InvalidatePromptReuse();
        std::vector<Eigen::bfloat16> logits;
        for (size_t i = 0; i < input_token_ids.size(); ++i)
        {
            request.ThrowIfCancelled();
            language.RunModelOnce(1, i, 0, input_token_ids[i], &logits);
        }
        request.Finish();
        request.ThrowIfCancelled();
        return logits;
    }


    LogLikelihoodResult VisionLanguageModel::RunModelForLoglikelihood(
        std::span<const uint32_t>   input_token_ids,
        size_t                      continuation_start,
        std::span<const uint32_t>   continuation_token_ids,
        const LogLikelihoodOptions& options)
    {
        ModelLock    models(m_Language);
        RequestScope request(models.GetTarget(), models.GetDraft(), { .Streaming = false }, options.Stop);
        request.StartTokenRequest();
        auto& language = models.GetTarget();
        request.InvalidatePromptReuse();
        auto result = language.Score(input_token_ids, continuation_start, continuation_token_ids, options.UseGroupPrefill);
        request.InvalidatePromptReuse();
        request.Finish();
        request.ThrowIfCancelled();
        return result;
    }


    GenerationPerformanceResult VisionLanguageModel::RunModelForTtnt(
        std::span<const uint32_t> input_token_ids,
        const TimingOptions&      options)
    {
        ModelLock    models(m_Language);
        RequestScope request(models.GetTarget(), models.GetDraft(), { .Streaming = false }, options.Stop, options.StopTokenIds);
        request.StartTokenRequest();
        auto& language = models.GetTarget();
        request.InvalidatePromptReuse();
        language.CreateInputBuffers(input_token_ids);
        GenerationPerformanceResult result;
        const auto                  limit  = GetContextLimit(input_token_ids.size(), options.MaxNewTokens, GetConfig().pipeline_cfg.max_num_tokens);
        auto                        output = language.GenerateTokens(request, input_token_ids, limit, ChronoTimer(true), &result, 0);
        // Profiling requests leave no reusable sequence state behind.
        request.InvalidatePromptReuse();
        request.Finish(&result);
        request.ThrowIfCancelled();
        if (!output)
        {
            throw std::runtime_error("Performance request has insufficient token capacity");
        }
        return result;
    }


    void VisionLanguageModel::StopModel()
    {
        m_Language->Model->StopModel();
    }

    void VisionLanguageModel::SetDraftVlm(VisionLanguageModel* draft)
    {
        auto lock = AcquireIdleLock(m_Language->RunMutex);
        if (draft == this)
        {
            throw std::invalid_argument("A model cannot draft for itself");
        }
        const auto next = draft ? draft->m_Language : nullptr;
        if (m_Language->Draft == next)
        {
            return;
        }
        if (next)
        {
            auto next_lock = AcquireIdleLock(next->RunMutex);
            m_Language->Model->AttachDraft(*next->Model);
        }
        else
        {
            m_Language->Model->InvalidateAllPromptReuse();
        }
        m_Language->Draft = next;
    }

    size_t VisionLanguageModel::GetSharedResourceBytes() const
    {
        return m_Language->Model->GetSharedResourceBytes();
    }
    size_t VisionLanguageModel::GetWorkspaceMemoryBytes() const
    {
        return m_Language->Model->GetWorkspaceMemoryBytes();
    }

    size_t VisionLanguageModel::GetCacheCount() const
    {
        return m_Language->Model->GetCacheCount();
    }

    size_t VisionLanguageModel::GetCacheBytesPerSlot() const
    {
        return m_Language->Model->GetCacheBytesPerSlot();
    }

    bool VisionLanguageModel::RemoveCache(const std::string& id)
    {
        auto                         lock = AcquireIdleLock(m_Language->RunMutex);
        std::unique_lock<std::mutex> draft_lock;
        if (m_Language->Draft)
        {
            draft_lock = AcquireIdleLock(m_Language->Draft->RunMutex);
        }
        auto* draft = m_Language->Draft ? m_Language->Draft->Model.get() : nullptr;
        return m_Language->Model->RemoveCache(id, draft);
    }

    void VisionLanguageModel::ClearCaches()
    {
        auto                         lock = AcquireIdleLock(m_Language->RunMutex);
        std::unique_lock<std::mutex> draft_lock;
        if (m_Language->Draft)
        {
            draft_lock = AcquireIdleLock(m_Language->Draft->RunMutex);
        }
        auto* draft = m_Language->Draft ? m_Language->Draft->Model.get() : nullptr;
        m_Language->Model->ClearCaches(draft);
    }

} // namespace simaai::llima
