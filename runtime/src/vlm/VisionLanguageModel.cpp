#include <spdlog/spdlog.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "ReasoningParser.hpp"
#include "RuntimeUtils.hpp"
#include "TextStreamer.hpp"
#include "Utils.hpp"
#include "VisionLanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include "language/RequestScope.hpp"
#include "vlm/AudioModel.hpp"
#include "vlm/ImageTokenMerge.hpp"
#include "vlm/VisionModel.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{

    // Owns encoded image bytes.
    // A weak reference to the vision package validates later reuse.
    struct EncodedImageData
    {
        std::weak_ptr<ModelResources<VlmConfig>> resources;
        std::vector<std::vector<std::byte>> outputs;
        // The merge fraction the outputs were reduced with, and the kept tokens' grid cells.
        double token_merge = 0.0;
        std::vector<uint16_t> cells;
    };

    namespace
    {

        void check_image_merge_draft(const VlmConfig& cfg)
        {
            // attach_draft validates the pair. Only the target encodes images, and DFlash consumes
            // its hidden states in compact prompt order, independent of the target's M-RoPE positions.
            if (cfg.model_type != "vlm-qwen3_5" || !cfg.lm_cfg.is_dflash_target())
            {
                throw std::invalid_argument("Image token merging with a draft requires a Qwen3.5 DFlash target");
            }
        }

        // One image's vision outputs reduced by image token merging, and the kept tokens' grid cells.
        std::vector<std::vector<std::byte>> merge_image_tokens(const VlmConfig& cfg,
                                                               double fraction,
                                                               const std::vector<std::vector<std::byte>>& outputs,
                                                               std::vector<uint16_t>& cells)
        {
            const VisionOutputLayout layout { cfg.mm_cfg.value().mm_tokens_per_image, cfg.lm_cfg.hidden_size,
                                              cfg.pipeline_cfg.quantize_embeddings };
            const auto plan = plan_image_token_merge(read_vision_embeddings(outputs, layout), layout.num_tokens,
                                                     layout.hidden_size, fraction);
            cells           = plan.cells;
            return merge_vision_outputs(outputs, layout, plan);
        }

    } // namespace

    // Shared language model, prompt helper, streamer and request lock.
    // Targets retain an attached draft's runtime after the draft wrapper is destroyed.
    struct LanguageRuntime
    {
        LanguageRuntime(const std::filesystem::path& path,
                        std::shared_ptr<FileProvider> provider,
                        const std::optional<std::string>& system,
                        std::optional<std::string> chat_template) :
            resources(ModelResources<VlmConfig>::acquire(path, std::move(provider))),
            helper(resources->cfg, *resources->files, system, std::move(chat_template)),
            streamer(helper.get_tokenizer(), std::nullopt, [](const std::string&, bool, bool) {})
        {}
        PreservedTokens get_structural_tokens(const Chat& chat);
        std::shared_ptr<ModelResources<VlmConfig>> resources;
        VlmHelper helper;
        TextStreamer streamer;
        ToolCallFormat tool_format = ToolCallFormat::GenericJson;
        std::unique_ptr<LanguageModel> model;
        std::mutex run_mutex;
        std::shared_ptr<LanguageRuntime> draft;
    };

    struct PreparedChat
    {
        std::weak_ptr<LanguageRuntime> model;
        PreservedTokens markers;
        std::optional<PreprocessedChat> prompt;
        std::vector<ImageInput> images;
    };

    namespace
    {

        // Keeps the target and any attached draft alive and locks them for this call.
        class ModelLock
        {
        public:

            explicit ModelLock(std::shared_ptr<LanguageRuntime> target);
            [[nodiscard]] LanguageModel& get_target() const { return *target_->model; }
            [[nodiscard]] LanguageModel* get_draft() const { return draft_ ? draft_->model.get() : nullptr; }

        private:

            std::shared_ptr<LanguageRuntime> target_;
            std::shared_ptr<LanguageRuntime> draft_;
            std::unique_lock<std::mutex> target_lock_;
            std::unique_lock<std::mutex> draft_lock_;
        };

        ModelLock::ModelLock(std::shared_ptr<LanguageRuntime> target) :
            target_(std::move(target)), target_lock_(target_->run_mutex, std::defer_lock)
        {
            for (;;)
            {
                target_lock_.lock();
                draft_ = target_->draft;
                if (!draft_) { break; }
                draft_lock_ = std::unique_lock(draft_->run_mutex, std::defer_lock);
                target_lock_.unlock();
                std::lock(target_lock_, draft_lock_);
                if (target_->draft == draft_) { break; }
                draft_lock_.unlock();
                target_lock_.unlock();
            }
        }

        std::optional<uint16_t>
        get_context_limit(size_t prompt_size, std::optional<uint16_t> max_new_tokens, uint16_t capacity)
        {
            if (!max_new_tokens) { return std::nullopt; }
            return std::min<size_t>(capacity, prompt_size + *max_new_tokens);
        }
    } // namespace


    bool VisionLanguageModel::supports_image() const
    {
        return language_->resources->cfg.supports_image();
    }
    bool VisionLanguageModel::supports_audio() const
    {
        return get_config().supports_audio();
    }
    std::string_view VisionLanguageModel::get_model_type() const
    {
        return language_->resources->cfg.model_type;
    }

    Chat VisionLanguageModel::create_chat()
    {
        return Chat(language_->helper);
    }

    ToolCallFormat VisionLanguageModel::get_tool_call_format() const
    {
        return language_->tool_format;
    }

    void VisionLanguageModel::set_reloc(const std::string& name)
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        language_->model->set_reloc(name);
    }

    void VisionLanguageModel::unset_reloc()
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        language_->model->unset_reloc();
    }

    VisionLanguageModel::~VisionLanguageModel() = default;

    VisionLanguageModel::VisionLanguageModel(std::filesystem::path model_path, ModelOptions options) :
        language_([&] {
            if (!options.max_cache_slots) { throw std::invalid_argument("max_cache_slots must be positive"); }
            return std::make_shared<LanguageRuntime>(model_path, options.files, options.system_prompt,
                                                     options.chat_template);
        }())
    {
        language_->tool_format = get_tool_call_format_for_model(language_->resources->cfg.model_type);
        if (language_->resources->cfg.supports_image())
        {
            // VisionModel loads its stage1 ELFs and vlm_config.json through the
            // same FileProvider as the language path, so over PCIe they are pulled
            // (fetch -> load -> evict), one ELF on disk at a time.
            vision_model_ = std::make_unique<VisionModel>(model_path, language_->resources->files);
        }
        if (supports_audio()) { audio_model_ = std::make_unique<AudioModel>(model_path, language_->resources->files); }
        language_->model = std::make_unique<LanguageModel>(
            model_path, language_->helper.get_stop_token_ids(), language_->helper.get_image_token_id(),
            language_->helper.get_pad_token_id(), language_->streamer, language_->resources->files,
            options.max_cache_slots, language_->helper.get_audio_token_id());

        // Dummy-query warmup. Skipped in spec mode: drafts have no standalone
        // RunModel path.
        if (!language_->resources->cfg.lm_cfg.is_spec_decode())
        {
            Chat chat = create_chat();
            if (language_->resources->cfg.supports_image() && s_sample_image_file_name.has_value())
            {
                chat.add_image(s_sample_image_file_name.value());
                chat.add_query("Describe what's in the image");
            }
            else { chat.add_query("Hi"); }
            generate(chat, { .max_new_tokens = 2 });
        }

        // Pre-warm OMP thread pool to avoid libgomp first-call cost.
        warmup_omp();
        // Constructor warmup is not an application cache association.
        language_->model->clear_caches();
    }


    std::vector<EncodedImage> VisionLanguageModel::encode_images(std::span<const cv::Mat> images)
    {
        if (!vision_model_) { throw std::logic_error("Model does not support images"); }
        std::lock_guard lock(language_->run_mutex);
        std::vector<EncodedImage> encoded;
        encoded.reserve(images.size());
        for (const auto& pixels : images)
        {
            auto tensor       = language_->helper.preprocess_image(pixels);
            auto data         = std::make_shared<EncodedImageData>();
            data->resources   = vision_model_->resources_;
            data->outputs     = vision_model_->encode(tensor);
            data->token_merge = language_->helper.get_image_token_merge();
            if (data->token_merge > 0.0)
            {
                data->outputs = merge_image_tokens(get_config(), data->token_merge, data->outputs, data->cells);
            }
            EncodedImage image;
            image.data_ = std::move(data);
            encoded.emplace_back(std::move(image));
        }
        return encoded;
    }

    void VisionLanguageModel::set_image_token_merge(double fraction)
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        // One bipartite matching merges at most every other token.
        if (!(fraction >= 0.0 && fraction <= 0.5))
        {
            throw std::invalid_argument("The image token merge fraction must be between 0 and 0.5");
        }
        const auto& cfg = get_config();
        // M-RoPE lets retained image tokens keep their original grid coordinates.
        const bool supported =
            cfg.model_type == "vlm-qwen2_5_vl" || cfg.model_type == "vlm-qwen3_vl" || cfg.model_type == "vlm-qwen3_5";
        if (fraction > 0.0 && (!vision_model_ || !supported || cfg.lm_cfg.rope_cfg.rope_scaling.rope_type != "mrope"))
        {
            throw std::invalid_argument(fmt::format(
                "Image token merging requires Qwen2.5-VL, Qwen3-VL or Qwen3.5 with vision and M-RoPE (got {})",
                cfg.model_type));
        }
        if (fraction > 0.0 && language_->draft) { check_image_merge_draft(cfg); }
        language_->helper.set_image_token_merge(fraction);
    }

    ChatResult VisionLanguageModel::generate(const Chat& chat, const GenerationOptions& options)
    {
        return generate_chat(chat, options, nullptr);
    }

    std::shared_ptr<PreparedChat> VisionLanguageModel::prepare_chat(const Chat& chat, std::vector<ImageInput> images)
    {
        std::lock_guard lock(language_->run_mutex);
        const auto start = std::chrono::steady_clock::now();
        auto markers     = language_->get_structural_tokens(chat);
        auto prompt      = language_->helper.preprocess(chat, images.empty());
        prepare_external_images(prompt, images);
        // Pixels are now in the prompt. Only cached encoder outputs are needed during generation.
        for (auto& image : images)
        {
            if (auto* pixels = std::get_if<cv::Mat>(&image)) { pixels->release(); }
        }
        prompt.preprocessing_time = std::chrono::steady_clock::now() - start;
        return std::make_shared<PreparedChat>(language_, std::move(markers), std::move(prompt), std::move(images));
    }

    ChatResult VisionLanguageModel::generate(PreparedChat& prepared, const GenerationOptions& options)
    {
        if (prepared.model.lock() != language_) { throw std::invalid_argument("Chat was prepared by another model"); }
        if (!options.images.empty()) { throw std::invalid_argument("Supply external images when preparing the chat"); }
        return generate_chat(prepared, options, nullptr);
    }

    ChatResult
    VisionLanguageModel::generate_chat(ChatSource source, const GenerationOptions& options, ChatBenchmark* benchmark)
    {
        ChatResult result;
        ModelLock models(language_);
        const Chat* chat = nullptr;
        PreprocessedChat input {};
        PreservedTokens markers;
        std::vector<ImageInput> prepared_images;
        if (auto* original = std::get_if<std::reference_wrapper<const Chat>>(&source)) { chat = &original->get(); }
        else
        {
            auto& prepared = std::get<std::reference_wrapper<PreparedChat>>(source).get();
            if (!prepared.prompt) { throw std::invalid_argument("Prepared chat was already consumed"); }
            input = std::move(*prepared.prompt);
            prepared.prompt.reset();
            markers         = std::move(prepared.markers);
            prepared_images = std::move(prepared.images);
        }
        if (options.stop.stop_requested())
        {
            result.finish = FinishReason::Cancelled;
            return result;
        }

        if (chat) { markers = language_->get_structural_tokens(*chat); }
        if (!options.preserve_structural_tokens) { markers.clear(); }
        const bool streaming = options.callbacks.info || options.callbacks.text || options.performance_summary;
        RequestScope request(models.get_target(), models.get_draft(),
                             { options.callbacks, markers, options.performance_summary, streaming }, options.stop,
                             options.stop_token_ids, options.cache_id);

        ChronoTimer timer_ttft(true);
        if (!request.is_cancelled())
        {
            if (chat) { input = language_->helper.preprocess(*chat, options.images.empty()); }
            else { timer_ttft.include_elapsed(input.preprocessing_time); }
            check_chat_prompt(input, options, benchmark);
            if (chat) { prepare_external_images(input, options.images, &request); }
        }
        if (request.is_cancelled())
        {
            result.finish = FinishReason::Cancelled;
            return result;
        }

        language_->resources->logger->info("Preprocess time: {:.2f}s", timer_ttft.stop());

        const auto* grid_setting = std::getenv("COUPANG_VISUAL_GRID");
        const auto grid          = grid_setting && input.image_count ?
                                       VisualGrid::parse(get_config(), grid_setting, input.image_token_merge) :
                                       std::nullopt;
        if (grid && models.get_draft()) { throw std::invalid_argument("Spatial pooling requires ordinary generation"); }

        request.start();
        if (benchmark)
        {
            // Each benchmark sample measures cold prefill for the selected pair.
            request.invalidate_prompt_reuse();
        }
        stage_chat_inputs(request, input, chat ? options.images : std::span<const ImageInput>(prepared_images));

        if (grid && !request.is_cancelled())
        {
            auto& target                        = models.get_target();
            target.workspace_->rope.pooled_grid = grid;
            auto& buffer                        = target.get_buffer("input_embeds");
            if (buffer.get_dtype() != "bfloat16" || buffer.get_buf_len() != buffer.get_num_elems() * 2)
            {
                throw std::invalid_argument("Visual pooling requires contiguous BF16 embeddings");
            }
            buffer.invalidate_cache();
            grid->compact(input.input_token_ids, target.image_token_id_.value(),
                          { static_cast<Eigen::bfloat16*>(buffer.get_virtual_addr()), buffer.get_num_elems() });
            buffer.flush_cache();
            input.stable_prefix_token_count = 0;
            request.invalidate_prompt_reuse();
            if (benchmark) { benchmark->input_tokens = input.input_token_ids.size(); }
        }
        const auto limit = get_context_limit(input.input_token_ids.size(), options.max_new_tokens,
                                             get_config().pipeline_cfg.max_num_tokens);
        auto ids         = models.get_target().generate_tokens(request, input.input_token_ids, limit, timer_ttft,
                                                               &result.performance, input.stable_prefix_token_count);
        request.finish(&result.performance);

        if (request.is_cancelled())
        {
            result.finish      = FinishReason::Cancelled;
            result.performance = {};
            return result;
        }
        if (request.is_length_limit_reached() || !ids) { result.finish = FinishReason::Length; }
        if (ids)
        {
            result.token_ids                    = std::move(*ids);
            result.performance.generated_tokens = result.token_ids.size();
            // Profiling measures sampled tokens. Chat reports only returned tokens.
            auto& timings = result.performance.token_durations;
            if (timings.size() > result.token_ids.size()) { timings.resize(result.token_ids.size()); }
            if (!benchmark)
            {
                auto& tokenizer = *language_->helper.get_tokenizer();
                result.text     = markers.empty() ? tokenizer.decode(result.token_ids, true) :
                                                    decode_tool_call_output(tokenizer, result.token_ids, markers);
            }
        }
        return result;
    }

    const VlmConfig& VisionLanguageModel::get_config() const
    {
        return language_->resources->cfg;
    }

    PreservedTokens LanguageRuntime::get_structural_tokens(const Chat& chat)
    {
        PreservedTokens preserved_tokens;
        auto* tokenizer = helper.get_tokenizer();
        if (chat.has_tools()) { preserved_tokens = resolve_tool_call_special_tokens(tool_format, *tokenizer); }
        const auto& model_type      = resources->cfg.model_type;
        const auto reasoning_format = get_reasoning_format_for_model(model_type);
        if (chat.is_thinking_enabled() && reasoning_format == ReasoningFormat::None)
        {
            throw std::invalid_argument("Thinking is not supported for model type '" + model_type + "'");
        }
        // gpt_oss always emits harmony channel tokens; preserve them even with
        // thinking off so the parser can strip to the final channel.
        if (chat.is_thinking_enabled() || reasoning_format == ReasoningFormat::GptOss)
        {
            for (const auto marker : get_reasoning_special_tokens(reasoning_format))
            {
                try
                {
                    preserved_tokens.emplace_back(tokenizer->token_to_id(std::string(marker)), marker);
                }
                catch (const std::exception&)
                {
                    throw std::runtime_error("Reasoning token '" + std::string(marker)
                                             + "' is missing from the tokenizer");
                }
            }
        }
        return preserved_tokens;
    }

    void VisionLanguageModel::check_chat_prompt(PreprocessedChat& prompt,
                                                const GenerationOptions& options,
                                                ChatBenchmark* benchmark)
    {
        const auto prompt_size = prompt.input_token_ids.size();
        if (options.reject_oversized_prompt)
        {
            const auto context_size = language_->resources->cfg.pipeline_cfg.max_num_tokens;
            if (prompt_size >= context_size)
            {
                throw std::length_error(fmt::format(
                    "Prompt uses {} tokens; model context is {}. Start a new conversation or shorten the input.",
                    prompt_size, context_size));
            }
            if (options.max_new_tokens && prompt_size + *options.max_new_tokens > UINT16_MAX)
            {
                throw std::length_error("Requested token budget exceeds the LLiMa token limit");
            }
        }
        if (benchmark)
        {
            if (benchmark->max_context > language_->resources->cfg.pipeline_cfg.max_num_tokens)
            {
                throw std::invalid_argument("Requested context exceeds the compiled model context");
            }
            const size_t input_tokens = prompt.input_token_ids.size();
            if (!options.max_new_tokens || *options.max_new_tokens == 0 || input_tokens == 0
                || input_tokens + *options.max_new_tokens > benchmark->max_context)
            {
                throw std::invalid_argument(
                    "Image/text prompt plus output budget exceeds context; no truncation applied");
            }
            benchmark->input_tokens     = input_tokens;
            benchmark->formatted_prompt = std::move(prompt.formatted_prompt);
            language_->resources->logger->info("Benchmark prompt: {} input tokens, {} images", input_tokens,
                                               prompt.image_count);
        }
        else { language_->resources->logger->info("Formatted prompt: {}", prompt.formatted_prompt); }
    }

    void VisionLanguageModel::prepare_external_images(PreprocessedChat& prompt,
                                                      std::span<const ImageInput> images,
                                                      const RequestScope* request)
    {
        if (images.empty()) { return; }
        if (images.size() != prompt.image_count)
        {
            throw std::invalid_argument("Supplied image count must match the chat image placeholders");
        }
        if (!vision_model_) { throw std::invalid_argument("Model does not support images"); }
        prompt.image_tensors.resize(images.size());
        const auto prepare = [&](size_t i) {
            if (request && request->is_cancelled()) { return; }
            if (const auto* pixels = std::get_if<cv::Mat>(&images[i]))
            {
                prompt.image_tensors[i] = language_->helper.preprocess_image(*pixels);
            }
            else
            {
                const auto& image = std::get<EncodedImage>(images[i]);
                if (!image.data_ || image.data_->resources.lock() != vision_model_->resources_)
                {
                    throw std::invalid_argument("Encoded image belongs to a different model package");
                }
                if (image.data_->token_merge != prompt.image_token_merge)
                {
                    throw std::invalid_argument(
                        fmt::format("Encoded image was merged with fraction {}, but the chat merges {}",
                                    image.data_->token_merge, prompt.image_token_merge));
                }
            }
        };
        if (images.size() > 1 && get_config().model_type == "vlm-qwen3_5" && get_env_flag("SIMA_LLIMA_QWEN_FAST")
            && !get_env_flag("SIMA_LLIMA_RUN_SAVE_PREPROC_IMAGES"))
        {
            // OpenCV joins all workers before the request can consume or release the tensors.
            cv::parallel_for_(
                cv::Range(0, static_cast<int>(images.size())),
                [&](const cv::Range& range) {
                    for (int i = range.start; i < range.end; ++i) { prepare(i); }
                },
                4);
        }
        else
        {
            for (size_t i = 0; i < images.size(); ++i) { prepare(i); }
        }
    }


    void VisionLanguageModel::stage_chat_inputs(const RequestScope& request,
                                                const PreprocessedChat& prompt,
                                                std::span<const ImageInput> images)
    {
        if (request.is_cancelled()) { return; }

        const auto encoded_image = [&](size_t i) -> const EncodedImageData* {
            const auto* image = images.empty() ? nullptr : std::get_if<EncodedImage>(&images[i]);
            return image ? image->data_.get() : nullptr;
        };
        // With image token merging, encode and merge the images first: their kept tokens decide each
        // image's span of the prompt.
        const auto merge_start = std::chrono::steady_clock::now();
        std::vector<ImageTokenLayout> layouts;
        std::vector<std::vector<std::vector<std::byte>>> merged;
        if (prompt.image_token_merge > 0.0 && !prompt.image_tensors.empty())
        {
            // A prepared prompt may predate the current draft or merge setting.
            if (language_->draft) { check_image_merge_draft(get_config()); }
            layouts.resize(prompt.image_tensors.size());
            merged.resize(prompt.image_tensors.size());
            for (size_t i = 0; i < prompt.image_tensors.size(); ++i)
            {
                if (request.is_cancelled()) { return; }
                if (const auto* encoded = encoded_image(i)) { layouts[i].cells = encoded->cells; }
                else
                {
                    merged[i] = merge_image_tokens(get_config(), prompt.image_token_merge,
                                                   vision_model_->encode(prompt.image_tensors[i]), layouts[i].cells);
                }
            }
        }
        const auto merge_time = std::chrono::steady_clock::now() - merge_start;

        // Create buffers for the input embeds and deepstack features (for qwen3) and ofm maps for
        // vision models.
        auto outputs = language_->model->create_input_buffers(prompt.input_token_ids, layouts);
        if (outputs.audio.size() != prompt.audio_tensors.size())
        {
            throw std::invalid_argument("Audio attachments do not match the prompt");
        }

        // Audio ELFs write their padded extent. Later clips, images and text fill their rows afterward.
        const auto audio_token_id = language_->helper.get_audio_token_id();
        for (size_t i = 0; i < outputs.audio.size(); ++i)
        {
            if (request.is_cancelled()) { return; }
            const auto row   = outputs.audio[i].at(0).get_buf_begins()->front();
            const auto begin = prompt.input_token_ids.begin() + row;
            const auto end   = std::find_if(begin, prompt.input_token_ids.end(),
                                            [&](uint32_t token) { return token != audio_token_id; });
            if (std::distance(begin, end) != prompt.audio_tensors[i].num_tokens)
            {
                throw std::invalid_argument("Audio tokens do not match the supplied features");
            }
            audio_model_->run(prompt.audio_tensors[i], outputs.audio[i], request);
        }

        // Encode the image tensors to embeddings. The image embeddings are directly written to the
        // input embeddings for the language models.
        ChronoTimer timer_image_encode(true);
        timer_image_encode.include_elapsed(merge_time);
        for (size_t i = 0; i < prompt.image_tensors.size(); ++i)
        {
            if (request.is_cancelled()) { return; }
            auto& destinations  = outputs.images.at(i);
            const auto* encoded = encoded_image(i);
            if (!encoded && merged.empty())
            {
                vision_model_->run_model(prompt.image_tensors[i], &destinations);
                continue;
            }
            const auto& outputs = encoded ? encoded->outputs : merged[i];
            if (outputs.size() != destinations.size())
            {
                throw std::invalid_argument("Encoded image output count mismatch");
            }
            for (const auto& [port, slice] : destinations)
            {
                auto* buffer      = slice.get_buf_ptr();
                const auto& bytes = outputs.at(port);
                if (bytes.size() != buffer->get_buf_len(slice.get_buf_shapes()))
                {
                    throw std::invalid_argument("Encoded image output shape mismatch");
                }
                buffer->upload_raw(bytes.data(), buffer->get_buf_addr_offset(slice.get_buf_begins()), bytes.size());
            }
        }
        language_->resources->logger->info("Image encode time: {:.2f}s", timer_image_encode.stop());
    }


    std::vector<uint32_t> VisionLanguageModel::run_model(std::span<const uint32_t> input_token_ids,
                                                         const TokenGenerationOptions& options)
    {
        ModelLock models(language_);
        const bool streaming = options.callbacks.info.has_value() || options.callbacks.text.has_value();
        RequestScope request(models.get_target(), models.get_draft(), { options.callbacks, {}, false, streaming },
                             options.stop, options.stop_token_ids, options.cache_id);
        request.start_token_request();
        auto& language = models.get_target();
        language.create_input_buffers(input_token_ids);
        const auto limit =
            get_context_limit(input_token_ids.size(), options.max_new_tokens, get_config().pipeline_cfg.max_num_tokens);
        auto output = language.generate_tokens(request, input_token_ids, limit, {}, nullptr, 0);
        request.finish();
        request.throw_if_cancelled();
        return output.value_or(std::vector<uint32_t>());
    }


    std::vector<Eigen::bfloat16> VisionLanguageModel::run_model_for_logits(std::span<const uint32_t> input_token_ids,
                                                                           std::stop_token stop)
    {
        ModelLock models(language_);
        RequestScope request(models.get_target(), models.get_draft(), { .streaming = false }, std::move(stop));
        request.start_token_request();
        auto& language = models.get_target();
        request.invalidate_prompt_reuse();
        std::vector<Eigen::bfloat16> logits;
        for (size_t i = 0; i < input_token_ids.size(); ++i)
        {
            request.throw_if_cancelled();
            language.run_model_once(1, i, 0, input_token_ids[i], &logits);
        }
        request.finish();
        request.throw_if_cancelled();
        return logits;
    }


    LogLikelihoodResult
    VisionLanguageModel::run_model_for_loglikelihood(std::span<const uint32_t> input_token_ids,
                                                     size_t continuation_start,
                                                     std::span<const uint32_t> continuation_token_ids,
                                                     const LogLikelihoodOptions& options)
    {
        ModelLock models(language_);
        RequestScope request(models.get_target(), models.get_draft(), { .streaming = false }, options.stop);
        request.start_token_request();
        auto& language = models.get_target();
        request.invalidate_prompt_reuse();
        auto result =
            language.score(input_token_ids, continuation_start, continuation_token_ids, options.use_group_prefill);
        request.invalidate_prompt_reuse();
        request.finish();
        request.throw_if_cancelled();
        return result;
    }


    GenerationPerformanceResult VisionLanguageModel::run_model_for_ttnt(std::span<const uint32_t> input_token_ids,
                                                                        const TimingOptions& options)
    {
        ModelLock models(language_);
        RequestScope request(models.get_target(), models.get_draft(), { .streaming = false }, options.stop,
                             options.stop_token_ids);
        request.start_token_request();
        auto& language = models.get_target();
        request.invalidate_prompt_reuse();
        language.create_input_buffers(input_token_ids);
        GenerationPerformanceResult result;
        const auto limit =
            get_context_limit(input_token_ids.size(), options.max_new_tokens, get_config().pipeline_cfg.max_num_tokens);
        auto output = language.generate_tokens(request, input_token_ids, limit, ChronoTimer(true), &result, 0);
        // Profiling requests leave no reusable sequence state behind.
        request.invalidate_prompt_reuse();
        request.finish(&result);
        request.throw_if_cancelled();
        if (!output) { throw std::runtime_error("Performance request has insufficient token capacity"); }
        return result;
    }


    void VisionLanguageModel::stop_model()
    {
        language_->model->stop_model();
    }

    void VisionLanguageModel::set_draft_vlm(VisionLanguageModel* draft)
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        if (draft == this) { throw std::invalid_argument("A model cannot draft for itself"); }
        const auto next = draft ? draft->language_ : nullptr;
        if (language_->draft == next) { return; }
        if (next)
        {
            if (language_->helper.get_image_token_merge() > 0.0) { check_image_merge_draft(get_config()); }
            auto next_lock = acquire_idle_lock(next->run_mutex, "Model settings");
            language_->model->attach_draft(*next->model);
        }
        else { language_->model->invalidate_all_prompt_reuse(); }
        language_->draft = next;
    }

    size_t VisionLanguageModel::get_shared_resource_bytes() const
    {
        return language_->model->get_shared_resource_bytes();
    }
    size_t VisionLanguageModel::get_workspace_memory_bytes() const
    {
        return language_->model->get_workspace_memory_bytes();
    }

    size_t VisionLanguageModel::get_cache_count() const
    {
        return language_->model->get_cache_count();
    }

    size_t VisionLanguageModel::get_cache_bytes_per_slot() const
    {
        return language_->model->get_cache_bytes_per_slot();
    }

    bool VisionLanguageModel::remove_cache(const std::string& id)
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        std::unique_lock<std::mutex> draft_lock;
        if (language_->draft) { draft_lock = acquire_idle_lock(language_->draft->run_mutex, "Model settings"); }
        auto* draft = language_->draft ? language_->draft->model.get() : nullptr;
        return language_->model->remove_cache(id, draft);
    }

    void VisionLanguageModel::clear_caches()
    {
        auto lock = acquire_idle_lock(language_->run_mutex, "Model settings");
        std::unique_lock<std::mutex> draft_lock;
        if (language_->draft) { draft_lock = acquire_idle_lock(language_->draft->run_mutex, "Model settings"); }
        auto* draft = language_->draft ? language_->draft->model.get() : nullptr;
        language_->model->clear_caches(draft);
    }

} // namespace simaai::llima
