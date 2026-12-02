#include <spdlog/spdlog.h>
#include <openssl/sha.h>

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

namespace simaai {
namespace llima {

// Owns encoded image bytes and their identity.
// A weak reference to the vision package validates later reuse.
struct EncodedImageData {
    std::weak_ptr<ModelResources<VlmConfig>> resources;
    std::string identity;
    std::vector<std::vector<std::byte>> outputs;
};

// CPU-prepared prompt and the image identity associated with its cached state.
struct VisionLanguageModel::PreparedChatInputs {
    PreprocessedChat prompt;
    std::string image_identity;
};

// Shared language model, prompt helper, streamer and request lock.
// Targets retain an attached draft's runtime after the draft wrapper is destroyed.
struct LanguageRuntime {
    LanguageRuntime(std::filesystem::path path, std::shared_ptr<FileProvider> provider,
                    std::optional<std::string> system, std::optional<std::string> chat_template)
        : resources(ModelResources<VlmConfig>::acquire(path, std::move(provider))),
          Helper(resources->cfg, *resources->files, std::move(system), std::move(chat_template)),
          Streamer(Helper.get_tokenizer(), std::nullopt, [](const std::string&, bool, bool) {}) {}
    PreservedTokens GetStructuralTokens(const Chat& chat);
    std::shared_ptr<ModelResources<VlmConfig>> resources;
    VlmHelper Helper;
    TextStreamer Streamer;
    ToolCallFormat ToolFormat = ToolCallFormat::GenericJson;
    std::unique_ptr<LanguageModel> model;
    std::mutex run_mutex;
    std::shared_ptr<LanguageRuntime> draft;
};

namespace {

// Keeps the target and any attached draft alive and locks them for this call.
class ModelLock {
  public:
    explicit ModelLock(std::shared_ptr<LanguageRuntime> target);
    LanguageModel& GetTarget() const { return *_target->model; }
    LanguageModel* GetDraft() const { return _draft ? _draft->model.get() : nullptr; }

  private:
    std::shared_ptr<LanguageRuntime> _target;
    std::shared_ptr<LanguageRuntime> _draft;
    std::unique_lock<std::mutex> _target_lock;
    std::unique_lock<std::mutex> _draft_lock;
};

ModelLock::ModelLock(std::shared_ptr<LanguageRuntime> target)
    : _target(std::move(target)), _target_lock(_target->run_mutex, std::defer_lock) {
    for (;;) {
        _target_lock.lock();
        _draft = _target->draft;
        if (!_draft)
            break;
        _draft_lock = std::unique_lock(_draft->run_mutex, std::defer_lock);
        _target_lock.unlock();
        std::lock(_target_lock, _draft_lock);
        if (_target->draft == _draft)
            break;
        _draft_lock.unlock();
        _target_lock.unlock();
    }
}

std::optional<uint16_t> GetContextLimit(size_t prompt_size, std::optional<uint16_t> max_new_tokens,
                                      uint16_t capacity) {
    if (!max_new_tokens) return std::nullopt;
    return std::min<size_t>(capacity, prompt_size + *max_new_tokens);
}

std::unique_lock<std::mutex> AcquireIdleLock(std::mutex& mutex) {
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock.owns_lock())
        throw std::logic_error("Model settings cannot change during a request");
    return lock;
}
} // namespace

namespace {
std::string ComputeImageDigest(const std::vector<Eigen::bfloat16>& tensor) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(tensor.data()),
           tensor.size() * sizeof(Eigen::bfloat16), digest);
    return {reinterpret_cast<const char*>(digest), sizeof(digest)};
}
}


bool VisionLanguageModel::SupportsImage() const { return _language->resources->cfg.SupportsImage(); }
std::string_view VisionLanguageModel::GetModelType() const { return _language->resources->cfg.model_type; }

Chat VisionLanguageModel::create_chat() {
    return Chat(_language->Helper);
}

ToolCallFormat VisionLanguageModel::GetToolCallFormat() const { return _language->ToolFormat; }

void VisionLanguageModel::set_reloc(const std::string& name) {
    auto lock = AcquireIdleLock(_language->run_mutex);
    _language->model->set_reloc(name);
}

void VisionLanguageModel::unset_reloc() {
    auto lock = AcquireIdleLock(_language->run_mutex);
    _language->model->unset_reloc();
}

VisionLanguageModel::~VisionLanguageModel() = default;

VisionLanguageModel::VisionLanguageModel(std::filesystem::path model_path, ModelOptions options)
    : _language([&] {
    if (!options.max_cache_slots)
        throw std::invalid_argument("max_cache_slots must be positive");
    return std::make_shared<LanguageRuntime>(model_path, options.Files,
        options.system_prompt, options.chat_template);
}())
{
    _language->ToolFormat = GetToolCallFormatForModel(_language->resources->cfg.model_type);
    if (_language->resources->cfg.SupportsImage()) {
        // VisionModel loads its stage1 ELFs and vlm_config.json through the
        // same FileProvider as the language path, so over PCIe they are pulled
        // (fetch -> load -> evict), one ELF on disk at a time.
        _vision_model = std::make_unique<VisionModel>(model_path, _language->resources->files);
    }
    _language->model = std::make_unique<LanguageModel>(
        model_path,
        _language->Helper.get_stop_token_ids(),
        _language->Helper.get_image_token_id(),
        _language->Helper.get_pad_token_id(),
        _language->Streamer,
        _language->resources->files, options.max_cache_slots
    );

    // Dummy-query warmup. Skipped in spec mode: drafts have no standalone
    // run_model path.
    if (!_language->resources->cfg.lm_cfg.is_spec_decode()) {
        Chat chat = create_chat();
        if (_language->resources->cfg.SupportsImage() && sample_image_file_name.has_value()) {
            chat.add_image(sample_image_file_name.value());
            chat.add_query("Describe what's in the image");
        } else {
            chat.add_query("Hi");
        }
        generate(chat, {.max_new_tokens = 2});
    }

    // Pre-warm OMP thread pool to avoid libgomp first-call cost.
    warmup_omp();
    // Constructor warmup is not an application cache association.
    _language->model->clear_caches();
}


std::vector<EncodedImage> VisionLanguageModel::encode_images(std::span<const cv::Mat> images) {
    if (!_vision_model) throw std::logic_error("Model does not support images");
    std::lock_guard lock(_language->run_mutex);
    std::vector<EncodedImage> encoded;
    encoded.reserve(images.size());
    for (const auto& pixels : images) {
        auto tensor = _language->Helper.preprocess_image(pixels);
        auto data = std::make_shared<EncodedImageData>();
        data->resources = _vision_model->_resources;
        data->identity = ComputeImageDigest(tensor);
        data->outputs = _vision_model->encode(tensor);
        EncodedImage image;
        image._data = std::move(data);
        encoded.emplace_back(std::move(image));
    }
    return encoded;
}

ChatResult VisionLanguageModel::generate(const Chat& chat, const GenerationOptions& options) {
    return generate_chat(chat, options, nullptr);
}

ChatResult VisionLanguageModel::generate_chat(
    const Chat& chat, const GenerationOptions& options, ChatBenchmark* benchmark
) {
    ChatResult result;
    ModelLock models(_language);
    if (options.stop.stop_requested()) {
        result.finish = FinishReason::Cancelled;
        return result;
    }

    auto markers = _language->GetStructuralTokens(chat);
    if (!options.preserve_structural_tokens) markers.clear();
    const bool streaming = options.callbacks.info || options.callbacks.text || options.performance_summary;
    RequestScope request(models.GetTarget(), models.GetDraft(),
                         {options.callbacks, markers, options.performance_summary, streaming},
                         options.stop, options.stop_token_ids, options.cache_id);

    ChronoTimer timer_ttft(true);
    auto input = prepare_chat_inputs(request, chat, options, benchmark);
    if (request.IsCancelled()) {
        result.finish = FinishReason::Cancelled;
        return result;
    }

    request.start();
    if (benchmark) {
        // Each benchmark sample measures cold prefill for the selected pair.
        request.invalidate_prompt_reuse();
    }
    request.set_image_identity(std::move(input.image_identity));
    stage_chat_inputs(request, input, options.images);

    const auto limit = GetContextLimit(input.prompt.input_token_ids.size(), options.max_new_tokens,
                                    GetConfig().pipeline_cfg.max_num_tokens);
    auto ids = models.GetTarget()._generate_tokens(request, input.prompt.input_token_ids, limit,
        timer_ttft, &result.performance, input.prompt.stable_prefix_token_count);
    request.finish(&result.performance);

    if (request.IsCancelled()) {
        result.finish = FinishReason::Cancelled;
        result.performance = {};
        return result;
    }
    if (request.IsLengthLimitReached() || !ids) result.finish = FinishReason::Length;
    if (ids) {
        result.token_ids = std::move(*ids);
        result.performance.generated_tokens = result.token_ids.size();
        // Profiling measures sampled tokens. Chat reports only returned tokens.
        auto& timings = result.performance.token_durations;
        if (timings.size() > result.token_ids.size()) timings.resize(result.token_ids.size());
        if (!benchmark) {
            auto& tokenizer = *_language->Helper.get_tokenizer();
            result.text = markers.empty() ? tokenizer.decode(result.token_ids, true)
                : decode_tool_call_output(tokenizer, result.token_ids, markers);
        }
    }
    return result;
}

const VlmConfig& VisionLanguageModel::GetConfig() const {
    return _language->resources->cfg;
}

PreservedTokens LanguageRuntime::GetStructuralTokens(const Chat& chat) {
    PreservedTokens preserved_tokens;
    auto* tokenizer = Helper.get_tokenizer();
    if (chat.has_tools()) {
        preserved_tokens = resolve_tool_call_special_tokens(ToolFormat, *tokenizer);
    }
    const auto& model_type = resources->cfg.model_type;
    const auto reasoning_format = GetReasoningFormatForModel(model_type);
    if (chat.IsThinkingEnabled() && reasoning_format == ReasoningFormat::None) {
        throw std::invalid_argument(
            "Thinking is not supported for model type '" + model_type + "'"
        );
    }
    // gpt_oss always emits harmony channel tokens; preserve them even with
    // thinking off so the parser can strip to the final channel.
    if (chat.IsThinkingEnabled() || reasoning_format == ReasoningFormat::GptOss) {
        for (const auto marker : GetReasoningSpecialTokens(reasoning_format)) {
            try {
                preserved_tokens.emplace_back(
                    tokenizer->TokenToId(std::string(marker)), marker
                );
            } catch (const std::exception&) {
                throw std::runtime_error(
                    "Reasoning token '" + std::string(marker) + "' is missing from the tokenizer"
                );
            }
        }
    }
    return preserved_tokens;
}

VisionLanguageModel::PreparedChatInputs VisionLanguageModel::prepare_chat_inputs(
    const RequestScope& request, const Chat& chat, const GenerationOptions& options,
    ChatBenchmark* benchmark
) {
    if (request.IsCancelled()) return {};
    ChronoTimer timer_preprocess(true);
    if (!benchmark)
        _language->resources->logger->info("Chat:\n{}", chat.get_messages().dump(4));
    const bool supplied_images = !options.images.empty();
    PreparedChatInputs input{_language->Helper.preprocess(chat, !supplied_images), {}};
    auto& prompt = input.prompt;
    const auto prompt_size = prompt.input_token_ids.size();
    if (options.reject_oversized_prompt) {
        const auto context_size = _language->resources->cfg.pipeline_cfg.max_num_tokens;
        if (prompt_size >= context_size) {
            throw std::length_error(fmt::format(
                "Prompt uses {} tokens; model context is {}. Start a new conversation or shorten the input.",
                prompt_size, context_size));
        }
        if (options.max_new_tokens && prompt_size + *options.max_new_tokens > UINT16_MAX)
            throw std::length_error("Requested token budget exceeds the LLiMa token limit");
    }
    if (supplied_images) {
        if (options.images.size() != prompt.image_count)
            throw std::invalid_argument("Supplied image count must match the chat image placeholders");
        if (!_vision_model) throw std::invalid_argument("Model does not support images");
        prompt.image_tensors.resize(options.images.size());
    }
    if (benchmark) {
        if (benchmark->max_context > _language->resources->cfg.pipeline_cfg.max_num_tokens)
            throw std::invalid_argument("Requested context exceeds the compiled model context");
        const size_t input_tokens = prompt.input_token_ids.size();
        if (!options.max_new_tokens || *options.max_new_tokens == 0 || input_tokens == 0 ||
            input_tokens + *options.max_new_tokens > benchmark->max_context)
            throw std::invalid_argument("Image/text prompt plus output budget exceeds context; no truncation applied");
        benchmark->input_tokens = input_tokens;
        benchmark->formatted_prompt = std::move(prompt.formatted_prompt);
        _language->resources->logger->info("Benchmark prompt: {} input tokens, {} images", input_tokens,
                                       prompt.image_count);
    } else {
        _language->resources->logger->info("Formatted prompt: {}", prompt.formatted_prompt);
    }
    // Placeholder IDs alone do not identify the pixels encoded into the cache.
    for (size_t i = 0; i < prompt.image_tensors.size(); ++i) {
        if (request.IsCancelled()) return input;
        auto& tensor = prompt.image_tensors[i];
        if (!supplied_images) {
            input.image_identity += ComputeImageDigest(tensor);
        } else if (const auto* pixels = std::get_if<cv::Mat>(&options.images[i])) {
            tensor = _language->Helper.preprocess_image(*pixels);
            input.image_identity += ComputeImageDigest(tensor);
        } else {
            const auto& image = std::get<EncodedImage>(options.images[i]);
            if (!image._data || image._data->resources.lock() != _vision_model->_resources)
                throw std::invalid_argument("Encoded image belongs to a different model package");
            input.image_identity += image._data->identity;
        }
    }
    _language->resources->logger->info("Preprocess time: {:.2f}s", timer_preprocess.stop());
    return input;
}

void VisionLanguageModel::stage_chat_inputs(
    const RequestScope& request, const PreparedChatInputs& input, std::span<const ImageInput> images
) {
    if (request.IsCancelled()) return;
    const auto& prompt = input.prompt;

    // Create buffers for the input embeds and deepstack features (for qwen3) and ofm maps for
    // vision models.
    auto vision_ofm_maps = _language->model->create_input_buffers(
        prompt.input_token_ids
    );

    // Encode the image tensors to embeddings. The image embeddings are directly written to the
    // input embeddings for the language models.
    ChronoTimer timer_image_encode(true);
    for (size_t i = 0; i < prompt.image_tensors.size(); ++i) {
        if (request.IsCancelled()) return;
        auto& destinations = vision_ofm_maps.at(i);
        const auto* encoded = images.empty() ? nullptr : std::get_if<EncodedImage>(&images[i]);
        if (!encoded) {
            _vision_model->run_model(prompt.image_tensors[i], &destinations);
            continue;
        }
        const auto& outputs = encoded->_data->outputs;
        if (outputs.size() != destinations.size()) throw std::invalid_argument("Encoded image output count mismatch");
        for (const auto& [port, slice] : destinations) {
            auto* buffer = slice.get_buf_ptr();
            const auto& bytes = outputs.at(port);
            if (bytes.size() != buffer->get_buf_len(slice.get_buf_shapes()))
                throw std::invalid_argument("Encoded image output shape mismatch");
            buffer->upload_raw(bytes.data(), buffer->get_buf_addr_offset(slice.get_buf_begins()), bytes.size());
        }
    }
    _language->resources->logger->info("Image encode time: {:.2f}s", timer_image_encode.stop());
}


std::vector<uint32_t> VisionLanguageModel::run_model(
    std::span<const uint32_t> input_token_ids,
    const TokenGenerationOptions& options
) {
    ModelLock models(_language);
    const bool streaming = options.callbacks.info.has_value() || options.callbacks.text.has_value();
    RequestScope request(models.GetTarget(), models.GetDraft(), {options.callbacks, {}, false, streaming},
                         options.stop, options.stop_token_ids, options.cache_id);
    request.start_token_request();
    auto& language = models.GetTarget();
    language.create_input_buffers(input_token_ids);
    const auto limit = GetContextLimit(input_token_ids.size(), options.max_new_tokens,
                                    GetConfig().pipeline_cfg.max_num_tokens);
    auto output = language._generate_tokens(request, input_token_ids, limit, {}, nullptr, 0);
    request.finish();
    request.throw_if_cancelled();
    return output.value_or(std::vector<uint32_t>());
}


std::vector<Eigen::bfloat16> VisionLanguageModel::run_model_for_logits(
    std::span<const uint32_t> input_token_ids, std::stop_token stop
) {
    ModelLock models(_language);
    RequestScope request(models.GetTarget(), models.GetDraft(), {.streaming = false}, stop);
    request.start_token_request();
    auto& language = models.GetTarget();
    request.invalidate_prompt_reuse();
    std::vector<Eigen::bfloat16> logits;
    for (size_t i = 0; i < input_token_ids.size(); ++i) {
        request.throw_if_cancelled();
        language.run_model_once(1, i, 0, input_token_ids[i], &logits);
    }
    request.finish();
    request.throw_if_cancelled();
    return logits;
}


LogLikelihoodResult VisionLanguageModel::run_model_for_loglikelihood(
    std::span<const uint32_t> input_token_ids,
    size_t continuation_start,
    std::span<const uint32_t> continuation_token_ids,
    const LogLikelihoodOptions& options
) {
    ModelLock models(_language);
    RequestScope request(models.GetTarget(), models.GetDraft(), {.streaming = false}, options.stop);
    request.start_token_request();
    auto& language = models.GetTarget();
    request.invalidate_prompt_reuse();
    auto result = language._score(input_token_ids, continuation_start, continuation_token_ids, options.use_group_prefill);
    request.invalidate_prompt_reuse();
    request.finish();
    request.throw_if_cancelled();
    return result;
}


GenerationPerformanceResult VisionLanguageModel::run_model_for_ttnt(
    std::span<const uint32_t> input_token_ids,
    const TimingOptions& options
) {
    ModelLock models(_language);
    RequestScope request(models.GetTarget(), models.GetDraft(), {.streaming = false},
                         options.stop, options.stop_token_ids);
    request.start_token_request();
    auto& language = models.GetTarget();
    request.invalidate_prompt_reuse();
    language.create_input_buffers(input_token_ids);
    GenerationPerformanceResult result;
    const auto limit = GetContextLimit(input_token_ids.size(), options.max_new_tokens,
                                    GetConfig().pipeline_cfg.max_num_tokens);
    auto output = language._generate_tokens(request, input_token_ids, limit, ChronoTimer(true), &result, 0);
    // Profiling requests leave no reusable sequence state behind.
    request.invalidate_prompt_reuse();
    request.finish(&result);
    request.throw_if_cancelled();
    if (!output) throw std::runtime_error("Performance request has insufficient token capacity");
    return result;
}


void VisionLanguageModel::stop_model() {
    _language->model->stop_model();
}

void VisionLanguageModel::set_draft_vlm(VisionLanguageModel* draft) {
    auto lock = AcquireIdleLock(_language->run_mutex);
    if (draft == this)
        throw std::invalid_argument("A model cannot draft for itself");
    const auto next = draft ? draft->_language : nullptr;
    if (_language->draft == next) return;
    if (next) {
        auto next_lock = AcquireIdleLock(next->run_mutex);
        _language->model->attach_draft(*next->model);
    } else {
        _language->model->invalidate_all_prompt_reuse();
    }
    _language->draft = next;
}

size_t VisionLanguageModel::GetSharedResourceBytes() const {
    return _language->model->GetSharedResourceBytes();
}
size_t VisionLanguageModel::GetWorkspaceMemoryBytes() const {
    return _language->model->GetWorkspaceMemoryBytes();
}

size_t VisionLanguageModel::GetCacheCount() const {
    return _language->model->GetCacheCount();
}

size_t VisionLanguageModel::GetCacheBytesPerSlot() const {
    return _language->model->GetCacheBytesPerSlot();
}

bool VisionLanguageModel::RemoveCache(const std::string& id) {
    auto lock = AcquireIdleLock(_language->run_mutex);
    std::unique_lock<std::mutex> draft_lock;
    if (_language->draft) draft_lock = AcquireIdleLock(_language->draft->run_mutex);
    auto* draft = _language->draft ? _language->draft->model.get() : nullptr;
    return _language->model->RemoveCache(id, draft);
}

void VisionLanguageModel::clear_caches() {
    auto lock = AcquireIdleLock(_language->run_mutex);
    std::unique_lock<std::mutex> draft_lock;
    if (_language->draft) draft_lock = AcquireIdleLock(_language->draft->run_mutex);
    auto* draft = _language->draft ? _language->draft->model.get() : nullptr;
    _language->model->clear_caches(draft);
}

}
}
