#include <spdlog/spdlog.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "reasoning_parser.hpp"
#include "utils.hpp"
#include "vision_language_model.hpp"

namespace simaai {
namespace llima {

namespace {

// The bytes of each vision output, read back from its MLA buffer.
std::map<uint8_t, std::vector<uint8_t>> read_vision_outputs(
    const std::map<uint8_t, MLABufferSlice>& outputs
) {
    std::map<uint8_t, std::vector<uint8_t>> bytes;
    for (const auto& [ofm_idx, slice]: outputs) {
        const MLABuffer* buffer = slice.get_buf_ptr();
        const uint64_t offset = slice.get_byte_offset();
        const uint64_t size = buffer->get_buf_len(slice.get_buf_shapes());
        buffer->invalidate_cache(offset, size);
        const auto* data = static_cast<const uint8_t*>(buffer->get_virtual_addr()) + offset;
        bytes.emplace(ofm_idx, std::vector<uint8_t>(data, data + size));
    }
    return bytes;
}


void write_vision_outputs(
    const std::map<uint8_t, std::vector<uint8_t>>& bytes,
    const std::map<uint8_t, MLABufferSlice>& outputs
) {
    if (bytes.size() != outputs.size())
        throw std::runtime_error("Cached image embeddings do not match the vision outputs");
    for (const auto& [ofm_idx, slice]: outputs) {
        const auto& data = bytes.at(ofm_idx);
        MLABuffer* buffer = slice.get_buf_ptr();
        if (data.size() != buffer->get_buf_len(slice.get_buf_shapes()))
            throw std::runtime_error("Cached image embeddings do not match the vision outputs");
        buffer->upload_raw(data.data(), slice.get_byte_offset(), data.size());
    }
}

}  // namespace


VisionLanguageModel::VisionLanguageModel(
    std::filesystem::path model_path,
    std::optional<std::string> system_prompt,
    std::optional<std::string> chat_template
) : VisionLanguageModel(
        std::move(model_path), std::move(system_prompt), std::move(chat_template), nullptr
    ) {}

VisionLanguageModel::VisionLanguageModel(
    std::filesystem::path model_path,
    std::optional<std::string> system_prompt,
    std::optional<std::string> chat_template,
    std::shared_ptr<FileProvider> file_provider
) : BaseModel(model_path, file_provider),
    _vlm_helper(_cfg, *_files, system_prompt, chat_template),
    _text_streamer(_vlm_helper.get_tokenizer(), std::nullopt, std::nullopt)
{
    _tool_call_format = tool_call_format_for_model(_cfg.model_type);
    if (_cfg.support_image()) {
        // VisionModel loads its stage1 ELFs and vlm_config.json through the
        // same FileProvider as the language path, so over PCIe they are pulled
        // (fetch -> load -> evict), one ELF on disk at a time.
        _vision_model_ptr = std::make_unique<VisionModel>(model_path, _files);
    }
    _language_model_ptr = std::make_unique<LanguageModel>(
        model_path,
        _vlm_helper.get_stop_token_ids(),
        _vlm_helper.get_image_token_id(),
        _vlm_helper.get_pad_token_id(),
        _text_streamer,
        _files
    );

    // Dummy-query warmup. Skipped in spec mode: drafts have no standalone
    // run_model path.
    if (!_cfg.lm_cfg.is_spec_decode()) {
        Chat chat = create_chat();
        if (_cfg.support_image() && sample_image_file_name.has_value()) {
            chat.add_image(sample_image_file_name.value());
            chat.add_query("Describe what's in the image");
        } else {
            chat.add_query("Hi");
        }
        _text_streamer.disable();
        run_model(chat, 2);
        _text_streamer.enable();
    }

    // Pre-warm OMP thread pool to avoid libgomp first-call cost.
    warmup_omp();
}


std::optional<std::string> VisionLanguageModel::run_model(
    const Chat& chat, std::optional<uint16_t> max_new_tokens
) {
    auto result = _run_chat_model(chat, max_new_tokens);
    if (result.has_value())
        return _vlm_helper.get_tokenizer()->decode(result.value(), true);
    return std::nullopt;
}


std::vector<float> VisionLanguageModel::run_action_expert(
    std::span<const float> noise, std::optional<uint16_t> num_steps
) {
    std::lock_guard<std::mutex> lock(_run_mutex);
    return _language_model_ptr->run_action_expert(noise, num_steps);
}


void VisionLanguageModel::set_image_cache_size(size_t max_images) {
    std::lock_guard<std::mutex> lock(_run_mutex);
    _image_cache.set_capacity(max_images);
}


void VisionLanguageModel::set_image_token_merge(double fraction) {
    std::lock_guard<std::mutex> lock(_run_mutex);
    // One bipartite matching merges at most every other token.
    if (!(fraction >= 0.0 && fraction <= 0.5))
        throw std::invalid_argument("The image token merge fraction must be between 0 and 0.5");
    if (fraction > 0.0) {
        if (!_vision_model_ptr || _cfg.model_type != "vlm-cosmos3_edge" || !_cfg.has_multiple_resolutions())
            throw std::invalid_argument(
                "Image token merging is only supported for Cosmos3-Edge compiled at several resolutions"
            );
        if (!_cfg.pipeline_cfg.quantize_embeddings)
            throw std::invalid_argument("Image token merging needs quantized input embeddings");
        if (!_cfg.vm_cfg.value().deepstack_visual_indexes.empty())
            throw std::invalid_argument("Image token merging does not support deepstack vision features");
    }
    _vlm_helper.set_image_token_merge(fraction);
    // Cached embeddings are merged at the fraction they were encoded with.
    _image_cache.clear();
}


std::map<uint8_t, MLABufferSlice>& VisionLanguageModel::_image_cache_outputs(
    size_t resolution_idx
) {
    if (const auto it = _image_cache_output_maps.find(resolution_idx);
        it != _image_cache_output_maps.end())
        return it->second;
    if (!_cfg.vm_cfg.value().deepstack_visual_indexes.empty())
        throw std::runtime_error("encode_images does not support deepstack vision features");
    // Shaped like the image's span of the input embeds (and scales), so the bytes are the same.
    const size_t num_tokens = _cfg.mm_tokens_per_image(resolution_idx);
    const bool quantized = _cfg.pipeline_cfg.quantize_embeddings;
    auto add_output = [&](
        std::map<uint8_t, MLABufferSlice>& outputs, uint8_t ofm_idx, std::vector<size_t> shape,
        const std::string& dtype
    ) {
        auto buffer = std::make_unique<MLABuffer>(
            fmt::format("image_cache_r{}_ofm{}", resolution_idx, ofm_idx), shape, dtype, true
        );
        buffer->allocate();
        outputs.emplace(ofm_idx, MLABufferSlice(
            buffer.get(), std::vector<uint32_t>(shape.size(), 0),
            std::vector<uint32_t>(shape.begin(), shape.end())
        ));
        _image_cache_buffers.push_back(std::move(buffer));
    };
    std::map<uint8_t, MLABufferSlice> outputs;
    add_output(outputs, 0, {num_tokens, _cfg.lm_cfg.hidden_size}, quantized ? "int8" : "bfloat16");
    if (quantized)
        add_output(outputs, 1, {num_tokens, 1}, "bfloat16");
    return _image_cache_output_maps.emplace(resolution_idx, std::move(outputs)).first->second;
}


size_t VisionLanguageModel::encode_images(std::span<const std::filesystem::path> images) {
    std::lock_guard<std::mutex> lock(_run_mutex);
    if (!_vision_model_ptr)
        throw std::runtime_error("The model has no vision encoder");
    if (_image_cache.capacity() == 0)
        throw std::logic_error("encode_images needs the image cache (set_image_cache_size)");
    ChronoTimer timer(true);
    std::vector<ImageSource> files;
    std::vector<std::string> keys;
    for (const auto& image: images) {
        const auto key = ImageEmbeddingCache::key_of(image);
        if (!key.has_value())
            throw std::invalid_argument(fmt::format("Image {} does not exist", image.string()));
        if (_image_cache.find(key.value()) != nullptr
            || std::find(keys.begin(), keys.end(), key.value()) != keys.end())
            continue;
        files.emplace_back(image);
        keys.push_back(key.value());
    }
    std::vector<size_t> resolution_indices;
    const auto tensors = _vlm_helper.preprocess_images(files, resolution_indices);
    double merge_s = 0.0;
    for (size_t i = 0; i < tensors.size(); ++i)
        _image_cache.insert(keys[i], _encode_image(tensors[i], resolution_indices[i], &merge_s));
    _logger->info(
        "Encoded {} of {} images ahead into the image cache: {:.3f}s (token merge {:.3f}s)",
        tensors.size(), images.size(), timer.stop(), merge_s
    );
    return tensors.size();
}


ImageEmbeddingCache::Entry VisionLanguageModel::_encode_image(
    const std::vector<Eigen::bfloat16>& tensor, size_t resolution_idx, double* merge_s
) {
    auto& outputs = _image_cache_outputs(resolution_idx);
    _vision_model_ptr->run_model(tensor, &outputs, resolution_idx);
    ImageEmbeddingCache::Entry entry{resolution_idx, read_vision_outputs(outputs)};
    const double fraction = _vlm_helper.get_image_token_merge();
    if (fraction > 0.0) {
        ChronoTimer timer(true);
        const size_t num_tokens = _cfg.mm_tokens_per_image(resolution_idx);
        const auto& values = entry.outputs.at(0);
        const auto& scales = entry.outputs.at(1);
        std::vector<uint8_t> merged_values, merged_scales;
        entry.cells = merge_quantized_image_tokens(
            values, scales, num_tokens, _cfg.lm_cfg.hidden_size, scales.size() / num_tokens, fraction,
            merged_values, merged_scales
        );
        entry.outputs[0] = std::move(merged_values);
        entry.outputs[1] = std::move(merged_scales);
        if (merge_s != nullptr)
            *merge_s += timer.stop();
    }
    return entry;
}


std::optional<std::vector<uint32_t>> VisionLanguageModel::_run_chat_model(
    const Chat& chat, std::optional<uint16_t> max_new_tokens,
    std::optional<uint16_t> strict_max_context, PreprocessedChat* prepared,
    GenerationPerformanceResult* performance_result
) {
    // Acquire lock to ensure only one inference runs at a time
    std::lock_guard<std::mutex> lock(_run_mutex);
    std::vector<std::pair<uint32_t, std::string>> preserved_tokens;
    auto* tokenizer = _vlm_helper.get_tokenizer();
    if (chat.has_tools()) {
        preserved_tokens = resolve_tool_call_special_tokens(_tool_call_format, *tokenizer);
    }
    const auto reasoning_format = reasoning_format_for_model(_cfg.model_type);
    if (chat.get_enable_thinking() && reasoning_format == ReasoningFormat::None) {
        throw std::invalid_argument(
            "Thinking is not supported for model type '" + _cfg.model_type + "'"
        );
    }
    // gpt_oss always emits harmony channel tokens; preserve them even with
    // thinking off so the parser can strip to the final channel.
    if (chat.get_enable_thinking() || reasoning_format == ReasoningFormat::GptOss) {
        for (const auto marker : reasoning_special_tokens(reasoning_format)) {
            try {
                preserved_tokens.emplace_back(
                    tokenizer->token_to_id(std::string(marker)), marker
                );
            } catch (const std::exception&) {
                throw std::runtime_error(
                    "Reasoning token '" + std::string(marker) + "' is missing from the tokenizer"
                );
            }
        }
    }
    const bool preserve_structural_tokens = !preserved_tokens.empty();
    _text_streamer.set_preserved_token_ids(std::move(preserved_tokens));
    // Keep the existing setter for ABI compatibility; it now gates all
    // request-specific structural markers, not only tool-call markers.
    _text_streamer.set_tool_call_enabled(preserve_structural_tokens);
    
    ChronoTimer timer_ttft(true);

    // Preprocess the chat.
    ChronoTimer timer_preprocess(true);
    if (!strict_max_context.has_value())
        _logger->info("Chat:\n{}", chat.get_messages().dump(4));
    const bool use_image_cache = _image_cache.capacity() > 0;
    auto cached_resolution = [this](const std::filesystem::path& file) -> std::optional<size_t> {
        const auto key = ImageEmbeddingCache::key_of(file);
        const auto* entry = key.has_value() ? _image_cache.find(key.value()) : nullptr;
        return entry != nullptr ? std::optional<size_t>(entry->resolution_idx) : std::nullopt;
    };
    auto preprocessed_data = use_image_cache
        ? _vlm_helper.preprocess(chat, cached_resolution) : _vlm_helper.preprocess(chat);
    if (strict_max_context.has_value()) {
        const size_t context = strict_max_context.value();
        if (context > _cfg.pipeline_cfg.max_num_tokens)
            throw std::invalid_argument("Requested context exceeds the compiled model context");
        if (!max_new_tokens.has_value() || max_new_tokens.value() == 0
            || preprocessed_data.input_token_ids.empty()
            || preprocessed_data.input_token_ids.size() + max_new_tokens.value() > context)
            throw std::invalid_argument(
                "Image/text prompt plus output budget exceeds context; no truncation applied"
            );
        // Each evaluation sample starts from an empty prompt cache.
        _language_model_ptr->clear_cached_token_ids();
        if (_draft_vlm_ptr != nullptr)
            _draft_vlm_ptr->_language_model_ptr->clear_cached_token_ids();
        _text_streamer.enable();
    }
    if (strict_max_context.has_value())
        _logger->info("Benchmark prompt: {} input tokens, {} images",
            preprocessed_data.input_token_ids.size(), preprocessed_data.image_tensors.size());
    else
        _logger->info("Formatted prompt: {}", preprocessed_data.formatted_prompt);
    _logger->info("Preprocess time: {:.2f}s", timer_preprocess.stop());

    // Encode the image tensors to embeddings. The image embeddings are directly written to the
    // input embeddings for the language models. With image token merging, the images are encoded
    // and merged first, since the kept tokens decide each image's span of the prompt.
    ChronoTimer timer_image_encode(true);
    const size_t num_images = preprocessed_data.image_tensors.size();
    const bool merge_tokens = _vlm_helper.get_image_token_merge() > 0.0;
    if (merge_tokens && _draft_vlm_ptr != nullptr)
        throw std::runtime_error("Image token merging does not support speculative decoding");
    // Cached images first: caching the others may evict them, so they are cached last.
    std::vector<const ImageEmbeddingCache::Entry*> cached_entries(num_images, nullptr);
    for (size_t i = 0; i < num_images; ++i) {
        if (!preprocessed_data.image_tensors[i].empty())
            continue;
        const auto& file = preprocessed_data.image_files[i];
        const auto key = ImageEmbeddingCache::key_of(file);
        cached_entries[i] = key.has_value() ? _image_cache.find(key.value()) : nullptr;
        if (cached_entries[i] == nullptr)
            throw std::runtime_error(fmt::format(
                "Image {} changed while the chat was prepared", file.string()
            ));
    }
    auto resolution_of = [&](size_t i) {
        return i < preprocessed_data.image_resolution_indices.size()
            ? preprocessed_data.image_resolution_indices[i] : size_t{0};
    };
    std::vector<ImageEmbeddingCache::Entry> merged_entries(merge_tokens ? num_images : 0);
    std::vector<ImageTokenLayout> image_layouts;
    double merge_s = 0.0;
    if (merge_tokens) {
        for (size_t i = 0; i < num_images; ++i) {
            if (cached_entries[i] == nullptr)
                merged_entries[i] = _encode_image(
                    preprocessed_data.image_tensors[i], resolution_of(i), &merge_s
                );
            const auto& entry = cached_entries[i] != nullptr ? *cached_entries[i] : merged_entries[i];
            image_layouts.push_back({entry.resolution_idx, entry.cells});
        }
    }

    // Create buffers for the input embeds and deepstack features (for qwen3) and ofm maps for
    // vision models.
    auto vision_ofm_maps = _language_model_ptr->create_input_buffers(
        preprocessed_data.input_token_ids, image_layouts
    );
    if (vision_ofm_maps.size() != num_images) {
        throw std::runtime_error(fmt::format(
            "Prompt has {} image spans for {} images", vision_ofm_maps.size(), num_images
        ));
    }
    size_t num_cached_images = 0;
    for (size_t i = 0; i < num_images; ++i) {
        if (cached_entries[i] == nullptr)
            continue;
        write_vision_outputs(cached_entries[i]->outputs, vision_ofm_maps[i]);
        ++num_cached_images;
    }
    for (size_t i = 0; i < num_images; ++i) {
        if (cached_entries[i] != nullptr)
            continue;
        const size_t resolution_idx = resolution_of(i);
        if (merge_tokens)
            write_vision_outputs(merged_entries[i].outputs, vision_ofm_maps[i]);
        else
            _vision_model_ptr->run_model(
                preprocessed_data.image_tensors[i], &vision_ofm_maps[i], resolution_idx
            );
        if (use_image_cache && !preprocessed_data.image_files[i].empty()) {
            if (const auto key = ImageEmbeddingCache::key_of(preprocessed_data.image_files[i]))
                _image_cache.insert(
                    key.value(), merge_tokens ? std::move(merged_entries[i])
                        : ImageEmbeddingCache::Entry{resolution_idx, read_vision_outputs(vision_ofm_maps[i])}
                );
        }
    }
    _logger->info(
        "Image encode time: {:.2f}s ({} of {} images from the image cache{})",
        timer_image_encode.stop(), num_cached_images, num_images,
        merge_tokens ? fmt::format("; token merge {:.3f}s", merge_s) : std::string()
    );

    // Decode the text and image embeddings. When a draft VLM is configured
    // (set_draft_vlm), dispatch to speculative decoding; otherwise run the
    // normal language-model decode loop.
    std::optional<uint16_t> max_num_tokens{};
    if (max_new_tokens.has_value())
        max_num_tokens = preprocessed_data.input_token_ids.size() + max_new_tokens.value();

    auto output_token_ids = _run_language_model(
        preprocessed_data.input_token_ids, max_num_tokens, timer_ttft,
        performance_result, preprocessed_data.stable_prefix_token_count
    );

    if (prepared != nullptr)
        *prepared = std::move(preprocessed_data);
    return output_token_ids;
}


std::optional<std::vector<uint32_t>> VisionLanguageModel::_run_language_model(
    std::span<const uint32_t> input_token_ids,
    std::optional<uint16_t> max_num_tokens,
    std::optional<ChronoTimer> timer_ttft,
    GenerationPerformanceResult* performance_result,
    uint16_t stable_prefix_token_count
) {
    if (_draft_vlm_ptr == nullptr) {
        return _language_model_ptr->run_model(
            input_token_ids, timer_ttft, max_num_tokens, std::nullopt, stable_prefix_token_count
        );
    }
    if (!_cfg.lm_cfg.speculative_decoding_cfg.has_value()) {
        throw std::runtime_error(
            "Draft VLM is configured but target model lacks speculative decoding config"
        );
    }
    return _language_model_ptr->run_model_speculative_decoding(
        *_draft_vlm_ptr->_language_model_ptr, input_token_ids,
        max_num_tokens, timer_ttft, performance_result, stable_prefix_token_count
    );
}


std::vector<uint32_t> VisionLanguageModel::run_model(
    std::span<const uint32_t> input_token_ids,
    std::optional<uint16_t> override_max_num_tokens,
    std::optional<std::set<uint32_t>> override_stop_token_ids
) {
    // Given a list of input token ids, return a list of generated token ids. The text streamer is
    // disabled for this mode.
    _text_streamer.set_tool_call_enabled(false);
    _text_streamer.disable();

    auto original_stop_token_ids = _language_model_ptr->set_stop_token_ids(override_stop_token_ids);
    try {
        _language_model_ptr->create_input_buffers(input_token_ids);
        auto output_token_ids = _run_language_model(input_token_ids, override_max_num_tokens);
        _language_model_ptr->set_stop_token_ids(original_stop_token_ids);
        _text_streamer.enable();
        return output_token_ids.value_or(std::vector<uint32_t>());
    } catch (...) {
        _language_model_ptr->set_stop_token_ids(original_stop_token_ids);
        _text_streamer.enable();
        throw;
    }
}


std::vector<Eigen::bfloat16> VisionLanguageModel::run_model_for_logits(
    std::span<const uint32_t> input_token_ids
) {
    // Given a list of input token ids, return a list of computed logits for each input token id.
    // The text streamer is disabled for this mode.
    _text_streamer.disable();
    std::vector<Eigen::bfloat16> logits;
    try {
        for (size_t i = 0; i < input_token_ids.size(); ++i) {
            _language_model_ptr->run_model_once(1, i, 0, input_token_ids[i], &logits);
        }
        _text_streamer.enable();
        return logits;
    } catch (...) {
        _text_streamer.enable();
        throw;
    }
}


LogLikelihoodResult VisionLanguageModel::run_model_for_loglikelihood(
    std::span<const uint32_t> input_token_ids,
    size_t continuation_start,
    std::span<const uint32_t> continuation_token_ids,
    bool use_group_prefill
) {
    // Score only the continuation tokens needed by lm-eval.
    _text_streamer.disable();
    try {
        auto result = _language_model_ptr->run_model_for_loglikelihood(
            input_token_ids, continuation_start, continuation_token_ids, use_group_prefill
        );
        _text_streamer.enable();
        return result;
    } catch (...) {
        _text_streamer.enable();
        throw;
    }
}


GenerationPerformanceResult VisionLanguageModel::run_model_for_ttnt(
    std::span<const uint32_t> input_token_ids,
    std::optional<uint16_t> override_max_num_tokens,
    std::optional<std::set<uint32_t>> override_stop_token_ids
) {
    // Given a list of input token ids, return a list of time in seconds for each generated token.
    // The text streamer is disabled for this mode.
    _text_streamer.disable();

    _language_model_ptr->create_input_buffers(input_token_ids);
    GenerationPerformanceResult result;

    if (_draft_vlm_ptr != nullptr) {
        auto original_stop_token_ids = _language_model_ptr->set_stop_token_ids(
            override_stop_token_ids
        );
        try {
            auto output_token_ids = _run_language_model(
                input_token_ids, override_max_num_tokens, std::nullopt, &result
            );
            if (!output_token_ids.has_value()) {
                throw std::runtime_error(
                    "Speculative performance request leaves insufficient token capacity "
                    "for one verification round; increase --max_new_tokens or reduce "
                    "the input length"
                );
            }
            _language_model_ptr->set_stop_token_ids(original_stop_token_ids);
            _language_model_ptr->clear_cached_token_ids();
            _draft_vlm_ptr->_language_model_ptr->clear_cached_token_ids();
            _text_streamer.enable();
            return result;
        } catch (...) {
            _language_model_ptr->set_stop_token_ids(original_stop_token_ids);
            _text_streamer.enable();
            throw;
        }
    }

    std::vector<double> ttnt;

    ChronoTimer timer(true);

    // Generate the first token.
    auto prefill_result = _language_model_ptr->run_model(
        input_token_ids, std::nullopt, input_token_ids.size(), override_stop_token_ids
    );
    ttnt.emplace_back(timer.stop(true));
    if (!prefill_result.has_value()) {
        _language_model_ptr->clear_cached_token_ids();
        _text_streamer.enable();
        throw std::runtime_error("Performance request was interrupted during prefill");
    }
    auto next_token_id = _language_model_ptr->get_cached_first_generated_token();

    if (prefill_result->empty() && !override_stop_token_ids.value_or(
            _language_model_ptr->get_stop_token_ids()).contains(next_token_id)) {
        // Override the max_num_tokens and stop_token_ids.
        auto original_max_num_tokens = _language_model_ptr->set_max_num_tokens(
            override_max_num_tokens
        );
        auto original_stop_token_ids = _language_model_ptr->set_stop_token_ids(
            override_stop_token_ids
        );

        // Generate the new tokens until the stop token.
        for (
            size_t i = input_token_ids.size(); i < _language_model_ptr->get_max_num_tokens(); ++i
        ) {
            next_token_id = _language_model_ptr->run_model_once(
                1, i, input_token_ids.size(), next_token_id
            );
            ttnt.emplace_back(timer.stop(true));
            _logger->info("next_token_id: {}", next_token_id);
            if (_language_model_ptr->get_stop_token_ids().contains(next_token_id))
                break;
        }

        // Restore the max_num_tokens and stop_token_ids.
        _language_model_ptr->set_max_num_tokens(original_max_num_tokens);
        _language_model_ptr->set_stop_token_ids(original_stop_token_ids);
    }

    // Clear the token id cache to have correct measurement.
    _language_model_ptr->clear_cached_token_ids();

    _text_streamer.enable();
    result.token_durations = std::move(ttnt);
    result.generated_tokens = result.token_durations.size();
    return result;
}


void VisionLanguageModel::stop_model() {
    _language_model_ptr->stop_model();
}


}
}
