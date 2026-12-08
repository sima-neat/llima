#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "eigen_types.hpp"
#include "utils.hpp"
#include "vlm_helper.hpp"

namespace simaai {
namespace llima {


uint32_t find_and_replace_all(
    std::string& text, const std::string& search, const std::string& replace
) {
    uint32_t num_replaced = 0;
    size_t pos = 0;
    while ((pos = text.find(search, pos)) != std::string::npos) {
        text.replace(pos, search.size(), replace);
        pos += replace.size();
        ++num_replaced;
    }
    return num_replaced;
}


uint32_t expand_image_placeholders(
    std::string& text, const std::string& placeholder, const std::vector<uint32_t>& token_counts
) {
    uint32_t num_found = 0;
    size_t pos = 0;
    while ((pos = text.find(placeholder, pos)) != std::string::npos) {
        if (num_found < token_counts.size()) {
            std::string replace;
            replace.reserve(placeholder.size() * token_counts[num_found]);
            for (uint32_t i = 0; i < token_counts[num_found]; ++i)
                replace += placeholder;
            text.replace(pos, placeholder.size(), replace);
            pos += replace.size();
        } else {
            pos += placeholder.size();
        }
        ++num_found;
    }
    return num_found;
}


namespace {
// The legacy VlmHelper constructor gets the devkit folder itself, while the
// provider API names files from the model root ("devkit/tokenizer.json").
// Drop that prefix and read from the given folder, whatever it is called.
class DevkitDirProvider final : public FileProvider {
    public:
        explicit DevkitDirProvider(std::filesystem::path devkit_dir)
            : _disk(std::move(devkit_dir)) {}
        std::filesystem::path get_path(std::string_view name) override {
            return _disk.get_path(_strip(name));
        }
        std::unique_ptr<std::istream> open_stream(std::string_view name) override {
            return _disk.open_stream(_strip(name));
        }
    private:
        static std::string_view _strip(std::string_view name) {
            constexpr std::string_view prefix = "devkit/";
            return name.substr(0, prefix.size()) == prefix ? name.substr(prefix.size()) : name;
        }
        DiskFileProvider _disk;
};


// Threads that help preprocess_images, started on first use and kept until exit, so that a chat
// does not start and stop threads.
class HelperThreads {
    public:
        explicit HelperThreads(size_t num_threads) {
            for (size_t i = 0; i < num_threads; ++i)
                _threads.emplace_back([this] { _serve(); });
        }
        ~HelperThreads() {
            {
                std::lock_guard<std::mutex> lock(_mutex);
                _stop = true;
            }
            _wake.notify_all();
            for (auto& thread: _threads)
                thread.join();
        }

        // Runs task on the calling thread and on up to num_helpers threads; returns when every
        // run has returned. task must not throw. One caller at a time.
        void run(const std::function<void()>& task, size_t num_helpers) {
            std::lock_guard<std::mutex> run_lock(_run_mutex);
            std::unique_lock<std::mutex> lock(_mutex);
            _task = &task;
            _to_start = std::min(num_helpers, _threads.size());
            _running = _to_start;
            ++_generation;
            lock.unlock();
            _wake.notify_all();
            task();
            lock.lock();
            _done.wait(lock, [this] { return _running == 0; });
            _task = nullptr;
        }

    private:
        void _serve() {
            uint64_t generation = 0;
            std::unique_lock<std::mutex> lock(_mutex);
            while (true) {
                _wake.wait(lock, [&] {
                    return _stop || (_generation != generation && _to_start > 0);
                });
                if (_stop)
                    return;
                generation = _generation;
                --_to_start;
                const auto* task = _task;
                lock.unlock();
                (*task)();
                lock.lock();
                if (--_running == 0)
                    _done.notify_all();
            }
        }

        std::vector<std::thread> _threads;
        std::mutex _run_mutex;
        std::mutex _mutex;
        std::condition_variable _wake;
        std::condition_variable _done;
        const std::function<void()>* _task = nullptr;
        uint64_t _generation = 0;
        size_t _to_start = 0;
        size_t _running = 0;
        bool _stop = false;
};

HelperThreads& helper_threads() {
    static HelperThreads threads(std::max(1u, std::thread::hardware_concurrency()) - 1);
    return threads;
}
}  // namespace


// The provider only lives for the delegated constructor: VlmHelper reads all
// its files while it is built and keeps no reference to the provider.
VlmHelper::VlmHelper(
    const VlmConfig& vlm_cfg,
    const std::filesystem::path& devkit_dir,
    std::optional<std::string> system_prompt,
    std::optional<std::string> chat_template,
    bool enable_thinking,
    std::string reasoning_effort
) : VlmHelper(
        vlm_cfg, *std::make_unique<DevkitDirProvider>(devkit_dir), std::move(system_prompt),
        std::move(chat_template), enable_thinking, std::move(reasoning_effort)
    ) {}


VlmHelper::VlmHelper(
    const VlmConfig& vlm_cfg,
    FileProvider& files,
    std::optional<std::string> system_prompt,
    std::optional<std::string> chat_template,
    bool enable_thinking,
    std::string reasoning_effort
) : _vlm_cfg(vlm_cfg), _enable_thinking(enable_thinking),
    _reasoning_effort(std::move(reasoning_effort)) {
    if (system_prompt.has_value())
        _system_prompt = system_prompt;
    else
        _system_prompt = _vlm_cfg.pipeline_cfg.system_prompt;

    // Spec drafts ship no tokenization files and reuse the target's tokenizer;
    // skip init entirely (the draft's vlm_helper is never used for preprocess).
    const bool is_spec_decode_draft = _vlm_cfg.lm_cfg.is_spec_decode()
        && _vlm_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
    if (is_spec_decode_draft) {
        return;
    }

    if (_vlm_cfg.gguf_file_name.empty()) {
        _tokenizer_ptr = Tokenizer::from_hf_json(*files.open_stream("devkit/tokenizer.json"));
        // Huggingface format.
        auto tokenizer_config_json = nlohmann::json::parse(
            *files.open_stream("devkit/tokenizer_config.json")
        );
        _init_chat_template(files, tokenizer_config_json, chat_template);
        _init_stop_token_ids(files, &tokenizer_config_json);
        if (_vlm_cfg.is_multimodal()) {
            _init_image_token_id(tokenizer_config_json);
            _init_pad_token_id(tokenizer_config_json);
            _init_image_processor(files);
        }
    } else {
        // GGUf format.
        assert(!_vlm_cfg.is_multimodal());
        const std::string gguf_name = "devkit/" + _vlm_cfg.gguf_file_name;
        _tokenizer_ptr = Tokenizer::from_gguf(files.get_path(gguf_name));
        // The tokenizer loads only the vocabulary (vocab_only: no tensors, no
        // mmap) and keeps no hold on the file. For a model compiled from GGUF
        // this file is the whole source model (GBs), so let a pulling provider
        // (PCIe) delete it now instead of keeping it for the whole run. The
        // disk provider keeps it (release() does nothing there).
        files.release(gguf_name);
        auto chat_template_str = _tokenizer_ptr->get_chat_template();
        _bos_token = _tokenizer_ptr->get_bos_token();
        auto eos_token = _tokenizer_ptr->get_eos_token();
        _chat_template_ptr = std::make_unique<minja::chat_template>(
            chat_template_str, _bos_token, eos_token
        );
        _init_stop_token_ids(files);
    }
}


void VlmHelper::set_system_prompt(const std::optional<std::string>& system_prompt) {
    _system_prompt = std::move(system_prompt);
}


std::vector<std::vector<Eigen::bfloat16>> preprocess_images(
    ImageProcessor& processor,
    std::span<const ImageSource> images,
    std::vector<size_t>& resolution_indices,
    size_t max_threads
) {
    std::vector<std::vector<Eigen::bfloat16>> tensors(images.size());
    resolution_indices.assign(images.size(), 0);
    if (max_threads == 0)
        max_threads = std::max(1u, std::thread::hardware_concurrency());
    // The debug dump names its files by counting them.
    if (ImageProcessor::saves_preprocessed_images())
        max_threads = 1;
    std::atomic<size_t> next_image{0};
    std::vector<std::exception_ptr> errors(images.size());
    const std::function<void()> work = [&]() {
        for (size_t i = next_image++; i < images.size(); i = next_image++) {
            try {
                tensors[i] = std::visit(
                    [&](const auto& image) { return processor.preprocess(image, resolution_indices[i]); },
                    images[i]
                );
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    };
    const size_t num_helpers = std::min(max_threads, images.size()) - (images.empty() ? 0 : 1);
    if (num_helpers == 0) {
        work();
    } else {
        // Start the Eigen thread pool (patchify) first, so that no threads are started while the
        // helpers run: qemu-user, which runs the runtime tests on the host, crashes on that.
        (void)get_eigen_device();
        helper_threads().run(work, num_helpers);
    }
    for (const auto& error: errors) {
        if (error)
            std::rethrow_exception(error);
    }
    return tensors;
}


PreprocessedChat VlmHelper::preprocess(
    const Chat& chat, const CachedImageResolution& cached_resolution
) {
    // Apply chat template.
    minja::chat_template_inputs inputs;
    inputs.messages = chat.get_messages();
    inputs.tools = chat.get_tools();
    inputs.extra_context["enable_thinking"] = chat.get_enable_thinking();
    // gpt-oss (harmony) renders this into the system block as "Reasoning: <effort>".
    // Leave it unset when empty so the template keeps its own default.
    if (!chat.get_reasoning_effort().empty())
        inputs.extra_context["reasoning_effort"] = chat.get_reasoning_effort();
    auto formatted_prompt = _chat_template_ptr->apply(inputs);

    // Construct the actual prompt with full image tokens. Manually process the prompt because there
    // is no known automatic way.
    std::vector<std::vector<Eigen::bfloat16>> image_tensors;
    std::vector<size_t> image_resolution_indices;
    std::vector<std::filesystem::path> image_files;
    if (_vlm_cfg.support_image() && _vlm_cfg.has_multiple_resolutions()) {
        // Each image keeps its compiled resolution, so its token count is only known after it is
        // preprocessed. Multiple resolutions are only compiled for Cosmos3-Edge.
        if (_vlm_cfg.model_type != "vlm-cosmos3_edge") {
            throw std::runtime_error(fmt::format(
                "Multiple vision resolutions are not supported for {}", _vlm_cfg.model_type
            ));
        }
        image_tensors = _preprocess_images(
            chat, image_resolution_indices, image_files, cached_resolution
        );
        std::vector<uint32_t> token_counts;
        for (const auto resolution_idx: image_resolution_indices)
            token_counts.push_back(static_cast<uint32_t>(merged_token_count(
                _vlm_cfg.mm_tokens_per_image(resolution_idx), _image_token_merge
            )));
        const auto num_placeholders = expand_image_placeholders(
            formatted_prompt, "<|image_pad|>", token_counts
        );
        if (num_placeholders != image_tensors.size())
            throw std::invalid_argument("Chat template image placeholders do not match image inputs");
    } else if (_vlm_cfg.support_image()) {
        if (_image_token_merge > 0.0)
            throw std::runtime_error("Image token merging needs a multi-resolution Cosmos3-Edge model");
        uint32_t num_images;
        if (_vlm_cfg.model_type == "vlm-llava") {
            std::string search = "<image>";
            std::string replace = "";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i) {
                replace += "<image>";
            }
            num_images = find_and_replace_all(formatted_prompt, search, replace);
        } else if (_vlm_cfg.model_type == "vlm-gemma3") {
            std::string search = "<start_of_image>";
            std::string replace = "\n\n<start_of_image>";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i) {
                replace += "<image_soft_token>";
            }
            replace += "<end_of_image>\n\n";
            num_images = find_and_replace_all(formatted_prompt, search, replace);
        } else if (_vlm_cfg.model_type.starts_with("vlm-lfm2")) {
            std::string search = "<image>";
            std::string replace = "<|image_start|>";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i) {
                replace += "<image>";
            }
            replace += "<|image_end|>";
            num_images = find_and_replace_all(formatted_prompt, search, replace);
        } else if (
            _vlm_cfg.model_type.starts_with("vlm-qwen")
            || _vlm_cfg.model_type == "vlm-cosmos3_edge"
        ) {
            std::string search = "<|image_pad|>";
            std::string replace = "";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i) {
                // Use <|image_pad|> instead of <|placeholder|> so that the language model can find
                // the image_token locations.
                replace += "<|image_pad|>";
            }
            num_images = find_and_replace_all(formatted_prompt, search, replace);
        } else if (_vlm_cfg.model_type == "vlm-smolvlm") {
            std::string replace = "<fake_token_around_image><global-img>";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i)
                replace += "<image>";
            replace += "<fake_token_around_image>";
            num_images = find_and_replace_all(formatted_prompt, "<image>", replace);
        } else if (_vlm_cfg.model_type == "vlm-gemma4") {
            std::string search = "<|image|>";
            std::string replace = "";
            for (uint32_t i = 0; i < _vlm_cfg.mm_cfg.value().mm_tokens_per_image; ++i) {
                replace += "<|image|>";
            }
            num_images = find_and_replace_all(formatted_prompt, search, replace);
        } else {
            throw std::runtime_error(
                fmt::format("Image support for {} is not implemented", _vlm_cfg.model_type)
            );
        }

        // Preprocess images.
        assert(chat.get_images().empty() || chat.get_images().size() == num_images);
        image_tensors = _preprocess_images(
            chat, image_resolution_indices, image_files, cached_resolution
        );
        if (image_tensors.size() != num_images)
            throw std::invalid_argument("Chat template image placeholders do not match image inputs");
    }

    // Encode the formatted prompt to token ids.
    auto add_special_tokens = !formatted_prompt.starts_with(_bos_token);
    auto input_token_ids = _tokenizer_ptr->encode(formatted_prompt, add_special_tokens);

    uint16_t stable_prefix_token_count = 0;
    const auto& messages = chat.get_messages();
    const auto& layer_types = _vlm_cfg.lm_cfg.layer_types;
    const auto& group_offsets = _vlm_cfg.pipeline_cfg.input_token_group_offsets;
    const bool uses_state_checkpoints = group_offsets.has_value() && !group_offsets->empty()
        && std::any_of(
            layer_types.begin(), layer_types.end(),
            [](const auto& type) { return type == "conv" || type == "linear_attention"; }
        );
    if (
        uses_state_checkpoints
        && !messages.empty()
        && (messages.front().value("role", "") == "system" || !inputs.tools.empty())
    ) {
        const auto first_user = std::find_if(
            messages.begin(), messages.end(),
            [](const auto& message) { return message.value("role", "") == "user"; }
        );
        if (first_user != messages.end()) {
            auto stable_inputs = inputs;
            stable_inputs.messages = nlohmann::ordered_json::array();
            if (messages.front().value("role", "") == "system")
                stable_inputs.messages.push_back(messages.front());
            stable_inputs.messages.push_back(*first_user);
            stable_inputs.messages.back()["content"] = "__llima_stable_prefix_end__";
            auto stable_prompt = _chat_template_ptr->apply(stable_inputs);
            auto stable_token_ids = _tokenizer_ptr->encode(
                stable_prompt, !stable_prompt.starts_with(_bos_token)
            );
            const auto mismatch = std::mismatch(
                stable_token_ids.begin(), stable_token_ids.end(),
                input_token_ids.begin(), input_token_ids.end()
            );
            stable_prefix_token_count = static_cast<uint16_t>(
                std::distance(stable_token_ids.begin(), mismatch.first)
            );
        }
    }
    return {
        std::move(formatted_prompt),
        std::move(input_token_ids),
        stable_prefix_token_count,
        std::move(image_tensors),
        std::move(image_resolution_indices),
        std::move(image_files)
    };
}


std::vector<std::vector<Eigen::bfloat16>> VlmHelper::_preprocess_images(
    const Chat& chat,
    std::vector<size_t>& resolution_indices,
    std::vector<std::filesystem::path>& image_files,
    const CachedImageResolution& cached_resolution
) {
    std::vector<ImageSource> images;
    image_files.clear();
    auto add_image = [&](ImageSource image) {
        const auto* file = std::get_if<std::filesystem::path>(&image);
        image_files.push_back(file ? *file : std::filesystem::path{});
        images.push_back(std::move(image));
    };
    if (chat.get_images().empty()) {
        // Images are embedded in the messages.
        for (const auto& message: chat.get_messages()) {
            const auto& content = message.at("content");
            // OpenAI-compatible history may mix plain-string text messages with array content.
            if (!content.is_array()) {
                continue;
            }
            for (const auto& item: content) {
                if (item.at("type") != "image")
                    continue;
                std::string_view image_str = item.at("image").get_ref<const std::string&>();
                if (image_str.starts_with("data:")) {
                    const auto comma = image_str.find(',');
                    const auto header = image_str.substr(0, comma);
                    if (comma == std::string_view::npos
                        || (header != "data:image/jpeg;base64"
                            && header != "data:image/png;base64"))
                        throw std::invalid_argument("Expected a base64 PNG or JPEG image");
                    add_image(base64_decode(image_str.substr(comma + 1)));
                } else {
                    // Assume regular file.
                    assert(std::filesystem::is_regular_file(image_str));
                    add_image(std::filesystem::path(image_str));
                }
            }
        }
    } else {
        for (const auto& image_file_name: chat.get_images()) {
            add_image(image_file_name);
        }
    }

    // Preprocess the images whose embeddings are not cached.
    resolution_indices.assign(images.size(), 0);
    std::vector<size_t> uncached;
    std::vector<ImageSource> uncached_images;
    for (size_t i = 0; i < images.size(); ++i) {
        std::optional<size_t> resolution_idx;
        if (cached_resolution && !image_files[i].empty())
            resolution_idx = cached_resolution(image_files[i]);
        if (resolution_idx.has_value()) {
            resolution_indices[i] = resolution_idx.value();
        } else {
            uncached.push_back(i);
            uncached_images.push_back(std::move(images[i]));
        }
    }
    std::vector<size_t> uncached_resolution_indices;
    auto tensors = preprocess_images(uncached_images, uncached_resolution_indices);
    std::vector<std::vector<Eigen::bfloat16>> image_tensors(images.size());
    for (size_t k = 0; k < uncached.size(); ++k) {
        image_tensors[uncached[k]] = std::move(tensors[k]);
        resolution_indices[uncached[k]] = uncached_resolution_indices[k];
    }
    return image_tensors;
}


void VlmHelper::_init_chat_template(
    FileProvider& files,
    const nlohmann::json& tokenizer_config_json,
    std::optional<std::string> override_chat_template
) {
    // Determine the chat template. The devkit/chat_template.{jinja,json} files
    // are OPTIONAL (most models carry the template in tokenizer_config.json),
    // so probe with exists() — get_path() would treat their absence as a fatal
    // error. exists() also avoids pulling them over PCIe unless they are used.
    std::string chat_template_str;
    if (override_chat_template.has_value()) {
        // Use custom chat template if specified by user.
        chat_template_str = override_chat_template.value();
    } else if (_vlm_cfg.pipeline_cfg.chat_template.has_value()) {
        // Use custom chat template if specified by user.
        chat_template_str = _vlm_cfg.pipeline_cfg.chat_template.value();
    } else if (files.exists("devkit/chat_template.jinja")) {
        // Try the chat_template.jinja.
        auto stream = files.open_stream("devkit/chat_template.jinja");
        chat_template_str.assign(
            std::istreambuf_iterator<char>(*stream), std::istreambuf_iterator<char>()
        );
    } else if (files.exists("devkit/chat_template.json")) {
        // Try the chat_template.json.
        auto chat_template_json = nlohmann::json::parse(
            *files.open_stream("devkit/chat_template.json")
        );
        chat_template_str = chat_template_json.at("chat_template");
    } else if (
        tokenizer_config_json.contains("chat_template")
        && !tokenizer_config_json.at("chat_template").is_null()
    ) {
        // Last location to find is tokenizer_config.json.
        chat_template_str = tokenizer_config_json.at("chat_template");
    } else {
        throw std::runtime_error(
            fmt::format(
                "Model '{}' is missing a chat template. This runtime requires one of: "
                "--chat_template, --chat_template_file, devkit/chat_template.jinja, "
                "devkit/chat_template.json, or tokenizer_config.json['chat_template']. "
                "Use an instruct/chat model or provide a template.",
                _vlm_cfg.model_name
            )
        );
    }

    auto bos_token_json = tokenizer_config_json.at("bos_token");
    auto eos_token_json = tokenizer_config_json.at("eos_token");
    std::string eos_token;
    if (bos_token_json.is_null())
        _bos_token = "";
    else if (bos_token_json.is_string())
        _bos_token = bos_token_json.get<std::string>();
    else if (bos_token_json.contains("content"))
        _bos_token = bos_token_json["content"].get<std::string>();
    else
        throw std::runtime_error("Failed to find bos token");
    if (eos_token_json.is_null())
        eos_token = "";
    else if (eos_token_json.is_string())
        eos_token = eos_token_json.get<std::string>();
    else if (eos_token_json.contains("content"))
        eos_token = eos_token_json["content"].get<std::string>();
    else
        throw std::runtime_error("Failed to find eos token");
    _chat_template_ptr = std::make_unique<minja::chat_template>(
        chat_template_str, _bos_token, eos_token
    );
}


void VlmHelper::_init_stop_token_ids(
    FileProvider& files,
    const nlohmann::json* tokenizer_config_json
) {
    // Draft models use the target's tokenization scheme; stop tokens come from
    // the target model, not the draft.
    if (_vlm_cfg.lm_cfg.speculative_decoding_cfg.has_value()
        && _vlm_cfg.lm_cfg.speculative_decoding_cfg.value().is_draft) {
        return;
    }

    // generation_config.json is OPTIONAL — fall back to tokenizer_config when
    // absent, so probe with exists() rather than get_path() (which throws on a
    // missing file) and skip the pull entirely when it is not present.
    if (files.exists("devkit/generation_config.json")) {
        auto json = nlohmann::json::parse(*files.open_stream("devkit/generation_config.json"));
        auto eos_token_id = json.at("eos_token_id");
        if (eos_token_id.is_number_integer() || eos_token_id.is_number_unsigned()) {
            _stop_token_ids.emplace(eos_token_id.get<uint32_t>());
        } else {
            eos_token_id.get_to(_stop_token_ids);
        }
    } else if (tokenizer_config_json != nullptr) {
        auto eos_token_json = tokenizer_config_json->at("eos_token");
        std::string eos_token;
        if (eos_token_json.is_string()) {
            eos_token = eos_token_json.get<std::string>();
        } else if (eos_token_json.contains("content")) {
            eos_token = eos_token_json["content"].get<std::string>();
        } else {
            throw std::runtime_error("Failed to determine the eos token from tokenizer_config.json");
        }
        _stop_token_ids.emplace(_tokenizer_ptr->token_to_id(eos_token));
    } else if (!_vlm_cfg.gguf_file_name.empty()) {
        auto eos_token_id = _tokenizer_ptr->get_eos_token_id();
        _stop_token_ids.emplace(eos_token_id);
    } else {
        throw std::runtime_error("Failed to determine the stop token ids");
    }

    if (_vlm_cfg.model_type == "vlm-qwen3_5" && tokenizer_config_json != nullptr) {
        _stop_token_ids.emplace(_tokenizer_ptr->token_to_id(
            tokenizer_config_json->at("eos_token").get<std::string>()
        ));
    }
}


void VlmHelper::_init_image_token_id(const nlohmann::json& tokenizer_config_json) {
    std::string image_token;
    if (tokenizer_config_json.contains("image_token")) {
        image_token = tokenizer_config_json["image_token"];
    } else if (
        _vlm_cfg.model_type.find("qwen") != std::string::npos
        || _vlm_cfg.model_type == "vlm-cosmos3_edge"
    ) {
        // Qwen (and Cosmos3-Edge, which uses its processor) default to <|image_pad|>.
        image_token = "<|image_pad|>";
    } else {
        throw std::runtime_error("Failed to find image token");
    }
    _image_token_id = _tokenizer_ptr->token_to_id(image_token);
}


void VlmHelper::_init_pad_token_id(const nlohmann::json& tokenizer_config_json) {
    if (!tokenizer_config_json.contains("pad_token") || tokenizer_config_json["pad_token"].is_null())
        return;
    _pad_token_id = _tokenizer_ptr->token_to_id(tokenizer_config_json["pad_token"].get<std::string>());
}



void VlmHelper::_init_image_processor(FileProvider& files) {
    // preprocessor_config.json is OPTIONAL — models without it use
    // processor_config.json instead. Probe with exists() (get_path() would
    // throw on the missing file) so the choice does not pull the wrong file.
    const bool use_preprocessor = files.exists("devkit/preprocessor_config.json");
    auto json_root = nlohmann::json::parse(*files.open_stream(
        use_preprocessor ? "devkit/preprocessor_config.json" : "devkit/processor_config.json"
    ));
    const auto& json = json_root.contains("image_processor") ? json_root["image_processor"] : json_root;

    bool do_pad_to_square;
    if (json.contains("do_pad") && json["do_pad"].is_boolean()) {
        do_pad_to_square = json["do_pad"];
    } else if (
        _vlm_cfg.model_type.starts_with("vlm-lfm2")
        || _vlm_cfg.model_type.starts_with("vlm-qwen")
    ) {
        do_pad_to_square = true;
    } else {
        do_pad_to_square = false;
    }

    bool do_center_crop;
    if (json.contains("do_center_crop") && json["do_center_crop"].is_boolean()) {
        do_center_crop = json["do_center_crop"];
    } else {
        do_center_crop = false;
    }

    // If resample is not set in the config file, then use INTER_CUBIC by default.
    int resample = json.value("resample", 3);
    cv::InterpolationFlags interpolation;
    switch (resample) {
        case 1:
            interpolation = cv::INTER_LANCZOS4;
            break;
        case 2:
            interpolation = cv::INTER_LINEAR;
            break;
        case 3:
            interpolation = cv::INTER_CUBIC;
            break;
        default:
            throw std::runtime_error(fmt::format("Unsupported resample type: {}", resample));
    }

    double rescale_factor = json.value("rescale_factor", 1.0 / 255.0);
    std::vector<double> image_mean = json["image_mean"];
    std::vector<double> image_std = json["image_std"];

    _image_processor_ptr = std::make_unique<ImageProcessor>(
        _vlm_cfg,
        do_pad_to_square,
        do_center_crop,
        interpolation,
        rescale_factor,
        std::move(image_mean),
        std::move(image_std)
    );
}


}
}
