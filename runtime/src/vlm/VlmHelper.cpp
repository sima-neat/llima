#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "AudioDecode.hpp"
#include "Utils.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{


    uint32_t find_and_replace_all(std::string& text, const std::string& search, const std::string& replace)
    {
        uint32_t num_replaced = 0;
        size_t pos            = 0;
        while ((pos = text.find(search, pos)) != std::string::npos)
        {
            text.replace(pos, search.size(), replace);
            pos += replace.size();
            ++num_replaced;
        }
        return num_replaced;
    }


    namespace
    {
        // Adapts paths such as devkit/tokenizer.json to a supplied devkit folder.
        // Removes the devkit/ prefix before reading through DiskFileProvider.
        class DevkitDirProvider final : public FileProvider
        {
        public:

            explicit DevkitDirProvider(std::filesystem::path devkit_dir) : disk_(std::move(devkit_dir)) {}
            std::filesystem::path get_path(std::string_view name) override { return disk_.get_path(strip(name)); }
            std::unique_ptr<std::istream> open_stream(std::string_view name) override
            {
                return disk_.open_stream(strip(name));
            }

        private:

            static std::string_view strip(std::string_view name)
            {
                constexpr std::string_view prefix = "devkit/";
                return name.substr(0, prefix.size()) == prefix ? name.substr(prefix.size()) : name;
            }
            DiskFileProvider disk_;
        };
    } // namespace


    // The provider only lives for the delegated constructor: VlmHelper reads all
    // its files while it is built and keeps no reference to the provider.
    VlmHelper::VlmHelper(const VlmConfig& vlm_cfg,
                         const std::filesystem::path& devkit_dir,
                         const std::optional<std::string>& system_prompt,
                         std::optional<std::string> chat_template,
                         bool enable_thinking,
                         std::string reasoning_effort) :
        VlmHelper(vlm_cfg,
                  *std::make_unique<DevkitDirProvider>(devkit_dir),
                  system_prompt,
                  std::move(chat_template),
                  enable_thinking,
                  std::move(reasoning_effort))
    {}


    VlmHelper::VlmHelper(const VlmConfig& vlm_cfg,
                         FileProvider& files,
                         const std::optional<std::string>& system_prompt,
                         std::optional<std::string> chat_template,
                         bool enable_thinking,
                         std::string reasoning_effort) :
        vlm_cfg_(vlm_cfg), enable_thinking_(enable_thinking), reasoning_effort_(std::move(reasoning_effort))
    {
        if (system_prompt.has_value()) { system_prompt_ = system_prompt; }
        else { system_prompt_ = vlm_cfg_.pipeline_cfg.system_prompt; }

        // Spec drafts ship no tokenization files and reuse the target's tokenizer;
        // skip init entirely (the draft's vlm_helper is never used for preprocess).
        if (vlm_cfg_.lm_cfg.is_speculative_draft()) { return; }

        if (vlm_cfg_.gguf_file_name.empty())
        {
            tokenizer_ptr_ = Tokenizer::from_hf_json(*files.open_stream("devkit/tokenizer.json"));
            // Huggingface format.
            auto tokenizer_config_json = nlohmann::json::parse(*files.open_stream("devkit/tokenizer_config.json"));
            init_chat_template(files, tokenizer_config_json, std::move(chat_template));
            init_stop_token_ids(files, &tokenizer_config_json);
            if (vlm_cfg_.is_multimodal())
            {
                init_image_token_id(tokenizer_config_json);
                init_pad_token_id(tokenizer_config_json);
                init_image_processor(files);
            }
            if (supports_audio())
            {
                if (vlm_cfg_.is_gemma4_unified_target())
                {
                    const auto& audio = vlm_cfg_.audio_cfg.value();
                    if (audio.sampling_rate != 16000 || !audio.samples_per_token || !audio.max_tokens)
                    {
                        throw std::invalid_argument("Invalid Unified PCM frame configuration");
                    }
                    audio_token_       = tokenizer_ptr_->id_to_token(audio.token_id);
                    audio_begin_token_ = tokenizer_ptr_->id_to_token(audio.begin_token_id);
                    audio_end_token_   = tokenizer_ptr_->id_to_token(audio.end_token_id);
                }
                else
                {
                    audio_token_         = tokenizer_config_json.at("audio_token").get<std::string>();
                    audio_begin_token_   = tokenizer_config_json.at("boa_token").get<std::string>();
                    audio_end_token_     = tokenizer_config_json.at("eoa_token").get<std::string>();
                    audio_processor_ptr_ = std::make_unique<Gemma4AudioPreprocessor>(*vlm_cfg_.audio_cfg, files);
                }
                audio_token_id_ = tokenizer_ptr_->token_to_id(audio_token_);
                init_pad_token_id(tokenizer_config_json);
            }
        }
        else
        {
            // GGUf format.
            assert(!vlm_cfg_.is_multimodal());
            const std::string gguf_name = "devkit/" + vlm_cfg_.gguf_file_name;
            tokenizer_ptr_              = Tokenizer::from_gguf(files.get_path(gguf_name));
            // The tokenizer loads only the vocabulary (vocab_only: no tensors, no
            // mmap) and keeps no hold on the file. For a model compiled from GGUF
            // this file is the whole source model (GBs), so let a pulling provider
            // (PCIe) delete it now instead of keeping it for the whole run. The
            // disk provider keeps it (release() does nothing there).
            files.release(gguf_name);
            auto chat_template_str = tokenizer_ptr_->get_chat_template();
            bos_token_             = tokenizer_ptr_->get_bos_token();
            auto eos_token         = tokenizer_ptr_->get_eos_token();
            chat_template_ptr_     = std::make_unique<minja::chat_template>(chat_template_str, bos_token_, eos_token);
            init_stop_token_ids(files);
        }
    }


    void VlmHelper::set_system_prompt(const std::optional<std::string>& system_prompt)
    {
        system_prompt_ = system_prompt;
    }


    PreprocessedImage VlmHelper::preprocess_image(const cv::Mat& image)
    {
        if (!image_processor_ptr_) { throw std::logic_error("Model does not support images"); }
        return image_processor_ptr_->preprocess_with_positions(image);
    }

    std::vector<MediaSpan> VlmHelper::collect_media_spans(std::span<const uint32_t> tokens,
                                                          std::span<const size_t> image_rows,
                                                          std::span<const AudioInput> audio) const
    {
        if (tokens.size() > vlm_cfg_.pipeline_cfg.max_num_tokens)
        {
            throw std::invalid_argument("Prompt exceeds the compiled context");
        }

        // Each placeholder run consumes the next attachment of its kind in prompt order.
        std::vector<MediaSpan> spans;
        size_t next_image = 0, next_audio = 0;
        for (size_t begin = 0; begin < tokens.size();)
        {
            const auto token = tokens[begin];
            if (token != image_token_id_ && token != audio_token_id_)
            {
                ++begin;
                continue;
            }

            const bool image = token == image_token_id_;
            size_t rows;
            if (image && next_image < image_rows.size()) { rows = image_rows[next_image++]; }
            else if (!image && next_audio < audio.size()) { rows = audio[next_audio++].num_tokens; }
            else { throw std::invalid_argument("Media placeholder has no matching attachment"); }

            size_t end = begin + 1;
            while (end < tokens.size() && tokens[end] == token) { ++end; }
            if (end - begin != rows) { throw std::invalid_argument("Media token count does not match the attachment"); }
            spans.push_back({ image ? MediaKind::Image : MediaKind::Audio, static_cast<uint16_t>(begin),
                              static_cast<uint16_t>(end) });
            begin = end;
        }
        if (next_image != image_rows.size() || next_audio != audio.size())
        {
            throw std::invalid_argument("Media attachment has no matching placeholder");
        }
        return spans;
    }

    PreprocessedChat VlmHelper::preprocess(const Chat& chat, std::span<const size_t> external_image_rows)
    {
        // Apply chat template.
        minja::chat_template_inputs inputs;
        inputs.messages                         = chat.get_messages();
        inputs.tools                            = chat.get_tools();
        inputs.extra_context["enable_thinking"] = chat.is_thinking_enabled();
        // gpt-oss (harmony) renders this into the system block as "Reasoning: <effort>".
        // Leave it unset when empty so the template keeps its own default.
        if (!chat.get_reasoning_effort().empty())
        {
            inputs.extra_context["reasoning_effort"] = chat.get_reasoning_effort();
        }
        auto formatted_prompt = chat_template_ptr_->apply(inputs);

        // Construct the actual prompt with full image tokens. Manually process the prompt because there
        // is no known automatic way.
        std::vector<PreprocessedImage> image_tensors;
        std::vector<size_t> local_image_rows;
        auto image_rows     = external_image_rows;
        const bool unified  = vlm_cfg_.is_gemma4_unified_target();
        uint32_t num_images = 0;
        if (vlm_cfg_.supports_image())
        {
            if (vlm_cfg_.model_type == "vlm-llava")
            {
                std::string search = "<image>";
                std::string replace;
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i) { replace += "<image>"; }
                num_images = find_and_replace_all(formatted_prompt, search, replace);
            }
            else if (vlm_cfg_.model_type == "vlm-gemma3")
            {
                std::string search  = "<start_of_image>";
                std::string replace = "\n\n<start_of_image>";
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<image_soft_token>";
                }
                replace += "<end_of_image>\n\n";
                num_images = find_and_replace_all(formatted_prompt, search, replace);
            }
            else if (vlm_cfg_.model_type.starts_with("vlm-lfm2"))
            {
                std::string search  = "<image>";
                std::string replace = "<|image_start|>";
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i) { replace += "<image>"; }
                replace += "<|image_end|>";
                num_images = find_and_replace_all(formatted_prompt, search, replace);
            }
            else if (vlm_cfg_.model_type.starts_with("vlm-qwen"))
            {
                std::string search = "<|image_pad|>";
                std::string replace;
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    // Use <|image_pad|> instead of <|placeholder|> so that the language model can find
                    // the image_token locations.
                    replace += "<|image_pad|>";
                }
                num_images = find_and_replace_all(formatted_prompt, search, replace);
            }
            else if (vlm_cfg_.model_type == "vlm-smolvlm")
            {
                std::string replace = "<fake_token_around_image><global-img>";
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i) { replace += "<image>"; }
                replace += "<fake_token_around_image>";
                num_images = find_and_replace_all(formatted_prompt, "<image>", replace);
            }
            else if (vlm_cfg_.model_type == "vlm-gemma4")
            {
                std::string search = "<|image|>";
                std::string replace;
                for (uint32_t i = 0; i < vlm_cfg_.mm_cfg.value().mm_tokens_per_image; ++i) { replace += "<|image|>"; }
                num_images = find_and_replace_all(formatted_prompt, search, replace);
            }
            else if (!unified)
            {
                throw std::runtime_error(fmt::format("Image support for {} is not implemented", vlm_cfg_.model_type));
            }

            // Preprocess images.
            if (external_image_rows.empty())
            {
                // Images are embedded in the messages.
                for (const auto& message : chat.get_messages())
                {
                    const auto& content = message.at("content");
                    // OpenAI-compatible history may mix plain-string text messages with array content.
                    if (!content.is_array()) { continue; }
                    for (const auto& item : content)
                    {
                        if (item.at("type") != "image") { continue; }
                        std::string_view image_str = item.at("image").get_ref<const std::string&>();
                        if (image_str.starts_with("data:"))
                        {
                            const auto comma  = image_str.find(',');
                            const auto header = image_str.substr(0, comma);
                            if (comma == std::string_view::npos
                                || (header != "data:image/jpeg;base64" && header != "data:image/png;base64"))
                            {
                                throw std::invalid_argument("Expected a base64 PNG or JPEG image");
                            }
                            auto image_bytes = decode_base64(image_str.substr(comma + 1));
                            image_tensors.emplace_back(image_processor_ptr_->preprocess_with_positions(image_bytes));
                        }
                        else
                        {
                            // Assume regular file.
                            image_tensors.emplace_back(image_processor_ptr_->preprocess_with_positions(image_str));
                        }
                    }
                }
            }
            const size_t supplied = external_image_rows.empty() ? image_tensors.size() : external_image_rows.size();
            if (unified)
            {
                if (external_image_rows.empty())
                {
                    for (const auto& image : image_tensors) { local_image_rows.push_back(image.positions.size() / 2); }
                    image_rows = local_image_rows;
                }
                // The number of tokens per image follows its aspect ratio after preprocessing.
                size_t cursor = 0;
                for (const auto rows : image_rows)
                {
                    const auto at = formatted_prompt.find("<|image|>", cursor);
                    if (at == std::string::npos || rows == 0 || rows > vlm_cfg_.vm_cfg->max_soft_tokens)
                    {
                        throw std::invalid_argument("Image patches do not match the prompt");
                    }
                    std::string expanded = "<|image>";
                    for (size_t row = 0; row < rows; ++row) { expanded += "<|image|>"; }
                    expanded += "<image|>";
                    formatted_prompt.replace(at, 9, expanded);
                    cursor = at + expanded.size();
                }
                if (formatted_prompt.find("<|image|>", cursor) != std::string::npos)
                {
                    throw std::invalid_argument("Image placeholder has no matching attachment");
                }
                num_images = supplied;
            }
            else if (supplied != num_images)
            {
                throw std::invalid_argument("Chat template image placeholders do not match image inputs");
            }
        }

        std::vector<AudioInput> audio_tensors;
        size_t audio_cursor = 0;
        for (const auto& message : chat.get_messages())
        {
            const auto& content = message.at("content");
            if (!content.is_array()) { continue; }
            for (const auto& item : content)
            {
                if (item.at("type") != "audio") { continue; }
                if (!vlm_cfg_.supports_audio())
                {
                    throw std::invalid_argument("This model has no compiled audio frontend");
                }
                const auto& source  = item.at("audio");
                const auto& config  = vlm_cfg_.audio_cfg.value();
                const size_t budget = unified ? static_cast<size_t>(config.max_tokens) * config.samples_per_token :
                                                audio_processor_ptr_->max_samples();
                ArrayXf samples;
                if (source.is_string())
                {
                    const auto path = source.get<std::string>();
                    if (!std::filesystem::is_regular_file(path))
                    {
                        throw std::invalid_argument("Audio file does not exist");
                    }
                    samples = load_audio(path, budget);
                }
                else if (source.is_object() && source.contains("data") && source["data"].is_string()
                         && source.contains("format") && (source["format"] == "wav" || source["format"] == "mp3"))
                {
                    const auto encoded = source["data"].get<std::string>();
                    if (encoded.empty() || encoded.size() % 4
                        || encoded.find_first_not_of(
                               "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
                               != std::string::npos)
                    {
                        throw std::invalid_argument("input_audio.data must contain valid base64 audio");
                    }
                    const auto bytes = decode_base64(encoded);
                    samples          = load_audio(std::span<const uint8_t>(bytes), budget);
                }
                else { throw std::invalid_argument("Audio input requires a path or base64 data with wav/mp3 format"); }
                AudioInput features;
                if (unified)
                {
                    // Unified projects fixed-size PCM frames. Only the last frame needs zero padding.
                    if (!samples.size() || !samples.isFinite().all())
                    {
                        throw std::invalid_argument("Audio is empty or nonfinite");
                    }
                    features.num_tokens = (samples.size() + config.samples_per_token - 1) / config.samples_per_token;
                    features.features.resize(static_cast<size_t>(features.num_tokens) * config.samples_per_token,
                                             Eigen::bfloat16 { 0.0f });
                    Eigen::Map<ArrayXbf>(features.features.data(), samples.size()) = samples.cast<Eigen::bfloat16>();
                }
                else { features = audio_processor_ptr_->preprocess(samples); }
                const auto at = formatted_prompt.find(audio_token_, audio_cursor);
                if (at == std::string::npos)
                {
                    throw std::invalid_argument("Audio attachment has no prompt placeholder");
                }
                std::string expanded = audio_begin_token_;
                for (uint32_t i = 0; i < features.num_tokens; ++i) { expanded += audio_token_; }
                expanded += audio_end_token_;
                formatted_prompt.replace(at, audio_token_.size(), expanded);
                audio_cursor = at + expanded.size();
                audio_tensors.push_back(std::move(features));
            }
        }
        if (vlm_cfg_.supports_audio() && formatted_prompt.find(audio_token_, audio_cursor) != std::string::npos)
        {
            throw std::invalid_argument("Audio placeholder has no matching attachment");
        }

        // Encode the formatted prompt to token ids.
        auto add_special_tokens = !formatted_prompt.starts_with(bos_token_);
        auto input_token_ids    = tokenizer_ptr_->encode(formatted_prompt, add_special_tokens);

        if (!audio_tensors.empty() && input_token_ids.size() >= vlm_cfg_.pipeline_cfg.max_num_tokens)
        {
            throw std::invalid_argument("Audio and text exceed the compiled context length");
        }

        std::vector<MediaSpan> media_spans;
        if (unified) { media_spans = collect_media_spans(input_token_ids, image_rows, audio_tensors); }

        uint16_t stable_prefix_token_count = 0;
        const auto& messages               = chat.get_messages();
        const auto& layer_types            = vlm_cfg_.lm_cfg.layer_types;
        const auto& group_offsets          = vlm_cfg_.pipeline_cfg.input_token_group_offsets;
        const bool uses_state_checkpoints =
            group_offsets.has_value() && !group_offsets->empty()
            && std::any_of(layer_types.begin(), layer_types.end(), [](const auto& type) {
                   return type == LayerType::Conv || type == LayerType::LinearAttention;
               });
        if (uses_state_checkpoints && !messages.empty()
            && (messages.front().value("role", "") == "system" || !inputs.tools.empty()))
        {
            const auto first_user = std::find_if(messages.begin(), messages.end(), [](const auto& message) {
                return message.value("role", "") == "user";
            });
            if (first_user != messages.end())
            {
                auto stable_inputs     = inputs;
                stable_inputs.messages = nlohmann::ordered_json::array();
                if (messages.front().value("role", "") == "system")
                {
                    stable_inputs.messages.push_back(messages.front());
                }
                stable_inputs.messages.push_back(*first_user);
                stable_inputs.messages.back()["content"] = "__llima_stable_prefix_end__";
                auto stable_prompt                       = chat_template_ptr_->apply(stable_inputs);
                auto stable_token_ids = tokenizer_ptr_->encode(stable_prompt, !stable_prompt.starts_with(bos_token_));
                const auto mismatch   = std::mismatch(stable_token_ids.begin(), stable_token_ids.end(),
                                                      input_token_ids.begin(), input_token_ids.end());
                stable_prefix_token_count =
                    static_cast<uint16_t>(std::distance(stable_token_ids.begin(), mismatch.first));
            }
        }
        return { std::move(formatted_prompt),
                 std::move(input_token_ids),
                 stable_prefix_token_count,
                 std::move(image_tensors),
                 num_images,
                 std::move(audio_tensors),
                 std::move(media_spans) };
    }


    void VlmHelper::init_chat_template(FileProvider& files,
                                       const nlohmann::json& tokenizer_config_json,
                                       std::optional<std::string> override_chat_template)
    {
        // Determine the chat template. The devkit/chat_template.{jinja,json} files
        // are OPTIONAL (most models carry the template in tokenizer_config.json),
        // so probe with exists() — GetPath() would treat their absence as a fatal
        // error. exists() also avoids pulling them over PCIe unless they are used.
        std::string chat_template_str;
        if (override_chat_template.has_value())
        {
            // Use custom chat template if specified by user.
            chat_template_str = override_chat_template.value();
        }
        else if (vlm_cfg_.pipeline_cfg.chat_template.has_value())
        {
            // Use custom chat template if specified by user.
            chat_template_str = vlm_cfg_.pipeline_cfg.chat_template.value();
        }
        else if (files.exists("devkit/chat_template.jinja"))
        {
            // Try the chat_template.jinja.
            auto stream = files.open_stream("devkit/chat_template.jinja");
            chat_template_str.assign(std::istreambuf_iterator<char>(*stream), std::istreambuf_iterator<char>());
        }
        else if (files.exists("devkit/chat_template.json"))
        {
            // Try the chat_template.json.
            auto chat_template_json = nlohmann::json::parse(*files.open_stream("devkit/chat_template.json"));
            chat_template_str       = chat_template_json.at("chat_template");
        }
        else if (tokenizer_config_json.contains("chat_template")
                 && !tokenizer_config_json.at("chat_template").is_null())
        {
            // Last location to find is tokenizer_config.json.
            chat_template_str = tokenizer_config_json.at("chat_template");
        }
        else
        {
            throw std::runtime_error(
                fmt::format("Model '{}' is missing a chat template. This runtime requires one of: "
                            "--chat_template, --chat_template_file, devkit/chat_template.jinja, "
                            "devkit/chat_template.json, or tokenizer_config.json['chat_template']. "
                            "Use an instruct/chat model or provide a template.",
                            vlm_cfg_.model_name));
        }

        auto bos_token_json = tokenizer_config_json.at("bos_token");
        auto eos_token_json = tokenizer_config_json.at("eos_token");
        std::string eos_token;
        if (bos_token_json.is_null()) { bos_token_ = ""; }
        else if (bos_token_json.is_string()) { bos_token_ = bos_token_json.get<std::string>(); }
        else if (bos_token_json.contains("content")) { bos_token_ = bos_token_json["content"].get<std::string>(); }
        else { throw std::runtime_error("Failed to find bos token"); }
        if (eos_token_json.is_null()) { eos_token = ""; }
        else if (eos_token_json.is_string()) { eos_token = eos_token_json.get<std::string>(); }
        else if (eos_token_json.contains("content")) { eos_token = eos_token_json["content"].get<std::string>(); }
        else { throw std::runtime_error("Failed to find eos token"); }
        chat_template_ptr_ = std::make_unique<minja::chat_template>(chat_template_str, bos_token_, eos_token);
    }


    void VlmHelper::init_stop_token_ids(FileProvider& files, const nlohmann::json* tokenizer_config_json)
    {
        // Draft models use the target's tokenization scheme; stop tokens come from
        // the target model, not the draft.
        if (vlm_cfg_.lm_cfg.is_speculative_draft()) { return; }

        // generation_config.json is OPTIONAL — fall back to tokenizer_config when
        // absent, so probe with exists() rather than GetPath() (which throws on a
        // missing file) and skip the pull entirely when it is not present.
        if (files.exists("devkit/generation_config.json"))
        {
            auto json         = nlohmann::json::parse(*files.open_stream("devkit/generation_config.json"));
            auto eos_token_id = json.at("eos_token_id");
            if (eos_token_id.is_number_integer() || eos_token_id.is_number_unsigned())
            {
                stop_token_ids_.emplace(eos_token_id.get<uint32_t>());
            }
            else { eos_token_id.get_to(stop_token_ids_); }
        }
        else if (tokenizer_config_json != nullptr)
        {
            auto eos_token_json = tokenizer_config_json->at("eos_token");
            std::string eos_token;
            if (eos_token_json.is_string()) { eos_token = eos_token_json.get<std::string>(); }
            else if (eos_token_json.contains("content")) { eos_token = eos_token_json["content"].get<std::string>(); }
            else { throw std::runtime_error("Failed to determine the eos token from tokenizer_config.json"); }
            stop_token_ids_.emplace(tokenizer_ptr_->token_to_id(eos_token));
        }
        else if (!vlm_cfg_.gguf_file_name.empty())
        {
            auto eos_token_id = tokenizer_ptr_->get_eos_token_id();
            stop_token_ids_.emplace(eos_token_id);
        }
        else { throw std::runtime_error("Failed to determine the stop token ids"); }

        if (vlm_cfg_.model_type == "vlm-qwen3_5" && tokenizer_config_json != nullptr)
        {
            stop_token_ids_.emplace(
                tokenizer_ptr_->token_to_id(tokenizer_config_json->at("eos_token").get<std::string>()));
        }
    }


    void VlmHelper::init_image_token_id(const nlohmann::json& tokenizer_config_json)
    {
        std::string image_token;
        if (tokenizer_config_json.contains("image_token")) { image_token = tokenizer_config_json["image_token"]; }
        else if (vlm_cfg_.model_type.find("qwen") != std::string::npos)
        {
            // Qwen sets default image token as <|image_pad|>.
            image_token = "<|image_pad|>";
        }
        else { throw std::runtime_error("Failed to find image token"); }
        image_token_id_ = tokenizer_ptr_->token_to_id(image_token);
    }


    void VlmHelper::init_pad_token_id(const nlohmann::json& tokenizer_config_json)
    {
        if (!tokenizer_config_json.contains("pad_token") || tokenizer_config_json["pad_token"].is_null()) { return; }
        pad_token_id_ = tokenizer_ptr_->token_to_id(tokenizer_config_json["pad_token"].get<std::string>());
    }


    void VlmHelper::init_image_processor(FileProvider& files)
    {
        // preprocessor_config.json is OPTIONAL — models without it use
        // processor_config.json instead. Probe with exists() (GetPath() would
        // throw on the missing file) so the choice does not pull the wrong file.
        const bool use_preprocessor = files.exists("devkit/preprocessor_config.json");
        auto json_root              = nlohmann::json::parse(
            *files.open_stream(use_preprocessor ? "devkit/preprocessor_config.json" : "devkit/processor_config.json"));
        const auto& json = json_root.contains("image_processor") ? json_root["image_processor"] : json_root;

        bool do_pad_to_square;
        if (json.contains("do_pad") && json["do_pad"].is_boolean()) { do_pad_to_square = json["do_pad"]; }
        else if (vlm_cfg_.model_type.starts_with("vlm-lfm2") || vlm_cfg_.model_type.starts_with("vlm-qwen"))
        {
            do_pad_to_square = true;
        }
        else { do_pad_to_square = false; }

        bool do_center_crop;
        if (json.contains("do_center_crop") && json["do_center_crop"].is_boolean())
        {
            do_center_crop = json["do_center_crop"];
        }
        else { do_center_crop = false; }

        // If resample is not set in the config file, then use INTER_CUBIC by default.
        int resample = json.value("resample", 3);
        cv::InterpolationFlags interpolation;
        switch (resample)
        {
            case 1: interpolation = cv::INTER_LANCZOS4; break;
            case 2: interpolation = cv::INTER_LINEAR; break;
            case 3: interpolation = cv::INTER_CUBIC; break;
            default: throw std::runtime_error(fmt::format("Unsupported resample type: {}", resample));
        }

        double rescale_factor          = json.value("rescale_factor", 1.0 / 255.0);
        std::vector<double> image_mean = json["image_mean"];
        std::vector<double> image_std  = json["image_std"];

        image_processor_ptr_ =
            std::make_unique<ImageProcessor>(vlm_cfg_, do_pad_to_square, do_center_crop, interpolation, rescale_factor,
                                             std::move(image_mean), std::move(image_std));
    }


} // namespace simaai::llima
