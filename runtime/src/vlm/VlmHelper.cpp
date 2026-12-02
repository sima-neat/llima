#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <string_view>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "Utils.hpp"
#include "vlm/VlmHelper.hpp"


namespace simaai::llima
{


    uint32_t FindAndReplaceAll(
        std::string&       text,
        const std::string& search,
        const std::string& replace)
    {
        uint32_t num_replaced = 0;
        size_t   pos          = 0;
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

            explicit DevkitDirProvider(std::filesystem::path devkit_dir) :
                m_Disk(std::move(devkit_dir)) {}
            std::filesystem::path GetPath(std::string_view name) override
            {
                return m_Disk.GetPath(Strip(name));
            }
            std::unique_ptr<std::istream> OpenStream(std::string_view name) override
            {
                return m_Disk.OpenStream(Strip(name));
            }

        private:

            static std::string_view Strip(std::string_view name)
            {
                constexpr std::string_view prefix = "devkit/";
                return name.substr(0, prefix.size()) == prefix ? name.substr(prefix.size()) : name;
            }
            DiskFileProvider m_Disk;
        };
    } // namespace


    // The provider only lives for the delegated constructor: VlmHelper reads all
    // its files while it is built and keeps no reference to the provider.
    VlmHelper::VlmHelper(
        const VlmConfig&                  vlm_cfg,
        const std::filesystem::path&      devkit_dir,
        const std::optional<std::string>& system_prompt,
        std::optional<std::string>        chat_template,
        bool                              enable_thinking,
        std::string                       reasoning_effort) :
        VlmHelper(
            vlm_cfg,
            *std::make_unique<DevkitDirProvider>(devkit_dir),
            system_prompt,
            std::move(chat_template),
            enable_thinking,
            std::move(reasoning_effort)) {}


    VlmHelper::VlmHelper(
        const VlmConfig&                  vlm_cfg,
        FileProvider&                     files,
        const std::optional<std::string>& system_prompt,
        std::optional<std::string>        chat_template,
        bool                              enable_thinking,
        std::string                       reasoning_effort) :
        m_VlmCfg(vlm_cfg), m_EnableThinking(enable_thinking),
        m_ReasoningEffort(std::move(reasoning_effort))
    {
        if (system_prompt.has_value())
        {
            m_SystemPrompt = system_prompt;
        }
        else
        {
            m_SystemPrompt = m_VlmCfg.pipeline_cfg.system_prompt;
        }

        // Spec drafts ship no tokenization files and reuse the target's tokenizer;
        // skip init entirely (the draft's vlm_helper is never used for preprocess).
        const bool is_spec_decode_draft = m_VlmCfg.lm_cfg.IsSpecDecode()
                                          && m_VlmCfg.lm_cfg.speculative_decoding_cfg.value().is_draft;
        if (is_spec_decode_draft)
        {
            return;
        }

        if (m_VlmCfg.gguf_file_name.empty())
        {
            m_TokenizerPtr = Tokenizer::FromHfJson(*files.OpenStream("devkit/tokenizer.json"));
            // Huggingface format.
            auto tokenizer_config_json = nlohmann::json::parse(
                *files.OpenStream("devkit/tokenizer_config.json"));
            InitChatTemplate(files, tokenizer_config_json, std::move(chat_template));
            InitStopTokenIds(files, &tokenizer_config_json);
            if (m_VlmCfg.IsMultimodal())
            {
                InitImageTokenId(tokenizer_config_json);
                InitPadTokenId(tokenizer_config_json);
                InitImageProcessor(files);
            }
        }
        else
        {
            // GGUf format.
            assert(!m_VlmCfg.IsMultimodal());
            const std::string gguf_name = "devkit/" + m_VlmCfg.gguf_file_name;
            m_TokenizerPtr              = Tokenizer::FromGguf(files.GetPath(gguf_name));
            // The tokenizer loads only the vocabulary (vocab_only: no tensors, no
            // mmap) and keeps no hold on the file. For a model compiled from GGUF
            // this file is the whole source model (GBs), so let a pulling provider
            // (PCIe) delete it now instead of keeping it for the whole run. The
            // disk provider keeps it (release() does nothing there).
            files.Release(gguf_name);
            auto chat_template_str = m_TokenizerPtr->GetChatTemplate();
            m_BosToken             = m_TokenizerPtr->GetBosToken();
            auto eos_token         = m_TokenizerPtr->GetEosToken();
            m_ChatTemplatePtr      = std::make_unique<minja::chat_template>(
                chat_template_str,
                m_BosToken,
                eos_token);
            InitStopTokenIds(files);
        }
    }


    void VlmHelper::SetSystemPrompt(const std::optional<std::string>& system_prompt)
    {
        m_SystemPrompt = system_prompt;
    }


    std::vector<Eigen::bfloat16> VlmHelper::PreprocessImage(const cv::Mat& image)
    {
        if (!m_ImageProcessorPtr)
        {
            throw std::logic_error("Model does not support images");
        }
        return m_ImageProcessorPtr->Preprocess(image);
    }

    PreprocessedChat VlmHelper::Preprocess(const Chat& chat)
    {
        return Preprocess(chat, true);
    }

    PreprocessedChat VlmHelper::Preprocess(const Chat& chat, bool load_images)
    {
        // Apply chat template.
        minja::chat_template_inputs inputs;
        inputs.messages                         = chat.GetMessages();
        inputs.tools                            = chat.GetTools();
        inputs.extra_context["enable_thinking"] = chat.IsThinkingEnabled();
        // gpt-oss (harmony) renders this into the system block as "Reasoning: <effort>".
        // Leave it unset when empty so the template keeps its own default.
        if (!chat.GetReasoningEffort().empty())
        {
            inputs.extra_context["reasoning_effort"] = chat.GetReasoningEffort();
        }
        auto formatted_prompt = m_ChatTemplatePtr->apply(inputs);

        // Construct the actual prompt with full image tokens. Manually process the prompt because there
        // is no known automatic way.
        std::vector<std::vector<Eigen::bfloat16>> image_tensors;
        uint32_t                                  num_images = 0;
        if (m_VlmCfg.SupportsImage())
        {
            if (m_VlmCfg.model_type == "vlm-llava")
            {
                std::string search = "<image>";
                std::string replace;
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<image>";
                }
                num_images = FindAndReplaceAll(formatted_prompt, search, replace);
            }
            else if (m_VlmCfg.model_type == "vlm-gemma3")
            {
                std::string search  = "<start_of_image>";
                std::string replace = "\n\n<start_of_image>";
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<image_soft_token>";
                }
                replace += "<end_of_image>\n\n";
                num_images = FindAndReplaceAll(formatted_prompt, search, replace);
            }
            else if (m_VlmCfg.model_type.starts_with("vlm-lfm2"))
            {
                std::string search  = "<image>";
                std::string replace = "<|image_start|>";
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<image>";
                }
                replace += "<|image_end|>";
                num_images = FindAndReplaceAll(formatted_prompt, search, replace);
            }
            else if (m_VlmCfg.model_type.starts_with("vlm-qwen"))
            {
                std::string search = "<|image_pad|>";
                std::string replace;
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    // Use <|image_pad|> instead of <|placeholder|> so that the language model can find
                    // the image_token locations.
                    replace += "<|image_pad|>";
                }
                num_images = FindAndReplaceAll(formatted_prompt, search, replace);
            }
            else if (m_VlmCfg.model_type == "vlm-smolvlm")
            {
                std::string replace = "<fake_token_around_image><global-img>";
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<image>";
                }
                replace += "<fake_token_around_image>";
                num_images = FindAndReplaceAll(formatted_prompt, "<image>", replace);
            }
            else if (m_VlmCfg.model_type == "vlm-gemma4")
            {
                std::string search = "<|image|>";
                std::string replace;
                for (uint32_t i = 0; i < m_VlmCfg.mm_cfg.value().mm_tokens_per_image; ++i)
                {
                    replace += "<|image|>";
                }
                num_images = FindAndReplaceAll(formatted_prompt, search, replace);
            }
            else
            {
                throw std::runtime_error(
                    fmt::format("Image support for {} is not implemented", m_VlmCfg.model_type));
            }

            // Preprocess images.
            if (load_images && chat.GetImages().empty())
            {
                // Images are embedded in the messages.
                for (const auto& message : chat.GetMessages())
                {
                    const auto& content = message.at("content");
                    // OpenAI-compatible history may mix plain-string text messages with array content.
                    if (!content.is_array())
                    {
                        continue;
                    }
                    for (const auto& item : content)
                    {
                        if (item.at("type") != "image")
                        {
                            continue;
                        }
                        std::string_view image_str = item.at("image").get_ref<const std::string&>();
                        if (image_str.starts_with("data:"))
                        {
                            const auto comma  = image_str.find(',');
                            const auto header = image_str.substr(0, comma);
                            if (comma == std::string_view::npos
                                || (header != "data:image/jpeg;base64"
                                    && header != "data:image/png;base64"))
                            {
                                throw std::invalid_argument("Expected a base64 PNG or JPEG image");
                            }
                            auto image_bytes = DecodeBase64(image_str.substr(comma + 1));
                            image_tensors.emplace_back(m_ImageProcessorPtr->Preprocess(image_bytes));
                        }
                        else
                        {
                            // Assume regular file.
                            assert(std::filesystem::is_regular_file(image_str));
                            image_tensors.emplace_back(m_ImageProcessorPtr->Preprocess(image_str));
                        }
                    }
                }
            }
            else if (load_images)
            {
                for (const auto& image_file_name : chat.GetImages())
                {
                    image_tensors.emplace_back(m_ImageProcessorPtr->Preprocess(image_file_name));
                }
            }
            if (load_images && image_tensors.size() != num_images)
            {
                throw std::invalid_argument("Chat template image placeholders do not match image inputs");
            }
        }

        // Encode the formatted prompt to token ids.
        auto add_special_tokens = !formatted_prompt.starts_with(m_BosToken);
        auto input_token_ids    = m_TokenizerPtr->Encode(formatted_prompt, add_special_tokens);

        uint16_t    stable_prefix_token_count = 0;
        const auto& messages                  = chat.GetMessages();
        const auto& layer_types               = m_VlmCfg.lm_cfg.layer_types;
        const auto& group_offsets             = m_VlmCfg.pipeline_cfg.input_token_group_offsets;
        const bool  uses_state_checkpoints    = group_offsets.has_value() && !group_offsets->empty()
                                            && std::any_of(
                                                layer_types.begin(),
                                                layer_types.end(),
                                                [](const auto& type) { return type == LayerType::Conv || type == LayerType::LinearAttention; });
        if (uses_state_checkpoints
            && !messages.empty()
            && (messages.front().value("role", "") == "system" || !inputs.tools.empty()))
        {
            const auto first_user = std::find_if(
                messages.begin(),
                messages.end(),
                [](const auto& message) { return message.value("role", "") == "user"; });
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
                auto stable_prompt                       = m_ChatTemplatePtr->apply(stable_inputs);
                auto stable_token_ids                    = m_TokenizerPtr->Encode(
                    stable_prompt,
                    !stable_prompt.starts_with(m_BosToken));
                const auto mismatch = std::mismatch(
                    stable_token_ids.begin(),
                    stable_token_ids.end(),
                    input_token_ids.begin(),
                    input_token_ids.end());
                stable_prefix_token_count = static_cast<uint16_t>(
                    std::distance(stable_token_ids.begin(), mismatch.first));
            }
        }
        return {
            std::move(formatted_prompt),
            std::move(input_token_ids),
            stable_prefix_token_count,
            std::move(image_tensors),
            num_images
        };
    }


    void VlmHelper::InitChatTemplate(
        FileProvider&              files,
        const nlohmann::json&      tokenizer_config_json,
        std::optional<std::string> override_chat_template)
    {
        // Determine the chat template. The devkit/chat_template.{jinja,json} files
        // are OPTIONAL (most models carry the template in tokenizer_config.json),
        // so probe with exists() — get_path() would treat their absence as a fatal
        // error. exists() also avoids pulling them over PCIe unless they are used.
        std::string chat_template_str;
        if (override_chat_template.has_value())
        {
            // Use custom chat template if specified by user.
            chat_template_str = override_chat_template.value();
        }
        else if (m_VlmCfg.pipeline_cfg.chat_template.has_value())
        {
            // Use custom chat template if specified by user.
            chat_template_str = m_VlmCfg.pipeline_cfg.chat_template.value();
        }
        else if (files.Exists("devkit/chat_template.jinja"))
        {
            // Try the chat_template.jinja.
            auto stream = files.OpenStream("devkit/chat_template.jinja");
            chat_template_str.assign(
                std::istreambuf_iterator<char>(*stream),
                std::istreambuf_iterator<char>());
        }
        else if (files.Exists("devkit/chat_template.json"))
        {
            // Try the chat_template.json.
            auto chat_template_json = nlohmann::json::parse(
                *files.OpenStream("devkit/chat_template.json"));
            chat_template_str = chat_template_json.at("chat_template");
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
                fmt::format(
                    "Model '{}' is missing a chat template. This runtime requires one of: "
                    "--chat_template, --chat_template_file, devkit/chat_template.jinja, "
                    "devkit/chat_template.json, or tokenizer_config.json['chat_template']. "
                    "Use an instruct/chat model or provide a template.",
                    m_VlmCfg.model_name));
        }

        auto        bos_token_json = tokenizer_config_json.at("bos_token");
        auto        eos_token_json = tokenizer_config_json.at("eos_token");
        std::string eos_token;
        if (bos_token_json.is_null())
        {
            m_BosToken = "";
        }
        else if (bos_token_json.is_string())
        {
            m_BosToken = bos_token_json.get<std::string>();
        }
        else if (bos_token_json.contains("content"))
        {
            m_BosToken = bos_token_json["content"].get<std::string>();
        }
        else
        {
            throw std::runtime_error("Failed to find bos token");
        }
        if (eos_token_json.is_null())
        {
            eos_token = "";
        }
        else if (eos_token_json.is_string())
        {
            eos_token = eos_token_json.get<std::string>();
        }
        else if (eos_token_json.contains("content"))
        {
            eos_token = eos_token_json["content"].get<std::string>();
        }
        else
        {
            throw std::runtime_error("Failed to find eos token");
        }
        m_ChatTemplatePtr = std::make_unique<minja::chat_template>(
            chat_template_str,
            m_BosToken,
            eos_token);
    }


    void VlmHelper::InitStopTokenIds(
        FileProvider&         files,
        const nlohmann::json* tokenizer_config_json)
    {
        // Draft models use the target's tokenization scheme; stop tokens come from
        // the target model, not the draft.
        if (m_VlmCfg.lm_cfg.speculative_decoding_cfg.has_value()
            && m_VlmCfg.lm_cfg.speculative_decoding_cfg.value().is_draft)
        {
            return;
        }

        // generation_config.json is OPTIONAL — fall back to tokenizer_config when
        // absent, so probe with exists() rather than get_path() (which throws on a
        // missing file) and skip the pull entirely when it is not present.
        if (files.Exists("devkit/generation_config.json"))
        {
            auto json         = nlohmann::json::parse(*files.OpenStream("devkit/generation_config.json"));
            auto eos_token_id = json.at("eos_token_id");
            if (eos_token_id.is_number_integer() || eos_token_id.is_number_unsigned())
            {
                m_StopTokenIds.emplace(eos_token_id.get<uint32_t>());
            }
            else
            {
                eos_token_id.get_to(m_StopTokenIds);
            }
        }
        else if (tokenizer_config_json != nullptr)
        {
            auto        eos_token_json = tokenizer_config_json->at("eos_token");
            std::string eos_token;
            if (eos_token_json.is_string())
            {
                eos_token = eos_token_json.get<std::string>();
            }
            else if (eos_token_json.contains("content"))
            {
                eos_token = eos_token_json["content"].get<std::string>();
            }
            else
            {
                throw std::runtime_error("Failed to determine the eos token from tokenizer_config.json");
            }
            m_StopTokenIds.emplace(m_TokenizerPtr->TokenToId(eos_token));
        }
        else if (!m_VlmCfg.gguf_file_name.empty())
        {
            auto eos_token_id = m_TokenizerPtr->GetEosTokenId();
            m_StopTokenIds.emplace(eos_token_id);
        }
        else
        {
            throw std::runtime_error("Failed to determine the stop token ids");
        }

        if (m_VlmCfg.model_type == "vlm-qwen3_5" && tokenizer_config_json != nullptr)
        {
            m_StopTokenIds.emplace(m_TokenizerPtr->TokenToId(
                tokenizer_config_json->at("eos_token").get<std::string>()));
        }
    }


    void VlmHelper::InitImageTokenId(const nlohmann::json& tokenizer_config_json)
    {
        std::string image_token;
        if (tokenizer_config_json.contains("image_token"))
        {
            image_token = tokenizer_config_json["image_token"];
        }
        else if (m_VlmCfg.model_type.find("qwen") != std::string::npos)
        {
            // Qwen sets default image token as <|image_pad|>.
            image_token = "<|image_pad|>";
        }
        else
        {
            throw std::runtime_error("Failed to find image token");
        }
        m_ImageTokenId = m_TokenizerPtr->TokenToId(image_token);
    }


    void VlmHelper::InitPadTokenId(const nlohmann::json& tokenizer_config_json)
    {
        if (!tokenizer_config_json.contains("pad_token") || tokenizer_config_json["pad_token"].is_null())
        {
            return;
        }
        m_PadTokenId = m_TokenizerPtr->TokenToId(tokenizer_config_json["pad_token"].get<std::string>());
    }


    void VlmHelper::InitImageProcessor(FileProvider& files)
    {
        // preprocessor_config.json is OPTIONAL — models without it use
        // processor_config.json instead. Probe with exists() (get_path() would
        // throw on the missing file) so the choice does not pull the wrong file.
        const bool  use_preprocessor = files.Exists("devkit/preprocessor_config.json");
        auto        json_root        = nlohmann::json::parse(*files.OpenStream(
            use_preprocessor ? "devkit/preprocessor_config.json" : "devkit/processor_config.json"));
        const auto& json             = json_root.contains("image_processor") ? json_root["image_processor"] : json_root;

        bool do_pad_to_square;
        if (json.contains("do_pad") && json["do_pad"].is_boolean())
        {
            do_pad_to_square = json["do_pad"];
        }
        else if (m_VlmCfg.model_type.starts_with("vlm-lfm2")
                 || m_VlmCfg.model_type.starts_with("vlm-qwen"))
        {
            do_pad_to_square = true;
        }
        else
        {
            do_pad_to_square = false;
        }

        bool do_center_crop;
        if (json.contains("do_center_crop") && json["do_center_crop"].is_boolean())
        {
            do_center_crop = json["do_center_crop"];
        }
        else
        {
            do_center_crop = false;
        }

        // If resample is not set in the config file, then use INTER_CUBIC by default.
        int                    resample = json.value("resample", 3);
        cv::InterpolationFlags interpolation;
        switch (resample)
        {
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

        double              rescale_factor = json.value("rescale_factor", 1.0 / 255.0);
        std::vector<double> image_mean     = json["image_mean"];
        std::vector<double> image_std      = json["image_std"];

        m_ImageProcessorPtr = std::make_unique<ImageProcessor>(
            m_VlmCfg,
            do_pad_to_square,
            do_center_crop,
            interpolation,
            rescale_factor,
            std::move(image_mean),
            std::move(image_std));
    }


} // namespace simaai::llima
