#pragma once

#include "language/AudioGeneration.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace simaai::llima
{
    enum class NativeAudioTask
    {
        Interleaved,
        Asr,
        Tts
    };

    struct NativeAudioModelInfo
    {
        std::string name;
        size_t max_input_samples    = 0;
        uint32_t input_sample_rate  = 16000;
        uint32_t output_sample_rate = 24000;
    };

    struct AudioTaskSettings
    {
        std::string system;
        AudioGenerationEngine::Mode mode;
        AudioSamplingOptions sampling;
        std::optional<uint32_t> marker;
    };

    struct AudioModelSettings
    {
        NativeAudioModelInfo info;
        size_t context_length;
        uint32_t text_run;
        uint32_t audio_run;
        size_t codebooks   = 8;
        uint32_t audio_eos = 2048;
        std::map<NativeAudioTask, AudioTaskSettings> tasks;
        std::map<std::string, uint32_t> required_tokens;

        const AudioTaskSettings& task(NativeAudioTask value) const
        {
            const auto found = tasks.find(value);
            if (found == tasks.end()) { throw std::invalid_argument("Unknown audio task"); }
            return found->second;
        }

        bool is_audio_frame(std::span<const uint32_t> codes) const
        {
            if (codes.size() != codebooks
                || std::any_of(codes.begin(), codes.end(), [&](auto code) { return code > audio_eos; }))
            {
                throw std::invalid_argument("Invalid native audio code frame");
            }
            return std::all_of(codes.begin(), codes.end(), [&](auto code) { return code < audio_eos; });
        }

        template <class T_Lookup>
        void validate_tokenizer(T_Lookup lookup, const std::string& bos, const std::string& eos) const
        {
            if (bos != "<|startoftext|>" || eos != "<|im_end|>")
            {
                throw std::invalid_argument("Audio tokenizer BOS/EOS configuration differs from the model");
            }
            for (const auto& [token, id] : required_tokens)
            {
                if (lookup(token) != id)
                {
                    throw std::invalid_argument("Audio tokenizer special ID differs: " + token);
                }
            }
        }
    };

    inline size_t audio_positive_integer(const nlohmann::json& object, const char* name)
    {
        const auto& value = object.at(name);
        if (!value.is_number_integer()
            || (value.is_number_unsigned() ? value.get<uint64_t>() == 0 : value.get<int64_t>() <= 0))
        {
            throw std::invalid_argument(std::string("Invalid native audio ") + name);
        }
        const auto number = value.get<uint64_t>();
        if (number > std::numeric_limits<size_t>::max())
        {
            throw std::invalid_argument(std::string("Native audio integer overflows: ") + name);
        }
        return static_cast<size_t>(number);
    }

    inline AudioModelSettings audio_model_settings(const nlohmann::json& config)
    {
        if (config.at("model_type") != "lfm2_audio" || config.at("precision") != "A_BF16_W_INT8")
        {
            throw std::invalid_argument("Unsupported native audio model bundle");
        }
        const auto& source  = config.at("source_config");
        const auto& options = config.at("options");
        if (source.at("codebooks") != 8)
        {
            throw std::invalid_argument("Native LFM2.5 requires eight audio codebooks");
        }
        AudioModelSettings settings;
        settings.info.name = "LFM2.5-Audio-1.5B";
        const auto frames  = audio_positive_integer(options, "audio_frames");
        if (frames > std::numeric_limits<size_t>::max() / 160)
        {
            throw std::invalid_argument("Native audio input capacity overflows");
        }
        settings.info.max_input_samples = frames * 160 - 1;
        settings.context_length         = audio_positive_integer(options, "context_length");
        const auto text_run             = audio_positive_integer(source, "interleaved_n_text");
        const auto audio_run            = audio_positive_integer(source, "interleaved_n_audio");
        if (text_run > UINT32_MAX || audio_run > UINT32_MAX)
        {
            throw std::invalid_argument("Native audio interleaving schedule overflows");
        }
        settings.text_run        = static_cast<uint32_t>(text_run);
        settings.audio_run       = static_cast<uint32_t>(audio_run);
        settings.required_tokens = { { "<|pad|>", 0 },        { "<|startoftext|>", 1 },   { "<|im_start|>", 6 },
                                     { "<|im_end|>", 7 },     { "<|audio_start|>", 128 }, { "<|text_start|>", 129 },
                                     { "<|text_end|>", 130 }, { "<|mixed_start|>", 131 }, { "<|mixed_end|>", 132 } };
        using Mode               = AudioGenerationEngine::Mode;
        settings.tasks           = {
            { NativeAudioTask::Interleaved,
                        { "Respond with interleaved text and audio.",
                          Mode::Interleaved,
                          audio_sampling_options_for_task("interleaved"),
                          {} } },
            { NativeAudioTask::Asr, { "Perform ASR.", Mode::Sequential, audio_sampling_options_for_task("asr"), {} } },
            { NativeAudioTask::Tts,
                        { "Perform TTS. Use the UK male voice.", Mode::Sequential, audio_sampling_options_for_task("tts"), {} } }
        };
        return settings;
    }

    inline void validate_audio_lookup_shapes(const nlohmann::json& config)
    {
        const auto& source = config.at("source_config");
        const auto& tables = config.at("tables");
        auto require_shape = [&](const std::string& name, std::initializer_list<size_t> expected) {
            if (tables.at(name).at("shape") != nlohmann::json(std::vector<size_t>(expected)))
            {
                throw std::invalid_argument("Audio lookup shape mismatch: " + name);
            }
        };
        const auto width      = audio_positive_integer(source.at("lfm"), "hidden_size");
        const auto vocabulary = audio_positive_integer(source.at("lfm"), "vocab_size");
        const auto depth      = audio_positive_integer(source.at("depthformer"), "dim");
        const auto decoder    = audio_positive_integer(config.at("detokenizer_config"), "hidden_size");
        require_shape("text_embeddings", { vocabulary, width });
        require_shape("audio_embeddings", { 8 * 2049, width });
        require_shape("decoder_embeddings", { 8 * 2048, decoder });
        for (size_t index = 0; index < 8; ++index)
        {
            require_shape("depth_embeddings_" + std::to_string(index), { 2049, depth });
        }
        require_shape("window", { 1280 });
        require_shape("analysis_window", { 400 });
        require_shape("mel_filters", { 128, 257 });
    }
} // namespace simaai::llima
