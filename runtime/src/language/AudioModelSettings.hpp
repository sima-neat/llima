#pragma once

#include "language/AudioGeneration.hpp"
#include <algorithm>
#include <cmath>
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
        AudioGenerationConfig generation;
        float repetition_penalty = 1.f;
        size_t repetition_window = 0;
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
            if (codes.size() != generation.codebooks
                || std::any_of(codes.begin(), codes.end(), [&](auto code) { return code > generation.audio_eos; }))
            {
                throw std::invalid_argument("Invalid native audio code frame");
            }
            return std::all_of(codes.begin(), codes.end(), [&](auto code) { return code < generation.audio_eos; });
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
        const bool lfm3 = config.at("model_type") == "lfm3_audio";
        if ((config.at("model_type") != "lfm2_audio" && !lfm3) || config.at("precision") != "A_BF16_W_INT8")
        {
            throw std::invalid_argument("Unsupported native audio model bundle");
        }
        const auto& source  = config.at("source_config");
        const auto& options = config.at("options");
        if (source.at("codebooks") != (lfm3 ? 12 : 8))
        {
            throw std::invalid_argument("Native audio codebook count differs from the model");
        }
        AudioModelSettings settings;
        settings.info.name = lfm3 ? "LFM3-Audio-2B" : "LFM2.5-Audio-1.5B";
        const auto frames  = audio_positive_integer(options, "audio_frames");
        if (lfm3 && frames < 9) { throw std::invalid_argument("Native LFM3 audio_frames must be at least 9"); }
        if (frames > (std::numeric_limits<size_t>::max() - 400) / 160)
        {
            throw std::invalid_argument("Native audio input capacity overflows");
        }
        settings.info.max_input_samples = lfm3 ? (frames - 1) * 160 + 400 : frames * 160 - 1;
        settings.context_length         = audio_positive_integer(options, "context_length");
        const auto text_run             = audio_positive_integer(source, "interleaved_n_text");
        const auto audio_run            = audio_positive_integer(source, "interleaved_n_audio");
        if (text_run > UINT32_MAX || audio_run > UINT32_MAX)
        {
            throw std::invalid_argument("Native audio interleaving schedule overflows");
        }
        settings.generation.text_run  = static_cast<uint32_t>(text_run);
        settings.generation.audio_run = static_cast<uint32_t>(audio_run);
        settings.required_tokens      = { { "<|pad|>", 0 },        { "<|startoftext|>", 1 },   { "<|im_start|>", 6 },
                                          { "<|im_end|>", 7 },     { "<|audio_start|>", 128 }, { "<|text_start|>", 129 },
                                          { "<|text_end|>", 130 }, { "<|mixed_start|>", 131 }, { "<|mixed_end|>", 132 } };
        using Mode                    = AudioGenerationEngine::Mode;
        settings.tasks                = {
            { NativeAudioTask::Interleaved,
                             { "Respond with interleaved text and audio.",
                               Mode::Interleaved,
                               audio_sampling_options_for_task("interleaved"),
                               {} } },
            { NativeAudioTask::Asr, { "Perform ASR.", Mode::Sequential, audio_sampling_options_for_task("asr"), {} } },
            { NativeAudioTask::Tts,
                             { "Perform TTS. Use the UK male voice.", Mode::Sequential, audio_sampling_options_for_task("tts"), {} } }
        };
        if (lfm3)
        {
            const auto text_run         = settings.generation.text_run;
            const auto audio_run        = settings.generation.audio_run;
            settings.generation         = { .version      = 3,
                                            .codebooks    = 12,
                                            .text_run     = text_run,
                                            .audio_run    = audio_run,
                                            .text_eos     = 124900,
                                            .text_end     = 125014,
                                            .audio_start  = 125012,
                                            .mixed_start  = 125015,
                                            .audio_input  = 125031,
                                            .audio_output = 125032,
                                            .audio_eos    = 2016 };
            settings.required_tokens    = { { "<|pad|>", 124893 },         { "<|startoftext|>", 124894 },
                                            { "<|im_start|>", 124899 },    { "<|im_end|>", 124900 },
                                            { "<|audio_start|>", 125012 }, { "<|text_start|>", 125013 },
                                            { "<|text_end|>", 125014 },    { "<|mixed_start|>", 125015 },
                                            { "<|mixed_end|>", 125016 },   { "<|audio|>", 125031 },
                                            { "<|audio_out|>", 125032 } };
            const auto& sampling        = config.at("generation_config");
            const auto temperature      = sampling.at("audio_temperature").get<float>();
            const auto top_k            = audio_positive_integer(sampling, "audio_top_k");
            settings.repetition_penalty = sampling.at("audio_repetition_penalty").get<float>();
            const auto& window          = sampling.at("audio_repetition_window");
            if (!std::isfinite(temperature) || temperature <= 0 || top_k > 2017
                || !std::isfinite(settings.repetition_penalty) || settings.repetition_penalty <= 0
                || !window.is_number_integer() || (!window.is_number_unsigned() && window.get<int64_t>() < 0))
            {
                throw std::invalid_argument("Invalid native LFM3 audio sampling configuration");
            }
            settings.repetition_window                               = window.get<size_t>();
            settings.tasks.at(NativeAudioTask::Interleaved).sampling = { .temperature = temperature,
                                                                         .top_k       = static_cast<uint32_t>(top_k) };
            settings.tasks.at(NativeAudioTask::Interleaved).marker   = settings.generation.mixed_start;
            settings.tasks.at(
                NativeAudioTask::Tts) = { "Perform TTS in British English using a male voice.",
                                          Mode::Audio,
                                          { .temperature = temperature, .top_k = static_cast<uint32_t>(top_k) },
                                          settings.generation.audio_start };
        }
        return settings;
    }

    inline void validate_audio_lookup_shapes(const nlohmann::json& config)
    {
        const bool lfm3    = config.at("model_type") == "lfm3_audio";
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
        const auto depth      = audio_positive_integer(source.at("depthformer"), lfm3 ? "hidden_size" : "dim");
        const size_t books = lfm3 ? 12 : 8, vocabulary_audio = lfm3 ? 2017 : 2049;
        require_shape("text_embeddings", { vocabulary, width });
        require_shape("audio_embeddings", { books * vocabulary_audio, width });
        if (lfm3)
        {
            require_shape("mask_embedding", { depth });
            require_shape("fsq_codes", { 2016, 4 });
        }
        else
        {
            require_shape("decoder_embeddings",
                          { 8 * 2048, audio_positive_integer(config.at("detokenizer_config"), "hidden_size") });
        }
        for (size_t index = 0; index < books; ++index)
        {
            require_shape("depth_embeddings_" + std::to_string(index), { vocabulary_audio, depth });
        }
        require_shape("window", { 1280 });
        require_shape("analysis_window", { 400 });
        require_shape("mel_filters", { 128, lfm3 ? 201u : 257u });
    }
} // namespace simaai::llima
