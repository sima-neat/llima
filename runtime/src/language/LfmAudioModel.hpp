#pragma once

#include "language/AudioGeneration.hpp"
#include "language/AudioModelSettings.hpp"
#include <filesystem>
#include <memory>

namespace simaai::llima
{

    struct AudioPromptMessage
    {
        std::string role;
        std::string text;
        // Optional encoder output, appended after text within this message.
        std::vector<float> audio_embeddings;
    };

    struct AudioDecodeTimings
    {
        double network_ms      = 0.;
        double waveform_cpu_ms = 0.;
    };

    // Private native audio runtime. It consumes the explicit audio_runtime.json
    // bundle, not the VisionLanguage/ASR GenAI task interface.
    class LfmAudioModel final : public AudioGenerationBackend
    {
    public:

        explicit LfmAudioModel(const std::filesystem::path& runtime_directory);
        ~LfmAudioModel() override;
        LfmAudioModel(const LfmAudioModel&)            = delete;
        LfmAudioModel& operator=(const LfmAudioModel&) = delete;
        size_t hidden_size() const override;
        const AudioModelSettings& settings() const;
        std::unique_ptr<AudioGenerationEngine> make_generation_engine(AudioGenerationBackend& backend) const;
        AudioGenerationConfig generation_config() const;
        AudioSamplingOptions sampling_options(std::string_view task) const;
        void reset() override;
        std::vector<float> forward(std::span<const float> embeddings) override;
        std::vector<float> text_logits(std::span<const float> hidden) override;
        AudioCodeFrame
        audio_codes(std::span<const float> hidden, const AudioSamplingOptions&, std::mt19937_64&) override;
        std::vector<float> text_embedding(uint32_t token) override;
        std::vector<float> audio_embedding(const AudioCodeFrame& codes) override;
        std::vector<float> make_prompt(std::span<const AudioPromptMessage> messages,
                                       std::optional<size_t> max_tokens          = std::nullopt,
                                       std::optional<uint32_t> generation_marker = std::nullopt);
        std::string decode_text(const std::vector<uint32_t>& tokens);

        // Feature-major log-mel data must already use the saved preprocessing
        // contract. physical_frames is the original padded-batch maximum length.
        std::vector<float> encode_mel(std::span<const float> features, size_t frames, size_t physical_frames);
        std::vector<float> encode_pcm(std::span<const float> mono_16khz_pcm);
        std::vector<float> decode_codes(std::span<const AudioCodeFrame> codes, bool finish = false);
        AudioDecodeTimings decode_timings() const;

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace simaai::llima
