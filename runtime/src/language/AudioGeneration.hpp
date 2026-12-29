#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace simaai::llima
{
    using AudioCodeFrame = std::vector<uint32_t>;

    void expand_audio_rotary_tables(std::vector<float>& real,
                                    std::vector<float>& imaginary,
                                    size_t rows,
                                    size_t head_dim,
                                    bool proportional);

    struct AudioGenerationConfig
    {
        uint32_t version      = 2;
        size_t codebooks      = 8;
        uint32_t text_run     = 6;
        uint32_t audio_run    = 12;
        uint32_t text_eos     = 7;
        uint32_t text_end     = 130;
        uint32_t audio_start  = 128;
        uint32_t mixed_start  = 0;
        uint32_t audio_input  = 0;
        uint32_t audio_output = 0;
        uint32_t audio_eos    = 2048;
    };

    struct AudioSamplingOptions
    {
        std::optional<float> temperature;
        std::optional<uint32_t> top_k;
    };

    inline AudioSamplingOptions audio_sampling_options_for_task(std::string_view task)
    {
        // Match the pinned reference recipes. Greedy audio can repeat silent codes
        // while the separately generated text has already finished.
        if (task == "interleaved") { return { .temperature = 1.f, .top_k = 4 }; }
        if (task == "tts") { return { .temperature = .8f, .top_k = 64 }; }
        if (task == "asr") { return {}; }
        throw std::invalid_argument("Unknown audio generation task");
    }

    uint32_t sample_audio_model_token(std::span<const float> logits,
                                      const AudioSamplingOptions& options,
                                      std::mt19937_64& random);

    struct AudioGeneratedToken
    {
        bool is_audio = false;
        uint32_t text = 0;
        AudioCodeFrame codes {};
    };

    // Private execution seam: implementations own persistent temporal/depth caches.
    class AudioGenerationBackend
    {
    public:

        virtual ~AudioGenerationBackend()                                                 = default;
        virtual size_t hidden_size() const                                                = 0;
        virtual void reset()                                                              = 0;
        virtual void forward(std::span<const float> embeddings)                           = 0;
        virtual std::vector<float> text_logits()                                          = 0;
        virtual AudioCodeFrame audio_codes(const AudioSamplingOptions&, std::mt19937_64&) = 0;
        virtual std::vector<float> text_embedding(uint32_t token)                         = 0;
        virtual std::vector<float> audio_embedding(const AudioCodeFrame& codes)           = 0;
    };

    class AudioGenerationEngine
    {
    public:

        enum class Mode
        {
            Sequential,
            Interleaved,
            Audio
        };
        enum class StopReason
        {
            EndOfSequence,
            TokenLimit,
            Cancelled,
            CallbackStopped
        };
        using Callback = std::function<bool(const AudioGeneratedToken&)>;

        AudioGenerationEngine(AudioGenerationBackend& backend,
                              uint32_t text_run            = 6,
                              uint32_t audio_run           = 12,
                              uint64_t seed                = 0,
                              AudioGenerationConfig config = {});
        StopReason generate(Mode mode,
                            std::span<const float> prompt_embeddings,
                            uint32_t max_new_tokens,
                            const AudioSamplingOptions& text_options,
                            const AudioSamplingOptions& audio_options,
                            const Callback& callback);
        void stop() noexcept { stopped_.store(true); }

    private:

        AudioGenerationBackend& backend_;
        AudioGenerationConfig config_;
        StopReason generate_lfm3(Mode mode,
                                 std::span<const float> prompt,
                                 uint32_t max_new_tokens,
                                 const AudioSamplingOptions& text_options,
                                 const AudioSamplingOptions& audio_options,
                                 const Callback& callback);
        uint32_t text_run_;
        uint32_t audio_run_;
        std::mt19937_64 random_;
        std::atomic<bool> stopped_ { false };
        std::mutex generation_mutex_;
    };

    const char* audio_generation_stop_reason_name(AudioGenerationEngine::StopReason reason);

    // Streaming form of the reference decoder's "same"-padded inverse STFT.
    // FFT implementation details stay private; the saved checkpoint window is used.
    class AudioWaveformSynthesizer
    {
    public:

        explicit AudioWaveformSynthesizer(std::span<const float> window);
        ~AudioWaveformSynthesizer();
        AudioWaveformSynthesizer(const AudioWaveformSynthesizer&)            = delete;
        AudioWaveformSynthesizer& operator=(const AudioWaveformSynthesizer&) = delete;
        std::vector<float> push(std::span<const float> spectrum);
        std::vector<float> finish();
        void reset();

        static constexpr size_t FftSize = 1280;
        static constexpr size_t Hop     = 320;
        static constexpr size_t BINS    = FftSize / 2 + 1;

    private:

        struct Impl;
        Impl* impl_;
    };

    struct AudioMelFeatures
    {
        std::vector<float> values; // Feature-major [128, frames].
        size_t frames = 0;
    };

    class AudioFeatureExtractor
    {
    public:

        AudioFeatureExtractor(std::span<const float> window, std::span<const float> filters, bool lfm3 = false);
        ~AudioFeatureExtractor();
        AudioFeatureExtractor(const AudioFeatureExtractor&)            = delete;
        AudioFeatureExtractor& operator=(const AudioFeatureExtractor&) = delete;
        AudioMelFeatures process(std::span<const float> pcm);

    private:

        struct Impl;
        Impl* impl_;
    };

} // namespace simaai::llima
