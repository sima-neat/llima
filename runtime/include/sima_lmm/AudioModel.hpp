#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "Export.hpp"

namespace simaai::llima
{
    enum class AudioTask
    {
        Interleaved,
        Asr,
        Tts
    };
    enum class AudioStopReason
    {
        EndOfSequence,
        TokenLimit,
        Cancelled,
        CallbackStopped
    };

    struct AudioModelInfo
    {
        std::string name;
        size_t max_input_samples    = 0;
        uint32_t input_sample_rate  = 16000;
        uint32_t output_sample_rate = 24000;
    };

    struct AudioRequest
    {
        AudioTask task = AudioTask::Interleaved;
        std::string text;
        std::span<const float> pcm;
        uint32_t max_new_tokens = 320;
        std::stop_token stop;
    };

    // Callbacks run synchronously; PCM spans are valid only during the callback.
    // Returning false stops generation. Text is cumulative; stop tokens are safe from callbacks.
    struct AudioCallbacks
    {
        std::function<bool(const std::string&)> text;
        std::function<bool(std::span<const float>)> pcm;
        std::function<bool()> should_continue;
    };

    struct AudioStepTiming
    {
        std::string stage;
        size_t tokens      = 0;
        double duration_ms = 0.;
        double finished_ms = 0.;
    };

    struct AudioBackendTimings
    {
        double forward_ms   = 0.;
        double text_head_ms = 0.;
        double depth_ms     = 0.;
        double reset_ms     = 0.;
        std::vector<AudioStepTiming> first_steps;
    };

    struct AudioResult
    {
        std::string text;
        AudioStopReason stop_reason       = AudioStopReason::EndOfSequence;
        size_t audio_frames               = 0;
        size_t samples                    = 0;
        double request_ms                 = 0.;
        double audio_encode_ms            = 0.;
        double prompt_prepare_ms          = 0.;
        double decoder_network_ms         = 0.;
        double inverse_fft_overlap_cpu_ms = 0.;
        std::optional<double> ttft_visible_ms;
        std::optional<double> first_audio_codes_ms;
        std::optional<double> first_pcm_ms;
        AudioBackendTimings backend_profile;
    };

    SIMA_LLIMA_EXPORT const char* get_audio_stop_reason_name(AudioStopReason reason);

    // Independent requests share loaded weights. Concurrent generation is rejected.
    // Keep the model alive for the entire generate call; callbacks must not reenter it.
    class SIMA_LLIMA_EXPORT AudioModel
    {
    public:

        explicit AudioModel(const std::filesystem::path& runtime_directory);
        ~AudioModel();
        AudioModel(const AudioModel&)            = delete;
        AudioModel& operator=(const AudioModel&) = delete;
        [[nodiscard]] const AudioModelInfo& get_info() const;
        AudioResult generate(const AudioRequest& request, const AudioCallbacks& callbacks = {});

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace simaai::llima
