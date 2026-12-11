#include "language/LfmAudioModel.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sima_lmm/AudioModel.hpp>
#include <stdexcept>

namespace simaai::llima
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double elapsed_ms(Clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        struct GenerationGuard
        {
            std::atomic_flag& active;
            explicit GenerationGuard(std::atomic_flag& value) : active(value)
            {
                if (active.test_and_set()) { throw std::logic_error("AudioModel is already generating a response"); }
            }
            ~GenerationGuard() { active.clear(); }
        };

        struct ProfiledBackend : AudioGenerationBackend
        {
            LfmAudioModel& model;
            Clock::time_point started;
            AudioBackendTimings timings;
            size_t forward_calls = 0;

            ProfiledBackend(LfmAudioModel& value, Clock::time_point start) : model(value), started(start) {}
            size_t hidden_size() const override { return model.hidden_size(); }
            void record(const char* name, Clock::time_point begin, size_t tokens = 0)
            {
                if (timings.first_steps.size() < 64)
                {
                    timings.first_steps.push_back({ name, tokens, elapsed_ms(begin), elapsed_ms(started) });
                }
            }
            void reset() override
            {
                const auto begin = Clock::now();
                model.reset();
                timings.reset_ms = elapsed_ms(begin);
                record("reset", begin);
            }
            std::vector<float> forward(std::span<const float> values) override
            {
                const auto begin = Clock::now();
                auto output      = model.forward(values);
                timings.forward_ms += elapsed_ms(begin);
                record(forward_calls++ ? "backbone" : "prefill", begin, values.size() / hidden_size());
                return output;
            }
            std::vector<float> text_logits(std::span<const float> values) override
            {
                const auto begin = Clock::now();
                auto output      = model.text_logits(values);
                timings.text_head_ms += elapsed_ms(begin);
                record("text_head", begin);
                return output;
            }
            AudioCodeFrame audio_codes(std::span<const float> values,
                                       const AudioSamplingOptions& options,
                                       std::mt19937_64& random) override
            {
                const auto begin = Clock::now();
                auto output      = model.audio_codes(values, options, random);
                timings.depth_ms += elapsed_ms(begin);
                record("depth", begin);
                return output;
            }
            std::vector<float> text_embedding(uint32_t token) override { return model.text_embedding(token); }
            std::vector<float> audio_embedding(const AudioCodeFrame& codes) override
            {
                return model.audio_embedding(codes);
            }
        };

        AudioStopReason public_stop_reason(AudioGenerationEngine::StopReason reason)
        {
            using PrivateReason = AudioGenerationEngine::StopReason;
            switch (reason)
            {
                case PrivateReason::EndOfSequence: return AudioStopReason::EndOfSequence;
                case PrivateReason::TokenLimit: return AudioStopReason::TokenLimit;
                case PrivateReason::Cancelled: return AudioStopReason::Cancelled;
                case PrivateReason::CallbackStopped: return AudioStopReason::CallbackStopped;
            }
            throw std::logic_error("Unknown audio generation stop reason");
        }
    } // namespace

    struct AudioModel::Impl
    {
        LfmAudioModel model;
        AudioModelInfo info;
        size_t context_length;
        std::atomic_flag active = ATOMIC_FLAG_INIT;

        explicit Impl(const std::filesystem::path& root) : model(root)
        {
            nlohmann::json config;
            std::ifstream(root / "audio_runtime.json") >> config;
            const bool lfm3        = model.generation_config().version == 3;
            info.name              = lfm3 ? "LFM3-Audio-2B" : "LFM2.5-Audio-1.5B";
            const size_t frames    = config.at("options").at("audio_frames");
            info.max_input_samples = lfm3 ? (frames - 1) * 160 + 400 : frames * 160 - 1;
            context_length         = config.at("options").at("context_length");
        }
    };

    const char* get_audio_stop_reason_name(AudioStopReason reason)
    {
        switch (reason)
        {
            case AudioStopReason::EndOfSequence: return "eos";
            case AudioStopReason::TokenLimit: return "max_steps";
            case AudioStopReason::Cancelled: return "cancelled";
            case AudioStopReason::CallbackStopped: return "callback_stopped";
        }
        throw std::invalid_argument("Unknown audio stop reason");
    }

    AudioModel::AudioModel(const std::filesystem::path& runtime_directory) :
        impl_(std::make_unique<Impl>(runtime_directory))
    {}
    AudioModel::~AudioModel() = default;
    const AudioModelInfo& AudioModel::get_info() const
    {
        return impl_->info;
    }

    AudioResult AudioModel::generate(const AudioRequest& request, const AudioCallbacks& callbacks)
    {
        GenerationGuard guard(impl_->active);
        const auto generation = impl_->model.generation_config();
        const char* task;
        const char* system;
        switch (request.task)
        {
            case AudioTask::Interleaved:
                task   = "interleaved";
                system = "Respond with interleaved text and audio.";
                break;
            case AudioTask::Asr:
                task   = "asr";
                system = "Perform ASR.";
                if (request.pcm.empty()) { throw std::invalid_argument("ASR requires input PCM"); }
                break;
            case AudioTask::Tts:
                task   = "tts";
                system = generation.version == 3 ? "Perform TTS in British English using a male voice." :
                                                   "Perform TTS. Use the UK male voice.";
                if (!request.pcm.empty() || request.text.empty())
                {
                    throw std::invalid_argument("TTS requires text without input PCM");
                }
                break;
            default: throw std::invalid_argument("Unknown audio task");
        }
        if (request.text.empty() && request.pcm.empty()) { throw std::invalid_argument("Supply text or input PCM"); }
        if (!request.max_new_tokens) { throw std::invalid_argument("max_new_tokens must be positive"); }
        if (request.max_new_tokens >= impl_->context_length)
        {
            throw std::invalid_argument("Generation limit leaves no room for the prompt in the compiled context");
        }
        if (request.pcm.size() > impl_->info.max_input_samples)
        {
            throw std::invalid_argument("Input PCM exceeds the compiled duration");
        }
        if (std::any_of(request.pcm.begin(), request.pcm.end(),
                        [](float sample) { return !std::isfinite(sample) || std::abs(sample) > 1.f; }))
        {
            throw std::invalid_argument("PCM samples must be finite and between -1 and 1");
        }

        const auto started = Clock::now();
        AudioResult result;
        auto& model = impl_->model;
        ProfiledBackend backend(model, started);
        AudioGenerationEngine engine(backend, generation.text_run, generation.audio_run, 0, generation);
        std::stop_callback cancellation(request.stop, [&] { engine.stop(); });
        auto ready = [&] {
            return !request.stop.stop_requested() && (!callbacks.should_continue || callbacks.should_continue());
        };
        if (!ready())
        {
            result.stop_reason =
                request.stop.stop_requested() ? AudioStopReason::Cancelled : AudioStopReason::CallbackStopped;
            result.request_ms = elapsed_ms(started);
            return result;
        }
        std::vector<AudioPromptMessage> messages { { "system", system, {} }, { "user", request.text, {} } };
        if (!request.pcm.empty()) { messages.back().audio_embeddings = model.encode_pcm(request.pcm); }
        result.audio_encode_ms = elapsed_ms(started);
        std::optional<uint32_t> marker;
        if (generation.version == 3 && request.task != AudioTask::Asr)
        {
            marker = request.task == AudioTask::Tts ? generation.audio_start : generation.mixed_start;
        }
        auto prompt              = model.make_prompt(messages, impl_->context_length - request.max_new_tokens, marker);
        result.prompt_prepare_ms = elapsed_ms(started) - result.audio_encode_ms;
        std::vector<uint32_t> text;
        auto emit_pcm = [&](const std::vector<float>& pcm) {
            if (pcm.empty()) { return true; }
            if (!result.first_pcm_ms) { result.first_pcm_ms = elapsed_ms(started); }
            result.samples += pcm.size();
            return !callbacks.pcm || callbacks.pcm(pcm);
        };
        result.stop_reason = AudioStopReason::Cancelled;
        if (ready())
        {
            result.stop_reason = public_stop_reason(engine.generate(
                request.task == AudioTask::Interleaved                    ? AudioGenerationEngine::Mode::Interleaved :
                request.task == AudioTask::Tts && generation.version == 3 ? AudioGenerationEngine::Mode::Audio :
                                                                            AudioGenerationEngine::Mode::Sequential,
                prompt, request.max_new_tokens, {}, model.sampling_options(task),
                [&](const AudioGeneratedToken& token) {
                    if (!ready()) { return false; }
                    bool accepted = true;
                    if (token.is_audio)
                    {
                        if (std::all_of(token.codes.begin(), token.codes.end(),
                                        [&](auto code) { return code < generation.audio_eos; }))
                        {
                            ++result.audio_frames;
                            if (!result.first_audio_codes_ms) { result.first_audio_codes_ms = elapsed_ms(started); }
                            accepted = emit_pcm(model.decode_codes(std::span(&token.codes, 1)));
                        }
                    }
                    else
                    {
                        text.push_back(token.text);
                        result.text = model.decode_text(text);
                        if (!result.ttft_visible_ms && result.text.find_first_not_of(" \t\r\n") != std::string::npos)
                        {
                            result.ttft_visible_ms = elapsed_ms(started);
                        }
                        accepted = !callbacks.text || callbacks.text(result.text);
                    }
                    return accepted && ready();
                }));
        }
        else if (!request.stop.stop_requested()) { result.stop_reason = AudioStopReason::CallbackStopped; }
        if (result.stop_reason != AudioStopReason::Cancelled && result.stop_reason != AudioStopReason::CallbackStopped)
        {
            if (!ready() || !emit_pcm(model.decode_codes({}, true)))
            {
                result.stop_reason = AudioStopReason::CallbackStopped;
            }
        }
        if (request.stop.stop_requested()) { result.stop_reason = AudioStopReason::Cancelled; }
        result.backend_profile            = std::move(backend.timings);
        const auto decoding               = backend.forward_calls ? model.decode_timings() : AudioDecodeTimings {};
        result.decoder_network_ms         = decoding.network_ms;
        result.inverse_fft_overlap_cpu_ms = decoding.waveform_cpu_ms;
        result.request_ms                 = elapsed_ms(started);
        return result;
    }
} // namespace simaai::llima
