#include "language/AudioGeneration.hpp"
#include "RuntimeUtils.hpp"

#include <algorithm>
#include <cmath>
#include <fftw3.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace simaai::llima
{

    void expand_audio_rotary_tables(std::vector<float>& real,
                                    std::vector<float>& imaginary,
                                    size_t rows,
                                    size_t head_dim,
                                    bool proportional)
    {
        if (!rows || !head_dim || head_dim % 2 || real.size() != imaginary.size() || real.empty() || real.size() % rows
            || real.size() / rows > head_dim / 2)
        {
            throw std::invalid_argument("Invalid audio rotary table dimensions");
        }
        const auto count = real.size() / rows, start = proportional ? head_dim / 2 : count;
        std::vector<float> full_real(rows * head_dim, 1.f), full_imaginary(rows * head_dim, 0.f);
        for (size_t row = 0; row < rows; ++row)
        {
            for (size_t pair = 0; pair < count; ++pair)
            {
                full_real[row * head_dim + pair] = full_real[row * head_dim + start + pair] = real[row * count + pair];
                full_imaginary[row * head_dim + pair]         = -imaginary[row * count + pair];
                full_imaginary[row * head_dim + start + pair] = imaginary[row * count + pair];
            }
        }
        real.swap(full_real);
        imaginary.swap(full_imaginary);
    }

    AudioSamplingOptions audio_sampling_options_for_task(std::string_view task)
    {
        // Match the pinned reference recipes. Greedy audio can repeat silent codes
        // while the separately generated text has already finished.
        if (task == "interleaved") { return { .temperature = 1.f, .top_k = 4 }; }
        if (task == "tts") { return { .temperature = .8f, .top_k = 64 }; }
        if (task == "asr") { return {}; }
        throw std::invalid_argument("Unknown audio generation task");
    }

    const char* audio_generation_stop_reason_name(AudioGenerationEngine::StopReason reason)
    {
        switch (reason)
        {
            case AudioGenerationEngine::StopReason::EndOfSequence: return "eos";
            case AudioGenerationEngine::StopReason::TokenLimit: return "max_steps";
            case AudioGenerationEngine::StopReason::Cancelled: return "cancelled";
            case AudioGenerationEngine::StopReason::CallbackStopped: return "callback_stopped";
        }
        throw std::invalid_argument("Unknown audio generation stop reason");
    }

    uint32_t sample_audio_model_token(std::span<const float> logits,
                                      const AudioSamplingOptions& options,
                                      std::mt19937_64& random)
    {
        if (logits.empty()) { throw std::invalid_argument("Cannot sample an empty vocabulary"); }
        if (std::any_of(logits.begin(), logits.end(), [](float value) {
                return std::isnan(value) || value == std::numeric_limits<float>::infinity();
            }))
        {
            throw std::invalid_argument("Invalid audio-model logits");
        }
        if (!options.temperature || *options.temperature <= 0 || options.top_k == 1)
        {
            return static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        if (!std::isfinite(*options.temperature)) { throw std::invalid_argument("Invalid sampling temperature"); }
        if (options.top_k && (*options.top_k == 0 || *options.top_k > logits.size()))
        {
            throw std::invalid_argument("top_k is outside the vocabulary");
        }
        std::vector<float> scores(logits.begin(), logits.end());
        for (auto& score : scores) { score /= *options.temperature; }
        float threshold = -std::numeric_limits<float>::infinity();
        if (options.top_k)
        {
            auto sorted = scores;
            auto nth    = sorted.begin() + *options.top_k - 1;
            std::nth_element(sorted.begin(), nth, sorted.end(), std::greater<float>());
            threshold = *nth;
        }
        const auto maximum = *std::max_element(scores.begin(), scores.end());
        if (!std::isfinite(maximum)) { throw std::invalid_argument("No finite sampling candidate"); }
        std::vector<float> weights(scores.size());
        for (size_t index = 0; index < scores.size(); ++index)
        {
            weights[index] = scores[index] < threshold ? 0.f : std::exp(scores[index] - maximum);
        }
        // Keep all ties at the kth score, matching the reference threshold mask.
        std::discrete_distribution<uint32_t> distribution(weights.begin(), weights.end());
        return distribution(random);
    }

    AudioGenerationEngine::AudioGenerationEngine(AudioGenerationBackend& backend,
                                                 uint32_t text_run,
                                                 uint32_t audio_run,
                                                 uint64_t seed,
                                                 AudioGenerationConfig config) :
        backend_(backend), config_(config), text_run_(text_run), audio_run_(audio_run), random_(seed)
    {
        if (!text_run || !audio_run) { throw std::invalid_argument("Audio generation runs must be positive"); }
    }

    AudioGenerationEngine::StopReason AudioGenerationEngine::generate(Mode mode,
                                                                      std::span<const float> prompt_embeddings,
                                                                      uint32_t max_new_tokens,
                                                                      const AudioSamplingOptions& text_options,
                                                                      const AudioSamplingOptions& audio_options,
                                                                      const Callback& callback)
    {
        std::lock_guard lock(generation_mutex_);
        const auto width = backend_.hidden_size();
        if (!width || prompt_embeddings.empty() || prompt_embeddings.size() % width || !callback)
        {
            throw std::invalid_argument("Invalid audio generation prompt or callback");
        }
        stopped_.store(false);
        backend_.reset();
        if (config_.version == 3)
        {
            return generate_lfm3(mode, prompt_embeddings, max_new_tokens, text_options, audio_options, callback);
        }
        if (config_.version != 2) { throw std::invalid_argument("Unsupported audio generation version"); }
        std::vector<float> input(prompt_embeddings.begin(), prompt_embeddings.end());
        bool audio     = false;
        bool text_done = false;
        int64_t left   = text_run_;
        for (uint32_t index = 0; index < max_new_tokens && !stopped_.load(); ++index)
        {
            if (mode == Mode::Interleaved) { --left; }
            auto hidden = backend_.forward(input);
            if (hidden.size() != width) { throw std::runtime_error("Audio backbone returned an invalid hidden state"); }
            AudioGeneratedToken token;
            token.is_audio = audio;
            if (!audio)
            {
                token.text = sample_audio_model_token(backend_.text_logits(hidden), text_options, random_);
                // Sequential generation yields EOS. Interleaved generation stops before yielding it.
                if (mode == Mode::Interleaved && token.text == 7) { return StopReason::EndOfSequence; }
                if (!callback(token)) { return stopped_.load() ? StopReason::Cancelled : StopReason::CallbackStopped; }
                if (stopped_.load()) { return StopReason::Cancelled; }
                if (mode == Mode::Sequential)
                {
                    if (token.text == 7) { return StopReason::EndOfSequence; }
                    if (token.text == 128) { audio = true; }
                }
                else
                {
                    if (token.text == 130) { text_done = true; }
                    if (left == 0 || text_done)
                    {
                        audio = true;
                        left  = audio_run_;
                    }
                }
                input = backend_.text_embedding(token.text);
            }
            else
            {
                // The backend executes every depth step, including steps following an
                // end-of-audio semantic token. Overwrite the frame only after sampling.
                token.codes = backend_.audio_codes(hidden, audio_options, random_);
                if (token.codes.size() != config_.codebooks)
                {
                    throw std::runtime_error("Invalid audio codebook count");
                }
                if (mode == Mode::Interleaved && left == 0 && !text_done)
                {
                    audio = false;
                    left  = text_run_;
                }
                if (token.codes[0] == 2048)
                {
                    std::fill(token.codes.begin(), token.codes.end(), 2048);
                    audio = false;
                }
                if (!callback(token)) { return stopped_.load() ? StopReason::Cancelled : StopReason::CallbackStopped; }
                if (stopped_.load()) { return StopReason::Cancelled; }
                input = backend_.audio_embedding(token.codes);
            }
            if (input.size() != width) { throw std::runtime_error("Audio embedding has the wrong width"); }
        }
        return stopped_.load() ? StopReason::Cancelled : StopReason::TokenLimit;
    }

    AudioGenerationEngine::StopReason AudioGenerationEngine::generate_lfm3(Mode mode,
                                                                           std::span<const float> prompt,
                                                                           uint32_t max_new_tokens,
                                                                           const AudioSamplingOptions& text_options,
                                                                           const AudioSamplingOptions& audio_options,
                                                                           const Callback& callback)
    {
        const bool text_only = mode == Mode::Sequential;
        bool speaking = false, text_done = false;
        uint32_t left = text_run_;
        std::vector<float> input(prompt.begin(), prompt.end());
        for (uint32_t index = 0; index < max_new_tokens && !stopped_.load(); ++index)
        {
            auto hidden = backend_.forward(input);
            if (hidden.size() != backend_.hidden_size())
            {
                throw std::runtime_error("Invalid audio backbone hidden state");
            }
            const bool interleaving = mode == Mode::Interleaved;
            AudioGeneratedToken token;
            token.is_audio = mode == Mode::Audio || (interleaving && speaking);
            bool finished  = false;
            if (token.is_audio)
            {
                token.codes = backend_.audio_codes(hidden, audio_options, random_);
                if (token.codes.size() != config_.codebooks)
                {
                    throw std::runtime_error("Invalid audio codebook count");
                }
                const bool end = std::any_of(token.codes.begin(), token.codes.end(),
                                             [&](auto code) { return code == config_.audio_eos; });
                if (end)
                {
                    std::fill(token.codes.begin(), token.codes.end(), config_.audio_eos);
                    mode = Mode::Sequential;
                }
                if (!callback(token)) { return stopped_.load() ? StopReason::Cancelled : StopReason::CallbackStopped; }
                input = backend_.audio_embedding(token.codes);
            }
            else
            {
                auto logits = backend_.text_logits(hidden);
                for (const auto id : { config_.audio_input, config_.audio_output })
                {
                    if (id >= logits.size()) { throw std::runtime_error("Audio placeholder exceeds vocabulary"); }
                    logits[id] = -std::numeric_limits<float>::infinity();
                }
                if (text_only)
                {
                    for (const auto id : { config_.audio_start, config_.mixed_start })
                    {
                        if (id >= logits.size()) { throw std::runtime_error("Audio mode marker exceeds vocabulary"); }
                        logits[id] = -std::numeric_limits<float>::infinity();
                    }
                }
                token.text = sample_audio_model_token(logits, text_options, random_);
                if (!callback(token)) { return stopped_.load() ? StopReason::Cancelled : StopReason::CallbackStopped; }
                if (token.text == config_.text_end)
                {
                    if (interleaving) { text_done = speaking = true; }
                    else { finished = true; }
                }
                else if (token.text == config_.text_eos) { finished = true; }
                else if (!interleaving && token.text == config_.audio_start) { mode = Mode::Audio; }
                else if (!interleaving && token.text == config_.mixed_start)
                {
                    mode     = Mode::Interleaved;
                    left     = text_run_;
                    speaking = text_done = false;
                }
                input = backend_.text_embedding(token.text);
            }
            if (stopped_.load()) { return StopReason::Cancelled; }
            if (finished) { return StopReason::EndOfSequence; }
            if (interleaving && !text_done && --left == 0)
            {
                speaking = !speaking;
                left     = speaking ? audio_run_ : text_run_;
            }
            if (input.size() != backend_.hidden_size())
            {
                throw std::runtime_error("Invalid audio feedback embedding");
            }
        }
        return stopped_.load() ? StopReason::Cancelled : StopReason::TokenLimit;
    }

    struct AudioWaveformSynthesizer::Impl
    {
        std::vector<float> window;
        std::vector<float> sum;
        std::vector<float> envelope;
        fftw_complex* frequency = nullptr;
        double* time            = nullptr;
        fftw_plan plan          = nullptr;
        size_t skip             = (FftSize - Hop) / 2;
        bool seen_frame         = false;
        bool closed             = false;

        explicit Impl(std::span<const float> source) : window(source.begin(), source.end())
        {
            if (window.size() != FftSize
                || std::any_of(window.begin(), window.end(), [](float x) { return !std::isfinite(x); }))
            {
                throw std::invalid_argument("Invalid audio synthesis window");
            }
            frequency = fftw_alloc_complex(BINS);
            time      = fftw_alloc_real(FftSize);
            if (!frequency || !time)
            {
                fftw_free(frequency);
                fftw_free(time);
                throw std::bad_alloc();
            }
            std::lock_guard planner_lock(get_fftw_planner_mutex());
            plan = fftw_plan_dft_c2r_1d(FftSize, frequency, time, FFTW_ESTIMATE);
            if (!plan)
            {
                fftw_free(frequency);
                fftw_free(time);
                throw std::runtime_error("Cannot create audio inverse FFT plan");
            }
        }
        ~Impl()
        {
            std::lock_guard planner_lock(get_fftw_planner_mutex());
            if (plan) { fftw_destroy_plan(plan); }
            fftw_free(frequency);
            fftw_free(time);
        }
        std::vector<float> take(size_t count)
        {
            const size_t drop = std::min(skip, count);
            skip -= drop;
            std::vector<float> output;
            output.reserve(count - drop);
            for (size_t index = drop; index < count; ++index)
            {
                if (!(envelope[index] > 1e-11f)) { throw std::runtime_error("Invalid audio overlap envelope"); }
                output.push_back(sum[index] / envelope[index]);
            }
            sum.erase(sum.begin(), sum.begin() + count);
            envelope.erase(envelope.begin(), envelope.begin() + count);
            return output;
        }
    };

    AudioWaveformSynthesizer::AudioWaveformSynthesizer(std::span<const float> window) : impl_(new Impl(window)) {}
    AudioWaveformSynthesizer::~AudioWaveformSynthesizer()
    {
        delete impl_;
    }

    std::vector<float> AudioWaveformSynthesizer::push(std::span<const float> spectrum)
    {
        auto& state = *impl_;
        if (state.closed) { throw std::logic_error("Audio synthesis is finished; reset before another stream"); }
        if (spectrum.size() % (2 * BINS)) { throw std::invalid_argument("Invalid audio spectrum shape"); }
        if (std::any_of(spectrum.begin(), spectrum.end(), [](float value) { return !std::isfinite(value); }))
        {
            throw std::invalid_argument("Non-finite audio spectrum");
        }
        const auto frames = spectrum.size() / (2 * BINS);
        if (!frames) { return {}; }
        state.sum.resize(frames * Hop + FftSize - Hop, 0.f);
        state.envelope.resize(state.sum.size(), 0.f);
        for (size_t frame = 0; frame < frames; ++frame)
        {
            const auto data = spectrum.subspan(frame * 2 * BINS, 2 * BINS);
            for (size_t bin = 0; bin < BINS; ++bin)
            {
                const auto magnitude = std::exp(data[bin]);
                if (!std::isfinite(magnitude)) { throw std::invalid_argument("Audio spectrum magnitude overflow"); }
                state.frequency[bin][0] = magnitude * std::cos(data[BINS + bin]);
                state.frequency[bin][1] = magnitude * std::sin(data[BINS + bin]);
            }
            fftw_execute(state.plan);
            for (size_t index = 0; index < FftSize; ++index)
            {
                const float window = state.window[index];
                const float value  = static_cast<float>(state.time[index] / FftSize) * window;
                state.sum[frame * Hop + index] += value;
                state.envelope[frame * Hop + index] += window * window;
            }
        }
        state.seen_frame = true;
        return state.take(frames * Hop);
    }

    std::vector<float> AudioWaveformSynthesizer::finish()
    {
        auto& state = *impl_;
        if (state.closed) { throw std::logic_error("Audio synthesis was already finished"); }
        state.closed = true;
        if (!state.seen_frame) { return {}; }
        auto output = state.take((FftSize - Hop) / 2);
        state.sum.clear();
        state.envelope.clear();
        return output;
    }

    void AudioWaveformSynthesizer::reset()
    {
        auto& state = *impl_;
        state.sum.clear();
        state.envelope.clear();
        state.skip       = (FftSize - Hop) / 2;
        state.seen_frame = false;
        state.closed     = false;
    }

    struct AudioFeatureExtractor::Impl
    {
        std::vector<float> window, filters;
        bool lfm3;
        size_t fft_size, bins;
        std::array<size_t, 128> filter_begin {}, filter_end {};
        double* time            = nullptr;
        fftw_complex* frequency = nullptr;
        fftw_plan plan          = nullptr;
        Impl(std::span<const float> source_window, std::span<const float> source_filters, bool use_lfm3) :
            window(source_window.begin(), source_window.end()), filters(source_filters.begin(), source_filters.end()),
            lfm3(use_lfm3), fft_size(use_lfm3 ? 400 : 512), bins(fft_size / 2 + 1)
        {
            if (window.size() != 400 || filters.size() != 128 * bins)
            {
                throw std::invalid_argument("Invalid log-mel assets");
            }
            for (size_t feature = 0; feature < filter_begin.size(); ++feature)
            {
                size_t begin = 0, end = bins;
                while (begin < end && filters[feature * bins + begin] == 0.f) { ++begin; }
                while (end > begin && filters[feature * bins + end - 1] == 0.f) { --end; }
                // Retain complete four-float groups so the Modalix compiler uses
                // the same multiply/add rounding as the original dense loop.
                if (begin < end)
                {
                    begin = begin / 4 * 4;
                    end   = std::min(bins, (end + 3) / 4 * 4);
                }
                filter_begin[feature] = begin;
                filter_end[feature]   = end;
            }
            time      = fftw_alloc_real(fft_size);
            frequency = fftw_alloc_complex(bins);
            if (!time || !frequency)
            {
                fftw_free(time);
                fftw_free(frequency);
                throw std::bad_alloc();
            }
            std::lock_guard planner_lock(get_fftw_planner_mutex());
            plan = fftw_plan_dft_r2c_1d(fft_size, time, frequency, FFTW_ESTIMATE);
            if (!plan)
            {
                fftw_free(time);
                fftw_free(frequency);
                throw std::runtime_error("Cannot create audio analysis FFT plan");
            }
        }
        ~Impl()
        {
            std::lock_guard planner_lock(get_fftw_planner_mutex());
            if (plan) { fftw_destroy_plan(plan); }
            fftw_free(time);
            fftw_free(frequency);
        }
    };

    AudioFeatureExtractor::AudioFeatureExtractor(std::span<const float> window,
                                                 std::span<const float> filters,
                                                 bool lfm3) : impl_(new Impl(window, filters, lfm3))
    {}
    AudioFeatureExtractor::~AudioFeatureExtractor()
    {
        delete impl_;
    }

    AudioMelFeatures AudioFeatureExtractor::process(std::span<const float> pcm)
    {
        if (pcm.empty() || std::any_of(pcm.begin(), pcm.end(), [](float value) { return !std::isfinite(value); }))
        {
            throw std::invalid_argument("Expected nonempty finite mono PCM at 16 kHz");
        }
        auto& state = *impl_;
        if (state.lfm3)
        {
            const size_t frames = pcm.size() <= 400 ? 1 : 1 + (pcm.size() - 400 + 159) / 160;
            AudioMelFeatures result { std::vector<float>(128 * frames), frames };
            std::vector<float> power(state.bins);
            for (size_t frame = 0; frame < frames; ++frame)
            {
                for (size_t index = 0; index < 400; ++index)
                {
                    const size_t sample = frame * 160 + index;
                    state.time[index]   = sample < pcm.size() ? pcm[sample] * state.window[index] : 0.;
                }
                fftw_execute(state.plan);
                for (size_t bin = 0; bin < state.bins; ++bin)
                {
                    const float real      = static_cast<float>(state.frequency[bin][0]);
                    const float imaginary = static_cast<float>(state.frequency[bin][1]);
                    const float magnitude = std::sqrt(real * real + imaginary * imaginary);
                    power[bin]            = magnitude * magnitude;
                }
                for (size_t feature = 0; feature < 128; ++feature)
                {
                    float energy = 0.f;
                    for (size_t bin = state.filter_begin[feature]; bin < state.filter_end[feature]; ++bin)
                    {
                        energy += state.filters[feature * state.bins + bin] * power[bin];
                    }
                    result.values[feature * frames + frame] = (std::max(std::log10(energy), -12.f) + 4.f) / 4.f;
                }
            }
            return result;
        }
        const size_t valid = pcm.size() / 160;
        AudioMelFeatures result { std::vector<float>(128 * (valid + 1), 0.f), valid + 1 };
        if (!valid) { return result; }
        std::vector<float> emphasized(pcm.size());
        emphasized[0] = pcm[0];
        for (size_t index = 1; index < pcm.size(); ++index) { emphasized[index] = pcm[index] - .97f * pcm[index - 1]; }
        std::array<float, 257> power {};
        for (size_t frame = 0; frame < valid; ++frame)
        {
            std::fill_n(state.time, 512, 0.);
            for (size_t index = 0; index < 400; ++index)
            {
                const int64_t sample = static_cast<int64_t>(frame * 160 + index) - 200;
                if (sample >= 0 && static_cast<size_t>(sample) < emphasized.size())
                {
                    state.time[56 + index] = emphasized[sample] * state.window[index];
                }
            }
            fftw_execute(state.plan);
            for (size_t bin = 0; bin < 257; ++bin)
            {
                const float real      = static_cast<float>(state.frequency[bin][0]);
                const float imaginary = static_cast<float>(state.frequency[bin][1]);
                const float magnitude = std::sqrt(real * real + imaginary * imaginary);
                power[bin]            = magnitude * magnitude;
            }
            const bool finite_power =
                std::all_of(power.begin(), power.end(), [](float value) { return std::isfinite(value); });
            for (size_t feature = 0; feature < 128; ++feature)
            {
                float energy = 0.f;
                // Preserve addition order and 0*Inf/NaN behavior while skipping
                // leading/trailing zero filter coefficients.
                const size_t begin = finite_power ? state.filter_begin[feature] : 0;
                const size_t end   = finite_power ? state.filter_end[feature] : power.size();
                for (size_t bin = begin; bin < end; ++bin)
                {
                    energy += state.filters[feature * 257 + bin] * power[bin];
                }
                result.values[feature * result.frames + frame] = std::log(energy + 0x1.p-24f);
            }
        }
        for (size_t feature = 0; feature < 128; ++feature)
        {
            auto* values = result.values.data() + feature * result.frames;
            double sum   = 0.;
            for (size_t time = 0; time < valid; ++time) { sum += values[time]; }
            const float mean = static_cast<float>(sum / valid);
            double variance  = 0.;
            for (size_t time = 0; time < valid; ++time)
            {
                const float delta = values[time] - mean;
                variance += delta * delta;
            }
            const float deviation = (valid > 1 ? std::sqrt(static_cast<float>(variance / (valid - 1))) : 0.f) + 1e-5f;
            for (size_t time = 0; time < valid; ++time) { values[time] = (values[time] - mean) / deviation; }
            // The processor returns the centered STFT's extra frame as zero. Its
            // ChatState uses the physical frame count, including this final frame.
            values[valid] = 0.f;
        }
        return result;
    }

} // namespace simaai::llima
