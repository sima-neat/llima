#include "language/AudioGeneration.hpp"
#include "AudioTestUtils.hpp"
#include "RuntimeUtils.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

using namespace simaai::llima;

namespace
{
    class Backend final : public AudioGenerationBackend
    {
    public:

        std::vector<uint32_t> text;
        std::vector<uint32_t> semantic;
        std::vector<char> trace;
        std::vector<AudioCodeFrame> embeddings;
        std::vector<AudioCodeFrame> frames;
        std::vector<uint32_t> extra_logits;
        size_t text_index  = 0;
        size_t audio_index = 0;
        size_t hidden_size() const override { return 2; }
        void reset() override
        {
            text_index = audio_index = 0;
            trace.clear();
            embeddings.clear();
        }
        std::vector<float> forward(std::span<const float>) override { return { 1.f, 2.f }; }
        std::vector<float> text_logits(std::span<const float>) override
        {
            trace.push_back('T');
            std::vector<float> logits(131, -10.f);
            logits.at(text.at(text_index++)) = 10.f;
            for (auto token : extra_logits) { logits.at(token) = 20.f; }
            return logits;
        }
        AudioCodeFrame audio_codes(std::span<const float>, const AudioSamplingOptions&, std::mt19937_64&) override
        {
            trace.push_back('A');
            if (!frames.empty()) { return frames.at(audio_index++); }
            AudioCodeFrame codes { 0, 1, 2, 3, 4, 5, 6, 7 };
            codes[0] = audio_index < semantic.size() ? semantic[audio_index] : 17;
            ++audio_index;
            return codes;
        }
        std::vector<float> text_embedding(uint32_t) override { return { 1.f, 2.f }; }
        std::vector<float> audio_embedding(const AudioCodeFrame& codes) override
        {
            embeddings.push_back(codes);
            return { 1.f, 2.f };
        }
    };

    void lfm3_generation_modes()
    {
        Backend backend;
        AudioGenerationConfig config { .version      = 3,
                                       .codebooks    = 12,
                                       .text_eos     = 7,
                                       .text_end     = 130,
                                       .audio_start  = 128,
                                       .mixed_start  = 126,
                                       .audio_input  = 129,
                                       .audio_output = 127,
                                       .audio_eos    = 2016 };
        AudioGenerationEngine engine(backend, 2, 3, 0, config);
        const std::array prompt { 1.f, 2.f };
        backend.frames            = std::vector<AudioCodeFrame>(5, AudioCodeFrame(12, 17));
        backend.frames.back()[11] = 2016;
        backend.text              = { 12, 13, 14, 130, 7 };
        std::vector<AudioGeneratedToken> output;
        auto collect = [&](const auto& token) {
            output.push_back(token);
            return true;
        };
        auto reason = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 20, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(std::string(backend.trace.begin(), backend.trace.end()) == "TTAAATTAAT");
        assert(backend.embeddings.size() == 5 && backend.embeddings.back() == AudioCodeFrame(12, 2016));
        assert(output.back().text == 7);

        backend.frames = { AudioCodeFrame(12, 2016) };
        backend.text   = { 7 };
        reason         = engine.generate(AudioGenerationEngine::Mode::Audio, prompt, 5, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(std::string(backend.trace.begin(), backend.trace.end()) == "AT");

        backend.text         = { 12, 7 };
        backend.extra_logits = { config.audio_input, config.audio_output, config.audio_start, config.mixed_start };
        output.clear();
        reason = engine.generate(AudioGenerationEngine::Mode::Sequential, prompt, 5, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(output.size() == 2 && output.front().text == 12);
    }

    void generation_modes()
    {
        Backend backend;
        AudioGenerationEngine engine(backend, 2, 3);
        const std::array prompt { 1.f, 2.f };
        std::vector<AudioGeneratedToken> output;
        auto collect = [&](const auto& token) {
            output.push_back(token);
            return true;
        };
        backend.text     = { 128, 7 };
        backend.semantic = { 42, 2048 };
        auto reason      = engine.generate(AudioGenerationEngine::Mode::Sequential, prompt, 20, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(std::string(backend.trace.begin(), backend.trace.end()) == "TAAT");
        assert(output.size() == 4 && output.back().text == 7);
        assert(output[2].is_audio
               && std::all_of(output[2].codes.begin(), output[2].codes.end(), [](auto x) { return x == 2048; }));
        assert(backend.embeddings.size() == 2 && backend.embeddings.back()[7] == 2048);

        output.clear();
        backend.text = { 12, 13, 7 };
        backend.semantic.clear();
        reason = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 20, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(std::string(backend.trace.begin(), backend.trace.end()) == "TTAAAT");
        assert(output.size() == 5); // Interleaved EOS is not yielded.

        output.clear();
        backend.text     = { 130, 7 };
        backend.semantic = { 4, 5, 6, 7, 2048 };
        reason           = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 20, {}, {}, collect);
        assert(reason == AudioGenerationEngine::StopReason::EndOfSequence);
        assert(std::string(backend.trace.begin(), backend.trace.end()) == "TAAAAAT");
        assert(output.size() == 6); // text_end keeps audio active past its ordinary run.

        backend.text = { 12, 13 };
        reason       = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 20, {}, {},
                                       [](const auto&) { return false; });
        assert(reason == AudioGenerationEngine::StopReason::CallbackStopped);
        assert(backend.trace.size() == 1);

        reason = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 3, {}, {},
                                 [](const auto&) { return true; });
        assert(reason == AudioGenerationEngine::StopReason::TokenLimit);
        assert(std::string(audio_generation_stop_reason_name(reason)) == "max_steps");
        reason = engine.generate(AudioGenerationEngine::Mode::Interleaved, prompt, 20, {}, {}, [&](const auto&) {
            engine.stop();
            return false;
        });
        assert(reason == AudioGenerationEngine::StopReason::Cancelled);
    }

    void sampling()
    {
        const auto speech = audio_sampling_options_for_task("interleaved");
        assert(speech.temperature == 1.f && speech.top_k == 4);
        const auto tts = audio_sampling_options_for_task("tts");
        assert(tts.temperature == .8f && tts.top_k == 64);
        const auto asr = audio_sampling_options_for_task("asr");
        assert(!asr.temperature && !asr.top_k);
        std::mt19937_64 random(5);
        const std::array logits { 1.f, 3.f, 3.f, -1.f };
        assert(sample_audio_model_token(logits, {}, random) == 1);
        std::array<size_t, 4> counts {};
        for (size_t index = 0; index < 1000; ++index)
        {
            ++counts[sample_audio_model_token(logits, { .temperature = 0.8f, .top_k = 2 }, random)];
        }
        assert(counts[0] == 0 && counts[3] == 0 && counts[1] > 300 && counts[2] > 300);
    }

    void waveform()
    {
        constexpr auto size = AudioWaveformSynthesizer::FftSize;
        constexpr auto bins = AudioWaveformSynthesizer::BINS;
        constexpr float pi  = 3.14159265358979323846f;
        std::vector<float> window(size);
        for (size_t index = 0; index < size; ++index)
        {
            window[index] = 0.5f * (1.f - std::cos(2.f * pi * static_cast<float>(index) / size));
        }
        std::vector<float> spectrum(2 * bins, 0.f);
        for (size_t index = 0; index < bins; ++index) { spectrum[bins + index] = index % 2 ? pi : 0.f; }
        AudioWaveformSynthesizer one(window);
        auto actual = one.push(spectrum);
        auto tail   = one.finish();
        actual.insert(actual.end(), tail.begin(), tail.end());
        assert(actual.size() == 320);
        for (size_t index = 0; index < actual.size(); ++index)
        {
            assert(std::abs(actual[index] - (index == 160 ? 1.f : 0.f)) < 1e-5f);
        }
        one.reset();
        std::vector<float> batch;
        for (size_t index = 0; index < 17; ++index) { batch.insert(batch.end(), spectrum.begin(), spectrum.end()); }
        auto whole = one.push(batch);
        tail       = one.finish();
        whole.insert(whole.end(), tail.begin(), tail.end());
        one.reset();
        std::vector<float> chunks;
        for (size_t index = 0; index < 17; ++index)
        {
            auto chunk = one.push(spectrum);
            chunks.insert(chunks.end(), chunk.begin(), chunk.end());
        }
        tail = one.finish();
        chunks.insert(chunks.end(), tail.begin(), tail.end());
        assert(whole.size() == 17 * 320 && whole == chunks);
    }
    void frontend()
    {
        std::vector<float> window(400, 1.f), filters(128 * 257, 0.f), pcm(511);
        for (size_t i = 0; i < pcm.size(); ++i) { pcm[i] = (static_cast<int>(i % 29) - 14) / 16.f; }
        filters[257]           = 1.f;
        filters[2 * 257 + 256] = 1.f;
        filters[3 * 257]       = 1.f;
        filters[3 * 257 + 37]  = .5f;
        filters[3 * 257 + 256] = 2.f;
        const std::array<float, 5> triangle { .2f, .4f, 1.f, .4f, .2f };
        std::copy(triangle.begin(), triangle.end(), filters.begin() + 4 * 257 + 91);
        for (size_t i = 0; i < 257; ++i) { filters[5 * 257 + i] = (i % 11) / 16.f; }
        AudioFeatureExtractor extractor(window, filters);
        const auto output = extractor.process(pcm);
        // Golden values from the original dense frontend: empty, first/last-bin,
        // gapped, triangular and dense filters, including the final zero frame.
        const std::array<float, 24> expected {
            0.f,
            0.f,
            0.f,
            0.f,
            0x1.a550b6p-3f,
            -0x1.163ba8p+0f,
            0x1.c3232p-1f,
            0.f,
            -0x1.1e642cp-1f,
            -0x1.30b696p-1f,
            0x1.278d62p+0f,
            0.f,
            0x1.29cf6ap-1f,
            -0x1.2797eap+0f,
            0x1.25607ep-1f,
            0.f,
            -0x1.357888p-1f,
            -0x1.197d8ep-1f,
            0x1.277b0cp+0f,
            0.f,
            -0x1.26bb32p+0f,
            0x1.ff33eap-2f,
            0x1.4ddc98p-1f,
            0.f,
        };
        assert(output.frames == 4 && output.values.size() == 128 * 4);
        for (size_t i = 0; i < expected.size(); ++i) { assert(std::abs(output.values[i] - expected[i]) < 3e-6f); }
        for (size_t i = expected.size(); i < output.values.size(); ++i) { assert(output.values[i] == 0.f); }
        // Zero coefficients must still participate when finite PCM overflows the
        // power calculation, retaining the dense frontend's 0*Inf -> NaN behavior.
        std::fill(pcm.begin(), pcm.end(), 1e38f);
        assert(std::isnan(extractor.process(pcm).values[0]));
    }

    void lfm3_frontend()
    {
        constexpr float pi = 3.14159265358979323846f;
        std::vector<float> window(400), filters(128 * 201, 0.f), pcm(511);
        for (size_t index = 0; index < window.size(); ++index)
        {
            window[index] = .5f * (1.f - std::cos(2.f * pi * static_cast<float>(index) / 400.f));
        }
        for (size_t index = 0; index < pcm.size(); ++index) { pcm[index] = (static_cast<int>(index % 29) - 14) / 16.f; }
        filters[201]           = 1.f;
        filters[2 * 201 + 200] = 1.f;
        filters[3 * 201]       = 1.f;
        filters[3 * 201 + 37]  = .5f;
        filters[3 * 201 + 200] = 2.f;
        const std::array<float, 5> triangle { .2f, .4f, 1.f, .4f, .2f };
        std::copy(triangle.begin(), triangle.end(), filters.begin() + 4 * 201 + 91);
        for (size_t index = 0; index < 201; ++index) { filters[5 * 201 + index] = (index % 11) / 16.f; }
        AudioFeatureExtractor extractor(window, filters, true);
        const auto actual = extractor.process(pcm);
        // Pinned checkpoint 58b8831d feature extractor, periodic Hann and these synthetic filters.
        const std::array<float, 12> expected { -2.f,         -2.f,        -.136043668f, .740984559f,
                                               -.193316579f, .481368423f, .330494344f,  .786705196f,
                                               .889839351f,  .924150705f, 1.821540117f, 1.821562290f };
        assert(actual.frames == 2 && actual.values.size() == 128 * 2);
        for (size_t index = 0; index < expected.size(); ++index)
        {
            assert(std::abs(actual.values[index] - expected[index]) < 3e-5f);
        }
        for (size_t index = expected.size(); index < actual.values.size(); ++index)
        {
            assert(actual.values[index] == -2.f);
        }
        const std::array<std::pair<size_t, size_t>, 13> boundaries { { { 1, 1 },
                                                                       { 159, 1 },
                                                                       { 160, 1 },
                                                                       { 161, 1 },
                                                                       { 399, 1 },
                                                                       { 400, 1 },
                                                                       { 401, 2 },
                                                                       { 559, 2 },
                                                                       { 560, 2 },
                                                                       { 561, 3 },
                                                                       { 240399, 1501 },
                                                                       { 240400, 1501 },
                                                                       { 240401, 1502 } } };
        for (const auto [samples, frames] : boundaries)
        {
            const auto silence = extractor.process(std::vector<float>(samples, 0.f));
            assert(silence.frames == frames && silence.values.size() == 128 * frames);
            assert(
                std::all_of(silence.values.begin(), silence.values.end(), [](float value) { return value == -2.f; }));
        }
        assert(extractor.process(pcm).values == actual.values);
    }

    void generated_audio_validation()
    {
        const std::vector<float> tone(24000, 0.1f);
        auto short_tail = tone;
        short_tail.resize(short_tail.size() + 12000);
        audio_test::check_audio(short_tail);
        auto long_tail = tone;
        long_tail.resize(long_tail.size() + 52000);
        auto internal_gap = long_tail;
        internal_gap.insert(internal_gap.end(), tone.begin(), tone.end());
        for (const auto& invalid : { std::vector<float>(), std::vector<float>(24000), long_tail, internal_gap })
        {
            bool rejected = false;
            try
            {
                audio_test::check_audio(invalid);
            }
            catch (const std::runtime_error&)
            {
                rejected = true;
            }
            assert(rejected);
        }
    }

    void planner_serialization()
    {
        auto requires_planner_lock = [](auto action) {
            std::unique_lock planner_lock(get_fftw_planner_mutex());
            std::promise<void> started;
            auto operation = std::async(std::launch::async, [&] {
                started.set_value();
                action();
            });
            started.get_future().wait();
            const bool blocked = operation.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
            planner_lock.unlock();
            operation.get();
            assert(blocked);
        };
        for (bool lfm3 : { false, true })
        {
            std::vector<float> analysis_window(400, 1.f), filters(128 * (lfm3 ? 201 : 257), 0.f);
            std::unique_ptr<AudioFeatureExtractor> extractor;
            requires_planner_lock(
                [&] { extractor = std::make_unique<AudioFeatureExtractor>(analysis_window, filters, lfm3); });
            requires_planner_lock([&] { extractor.reset(); });
        }
        std::vector<float> synthesis_window(AudioWaveformSynthesizer::FftSize, 1.f);
        std::unique_ptr<AudioWaveformSynthesizer> synthesizer;
        requires_planner_lock([&] { synthesizer = std::make_unique<AudioWaveformSynthesizer>(synthesis_window); });
        requires_planner_lock([&] { synthesizer.reset(); });
    }
} // namespace

std::vector<float> read_floats(const char* path)
{
    const auto bytes = std::filesystem::file_size(path);
    if (bytes % sizeof(float)) { throw std::invalid_argument("Invalid float fixture"); }
    std::vector<float> values(bytes / sizeof(float));
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(values.data()), bytes);
    if (!file) { throw std::runtime_error("Cannot read float fixture"); }
    return values;
}

int main(int argc, char** argv)
{
    if (argc == 6 && (std::string(argv[1]) == "--frontend" || std::string(argv[1]) == "--frontend-lfm3"))
    {
        AudioFeatureExtractor extractor(read_floats(argv[3]), read_floats(argv[4]),
                                        std::string(argv[1]) == "--frontend-lfm3");
        auto output = extractor.process(read_floats(argv[2]));
        std::ofstream file(argv[5], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.values.data()), output.values.size() * sizeof(float));
        std::cout << "frames=" << output.frames << '\n';
        return file ? 0 : 1;
    }
    if (argc == 5 && std::string(argv[1]) == "--synthesize")
    {
        AudioWaveformSynthesizer synthesizer(read_floats(argv[3]));
        auto output = synthesizer.push(read_floats(argv[2]));
        auto tail   = synthesizer.finish();
        output.insert(output.end(), tail.begin(), tail.end());
        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float));
        return file ? 0 : 1;
    }
    if (argc != 1) { throw std::invalid_argument("Unknown audio test invocation"); }
    for (bool proportional : { false, true })
    {
        std::vector<float> real { .5f, .25f }, imaginary { .75f, -.5f };
        expand_audio_rotary_tables(real, imaginary, 1, 8, proportional);
        const auto start = proportional ? 4U : 2U;
        const std::vector<float> input { 1, 2, 3, 4, 5, 6, 7, 8 };
        auto expected       = input;
        expected[0]         = input[0] * .5f - input[start] * .75f;
        expected[1]         = input[1] * .25f + input[start + 1] * .5f;
        expected[start]     = input[start] * .5f + input[0] * .75f;
        expected[start + 1] = input[start + 1] * .25f - input[1] * .5f;
        for (size_t channel = 0; channel < input.size(); ++channel)
        {
            const auto paired = channel < 2                             ? start + channel :
                                channel >= start && channel < start + 2 ? channel - start :
                                                                          channel;
            assert(input[channel] * real[channel] + input[paired] * imaginary[channel] == expected[channel]);
        }
    }
    generation_modes();
    lfm3_generation_modes();
    sampling();
    waveform();
    frontend();
    lfm3_frontend();
    planner_serialization();
    generated_audio_validation();
    std::cout << "Audio generation and waveform checks passed\n";
}
