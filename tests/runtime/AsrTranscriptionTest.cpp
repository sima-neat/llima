#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "WhisperModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_ASR_MODEL";

    static_assert(requires(simaai::llima::WhisperModel& model,
                           const std::filesystem::path& audio,
                           std::span<const float> pcm) {
        model.run_model(audio, {});
        model.run_model_from_pcm(pcm, 16000, {});
    });

    std::string normalize_transcript(const std::string& value)
    {
        std::string normalized;
        bool pending_space = false;
        for (const unsigned char character : value)
        {
            if (std::isalnum(character))
            {
                if (pending_space && !normalized.empty()) { normalized.push_back(' '); }
                normalized.push_back(static_cast<char>(std::tolower(character)));
                pending_space = false;
            }
            else if (std::isspace(character) || std::ispunct(character)) { pending_space = true; }
        }
        return normalized;
    }

    size_t count_occurrences(const std::string& text, const std::string& phrase)
    {
        size_t count = 0;
        for (auto pos = text.find(phrase); pos != std::string::npos; pos = text.find(phrase, pos + 1)) { ++count; }
        return count;
    }

} // namespace

int main()
{
    try
    {
        const std::filesystem::path model_dir = simaai::llima::test::resolve_model_dir(
            ModelEnv, simaai::llima::test::DefaultAsrModelName, "LLiMa ASR", "devkit/whisper_config.json");
        const std::filesystem::path audio = simaai::llima::test::resolve_asset("why_is_the_sky_blue.wav");
        std::cout << "LLIMA_ASR model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_ASR audio=" << audio << '\n';

        simaai::llima::test::Connection connection("/tmp/sima_lmm_asr_transcription_test.log", spdlog::level::info);

        simaai::llima::WhisperModel::TranscriptionResult result;
        {
            auto first = std::make_unique<simaai::llima::WhisperModel>(model_dir);
            result     = first->run_model(audio, "auto");
            std::stop_source stop;
            stop.request_stop();
            const simaai::llima::TranscriptionOptions pre_cancelled { .stop = stop.get_token() };
            const auto file_cancelled = first->transcribe(audio / "missing.wav", pre_cancelled);
            const auto pcm_cancelled  = first->transcribe_from_pcm({}, 0, pre_cancelled);
            if (file_cancelled.finish != simaai::llima::FinishReason::Cancelled
                || pcm_cancelled.finish != simaai::llima::FinishReason::Cancelled || !file_cancelled.text.empty()
                || !pcm_cancelled.text.empty())
            {
                throw std::runtime_error("Cancelled ASR request processed its audio or reported completion");
            }
            simaai::llima::test::require_throws<std::runtime_error>(
                [&] { first->run_model(audio, "invalid_language"); }, "Invalid ASR language was accepted");
            first->wait_for_streamer_completion();
            if (first->run_model(audio, "auto").text != result.text)
            {
                throw std::runtime_error("ASR exception recovery changed transcription");
            }
            auto survivor              = std::make_unique<simaai::llima::WhisperModel>(model_dir);
            unsigned default_callbacks = 0;
            std::string streamed, nested_transcript;
            bool stream_ended = false;
            first->set_text_callback([&](const std::string&, bool, bool) { ++default_callbacks; });
            simaai::llima::TranscriptionOptions options;
            options.language       = "auto";
            options.callbacks.text = [&](const std::string& chunk, bool done, bool) {
                streamed += chunk;
                stream_ended = done;
            };
            options.callbacks.info = [&](const std::string& key, double) {
                // Keep later tokens queued until the first model releases the MLA transaction.
                if (key == "ttft") { nested_transcript = survivor->run_model(audio, "auto").text; }
            };
            const auto transcription = first->transcribe(audio, options);
            if (default_callbacks || !stream_ended || streamed != result.text || transcription.text != streamed
                || nested_transcript != result.text)
            {
                throw std::runtime_error("ASR streaming and final transcripts differ");
            }
            first->run_model(audio, "auto");
            if (!default_callbacks) { throw std::runtime_error("ASR request callback leaked into defaults"); }
            options.callbacks.info = [](const std::string& key, double) {
                if (key == "ttft") { throw std::runtime_error("Intentional ASR callback failure"); }
            };
            const bool callback_failed =
                simaai::llima::test::throws<std::runtime_error>([&] { first->transcribe(audio, options); });
            if (!callback_failed || first->run_model(audio, "auto").text != result.text)
            {
                throw std::runtime_error("ASR callback failure/recovery failed");
            }
            options.callbacks.info = {};
            options.callbacks.text = [&](const std::string&, bool done, bool) {
                if (done) { first->stop_model(); }
            };
            if (first->transcribe(audio, options).finish != simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("ASR terminal callback cancellation was lost");
            }
            first->set_text_callback([](const std::string&, bool, bool) {});
            std::vector<float> silence(16000);
            const auto pcm = first->run_model_from_pcm(silence, 16000, "en");
            first.reset();
            if (survivor->run_model_from_pcm(silence, 16000, "en").text != pcm.text)
            {
                throw std::runtime_error("ASR PCM or shared-program lifetime changed transcription");
            }
            if (survivor->run_model(audio, "auto").text != result.text)
            {
                throw std::runtime_error("Releasing one ASR wrapper corrupted the survivor");
            }

            const auto transcribe_prompted = [&](const std::string& prompt) {
                return survivor->transcribe(audio, simaai::llima::TranscriptionOptions { .prompt = prompt }).text;
            };
            const auto prompted_text = transcribe_prompted("Rayleigh scattering of sunlight.");
            std::cout << "LLIMA_ASR prompted_text=" << prompted_text << '\n';
            if (normalize_transcript(prompted_text).find("why is the sky blue") == std::string::npos)
            {
                throw std::runtime_error("Unexpected prompted ASR transcript: " + prompted_text);
            }
            // Both prompts exceed the token limit and share their last tokens, so truncation must give
            // identical decoder inputs. Long repetitive prompts make Whisper repeat them, so only the
            // equality is checked, not the transcript.
            std::string long_prompt;
            for (int i = 0; i < 100; ++i) { long_prompt += "Rayleigh scattering. "; }
            std::string prefixed_long_prompt;
            for (int i = 0; i < 40; ++i) { prefixed_long_prompt += "Agenda item. "; }
            prefixed_long_prompt += long_prompt;
            if (transcribe_prompted(prefixed_long_prompt) != transcribe_prompted(long_prompt))
            {
                throw std::runtime_error("ASR prompt truncation did not keep the last prompt tokens");
            }
            // The sample at 0 s and again at 31 s spans two 30 s windows.
            constexpr uint32_t sample_rate = simaai::llima::WhisperPreprocessor::SampleRate;
            const auto sample              = simaai::llima::WhisperPreprocessor(model_dir / "devkit").load_audio(audio);
            std::vector<float> long_audio(31 * sample_rate + sample.size(), 0.0F);
            std::copy_n(sample.data(), sample.size(), long_audio.begin());
            std::copy_n(sample.data(), sample.size(), long_audio.begin() + 31 * sample_rate);
            const auto long_audio_text = survivor->transcribe_from_pcm(long_audio, sample_rate, {}).text;
            const auto unconditioned_long_audio_text =
                survivor
                    ->transcribe_from_pcm(long_audio, sample_rate,
                                          simaai::llima::TranscriptionOptions { .condition_on_previous_text = false })
                    .text;
            std::cout << "LLIMA_ASR long_audio_text=" << long_audio_text << '\n';
            simaai::llima::test::require_throws<std::runtime_error>(
                [&] { survivor->transcribe_from_pcm(long_audio, sample_rate / 2, {}); },
                "ASR PCM with an unsupported sample rate was accepted");
            for (const auto& text : { long_audio_text, unconditioned_long_audio_text })
            {
                if (count_occurrences(normalize_transcript(text), "why is the sky blue") != 2)
                {
                    throw std::runtime_error("Unexpected long-form ASR transcript: " + text);
                }
            }
            simaai::llima::test::require_throws<std::invalid_argument>([&] { transcribe_prompted("<|en|> sky"); },
                                                                       "ASR prompt with special tokens was accepted");
            if (survivor->run_model(audio, "auto").text != result.text)
            {
                throw std::runtime_error("Unprompted ASR transcript changed after prompted runs");
            }
        }

        connection.close();

        const std::string transcript = normalize_transcript(result.text);
        std::cout << "LLIMA_ASR text=" << result.text << '\n';
        std::cout << "LLIMA_ASR language=" << result.language << '\n';
        if (transcript.find("why is the sky blue") == std::string::npos)
        {
            throw std::runtime_error("Unexpected ASR transcript: " + result.text);
        }
        if (result.language != "en") { throw std::runtime_error("Unexpected ASR language: " + result.language); }
        if (!std::isfinite(result.no_speech_prob) || result.no_speech_prob < 0.0F || result.no_speech_prob > 1.0F)
        {
            throw std::runtime_error("ASR no_speech_prob is invalid");
        }
        if (!result.avg_logprob.has_value() || !std::isfinite(*result.avg_logprob))
        {
            throw std::runtime_error("ASR avg_logprob is invalid");
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "ASR transcription test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "ASR transcription test passed\n";
    return 0;
}
