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
#include "Tokenizer.hpp"
#include "WhisperModel.hpp"

namespace simaai::llima
{

    struct WhisperModelTestAccess
    {
        static std::vector<uint32_t> get_decoder_prefix(const WhisperModel& model)
        {
            return model.get_decoder_prefix();
        }
    };

} // namespace simaai::llima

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
            const auto tokenizer = simaai::llima::Tokenizer::from_hf_json(model_dir / "devkit/tokenizer.json");
            const std::vector<uint32_t> start_tokens = { tokenizer->token_to_id("<|startoftranscript|>"),
                                                         tokenizer->token_to_id("<|en|>"),
                                                         tokenizer->token_to_id("<|transcribe|>"),
                                                         tokenizer->token_to_id("<|notimestamps|>") };
            survivor->transcribe(audio, {});
            if (simaai::llima::WhisperModelTestAccess::get_decoder_prefix(*survivor) != start_tokens)
            {
                throw std::runtime_error("Unprompted ASR decoder prefix is not the start sequence");
            }
            // The decoder must receive <|startofprev|>, the last 223 prompt tokens and the start sequence.
            // Long repetitive prompts make Whisper repeat them, so the transcript is not checked.
            std::string long_prompt;
            for (int i = 0; i < 40; ++i) { long_prompt += "Agenda item. "; }
            for (int i = 0; i < 100; ++i) { long_prompt += "Rayleigh scattering. "; }
            const auto long_prompt_ids = tokenizer->encode(" " + long_prompt.substr(0, long_prompt.size() - 1), false);
            std::vector<uint32_t> expected_prefix = { tokenizer->token_to_id("<|startofprev|>") };
            expected_prefix.insert(expected_prefix.end(), long_prompt_ids.end() - 223, long_prompt_ids.end());
            expected_prefix.insert(expected_prefix.end(), start_tokens.begin(), start_tokens.end());
            transcribe_prompted(long_prompt);
            if (simaai::llima::WhisperModelTestAccess::get_decoder_prefix(*survivor) != expected_prefix)
            {
                throw std::runtime_error("Long ASR prompt did not reach the decoder as the last 223 tokens");
            }
            // Whisper follows the prompt's style. With openai/whisper-small in FP32 this prompt turns
            // " Why is the sky blue?" into " why is the sky blue".
            const auto prompted_text = transcribe_prompted("hey there how are you doing today");
            std::cout << "LLIMA_ASR prompted_text=" << prompted_text << '\n';
            if (prompted_text == result.text
                || normalize_transcript(prompted_text).find("why is the sky blue") == std::string::npos)
            {
                throw std::runtime_error("Prompt did not change the ASR transcript as expected: " + prompted_text);
            }
            simaai::llima::test::require_throws<std::invalid_argument>([&] { transcribe_prompted("<|en|> sky"); },
                                                                       "ASR prompt with special tokens was accepted");
            for (const std::string invalid : { std::string { "sky \xff" }, std::string { "sky \xe2\x82" },
                                               std::string { "sky \xc0\xaf" }, std::string { "sky \xed\xa0\x80" } })
            {
                simaai::llima::test::require_throws<std::invalid_argument>(
                    [&] { transcribe_prompted(invalid); }, "ASR prompt with invalid UTF-8 was accepted");
            }
            survivor->validate_prompt("Caf\xc3\xa9 \xe2\x98\x95 \xf0\x9f\x8c\x8c");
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
