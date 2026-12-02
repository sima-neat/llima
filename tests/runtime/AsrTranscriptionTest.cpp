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
#include "Setup.hpp"
#include "WhisperModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_ASR_MODEL";

    static_assert(requires(simaai::llima::WhisperModel& model, const std::filesystem::path& audio, std::span<const float> pcm) {
        model.RunModel(audio, {});
        model.RunModelFromPcm(pcm, 16000, {});
    });

    std::string NormalizeTranscript(const std::string& value)
    {
        std::string normalized;
        bool        pending_space = false;
        for (const unsigned char character : value)
        {
            if (std::isalnum(character))
            {
                if (pending_space && !normalized.empty())
                {
                    normalized.push_back(' ');
                }
                normalized.push_back(static_cast<char>(std::tolower(character)));
                pending_space = false;
            }
            else if (std::isspace(character) || std::ispunct(character))
            {
                pending_space = true;
            }
        }
        return normalized;
    }

} // namespace

int main()
{
    bool connected = false;
    try
    {
        const std::filesystem::path model_dir =
            simaai::llima::test::ResolveModelDir(
                ModelEnv,
                simaai::llima::test::DefaultAsrModelName,
                "LLiMa ASR",
                "devkit/whisper_config.json");
        const std::filesystem::path audio =
            simaai::llima::test::ResolveAsset("why_is_the_sky_blue.wav");
        std::cout << "LLIMA_ASR model_dir=" << model_dir << '\n';
        std::cout << "LLIMA_ASR audio=" << audio << '\n';

        simaai::llima::Connect(
            {},
            "/tmp/sima_lmm_asr_transcription_test.log",
            spdlog::level::info);
        connected = true;

        simaai::llima::WhisperModel::TranscriptionResult result;
        {
            auto first = std::make_unique<simaai::llima::WhisperModel>(model_dir);
            result     = first->RunModel(audio, "auto");
            std::stop_source stop;
            stop.request_stop();
            const simaai::llima::TranscriptionOptions pre_cancelled { .Stop = stop.get_token() };
            const auto                                file_cancelled = first->Transcribe(audio / "missing.wav", pre_cancelled);
            const auto                                pcm_cancelled  = first->TranscribeFromPcm({}, 0, pre_cancelled);
            if (file_cancelled.Finish != simaai::llima::FinishReason::Cancelled || pcm_cancelled.Finish != simaai::llima::FinishReason::Cancelled || !file_cancelled.Text.empty() || !pcm_cancelled.Text.empty())
            {
                throw std::runtime_error("Cancelled ASR request processed its audio or reported completion");
            }
            try
            {
                first->RunModel(audio, "invalid_language");
                throw std::logic_error("Invalid ASR language was accepted");
            }
            catch (const std::runtime_error&)
            {}
            first->WaitForStreamerCompletion();
            if (first->RunModel(audio, "auto").Text != result.Text)
            {
                throw std::runtime_error("ASR exception recovery changed transcription");
            }
            auto        survivor          = std::make_unique<simaai::llima::WhisperModel>(model_dir);
            unsigned    default_callbacks = 0;
            std::string streamed, nested_transcript;
            bool        stream_ended = false;
            first->SetTextCallback([&](const std::string&, bool, bool) { ++default_callbacks; });
            simaai::llima::TranscriptionOptions options;
            options.Language       = "auto";
            options.Callbacks.Text = [&](const std::string& chunk, bool done, bool) {
                streamed += chunk;
                stream_ended = done;
            };
            options.Callbacks.Info = [&](const std::string& key, double) {
                // Keep later tokens queued until the first model releases the MLA transaction.
                if (key == "ttft")
                {
                    nested_transcript = survivor->RunModel(audio, "auto").Text;
                }
            };
            const auto transcription = first->Transcribe(audio, options);
            if (default_callbacks || !stream_ended || streamed != result.Text || transcription.Text != streamed || nested_transcript != result.Text)
            {
                throw std::runtime_error("ASR streaming and final transcripts differ");
            }
            first->RunModel(audio, "auto");
            if (!default_callbacks)
            {
                throw std::runtime_error("ASR request callback leaked into defaults");
            }
            options.Callbacks.Info = [](const std::string& key, double) {
                if (key == "ttft")
                {
                    throw std::runtime_error("Intentional ASR callback failure");
                }
            };
            bool callback_failed = false;
            try
            {
                first->Transcribe(audio, options);
            }
            catch (const std::runtime_error&)
            {
                callback_failed = true;
            }
            if (!callback_failed || first->RunModel(audio, "auto").Text != result.Text)
            {
                throw std::runtime_error("ASR callback failure/recovery failed");
            }
            options.Callbacks.Info = {};
            options.Callbacks.Text = [&](const std::string&, bool done, bool) {
                if (done)
                {
                    first->StopModel();
                }
            };
            if (first->Transcribe(audio, options).Finish != simaai::llima::FinishReason::Cancelled)
            {
                throw std::runtime_error("ASR terminal callback cancellation was lost");
            }
            first->SetTextCallback([](const std::string&, bool, bool) {});
            std::vector<float> silence(16000);
            const auto         pcm = first->RunModelFromPcm(silence, 16000, "en");
            first.reset();
            if (survivor->RunModelFromPcm(silence, 16000, "en").Text != pcm.Text)
            {
                throw std::runtime_error("ASR PCM or shared-program lifetime changed transcription");
            }
            if (survivor->RunModel(audio, "auto").Text != result.Text)
            {
                throw std::runtime_error("Releasing one ASR wrapper corrupted the survivor");
            }
        }

        simaai::llima::Disconnect();
        connected = false;

        const std::string transcript = NormalizeTranscript(result.Text);
        std::cout << "LLIMA_ASR text=" << result.Text << '\n';
        std::cout << "LLIMA_ASR language=" << result.Language << '\n';
        if (transcript.find("why is the sky blue") == std::string::npos)
        {
            throw std::runtime_error("Unexpected ASR transcript: " + result.Text);
        }
        if (result.Language != "en")
        {
            throw std::runtime_error("Unexpected ASR language: " + result.Language);
        }
        if (!std::isfinite(result.NoSpeechProb)
            || result.NoSpeechProb < 0.0F
            || result.NoSpeechProb > 1.0F)
        {
            throw std::runtime_error("ASR no_speech_prob is invalid");
        }
        if (!result.AvgLogprob.has_value() || !std::isfinite(*result.AvgLogprob))
        {
            throw std::runtime_error("ASR avg_logprob is invalid");
        }
    }
    catch (const std::exception& error)
    {
        if (connected)
        {
            try
            {
                simaai::llima::Disconnect();
            }
            catch (...)
            {
            }
        }
        std::cerr << "ASR transcription test failed: " << error.what() << '\n';
        return 1;
    }

    std::cout << "ASR transcription test passed\n";
    return 0;
}
