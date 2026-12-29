#include "AudioTestUtils.hpp"
#include "RuntimeTestUtils.hpp"
#include "Utils.hpp"
#include "WhisperModel.hpp"

#include <cctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <sima_lmm/AudioModel.hpp>
#include <stdexcept>
#include <thread>

using namespace simaai::llima;

namespace
{
    void require(bool condition, const char* message)
    {
        if (!condition) { throw std::runtime_error(message); }
    }
    std::string normalize(const std::string& text)
    {
        std::string result;
        for (unsigned char c : text)
        {
            if (std::isalnum(c)) { result += static_cast<char>(std::tolower(c)); }
            else if (std::isspace(c) && !result.empty() && result.back() != ' ') { result += ' '; }
        }
        if (!result.empty() && result.back() == ' ') { result.pop_back(); }
        return result;
    }


} // namespace

// Model-backed consumer of the installed public API; fixtures are prepared before CTest.
int main(int argc, char** argv)
{
    try
    {
        if (argc != 3 && argc != 4)
        {
            throw std::invalid_argument("Usage: sima_lmm_audio_model_test BUNDLE INPUT_16K_F32 [ASR_TRANSCRIPT]");
        }
        const auto bytes = std::filesystem::file_size(argv[2]);
        require(bytes && bytes % sizeof(float) == 0, "Invalid PCM fixture");
        std::vector<float> pcm(bytes / sizeof(float));
        std::ifstream input(argv[2], std::ios::binary);
        require(bool(input.read(reinterpret_cast<char*>(pcm.data()), bytes)), "Cannot read PCM fixture");
        auto owner  = std::make_unique<AudioModel>(argv[1]);
        auto& model = *owner;
        std::vector<float> tts_audio;
        const auto& info = model.get_info();
        require(info.max_input_samples >= pcm.size() && info.input_sample_rate == 16000
                    && info.output_sample_rate == 24000,
                "Invalid model metadata");
        AudioRequest request;
        request.pcm            = pcm;
        request.max_new_tokens = 512;
        std::vector<float> reference;
        AudioCallbacks callbacks;
        callbacks.pcm = [&](std::span<const float> samples) {
            reference.insert(reference.end(), samples.begin(), samples.end());
            return true;
        };
        const auto first = model.generate(request, callbacks);
        require(first.stop_reason == AudioStopReason::EndOfSequence && !first.text.empty()
                    && first.samples == reference.size() && first.samples > 0 && first.first_pcm_ms.has_value(),
                "Speech generation did not complete");

        audio_test::check_audio(reference);
        require(first.ttft_visible_ms.has_value(), "Speech reply produced no visible text callback");
        auto print_timing = [&](const char* state, const AudioResult& result) {
            std::cout << "S2S " << state << ": input_seconds=" << pcm.size() / 16000.
                      << "; timer=generate_before_encoding; first_visible_text_ms=" << *result.ttft_visible_ms
                      << "; first_pcm_ms=" << *result.first_pcm_ms << '\n';
        };
        print_timing("first_request", first);

        std::stop_source cancellation;
        request.stop             = cancellation.get_token();
        bool rejected_reentry    = false;
        bool rejected_concurrent = false;
        callbacks.text           = [&](const std::string&) {
            try
            {
                model.generate(request);
            }
            catch (const std::logic_error&)
            {
                rejected_reentry = true;
            }
            std::jthread concurrent([&] {
                try
                {
                    model.generate(request);
                }
                catch (const std::logic_error&)
                {
                    rejected_concurrent = true;
                }
            });
            concurrent.join();
            cancellation.request_stop();
            return true;
        };
        require(model.generate(request, callbacks).stop_reason == AudioStopReason::Cancelled && rejected_reentry
                    && rejected_concurrent,
                "Callback cancellation or concurrent-call rejection failed");
        require(model.generate(request).stop_reason == AudioStopReason::Cancelled,
                "Pre-cancelled request was not cancelled");

        request.stop   = {};
        callbacks.text = [](const std::string&) {
            return false;
        };
        require(model.generate(request, callbacks).stop_reason == AudioStopReason::CallbackStopped,
                "Callback stop was not reported");
        callbacks.text = [](const std::string&) -> bool {
            throw std::runtime_error("consumer failure");
        };
        bool propagated = false;
        try
        {
            model.generate(request, callbacks);
        }
        catch (const std::runtime_error& exception)
        {
            propagated = std::string(exception.what()) == "consumer failure";
        }
        require(propagated, "Callback exception was not propagated");

        std::vector<float> repeated;
        callbacks.text = {};
        callbacks.pcm  = [&](std::span<const float> samples) {
            repeated.insert(repeated.end(), samples.begin(), samples.end());
            return true;
        };
        const auto second = model.generate(request, callbacks);
        require(second.stop_reason == first.stop_reason && second.text == first.text && repeated == reference,
                "Request state or sampling seed leaked after cancellation/failure");
        require(second.ttft_visible_ms.has_value() && second.first_pcm_ms.has_value(), "Missing warm request timings");
        print_timing("warm_after_recovery", second);

        if (argc == 4)
        {
            AudioRequest asr;
            asr.task              = AudioTask::Asr;
            asr.pcm               = pcm;
            const auto transcript = model.generate(asr);
            std::cout << "ASR: " << transcript.text << '\n';
            require(transcript.stop_reason == AudioStopReason::EndOfSequence && transcript.samples == 0
                        && normalize(transcript.text) == normalize(argv[3]),
                    "ASR did not match the pinned transcript");
            AudioRequest tts;
            tts.task           = AudioTask::Tts;
            tts.text           = "Two plus four equals six. Have a nice day.";
            tts.max_new_tokens = 512;
            repeated.clear();
            const auto spoken = model.generate(tts, callbacks);
            require(spoken.stop_reason == AudioStopReason::EndOfSequence && spoken.samples == repeated.size()
                        && spoken.first_pcm_ms.has_value(),
                    "TTS did not finish naturally");
            audio_test::check_audio(repeated);
            tts_audio = repeated;
            std::cout << "TTS: " << spoken.samples << " samples; first PCM " << *spoken.first_pcm_ms << " ms\n";
        }

        std::vector<float> invalid_pcm { std::numeric_limits<float>::quiet_NaN() };
        request.pcm   = invalid_pcm;
        bool rejected = false;
        try
        {
            model.generate(request);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected, "Nonfinite PCM was accepted");
        request.pcm  = {};
        request.text = std::string(32768, 'a');
        rejected     = false;
        try
        {
            model.generate(request);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        require(rejected, "Prompt exceeded the compiled context");
        if (!tts_audio.empty())
        {
            owner.reset();
            const auto verifier_path = test::resolve_model_dir("SIMA_TEST_LLIMA_ASR_MODEL", test::DefaultAsrModelName,
                                                               "TTS speech verifier", "devkit/whisper_config.json");
            set_sample_audio_file_name(test::resolve_asset("why_is_the_sky_blue.wav"));
            WhisperModel verifier(verifier_path);
            const auto wav          = audio_test::open_tts_wav(tts_audio);
            const auto verification = verifier.run_model("/proc/self/fd/" + std::to_string(fileno(wav.get())), "en");
            audio_test::check_tts_sentences(verification.text);
            std::cout << "Independent Whisper TTS check: " << verification.text << '\n';
        }
        std::cout << "Public audio API passed: natural EOS, repeatable PCM, cancellation, callback stop/exception, "
                     "concurrent-call rejection and input validation.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}
