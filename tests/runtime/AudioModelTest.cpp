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
} // namespace

// Manual model-backed check, also built as a consumer of installed core/dev packages.
int main(int argc, char** argv)
{
    try
    {
        if (argc != 3) { throw std::invalid_argument("Usage: sima_lmm_audio_model_test BUNDLE INPUT_16K_F32"); }
        const auto bytes = std::filesystem::file_size(argv[2]);
        require(bytes && bytes % sizeof(float) == 0, "Invalid PCM fixture");
        std::vector<float> pcm(bytes / sizeof(float));
        std::ifstream input(argv[2], std::ios::binary);
        require(bool(input.read(reinterpret_cast<char*>(pcm.data()), bytes)), "Cannot read PCM fixture");
        AudioModel model(argv[1]);
        const auto& info = model.get_info();
        require(info.max_input_samples >= pcm.size() && info.input_sample_rate == 16000
                    && info.output_sample_rate == 24000,
                "Invalid model metadata");
        AudioRequest request;
        request.pcm = pcm;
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
