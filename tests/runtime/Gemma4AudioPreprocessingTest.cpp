#include <algorithm>
#include <array>
#include <iostream>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "vlm/AudioPreprocessing.hpp"

int main()
{
    using namespace simaai::llima;
    try
    {
        DiskFileProvider files(test::resolve_model_dir("SIMA_TEST_LLIMA_AUDIO_MODEL",
                                                       "Gemma-4-E2B-it-GPTQ-Multimodal-a16w4", "Gemma audio",
                                                       "devkit/audio_preprocessor_config.json"));
        AudioModelConfig config;
        config.max_tokens = 2;
        Gemma4AudioPreprocessor frontend(config, files);
        ArrayXf samples(801);
        for (int i = 0; i < samples.size(); ++i) { samples[i] = ((i * 37) % 127 - 63) / 128.0f; }

        // Gemma4AudioFeatureExtractor([samples], sampling_rate=16000), sampled across the mel spectrum.
        constexpr std::array bins               = { 0, 16, 55, 91, 127 };
        constexpr float expected[][bins.size()] = {
            { -6.907755f, -0.463320f, 0.428628f, 0.870695f, 1.370343f },
            { -6.907755f, -0.942230f, 1.083649f, 0.562098f, 1.569835f },
            { -6.907755f, -0.980650f, 1.074259f, 0.473363f, 1.477854f },
            { -6.907755f, -0.961568f, 1.077412f, 0.516322f, 1.517947f },
            { -6.907755f, -0.940869f, 1.085783f, 0.579885f, 1.590442f },
        };
        for (const int length : { 800, 801 })
        {
            const auto audio          = frontend.preprocess(samples.head(length));
            const size_t valid_frames = length == 800 ? 4 : 5;
            test::require(audio.num_tokens == (length == 800 ? 1U : 2U), "Wrong number of audio tokens");
            test::require(audio.features.size() == config.num_frames() * 128
                              && audio.mask.size() == config.num_frames(),
                          "Wrong padded audio shape");
            for (size_t frame = 0; frame < audio.mask.size(); ++frame)
            {
                test::require(float(audio.mask[frame]) == (frame < valid_frames ? 1.0f : 0.0f), "Wrong frame mask");
                if (frame >= valid_frames) { continue; }
                for (size_t i = 0; i < bins.size(); ++i)
                {
                    test::require(audio.features[frame * 128 + bins[i]] == Eigen::bfloat16(expected[frame][i]),
                                  "Mel feature differs from Transformers");
                }
            }
            test::require(std::all_of(audio.features.begin() + valid_frames * 128, audio.features.end(),
                                      [](auto value) { return float(value) == 0.0f; }),
                          "Nonzero padded features");
        }
        // Two audio tokens cover eight 160-sample hops.
        test::require(frontend.preprocess(ArrayXf::Zero(1280)).num_tokens == 2, "Rejected audio at capacity");
        test::require_throws<std::invalid_argument>([&] { frontend.preprocess(ArrayXf::Zero(1281)); },
                                                    "Accepted oversized audio");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
