#include "language/LfmAudioModel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace simaai::llima;

// Save prefix/continuation hidden states for comparison across runtime versions.
// The continuation steps detect incorrect convolution or KV state after padding.
int main(int argc, char** argv)
{
    try
    {
        if (argc < 3 || argc > 6)
        {
            throw std::invalid_argument("Usage: sima_lmm_lfm2_audio_prefill_test BUNDLE OUTPUT_F32 [--serial] "
                                        "[--long-window] [--check-serial]");
        }
        bool serial = false, long_window = false, check_serial = false;
        for (int index = 3; index < argc; ++index)
        {
            const std::string_view option(argv[index]);
            if (option == "--serial") { serial = true; }
            else if (option == "--long-window") { long_window = true; }
            else if (option == "--check-serial") { check_serial = true; }
            else { throw std::invalid_argument("Unknown prefill comparison option"); }
        }
        if (serial && check_serial) { throw std::invalid_argument("--check-serial requires grouped prefill"); }
        LfmAudioModel model(argv[1]);
        std::ofstream output(argv[2], std::ios::binary);
        auto save = [&](const std::vector<float>& hidden) {
            if (hidden.size() != model.hidden_size()
                || std::any_of(hidden.begin(), hidden.end(), [](float x) { return !std::isfinite(x); }))
            {
                throw std::runtime_error("Invalid prefill hidden state");
            }
            output.write(reinterpret_cast<const char*>(hidden.data()), hidden.size() * sizeof(float));
        };
        std::vector<size_t> lengths { 2,  7,  15, 16, 17,  31,  32,  33,  43,  63,  64,
                                      65, 95, 96, 97, 127, 128, 129, 191, 192, 193, 212 };
        if (long_window) { lengths.insert(lengths.end(), { 255, 256, 257, 961, 1021 }); }
        for (size_t length : lengths)
        {
            std::vector<float> input;
            for (size_t token = 0; token < length; ++token)
            {
                auto row = model.text_embedding(100 + 37 * token);
                input.insert(input.end(), row.begin(), row.end());
            }
            auto evaluate = [&](bool one_at_a_time) {
                model.reset();
                std::vector<std::vector<float>> states;
                if (one_at_a_time)
                {
                    for (size_t token = 0; token < length; ++token)
                    {
                        model.forward(
                            std::span<const float>(input).subspan(token * model.hidden_size(), model.hidden_size()));
                    }
                    states.push_back(model.read_hidden());
                }
                else
                {
                    model.forward(input);
                    states.push_back(model.read_hidden());
                }
                for (size_t next = 0; next < 3; ++next)
                {
                    model.forward(model.text_embedding(100 + 37 * (length + next)));
                    states.push_back(model.read_hidden());
                }
                return states;
            };
            auto states = evaluate(serial);
            for (const auto& state : states) { save(state); }
            if (check_serial && states != evaluate(true))
            {
                throw std::runtime_error("Grouped prefill differs from serial execution at prefix "
                                         + std::to_string(length));
            }
        }
        output.close();
        if (!output) { throw std::runtime_error("Cannot write prefill comparison output"); }
        std::cout << "Saved " << lengths.size() * 4 << " prefix/continuation states, width=" << model.hidden_size()
                  << '\n';
        if (check_serial) { std::cout << "Grouped and serial hidden states are identical\n"; }
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
