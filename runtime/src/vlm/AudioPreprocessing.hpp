#pragma once

#include "EigenTypes.hpp"
#include "FileProvider.hpp"
#include "VlmConfig.hpp"
#include <algorithm>
#include <complex>
#include <cstdint>
#include <fftw3.h>
#include <vector>

namespace simaai::llima
{

    struct AudioInput
    {
        std::vector<Eigen::bfloat16> features;
        std::vector<Eigen::bfloat16> mask;
        uint32_t num_tokens;
    };

    class Gemma4AudioPreprocessor
    {
    public:

        Gemma4AudioPreprocessor(const AudioModelConfig& config, FileProvider& files);
        ~Gemma4AudioPreprocessor();
        Gemma4AudioPreprocessor(const Gemma4AudioPreprocessor&)            = delete;
        Gemma4AudioPreprocessor& operator=(const Gemma4AudioPreprocessor&) = delete;
        AudioInput preprocess(const ArrayXf& samples);
        size_t max_samples() const { return std::min<uint32_t>(30 * sampling_rate_, cfg_.num_frames() * hop_length_); }

    private:

        const AudioModelConfig& cfg_;
        uint32_t sampling_rate_, num_mel_bins_, frame_length_, hop_length_, fft_length_;
        ArrayXf window_;
        ArrayXXd mel_filters_;
        ArrayXd mean_, stddev_;
        double mel_floor_;
        std::vector<double> fft_input_;
        std::vector<std::complex<double>> fft_output_;
        fftw_plan fft_plan_;
    };

} // namespace simaai::llima
