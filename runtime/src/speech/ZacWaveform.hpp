#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace simaai::llima
{
    // Two centered Hann iSTFTs, causal streaming FIR alignment, and polyphase SRC.
    class ZacWaveform
    {
    public:

        ZacWaveform(int fft0,
                    int fft1,
                    int hop,
                    std::span<const float> mixer,
                    int stride,
                    int phases,
                    int width,
                    std::span<const float> resampler);
        ~ZacWaveform();
        std::vector<float> push(std::span<const uint16_t> a, std::span<const uint16_t> b);
        std::vector<float> flush();

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace simaai::llima
