#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace audio_test
{
    inline void check_audio(const std::vector<float>& samples)
    {
        if (samples.empty()) { throw std::runtime_error("Empty output audio"); }
        size_t first       = samples.size();
        size_t last        = 0;
        size_t longest_gap = 0;
        size_t gap         = 0;
        for (size_t start = 0; start < samples.size(); start += 1920)
        {
            double energy  = 0.;
            const auto end = std::min(start + 1920, samples.size());
            for (size_t i = start; i < end; ++i)
            {
                if (!std::isfinite(samples[i])) { throw std::runtime_error("Nonfinite output audio"); }
                energy += samples[i] * samples[i];
            }
            if (std::sqrt(energy / (end - start)) >= 0.001)
            {
                first       = std::min(first, start);
                last        = end;
                longest_gap = std::max(longest_gap, gap);
                gap         = 0;
            }
            else if (first != samples.size()) { gap += end - start; }
        }
        if (first >= last) { throw std::runtime_error("Output audio is silent"); }
        if (longest_gap >= 48000) { throw std::runtime_error("Internal silence exceeded two seconds"); }
        if (gap >= 48000) { throw std::runtime_error("Silent output tail exceeded two seconds"); }
    }
} // namespace audio_test
