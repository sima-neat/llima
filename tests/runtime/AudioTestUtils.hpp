#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace audio_test
{
    // Use Whisper's file frontend for its existing 24-to-16-kHz resampling.
    inline std::shared_ptr<FILE> open_tts_wav(const std::vector<float>& samples)
    {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        if (samples.size() > (std::numeric_limits<uint32_t>::max() - 36) / sizeof(float))
        {
            throw std::runtime_error("TTS waveform exceeds WAV capacity");
        }
        auto* handle = std::tmpfile();
        if (!handle) { throw std::runtime_error("Cannot create TTS verification input"); }
        const std::shared_ptr<FILE> file(handle, &std::fclose);
        auto write = [&](const void* data, size_t bytes) {
            if (std::fwrite(data, 1, bytes, file.get()) != bytes)
            {
                throw std::runtime_error("Cannot write TTS verification input");
            }
        };
        auto integer = [&](uint32_t value, size_t bytes) {
            std::array<uint8_t, 4> encoded {};
            for (size_t index = 0; index < bytes; ++index) { encoded[index] = (value >> (8 * index)) & 0xff; }
            write(encoded.data(), bytes);
        };
        const auto bytes = static_cast<uint32_t>(samples.size() * sizeof(float));
        write("RIFF", 4);
        integer(36 + bytes, 4);
        write("WAVEfmt ", 8);
        integer(16, 4);
        integer(3, 2);
        integer(1, 2);
        integer(24000, 4);
        integer(24000 * sizeof(float), 4);
        integer(sizeof(float), 2);
        integer(8 * sizeof(float), 2);
        write("data", 4);
        integer(bytes, 4);
        write(samples.data(), bytes);
        if (std::fflush(file.get()) != 0) { throw std::runtime_error("Cannot flush TTS verification input"); }
        std::rewind(file.get());
        return file;
    }

    inline void check_tts_sentences(std::string transcript)
    {
        for (auto& character : transcript)
        {
            const auto value = static_cast<unsigned char>(character);
            character        = std::isalnum(value) ? static_cast<char>(std::tolower(value)) : ' ';
        }
        std::istringstream input(transcript);
        std::string normalized, word;
        while (input >> word)
        {
            if (word == "2") { word = "two"; }
            else if (word == "4") { word = "four"; }
            else if (word == "6") { word = "six"; }
            normalized += word + ' ';
        }
        if (normalized.find("two plus four equals six ") == std::string::npos
            || normalized.find("have a nice day ") == std::string::npos)
        {
            throw std::runtime_error("TTS did not speak both expected sentences: " + transcript);
        }
    }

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
