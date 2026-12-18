#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

#include "EigenTypes.hpp"

namespace simaai::llima
{
    // Decode/resample to mono 16-kHz PCM. Return only real samples; padding belongs
    // to the model frontend. Whisper opts into truncation, while Gemma rejects it.
    ArrayXf load_audio(const std::filesystem::path& path, size_t max_samples, bool truncate = false);

    // Decode uploaded audio through the same frontend; its temporary file is
    // closed and removed before returning, including on decoding errors.
    ArrayXf load_audio(std::span<const uint8_t> data, size_t max_samples);
    std::shared_ptr<FILE> open_audio_upload(std::span<const uint8_t> data);
    std::string audio_upload_path(FILE* file);

} // namespace simaai::llima
