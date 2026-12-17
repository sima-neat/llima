#pragma once

// The model configuration files of a package directory, which holds exactly one model.
#include "FileProvider.hpp"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace simaai::llima
{

    // The model configurations a package's devkit/ may hold; a package directory holds exactly one.
    inline constexpr std::array<std::string_view, 3> ModelConfigNames = { "devkit/vlm_config.json",
                                                                          "devkit/vla_config.json",
                                                                          "devkit/whisper_config.json" };

    // Refuses a package directory that holds the configurations of more than one model (one model
    // compiled into another's directory): no loader picks one of them silently.
    inline void check_one_model(FileProvider& files)
    {
        std::string present;
        size_t count = 0;
        for (const auto name : ModelConfigNames)
        {
            if (files.exists(name)) { present += (count++ == 0 ? "" : " and ") + std::string(name); }
        }
        if (count > 1)
        {
            throw std::runtime_error(present
                                     + " are in one package directory; a package directory holds one "
                                       "model: compile each model into its own empty output directory");
        }
    }

} // namespace simaai::llima
