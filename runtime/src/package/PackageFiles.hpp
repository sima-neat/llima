#pragma once

#include <string_view>

#include <cnpy.h>

#include "FileProvider.hpp"

namespace simaai::llima
{

    // Reads a package .npy file into memory, then lets the provider drop its local copy.
    inline cnpy::NpyArray load_npy(FileProvider& files, std::string_view name)
    {
        auto array = cnpy::npy_load(files.get_path(name));
        files.release(name);
        return array;
    }

} // namespace simaai::llima
