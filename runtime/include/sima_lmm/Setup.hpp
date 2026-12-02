#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "Export.hpp"


namespace simaai::llima
{

    SIMA_LLIMA_EXPORT void SetLogLevel(spdlog::level::level_enum log_level);

    SIMA_LLIMA_EXPORT void InitializeDefaultSampleFiles();

    SIMA_LLIMA_EXPORT void Connect(
        const std::vector<std::string>& mla_rt_args,
        const std::filesystem::path&    log_file_name = "run.log",
        const spdlog::level::level_enum log_level     = spdlog::level::warn);


    SIMA_LLIMA_EXPORT void Disconnect();


} // namespace simaai::llima
