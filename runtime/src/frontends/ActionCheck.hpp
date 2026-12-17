#pragma once

// `llima run` for an action model: replays the package's recorded requests (fixtures/) on the device,
// compares the actions with the floating-point policy's, judges the mean against the package's own bar,
// times the requests and prints the report (action/PolicyCheck.hpp, action/PolicyRun.hpp).
#include <cstddef>
#include <filesystem>

#include "Export.hpp"

namespace simaai::llima
{

    class SIMA_LLIMA_EXPORT ActionCheck
    {
    public:

        explicit ActionCheck(std::filesystem::path model_path);

        // Prints the report; returns action::CheckPassed, CheckFailed or CheckNotRun.
        [[nodiscard]] int run(size_t repeat) const;

    private:

        std::filesystem::path model_path_;
    };

} // namespace simaai::llima
