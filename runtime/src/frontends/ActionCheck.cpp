#include "frontends/ActionCheck.hpp"

#include <utility>

#include "action/PolicyRun.hpp"

namespace simaai::llima
{

    ActionCheck::ActionCheck(std::filesystem::path model_path) : model_path_(std::move(model_path)) {}

    int ActionCheck::run(size_t repeat) const
    {
        return action::run_policy_check(model_path_, repeat);
    }

} // namespace simaai::llima
