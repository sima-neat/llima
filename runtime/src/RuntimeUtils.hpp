#pragma once

// Private helpers shared by the runtime components.

#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>


namespace simaai::llima
{

    // FFTW shares planner state across models. Executing an existing plan needs no planner lock.
    inline std::mutex& get_fftw_planner_mutex()
    {
        static std::mutex s_mutex;
        return s_mutex;
    }

    // Locks a model's request mutex to change `settings`; throws instead of waiting for a request.
    inline std::unique_lock<std::mutex> acquire_idle_lock(std::mutex& mutex, std::string_view settings)
    {
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock.owns_lock()) { throw std::logic_error(std::string(settings) + " cannot change during a request"); }
        return lock;
    }

} // namespace simaai::llima
