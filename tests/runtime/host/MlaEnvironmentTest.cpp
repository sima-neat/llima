#include "MlaModel.hpp"
#include <cassert>
#include <cstdlib>
#include <thread>
#include <vector>

namespace simaai::llima
{
    struct MlaModelTestAccess
    {
        static bool profiling() { return MlaModelWithBuffer::s_profile; }
    };
} // namespace simaai::llima

int main()
{
    using namespace simaai::llima;
    setenv("SIMA_LLIMA_RUN_PROFILE", "1", 1);
    MlaModelWithBuffer::read_env_vars();
    assert(MlaModelTestAccess::profiling());
    setenv("SIMA_LLIMA_RUN_PROFILE", "0", 1);
    std::vector<std::thread> threads;
    for (size_t index = 0; index < 16; ++index)
    {
        threads.emplace_back([] {
            for (size_t step = 0; step < 100; ++step)
            {
                MlaModelWithBuffer::read_env_vars();
                assert(MlaModelTestAccess::profiling());
            }
        });
    }
    for (auto& thread : threads) { thread.join(); }
}
