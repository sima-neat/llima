#include <exception>
#include <iostream>
#include <vector>

#include "MlaModel.hpp"

template <typename T_Type>
void Expect(T_Type condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

// A path that does not exist must be registrable (deferred pull): the ctor
// reserves it; presence is enforced later at load time, not at construction.
void TestCtorToleratesAbsentPath()
{
    const std::filesystem::path absent = "/tmp/does_not_exist_llima/elf_files/x.elf";
    bool                        threw  = false;
    try
    {
        simaai::llima::MlaModelWithBuffer m(absent, {}, {});
    }
    catch (const std::exception&)
    {
        threw = true;
    }
    Expect(!threw, "MLAModelWithBuffer must register an absent path without throwing");
}

int main()
{
    using simaai::llima::ConnectMlaRt;
    using simaai::llima::DisconnectMlaRt;

    try
    {
        ConnectMlaRt({});
        ConnectMlaRt({});
        DisconnectMlaRt();

        ConnectMlaRt({});
        DisconnectMlaRt();

        // Test that the constructor tolerates absent paths (deferred pull).
        TestCtorToleratesAbsentPath();
    }
    catch (const std::exception& error)
    {
        std::cerr << "MLA-RT lifecycle test failed: " << error.what() << '\n';
        try
        {
            DisconnectMlaRt();
        }
        catch (...)
        {
        }
        return 1;
    }

    std::cout << "MLA-RT lifecycle test passed\n";
    return 0;
}
