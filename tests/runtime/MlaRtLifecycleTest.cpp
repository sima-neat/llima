#include <exception>
#include <iostream>
#include <vector>

#include "MlaModel.hpp"
#include "TestSupport.hpp"

// A path that does not exist must be registrable (deferred pull): the ctor
// reserves it; presence is enforced later at load time, not at construction.
void TestCtorToleratesAbsentPath()
{
    const std::filesystem::path absent = "/tmp/does_not_exist_llima/elf_files/x.elf";
    simaai::llima::test::Require(
        !simaai::llima::test::Throws([&] { simaai::llima::MlaModelWithBuffer m(absent, {}, {}); }),
        "MLAModelWithBuffer must register an absent path without throwing");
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
