// The program-name filter of SIMA_LLIMA_RUN_SAVE_INOUT_FILTER (mla/ProgramFilter.hpp).
#include <iostream>
#include <string_view>

#include "TestSupport.hpp"
#include "mla/ProgramFilter.hpp"

using simaai::llima::program_selected;
using simaai::llima::test::require;

int main()
{
    try
    {
        require(program_selected("", "n224_layer0_linear"), "an empty filter selects every program");
        require(program_selected("layer0", "n224_layer0_linear"), "a part of the name selects it");
        require(!program_selected("layer1", "n224_layer0_linear"), "a part not in the name does not");
        require(!program_selected("Layer0", "n224_layer0_linear"), "parts are case-sensitive");
        // The documented example: two parts, either selects.
        for (const auto* program : { "n224_layer0_linear", "memory_encoder", "n224_layer3_attn" })
        {
            const bool want = std::string_view(program) != "n224_layer3_attn";
            require(program_selected("layer0_,memory_encoder", program) == want,
                    std::string("the documented example on ") + program);
        }
        require(program_selected("x,,linear", "n224_layer0_linear"), "an empty part between two is skipped");
        require(program_selected("linear,", "n224_layer0_linear"), "a trailing comma is skipped");
        require(!program_selected(",", "n224_layer0_linear") && !program_selected(",,", "memory_encoder"),
                "a filter of empty parts selects nothing");
        require(!program_selected("n224_layer0_linear_x", "n224_layer0_linear"), "a part longer than the name");
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "program filter tests passed\n";
    return 0;
}
