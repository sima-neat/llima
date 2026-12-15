#include "language/speculative/StopTokens.hpp"
#include "TestSupport.hpp"

#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using simaai::llima::trim_at_stop_token;
using simaai::llima::test::require;

namespace
{

    std::vector<uint32_t> trimmed(std::vector<uint32_t> token_ids, const std::set<uint32_t>& stop_token_ids)
    {
        trim_at_stop_token(token_ids, stop_token_ids);
        return token_ids;
    }

} // namespace

int main()
{
    try
    {
        const std::set<uint32_t> stops { 1, 106 };
        require(trimmed({ 5, 6, 7, 106 }, stops) == std::vector<uint32_t> { 5, 6, 7 },
                "A trailing stop token was returned");
        require(trimmed({ 5, 1, 7, 106, 8 }, stops) == std::vector<uint32_t> { 5 },
                "Tokens accepted after the stop token were returned");
        require(trimmed({ 5, 6, 7 }, stops) == std::vector<uint32_t> { 5, 6, 7 },
                "Output without a stop token changed");
        require(trimmed({ 106, 5 }, stops) == std::vector<uint32_t> { 106 },
                "A first stop token must be returned alone, as in ordinary decoding");
        require(trimmed({ 5, 106 }, {}).size() == 2, "An empty stop set trimmed output");
        require(trimmed({}, stops).empty(), "Empty output changed");
        std::cout << "Stop token trimming passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
