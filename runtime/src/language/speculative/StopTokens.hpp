#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace simaai::llima
{

    // Match ordinary decoding: keep tokens before the first stop token, or only that stop token when
    // it comes first. Speculative paths emit the stop token, and EAGLE-3 can accept tokens after it.
    inline void trim_at_stop_token(std::vector<uint32_t>& token_ids, const std::set<uint32_t>& stop_token_ids)
    {
        const auto stop = std::find_if(token_ids.begin(), token_ids.end(),
                                       [&](uint32_t token) { return stop_token_ids.contains(token); });
        if (stop != token_ids.end()) { token_ids.erase(stop == token_ids.begin() ? stop + 1 : stop, token_ids.end()); }
    }

} // namespace simaai::llima
