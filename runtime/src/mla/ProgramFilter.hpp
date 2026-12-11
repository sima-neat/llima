#pragma once
// Selects MLA programs by name for a debug path (SIMA_LLIMA_RUN_SAVE_INOUT_FILTER).
#include <algorithm>
#include <string_view>

namespace simaai::llima
{

    // Whether `filter`, comma-separated parts of program names, selects `program` (a program's ELF file name
    // without its extension): one part found in the name selects it. An empty filter selects every program;
    // empty parts select nothing.
    inline bool program_selected(std::string_view filter, std::string_view program)
    {
        if (filter.empty()) { return true; }
        for (size_t begin = 0; begin <= filter.size();)
        {
            const auto end  = std::min(filter.find(',', begin), filter.size());
            const auto part = filter.substr(begin, end - begin);
            if (!part.empty() && program.find(part) != std::string_view::npos) { return true; }
            begin = end + 1;
        }
        return false;
    }

} // namespace simaai::llima
