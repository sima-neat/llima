#include "language/speculative/EagleHelpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{

    using simaai::llima::eagle_helpers::advance_tree_beams;
    using simaai::llima::eagle_helpers::EagleTreeMask;
    using simaai::llima::eagle_helpers::grow_tree_mask;

    void check_parent_indices()
    {
        std::vector<int32_t>              beam_indices { 0, 1 };
        std::vector<std::vector<int32_t>> parents { { 0 } };

        advance_tree_beams(beam_indices, { 3, 1 }, 2, 0, parents);
        advance_tree_beams(beam_indices, { 2, 0 }, 2, 1, parents);
        advance_tree_beams(beam_indices, { 1, 3 }, 2, 2, parents);

        const std::vector<std::vector<int32_t>> expected { { 0 }, { 1, 2 }, { 6, 4 }, { 9, 7 } };
        if (parents != expected || beam_indices != std::vector<int32_t> { 1, 3 })
        {
            throw std::runtime_error("EAGLE3 parents did not follow the selected beams");
        }
    }

    void check_mask_growth()
    {
        const std::vector<std::vector<float>> identity_rows { { 1, 0 }, { 0, 1 } };
        const EagleTreeMask                   identity { .data = { { identity_rows } } };

        const auto                            first = grow_tree_mask(identity, identity, std::array<int32_t, 2> { 1, 1 });
        const std::vector<std::vector<float>> first_rows { { 0, 1, 1, 0 }, { 0, 1, 0, 1 } };
        if (first.data != EagleTreeMask { .data = { { first_rows } } }.data)
        {
            throw std::runtime_error("EAGLE3 mask did not retain the shared parent row");
        }

        const auto                            second = grow_tree_mask(first, identity, std::array<int32_t, 2> { 1, 0 });
        const std::vector<std::vector<float>> second_rows { { 0, 1, 0, 1, 1, 0 }, { 0, 1, 1, 0, 0, 1 } };
        if (second.data != EagleTreeMask { .data = { { second_rows } } }.data)
        {
            throw std::runtime_error("EAGLE3 mask did not follow the reordered beams");
        }
    }

} // namespace

int main()
{
    try
    {
        check_parent_indices();
        check_mask_growth();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
