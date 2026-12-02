#include "language/speculative/EagleHelpers.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{

    using simaai::llima::eagle_helpers::AdvanceTreeBeams;
    using simaai::llima::eagle_helpers::EagleTreeMask;
    using simaai::llima::eagle_helpers::GrowTreeMask;

    void CheckParentIndices()
    {
        std::vector<int32_t>              beam_indices { 0, 1 };
        std::vector<std::vector<int32_t>> parents { { 0 } };

        AdvanceTreeBeams(beam_indices, { 3, 1 }, 2, 0, parents);
        AdvanceTreeBeams(beam_indices, { 2, 0 }, 2, 1, parents);
        AdvanceTreeBeams(beam_indices, { 1, 3 }, 2, 2, parents);

        const std::vector<std::vector<int32_t>> expected { { 0 }, { 1, 2 }, { 6, 4 }, { 9, 7 } };
        if (parents != expected || beam_indices != std::vector<int32_t> { 1, 3 })
        {
            throw std::runtime_error("EAGLE3 parents did not follow the selected beams");
        }
    }

    void CheckMaskGrowth()
    {
        const std::vector<std::vector<float>> identity_rows { { 1, 0 }, { 0, 1 } };
        const EagleTreeMask                   identity { .Data = { { identity_rows } } };

        const auto                            first = GrowTreeMask(identity, identity, std::array<int32_t, 2> { 1, 1 });
        const std::vector<std::vector<float>> first_rows { { 0, 1, 1, 0 }, { 0, 1, 0, 1 } };
        if (first.Data != EagleTreeMask { .Data = { { first_rows } } }.Data)
        {
            throw std::runtime_error("EAGLE3 mask did not retain the shared parent row");
        }

        const auto                            second = GrowTreeMask(first, identity, std::array<int32_t, 2> { 1, 0 });
        const std::vector<std::vector<float>> second_rows { { 0, 1, 0, 1, 1, 0 }, { 0, 1, 1, 0, 0, 1 } };
        if (second.Data != EagleTreeMask { .Data = { { second_rows } } }.Data)
        {
            throw std::runtime_error("EAGLE3 mask did not follow the reordered beams");
        }
    }

} // namespace

int main()
{
    try
    {
        CheckParentIndices();
        CheckMaskGrowth();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
