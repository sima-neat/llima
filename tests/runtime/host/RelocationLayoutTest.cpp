#include "mla/RelocationLayout.hpp"
#include "TestSupport.hpp"

#include <iostream>
#include <stdexcept>

using namespace simaai::llima;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

namespace
{

    // Sections are aligned, ordered, non-overlapping and inside their slab; a slab exceeds slab_bytes only
    // to hold one oversized section; each slab ends at its last section.
    void validate(const RelocationLayout& layout, const std::vector<size_t>& lengths, size_t slab_bytes)
    {
        require(layout.placements.size() == lengths.size(), "Every section needs a placement");
        std::vector<size_t> ends(layout.slab_sizes.size(), 0);
        std::vector<size_t> counts(layout.slab_sizes.size(), 0);
        size_t previous = 0;
        for (size_t i = 0; i < lengths.size(); ++i)
        {
            const auto [slab, offset] = layout.placements[i];
            require(slab < layout.slab_sizes.size() && slab >= previous, "Sections are not placed in order");
            require(offset % RelocationAlignment == 0, "A section is not aligned");
            require(offset >= ends[slab], "Sections overlap");
            require(offset - ends[slab] < RelocationAlignment, "A section leaves more than alignment padding");
            ends[slab] = offset + lengths[i];
            ++counts[slab];
            previous = slab;
        }
        for (size_t slab = 0; slab < ends.size(); ++slab)
        {
            require(counts[slab] > 0 && layout.slab_sizes[slab] == ends[slab],
                    "A slab does not end at its last section");
            require(layout.slab_sizes[slab] <= slab_bytes || counts[slab] == 1, "A slab exceeds its size");
        }
    }

} // namespace

int main()
{
    try
    {
        std::vector<size_t> lengths;
        for (size_t i = 0; i < 2000; ++i)
        {
            lengths.push_back(i % 7 == 0 ? RelocationAlignment * (i % 5 + 1) : (i * 2654435761U) % 70000 + 1);
        }
        const auto layout = pack_relocation_sections(lengths);
        validate(layout, lengths, RelocationSlabBytes);
        require(layout.slab_sizes.size() == 1, "2000 sections of about 75 MB need more than one slab");

        constexpr size_t small_slab = 16 * RelocationAlignment;
        lengths.push_back(small_slab + 1);
        lengths.push_back(1);
        const auto split = pack_relocation_sections(lengths, small_slab);
        validate(split, lengths, small_slab);
        require(split.placements[lengths.size() - 2].offset == 0 && split.placements.back().offset == 0,
                "An oversized section shares its slab");

        // The slab count follows the adapter's bytes, not its section or program count.
        constexpr size_t adapter_bytes = size_t { 64 } << 20;
        for (const size_t sections : { 16, 256, 2000, 16384 })
        {
            const std::vector<size_t> equal(sections,
                                            adapter_bytes / sections / RelocationAlignment * RelocationAlignment);
            const auto packed = pack_relocation_sections(equal);
            validate(packed, equal, RelocationSlabBytes);
            require(packed.slab_sizes.size() == 1, "More sections of the same bytes added slabs");
        }
        const std::vector<size_t> large(10, size_t { 100 } << 20);
        const auto slabs = pack_relocation_sections(large);
        validate(slabs, large, RelocationSlabBytes);
        require(slabs.slab_sizes.size() == 5, "1000 MiB of 100 MiB sections need five 256 MiB slabs");

        require(pack_relocation_sections({}).slab_sizes.empty(), "An empty layout needs no slab");
        require_throws<std::invalid_argument>([] { pack_relocation_sections({ 16, 0 }); },
                                              "An empty section was accepted");
    }
    catch (const std::exception& error)
    {
        std::cerr << "Relocation layout test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "Relocation layout test passed\n";
    return 0;
}
