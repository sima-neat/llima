#include "mla/RelocationLayout.hpp"
#include "TestSupport.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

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

        // One program's sections straddle two slabs; an oversized section and the section after it open slabs.
        const std::vector<size_t> straddling { 30000, 30000, 30000, small_slab + 1, 100 };
        const auto two = pack_relocation_sections(straddling, small_slab);
        validate(two, straddling, small_slab);
        const std::vector<std::pair<size_t, size_t>> expected { { 0, 0 }, { 0, 32768 }, { 1, 0 }, { 2, 0 }, { 3, 0 } };
        for (size_t i = 0; i < expected.size(); ++i)
        {
            require(two.placements[i].slab == expected[i].first && two.placements[i].offset == expected[i].second,
                    "Sections straddling a slab boundary are misplaced");
        }

        // A heap that cannot allocate more than 1 MiB at once still takes the sections in smaller slabs.
        constexpr size_t largest_free = size_t { 1 } << 20;
        std::vector<size_t> attempts;
        const auto fragmented = allocate_relocation_layout(lengths, [&](const RelocationLayout& candidate) {
            attempts.push_back(candidate.slab_sizes.size());
            for (const auto size : candidate.slab_sizes)
            {
                if (size > largest_free) { throw std::runtime_error("Failed to allocate buffer"); }
            }
        });
        validate(fragmented, lengths, largest_free);
        require(attempts.size() > 1 && attempts.front() == 1, "Allocation was not first tried in one slab");
        require(fragmented.slab_sizes.size() == attempts.back(), "The returned layout is not the allocated one");
        require(allocate_relocation_layout(lengths, [](const RelocationLayout&) {}).slab_sizes.size() == 1,
                "A heap with room was not used for one slab");
        size_t last_slab_count = 0;
        require_throws<std::runtime_error>(
            [&] {
                allocate_relocation_layout(straddling, [&](const RelocationLayout& candidate) {
                    last_slab_count = candidate.slab_sizes.size();
                    throw std::runtime_error("Failed to allocate buffer");
                });
            },
            "A heap without room for single sections was accepted");
        require(last_slab_count == straddling.size(), "Allocation stopped before trying one section per slab");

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
