#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <vector>

namespace simaai::llima
{

    // Separate allocations start on a page, so packed sections start on one too.
    inline constexpr size_t RelocationAlignment = 4096;
    // A process holds about as many DMA buffers as file descriptors, so sections share large slabs.
    inline constexpr size_t RelocationSlabBytes = size_t { 256 } << 20;

    // A section's slab and byte offset in that slab.
    struct RelocationPlacement
    {
        size_t slab   = 0;
        size_t offset = 0;
    };

    // Section placements and the size of each slab.
    struct RelocationLayout
    {
        std::vector<RelocationPlacement> placements;
        std::vector<size_t> slab_sizes;
    };

    // Places sections in order at aligned offsets. A section that would cross slab_bytes starts a new
    // slab; a section larger than slab_bytes gets a slab of its own.
    inline RelocationLayout pack_relocation_sections(const std::vector<size_t>& lengths,
                                                     size_t slab_bytes = RelocationSlabBytes)
    {
        if (slab_bytes < RelocationAlignment) { throw std::invalid_argument("Relocation slabs must hold a page"); }
        RelocationLayout layout;
        layout.placements.reserve(lengths.size());
        for (const auto length : lengths)
        {
            if (length == 0) { throw std::invalid_argument("Relocation sections must not be empty"); }
            size_t offset = 0;
            bool fits     = false;
            if (!layout.slab_sizes.empty() && layout.slab_sizes.back() <= slab_bytes)
            {
                offset =
                    (layout.slab_sizes.back() + RelocationAlignment - 1) / RelocationAlignment * RelocationAlignment;
                fits = offset <= slab_bytes && length <= slab_bytes - offset;
            }
            if (!fits)
            {
                layout.slab_sizes.push_back(0);
                offset = 0;
            }
            layout.placements.push_back({ layout.slab_sizes.size() - 1, offset });
            layout.slab_sizes.back() = offset + length;
        }
        return layout;
    }

    // Packs the sections and calls allocate(layout). When allocation fails, as on a fragmented heap, halves the
    // slab size and retries, down to one section per slab.
    template <class T_Allocate>
    RelocationLayout allocate_relocation_layout(const std::vector<size_t>& lengths, T_Allocate allocate)
    {
        for (size_t slab_bytes = RelocationSlabBytes;; slab_bytes = std::max(slab_bytes / 2, RelocationAlignment))
        {
            auto layout = pack_relocation_sections(lengths, slab_bytes);
            try
            {
                allocate(layout);
                return layout;
            }
            catch (const std::exception&)
            {
                if (layout.slab_sizes.size() == lengths.size()) { throw; }
            }
        }
    }

} // namespace simaai::llima
