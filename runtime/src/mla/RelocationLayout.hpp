#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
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

    // Places sections in order and allocates their slabs one at a time: allocate(bytes) returns whether it
    // allocated the next slab. When a slab fails, as on a fragmented heap, the slab size halves for the
    // remaining sections, so the slabs already allocated are kept and only the tail goes to smaller ones.
    // When a slab holding a single section fails, throws, or with until_full returns the sections placed so
    // far (placements.size() < lengths.size()).
    template <class T_Allocate>
    RelocationLayout
    allocate_relocation_slabs(const std::vector<size_t>& lengths, T_Allocate allocate, bool until_full = false)
    {
        RelocationLayout layout;
        layout.placements.reserve(lengths.size());
        size_t slab_bytes = RelocationSlabBytes;
        size_t next       = 0;
        while (next < lengths.size())
        {
            std::vector<size_t> offsets;
            size_t size = 0;
            for (size_t i = next; i < lengths.size(); ++i)
            {
                if (lengths[i] == 0) { throw std::invalid_argument("Relocation sections must not be empty"); }
                const size_t offset = (size + RelocationAlignment - 1) / RelocationAlignment * RelocationAlignment;
                if (!offsets.empty() && (offset > slab_bytes || lengths[i] > slab_bytes - offset)) { break; }
                offsets.push_back(offset);
                size = offset + lengths[i];
            }
            if (!allocate(size))
            {
                if (offsets.size() == 1)
                {
                    if (until_full) { return layout; }
                    throw std::runtime_error("Could not allocate a relocation slab of " + std::to_string(size)
                                             + " bytes");
                }
                slab_bytes = std::max(slab_bytes / 2, RelocationAlignment);
                continue;
            }
            for (const auto offset : offsets) { layout.placements.push_back({ layout.slab_sizes.size(), offset }); }
            layout.slab_sizes.push_back(size);
            next += offsets.size();
        }
        return layout;
    }

    // Throws unless RelocationAlignment is a multiple of the alignment each relocatable section of an MLA ELF
    // declares.
    inline void check_relocation_alignment(const std::filesystem::path& elf)
    {
        std::ifstream file(elf, std::ios::binary);
        const auto read = [&](void* data, size_t bytes, uint64_t offset) {
            file.seekg(static_cast<std::streamoff>(offset));
            file.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
            if (!file) { throw std::runtime_error("Could not read the ELF section headers of " + elf.string()); }
        };
        Elf64_Ehdr header {};
        read(&header, sizeof(header), 0);
        if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 || header.e_ident[EI_CLASS] != ELFCLASS64
            || header.e_ident[EI_DATA] != ELFDATA2LSB || header.e_shentsize != sizeof(Elf64_Shdr)
            || header.e_shstrndx >= header.e_shnum)
        {
            throw std::runtime_error("Not a little-endian 64-bit ELF with section names: " + elf.string());
        }
        std::vector<Elf64_Shdr> sections(header.e_shnum);
        read(sections.data(), sections.size() * sizeof(Elf64_Shdr), header.e_shoff);
        std::string names(sections[header.e_shstrndx].sh_size, '\0');
        read(names.data(), names.size(), sections[header.e_shstrndx].sh_offset);
        constexpr std::string_view prefix = "data.reloc.";
        for (const auto& section : sections)
        {
            if (section.sh_name < names.size() && names.compare(section.sh_name, prefix.size(), prefix) == 0
                && section.sh_addralign > 1 && RelocationAlignment % section.sh_addralign != 0)
            {
                const std::string name = names.c_str() + section.sh_name;
                throw std::invalid_argument(elf.filename().string() + " section " + name + " needs "
                                            + std::to_string(section.sh_addralign)
                                            + "-byte alignment; LoRA sections are aligned to "
                                            + std::to_string(RelocationAlignment) + " bytes");
            }
        }
    }

    // Issues update() unless desired is known to be applied. A failed update can leave either relocation in
    // effect, so the next call issues the update again, even for the relocation that was active before.
    template <class T_Relocation, class T_Update>
    void apply_relocation(std::shared_ptr<const T_Relocation>& active,
                          bool& unknown,
                          const std::shared_ptr<const T_Relocation>& desired,
                          T_Update update)
    {
        if (!unknown && active == desired) { return; }
        unknown = true;
        update();
        active  = desired;
        unknown = false;
    }

} // namespace simaai::llima
