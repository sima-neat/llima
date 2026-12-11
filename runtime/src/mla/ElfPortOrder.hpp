#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>


namespace simaai::llima
{

    // The order in which MLA-RT binds a program's feature maps. MLA-RT binds IFMs and OFMs in the
    // order of their ELF sections (data.ifm.persistent.input_<N>/..., data.ofm.persistent.output_<N>/...),
    // and the toolchain emits those sections sorted as strings: input_10 comes before input_2. Callers
    // bind by the logical port N, so a program with more than ten ports needs this map.
    struct ElfPortOrder
    {
        // Per MLA-RT binding position, the logical port bound there; empty when the ELF names no ports.
        std::vector<uint32_t> ifms;
        std::vector<uint32_t> ofms;
        // Per MLA-RT binding position, the byte size the port's descriptor declares.
        std::vector<uint64_t> ifm_bytes;
        std::vector<uint64_t> ofm_bytes;

        [[nodiscard]] bool is_named() const { return !ifms.empty() || !ofms.empty(); }
    };

    // Reads the port sections of an ELF64 little-endian MLA program in section order. Throws, naming
    // `program`, when the ELF is malformed or its port numbers are not exactly 0..n-1.
    ElfPortOrder read_elf_port_order(std::span<const std::byte> elf, std::string_view program);
    ElfPortOrder read_elf_port_order(const std::filesystem::path& path);

    // Checks the ELF's ports against the lengths MLA-RT reports for the loaded program (counts and
    // byte sizes per binding position). Throws, naming `program`, on any difference.
    void check_elf_port_lengths(const ElfPortOrder& order,
                                std::span<const int> ifm_lengths,
                                std::span<const int> ofm_lengths,
                                std::string_view program);

    // Ports a caller binds that a program may be compiled without: either the program has every bound
    // port, or it lacks all of these (inputs and outputs together). Logical port numbers.
    struct OptionalPorts
    {
        std::vector<uint8_t> ifms;
        std::vector<uint8_t> ofms;

        [[nodiscard]] bool empty() const { return ifms.empty() && ofms.empty(); }
    };

    // Whether the program, compiled with `ifms` inputs and `ofms` outputs, has the optional ports. Throws,
    // naming `program` and both port counts it accepts, when it has neither form.
    bool has_optional_ports(std::string_view program,
                            size_t bound_ifms,
                            size_t bound_ofms,
                            const OptionalPorts& optional,
                            size_t ifms,
                            size_t ofms);

    // Removes the optional ports from a caller's port list (the later ports move down).
    template <typename T_Port>
    void drop_optional_ports(std::vector<T_Port>& ports, const std::vector<uint8_t>& optional)
    {
        std::vector<T_Port> kept;
        kept.reserve(ports.size());
        for (size_t i = 0; i < ports.size(); ++i)
        {
            if (std::find(optional.begin(), optional.end(), i) == optional.end()) { kept.push_back(ports[i]); }
        }
        ports.swap(kept);
    }

    // Registers `program`, which MLA-RT loaded from the ELF at `path`, in `slot` with its port order in
    // `order_slot`, after reading the order and checking it against the program (check_elf_port_lengths). A failed
    // check throws before either slot changes, so the program is released with `program` and nothing is
    // registered. `T_Program` reports its lengths as MLA-RT does (ifmLengths(), ofmLengths()).
    template <class T_Program>
    void register_checked_program(const std::filesystem::path& path,
                                  std::unique_ptr<T_Program> program,
                                  std::unique_ptr<T_Program>& slot,
                                  ElfPortOrder& order_slot)
    {
        auto order = read_elf_port_order(path);
        check_elf_port_lengths(order, program->ifmLengths(), program->ofmLengths(), path.string());
        order_slot = std::move(order);
        slot       = std::move(program);
    }

} // namespace simaai::llima
