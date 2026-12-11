#include "mla/ElfPortOrder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>

#include <fmt/format.h>
#include <fmt/ranges.h>


namespace simaai::llima
{

    namespace
    {
        constexpr std::string_view IfmPrefix = "data.ifm.persistent.input_";
        constexpr std::string_view OfmPrefix = "data.ofm.persistent.output_";

        // Reads byte ranges of an ELF held in memory or in a file (only the headers, the section
        // names and the port descriptors are read; program ELFs carry their weights).
        class Source
        {
        public:

            Source(std::span<const std::byte> bytes, std::string_view program) :
                bytes_(bytes), size_(bytes.size()), program_(program)
            {}
            Source(std::ifstream& file, uint64_t size, std::string_view program) :
                file_(&file), size_(size), program_(program)
            {}

            void read(uint64_t offset, void* out, uint64_t count) const
            {
                if (offset > size_ || size_ - offset < count)
                {
                    throw std::runtime_error(fmt::format("{}: truncated ELF (read of {} bytes at {} of {})", program_,
                                                         count, offset, size_));
                }
                if (!file_)
                {
                    std::memcpy(out, bytes_.data() + offset, count);
                    return;
                }
                file_->seekg(static_cast<std::streamoff>(offset));
                file_->read(static_cast<char*>(out), static_cast<std::streamsize>(count));
                if (!*file_) { throw std::runtime_error(fmt::format("{}: cannot read the ELF", program_)); }
            }

            template <typename T_Value>
            T_Value get(uint64_t offset) const
            {
                T_Value value;
                read(offset, &value, sizeof(T_Value));
                return value;
            }

            [[nodiscard]] uint64_t size() const { return size_; }
            [[nodiscard]] std::string_view program() const { return program_; }

        private:

            std::span<const std::byte> bytes_;
            std::ifstream* file_ = nullptr;
            uint64_t size_;
            std::string_view program_;
        };

        // The N of "<prefix>N/..." or "<prefix>N"; nothing for other names.
        std::optional<uint32_t> port_number(std::string_view name, std::string_view prefix)
        {
            if (!name.starts_with(prefix)) { return std::nullopt; }
            name.remove_prefix(prefix.size());
            const auto end    = name.find('/');
            const auto digits = name.substr(0, end);
            if (digits.empty() || digits.size() > 6
                || !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
            {
                return std::nullopt;
            }
            return static_cast<uint32_t>(std::stoul(std::string(digits)));
        }

        void check_numbers(const std::vector<uint32_t>& ports, const char* kind, std::string_view program)
        {
            std::vector<uint32_t> sorted = ports;
            std::sort(sorted.begin(), sorted.end());
            for (size_t i = 0; i < sorted.size(); ++i)
            {
                if (sorted[i] != i)
                {
                    throw std::runtime_error(fmt::format("{}: the ELF's {} ports are not exactly 0..{} (found {})",
                                                         program, kind, ports.size() - 1, fmt::join(ports, ",")));
                }
            }
        }
    } // namespace


    namespace
    {
        ElfPortOrder read_port_order(const Source& elf)
        {
            const auto program = elf.program();
            std::array<char, 6> ident {};
            if (elf.size() < 64) { throw std::runtime_error(fmt::format("{}: not an ELF file", program)); }
            elf.read(0, ident.data(), ident.size());
            if (std::memcmp(ident.data(),
                            "\x7f"
                            "ELF",
                            4)
                != 0)
            {
                throw std::runtime_error(fmt::format("{}: not an ELF file", program));
            }
            if (ident[4] != 2 || ident[5] != 1)
            {
                throw std::runtime_error(
                    fmt::format("{}: only little-endian ELF64 MLA programs are supported", program));
            }
            const auto shoff     = elf.get<uint64_t>(0x28);
            const auto shentsize = elf.get<uint16_t>(0x3A);
            const auto shnum     = elf.get<uint16_t>(0x3C);
            const auto shstrndx  = elf.get<uint16_t>(0x3E);
            if (shentsize < 64 || shstrndx >= shnum)
            {
                throw std::runtime_error(fmt::format("{}: malformed ELF section table", program));
            }
            const auto header = [&](uint32_t index) {
                return shoff + static_cast<uint64_t>(index) * shentsize;
            };
            const auto names_offset = elf.get<uint64_t>(header(shstrndx) + 0x18);
            const auto names_size   = elf.get<uint64_t>(header(shstrndx) + 0x20);
            if (names_offset > elf.size() || elf.size() - names_offset < names_size || names_size > (64u << 20))
            {
                throw std::runtime_error(fmt::format("{}: malformed ELF section names", program));
            }
            std::string name_table(names_size, '\0');
            elf.read(names_offset, name_table.data(), names_size);
            const std::string_view names(name_table);

            ElfPortOrder order;
            for (uint32_t index = 0; index < shnum; ++index)
            {
                const auto name_at = elf.get<uint32_t>(header(index));
                if (name_at >= names.size()) { continue; }
                const auto end  = names.find('\0', name_at);
                const auto name = names.substr(name_at, end == std::string_view::npos ? end : end - name_at);
                const auto ifm  = port_number(name, IfmPrefix);
                const auto ofm  = port_number(name, OfmPrefix);
                if (!ifm && !ofm) { continue; }
                // A port section is a descriptor that starts with the port's byte size.
                const auto offset = elf.get<uint64_t>(header(index) + 0x18);
                const auto size   = elf.get<uint64_t>(header(index) + 0x20);
                if (size < sizeof(uint64_t))
                {
                    throw std::runtime_error(fmt::format("{}: port section {} has no size", program, name));
                }
                const auto bytes = elf.get<uint64_t>(offset);
                if (ifm)
                {
                    order.ifms.push_back(*ifm);
                    order.ifm_bytes.push_back(bytes);
                }
                else
                {
                    order.ofms.push_back(*ofm);
                    order.ofm_bytes.push_back(bytes);
                }
            }
            check_numbers(order.ifms, "input", program);
            check_numbers(order.ofms, "output", program);
            return order;
        }
    } // namespace


    ElfPortOrder read_elf_port_order(std::span<const std::byte> elf, std::string_view program)
    {
        return read_port_order(Source(elf, program));
    }


    ElfPortOrder read_elf_port_order(const std::filesystem::path& path)
    {
        const auto program = path.string();
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) { throw std::runtime_error(fmt::format("{}: cannot read the ELF", program)); }
        const auto size = static_cast<uint64_t>(file.tellg());
        return read_port_order(Source(file, size, program));
    }


    void check_elf_port_lengths(const ElfPortOrder& order,
                                std::span<const int> ifm_lengths,
                                std::span<const int> ofm_lengths,
                                std::string_view program)
    {
        if (!order.is_named()) { return; }
        for (const auto& [kind, bytes, lengths] : { std::tuple { "IFM", &order.ifm_bytes, ifm_lengths },
                                                    std::tuple { "OFM", &order.ofm_bytes, ofm_lengths } })
        {
            if (bytes->size() != lengths.size())
            {
                throw std::runtime_error(fmt::format("{}: the ELF names {} {} ports, MLA-RT reports {}", program,
                                                     bytes->size(), kind, lengths.size()));
            }
            for (size_t i = 0; i < lengths.size(); ++i)
            {
                if (lengths[i] < 0 || static_cast<uint64_t>(lengths[i]) != (*bytes)[i])
                {
                    throw std::runtime_error(fmt::format("{}: {} binding {} is {} bytes in the ELF, {} in MLA-RT",
                                                         program, kind, i, (*bytes)[i], lengths[i]));
                }
            }
        }
    }

    bool has_optional_ports(std::string_view program,
                            size_t bound_ifms,
                            size_t bound_ofms,
                            const OptionalPorts& optional,
                            size_t ifms,
                            size_t ofms)
    {
        if (optional.ifms.size() > bound_ifms || optional.ofms.size() > bound_ofms)
        {
            throw std::invalid_argument(fmt::format("{}: more optional ports than bound ports", program));
        }
        const size_t without_ifms = bound_ifms - optional.ifms.size();
        const size_t without_ofms = bound_ofms - optional.ofms.size();
        if (ifms == bound_ifms && ofms == bound_ofms) { return true; }
        if (ifms == without_ifms && ofms == without_ofms) { return false; }
        throw std::runtime_error(fmt::format("{}: the program has {} inputs and {} outputs; it is bound with {} inputs "
                                             "and {} outputs, or {} and {} without its optional ports",
                                             program, ifms, ofms, bound_ifms, bound_ofms, without_ifms, without_ofms));
    }

} // namespace simaai::llima
