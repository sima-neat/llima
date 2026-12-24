#include "mla/ElfPortOrder.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using simaai::llima::check_elf_port_lengths;
    using simaai::llima::read_elf_port_order;
    using simaai::llima::register_checked_program;

    void require(bool condition, const char* message)
    {
        if (!condition) { throw std::runtime_error(message); }
    }

    template <typename T_Callable>
    void require_throws(T_Callable&& f, const char* message)
    {
        try
        {
            f();
        }
        catch (const std::runtime_error&)
        {
            return;
        }
        throw std::runtime_error(message);
    }

    struct Section
    {
        std::string name;
        uint64_t bytes; // The descriptor's leading size field.
    };

    // A minimal ELF64 little-endian file: null section, the given sections in order (40-byte
    // descriptors), then .shstrtab.
    std::vector<std::byte> make_elf(const std::vector<Section>& sections)
    {
        std::string names(1, '\0');
        std::vector<uint32_t> name_at;
        for (const auto& s : sections)
        {
            name_at.push_back(static_cast<uint32_t>(names.size()));
            names += s.name + '\0';
        }
        const uint32_t shstrtab_name = static_cast<uint32_t>(names.size());
        names += std::string(".shstrtab") + '\0';

        std::vector<std::byte> elf(64);
        const char ident[] = { 0x7f, 'E', 'L', 'F', 2, 1, 1 };
        std::memcpy(elf.data(), ident, sizeof(ident));
        auto put = [&](size_t at, auto value) {
            std::memcpy(elf.data() + at, &value, sizeof(value));
        };
        std::vector<uint64_t> data_at;
        for (const auto& s : sections)
        {
            data_at.push_back(elf.size());
            elf.resize(elf.size() + 40);
            put(data_at.back(), s.bytes);
        }
        const uint64_t names_at = elf.size();
        elf.resize(elf.size() + names.size());
        std::memcpy(elf.data() + names_at, names.data(), names.size());
        const uint64_t shoff = elf.size();
        const uint16_t shnum = static_cast<uint16_t>(sections.size() + 2);
        elf.resize(elf.size() + 64 * shnum);
        put(0x28, shoff);
        put(0x3A, uint16_t { 64 });
        put(0x3C, shnum);
        put(0x3E, static_cast<uint16_t>(shnum - 1));
        for (size_t i = 0; i < sections.size(); ++i)
        {
            const size_t header = shoff + 64 * (i + 1);
            put(header, name_at[i]);
            put(header + 0x18, data_at[i]);
            put(header + 0x20, uint64_t { 40 });
        }
        const size_t header = shoff + 64 * (shnum - 1);
        put(header, shstrtab_name);
        put(header + 0x18, names_at);
        put(header + 0x20, static_cast<uint64_t>(names.size()));
        return elf;
    }

    // Ports named as the toolchain emits them: section names sorted as strings.
    std::vector<Section> sorted_ports(const char* kind, uint32_t count, uint64_t base_bytes)
    {
        std::vector<std::string> numbers;
        for (uint32_t i = 0; i < count; ++i) { numbers.push_back(std::to_string(i)); }
        std::sort(numbers.begin(), numbers.end());
        std::vector<Section> sections;
        for (const auto& n : numbers)
        {
            const std::string prefix =
                std::string("data.") + kind + ".persistent." + (kind[0] == 'i' ? "input_" : "output_");
            sections.push_back({ prefix + n + "/MLA_0/t_" + n + ".b0", base_bytes + std::stoul(n) });
        }
        return sections;
    }

    void test_twelve_ports()
    {
        auto sections      = sorted_ports("ifm", 12, 1000);
        const auto outputs = sorted_ports("ofm", 12, 2000);
        sections.insert(sections.begin() + 3, { "text", 7 });
        sections.insert(sections.end(), outputs.begin(), outputs.end());
        const auto elf   = make_elf(sections);
        const auto order = read_elf_port_order(elf, "twelve");
        // The same ELF read from a file (only its headers, names and descriptors).
        const auto path = std::filesystem::temp_directory_path() / "sima_lmm_elf_port_order_test.elf";
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(elf.data()), static_cast<std::streamsize>(elf.size()));
        const auto from_file = read_elf_port_order(path);
        std::filesystem::remove(path);
        require(from_file.ifms == order.ifms && from_file.ofm_bytes == order.ofm_bytes, "ELF read from a file");
        const std::vector<uint32_t> expected { 0, 1, 10, 11, 2, 3, 4, 5, 6, 7, 8, 9 };
        require(order.ifms == expected && order.ofms == expected, "12 ports in string-sorted section order");
        require(order.ifm_bytes[2] == 1010 && order.ofm_bytes[4] == 2002, "Descriptor sizes per binding position");
        std::vector<int> ifm_lengths;
        std::vector<int> ofm_lengths;
        for (const auto port : expected)
        {
            ifm_lengths.push_back(static_cast<int>(1000 + port));
            ofm_lengths.push_back(static_cast<int>(2000 + port));
        }
        check_elf_port_lengths(order, ifm_lengths, ofm_lengths, "twelve");
        // Sizes in logical order, as a caller that assumed numeric order would see them.
        std::vector<int> numeric(12);
        for (int i = 0; i < 12; ++i) { numeric[i] = 1000 + i; }
        require_throws([&] { check_elf_port_lengths(order, numeric, ofm_lengths, "twelve"); },
                       "Sizes that disagree with MLA-RT were accepted");
        ifm_lengths.pop_back();
        require_throws([&] { check_elf_port_lengths(order, ifm_lengths, ofm_lengths, "twelve"); },
                       "A port count that disagrees with MLA-RT was accepted");
    }

    void test_few_ports()
    {
        auto sections      = sorted_ports("ifm", 3, 10);
        const auto outputs = sorted_ports("ofm", 2, 20);
        sections.insert(sections.end(), outputs.begin(), outputs.end());
        const auto order = read_elf_port_order(make_elf(sections), "few");
        require(order.ifms == std::vector<uint32_t> { 0, 1, 2 } && order.ofms == std::vector<uint32_t> { 0, 1 },
                "Fewer than ten ports bind in identity order");
    }

    void test_unnamed_and_inconsistent()
    {
        const auto unnamed = read_elf_port_order(make_elf({ { ".text", 1 }, { "data.weights", 2 } }), "unnamed");
        require(!unnamed.is_named() && unnamed.ifms.empty(), "An ELF without port names keeps caller order");
        check_elf_port_lengths(unnamed, std::vector<int> { 5 }, std::vector<int> { 6 }, "unnamed");

        auto gap    = sorted_ports("ifm", 3, 10);
        gap[1].name = "data.ifm.persistent.input_7/MLA_0/x.b0";
        require_throws([&] { read_elf_port_order(make_elf(gap), "gap"); }, "Port numbers with a gap were accepted");
        auto twice = sorted_ports("ifm", 3, 10);
        twice.push_back(twice.front());
        require_throws([&] { read_elf_port_order(make_elf(twice), "twice"); }, "A port named twice was accepted");
        std::vector<std::byte> junk(100);
        require_throws([&] { read_elf_port_order(junk, "junk"); }, "A non-ELF file was accepted");
        auto truncated = make_elf(sorted_ports("ifm", 2, 10));
        truncated.resize(truncated.size() - 70);
        require_throws([&] { read_elf_port_order(truncated, "truncated"); }, "A truncated ELF was accepted");
    }

    // A program as MLA-RT reports it after loading.
    struct FakeProgram
    {
        std::vector<int> ifms;
        std::vector<int> ofms;
        // NOLINTNEXTLINE(readability-identifier-naming): MLA-RT's method name
        [[nodiscard]] const std::vector<int>& ifmLengths() const { return ifms; }
        // NOLINTNEXTLINE(readability-identifier-naming): MLA-RT's method name
        [[nodiscard]] const std::vector<int>& ofmLengths() const { return ofms; }
    };

    // A loader registers a program only after its port order checks: a failed check leaves nothing registered.
    void test_register_checked()
    {
        auto sections      = sorted_ports("ifm", 2, 10);
        const auto outputs = sorted_ports("ofm", 1, 20);
        sections.insert(sections.end(), outputs.begin(), outputs.end());
        const auto elf  = make_elf(sections);
        const auto path = std::filesystem::temp_directory_path() / "sima_lmm_elf_port_order_register.elf";
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(elf.data()), static_cast<std::streamsize>(elf.size()));
        std::unique_ptr<FakeProgram> slot;
        simaai::llima::ElfPortOrder order;
        require_throws(
            [&] {
                register_checked_program(path, std::make_unique<FakeProgram>(FakeProgram { { 10, 99 }, { 20 } }), slot,
                                         order);
            },
            "A program whose sizes disagree with its ELF was registered");
        require(!slot && !order.is_named(), "A failed port-order check left the program registered");
        register_checked_program(path, std::make_unique<FakeProgram>(FakeProgram { { 10, 11 }, { 20 } }), slot, order);
        std::filesystem::remove(path);
        require(slot && order.ifms == std::vector<uint32_t> { 0, 1 } && order.ofms == std::vector<uint32_t> { 0 },
                "A program whose ELF agrees is registered with its port order");
    }

} // namespace

int main()
{
    try
    {
        test_twelve_ports();
        test_few_ports();
        test_unnamed_and_inconsistent();
        test_register_checked();
    }
    catch (const std::exception& error)
    {
        std::cerr << "ELF_PORT_ORDER result=FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "ELF_PORT_ORDER result=PASS\n";
    return 0;
}
