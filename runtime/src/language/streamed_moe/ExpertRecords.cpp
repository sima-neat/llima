#include "language/streamed_moe/ExpertRecords.hpp"

#include <stdexcept>

#include <fmt/format.h>
#include <fmt/std.h>
#include <nlohmann/json.hpp>

namespace simaai::llima
{

    ExpertIndex ExpertIndex::parse(std::string_view json, const std::filesystem::path& dir)
    {
        const auto doc = nlohmann::json::parse(json);
        if (doc.value("format", std::string {}) != "sima-llima-expert-records/1")
        {
            throw std::runtime_error(fmt::format("Unsupported expert record format in {}", dir));
        }
        ExpertIndex index;
        index.dir            = dir;
        index.num_layers     = doc.at("num_layers").get<uint32_t>();
        index.num_experts    = doc.at("num_experts").get<uint32_t>();
        index.record_size    = doc.at("record_size").get<uint64_t>();
        const auto alignment = doc.value("section_alignment", uint64_t { 4096 });
        for (const auto& section : doc.at("sections"))
        {
            index.sections.push_back({ section.at("name").get<std::string>(), section.at("offset").get<uint64_t>(),
                                       section.at("size").get<uint64_t>() });
        }
        if (index.num_layers == 0 || index.num_experts == 0 || index.sections.empty())
        {
            throw std::runtime_error(fmt::format("Expert record index in {} describes no records", dir));
        }
        if (index.record_size == 0 || alignment == 0 || index.record_size % alignment != 0)
        {
            throw std::runtime_error(
                fmt::format("Expert record size in {} is not a positive multiple of its alignment", dir));
        }
        for (const auto& section : index.sections)
        {
            if (section.size == 0 || section.offset % alignment != 0 || section.offset > index.record_size
                || section.size > index.record_size - section.offset)
            {
                throw std::runtime_error(fmt::format(
                    "Expert record section {} in {} is misaligned or outside the record", section.name, dir));
            }
        }
        return index;
    }

} // namespace simaai::llima
