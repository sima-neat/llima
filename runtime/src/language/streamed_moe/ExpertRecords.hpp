#pragma once

// Expert records of a streamed-MoE package: one fixed-size record per (layer, expert) holding the
// expert template's relocatable sections in relocation port order (sima_lmm.host.expert_streaming
// writes them). The package carries the index of each token width (records_dir/n<N>/index.json);
// the records themselves are read from the expert source (the host expert server over PCIe, or
// per-layer record files on the card's NVMe).

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::llima
{

    // Identifies one routed expert.
    struct ExpertKey
    {
        uint32_t layer                          = 0;
        uint32_t expert                         = 0;
        bool operator==(const ExpertKey&) const = default;
    };

    // One relocatable section inside a record.
    struct ExpertSection
    {
        std::string name;
        uint64_t offset = 0;
        uint64_t size   = 0;
    };

    // Record layout of one token width's expert template.
    struct ExpertIndex
    {
        std::filesystem::path dir;
        uint32_t num_layers  = 0;
        uint32_t num_experts = 0;
        uint64_t record_size = 0;
        std::vector<ExpertSection> sections; // relocation port order

        // Parses an index document (the content of index.json); dir is recorded only.
        static ExpertIndex parse(std::string_view json, const std::filesystem::path& dir);
    };

} // namespace simaai::llima
