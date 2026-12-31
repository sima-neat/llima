#pragma once

// Expert records of a MoE package: one fixed-size record per (layer, expert) holding the expert
// template's relocatable sections (sima_lmm.host.expert_templates.records writes them). The
// package carries the record index of each token width (expert_files/n<N>/index.json). Resident
// packages carry the records too (expert_files/layer_<L>.bin); streamed packages read them from
// their expert source.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::llima
{

    // Identifies one routed expert, and so one record.
    struct ExpertKey
    {
        uint32_t layer                          = 0;
        uint32_t expert                         = 0;
        bool operator==(const ExpertKey&) const = default;
    };

    // One relocatable section inside an expert record.
    struct ExpertSection
    {
        std::string name;
        uint64_t offset = 0;
        uint64_t size   = 0;
    };

    // Record layout of one token width's expert template.
    struct ExpertIndex
    {
        uint32_t num_layers  = 0;
        uint32_t num_experts = 0;
        uint64_t record_size = 0;
        std::vector<ExpertSection> sections; // relocation port order
        // The template's LoRA sections (offset 0): not part of the records; an adapter fills them per
        // (layer, expert), and they read zeros otherwise.
        std::vector<ExpertSection> adapter_sections;

        // Parses an index document (the content of index.json); dir names it in errors.
        static ExpertIndex parse(std::string_view json, const std::string& dir);
    };

} // namespace simaai::llima
