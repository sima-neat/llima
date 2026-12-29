#pragma once

// Settings of streamed MoE experts, parsed from the package's devkit/vlm_config.json:
//   lm_cfg.moe_cfg       what the compiled units do (the compiler writes it; must match the ELFs)
//   expert_streaming     runtime settings (sima_lmm.config.vlm_config.ExpertStreamingConfig)
// The debug group can also be set without editing the package through SIMA_LLIMA_EXPERT_DEBUG,
// a comma list of stats, verify_crc, route_dump=<file>, usage_file=<file>.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::llima
{

    // lm_cfg.moe_cfg fields of a streamed-MoE package.
    struct StreamedMoeUnits
    {
        uint16_t num_experts                     = 0;
        uint16_t num_experts_per_tok             = 0;
        bool streamed_experts                    = false;
        bool norm_topk_prob                      = false;
        bool expert_output_norm                  = false;
        uint32_t shared_expert_intermediate_size = 0;
        bool dense_split                         = false;
        std::vector<uint32_t> linear_out_proj_in_router;

        // The single-token dense branch is its own unit (moe_dense).
        [[nodiscard]] bool uses_dense_unit(uint16_t num_tokens) const
        {
            return streamed_experts && dense_split && num_tokens == 1
                   && (expert_output_norm || shared_expert_intermediate_size > 0);
        }
        [[nodiscard]] bool runs_out_proj_in_router(uint16_t num_tokens, uint32_t layer) const;
    };

    struct ExpertStreamingSettings
    {
        // Where expert records are read from.
        enum class Source
        {
            Pcie, // the PCIe host's expert server
            Nvme  // per-layer record files on the card
        };
        // The PCIe source's tuning is fixed (PcieExpertTransport.hpp).
        struct Pcie
        {
            uint32_t queue = 4;
        };
        // The NVMe source's tuning is fixed (NvmeExpertSource.hpp).
        struct Nvme
        {
            std::string records_dir; // directory of layer_<L>.bin: absolute, or relative to the package
        };
        struct Preload
        {
            uint32_t keep_free = 1500;
        };
        struct Debug
        {
            bool stats = false;
            std::string route_dump;
            bool verify_crc = false;
            std::string usage_file;
        };

        uint64_t cache_bytes       = 8'000'000'000ULL;
        uint32_t prefill_slots     = 72;
        uint32_t prefetch_topk     = 10;
        uint32_t prefetch_far_topk = 8;
        bool fixed_order           = false;
        std::string qwen35_grouped = "off";
        Source source              = Source::Pcie;
        Pcie pcie;
        Nvme nvme;
        Preload preload;
        Debug debug;
    };

    struct StreamedMoeConfig
    {
        StreamedMoeUnits units;
        ExpertStreamingSettings settings;

        // Parses a vlm_config.json document; missing settings keep their defaults, unknown ones are rejected.
        static StreamedMoeConfig parse(std::string_view vlm_config_json);
        // Applies a SIMA_LLIMA_EXPERT_DEBUG value (see the header).
        static void apply_debug_override(ExpertStreamingSettings::Debug& debug, std::string_view value);
    };

} // namespace simaai::llima
