#pragma once

// MoE experts on relocatable expert templates. One template ELF per token width runs every expert:
// each (width, layer, expert) gets its own instance of the template, bound once at load to that
// expert's record in MLA memory. The template reads the expert's routing weight from a buffer the
// host fills after the router (upload_weights).
//
// The package carries the record index of each width (expert_files/n<N>/index.json) and the records
// of each layer back to back (expert_files/layer_<L>.bin), written by llima-compile.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "MlaBuffer.hpp"
#include "MlaModel.hpp"
#include "language/LanguageModel.hpp"
#include "mla/RelocationLayout.hpp"

namespace simaai::llima
{

    class FileProvider;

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

    class ExpertTemplates
    {
    public:

        ExpertTemplates(LanguageModel& model, FileProvider& files);

        // The routing-weight buffer the templates of a token width read: decode, one row per top-k
        // slot; prefill, each expert's rows back to back.
        void define_buffers(uint16_t num_tokens);
        // The expert programs of one MoE layer (the key's width runs moe_nt templates): template
        // instances in place of the per-expert models, added to the experts map after initialize.
        void define_experts(uint16_t num_tokens, uint8_t layer, uint16_t moe_nt);
        // Places record regions in slabs from heap, largest regions first, continuing where the last call
        // stopped; until_full stops at the first region the heap cannot hold instead of throwing. Once every
        // region is placed, loads the records into them.
        void place_records(const char* heap = "simaai,mla", bool until_full = false);
        // Binds each instance to its expert's record (and its LoRA sections to zeros) and adds the bound
        // instances to the experts map. After place_records.
        void initialize();
        // The runtime program index of the instance running expert of layer at width moe_nt, which a LoRA
        // adapter keys that expert's sections by; nullopt if the model has no such instance.
        [[nodiscard]] std::optional<size_t> instance_program(uint16_t moe_nt, uint8_t layer, uint16_t expert) const;
        // The sections an instance (by program index) is bound to without an adapter, by section name; null
        // for programs that are not expert-template instances. An adapter's sections replace these by name.
        [[nodiscard]] const std::map<std::string, MlaRelocBinding>* base_sections(size_t program) const;
        // Fills the templates' routing weights in place of the dense routing weights: decode reads the
        // top-k values (row 0), prefill the dense (moe_nt, num_experts) weights.
        void upload_weights(uint16_t moe_nt,
                            std::span<const Eigen::bfloat16> values,
                            std::span<const Eigen::bfloat16> dense_weights);
        // Decode IFM override of the expert in top-k slot j: its routing weight.
        [[nodiscard]] std::map<uint8_t, MlaBufferSlice>* get_slot_input(uint16_t slot) { return &slot_ifm_.at(slot); }

    private:

        using InstanceKey = std::tuple<uint16_t, uint8_t, uint16_t>; // moe_nt, layer, expert

        LanguageModel& model_;
        FileProvider& files_;
        std::map<uint16_t, ExpertIndex> indexes_;
        std::map<uint16_t, std::filesystem::path> template_elfs_;
        // Bound instances, and the experts-map keys each one serves.
        std::map<InstanceKey, MlaModelWithBuffer> instances_;
        std::map<InstanceKey, std::vector<ExpertProgramKey>> users_;
        std::vector<std::unique_ptr<MlaBuffer>> slabs_;
        // Zeros the LoRA sections of instances read when no adapter adapts their expert.
        std::unique_ptr<MlaBuffer> adapter_zero_;
        std::map<size_t, std::map<std::string, MlaRelocBinding>> base_sections_; // by program index
        // The record's regions read by any width, (offset, size) in record order, and their placements: one
        // per region of each record, layer-major, then expert, then region.
        std::vector<std::pair<uint64_t, uint64_t>> regions_;
        std::vector<RelocationPlacement> placements_;
        std::vector<size_t> order_; // placements_ indexes (record * regions + region) in placement order
        size_t placed_ = 0;         // regions of order_ placed so far
        bool loaded_   = false;     // the records are in their placed regions
        // The bindings' shared neutral (zero) relocation, allocated before the remaining records take the
        // memory left after the models load.
        std::shared_ptr<const void> zero_relocation_;
        std::vector<std::map<uint8_t, MlaBufferSlice>> slot_ifm_;
        std::vector<Eigen::bfloat16> scratch_;
        uint16_t num_experts_ = 0;
        uint16_t top_k_       = 0;

        [[nodiscard]] static std::string weights_buffer(uint16_t num_tokens);
        void load_records();
        // The index in regions_ of a width's section.
        [[nodiscard]] size_t region_of(const ExpertSection& section) const;
    };

} // namespace simaai::llima
