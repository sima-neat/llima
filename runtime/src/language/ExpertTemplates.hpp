#pragma once

// MoE experts on relocatable expert templates. One template ELF per token width runs every expert;
// an instance of the template runs an expert once its relocation is bound to the expert's record in
// MLA memory. The package carries the record index of each width (expert_files/n<N>/index.json).
// How the records are placed (ExpertPlacement):
// - resident: the package carries the records of each layer back to back (expert_files/layer_<L>.bin,
//   written by llima-compile). Each (width, layer, expert) gets its own instance, bound once at load
//   to that expert's record. The template reads the expert's routing weight from a buffer the host
//   fills after the router (upload_weights).
// - streamed: the records stay in an expert source (language/streamed_moe). Each width gets a pool of
//   instances (create_pool), which StreamedMoe binds to the records it reads into its cache
//   (bind_record), rebinding an instance when its cache entry receives another expert.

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
#include "language/ExpertRecords.hpp"
#include "language/LanguageModel.hpp"
#include "mla/RelocationLayout.hpp"

namespace simaai::llima
{

    class FileProvider;

    // Where a MoE package's expert records live while it runs.
    enum class ExpertPlacement
    {
        Resident, // every record in MLA memory, one bound instance per (width, layer, expert)
        Streamed, // records read on demand into a cache, instance pools bound to cache entries
    };

    class ExpertTemplates
    {
    public:

        // Reads and checks the record index of every compiled width. Streamed placement rejects
        // templates with LoRA ports: an adapter's expert sections are bound per (layer, expert), which
        // a pool instance serving any expert cannot keep.
        ExpertTemplates(LanguageModel& model, FileProvider& files, ExpertPlacement placement);

        [[nodiscard]] ExpertPlacement get_placement() const { return placement_; }
        [[nodiscard]] const ExpertIndex& get_index(uint16_t moe_nt) const { return indexes_.at(moe_nt); }
        // The template ELF of a token width, reserved at the first call.
        const std::filesystem::path& get_template_elf(uint16_t moe_nt);

        // Streamed placement: count instances of the width's template with the given IO bindings (jobs
        // override them), owned here and destroyed with the templates. Once per width.
        std::vector<MlaModelWithBuffer>& create_pool(uint16_t moe_nt,
                                                     uint32_t count,
                                                     const std::vector<MlaBufferSlice>& ifms,
                                                     const std::vector<MlaBufferSlice>& ofms);
        // Binds an instance of the width's template to the record at offset in slab: each section of the
        // width's index at offset + its record offset. Replaces the instance's previous binding; no queued or
        // running job may use the instance.
        void bind_record(uint16_t moe_nt, MlaModelWithBuffer& instance, MlaBuffer& slab, uint64_t offset) const;
        // Allocates slabs from heap for sections of the given lengths (allocate_relocation_slabs: 4 KiB
        // aligned, slabs up to RelocationSlabBytes, halved on a fragmented heap), appending them to slabs
        // named prefix<n>. until_full returns the sections placed when the heap is full instead of throwing.
        static RelocationLayout allocate_slabs(const std::vector<size_t>& lengths,
                                               const char* heap,
                                               bool until_full,
                                               std::vector<std::unique_ptr<MlaBuffer>>& slabs,
                                               const std::string& prefix);

        // Resident placement only, from here on.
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
        ExpertPlacement placement_;
        std::map<uint16_t, ExpertIndex> indexes_;
        std::map<uint16_t, std::filesystem::path> template_elfs_;
        // Bound instances, and the experts-map keys each one serves.
        std::map<InstanceKey, MlaModelWithBuffer> instances_;
        std::map<InstanceKey, std::vector<ExpertProgramKey>> users_;
        // Streamed placement: the instance pool of each width.
        std::map<uint16_t, std::vector<MlaModelWithBuffer>> pools_;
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
