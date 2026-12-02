#pragma once

// Private resource, cache and workspace owners; not an installed API header.
#include "language/AttentionCache.hpp"
#include "language/EmbeddingOffload.hpp"
#include "language/LanguageModel.hpp"
#include "package/ModelResources.hpp"
#include <atomic>
#include <stdexcept>

namespace simaai::llima
{

    // Loaded adapter buffers and their per-program relocation bindings.
    // Retained by a workspace while bound to its programs.
    struct LoraAdapter
    {
        std::string                                         name;
        std::map<std::string, MlaBuffer>                    buffers;
        std::map<size_t, std::map<std::string, MlaBuffer*>> bindings; // Runtime program index -> sections.
    };

    // Shared loaded language-model data, including embeddings and original position tables.
    // Compatible model instances reuse these assets while keeping separate caches and workspaces.
    struct LanguageAssets
    {
        explicit LanguageAssets(std::shared_ptr<ModelResources<VlmConfig>> value) :
            package(std::move(value)), cfg(package->cfg) {}
        static std::shared_ptr<LanguageAssets>            acquire(const std::filesystem::path&  path,
                                                                  std::shared_ptr<FileProvider> files);
        std::shared_ptr<ModelResources<VlmConfig>>        package;
        const VlmConfig&                                  cfg;
        void                                              prepare_embeddings();
        void                                              load();
        void                                              load_per_layer_embeddings();
        bool                                              ready        = false;
        size_t                                            buffer_bytes = 0;
        std::map<std::string, std::weak_ptr<LoraAdapter>> adapters;
        std::map<std::string, MlaBuffer>                  buffers;
        std::shared_ptr<EmbeddingOffload>                 offloaded_embeddings;
        RopeTable                                         master_rope_table;
        RopeTable                                         global_freq_host; // pristine CPU copy;
        RopeTable                                         local_freq_host;
        size_t                                            per_layer_embedding_rows_per_shard = 0;
        std::vector<MlaBuffer*>                           per_layer_embedding_shards;
        std::vector<int32_t>                              d2t;
        std::vector<uint32_t>                             gemma4_token_ordering;
        eagle_helpers::EagleTreeMask                      eagle3_initial_mask;
    };

    // Draft tokens and the masks and indices needed to verify their candidate paths.
    struct EagleProposalTree
    {
        uint16_t                          start_position = 0; // Committed KV rows before this proposal tree.
        std::vector<uint32_t>             draft_tokens;
        std::vector<std::vector<int32_t>> retrieve_indices;
        eagle_helpers::EagleTreeMask      tree_mask;
        std::vector<int32_t>              tree_position_ids;
    };

    // Describes which recurrent or convolution layers to save and their state layout in memory.
    struct CheckpointLayout
    {
        // Hidden-layer indices belonging to this stateful family.
        std::vector<uint8_t> layer_indices;
        // MLA buffer name prefix; full name is `{prefix}{layer_idx}`.
        std::string buffer_name_prefix;
        // Sequence positions in one tail snapshot (e.g. conv_L_cache - 1).
        uint16_t tail_len;
        // Elements per sequence position (e.g. hidden_size).
        uint32_t num_elems;
        // Bytes per element.
        size_t elem_size;
        // Bytes per tail snapshot = tail_len * num_elems * elem_size.
        size_t tail_bytes;
        // Group prefill models output only one final state row, not per-token state history.
        bool prefill_single_output = false;
    };

    inline constexpr size_t CheckpointSlotCount = 4;

    // Immutable model-level buffer and checkpoint descriptions shared by all slots.
    struct CacheLayout
    {
        // Shape and element type used to construct one persistent buffer per slot.
        struct BufferSpec
        {
            std::vector<size_t> shape;
            std::string         dtype;
        };

        std::map<std::string, BufferSpec> buffers;
        std::vector<uint16_t>             checkpoint_boundaries;
        std::vector<CheckpointLayout>     checkpoint_layouts;
        size_t                            bytes_per_slot = 0;
    };

    // Per-layer snapshots for one state family. The immutable layout outlives every slot.
    struct RecurrentCheckpoints
    {
        explicit RecurrentCheckpoints(const CheckpointLayout& description) :
            layout(description), checkpoints(layout.layer_indices.size()) {}
        const CheckpointLayout&                                            layout;
        std::vector<std::array<std::vector<uint8_t>, CheckpointSlotCount>> checkpoints;
    };

    // Retains KV data, recurrent checkpoints and prompt-reuse information
    // between requests on one language model.
    struct SequenceCache
    {
        explicit SequenceCache(const CacheLayout& layout);
        void                             allocate();
        void                             invalidate_reuse();
        void                             reset();
        bool                             allocated = false;
        std::map<std::string, MlaBuffer> buffers;
        std::vector<uint32_t>            cached_token_ids;
        uint32_t                         cached_first_generated_token = 0;
        // Restore the prior EAGLE3 tree only when the complete prompt matches.
        EagleProposalTree                 cached_eagle3_tree;
        uint16_t                          cached_eagle3_prompt_len = 0;
        uint16_t                          kv_cache_len             = 0; // tokens in KV cache;
        std::vector<RecurrentCheckpoints> cached_states;
        // Zero marks an unused checkpoint. Checkpoint index 0 stores a stable system/tool prefix.
        std::array<uint16_t, CheckpointSlotCount> state_checkpoint_positions {};
        std::string                               image_identity;
    };

    // References one LM-head output buffer and records which vocabulary entries it covers.
    struct LanguageModel::LmHeadLogitView
    {
        MlaBuffer*     buffer;
        const uint8_t* data;
        size_t         row_bytes;
        uint32_t       vocab_begin;
        uint32_t       width;
    };

    // Reuses router/expert buffer references and CPU working arrays for one compiled token count.
    struct LanguageModel::MoeHostCache
    {
        uint16_t                num_tokens = 0;       // the moe_nt this entry serves
        MlaBuffer*              values     = nullptr; // n{nt}_router_values
        MlaBuffer*              indices    = nullptr; // n{nt}_router_indices
        MlaBuffer*              weights    = nullptr; // n{nt}_router_weights
        std::vector<MlaBuffer*> expert_out;           // top_k decode slots or num_experts prefill outputs
        // Decode only: top_k OFM overrides routing each expert into its combine slot.
        std::vector<std::map<uint8_t, MlaBufferSlice>> slot_ofm;
        // Host staging, sized once; never reallocated on the critical path.
        std::vector<Eigen::bfloat16> values_scratch;    // nt * top_k
        std::vector<int32_t>         indices_scratch;   // nt * top_k
        std::vector<Eigen::bfloat16> weights_scratch;   // nt * num_experts
        std::vector<uint8_t>         activated_scratch; // num_experts (prefill only)
    };

    // Reusable proposal, verification, mask and logit-view storage for DFlash decoding.
    struct LanguageModel::DflashScratch
    {
        std::vector<uint32_t>        draft_input_ids;
        std::vector<uint32_t>        proposals;
        std::vector<uint32_t>        verify_input;
        std::vector<uint32_t>        emitted;
        std::vector<LmHeadLogitView> logit_views;
        std::vector<Eigen::bfloat16> attention_mask;
        uint16_t                     resolved_prefix = 0;
    };

    // Owns reusable working buffers, program bindings and temporary data for one language model.
    // SequenceCache stores the sequence history kept between requests.
    struct LanguageWorkspace
    {
        void publish_buffer_bytes();
        // Size of the last successfully prepared workspace.
        std::atomic_size_t buffer_bytes { 0 };

        void reset_speculative_scratch()
        {
            dflash.resolved_prefix = 0;
            gemma4_mtp.prefill_hidden_state.reset();
            eagle3.tree_mask.reset();
        }

        std::shared_ptr<LoraAdapter> bound_adapter;
        // A target and its current draft share this identity. Reusing either runner with a
        // different partner requires a cold prefill on both sides.
        struct SpeculativePairTag
        {};
        std::shared_ptr<SpeculativePairTag> speculative_pair;
        std::vector<uint32_t>               offload_prompt_ids;
        bool                                offload_chunk_staging = false;
        std::vector<uint32_t>               prompt_per_layer_token_ids;
        LanguageModel::DflashScratch        dflash;

        // EAGLE3 hidden-state captures and the mask shared during a proposal round.
        struct Eagle3Scratch
        {
            std::vector<std::vector<Eigen::bfloat16>>     intermediate_hidden_states;
            std::shared_ptr<eagle_helpers::EagleTreeMask> tree_mask;
        } eagle3;

        // Maps assistant layers to target KV and carries the final prefill hidden row.
        struct Gemma4MtpScratch
        {
            std::vector<uint8_t>                        target_kv_layers;
            std::optional<std::vector<Eigen::bfloat16>> prefill_hidden_state;
        } gemma4_mtp;

        // Active frequency buffers and the state of the most recently uploaded table.
        struct RotaryBuffers
        {
            MlaBuffer* global_real         = nullptr;
            MlaBuffer* global_imag         = nullptr;
            MlaBuffer* local_real          = nullptr;
            MlaBuffer* local_imag          = nullptr;
            bool       has_image_positions = false;

            // Sliding-window layers read the local tables, all others the global ones.
            [[nodiscard]] MlaBuffer& get_real(LayerType layer_type) const
            {
                return select_table(layer_type, global_real, local_real);
            }
            [[nodiscard]] MlaBuffer& get_imag(LayerType layer_type) const
            {
                return select_table(layer_type, global_imag, local_imag);
            }

        private:

            static MlaBuffer& select_table(LayerType layer_type, MlaBuffer* global, MlaBuffer* local)
            {
                MlaBuffer* table = layer_type == LayerType::SlidingAttention ? local : global;
                if (!table)
                {
                    throw std::runtime_error(
                        "No RoPE table for this layer: sliding-window layers need attn_cfg.swa_enable");
                }
                return *table;
            }
        } rope;

        // Selects which recurrent checkpoints the current prefill may write.
        struct CheckpointCapture
        {
            bool     enabled         = false;
            uint8_t  writable_slots  = 0;
            uint16_t system_position = 0;
            size_t   rolling_slot    = 0;
        } checkpoints;

        std::map<std::string, MlaBuffer> buffers;
        std::vector<CacheLayerBuffers>   attention_binding_buffers;

        // Programs bind pointers into the buffers above. Declare them after the
        // buffers so reverse member destruction releases the bindings first.
        struct StagePrograms
        {
            LayerPrograms                                  pre;
            std::map<CacheProgramKey, MlaModelWithBuffer>  cache;
            std::map<CacheProgramKey, CachePorts>          cache_ports_by_key;
            LayerPrograms                                  post;
            LayerPrograms                                  conv;
            LayerPrograms                                  conv_final;
            LayerPrograms                                  per_layer;
            LayerPrograms                                  linear;
            LayerPrograms                                  router;
            std::map<ExpertProgramKey, MlaModelWithBuffer> experts;
            LayerPrograms                                  weightedsum;
            std::map<uint16_t, MlaModelWithBuffer>         fc;
            LayerPrograms                                  dflash_context;
            LayerPrograms                                  dflash_state_resolver;
        } stages;

        // Addresses of buffer pointers in bindings stay stable for the workspace lifetime.
        std::map<std::string, std::vector<MlaBuffer**>> cache_bindings;
    };

    // Stop-token IDs and total token limit, including the prompt.
    struct TokenLimits
    {
        std::set<uint32_t> stop_token_ids;
        uint16_t           max_num_tokens;
    };

    // Legacy StopModel() is called by the CLI's SIGINT handler. A request observes
    // only interrupts delivered during its lifetime. Caller-owned tokens can be stopped earlier.
    using InterruptCounter = std::atomic<uint64_t>;
    static_assert(InterruptCounter::is_always_lock_free);

    // Holds limits, cancellation and interrupt-counter snapshots for one operation.
    // The target and optional draft use this state until the request ends.
    struct RequestState
    {
        // References a counter and remembers its starting value to detect new interrupts.
        struct Interrupt
        {
            explicit Interrupt(const InterruptCounter& counter) :
                counter(counter), initial(counter.load(std::memory_order_relaxed)) {}
            [[nodiscard]] bool      has_fired() const { return counter.load(std::memory_order_relaxed) != initial; }
            const InterruptCounter& counter;
            uint64_t                initial;
        };

        TokenLimits              limits;
        std::stop_token          stop;
        Interrupt                target_interrupt;
        std::optional<Interrupt> draft_interrupt;
        bool                     length_limit_reached = false;

        [[nodiscard]] bool is_cancelled() const
        {
            return stop.stop_requested() || target_interrupt.has_fired() || (draft_interrupt && draft_interrupt->has_fired());
        }
    };

    // Stores default limits and links a model to its streamer and current request.
    // RequestScope owns the request state. The interrupt counter belongs to this model.
    struct RequestControl
    {
        RequestControl(std::set<uint32_t> stops, uint16_t limit, TextStreamer& streamer) :
            defaults { std::move(stops), limit }, streamer(streamer) {}

        // NOLINTNEXTLINE(modernize-use-nodiscard): mostly called as a check, which throws without a request.
        RequestState& require_active_request() const
        {
            if (!active)
            {
                throw std::logic_error("Model execution requires an active request");
            }
            return *active;
        }
        TokenLimits&       get_limits() { return require_active_request().limits; }
        [[nodiscard]] bool is_cancelled() const { return require_active_request().is_cancelled(); }

        TokenLimits      defaults;
        TextStreamer&    streamer;
        InterruptCounter interrupts { 0 };
        // Only the serialized execution thread uses this pointer. StopModel() touches only interrupts.
        RequestState* active = nullptr;
    };

} // namespace simaai::llima
