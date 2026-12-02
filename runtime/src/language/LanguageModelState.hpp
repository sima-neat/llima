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
        std::string                                         Name;
        std::map<std::string, MlaBuffer>                    Buffers;
        std::map<size_t, std::map<std::string, MlaBuffer*>> Bindings; // Runtime program index -> sections.
    };

    // Shared loaded language-model data, including embeddings and original position tables.
    // Compatible model instances reuse these assets while keeping separate caches and workspaces.
    struct LanguageAssets
    {
        explicit LanguageAssets(std::shared_ptr<ModelResources<VlmConfig>> value) :
            Package(std::move(value)), Cfg(Package->Cfg) {}
        static std::shared_ptr<LanguageAssets>            Acquire(const std::filesystem::path&  path,
                                                                  std::shared_ptr<FileProvider> files);
        std::shared_ptr<ModelResources<VlmConfig>>        Package;
        const VlmConfig&                                  Cfg;
        void                                              PrepareEmbeddings();
        void                                              Load();
        void                                              LoadPerLayerEmbeddings();
        bool                                              Ready       = false;
        size_t                                            BufferBytes = 0;
        std::map<std::string, std::weak_ptr<LoraAdapter>> Adapters;
        std::map<std::string, MlaBuffer>                  Buffers;
        std::shared_ptr<EmbeddingOffload>                 OffloadedEmbeddings;
        RopeTable                                         MasterRopeTable;
        RopeTable                                         GlobalFreqHost; // pristine CPU copy;
        RopeTable                                         LocalFreqHost;
        size_t                                            PerLayerEmbeddingRowsPerShard = 0;
        std::vector<MlaBuffer*>                           PerLayerEmbeddingShards;
        std::vector<int32_t>                              D2t;
        std::vector<uint32_t>                             Gemma4TokenOrdering;
        eagle_helpers::EagleTreeMask                      Eagle3InitialMask;
    };

    // Draft tokens and the masks and indices needed to verify their candidate paths.
    struct EagleProposalTree
    {
        uint16_t                          StartPosition = 0; // Committed KV rows before this proposal tree.
        std::vector<uint32_t>             DraftTokens;
        std::vector<std::vector<int32_t>> RetrieveIndices;
        eagle_helpers::EagleTreeMask      TreeMask;
        std::vector<int32_t>              TreePositionIds;
    };

    // Describes which recurrent or convolution layers to save and their state layout in memory.
    struct CheckpointLayout
    {
        // Hidden-layer indices belonging to this stateful family.
        std::vector<uint8_t> LayerIndices;
        // MLA buffer name prefix; full name is `{prefix}{layer_idx}`.
        std::string BufferNamePrefix;
        // Sequence positions in one tail snapshot (e.g. conv_L_cache - 1).
        uint16_t TailLen;
        // Elements per sequence position (e.g. hidden_size).
        uint32_t NumElems;
        // Bytes per element.
        size_t ElemSize;
        // Bytes per tail snapshot = tail_len * num_elems * elem_size.
        size_t TailBytes;
        // Group prefill models output only one final state row, not per-token state history.
        bool PrefillSingleOutput = false;
    };

    inline constexpr size_t CheckpointSlotCount = 4;

    // Immutable model-level buffer and checkpoint descriptions shared by all slots.
    struct CacheLayout
    {
        // Shape and element type used to construct one persistent buffer per slot.
        struct BufferSpec
        {
            std::vector<size_t> Shape;
            std::string         Dtype;
        };

        std::map<std::string, BufferSpec> Buffers;
        std::vector<uint16_t>             CheckpointBoundaries;
        std::vector<CheckpointLayout>     CheckpointLayouts;
        size_t                            BytesPerSlot = 0;
    };

    // Per-layer snapshots for one state family. The immutable layout outlives every slot.
    struct RecurrentCheckpoints
    {
        explicit RecurrentCheckpoints(const CheckpointLayout& description) :
            Layout(description), Checkpoints(Layout.LayerIndices.size()) {}
        const CheckpointLayout&                                            Layout;
        std::vector<std::array<std::vector<uint8_t>, CheckpointSlotCount>> Checkpoints;
    };

    // Retains KV data, recurrent checkpoints and prompt-reuse information
    // between requests on one language model.
    struct SequenceCache
    {
        explicit SequenceCache(const CacheLayout& layout);
        void                             Allocate();
        void                             InvalidateReuse();
        void                             Reset();
        bool                             Allocated = false;
        std::map<std::string, MlaBuffer> Buffers;
        std::vector<uint32_t>            CachedTokenIds;
        uint32_t                         CachedFirstGeneratedToken = 0;
        // Restore the prior EAGLE3 tree only when the complete prompt matches.
        EagleProposalTree                 CachedEagle3Tree;
        uint16_t                          CachedEagle3PromptLen = 0;
        uint16_t                          KvCacheLen            = 0; // tokens in KV cache;
        std::vector<RecurrentCheckpoints> CachedStates;
        // Zero marks an unused checkpoint. Checkpoint index 0 stores a stable system/tool prefix.
        std::array<uint16_t, CheckpointSlotCount> StateCheckpointPositions {};
        std::string                               ImageIdentity;
    };

    // References one LM-head output buffer and records which vocabulary entries it covers.
    struct LanguageModel::LmHeadLogitView
    {
        MlaBuffer*     Buffer;
        const uint8_t* Data;
        size_t         RowBytes;
        uint32_t       VocabBegin;
        uint32_t       Width;
    };

    // Reuses router/expert buffer references and CPU working arrays for one compiled token count.
    struct LanguageModel::MoeHostCache
    {
        uint16_t                NumTokens = 0;       // the moe_nt this entry serves
        MlaBuffer*              Values    = nullptr; // n{nt}_router_values
        MlaBuffer*              Indices   = nullptr; // n{nt}_router_indices
        MlaBuffer*              Weights   = nullptr; // n{nt}_router_weights
        std::vector<MlaBuffer*> ExpertOut;           // top_k decode slots or num_experts prefill outputs
        // Decode only: top_k OFM overrides routing each expert into its combine slot.
        std::vector<std::map<uint8_t, MlaBufferSlice>> SlotOfm;
        // Host staging, sized once; never reallocated on the critical path.
        std::vector<Eigen::bfloat16> ValuesScratch;    // nt * top_k
        std::vector<int32_t>         IndicesScratch;   // nt * top_k
        std::vector<Eigen::bfloat16> WeightsScratch;   // nt * num_experts
        std::vector<uint8_t>         ActivatedScratch; // num_experts (prefill only)
    };

    // Reusable proposal, verification, mask and logit-view storage for DFlash decoding.
    struct LanguageModel::DflashScratch
    {
        std::vector<uint32_t>        DraftInputIds;
        std::vector<uint32_t>        Proposals;
        std::vector<uint32_t>        VerifyInput;
        std::vector<uint32_t>        Emitted;
        std::vector<LmHeadLogitView> LogitViews;
        std::vector<Eigen::bfloat16> AttentionMask;
        uint16_t                     ResolvedPrefix = 0;
    };

    // Owns reusable working buffers, program bindings and temporary data for one language model.
    // SequenceCache stores the sequence history kept between requests.
    struct LanguageWorkspace
    {
        void PublishBufferBytes();
        // Size of the last successfully prepared workspace.
        std::atomic_size_t BufferBytes { 0 };

        void ResetSpeculativeScratch()
        {
            Dflash.ResolvedPrefix = 0;
            Gemma4Mtp.PrefillHiddenState.reset();
            Eagle3.TreeMask.reset();
        }

        std::shared_ptr<LoraAdapter> BoundAdapter;
        // A target and its current draft share this identity. Reusing either runner with a
        // different partner requires a cold prefill on both sides.
        struct SpeculativePairTag
        {};
        std::shared_ptr<SpeculativePairTag> SpeculativePair;
        std::vector<uint32_t>               OffloadPromptIds;
        bool                                OffloadChunkStaging = false;
        std::vector<uint32_t>               PromptPerLayerTokenIds;
        LanguageModel::DflashScratch        Dflash;

        // EAGLE3 hidden-state captures and the mask shared during a proposal round.
        struct Eagle3Scratch
        {
            std::vector<std::vector<Eigen::bfloat16>>     IntermediateHiddenStates;
            std::shared_ptr<eagle_helpers::EagleTreeMask> TreeMask;
        } Eagle3;

        // Maps assistant layers to target KV and carries the final prefill hidden row.
        struct Gemma4MtpScratch
        {
            std::vector<uint8_t>                        TargetKvLayers;
            std::optional<std::vector<Eigen::bfloat16>> PrefillHiddenState;
        } Gemma4Mtp;

        // Active frequency buffers and the state of the most recently uploaded table.
        struct RotaryBuffers
        {
            MlaBuffer* GlobalReal        = nullptr;
            MlaBuffer* GlobalImag        = nullptr;
            MlaBuffer* LocalReal         = nullptr;
            MlaBuffer* LocalImag         = nullptr;
            bool       HasImagePositions = false;

            // Sliding-window layers read the local tables, all others the global ones.
            [[nodiscard]] MlaBuffer& GetReal(LayerType layer_type) const
            {
                return SelectTable(layer_type, GlobalReal, LocalReal);
            }
            [[nodiscard]] MlaBuffer& GetImag(LayerType layer_type) const
            {
                return SelectTable(layer_type, GlobalImag, LocalImag);
            }

        private:

            static MlaBuffer& SelectTable(LayerType layer_type, MlaBuffer* global, MlaBuffer* local)
            {
                MlaBuffer* table = layer_type == LayerType::SlidingAttention ? local : global;
                if (!table)
                {
                    throw std::runtime_error(
                        "No RoPE table for this layer: sliding-window layers need attn_cfg.swa_enable");
                }
                return *table;
            }
        } Rope;

        // Selects which recurrent checkpoints the current prefill may write.
        struct CheckpointCapture
        {
            bool     Enabled        = false;
            uint8_t  WritableSlots  = 0;
            uint16_t SystemPosition = 0;
            size_t   RollingSlot    = 0;
        } Checkpoints;

        std::map<std::string, MlaBuffer> Buffers;
        std::vector<CacheLayerBuffers>   AttentionBindingBuffers;

        // Programs bind pointers into the buffers above. Declare them after the
        // buffers so reverse member destruction releases the bindings first.
        struct StagePrograms
        {
            LayerPrograms                                  Pre;
            std::map<CacheProgramKey, MlaModelWithBuffer>  Cache;
            std::map<CacheProgramKey, CachePorts>          CachePortsByKey;
            LayerPrograms                                  Post;
            LayerPrograms                                  Conv;
            LayerPrograms                                  ConvFinal;
            LayerPrograms                                  PerLayer;
            LayerPrograms                                  Linear;
            LayerPrograms                                  Router;
            std::map<ExpertProgramKey, MlaModelWithBuffer> Experts;
            LayerPrograms                                  Weightedsum;
            std::map<uint16_t, MlaModelWithBuffer>         Fc;
            LayerPrograms                                  DflashContext;
            LayerPrograms                                  DflashStateResolver;
        } Stages;

        // Addresses of buffer pointers in bindings stay stable for the workspace lifetime.
        std::map<std::string, std::vector<MlaBuffer**>> CacheBindings;
    };

    // Stop-token IDs and total token limit, including the prompt.
    struct TokenLimits
    {
        std::set<uint32_t> StopTokenIds;
        uint16_t           MaxNumTokens;
    };

    // Legacy stop_model() is called by the CLI's SIGINT handler. A request observes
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
                Counter(counter), Initial(counter.load(std::memory_order_relaxed)) {}
            [[nodiscard]] bool      HasFired() const { return Counter.load(std::memory_order_relaxed) != Initial; }
            const InterruptCounter& Counter;
            uint64_t                Initial;
        };

        TokenLimits              Limits;
        std::stop_token          Stop;
        Interrupt                TargetInterrupt;
        std::optional<Interrupt> DraftInterrupt;
        bool                     LengthLimitReached = false;

        [[nodiscard]] bool IsCancelled() const
        {
            return Stop.stop_requested() || TargetInterrupt.HasFired() || (DraftInterrupt && DraftInterrupt->HasFired());
        }
    };

    // Stores default limits and links a model to its streamer and current request.
    // RequestScope owns the request state. The interrupt counter belongs to this model.
    struct RequestControl
    {
        RequestControl(std::set<uint32_t> stops, uint16_t limit, TextStreamer& streamer) :
            Defaults { std::move(stops), limit }, Streamer(streamer) {}

        // NOLINTNEXTLINE(modernize-use-nodiscard): mostly called as a check, which throws without a request.
        RequestState& RequireActiveRequest() const
        {
            if (!Active)
            {
                throw std::logic_error("Model execution requires an active request");
            }
            return *Active;
        }
        TokenLimits&       GetLimits() { return RequireActiveRequest().Limits; }
        [[nodiscard]] bool IsCancelled() const { return RequireActiveRequest().IsCancelled(); }

        TokenLimits      Defaults;
        TextStreamer&    Streamer;
        InterruptCounter Interrupts { 0 };
        // Only the serialized execution thread uses this pointer. stop_model() touches only interrupts.
        RequestState* Active = nullptr;
    };

} // namespace simaai::llima
