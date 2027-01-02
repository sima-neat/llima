#pragma once

// Streamed Mixture-of-Experts execution (lm_cfg.moe_cfg.streamed_experts). A layer runs:
//   router            attention projection / residual, norm, routing (top-k on the host for
//                     decode), the expert accumulator seed (residual + shared expert, or zeros)
//   [moe_dense]       the single-token dense branch, queued right after the router (dense_split)
//   expert chain      one job per selected expert on an expert-template instance whose
//                     relocatable weights are bound to the expert's record in the cache:
//                     acc_{j+1} = acc_j + w_j * expert_j(norm_hidden)
//   [moe_combine]     Gemma 4: dense MLP + normalized expert sum + residual
//   [final_head]      the last layer: output norm and lm_head
// Expert records are read from the expert source (the PCIe host, or record files on the card's
// NVMe; expert_streaming.source) into MLA cache slabs on demand; the next layers' experts are
// predicted and read ahead while the current layer runs.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "MlaModel.hpp"
#include "language/LanguageModel.hpp"
#include "language/streamed_moe/BackgroundWorker.hpp"
#include "language/streamed_moe/ExpertCache.hpp"
#include "language/streamed_moe/ExpertPredictor.hpp"
#include "language/streamed_moe/ExpertReader.hpp"
#include "language/streamed_moe/ExpertRecords.hpp"
#include "language/streamed_moe/ExpertSlotPool.hpp"
#include "language/streamed_moe/QwenExpertBudget.hpp"
#include "language/streamed_moe/StreamingSettings.hpp"
#include "mla/MlaModelStreaming.hpp"

namespace simaai::llima
{

    class NvmeExpertSource;
    class PcieExpertTransport;

    // Counters of one phase (prefill or decode), printed with expert_streaming.debug.stats.
    struct ExpertPhaseStats
    {
        uint64_t layers = 0, expert_jobs = 0, hits = 0, misses = 0, rebinds = 0;
        uint64_t read_ns = 0, rebind_ns = 0, prebind_ns = 0, mla_wait_ns = 0, host_ns = 0;
        uint64_t prefetches = 0, prefetch_used = 0, predict_ns = 0, prefetch_wait_ns = 0;
        uint64_t prefetch_reuse_wait_ns = 0, first_submit_ns = 0, route_ns = 0, prepare_ns = 0;
        uint64_t token_gap_ns      = 0;
        uint64_t token_gap_wait_ns = 0; // ... of which reaping MLA jobs
        uint64_t flush_submit_ns   = 0; // submitting in the per-layer router flush
        MlaHostCounters mla_start;      // MLA job-path counters at the phase start
    };

    class StreamedMoe
    {
    public:

        // Whether the package's MoE experts are streamed (lm_cfg.moe_cfg.streamed_experts).
        static bool is_streamed_package(FileProvider& files);
        // Reads the settings from the package (devkit/vlm_config.json) and the record indexes.
        StreamedMoe(LanguageModel& model, FileProvider& files);
        ~StreamedMoe();
        StreamedMoe(const StreamedMoe&)            = delete;
        StreamedMoe& operator=(const StreamedMoe&) = delete;

        [[nodiscard]] const StreamedMoeConfig& get_config() const { return cfg_; }

        // Working buffers of one token width (called while the workspace buffers are defined).
        void define_buffers(uint16_t num_tokens);
        // Programs of one MoE layer: router (inputs router_ifms, as the dense post), the dense and
        // combine units, the final head (outputs post_ofms) and the width's expert template.
        void define_layer(uint16_t num_tokens,
                          uint8_t layer,
                          const std::vector<MlaBufferSlice>& router_ifms,
                          const std::vector<MlaBufferSlice>& post_ofms);
        // Extra output of the single-token linear unit whose out_proj runs in the router.
        [[nodiscard]] std::optional<MlaBufferSlice> get_linear_core_output(uint16_t num_tokens, uint8_t layer);
        // After the programs are loaded: expert source, cache slabs, slot bindings, predictors, preload.
        void initialize();

        // Phase of the following steps, and the prompt rows of the current step.
        void begin_phase(bool decode);
        void end_phase(double seconds, uint64_t tokens);
        void set_valid_rows(uint16_t rows) { valid_rows_ = rows; }

        // Queues one MoE layer. ifm_map overrides router inputs (as the dense post's).
        void run_layer(std::map<uint8_t, MlaBufferSlice>* ifm_map, uint16_t num_tokens, uint8_t layer);

    private:

        // Cache, slabs and reader shared by the widths that use the same records.
        struct RecordStore
        {
            std::unique_ptr<ExpertCache> cache;
            std::vector<std::unique_ptr<MlaBuffer>> slabs;
            std::unique_ptr<ExpertReader> reader;
            uint64_t record_size = 0;
        };
        // Read-ahead of one layer: in flight on its own reader; keys[i] is reads[i].
        struct PrefetchBatch
        {
            std::unique_ptr<ExpertReader> reader;
            uint32_t layer = UINT32_MAX;
            std::vector<ExpertReader::Request> reads;
            std::vector<ExpertKey> keys;
        };
        struct Width
        {
            ExpertIndex index;
            std::filesystem::path template_elf;
            std::shared_ptr<RecordStore> store;
            std::vector<MlaModelWithBuffer> slot_models;
            std::map<size_t, MlaModelWithBuffer> grouped; // number of experts -> fused program
            std::unique_ptr<ExpertSlotPool> pool;
            uint32_t num_slots = 0;
            std::vector<PrefetchBatch> prefetch; // decode width only
            MlaBuffer* acc[2]      = { nullptr, nullptr };
            MlaBuffer* norm_hidden = nullptr;
            uint64_t rebind_ns     = 0;
        };

        [[nodiscard]] uint16_t get_single_width() const;
        [[nodiscard]] uint16_t get_moe_width(uint16_t num_tokens, uint8_t layer) const;
        Width& get_width(uint16_t moe_nt) { return widths_.at(moe_nt); }
        // Read of key into cache entry `entry`.
        [[nodiscard]] static ExpertReader::Request make_read(const RecordStore& store, ExpertKey key, uint32_t entry);
        void define_grouped(Width& width, uint16_t nt);
        void queue_grouped(uint16_t nt,
                           uint8_t layer,
                           std::span<const int32_t> indices,
                           std::span<const Eigen::bfloat16> values,
                           const MlaBufferSlice& output);
        void bind_slot(Width& width, uint32_t slot, uint32_t entry);
        std::unique_ptr<ExpertReader> create_reader(bool urgent);
        void verify_landed(const ExpertReader::Request& request);

        void flush(ExpertPhaseStats& stats);
        void submit();
        std::vector<Eigen::bfloat16> select_host_topk(std::vector<int32_t>& indices, uint8_t layer);
        void queue_expert_chain(uint16_t moe_nt,
                                uint8_t layer,
                                std::span<const uint32_t> experts,
                                std::span<const MlaBufferSlice> weights,
                                const MlaBufferSlice& output,
                                const std::function<void()>& after_first_submit);
        void issue_prefetch(uint8_t layer, const std::vector<uint32_t>& predicted, bool far);
        [[nodiscard]] std::vector<float> read_predictor_input();
        void start_decode_prediction(uint8_t layer);
        void start_prefill_prediction(uint8_t layer, uint16_t moe_nt, uint16_t rows);
        void preload(std::istream& hot_list);
        void preload_records(const std::vector<ExpertKey>& keys);
        void save_usage() const;
        void dump_route(uint8_t layer, std::span<const uint32_t> experts);
        void report_stats(bool decode, double seconds, uint64_t tokens) const;

        LanguageModel& model_;
        FileProvider& files_;
        StreamedMoeConfig cfg_;
        std::unique_ptr<QwenExpertBudget> budget_;
        // The expert source (one of them, by settings.source). Declared before the widths, whose
        // readers fetch through it, so it is closed after them.
        std::shared_ptr<PcieExpertTransport> transport_;
        std::unique_ptr<NvmeExpertSource> nvme_;
        std::map<uint16_t, Width> widths_;
        uint32_t pin_batches_ = 2;
        std::vector<uint32_t> record_crcs_; // debug.verify_crc: zlib CRC-32 per record, layer-major
        std::unique_ptr<ExpertPredictor> predictor_;
        std::unique_ptr<ExpertPredictor> predictor_far_;

        LayerPrograms moe_dense_;
        LayerPrograms moe_combine_;
        LayerPrograms final_head_;
        // Where each layer's expert chain ends: the layer output, or (combine) the expert sum.
        std::map<LayerProgramKey, MlaBufferSlice> chain_output_;
        MlaBuffer* router_logits_ = nullptr;
        MlaBuffer* weight_slots_  = nullptr;
        std::vector<MlaBufferSlice> weight_slot_slices_;

        bool decode_phase_   = false;
        uint16_t valid_rows_ = 1;
        ExpertPhaseStats stats_[2];
        BackgroundWorker prediction_worker_;
        // Counters of the prediction worker, added to the phase stats when it is joined.
        std::atomic<uint64_t> worker_prefetches_ { 0 };
        std::atomic<uint64_t> worker_reuse_wait_ns_ { 0 };
        std::chrono::steady_clock::time_point router_done_;
        std::chrono::steady_clock::time_point last_step_end_;
        bool last_step_valid_       = false;
        uint64_t last_step_reap_ns_ = 0;

        // debug.route_dump
        std::ofstream route_dump_;
        std::ofstream route_dump_hidden_;
        std::vector<std::vector<uint32_t>> route_dump_near_;
        std::vector<std::vector<uint32_t>> route_dump_far_;
        uint64_t route_dump_tokens_ = 0;
    };

} // namespace simaai::llima
