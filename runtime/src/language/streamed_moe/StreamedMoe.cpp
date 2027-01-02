#include "language/streamed_moe/StreamedMoe.hpp"

#if defined(__aarch64__)
    #include <arm_acle.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <fmt/format.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "Utils.hpp"
#include "language/LanguageModelState.hpp"
#include "language/streamed_moe/GroupedQwen.hpp"
#include "language/streamed_moe/NvmeExpertSource.hpp"
#include "language/streamed_moe/PcieExpertTransport.hpp"
#include "mla/MlaModelStreaming.hpp"
#include "mla/RelocationLayout.hpp"

namespace simaai::llima
{

    namespace
    {
        // Package directory of the record indexes, router gates and hot list.
        constexpr const char* RecordsDir     = "expert_files";
        constexpr const char* RouterGates    = "router_gates.bin";
        constexpr const char* RouterGatesFar = "router_gates_far.bin";
        constexpr const char* HotList        = "expert_hotlist.txt";
        // Prefill experts per queue flush.
        constexpr uint32_t PrefillBatch = 32;
        // Read-ahead batches per ring: the current, next and next-but-one layer.
        constexpr uint32_t PrefetchRing = 3;
        // Preload reads per batch.
        constexpr size_t PreloadBatch = 32;
        // Reader threads issuing record requests.
        constexpr uint32_t IoThreads = 16;
        // Next-layer experts read ahead per prefill row.
        constexpr uint32_t PrefillPredictTopk = 4;
        // MLA jobs kept outstanding.
        constexpr uint32_t QueueDepth = 256;

        // Empties the claimed entries of reads that never started (an error before ExpertReader::start).
        class ReadClaim
        {
        public:

            ReadClaim(ExpertCache& cache, const std::vector<ExpertReader::Request>& reads) :
                cache_(cache), reads_(reads)
            {}
            ~ReadClaim()
            {
                if (!released_)
                {
                    for (const auto& read : reads_) { cache_.end_fill(read.entry, false); }
                }
            }
            void release() const { released_ = true; }

        private:

            ExpertCache& cache_;
            const std::vector<ExpertReader::Request>& reads_;
            mutable bool released_ = false;
        };

        // Waits for a reader's batch when the scope exits by an exception.
        class ReadDrain
        {
        public:

            explicit ReadDrain(ExpertReader& reader) : reader_(reader), exceptions_(std::uncaught_exceptions()) {}
            ~ReadDrain()
            {
                if (std::uncaught_exceptions() > exceptions_) { reader_.wait_quietly(); }
            }

        private:

            ExpertReader& reader_;
            int exceptions_;
        };

        uint64_t get_ns_since(std::chrono::steady_clock::time_point start)
        {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        }

        std::string read_text(FileProvider& files, const std::string& name)
        {
            auto stream = files.open_stream(name);
            if (!stream || !*stream) { throw std::runtime_error(fmt::format("Cannot read {}", name)); }
            std::ostringstream text;
            text << stream->rdbuf();
            return text.str();
        }

        std::optional<std::string> read_optional(FileProvider& files, const std::string& name)
        {
            if (name.empty() || !files.exists(name)) { return std::nullopt; }
            return read_text(files, name);
        }

        // zlib-compatible CRC-32 (zlib.crc32), with the ARMv8 CRC32 instructions where available.
#if defined(__ARM_FEATURE_CRC32)
        uint32_t compute_crc32(const uint8_t* data, uint64_t size)
        {
            uint32_t crc = ~0u;
            uint64_t i   = 0;
            for (; i + 8 <= size; i += 8)
            {
                uint64_t word;
                std::memcpy(&word, data + i, 8);
                crc = __crc32d(crc, word);
            }
            for (; i < size; ++i) { crc = __crc32b(crc, data[i]); }
            return ~crc;
        }
#else
        uint32_t compute_crc32(const uint8_t* data, uint64_t size)
        {
            uint32_t crc = ~0u;
            for (uint64_t i = 0; i < size; ++i)
            {
                crc ^= data[i];
                for (int k = 0; k < 8; ++k) { crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u))); }
            }
            return ~crc;
        }
#endif

        std::unique_ptr<ExpertPredictor>
        load_predictor(FileProvider& files, const std::string& name, uint32_t layers, uint32_t experts, uint32_t hidden)
        {
            const auto data = read_optional(files, name);
            if (!data) { return nullptr; }
            const size_t count = static_cast<size_t>(layers) * experts * hidden;
            if (data->size() != count * sizeof(uint16_t))
            {
                throw std::runtime_error(
                    fmt::format("Router gate file {} has {} bytes, expected {} ({} x {} x {} BF16)", name, data->size(),
                                count * sizeof(uint16_t), layers, experts, hidden));
            }
            std::vector<uint16_t> gates(count);
            std::memcpy(gates.data(), data->data(), data->size());
            return std::make_unique<ExpertPredictor>(gates, layers, experts, hidden);
        }
    } // namespace

    bool StreamedMoe::is_streamed_package(FileProvider& files)
    {
        return StreamedMoeConfig::parse(read_text(files, "devkit/vlm_config.json")).units.streamed_experts;
    }

    StreamedMoe::StreamedMoe(LanguageModel& model, FileProvider& files) :
        model_(model), files_(files), cfg_(StreamedMoeConfig::parse(read_text(files, "devkit/vlm_config.json")))
    {
        const std::string debug = get_env_string("SIMA_LLIMA_EXPERT_DEBUG", std::string {});
        if (!debug.empty()) { StreamedMoeConfig::apply_debug_override(cfg_.settings.debug, debug); }
        const auto& units = cfg_.units;
        const auto& lm    = model_.cfg_.lm_cfg;
        if (!units.streamed_experts) { throw std::logic_error("StreamedMoe needs a streamed-MoE package"); }
        if (lm.is_spec_decode()) { throw std::runtime_error("Streamed MoE does not support speculative decoding"); }
        const auto& s   = cfg_.settings;
        const auto mask = get_env_string("SIMA_LLIMA_QWEN_EXPERT_MASK", std::string {});
        if (!mask.empty())
        {
            if (s.qwen35_grouped != "full" || s.source != ExpertStreamingSettings::Source::Nvme
                || !units.norm_topk_prob)
            {
                throw std::invalid_argument(
                    "SIMA_LLIMA_QWEN_EXPERT_MASK requires full grouped Qwen, normalized routing and NVMe");
            }
            std::ifstream in(mask);
            if (!in) { throw std::invalid_argument("Cannot open SIMA_LLIMA_QWEN_EXPERT_MASK file"); }
            budget_ = std::make_unique<QwenExpertBudget>(in);
            spdlog::warn(
                "Experimental approximate Qwen routing enabled with {} resident experts and adaptive top-4/8 decode",
                QwenExpertBudget::Resident);
        }
        for (const uint16_t width : model_.get_compiled_widths())
        {
            const auto dir = fmt::format("{}/n{}", RecordsDir, width);
            auto& state    = widths_[width];
            state.index    = ExpertIndex::parse(read_text(files_, dir + "/index.json"), dir);
            if (state.index.num_layers != lm.num_hidden_layers || state.index.num_experts != units.num_experts)
            {
                throw std::runtime_error(fmt::format(
                    "Expert records in {} have {} layers x {} experts; the model has {} x {}", dir,
                    state.index.num_layers, state.index.num_experts, lm.num_hidden_layers, units.num_experts));
            }
        }
        const uint16_t single = get_single_width();
        if (!widths_.contains(single)) { throw std::runtime_error("Streamed MoE needs decode expert records"); }
        // The expert source serves one record per expert, so every width must share it.
        for (const auto& [width, state] : widths_)
        {
            if (state.index.record_size != widths_.at(single).index.record_size)
            {
                throw std::runtime_error(
                    fmt::format("Expert records of n{} and n{} differ in size; rewrite them with llima-expert-records",
                                width, single));
            }
        }
        const auto& decode = widths_.at(single).index;
        const uint64_t decode_entries =
            ExpertCache::compute_num_records(s.cache_bytes, decode.record_size, decode.num_layers, decode.num_experts);
        for (auto& [width, state] : widths_)
        {
            if (s.qwen35_grouped != "off")
            {
                grouped_qwen::check_index(state.index);
                if ((width != 1 && width != grouped_qwen::Tokens)
                    || (budget_ ? decode_entries < QwenExpertBudget::Resident + QwenExpertBudget::Scratch :
                                  decode_entries != static_cast<uint64_t>(decode.num_layers) * decode.num_experts))
                {
                    throw std::runtime_error(
                        "Grouped Qwen requires widths 1/128 and cache space for the selected policy");
                }
                continue;
            }
            // Decode: one slot per cache entry, so each entry is bound once. Prefill: prefill_slots, at
            // least two batches (the next batch is bound while the current one runs).
            state.num_slots    = width == single ?
                                     static_cast<uint32_t>(std::max<uint64_t>(decode_entries, units.num_experts_per_tok)) :
                                     std::max(s.prefill_slots, 2 * PrefillBatch);
            state.template_elf = model_.reserve_elf(fmt::format("n{}_moe_expert_template", width));
        }
    }

    StreamedMoe::~StreamedMoe()
    {
        try
        {
            prediction_worker_.join();
            MlaModelStreamingAccess::wait_queue();
            for (auto& [width, state] : widths_)
            {
                for (auto& batch : state.prefetch)
                {
                    if (batch.reader) { batch.reader->wait(); }
                }
            }
        }
        catch (const std::exception& error)
        {
            spdlog::warn("Streamed MoE teardown: {}", error.what());
        }
    }

    uint16_t StreamedMoe::get_single_width() const
    {
        return model_.cfg_.lm_cfg.get_single_num_tokens();
    }

    uint16_t StreamedMoe::get_moe_width(uint16_t num_tokens, uint8_t layer) const
    {
        // The last layer runs at the single width, like the dense and weighted-sum MoE paths.
        return layer + 1 == model_.cfg_.lm_cfg.num_hidden_layers ? get_single_width() : num_tokens;
    }

    void StreamedMoe::define_buffers(uint16_t nt)
    {
        const auto& units     = cfg_.units;
        const uint16_t top_k  = units.num_experts_per_tok;
        const uint32_t hidden = model_.cfg_.lm_cfg.hidden_size;
        auto define = [&](const std::string& name, std::vector<size_t> shape, const char* dtype = "bfloat16") {
            model_.define_buffer(name, shape, dtype);
        };
        define(fmt::format("n{}_norm_hidden", nt), { nt, hidden });
        define(fmt::format("n{}_moe_acc0", nt), { nt, hidden });
        define(fmt::format("n{}_moe_acc1", nt), { nt, hidden });
        if (units.expert_output_norm)
        {
            // Router residual output and the expert chain's sum, both read by the combine unit.
            define(fmt::format("n{}_moe_resid", nt), { nt, hidden });
            define(fmt::format("n{}_moe_sum", nt), { nt, hidden });
            if (units.uses_dense_unit(nt)) { define("n1_moe_dense", { 1, hidden }); }
        }
        else if (units.uses_dense_unit(nt))
        {
            // Router residual output, read by the shared-expert unit.
            define("n1_moe_resid", { 1, hidden });
        }
        if (nt == 1 && !units.linear_out_proj_in_router.empty() && model_.cfg_.lm_cfg.linear_attn_cfg)
        {
            // Core attention output of a Gated DeltaNet unit whose out_proj runs in the router.
            define("n1_linear_core", { 1, model_.cfg_.lm_cfg.linear_attn_cfg->get_value_dim() });
        }
        if (nt == 1)
        {
            // Decode routes on the host: the router emits the expert logits, the host uploads
            // the selected experts' weights.
            define("n1_router_logits", { 1, units.num_experts });
            define("n1_moe_wslots", { top_k, 1 });
        }
        else
        {
            define(fmt::format("n{}_router_values", nt), { nt, top_k });
            define(fmt::format("n{}_router_indices", nt), { nt, top_k }, "int32");
            if (cfg_.settings.qwen35_grouped != "off")
            {
                define("moe_selectors", { grouped_qwen::Slots * grouped_qwen::Rows, nt });
                define("moe_scales", { grouped_qwen::Slots * grouped_qwen::Rows, 1 });
            }
            else
            {
                define(fmt::format("n{}_moe_chain_weights", nt), { static_cast<size_t>(units.num_experts) * nt, 1 });
            }
        }
        if (nt == get_single_width())
        {
            // The last layer's output, read by the final head.
            define(fmt::format("n{}_moe_acc_final", nt), { nt, hidden });
        }
    }

    std::optional<MlaBufferSlice> StreamedMoe::get_linear_core_output(uint16_t num_tokens, uint8_t layer)
    {
        if (!cfg_.units.runs_out_proj_in_router(num_tokens, layer)) { return std::nullopt; }
        return MlaBufferSlice { &model_.get_buffer("n1_linear_core") };
    }

    void StreamedMoe::define_layer(uint16_t num_tokens,
                                   uint8_t layer,
                                   const std::vector<MlaBufferSlice>& router_ifms,
                                   const std::vector<MlaBufferSlice>& post_ofms)
    {
        const auto& units     = cfg_.units;
        const bool is_last    = layer + 1 == model_.cfg_.lm_cfg.num_hidden_layers;
        const uint16_t single = get_single_width();
        const uint16_t moe_nt = get_moe_width(num_tokens, layer);
        const LayerProgramKey key { num_tokens, layer };
        auto buffer = [&](const std::string& name) {
            return MlaBufferSlice { &model_.get_buffer(name) };
        };

        std::vector<MlaBufferSlice> router_ofms =
            moe_nt == 1 ? std::vector<MlaBufferSlice> { buffer("n1_router_logits"), buffer("n1_moe_acc0"),
                                                        buffer("n1_norm_hidden") } :
                          std::vector<MlaBufferSlice> { buffer(fmt::format("n{}_router_values", moe_nt)),
                                                        buffer(fmt::format("n{}_router_indices", moe_nt)),
                                                        buffer(fmt::format("n{}_moe_acc0", moe_nt)),
                                                        buffer(fmt::format("n{}_norm_hidden", moe_nt)) };
        if (units.expert_output_norm)
        {
            // The router also outputs the residual, after norm_hidden.
            router_ofms.emplace_back(buffer(fmt::format("n{}_moe_resid", moe_nt)));
        }
        else if (units.uses_dense_unit(moe_nt))
        {
            // The router's accumulator output is the residual; the shared-expert unit writes the seed.
            MlaBuffer* acc0 = &model_.get_buffer("n1_moe_acc0");
            for (auto& slice : router_ofms)
            {
                if (slice.get_buf_ptr() == acc0) { slice = buffer("n1_moe_resid"); }
            }
            model_.define_model(moe_dense_, key,
                                model_.reserve_elf(fmt::format("n{}_moe_dense_layer{}", moe_nt, layer)),
                                { buffer("n1_moe_resid") }, { buffer("n1_moe_acc0") });
        }
        model_.define_model(model_.workspace_->stages.router, key,
                            model_.reserve_elf(fmt::format("n{}_router_layer{}", moe_nt, layer)), router_ifms,
                            router_ofms);

        // The layer output: the final head's input on the last layer, else the next layer's input.
        const MlaBufferSlice final_acc    = buffer(fmt::format("n{}_moe_acc_final", single));
        const MlaBufferSlice layer_output = is_last ? final_acc : post_ofms.at(0);
        if (units.expert_output_norm)
        {
            // The chain sums the experts from zero; the combine unit writes the layer output.
            const MlaBufferSlice sum = buffer(fmt::format("n{}_moe_sum", moe_nt));
            chain_output_.insert_or_assign(key, sum);
            std::vector<MlaBufferSlice> combine_ifms { buffer(fmt::format("n{}_moe_resid", moe_nt)), sum };
            if (units.uses_dense_unit(moe_nt))
            {
                model_.define_model(moe_dense_, key,
                                    model_.reserve_elf(fmt::format("n{}_moe_dense_layer{}", moe_nt, layer)),
                                    { buffer("n1_moe_resid") }, { buffer("n1_moe_dense") });
                combine_ifms.push_back(buffer("n1_moe_dense"));
            }
            model_.define_model(moe_combine_, key,
                                model_.reserve_elf(fmt::format("n{}_moe_combine_layer{}", moe_nt, layer)), combine_ifms,
                                { layer_output });
        }
        else { chain_output_.insert_or_assign(key, layer_output); }
        if (is_last)
        {
            model_.define_model(final_head_, key,
                                model_.reserve_elf(fmt::format("n{}_final_head_layer{}", single, layer)), { final_acc },
                                post_ofms);
        }

        auto& width = get_width(moe_nt);
        if (cfg_.settings.qwen35_grouped != "off") { return define_grouped(width, moe_nt); }
        if (!width.slot_models.empty()) { return; }
        // Default bindings fix the template's port shapes; every job overrides them.
        const std::vector<MlaBufferSlice> ifms {
            buffer(fmt::format("n{}_norm_hidden", moe_nt)),
            moe_nt == 1 ? MlaBufferSlice { &model_.get_buffer("n1_moe_wslots"), { 0, 0 }, { 1, 1 } } :
                          MlaBufferSlice { &model_.get_buffer(fmt::format("n{}_moe_chain_weights", moe_nt)),
                                           { 0, 0 },
                                           { moe_nt, 1 } },
            buffer(fmt::format("n{}_moe_acc0", moe_nt)),
        };
        const std::vector<MlaBufferSlice> ofms { buffer(fmt::format("n{}_moe_acc1", moe_nt)) };
        width.slot_models.reserve(width.num_slots);
        for (uint32_t s = 0; s < width.num_slots; ++s)
        {
            width.slot_models.push_back(MlaModelStreamingAccess::create_instance(width.template_elf, ifms, ofms, s));
        }
        width.acc[0]      = &model_.get_buffer(fmt::format("n{}_moe_acc0", moe_nt));
        width.acc[1]      = &model_.get_buffer(fmt::format("n{}_moe_acc1", moe_nt));
        width.norm_hidden = &model_.get_buffer(fmt::format("n{}_norm_hidden", moe_nt));
    }

    void StreamedMoe::define_grouped(Width& width, uint16_t nt)
    {
        if (!width.grouped.empty()) { return; }
        width.norm_hidden = &model_.get_buffer(fmt::format("n{}_norm_hidden", nt));
        width.acc[0]      = &model_.get_buffer(fmt::format("n{}_moe_acc0", nt));
        width.acc[1]      = &model_.get_buffer(fmt::format("n{}_moe_acc1", nt));
        const auto add    = [&](size_t count, const std::string& name) {
            std::vector<MlaBufferSlice> inputs { width.norm_hidden, width.acc[0] };
            if (nt == 1)
            {
                auto& weights = model_.get_buffer("n1_moe_wslots");
                for (uint32_t j = 0; j < count; ++j)
                {
                    inputs.emplace_back(&weights, std::vector<uint32_t> { j, 0 }, std::vector<uint32_t> { 1, 1 });
                }
            }
            else
            {
                inputs.emplace_back(&model_.get_buffer("moe_selectors"));
                inputs.emplace_back(&model_.get_buffer("moe_scales"));
            }
            width.grouped.try_emplace(count, model_.reserve_elf("moe_" + name), std::move(inputs),
                                         std::vector<MlaBufferSlice> { width.acc[1] });
        };
        if (nt == 1 && cfg_.settings.qwen35_grouped == "4-2-4")
        {
            add(2, "decode2");
            add(4, "decode4");
        }
        if (nt == 1 && budget_) { add(4, "decode4"); }
        add(8, nt == 1 ? "decode8" : "prefill8x16");
    }

    void StreamedMoe::queue_grouped(uint16_t nt,
                                    uint8_t layer,
                                    std::span<const int32_t> indices,
                                    std::span<const Eigen::bfloat16> values,
                                    const MlaBufferSlice& output)
    {
        using namespace grouped_qwen;
        auto& width        = get_width(nt);
        auto& store        = *width.store;
        auto& stats        = stats_[decode_phase_ ? 1 : 0];
        const bool prefill = nt != 1;
        const auto count   = prefill ? Slots : indices.size();
        auto& kernel       = width.grouped.at(count);
        std::vector<Slot> slots;
        if (prefill)
        {
            slots = pack(indices, std::min(valid_rows_, nt), budget_ ? values : std::span<const Eigen::bfloat16> {});
        }
        else
        {
            for (const auto index : indices) { slots.push_back({ static_cast<uint32_t>(index) }); }
        }

        std::vector<MlaRelocBinding> ports;
        ports.reserve(count * width.index.sections.size());
        std::vector<Eigen::bfloat16> selectors(prefill ? Slots * Rows * Tokens : 0);
        std::vector<Eigen::bfloat16> scales(prefill ? Slots * Rows : 0);
        store.cache->begin_batch();
        // The router barrier has retired all previous-layer jobs. The trailing scratch
        // records are never admitted into the resident cache and can be reused here.
        std::array<uint32_t, 256> scratch {};
        if (budget_ && prefill)
        {
            std::vector<ExpertReader::Request> reads;
            for (const auto& slot : slots)
            {
                if (budget_->resident(layer, slot.expert) || scratch.at(slot.expert)) { continue; }
                if (reads.size() >= QwenExpertBudget::Scratch) { throw std::logic_error("Expert scratch overflow"); }
                const uint32_t id = store.cache->get_num_entries() - 1 - static_cast<uint32_t>(reads.size());
                if (store.cache->get_entry(id).key >= 0) { throw std::logic_error("Expert scratch overlaps cache"); }
                scratch.at(slot.expert) = id;
                reads.push_back(make_read(store, { layer, slot.expert }, id));
            }
            if (!reads.empty())
            {
                const auto start = std::chrono::steady_clock::now();
                store.reader->read(reads);
                stats.read_ns += get_ns_since(start);
                stats.misses += reads.size();
            }
        }
        size_t current = 0;
        for (size_t start = 0; start < slots.size(); start += count)
        {
            // The previous batch shares these inputs and relocation ports.
            if (start != 0) { flush(stats); }
            std::fill(selectors.begin(), selectors.end(), Eigen::bfloat16(0.0f));
            std::fill(scales.begin(), scales.end(), Eigen::bfloat16(0.0f));
            std::array<uint32_t, Slots> entries {};
            for (size_t i = 0; i < count; ++i)
            {
                if (start + i >= slots.size())
                {
                    entries[i] = entries[0]; // padding has zero selectors and scales
                    continue;
                }
                const auto& slot = slots[start + i];
                entries[i]       = scratch.at(slot.expert);
                if (!entries[i])
                {
                    bool miss  = false;
                    entries[i] = store.cache->acquire({ layer, slot.expert }, miss);
                    if (miss) { throw std::logic_error("Grouped expert missing after preload"); }
                    ++stats.hits;
                }
                for (uint32_t j = 0; j < slot.count; ++j)
                {
                    const auto sel                        = slot.selection[j];
                    const auto row                        = i * Rows + j;
                    selectors[row * Tokens + sel / Slots] = Eigen::bfloat16(1.0f);
                    scales[row]                           = values[sel];
                }
            }
            if (prefill)
            {
                model_.get_buffer("moe_selectors").upload(selectors.data());
                model_.get_buffer("moe_scales").upload(scales.data());
            }
            // Sorted ELF ports: all slots' filters, then all slots' scales.
            const auto bind_start = std::chrono::steady_clock::now();
            ports.clear();
            for (size_t base : { 0u, 3u })
            {
                for (size_t i = 0; i < count; ++i)
                {
                    const auto& entry = store.cache->get_entry(entries[i]);
                    for (size_t k = base; k < base + 3; ++k)
                    {
                        const auto& section = width.index.sections[k];
                        ports.push_back(
                            { store.slabs.at(entry.slab).get(), entry.offset + section.offset, section.size });
                    }
                }
            }
            MlaModelStreamingAccess::bind_relocation(kernel, ports);
            stats.rebind_ns += get_ns_since(bind_start);
            ++stats.rebinds;
            const bool last = start + count >= slots.size();
            std::map<uint8_t, MlaBufferSlice> in { { 1, width.acc[current] } };
            std::map<uint8_t, MlaBufferSlice> out { { 0, last ? output : MlaBufferSlice { width.acc[1 - current] } } };
            kernel.add_to_queue(&in, &out);
            submit();
            if (start == 0) { stats.first_submit_ns += get_ns_since(router_done_); }
            ++stats.expert_jobs;
            current = 1 - current;
        }
    }

    ExpertReader::Request StreamedMoe::make_read(const RecordStore& store, ExpertKey key, uint32_t entry)
    {
        const auto& e   = store.cache->get_entry(entry);
        MlaBuffer* slab = store.slabs.at(e.slab).get();
        return { key, slab->get_buf_addr() + e.offset, entry, slab, e.offset };
    }

    void StreamedMoe::bind_slot(Width& width, uint32_t slot, uint32_t entry)
    {
        const auto start = std::chrono::steady_clock::now();
        const auto& e    = width.store->cache->get_entry(entry);
        MlaBuffer* slab  = width.store->slabs.at(e.slab).get();
        std::vector<MlaRelocBinding> ports;
        ports.reserve(width.index.sections.size());
        for (const auto& section : width.index.sections)
        {
            ports.push_back({ slab, e.offset + section.offset, section.size });
        }
        MlaModelStreamingAccess::bind_relocation(width.slot_models.at(slot), ports);
        width.rebind_ns += get_ns_since(start);
    }

    std::unique_ptr<ExpertReader> StreamedMoe::create_reader(bool urgent)
    {
        auto& store                     = *widths_.at(get_single_width()).store;
        const uint64_t size             = store.record_size;
        ExpertReader::DoneFunction done = [this, &store](const ExpertReader::Request& r, bool landed) {
            if (landed && cfg_.settings.debug.verify_crc) { verify_landed(r); }
            store.cache->end_fill(r.entry, landed);
        };
        std::unique_ptr<ExpertReader> reader;
        if (nvme_)
        {
            // Several threads read parts of one record when a batch has fewer records than threads.
            auto fetch = [this](std::span<const ExpertReader::Request> requests, uint32_t part, uint32_t num_parts,
                                bool) {
                nvme_->fetch(requests, part, num_parts);
            };
            reader = std::make_unique<ExpertReader>(fetch, IoThreads, NvmeExpertSource::RecordsPerRequest,
                                                    std::move(done), nvme_->get_max_parts());
        }
        else
        {
            // Whole records: the transport already splits each record into pieces.
            auto fetch = [this, size](std::span<const ExpertReader::Request> requests, uint32_t, uint32_t,
                                      bool is_urgent) {
                std::vector<PcieExpertTransport::Record> records;
                records.reserve(requests.size());
                for (const auto& r : requests) { records.push_back({ r.key.layer, r.key.expert, r.phys }); }
                transport_->fetch(records, size, is_urgent);
            };
            reader = std::make_unique<ExpertReader>(fetch, IoThreads, PcieExpertTransport::RecordsPerRequest,
                                                    std::move(done));
        }
        reader->set_urgent(urgent);
        return reader;
    }

    void StreamedMoe::verify_landed(const ExpertReader::Request& request)
    {
        // Diagnostic: the record as the CPU sees it against record_crc32.bin.
        auto& store     = *widths_.at(get_single_width()).store;
        const auto& e   = store.cache->get_entry(request.entry);
        MlaBuffer& slab = *store.slabs.at(e.slab);
        slab.invalidate_cache(e.offset, store.record_size);
        const auto* data    = static_cast<const uint8_t*>(slab.get_virtual_addr()) + e.offset;
        const size_t at     = static_cast<size_t>(request.key.layer) * cfg_.units.num_experts + request.key.expert;
        const uint32_t want = record_crcs_.at(at);
        const uint32_t got  = compute_crc32(data, store.record_size);
        if (got == want) { return; }
        static std::atomic<uint32_t> s_bad { 0 };
        const uint32_t bad = ++s_bad;
        spdlog::warn("Expert record {}/{} landed with CRC {:08x}, expected {:08x} ({} so far)", request.key.layer,
                     request.key.expert, got, want, bad);
    }

    void StreamedMoe::initialize()
    {
        const auto& s         = cfg_.settings;
        const auto& units     = cfg_.units;
        const uint16_t single = get_single_width();
        MlaModelStreamingAccess::set_host_timing(s.debug.stats);
        auto phase_start     = std::chrono::steady_clock::now();
        const auto log_phase = [&](const char* phase) {
            const auto now = std::chrono::steady_clock::now();
            spdlog::info("Streamed MoE setup: {} in {:.2f} s", phase,
                         std::chrono::duration<double>(now - phase_start).count());
            phase_start = now;
        };
        auto& decode   = widths_.at(single);
        auto store     = std::make_shared<RecordStore>();
        const auto& di = decode.index;
        if (s.source == ExpertStreamingSettings::Source::Nvme)
        {
            const std::filesystem::path dir(s.nvme.records_dir);
            nvme_ = std::make_unique<NvmeExpertSource>(dir.is_absolute() ? dir : files_.get_path(s.nvme.records_dir),
                                                       di.num_layers, di.num_experts, di.record_size);
        }
        else
        {
            PcieExpertTransport::Options transport_options;
            transport_options.queue = s.pcie.queue;
            transport_              = PcieExpertTransport::get_instance(transport_options);
        }
        store->record_size = di.record_size;
        const uint64_t num_entries =
            budget_ ? QwenExpertBudget::Resident + QwenExpertBudget::Scratch :
                      ExpertCache::compute_num_records(s.cache_bytes, di.record_size, di.num_layers, di.num_experts);
        const auto layout = allocate_relocation_layout(
            std::vector<size_t>(num_entries, di.record_size), [&](const RelocationLayout& candidate) {
                store->slabs.clear();
                for (const auto size : candidate.slab_sizes)
                {
                    store->slabs.push_back(
                        std::make_unique<MlaBuffer>(fmt::format("expert_slab{}", store->slabs.size()),
                                                    std::vector<size_t> { size }, "int8", false));
                    store->slabs.back()->allocate();
                }
            });
        store->cache = std::make_unique<ExpertCache>(di.num_layers, di.num_experts, layout.placements);
        log_phase("expert source and cache slabs");
        spdlog::info("Streamed MoE: expert cache of {} records ({:.2f} GiB) in {} slabs, {:.1f}% of {} experts",
                     store->cache->get_num_entries(),
                     static_cast<double>(store->cache->get_num_entries() * di.record_size) / double(1ull << 30),
                     store->slabs.size(),
                     100.0 * store->cache->get_num_entries() / (double(di.num_layers) * di.num_experts),
                     uint64_t(di.num_layers) * di.num_experts);
        for (auto& entry : widths_)
        {
            auto& state = entry.second;
            state.store = store;
            if (!state.grouped.empty()) { continue; }
            state.pool = std::make_unique<ExpertSlotPool>(
                state.num_slots, [this, &state](uint32_t slot, uint32_t entry) { bind_slot(state, slot, entry); });
        }
        decode.store->reader = create_reader(PcieExpertTransport::DemandReadsFirst);
        log_phase("slot pools and reader");
        if (decode.pool)
        {
            const auto bind_start = std::chrono::steady_clock::now();
            decode.pool->bind_all(store->cache->get_num_entries());
            decode.rebind_ns = 0;
            spdlog::info("Streamed MoE: bound {} decode template slots in {:.1f} s", decode.pool->get_num_slots(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_start).count());
            log_phase("relocation binds");
        }

        if (s.debug.verify_crc)
        {
            const auto data    = read_optional(files_, fmt::format("{}/n{}/record_crc32.bin", RecordsDir, single));
            const size_t count = static_cast<size_t>(di.num_layers) * di.num_experts;
            if (!data || data->size() != count * sizeof(uint32_t))
            {
                throw std::runtime_error(
                    "expert_streaming.debug.verify_crc needs record_crc32.bin beside the n1 index");
            }
            record_crcs_.resize(count);
            std::memcpy(record_crcs_.data(), data->data(), data->size());
        }

        // Read-ahead predicts one token's experts: each decode token, and each prompt row of a prefill chunk.
        if (s.qwen35_grouped == "off" && s.prefetch_topk > 0)
        {
            const uint32_t hidden = model_.cfg_.lm_cfg.hidden_size;
            predictor_            = load_predictor(files_, fmt::format("{}/{}", RecordsDir, RouterGates), di.num_layers,
                                                   di.num_experts, hidden);
            if (predictor_ && s.prefetch_far_topk > 0)
            {
                predictor_far_ = load_predictor(files_, fmt::format("{}/{}", RecordsDir, RouterGatesFar), di.num_layers,
                                                di.num_experts, hidden);
            }
            if (!predictor_) { spdlog::warn("Streamed MoE: no {}; expert read-ahead is off", RouterGates); }
        }
        if (predictor_)
        {
            decode.prefetch.resize(s.prefetch_far_topk > 0 ? 2 * PrefetchRing : PrefetchRing);
            for (auto& batch : decode.prefetch) { batch.reader = create_reader(false); }
            spdlog::info("Streamed MoE: read-ahead top {} next layer{}, prefill top {} per row", s.prefetch_topk,
                         s.prefetch_far_topk > 0 ? fmt::format(", top {} two ahead{}", s.prefetch_far_topk,
                                                               predictor_far_ ? " (fitted gates)" : "") :
                                                   std::string {},
                         PrefillPredictTopk);
        }
        // Batches an entry stays pinned. Jobs use the current and previous batch. A read-ahead batch is
        // waited for when its ring entry is reused; prefill read-ahead outlives this and the next layer's batches.
        pin_batches_ = 2;
        if (predictor_)
        {
            const uint64_t rows        = widths_.rbegin()->first;
            const uint64_t per_layer   = std::min<uint64_t>(rows * units.num_experts_per_tok, units.num_experts);
            const auto prefill_batches = static_cast<uint32_t>((per_layer + PrefillBatch - 1) / PrefillBatch);
            pin_batches_               = std::max(PrefetchRing + 1, widths_.size() > 1 ? 2 * prefill_batches + 1 : 0);
        }
        store->cache->set_pin_batches(pin_batches_);

        if (!s.debug.route_dump.empty() && predictor_)
        {
            route_dump_.open(s.debug.route_dump);
            route_dump_hidden_.open(s.debug.route_dump + ".hidden", std::ios::binary);
            route_dump_near_.assign(di.num_layers, {});
            route_dump_far_.assign(di.num_layers, {});
        }
        log_phase("predictors and read-ahead readers");
        if (s.qwen35_grouped != "off")
        {
            // A corpus hot list can omit records required by the selected routing policy.
            std::vector<ExpertKey> keys;
            for (uint32_t layer = di.num_layers; layer-- > 0;)
            {
                for (uint32_t expert = di.num_experts; expert-- > 0;)
                {
                    if (!budget_ || budget_->resident(layer, expert)) { keys.push_back({ layer, expert }); }
                }
            }
            preload_records(keys);
        }
        else if (const auto hot_list = read_optional(files_, fmt::format("{}/{}", RecordsDir, HotList)))
        {
            std::istringstream in(*hot_list);
            preload(in);
        }
    }

    void StreamedMoe::preload(std::istream& hot_list)
    {
        // Fills the cache from the hot list ("layer expert ...", most important first) before the
        // first prompt, leaving keep_free entries for its working set.
        auto& decode = widths_.at(get_single_width());
        auto& cache  = *decode.store->cache;
        std::vector<ExpertKey> keys;
        size_t number = 0;
        for (std::string line; std::getline(hot_list, line);)
        {
            ++number;
            if (line.find_first_not_of(" \t\r") == std::string::npos) { continue; }
            std::istringstream fields(line);
            ExpertKey key;
            if (!(fields >> key.layer >> key.expert) || key.layer >= decode.index.num_layers
                || key.expert >= decode.index.num_experts)
            {
                throw std::runtime_error(fmt::format("{}/{} line {}: not \"layer expert ...\" of this model ({} x {})",
                                                     RecordsDir, HotList, number, decode.index.num_layers,
                                                     decode.index.num_experts));
            }
            keys.push_back(key);
        }
        const size_t keep_free = cfg_.settings.preload.keep_free;
        const size_t capacity  = cache.get_num_entries() > keep_free ? cache.get_num_entries() - keep_free : 0;
        if (keys.size() > capacity) { keys.resize(capacity); }
        preload_records(keys);
    }

    void StreamedMoe::preload_records(const std::vector<ExpertKey>& keys)
    {
        auto& decode     = widths_.at(get_single_width());
        auto& cache      = *decode.store->cache;
        const auto start = std::chrono::steady_clock::now();
        // Acquire the least important first, so the most important end up most recently used.
        std::vector<ExpertReader::Request> reads;
        size_t loaded = 0;
        for (auto it = keys.rbegin(); it != keys.rend(); ++it)
        {
            bool miss         = false;
            const uint32_t id = cache.acquire(*it, miss, /*low_priority=*/true, /*count_use=*/false);
            if (miss) { reads.push_back(make_read(*decode.store, *it, id)); }
            if (reads.size() == PreloadBatch || std::next(it) == keys.rend())
            {
                decode.store->reader->read(reads);
                loaded += reads.size();
                reads.clear();
                cache.begin_batch();
            }
        }
        // Low-priority fills start least recently used; give them hot-list order.
        for (auto it = keys.rbegin(); it != keys.rend(); ++it) { cache.touch(*it); }
        for (uint32_t i = 0; i < pin_batches_; ++i) { cache.begin_batch(); }
        spdlog::info("Streamed MoE: preloaded {} experts in {:.2f} s", loaded,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

    void StreamedMoe::save_usage() const
    {
        // One line per expert, "layer expert uses cached last_use", most used first; written after
        // every answer, so the file is current even if the process is killed.
        const auto& path = cfg_.settings.debug.usage_file;
        if (path.empty()) { return; }
        auto usage = widths_.at(get_single_width()).store->cache->get_usage();
        std::sort(usage.begin(), usage.end(), [](const auto& a, const auto& b) {
            return a.uses != b.uses ? a.uses > b.uses : a.last_use > b.last_use;
        });
        const std::string tmp = path + ".tmp";
        {
            std::ofstream out(tmp);
            for (const auto& u : usage)
            {
                out << u.key.layer << ' ' << u.key.expert << ' ' << u.uses << ' ' << (u.cached ? 1 : 0) << ' '
                    << u.last_use << '\n';
            }
        }
        std::filesystem::rename(tmp, path);
    }

    void StreamedMoe::begin_phase(bool decode)
    {
        decode_phase_                    = decode;
        stats_[decode ? 1 : 0]           = ExpertPhaseStats {};
        stats_[decode ? 1 : 0].mla_start = MlaModelStreamingAccess::get_host_counters();
        last_step_valid_                 = false;
    }

    void StreamedMoe::end_phase(double seconds, uint64_t tokens)
    {
        if (cfg_.settings.debug.stats) { report_stats(decode_phase_, seconds, tokens); }
        if (decode_phase_) { save_usage(); }
    }

    void StreamedMoe::flush(ExpertPhaseStats& stats)
    {
        const auto start = std::chrono::steady_clock::now();
        MlaModelStreamingAccess::submit_queue(QueueDepth);
        MlaModelStreamingAccess::wait_queue();
        stats.mla_wait_ns += get_ns_since(start);
    }

    void StreamedMoe::submit()
    {
        MlaModelStreamingAccess::submit_queue(QueueDepth);
    }

    std::vector<Eigen::bfloat16> StreamedMoe::select_host_topk(std::vector<int32_t>& indices, uint8_t layer)
    {
        // As the MLA router: the top_k largest logits in descending order (ties: lower expert id),
        // weighted by the softmax over those logits when norm_topk_prob, else over all experts.
        const auto& units          = cfg_.units;
        const uint16_t num_experts = units.num_experts;
        const uint16_t top_k       = units.num_experts_per_tok;
        std::vector<Eigen::bfloat16> raw(num_experts);
        if (!router_logits_) { router_logits_ = &model_.get_buffer("n1_router_logits"); }
        router_logits_->download(raw.data());
        std::vector<float> logits(raw.begin(), raw.end());
        std::vector<int32_t> order(num_experts);
        std::iota(order.begin(), order.end(), 0);
        if (budget_)
        {
            std::erase_if(order, [&](int32_t expert) { return !budget_->resident(layer, expert); });
        }
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        const float top = logits[order[0]];
        double denom    = 0.0;
        if (units.norm_topk_prob)
        {
            for (uint16_t j = 0; j < top_k; ++j) { denom += std::exp(double(logits[order[j]]) - top); }
        }
        else
        {
            for (const float l : logits) { denom += std::exp(double(l) - top); }
        }
        std::vector<Eigen::bfloat16> weights(top_k);
        for (uint16_t j = 0; j < top_k; ++j)
        {
            indices[j] = order[j];
            weights[j] = Eigen::bfloat16(float(std::exp(double(logits[order[j]]) - top) / denom));
        }
        return weights;
    }

    void StreamedMoe::queue_expert_chain(uint16_t moe_nt,
                                         uint8_t layer,
                                         std::span<const uint32_t> experts,
                                         std::span<const MlaBufferSlice> weights,
                                         const MlaBufferSlice& output,
                                         const std::function<void()>& after_first_submit)
    {
        // Experts run in batches. Cached experts are queued first, so the MLA runs them while the
        // misses are read, and the next batch's misses are read while a batch runs.
        if (experts.empty()) { throw std::logic_error("Streamed MoE expert chain is empty"); }
        auto& width                     = get_width(moe_nt);
        auto& pool                      = *width.pool;
        auto& store                     = *width.store;
        auto& cache                     = *store.cache;
        auto& stats                     = stats_[decode_phase_ ? 1 : 0];
        const bool fixed                = cfg_.settings.fixed_order;
        const uint64_t rebinds_before   = pool.get_rebinds();
        const uint64_t rebind_ns_before = width.rebind_ns;
        // This layer's read-ahead batches; prefill read-ahead shares the decode width's.
        auto& prefetch_width = moe_nt != 1 ? get_width(get_single_width()) : width;
        std::vector<PrefetchBatch*> prefetches;
        for (size_t ring = 0; ring < prefetch_width.prefetch.size(); ring += PrefetchRing)
        {
            auto& batch = prefetch_width.prefetch[ring + layer % PrefetchRing];
            if (batch.layer == layer) { prefetches.push_back(&batch); }
        }
        std::vector<uint32_t> in_prefetch;
        for (const auto* batch : prefetches)
        {
            for (const auto& key : batch->keys) { in_prefetch.push_back(key.expert); }
        }
        const auto is_prefetched = [&](uint32_t e) {
            return std::find(in_prefetch.begin(), in_prefetch.end(), e) != in_prefetch.end();
        };
        // Waits for this layer's read-ahead record e in the batch that holds it.
        const auto wait_prefetched = [&](uint32_t e) {
            for (auto* batch : prefetches)
            {
                for (size_t i = 0; i < batch->keys.size(); ++i)
                {
                    if (batch->keys[i].expert == e) { return batch->reader->wait_for(i); }
                }
            }
            throw std::logic_error("Expert is not in a read-ahead batch");
        };
        bool prefetch_done = in_prefetch.empty();

        struct Batch
        {
            size_t begin = 0;
            size_t end   = 0;
            std::vector<uint32_t> entries;
            std::vector<bool> miss;
            std::vector<ExpertReader::Request> reads;
        };
        const bool prebind = moe_nt != 1 && !fixed;
        const auto prepare = [&](size_t begin) {
            cache.begin_batch();
            Batch batch;
            batch.begin = begin;
            // Decode runs one token's experts in one batch; prefill flushes every PrefillBatch.
            const size_t batch_size = moe_nt == 1 ? pool.get_num_slots() : PrefillBatch;
            batch.end = std::min(experts.size(), begin + std::min<size_t>(batch_size, pool.get_num_slots()));
            const ReadClaim claim(cache, batch.reads);
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                bool miss = false;
                // Shared cache: prefill must not displace decode's working set.
                uint32_t id = cache.acquire({ layer, experts[j] }, miss, moe_nt != 1);
                if (!miss && !is_prefetched(experts[j]) && cache.is_filling(id))
                {
                    // An earlier read-ahead of this expert is still landing: let it finish.
                    for (auto& ring : prefetch_width.prefetch) { ring.reader->wait_quietly(); }
                    id = cache.acquire({ layer, experts[j] }, miss, moe_nt != 1, /*count_use=*/false);
                }
                batch.entries.push_back(id);
                batch.miss.push_back(miss);
                if (miss) { batch.reads.push_back(make_read(store, { layer, experts[j] }, id)); }
                ++(miss ? stats.misses : stats.hits);
            }
            // Prebind: bind this batch's slots while the MLA runs the previous one, whose slots
            // allocate_slot never picks (the flush before finished every older job).
            if (prebind && begin > 0)
            {
                const uint64_t before = width.rebind_ns;
                for (const uint32_t id : batch.entries) { pool.allocate_slot(id); }
                stats.prebind_ns += width.rebind_ns - before;
            }
            if (!batch.reads.empty()) { store.reader->start(batch.reads); }
            claim.release();
            return batch;
        };

        size_t queued        = 0;
        int current          = 0; // the router (or the dense unit) seeded acc0
        const auto queue_job = [&](const Batch& batch, size_t j) {
            const bool last = ++queued == experts.size();
            std::map<uint8_t, MlaBufferSlice> ifm { { 0, MlaBufferSlice { width.norm_hidden } },
                                                    { 1, weights[j] },
                                                    { 2, MlaBufferSlice { width.acc[current] } } };
            std::map<uint8_t, MlaBufferSlice> ofm { { 0, last ? output : MlaBufferSlice { width.acc[1 - current] } } };
            const uint32_t slot = pool.allocate_slot(batch.entries[j - batch.begin]);
            width.slot_models[slot].add_to_queue(&ifm, &ofm);
            // Submit at once, so the MLA runs this expert while the next is prepared.
            submit();
            if (queued == 1)
            {
                stats.first_submit_ns += get_ns_since(router_done_);
                if (after_first_submit) { after_first_submit(); }
            }
            current = 1 - current;
        };

        Batch batch;
        Batch next;
        // On an error, wait for the demand reads before their requests go out of scope.
        const ReadDrain drain(*store.reader);
        batch = prepare(0);
        stats.prepare_ns += get_ns_since(router_done_);
        while (true)
        {
            pool.begin_batch();
            if (fixed)
            {
                // Accumulate in routing order whatever is cached: the BF16 sum then does not depend
                // on cache contents or read timing. Each job waits only for its own record.
                size_t read = 0;
                for (size_t j = batch.begin; j < batch.end; ++j)
                {
                    const auto wait_start = std::chrono::steady_clock::now();
                    if (batch.miss[j - batch.begin])
                    {
                        store.reader->wait_for(read++);
                        stats.read_ns += get_ns_since(wait_start);
                    }
                    else if (is_prefetched(experts[j]))
                    {
                        if (!prefetch_done) { wait_prefetched(experts[j]); }
                        stats.prefetch_wait_ns += get_ns_since(wait_start);
                        ++stats.prefetch_used;
                    }
                    queue_job(batch, j);
                }
                // Decode runs one batch per layer. A prefill chain has several batches, each of
                // which must wait for its own read-ahead records (wait_for returns once landed).
                if (moe_nt == 1) { prefetch_done = true; }
                if (!batch.reads.empty()) { store.reader->wait(); }
                if (batch.end == experts.size()) { break; }
                next = prepare(batch.end);
                flush(stats);
                batch = std::move(next);
                continue;
            }
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                if (!batch.miss[j - batch.begin] && !is_prefetched(experts[j])) { queue_job(batch, j); }
            }
            // Read-ahead records this layer uses, each queued as soon as it lands; mispredicted
            // reads keep running (the next issue_prefetch waits for them).
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                if (batch.miss[j - batch.begin] || !is_prefetched(experts[j])) { continue; }
                if (!prefetch_done)
                {
                    const auto wait_start = std::chrono::steady_clock::now();
                    wait_prefetched(experts[j]);
                    stats.prefetch_wait_ns += get_ns_since(wait_start);
                }
                ++stats.prefetch_used;
                queue_job(batch, j);
            }
            if (moe_nt == 1) { prefetch_done = true; }
            if (!batch.reads.empty())
            {
                const auto read_start = std::chrono::steady_clock::now();
                store.reader->wait();
                stats.read_ns += get_ns_since(read_start);
            }
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                if (batch.miss[j - batch.begin]) { queue_job(batch, j); }
            }
            if (batch.end == experts.size()) { break; }
            // Start reading the next batch, then let this one finish before its slots are rebound.
            next = prepare(batch.end);
            flush(stats);
            batch = std::move(next);
        }
        stats.expert_jobs += experts.size();
        stats.rebinds += pool.get_rebinds() - rebinds_before;
        stats.rebind_ns += width.rebind_ns - rebind_ns_before;
    }

    void StreamedMoe::issue_prefetch(uint8_t layer, const std::vector<uint32_t>& predicted, bool far)
    {
        auto& width = get_width(get_single_width());
        auto& cache = *width.store->cache;
        auto& batch = width.prefetch[(far ? PrefetchRing : 0) + layer % PrefetchRing];
        // The ring entry's previous batch must finish before its reader is reused; its records are
        // then ordinary cache entries.
        const auto wait_start = std::chrono::steady_clock::now();
        // A failed read-ahead only costs a demand read later (its entry was emptied).
        batch.reader->wait_quietly();
        worker_reuse_wait_ns_ += get_ns_since(wait_start);
        batch.layer = UINT32_MAX;
        batch.keys.clear();
        batch.reads.clear();
        const ReadClaim claim(cache, batch.reads);
        for (const uint32_t e : predicted)
        {
            const ExpertKey key { layer, e };
            if (cache.contains(key)) { continue; }
            bool miss         = false;
            const uint32_t id = cache.acquire(key, miss, /*low_priority=*/true, /*count_use=*/false);
            if (miss)
            {
                batch.reads.push_back(make_read(*width.store, key, id));
                batch.keys.push_back(key);
            }
        }
        worker_prefetches_ += batch.reads.size();
        batch.reader->start(batch.reads);
        claim.release();
        batch.layer = layer;
    }

    std::vector<float> StreamedMoe::read_predictor_input()
    {
        // The router input. Gemma 4 (expert_output_norm) folds the router norm's scale into the
        // gates, so the predictor reads the residual, unit-RMS normalized here.
        const auto& lm        = model_.cfg_.lm_cfg;
        const bool from_resid = cfg_.units.expert_output_norm;
        std::vector<Eigen::bfloat16> hidden_bf16(lm.hidden_size);
        model_.get_buffer(from_resid ? "n1_moe_resid" : "n1_norm_hidden").download(hidden_bf16.data());
        std::vector<float> hidden(hidden_bf16.begin(), hidden_bf16.end());
        if (from_resid)
        {
            double sum_sq = 0.0;
            for (const float v : hidden) { sum_sq += double(v) * v; }
            const float inv =
                1.0f / std::sqrt(float(sum_sq / static_cast<double>(hidden.size())) + float(lm.rms_norm_eps));
            for (float& v : hidden) { v *= inv; }
        }
        return hidden;
    }

    void StreamedMoe::start_decode_prediction(uint8_t layer)
    {
        prediction_worker_.submit([this, layer] {
            const auto& lm      = model_.cfg_.lm_cfg;
            const auto hidden   = read_predictor_input();
            const uint32_t next = layer + 1u;
            auto near           = predictor_->predict(next, hidden, cfg_.settings.prefetch_topk);
            if (route_dump_.is_open()) { route_dump_near_[next] = near; }
            issue_prefetch(static_cast<uint8_t>(next), near, false);
            // The layer after next from the same hidden state, on its own ring; the next layer's own
            // prediction skips the experts these reads already hold.
            if (cfg_.settings.prefetch_far_topk > 0 && next + 1 < lm.num_hidden_layers)
            {
                const auto& predictor = predictor_far_ ? *predictor_far_ : *predictor_;
                auto far              = predictor.predict(next + 1, hidden, cfg_.settings.prefetch_far_topk);
                if (route_dump_.is_open()) { route_dump_far_[next + 1] = far; }
                issue_prefetch(static_cast<uint8_t>(next + 1), far, true);
            }
        });
    }

    void StreamedMoe::start_prefill_prediction(uint8_t layer, uint16_t moe_nt, uint16_t rows)
    {
        prediction_worker_.submit([this, layer, moe_nt, rows] {
            const uint32_t hidden = model_.cfg_.lm_cfg.hidden_size;
            std::vector<Eigen::bfloat16> rows_bf16(static_cast<size_t>(moe_nt) * hidden);
            model_.get_buffer(fmt::format("n{}_norm_hidden", moe_nt)).download(rows_bf16.data());
            std::vector<bool> chosen(cfg_.units.num_experts, false);
            std::vector<uint32_t> predicted;
            std::vector<float> row(hidden);
            const uint32_t next = layer + 1u;
            for (uint16_t t = 0; t < rows; ++t)
            {
                const Eigen::bfloat16* src = rows_bf16.data() + static_cast<size_t>(t) * hidden;
                for (uint32_t i = 0; i < hidden; ++i) { row[i] = float(src[i]); }
                for (const uint32_t e : predictor_->predict(next, row, PrefillPredictTopk))
                {
                    if (!chosen[e])
                    {
                        chosen[e] = true;
                        predicted.push_back(e);
                    }
                }
            }
            issue_prefetch(static_cast<uint8_t>(next), predicted, false);
        });
    }

    void StreamedMoe::run_layer(std::map<uint8_t, MlaBufferSlice>* ifm_map, uint16_t num_tokens, uint8_t layer)
    {
        const auto& units          = cfg_.units;
        const auto& lm             = model_.cfg_.lm_cfg;
        const uint16_t num_experts = units.num_experts;
        const uint16_t top_k       = units.num_experts_per_tok;
        const bool is_last         = layer + 1 == lm.num_hidden_layers;
        const uint16_t moe_nt      = get_moe_width(num_tokens, layer);
        const LayerProgramKey key { num_tokens, layer };
        auto& stats                   = stats_[decode_phase_ ? 1 : 0];
        const ExpertPhaseStats before = stats;
        const auto step_start         = std::chrono::steady_clock::now();
        const bool timed              = cfg_.settings.debug.stats;
        const auto mla_before         = timed ? MlaModelStreamingAccess::get_host_counters() : MlaHostCounters {};
        if (layer == 0 && decode_phase_ && last_step_valid_)
        {
            stats.token_gap_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(step_start - last_step_end_).count());
            stats.token_gap_wait_ns += mla_before.reap_ns - last_step_reap_ns_;
        }

        // Router; then run the previous layer's experts, this layer's mixing units and the router.
        model_.workspace_->stages.router.at(key).add_to_queue(ifm_map);
        if (units.uses_dense_unit(moe_nt))
        {
            // The dense branch only needs the router's residual: queue it behind the router and wait
            // for the router alone, so the MLA runs it while the host routes.
            moe_dense_.at(key).add_to_queue();
            const auto wait_start = std::chrono::steady_clock::now();
            MlaModelStreamingAccess::run_queue_keep_last(1, QueueDepth);
            stats.mla_wait_ns += get_ns_since(wait_start);
        }
        else { flush(stats); }
        if (timed)
        {
            stats.flush_submit_ns += MlaModelStreamingAccess::get_host_counters().submit_ns - mla_before.submit_ns;
        }
        // The prediction started by the previous layer issued this layer's read-ahead meanwhile.
        const auto predict_start = std::chrono::steady_clock::now();
        prediction_worker_.join();
        stats.predict_ns += get_ns_since(predict_start);
        stats.prefetches += worker_prefetches_.exchange(0);
        stats.prefetch_reuse_wait_ns += worker_reuse_wait_ns_.exchange(0);
        router_done_ = std::chrono::steady_clock::now();
        ++stats.layers;

        std::vector<int32_t> indices(static_cast<size_t>(moe_nt) * top_k);
        std::vector<uint32_t> experts;
        std::vector<MlaBufferSlice> weights;
        const bool grouped = cfg_.settings.qwen35_grouped != "off";
        std::vector<Eigen::bfloat16> grouped_values;
        size_t selected = top_k;
        if (moe_nt == 1)
        {
            // Top-k on the host: it dominated the router on the MLA, and the host waits here anyway.
            const auto route_start = std::chrono::steady_clock::now();
            auto values            = select_host_topk(indices, layer);
            if (budget_) { selected = QwenExpertBudget::decode_count(values, layer, decode_phase_); }
            else if (grouped)
            {
                selected =
                    grouped_qwen::decode_count(values, layer, cfg_.settings.qwen35_grouped == "4-2-4", decode_phase_);
            }
            if (!weight_slots_)
            {
                weight_slots_ = &model_.get_buffer("n1_moe_wslots");
                for (uint32_t j = 0; j < top_k; ++j)
                {
                    weight_slot_slices_.emplace_back(weight_slots_, std::vector<uint32_t> { j, 0 },
                                                     std::vector<uint32_t> { 1, 1 });
                }
            }
            weight_slots_->upload(values.data());
            stats.route_ns += get_ns_since(route_start);
        }
        else { model_.get_buffer(fmt::format("n{}_router_indices", moe_nt)).download(indices.data()); }
        for (const int32_t e : indices)
        {
            if (e < 0 || e >= num_experts)
            {
                throw std::runtime_error(
                    fmt::format("MoE router emitted out-of-range expert index {} (layer {})", e, layer));
            }
        }

        if (moe_nt == 1)
        {
            for (size_t j = 0; j < selected; ++j) { experts.push_back(static_cast<uint32_t>(indices[j])); }
            indices.resize(selected);
        }
        else if (grouped)
        {
            grouped_values.resize(indices.size());
            model_.get_buffer(fmt::format("n{}_router_values", moe_nt)).download(grouped_values.data());
            if (budget_)
            {
                budget_->select_prefill(indices, grouped_values, std::min(valid_rows_, moe_nt), layer,
                                        model_.workspace_->rope.has_image_positions);
            }
        }
        else
        {
            // Prefill: one job per expert routed by a prompt row, weighted per token (0 where
            // unrouted). Padding rows of the last chunk keep only the seed; their outputs are unused.
            std::vector<Eigen::bfloat16> values(static_cast<size_t>(moe_nt) * top_k);
            model_.get_buffer(fmt::format("n{}_router_values", moe_nt)).download(values.data());
            const uint16_t valid_rows = std::min<uint16_t>(valid_rows_, moe_nt);
            std::vector<int32_t> position(num_experts, -1);
            for (size_t sel = 0; sel < static_cast<size_t>(valid_rows) * top_k; ++sel)
            {
                const int32_t e = indices[sel];
                if (position[e] < 0)
                {
                    position[e] = static_cast<int32_t>(experts.size());
                    experts.push_back(static_cast<uint32_t>(e));
                }
            }
            if (cfg_.settings.fixed_order)
            {
                // In expert-index order each row's BF16 sum does not depend on the other rows'
                // routing (unrouted experts add an exact zero).
                std::sort(experts.begin(), experts.end());
                for (size_t k = 0; k < experts.size(); ++k) { position[experts[k]] = static_cast<int32_t>(k); }
            }
            MlaBuffer& chain = model_.get_buffer(fmt::format("n{}_moe_chain_weights", moe_nt));
            std::vector<Eigen::bfloat16> token_weights(static_cast<size_t>(num_experts) * moe_nt,
                                                       Eigen::bfloat16(0.0f));
            for (uint16_t t = 0; t < valid_rows; ++t)
            {
                for (uint16_t j = 0; j < top_k; ++j)
                {
                    const size_t sel = static_cast<size_t>(t) * top_k + j;
                    token_weights[static_cast<size_t>(position[indices[sel]]) * moe_nt + t] = values[sel];
                }
            }
            chain.upload(token_weights.data());
            for (size_t k = 0; k < experts.size(); ++k)
            {
                weights.emplace_back(&chain, std::vector<uint32_t> { static_cast<uint32_t>(k * moe_nt), 0 },
                                     std::vector<uint32_t> { moe_nt, 1 });
            }
        }

        // Read-ahead of the next layers on the prediction thread. It starts once the first expert
        // job is submitted: handing it over earlier delayed that submit (MLA idle).
        const bool prefill_predict = moe_nt != 1 && predictor_ && layer + 2 < lm.num_hidden_layers;
        const bool decode_predict  = moe_nt == 1 && decode_phase_ && predictor_ && layer + 1 < lm.num_hidden_layers;
        const uint16_t rows        = std::min<uint16_t>(valid_rows_, moe_nt);
        std::function<void()> start_prediction;
        if (decode_predict)
        {
            start_prediction = [this, layer] {
                start_decode_prediction(layer);
            };
        }
        else if (prefill_predict)
        {
            start_prediction = [this, layer, moe_nt, rows] {
                start_prefill_prediction(layer, moe_nt, rows);
            };
        }
        if (route_dump_.is_open() && moe_nt == 1 && decode_phase_) { dump_route(layer, experts); }
        const std::span<const MlaBufferSlice> chain_weights =
            moe_nt == 1 ? std::span<const MlaBufferSlice>(weight_slot_slices_.data(), experts.size()) :
                          std::span<const MlaBufferSlice>(weights);
        if (grouped) { queue_grouped(moe_nt, layer, indices, grouped_values, chain_output_.at(key)); }
        else { queue_expert_chain(moe_nt, layer, experts, chain_weights, chain_output_.at(key), start_prediction); }
        if (units.expert_output_norm) { moe_combine_.at(key).add_to_queue(); }
        if (is_last) { final_head_.at(key).add_to_queue(); }

        const uint64_t step_ns   = get_ns_since(step_start);
        const uint64_t accounted = (stats.mla_wait_ns - before.mla_wait_ns) + (stats.read_ns - before.read_ns)
                                   + (stats.rebind_ns - before.rebind_ns);
        stats.host_ns += step_ns > accounted ? step_ns - accounted : 0;
        if (is_last)
        {
            last_step_end_     = std::chrono::steady_clock::now();
            last_step_valid_   = true;
            last_step_reap_ns_ = timed ? MlaModelStreamingAccess::get_host_counters().reap_ns : 0;
        }
    }

    void StreamedMoe::dump_route(uint8_t layer, std::span<const uint32_t> experts)
    {
        // Per decode layer: token, layer, routed experts "e:s" (s: h cached, p read ahead, m miss), and
        // the near/far predictions; <file>.hidden gets the predictor input (BF16), for the gate fit.
        auto& width = get_width(get_single_width());
        std::vector<uint32_t> in_prefetch;
        for (size_t ring = 0; ring < width.prefetch.size(); ring += PrefetchRing)
        {
            const auto& batch = width.prefetch[ring + layer % PrefetchRing];
            if (batch.layer == layer)
            {
                for (const auto& k : batch.keys) { in_prefetch.push_back(k.expert); }
            }
        }
        std::string line = fmt::format("{} {} routed", route_dump_tokens_, layer);
        for (const uint32_t e : experts)
        {
            const bool pre = std::find(in_prefetch.begin(), in_prefetch.end(), e) != in_prefetch.end();
            const char s   = pre ? 'p' : width.store->cache->contains({ layer, e }) ? 'h' : 'm';
            line += fmt::format(" {}:{}", e, s);
        }
        line += " near";
        for (const uint32_t e : route_dump_near_[layer]) { line += fmt::format(" {}", e); }
        line += " far";
        for (const uint32_t e : route_dump_far_[layer]) { line += fmt::format(" {}", e); }
        route_dump_ << line << '\n';
        const auto input = read_predictor_input();
        const std::vector<Eigen::bfloat16> hidden(input.begin(), input.end());
        route_dump_hidden_.write(reinterpret_cast<const char*>(hidden.data()),
                                 static_cast<std::streamsize>(hidden.size() * sizeof(Eigen::bfloat16)));
        route_dump_near_[layer].clear();
        route_dump_far_[layer].clear();
        if (layer + 1u == model_.cfg_.lm_cfg.num_hidden_layers) { ++route_dump_tokens_; }
    }

    void StreamedMoe::report_stats(bool decode, double seconds, uint64_t tokens) const
    {
        const auto& s  = stats_[decode ? 1 : 0];
        const auto mla = MlaModelStreamingAccess::get_host_counters() - s.mla_start;
        const auto ms  = [](uint64_t ns) {
            return static_cast<double>(ns) / 1e6;
        };
        const double lookups   = double(s.hits + s.misses);
        const uint64_t record  = widths_.at(get_single_width()).index.record_size;
        const std::string line = fmt::format(
            "[moe-stats] {} tokens={} time={:.3f}s | layers={} expert_jobs={} hits={} misses={} hit_rate={:.1f}% "
            "read={:.2f}GB | mla_wait={:.0f}ms read_wait={:.0f}ms rebind={:.0f}ms ({} rebinds, {:.1f}us each) "
            "host_other={:.0f}ms | prefetch={} used={} predict={:.0f}ms prefetch_wait={:.0f}ms "
            "prefetch_reuse_wait={:.0f}ms first_submit_gap={:.0f}ms route={:.0f}ms prebind={:.0f}ms prepare={:.0f}ms "
            "token_gap={:.0f}ms token_gap_wait={:.0f}ms flush_submit={:.0f}ms | mla_tile={:.0f}ms ({:.1f}ms/token) | "
            "jobs={} submit={:.0f}ms (extents={:.0f}ms runner={:.0f}ms; "
            "{} jobs submitted with none in flight: runner={:.0f}ms) reap={:.0f}ms (wait={:.0f}ms)",
            decode ? "decode" : "prefill", tokens, seconds, s.layers, s.expert_jobs, s.hits, s.misses,
            lookups ? 100.0 * double(s.hits) / lookups : 0.0, double(s.misses) * double(record) / 1e9,
            ms(s.mla_wait_ns), ms(s.read_ns), ms(s.rebind_ns), s.rebinds,
            s.rebinds ? double(s.rebind_ns) / 1e3 / double(s.rebinds) : 0.0, ms(s.host_ns), s.prefetches,
            s.prefetch_used, ms(s.predict_ns), ms(s.prefetch_wait_ns), ms(s.prefetch_reuse_wait_ns),
            ms(s.first_submit_ns), ms(s.route_ns), ms(s.prebind_ns), ms(s.prepare_ns), ms(s.token_gap_ns),
            ms(s.token_gap_wait_ns), ms(s.flush_submit_ns), double(mla.tile_us) / 1e3,
            tokens ? double(mla.tile_us) / 1e3 / double(tokens) : 0.0, mla.jobs, ms(mla.submit_ns), ms(mla.extents_ns),
            ms(mla.runner_ns), mla.idle_jobs, ms(mla.idle_runner_ns), ms(mla.reap_ns), ms(mla.wait_ns));
        spdlog::info("{}", line);
    }

} // namespace simaai::llima
