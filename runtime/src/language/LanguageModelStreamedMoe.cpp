#include "language/ExpertRouting.hpp"
#include "language/LanguageModelState.hpp"
#include <algorithm>
#include <cmath>
#include <fmt/std.h>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace simaai::llima
{
    void LanguageModel::init_grouped_experts(bool preload, bool shared)
    {
        const auto kernels = get_env_string("SIMA_LLIMA_EXPERT_GROUPED_DIR", "");
        const auto policy  = get_env_string("SIMA_LLIMA_EXPERT_DECODE_POLICY", "full");
        if (policy != "full" && policy != "4-2-4")
        {
            throw std::invalid_argument("SIMA_LLIMA_EXPERT_DECODE_POLICY must be full or 4-2-4");
        }
        if (policy != "full" && kernels.empty())
        {
            throw std::invalid_argument("4-2-4 routing requires SIMA_LLIMA_EXPERT_GROUPED_DIR");
        }
        if (kernels.empty()) { return; }
        const auto& moe = cfg_.lm_cfg.moe_cfg.value();
        if (!preload || !shared || get_env_flag("SIMA_LLIMA_BATCHED_DISPATCH")
            || (expert_packed_tokens_ != 16 && expert_packed_tokens_ != 8) || !expert_widths_.contains(128)
            || !expert_widths_.contains(1) || expert_widths_.size() != 2 || cfg_.lm_cfg.hidden_size != 2048
            || cfg_.lm_cfg.num_hidden_layers != 40 || moe.num_experts != 256 || moe.num_experts_per_tok != 8
            || !moe.host_topk)
        {
            throw std::invalid_argument("Grouped Qwen3.5-35B-A3B requires n1/n128, host top-8, 8 or 16 packed rows, "
                                        "shared cache with preload and batched dispatch disabled");
        }
        auto& decode  = expert_widths_.at(1);
        auto& prefill = expert_widths_.at(128);
        if (!decode.fused || decode.fused->num_slots() != 8 || decode.slots->num_slots() < 8
            || prefill.index->record_size != 1585152)
        {
            throw std::invalid_argument("Expected the merged INT4 expert bank and fused top-8 decode template");
        }
        const auto kernel = [&](const char* name) {
            const auto path = std::filesystem::path(kernels) / name;
            if (!std::filesystem::is_regular_file(path) || !std::filesystem::file_size(path))
            {
                throw std::invalid_argument("Missing Qwen expert kernel " + path.string());
            }
            return path;
        };
        const std::vector<MlaBufferSlice> inputs {
            MlaBufferSlice { &get_buffer("n128_norm_hidden") },
            MlaBufferSlice { &get_buffer("n128_moe_acc0") },
            MlaBufferSlice { &get_buffer("n128_moe_selectors"), { 0, 0 }, { 8u * expert_packed_tokens_, 128 } },
            MlaBufferSlice { &get_buffer("n128_moe_chain_weights"), { 0, 0 }, { 8u * expert_packed_tokens_, 1 } },
        };
        const std::vector<MlaBufferSlice> outputs { MlaBufferSlice { &get_buffer("n128_moe_acc1") } };
        prefill.grouped_prefill = std::make_unique<FusedExpertTemplate>(
            *prefill.index, kernel(expert_packed_tokens_ == 8 ? "prefill8x8.elf" : "prefill8x16.elf"), 8,
            ExpertWidthState::PrefillInstances, inputs, outputs);
        if (policy == "4-2-4")
        {
            const auto make_decode = [&](uint32_t count, const char* name) {
                std::vector<MlaBufferSlice> ifms { MlaBufferSlice { &get_buffer("n1_norm_hidden") },
                                                   MlaBufferSlice { &get_buffer("n1_moe_acc0") } };
                for (uint32_t i = 0; i < count; ++i)
                {
                    ifms.emplace_back(&get_buffer("n1_moe_wslots"), std::vector<uint32_t> { i, 0 },
                                      std::vector<uint32_t> { 1, 1 });
                }
                const std::vector<MlaBufferSlice> ofms { MlaBufferSlice { &get_buffer("n1_moe_acc1") } };
                return std::make_unique<FusedExpertTemplate>(*decode.index, kernel(name), count, 2, ifms, ofms);
            };
            decode.decode_two  = make_decode(2, "decode2.elf");
            decode.decode_four = make_decode(4, "decode4.elf");
            logger_->warn("Experimental Qwen 4-2-4 routing reduces decode experts and may change outputs");
        }
    }

    void LanguageModel::init_expert_streaming()
    {
        const auto shared_budget_text = get_env_string("SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES", std::string {});
        const bool preload            = get_env_flag("SIMA_LLIMA_EXPERT_PRELOAD_ALL");
        const bool progress           = get_env_flag("SIMA_LLIMA_EXPERT_LOAD_PROGRESS");
        init_grouped_experts(preload, !shared_budget_text.empty());
        std::shared_ptr<ExpertCache> shared_cache;
        if (!shared_budget_text.empty())
        {
            const uint64_t shared_budget = std::stoull(shared_budget_text);
            if (!shared_budget || expert_widths_.empty())
            {
                throw std::invalid_argument("Shared expert cache needs a positive budget and expert widths");
            }
            // Prefer the prefill index so the existing retained-prefix admission policy is kept.
            const ExpertIndex* reference = nullptr;
            for (const auto& [nt, width] : expert_widths_)
            {
                if (!reference || nt > reference->num_tokens) { reference = width.index.get(); }
            }
            for (const auto& [nt, width] : expert_widths_)
            {
                const auto& index = *width.index;
                bool compatible =
                    index.num_layers == reference->num_layers && index.num_experts == reference->num_experts
                    && index.record_size == reference->record_size
                    && index.source_record_size == reference->source_record_size
                    && index.record_copies == reference->record_copies
                    && index.requantize_config == reference->requantize_config
                    && index.alignment == reference->alignment && index.sections.size() == reference->sections.size()
                    && index.layer_files.size() == reference->layer_files.size();
                for (size_t i = 0; compatible && i < index.sections.size(); ++i)
                {
                    const auto& a = index.sections[i];
                    const auto& b = reference->sections[i];
                    compatible    = a.name == b.name && a.offset == b.offset && a.size == b.size;
                }
                for (size_t i = 0; compatible && i < index.layer_files.size(); ++i)
                {
                    compatible = std::filesystem::equivalent(index.layer_files[i], reference->layer_files[i]);
                }
                if (!compatible)
                {
                    throw std::invalid_argument("Shared expert cache requires identical record layouts and the same "
                                                "weight files for every width");
                }
            }
            const auto start = std::chrono::steady_clock::now();
            shared_cache     = std::make_shared<ExpertCache>(*reference, shared_budget, expert_options_.slab_bytes);
            if (progress)
            {
                fmt::print(stderr, "[moe-load] shared cache allocated in {:.3f}s\n",
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
        }
        for (auto& [num_tokens, width] : expert_widths_)
        {
            const auto& index          = *width.index;
            const uint64_t all_records = index.record_size * index.num_layers * index.num_experts;
            const uint64_t budget = num_tokens == 1 ? expert_options_.cache_bytes : expert_options_.prefill_cache_bytes;
            width.cache           = shared_cache ? shared_cache :
                                                   std::make_shared<ExpertCache>(index, std::min(budget, all_records),
                                                                                 expert_options_.slab_bytes);
            width.store           = std::make_unique<ExpertStore>(index, expert_options_.io_threads);
            logger_->info("Streamed MoE n{}: records in {}, {} slots, {} read threads, fused decode {}", num_tokens,
                          index.dir, width.slots->num_slots(), expert_options_.io_threads, width.fused ? "on" : "off");
        }
        if (preload)
        {
            if (!shared_cache) { throw std::invalid_argument("Expert preload requires a shared cache"); }
            auto& width          = expert_widths_.at(1);
            const auto& index    = *width.index;
            const uint64_t count = uint64_t(index.num_layers) * index.num_experts;
            if (width.cache->num_entries() != count)
            {
                throw std::invalid_argument("Expert preload requires capacity for every trained expert");
            }
            const auto start = std::chrono::steady_clock::now();
            for (uint32_t layer = 0; layer < index.num_layers; ++layer)
            {
                width.cache->begin_batch();
                std::vector<ExpertStore::Request> requests;
                requests.reserve(index.num_experts);
                for (uint32_t expert = 0; expert < index.num_experts; ++expert)
                {
                    bool miss        = false;
                    const auto entry = width.cache->acquire({ layer, expert }, miss);
                    if (miss) { requests.push_back({ { layer, expert }, &width.cache->entry(entry) }); }
                }
                width.store->read(requests);
                logger_->info("Expert preload: {}/{} layers", layer + 1, index.num_layers);
                if (progress)
                {
                    fmt::print(stderr, "[moe-load] preloaded {}/{} layers in {:.3f}s\n", layer + 1, index.num_layers,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                }
            }
            logger_->info("Expert preload complete: {} records in {:.3f}s (model initialization)", count,
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        expert_trace_   = get_env_flag("SIMA_LLIMA_EXPERT_TRACE", false);
        prefetch_early_ = get_env_flag("SIMA_LLIMA_EXPERT_PREFETCH_EARLY", true);
        expert_stats_   = get_env_flag("SIMA_LLIMA_EXPERT_STATS", false);

        {
            const std::string min_weight = get_env_string("SIMA_LLIMA_EXPERT_MIN_WEIGHT", std::string {});
            expert_min_weight_           = min_weight.empty() ? 0.0f : std::stof(min_weight);
            // Skipping keeps ~6 of 10 experts per layer; predicting 10 then mostly reads experts
            // that never run (80B, 8 GiB cap: 10.3 tok/s with top-10, 11.3 with top-7).
            if (expert_min_weight_ > 0.0f && get_env_string("SIMA_LLIMA_EXPERT_PREFETCH_TOPK", std::string {}).empty())
            {
                expert_options_.prefetch_topk = std::min<uint32_t>(expert_options_.prefetch_topk, 7);
            }
        }

        if (expert_options_.prefetch_topk > 0)
        {
            auto& width       = expert_widths_.at(1);
            expert_predictor_ = ExpertPredictor::load(expert_options_.dir / "router_gates.bin", width.index->num_layers,
                                                      width.index->num_experts, cfg_.lm_cfg.hidden_size);
            if (expert_predictor_)
            {
                prediction_worker_ = std::make_unique<BackgroundWorker>();
                width.prefetch.resize(3);
                for (auto& batch : width.prefetch)
                {
                    batch.store = std::make_unique<ExpertStore>(*width.index, expert_options_.prefetch_io_threads ?
                                                                                  expert_options_.prefetch_io_threads :
                                                                                  expert_options_.io_threads);
                }
                // Read-ahead records must survive until their layer runs.
                width.cache->set_pin_batches(1 + expert_options_.prefetch_ahead);
                logger_->info("Streamed MoE: expert prefetch, top {}, {} layer(s) ahead", expert_options_.prefetch_topk,
                              expert_options_.prefetch_ahead);
            }
        }
        {
            const std::string short_tokens = get_env_string("SIMA_LLIMA_SHORT_PREFILL_TOKENS", std::string {});
            short_prefill_tokens_          = short_tokens.empty() ? 0 : static_cast<uint16_t>(std::stoul(short_tokens));
        }
        if (get_env_flag("SIMA_LLIMA_EXPERT_SELFTEST", false)) { expert_selftest(); }
    }


    void LanguageModel::expert_selftest()
    {
        // The template ELF carries expert (layer 0, expert 0)'s weights in its reloc sections, and the
        // record of that expert holds the same bytes. Running the template unbound and then bound to
        // the record must give identical outputs; a difference means the reloc ports were bound in
        // the wrong order or at the wrong offsets.
        auto& width            = expert_widths_.at(1);
        MlaBuffer& norm_hidden = get_buffer("n1_norm_hidden");
        MlaBuffer& weight      = get_buffer("n1_moe_w0");
        MlaBuffer& acc0        = get_buffer("n1_moe_acc0");
        MlaBuffer& acc1        = get_buffer("n1_moe_acc1");
        const uint32_t hidden  = cfg_.lm_cfg.hidden_size;
        std::vector<Eigen::bfloat16> x(hidden), zeros(hidden, Eigen::bfloat16(0.0f)), out_a(hidden), out_b(hidden);
        for (uint32_t i = 0; i < hidden; ++i) { x[i] = Eigen::bfloat16(std::sin(0.37f * i)); }
        const Eigen::bfloat16 one(1.0f);
        norm_hidden.upload(x.data());
        weight.upload(&one);
        acc0.upload(zeros.data());
        std::map<uint8_t, MlaBufferSlice> ifm {
            { 0, MlaBufferSlice { &norm_hidden } },
            { 1, MlaBufferSlice { &weight } },
            { 2, MlaBufferSlice { &acc0 } },
        };
        std::map<uint8_t, MlaBufferSlice> ofm { { 0, MlaBufferSlice { &acc1 } } };
        MlaModelWithBuffer unbound(reserve_elf("n1_moe_expert_template"), {}, {});
        unbound.ifms_ = { MlaBufferSlice { &norm_hidden }, MlaBufferSlice { &weight }, MlaBufferSlice { &acc0 } };
        unbound.ofms_ = { MlaBufferSlice { &acc1 } };
        unbound.run(&ifm, &ofm);
        acc1.download(out_a.data());

        width.cache->begin_batch();
        width.slots->begin_batch();
        bool miss         = false;
        const uint32_t id = width.cache->acquire({ 0, 0 }, miss);
        if (miss)
        {
            const ExpertStore::Request request { { 0, 0 }, &width.cache->entry(id) };
            width.store->read(std::span<const ExpertStore::Request>(&request, 1));
        }
        acc0.upload(zeros.data());
        width.slots->slot_for(id, *width.cache).run(&ifm, &ofm);
        acc1.download(out_b.data());

        size_t differ = 0;
        for (uint32_t i = 0; i < hidden; ++i) { differ += float(out_a[i]) != float(out_b[i]); }
        logger_->info(
            "Expert self-test: unbound vs record (0,0): {} of {} outputs differ; out[0..3] = {} {} {} / {} {} {}",
            differ, hidden, float(out_a[0]), float(out_a[1]), float(out_a[2]), float(out_b[0]), float(out_b[1]),
            float(out_b[2]));
    }


    void LanguageModel::queue_expert_chain(uint16_t moe_nt,
                                           uint8_t layer_idx,
                                           std::span<const uint32_t> experts,
                                           std::span<const MlaBufferSlice> weights,
                                           const MlaBufferSlice& output,
                                           const std::function<void()>& while_reading,
                                           std::span<const MlaBufferSlice> selectors)
    {
        // Experts run in batches of one slot each. Within a batch, experts already in the cache are
        // queued first while the misses are read from storage.
        // While a batch executes, the next batch's misses are already being read. The cache keeps
        // the current and previous batch resident, so read-ahead never evicts a pending expert.
        if (experts.empty()) { throw std::logic_error("Streamed MoE expert chain is empty"); }
        auto& width         = expert_widths_.at(moe_nt);
        auto& pool          = *width.slots;
        auto& cache         = *width.cache;
        auto& stats         = moe_stats_[moe_phase_];
        const auto ns_since = [](std::chrono::steady_clock::time_point t) {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count());
        };
        const uint64_t rebinds_before   = pool.rebinds();
        const uint64_t rebind_ns_before = pool.rebind_ns();
        // Experts read ahead for this layer may still be in flight; they are queued only after the
        // prefetch reads finish, everything else goes first.
        // This layer's read-ahead batch (decode only). The prediction thread writes other slots only.
        auto* prefetch = width.prefetch.empty() ? nullptr : &width.prefetch[layer_idx % width.prefetch.size()];
        if (prefetch && prefetch->layer != layer_idx) { prefetch = nullptr; }
        std::vector<uint32_t> in_prefetch;
        if (prefetch)
        {
            for (const auto& key : prefetch->keys) { in_prefetch.push_back(key.expert); }
        }
        const auto is_prefetched = [&](uint32_t e) {
            return std::find(in_prefetch.begin(), in_prefetch.end(), e) != in_prefetch.end();
        };
        // Index of this layer's prefetched expert e in its read-ahead batch (keys[i] is reads[i]).
        const auto prefetch_request = [&](uint32_t e) {
            for (size_t i = 0; i < prefetch->keys.size(); ++i)
            {
                if (prefetch->keys[i].expert == e) { return i; }
            }
            throw std::logic_error("Expert is not in the prefetch batch");
        };
        bool prefetch_done = in_prefetch.empty();
        MlaBuffer* acc[2]  = {
            &get_buffer(fmt::format("n{}_moe_acc0", moe_nt)),
            &get_buffer(fmt::format("n{}_moe_acc1", moe_nt)),
        };
        MlaBuffer* norm_hidden = &get_buffer(fmt::format("n{}_norm_hidden", moe_nt));

        struct Batch
        {
            size_t begin = 0;
            size_t end   = 0;
            std::vector<uint32_t> entries;
            std::vector<bool> miss;
            std::vector<ExpertStore::Request> reads;
        };
        const auto prepare = [&](size_t begin) {
            cache.begin_batch();
            Batch batch;
            batch.begin = begin;
            // Decode runs one token's experts in one batch; prefill flushes every prefill_batch.
            const size_t batch_size = moe_nt == 1 ? pool.num_slots() : expert_options_.prefill_batch;
            batch.end               = std::min(experts.size(), begin + std::min<size_t>(batch_size, pool.num_slots()));
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                bool miss         = false;
                const uint32_t id = cache.acquire({ layer_idx, experts[j] }, miss);
                batch.entries.push_back(id);
                batch.miss.push_back(miss);
                if (miss) { batch.reads.push_back({ { layer_idx, experts[j] }, &cache.entry(id) }); }
                ++(miss ? stats.misses : stats.hits);
            }
            if (!batch.reads.empty()) { width.store->start(batch.reads); }
            return batch;
        };

        if (width.grouped_prefill)
        {
            auto& fused          = *width.grouped_prefill;
            const uint32_t group = fused.num_slots();
            const uint32_t rows  = group * expert_packed_tokens_;
            if (experts.size() % group || while_reading)
            {
                throw std::logic_error("Expected complete, resident prefill groups");
            }
            auto* selector         = &get_buffer("n128_moe_selectors");
            auto* scales           = &get_buffer("n128_moe_chain_weights");
            const auto start_ns    = fused.rebind_ns();
            const auto start_count = fused.rebinds();
            cache.begin_batch();
            std::vector<uint32_t> entries;
            entries.reserve(experts.size());
            for (auto expert : experts)
            {
                bool miss = false;
                entries.push_back(cache.acquire({ layer_idx, expert }, miss));
                if (miss) { throw std::logic_error("Grouped prefill requires all expert records resident"); }
                ++stats.hits;
            }
            for (uint32_t begin = 0; begin < experts.size(); begin += group)
            {
                const uint32_t job = begin / group;
                // Bound the number of queued bindings. Runner reaps jobs before changing a shared program's relocation.
                if (job && job % ExpertWidthState::PrefillInstances == 0) { flush(stats); }
                auto& model           = fused.bind(std::span<const uint32_t>(entries).subspan(begin, group), cache);
                const uint32_t offset = begin * expert_packed_tokens_;
                std::map<uint8_t, MlaBufferSlice> ifm {
                    { 0, MlaBufferSlice { norm_hidden } },
                    { 1, MlaBufferSlice { acc[job % 2] } },
                    { 2, MlaBufferSlice { selector, { offset, 0 }, { rows, moe_nt } } },
                    { 3, MlaBufferSlice { scales, { offset, 0 }, { rows, 1 } } }
                };
                const bool last = begin + group == experts.size();
                std::map<uint8_t, MlaBufferSlice> ofm { { 0, last ? output : MlaBufferSlice { acc[1 - job % 2] } } };
                model.add_to_queue(&ifm, &ofm);
                if (!begin) { stats.first_queue_ns += ns_since(router_done_); }
            }
            stats.expert_jobs += experts.size() / group;
            stats.rebinds += fused.rebinds() - start_count;
            stats.rebind_ns += fused.rebind_ns() - start_ns;
            return;
        }

        auto* decode_kernel = width.fused.get();
        if (width.decode_two && experts.size() == 2) { decode_kernel = width.decode_two.get(); }
        if (width.decode_four && experts.size() == 4) { decode_kernel = width.decode_four.get(); }
        if (moe_nt == 1 && decode_kernel && experts.size() % decode_kernel->num_slots() == 0
            && pool.num_slots() >= experts.size())
        {
            // Fused decode keeps every selected expert in order, using one or more groups.
            // All records are pinned before any group is queued.
            Batch batch = prepare(0);
            if (while_reading) { while_reading(); }
            bool any_prefetched = false;
            for (size_t j = 0; j < experts.size(); ++j)
            {
                if (!batch.miss[j] && is_prefetched(experts[j]))
                {
                    any_prefetched = true;
                    ++stats.prefetch_used;
                }
            }
            if (any_prefetched && !prefetch_done)
            {
                const auto wait_start = std::chrono::steady_clock::now();
                prefetch->store->wait();
                stats.prefetch_wait_ns += ns_since(wait_start);
            }
            if (!batch.reads.empty())
            {
                const auto read_start = std::chrono::steady_clock::now();
                width.store->wait();
                stats.read_ns += ns_since(read_start);
            }
            auto& fused                    = *decode_kernel;
            const uint64_t fused_rebinds   = fused.rebinds();
            const uint64_t fused_rebind_ns = fused.rebind_ns();
            const size_t group             = fused.num_slots();
            int current                    = 0;
            for (size_t begin = 0; begin < experts.size(); begin += group)
            {
                auto& model = fused.bind(std::span<const uint32_t>(batch.entries).subspan(begin, group), cache);
                std::map<uint8_t, MlaBufferSlice> ifm { { 0, MlaBufferSlice { norm_hidden } },
                                                        { 1, MlaBufferSlice { acc[current] } } };
                for (size_t j = 0; j < group; ++j) { ifm.emplace(static_cast<uint8_t>(j + 2), weights[begin + j]); }
                const bool last = begin + group == experts.size();
                std::map<uint8_t, MlaBufferSlice> ofm { { 0, last ? MlaBufferSlice { output } :
                                                                    MlaBufferSlice { acc[1 - current] } } };
                model.add_to_queue(&ifm, &ofm);
                current = 1 - current;
            }
            stats.first_queue_ns += ns_since(router_done_);
            stats.expert_jobs += experts.size();
            stats.rebinds += fused.rebinds() - fused_rebinds;
            stats.rebind_ns += fused.rebind_ns() - fused_rebind_ns;
            return;
        }

        size_t queued        = 0;
        int current          = 0; // the router seeded acc0
        const auto queue_job = [&](const Batch& batch, size_t j) {
            const bool last = ++queued == experts.size();
            std::map<uint8_t, MlaBufferSlice> ifm {
                { 0, MlaBufferSlice { norm_hidden } },
                { 1, weights[j] },
                { 2, MlaBufferSlice { acc[current] } },
            };
            if (!selectors.empty())
            {
                if (selectors.size() != experts.size()) { throw std::logic_error("Packed selector/job mismatch"); }
                ifm.emplace(3, selectors[j]);
            }
            std::map<uint8_t, MlaBufferSlice> ofm {
                { 0, last ? output : MlaBufferSlice { acc[1 - current] } },
            };
            if (expert_trace_)
            {
                spdlog::info("expert job n{} layer {} expert {} entry {} chain {}/{} miss {}", moe_nt, layer_idx,
                             experts[j], batch.entries[j - batch.begin], queued - 1, experts.size(),
                             static_cast<bool>(batch.miss[j - batch.begin]));
            }
            pool.slot_for(batch.entries[j - batch.begin], cache).add_to_queue(&ifm, &ofm);
            if (queued == 1) { stats.first_queue_ns += ns_since(router_done_); }
            current = 1 - current;
        };

        Batch batch = prepare(0);
        while (true)
        {
            pool.begin_batch();
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                if (!batch.miss[j - batch.begin] && !is_prefetched(experts[j])) { queue_job(batch, j); }
            }
            bool any_prefetched = false;
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                any_prefetched |= !batch.miss[j - batch.begin] && is_prefetched(experts[j]);
            }
            if (any_prefetched)
            {
                // Wait only for the prefetched records this layer uses, each queued as soon as it
                // lands; mispredicted reads keep running (the next _issue_prefetch waits for them).
                // Earlier, a full wait() here often waited for the next layer's batch instead, since
                // the prediction thread had already replaced it.
                for (size_t j = batch.begin; j < batch.end; ++j)
                {
                    if (batch.miss[j - batch.begin] || !is_prefetched(experts[j])) { continue; }
                    if (!prefetch_done)
                    {
                        const auto wait_start = std::chrono::steady_clock::now();
                        prefetch->store->wait_for(prefetch_request(experts[j]));
                        stats.prefetch_wait_ns += ns_since(wait_start);
                    }
                    ++stats.prefetch_used;
                    queue_job(batch, j);
                }
                prefetch_done = true;
            }
            // Next-layer prediction starts only now: its first step waits for and then replaces the
            // prefetch batch, so this layer's prefetched records must be consumed first.
            if (while_reading && batch.begin == 0) { while_reading(); }
            if (!batch.reads.empty())
            {
                const auto read_start = std::chrono::steady_clock::now();
                width.store->wait();
                stats.read_ns += ns_since(read_start);
            }
            for (size_t j = batch.begin; j < batch.end; ++j)
            {
                if (batch.miss[j - batch.begin]) { queue_job(batch, j); }
            }
            if (batch.end == experts.size()) { break; }
            // Start reading the next batch, then let this one finish before its slots are rebound.
            Batch next = prepare(batch.end);
            flush(stats);
            batch = std::move(next);
        }
        stats.expert_jobs += experts.size();
        stats.rebinds += pool.rebinds() - rebinds_before;
        stats.rebind_ns += pool.rebind_ns() - rebind_ns_before;
    }


    std::vector<Eigen::bfloat16> LanguageModel::host_topk(std::vector<int32_t>& indices)
    {
        // Same selection as the MLA router: the top_k largest logits in descending order (ties keep
        // the lower expert id), weighted by the softmax over those logits when norm_topk_prob
        // (renormalized top-k), else by the softmax over all experts.
        const auto& moe            = cfg_.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;
        std::vector<Eigen::bfloat16> raw(num_experts);
        get_buffer("n1_router_logits").download(raw.data());
        std::vector<float> logits(raw.begin(), raw.end());
        std::vector<int32_t> order(num_experts);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        const float top = logits[order[0]];
        double denom    = 0.0;
        if (moe.norm_topk_prob)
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


    void LanguageModel::run_streamed_moe_post(std::map<uint8_t, MlaBufferSlice>* ifm_map,
                                              uint16_t num_tokens,
                                              uint8_t layer_idx)
    {
        const auto& moe            = cfg_.lm_cfg.moe_cfg.value();
        const uint16_t num_experts = moe.num_experts;
        const uint16_t top_k       = moe.num_experts_per_tok;
        const bool is_last         = (layer_idx == cfg_.lm_cfg.num_hidden_layers - 1);
        const uint16_t moe_nt      = is_last ? 1 : num_tokens;
        const LayerProgramKey model_key { num_tokens, layer_idx };

        // Router: attention projection (attention layers), residual, norm, top-k and the
        // shared-expert accumulator seed. Flush so the selected experts can be read back.
        auto& stats                     = moe_stats_[moe_phase_];
        const auto step_start           = std::chrono::steady_clock::now();
        const uint64_t accounted_before = stats.mla_wait_ns + stats.read_ns + stats.rebind_ns;
        workspace_->stages.router.at(model_key).add_to_queue(ifm_map);
        // Run the previous layer's experts, this layer's mixing unit and the router. The helper
        // thread started by the previous layer predicts this layer's experts and issues their
        // prefetch reads meanwhile; it is joined before the cache is used again.
        flush(stats);
        if (prediction_worker_)
        {
            const auto predict_start = std::chrono::steady_clock::now();
            prediction_worker_->join();
            stats.predict_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - predict_start)
                    .count();
        }
        router_done_ = std::chrono::steady_clock::now();
        ++stats.layers;

        // Opt-in diagnostics for comparing grouped and token-wise prefill. Disabled
        // during benchmarks; downloads synchronize the accelerator queue.
        const char* trace_directory = std::getenv("COUPANG_MOE_TRACE_DIR");
        static thread_local std::map<std::pair<int, int>, uint64_t> s_trace_steps;
        const uint64_t trace_step = trace_directory ? s_trace_steps[{ moe_phase_, layer_idx }]++ : 0;
        const auto trace_buffer   = [&](const char* label, MlaBuffer& buffer) {
            if (!trace_directory) { return; }
            std::filesystem::create_directories(trace_directory);
            std::vector<uint8_t> bytes(buffer.get_num_elems() * buffer.get_elem_size());
            buffer.download(bytes.data());
            const auto path = std::filesystem::path(trace_directory)
                              / fmt::format("phase{}_step{}_n{}_layer{}_{}.bin", moe_phase_, trace_step, num_tokens,
                                              layer_idx, label);
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            if (!file) { throw std::runtime_error("Failed to write MoE diagnostic trace"); }
        };
        if (trace_directory)
        {
            trace_buffer("norm", get_buffer(fmt::format("n{}_norm_hidden", moe_nt)));
            trace_buffer("seed", get_buffer(fmt::format("n{}_moe_acc0", moe_nt)));
            if (is_last)
            {
                trace_buffer("last_input", get_buffer(fmt::format("n{}_buffer1", num_tokens)));
                trace_buffer("last_attention", get_buffer(fmt::format("n{}_buffer3", num_tokens)));
                trace_buffer("last_gate", get_buffer(fmt::format("n{}_buffer_gate", num_tokens)));
            }
        }

        std::vector<int32_t> indices(static_cast<size_t>(moe_nt) * top_k);
        uint16_t route_count = top_k;
        std::vector<Eigen::bfloat16> slot_values; // decode: the selected experts' weights
        if (moe_nt == 1 && moe.host_topk)
        {
            // Top-k on the host: it is ~86% of the router's MLA time, and the host waits here anyway.
            const auto route_start = std::chrono::steady_clock::now();
            slot_values            = host_topk(indices);
            route_count =
                select_qwen35_routes(slot_values, layer_idx, moe_phase_ == 1 && expert_widths_.at(1).decode_two);
            get_buffer("n1_moe_wslots").upload(slot_values.data());
            stats.route_ns +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - route_start)
                    .count();
        }
        else { get_buffer(fmt::format("n{}_router_indices", moe_nt)).download(indices.data()); }
        std::vector<uint32_t> experts;
        std::vector<MlaBufferSlice> weights;
        std::vector<MlaBufferSlice> selectors;
        if (moe_nt == 1)
        {
            for (const int32_t e : indices)
            {
                if (e < 0 || e >= num_experts)
                {
                    throw std::runtime_error(
                        fmt::format("MoE router emitted out-of-range expert index {} (layer {})", e, layer_idx));
                }
            }

            if (expert_min_weight_ > 0.0f && slot_values.empty())
            {
                slot_values.resize(top_k);
                get_buffer("n1_router_values").download(slot_values.data());
            }
            for (uint16_t j = 0; j < route_count; ++j)
            {
                // Values are sorted descending; always keep the top expert.
                if (j > 0 && !slot_values.empty() && float(slot_values[j]) < expert_min_weight_) { break; }
                experts.push_back(static_cast<uint32_t>(indices[j]));
                if (moe.host_topk)
                {
                    weights.emplace_back(&get_buffer("n1_moe_wslots"), std::vector<uint32_t> { j, 0 },
                                         std::vector<uint32_t> { 1, 1 });
                }
                else { weights.emplace_back(&get_buffer(fmt::format("n1_moe_w{}", j))); }
            }
        }
        else
        {
            // Prefill: one job per expert activated by a real prompt row, weighted per token (0
            // where unrouted). Padding rows of the last chunk keep only the shared expert; their
            // outputs are never used, so their routing would only add experts to run.
            std::vector<Eigen::bfloat16> values(static_cast<size_t>(moe_nt) * top_k);
            get_buffer(fmt::format("n{}_router_values", moe_nt)).download(values.data());
            const uint16_t valid_rows = std::min<uint16_t>(moe_valid_rows_, moe_nt);
            auto& chain               = get_buffer(fmt::format("n{}_moe_chain_weights", moe_nt));
            if (expert_widths_.at(moe_nt).grouped_prefill)
            {
                auto& selector_buffer = get_buffer("n128_moe_selectors");
                // The router barrier completed the previous layer's selector reads.
                auto* data = static_cast<Eigen::bfloat16*>(selector_buffer.get_virtual_addr());
                if (!data || selector_buffer.get_buf_len() != selector_buffer.get_num_elems() * sizeof(*data))
                {
                    throw std::logic_error("Expected contiguous BF16 selectors");
                }
                std::vector<Eigen::bfloat16> scales(chain.get_num_elems());
                experts = pack_grouped_experts(indices, values, valid_rows, expert_packed_tokens_,
                                               { data, selector_buffer.get_num_elems() }, scales);
                selector_buffer.flush_cache(0, experts.size() * expert_packed_tokens_ * moe_nt * sizeof(*data));
                chain.upload(scales.data());
            }
            else
            {
                auto routes = route_prompt_experts(indices, values, moe_nt, valid_rows, num_experts, top_k);
                experts     = std::move(routes.experts);
                const auto& token_weights = routes.weights;
                chain.upload(token_weights.data());
                for (size_t k = 0; k < experts.size(); ++k)
                {
                    weights.emplace_back(&chain, std::vector<uint32_t> { static_cast<uint32_t>(k * moe_nt), 0 },
                                         std::vector<uint32_t> { moe_nt, 1 });
                }
                if (expert_packed_tokens_)
                {
                    auto& selector_buffer = get_buffer(fmt::format("n{}_moe_selectors", moe_nt));
                    std::vector<Eigen::bfloat16> selection(selector_buffer.get_num_elems(), Eigen::bfloat16(0.0f));
                    std::vector<uint32_t> packed_experts;
                    std::vector<MlaBufferSlice> packed_weights;
                    for (size_t k = 0; k < experts.size(); ++k)
                    {
                        std::vector<uint16_t> rows;
                        for (uint16_t t = 0; t < valid_rows; ++t)
                        {
                            if (float(token_weights[k * moe_nt + t]) != 0.0f) { rows.push_back(t); }
                        }
                        for (size_t begin = 0; begin < rows.size(); begin += expert_packed_tokens_)
                        {
                            const size_t job = packed_experts.size();
                            const size_t end = std::min(rows.size(), begin + expert_packed_tokens_);
                            if ((job + 1) * expert_packed_tokens_ * moe_nt > selection.size())
                            {
                                throw std::logic_error("Packed expert selector capacity exceeded");
                            }
                            for (size_t r = begin; r < end; ++r)
                            {
                                selection[(job * expert_packed_tokens_ + r - begin) * moe_nt + rows[r]] =
                                    Eigen::bfloat16(1.0f);
                            }
                            packed_experts.push_back(experts[k]);
                            packed_weights.push_back(weights[k]);
                            selectors.emplace_back(
                                &selector_buffer,
                                std::vector<uint32_t> { static_cast<uint32_t>(job * expert_packed_tokens_), 0 },
                                std::vector<uint32_t> { expert_packed_tokens_, moe_nt });
                        }
                    }
                    selector_buffer.upload(selection.data());
                    experts = std::move(packed_experts);
                    weights = std::move(packed_weights);
                }
            }
        }

        // Decode read-ahead: from this layer's normalized hidden state, predict the experts of the
        // next prefetch_ahead layers on a helper thread and read the uncached ones. With
        // SIMA_LLIMA_EXPERT_PREFETCH_EARLY (default 1) this starts right after the router readback,
        // concurrently with queuing this layer's experts (the cache is locked; each layer has its
        // own read-ahead batch); with 0 it starts once this layer's cached experts are queued.
        const bool prefetch =
            moe_nt == 1 && moe_phase_ == 1 && expert_predictor_ && layer_idx + 1 < cfg_.lm_cfg.num_hidden_layers;
        const auto start_prediction = [&] {
            const uint32_t last =
                std::min<uint32_t>(layer_idx + expert_options_.prefetch_ahead, cfg_.lm_cfg.num_hidden_layers - 1);
            prediction_worker_->submit([this, layer_idx, last] {
                // n1_norm_hidden is final once the router finished, and expert jobs only read it.
                std::vector<Eigen::bfloat16> hidden_bf16(cfg_.lm_cfg.hidden_size);
                get_buffer("n1_norm_hidden").download(hidden_bf16.data());
                const std::vector<float> hidden(hidden_bf16.begin(), hidden_bf16.end());
                for (uint32_t target = layer_idx + 1u; target <= last; ++target)
                {
                    const auto predicted = expert_predictor_->predict(target, hidden, expert_options_.prefetch_topk);
                    issue_prefetch(static_cast<uint8_t>(target), predicted);
                }
            });
        };
        if (prefetch && prefetch_early_) { start_prediction(); }
        queue_expert_chain(moe_nt, layer_idx, experts, weights, streamed_moe_output_.at(model_key),
                           prefetch && !prefetch_early_ ? std::function<void()>(start_prediction) :
                                                          std::function<void()> {},
                           selectors);
        if (trace_directory)
        {
            flush(stats);
            trace_buffer("output", *streamed_moe_output_.at(model_key).get_buf_ptr());
        }
        if (is_last) { final_head_model_map_.at(model_key).add_to_queue(); }
        const uint64_t step_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - step_start).count();
        const uint64_t accounted = stats.mla_wait_ns + stats.read_ns + stats.rebind_ns - accounted_before;
        stats.host_ns += step_ns > accounted ? step_ns - accounted : 0;
    }


    void LanguageModel::flush(ExpertPhaseStats& stats)
    {
        const auto wait_start = std::chrono::steady_clock::now();
        MlaModelWithBuffer::run_queue();
        stats.mla_wait_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait_start).count();
    }


    void LanguageModel::issue_prefetch(uint8_t layer_idx, const std::vector<uint32_t>& predicted)
    {
        auto& width = expert_widths_.at(1);
        auto& stats = moe_stats_[moe_phase_];
        auto& batch = width.prefetch[layer_idx % width.prefetch.size()];
        // The slot's previous batch (an earlier layer, or an earlier prediction for this layer) must
        // finish before the store is reused; its records are then ordinary cache entries.
        const auto wait_start = std::chrono::steady_clock::now();
        batch.store->wait();
        stats.prefetch_reuse_wait_ns +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait_start).count();
        batch.layer = layer_idx;
        batch.keys.clear();
        batch.reads.clear();
        for (const uint32_t e : predicted)
        {
            const ExpertKey key { layer_idx, e };
            if (width.cache->contains(key)) { continue; }
            bool miss         = false;
            const uint32_t id = width.cache->acquire(key, miss, expert_options_.prefetch_low_priority);
            if (miss)
            {
                batch.reads.push_back({ key, &width.cache->entry(id) });
                batch.keys.push_back(key);
            }
        }
        stats.prefetches += batch.reads.size();
        batch.store->start(batch.reads);
    }

    void LanguageModel::report_moe_stats(int phase, double seconds, uint64_t tokens)
    {
        const auto& s = moe_stats_[phase];
        logger_->info("[moe-stats] {} tokens={} time={:.3f}s layers={} expert_jobs={} hits={} misses={} "
                      "mla_wait={:.1f}ms nvme_read={:.1f}ms rebind={:.1f}ms rebinds={} host_other={:.1f}ms "
                      "prefetch={} used={} predict={:.1f}ms prefetch_wait={:.1f}ms prefetch_reuse_wait={:.1f}ms "
                      "first_queue_gap={:.1f}ms route={:.1f}ms",
                      phase == 0 ? "prefill" : "decode", tokens, seconds, s.layers, s.expert_jobs, s.hits, s.misses,
                      s.mla_wait_ns / 1e6, s.read_ns / 1e6, s.rebind_ns / 1e6, s.rebinds, s.host_ns / 1e6, s.prefetches,
                      s.prefetch_used, s.predict_ns / 1e6, s.prefetch_wait_ns / 1e6, s.prefetch_reuse_wait_ns / 1e6,
                      s.first_queue_ns / 1e6, s.route_ns / 1e6);
    }
} // namespace simaai::llima
