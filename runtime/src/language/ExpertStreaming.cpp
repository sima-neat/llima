#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include <Eigen/Dense>
#include <fmt/format.h>
#include <fmt/std.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "language/ExpertStreaming.hpp"

namespace simaai::llima
{

    namespace
    {

        uint64_t env_u64(const char* name, uint64_t default_value)
        {
            const std::string value = get_env_string(name, std::string {});
            if (value.empty()) { return default_value; }
            return std::stoull(value);
        }


    } // namespace

    ExpertIndex ExpertIndex::load(const std::filesystem::path& dir)
    {
        std::ifstream file(dir / "index.json");
        if (!file) { throw std::runtime_error(fmt::format("Expert index not found: {}", dir / "index.json")); }
        const auto json = nlohmann::json::parse(file);
        // Version 2 marks virtual/transformed records. Older runtimes must reject
        // those indices instead of reading source files with the destination stride.
        const auto format = json.at("format").get<std::string>();
        if (format != "sima-llima-expert-records/1" && format != "sima-llima-expert-records/2")
        {
            throw std::runtime_error(fmt::format("Unsupported expert record format in {}", dir));
        }
        ExpertIndex index;
        index.dir                = dir;
        index.num_layers         = json.at("num_layers");
        index.num_experts        = json.at("num_experts");
        index.num_tokens         = json.value("num_tokens", 1u);
        index.record_size        = json.at("record_size");
        index.source_record_size = json.value("source_record_size", index.record_size);
        if (json.contains("record_copies"))
        {
            for (const auto& item : json.at("record_copies"))
            {
                ExpertIndex::RecordCopy copy { item.at("source"), item.at("destination"), item.at("size") };
                if (!copy.size || copy.source % 64 || copy.destination % 64 || copy.size % 64
                    || copy.source > index.source_record_size || copy.size > index.source_record_size - copy.source
                    || copy.destination > index.record_size || copy.size > index.record_size - copy.destination)
                {
                    throw std::invalid_argument("Expert record copy exceeds source or destination bounds");
                }
                for (const auto& previous : index.record_copies)
                {
                    if (copy.destination < previous.destination + previous.size
                        && previous.destination < copy.destination + copy.size)
                    {
                        throw std::invalid_argument("Expert record copies overlap in destination");
                    }
                }
                index.record_copies.push_back(copy);
            }
        }
        if (json.contains("requantize_config"))
        {
            index.requantize_config =
                std::filesystem::weakly_canonical(dir / json.at("requantize_config").get<std::string>());
            index.requantizer = std::make_shared<ExpertRequantizer>(index.requantize_config);
            if (!index.record_copies.empty() || index.requantizer->source_size != index.source_record_size
                || index.requantizer->destination_size != index.record_size)
            {
                throw std::invalid_argument("Incompatible expert requantization configuration");
            }
        }
        if (!index.requantizer && index.record_copies.empty() && index.source_record_size != index.record_size)
        {
            throw std::invalid_argument("Different source record size requires record copies");
        }
        index.alignment = json.at("section_alignment");
        for (const auto& section : json.at("sections"))
        {
            index.sections.push_back({ section.at("name"), section.at("offset"), section.at("size") });
        }
        std::set<std::string> names;
        for (const auto& section : index.sections)
        {
            if (section.name.empty() || !names.insert(section.name).second)
            {
                throw std::invalid_argument("Expert index needs unique, nonempty section names");
            }
        }
        index.layer_files.resize(index.num_layers);
        for (const auto& [layer, name] : json.at("layer_files").items())
        {
            index.layer_files.at(std::stoul(layer)) = dir / name.get<std::string>();
        }
        if (!index.num_layers || !index.num_experts || !index.record_size || !index.source_record_size
            || index.sections.empty() || !std::has_single_bit(index.alignment) || index.alignment < sizeof(void*)
            || index.record_size % index.alignment || index.source_record_size % index.alignment)
        {
            throw std::runtime_error("Expert record size must be a multiple of its alignment");
        }
        for (const auto& section : index.sections)
        {
            if (!section.size || section.offset > index.record_size
                || section.size > index.record_size - section.offset)
            {
                throw std::invalid_argument("Expert section exceeds record bounds");
            }
        }
        return index;
    }

    ExpertCache::ExpertCache(const ExpertIndex& index, uint64_t capacity_bytes, uint64_t slab_bytes) :
        index_(index), entry_of_key_(static_cast<size_t>(index.num_layers) * index.num_experts, -1)
    {
        const uint64_t records_per_slab = slab_bytes / index.record_size;
        if (records_per_slab == 0) { throw std::invalid_argument("Expert slab is smaller than one expert record"); }
        const uint64_t num_records = std::min<uint64_t>(capacity_bytes / index.record_size,
                                                        static_cast<uint64_t>(index.num_layers) * index.num_experts);
        if (num_records == 0) { throw std::invalid_argument("Expert cache holds no records"); }
        if (index.num_tokens > 1 && env_u64("SIMA_LLIMA_EXPERT_PREFILL_RETAIN_PREFIX", 0))
        {
            const uint64_t scratch = env_u64("SIMA_LLIMA_EXPERT_PREFILL_SCRATCH_RECORDS", 512);
            if (scratch == 0 || scratch >= num_records)
            {
                throw std::invalid_argument(
                    "Prefill retained cache needs a positive scratch pool smaller than the cache");
            }
            protected_records_ = static_cast<uint32_t>(num_records - scratch);
            spdlog::info("Prefill retained cache: {} fixed expert records, {} evictable scratch records",
                         protected_records_, scratch);
        }
        const uint64_t num_slabs = (num_records + records_per_slab - 1) / records_per_slab;
        entries_.reserve(num_records);
        for (uint64_t s = 0; s < num_slabs; ++s)
        {
            const uint64_t count = std::min(records_per_slab, num_records - s * records_per_slab);
            auto slab            = std::make_unique<MlaBuffer>(
                fmt::format("expert_slab{}", s), std::vector<size_t> { static_cast<size_t>(count * index.record_size) },
                "int8", false);
            slab->allocate();
            for (uint64_t r = 0; r < count; ++r) { entries_.push_back({ slab.get(), r * index.record_size }); }
            slabs_.push_back(std::move(slab));
        }
        spdlog::info("Expert cache: {} records ({:.2f} GiB) in {} slabs, {:.1f}% of {} experts", num_records,
                     num_records * index.record_size / double(1ull << 30), num_slabs,
                     100.0 * num_records / (double(index.num_layers) * index.num_experts),
                     uint64_t(index.num_layers) * index.num_experts);
    }

    uint32_t ExpertCache::acquire(ExpertKey key, bool& miss, bool low_priority)
    {
        std::lock_guard lock(mutex_);
        const int64_t k     = record_index(key);
        const int32_t found = entry_of_key_.at(static_cast<size_t>(k));
        if (found >= 0)
        {
            auto& entry = entries_[found];
            if (!low_priority) { entry.last_use = ++clock_; }
            entry.pinned_epoch = epoch_;
            miss               = false;
            ++hits_;
            return static_cast<uint32_t>(found);
        }
        // Evict the least-recently-used entry not needed by the current batch.
        uint32_t victim = std::numeric_limits<uint32_t>::max();
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        // A fixed admission set survives a prompt's cyclic layer scans. Its entries are
        // never used for other keys; all remaining keys share the ordinary pinned LRU pool.
        if (k >= 0 && static_cast<uint64_t>(k) < protected_records_)
        {
            victim = static_cast<uint32_t>(k);
            if (entries_[victim].key >= 0) { throw std::logic_error("Retained expert cache key mismatch"); }
        }
        const bool fixed_entry = victim != std::numeric_limits<uint32_t>::max();
        for (uint32_t i = protected_records_; !fixed_entry && i < entries_.size(); ++i)
        {
            const auto& entry = entries_[i];
            // Pinned by one of the last pin_batches_ batches (0 = never acquired).
            if (entry.pinned_epoch != 0 && entry.pinned_epoch + pin_batches_ > epoch_) { continue; }
            if (entry.key < 0)
            {
                victim = i;
                break;
            }
            if (entry.last_use < oldest)
            {
                oldest = entry.last_use;
                victim = i;
            }
        }
        if (victim == std::numeric_limits<uint32_t>::max())
        {
            throw std::runtime_error(
                "Expert cache is smaller than one batch of experts; raise SIMA_LLIMA_EXPERT_CACHE_BYTES");
        }
        auto& entry = entries_[victim];
        if (entry.key >= 0) { entry_of_key_[static_cast<size_t>(entry.key)] = -1; }
        entry.key                             = k;
        entry.last_use                        = low_priority ? 0 : ++clock_;
        entry.pinned_epoch                    = epoch_;
        entry_of_key_[static_cast<size_t>(k)] = static_cast<int32_t>(victim);
        miss                                  = true;
        ++misses_;
        return victim;
    }

    struct ExpertStore::Impl
    {
        const ExpertIndex& index;
        std::vector<int> fds;
        std::vector<bool> direct;
        std::vector<std::thread> threads;
        std::mutex mutex;
        std::condition_variable work_ready;
        std::condition_variable work_done;
        std::vector<Request> batch;
        // Each record is read as `chunks` pieces by different threads, so a single miss is not
        // limited to one read in flight (decode layers usually miss only one expert).
        uint64_t chunks     = 1;
        uint64_t chunk_size = 0;
        size_t next { 0 };
        size_t remaining = 0;
        std::vector<uint64_t> parts_left; // per request: chunks still being read
        uint64_t generation = 0;
        bool stop           = false;
        std::string error;

        explicit Impl(const ExpertIndex& idx) : index(idx) {}

        void read_one(const Request& request, uint64_t chunk, uint8_t* bounce)
        {
            const int fd         = fds.at(request.key.layer);
            const uint64_t begin = chunk * chunk_size;
            if (begin >= index.source_record_size) { return; }
            const uint64_t size = std::min(chunk_size, index.source_record_size - begin);
            const off_t offset  = static_cast<off_t>(request.key.expert) * index.source_record_size + begin;
            uint64_t done       = 0;
            while (done < size)
            {
                const ssize_t n = pread(fd, bounce + done, size - done, offset + done);
                if (n <= 0)
                {
                    throw std::runtime_error(fmt::format("Expert read failed: layer {} expert {}: {}",
                                                         request.key.layer, request.key.expert,
                                                         n == 0 ? "end of file" : std::strerror(errno)));
                }
                done += static_cast<uint64_t>(n);
            }
            if (index.requantizer)
            {
                std::vector<uint8_t> converted(index.record_size);
                index.requantizer->convert({ bounce, size }, converted);
                request.entry->slab->upload_raw(converted.data(), request.entry->offset, index.record_size, true);
            }
            else if (!index.record_copies.empty())
            {
                // Copy each intersection directly into its final MLA location. Destination
                // ranges are disjoint and cache-line aligned; the batch barrier waits for
                // every chunk before the expert can execute. Alignment gaps are not ELF
                // relocation payloads and need not be materialized on each cache miss.
                for (const auto& copy : index.record_copies)
                {
                    const uint64_t first = std::max(begin, copy.source);
                    const uint64_t last  = std::min(begin + size, copy.source + copy.size);
                    if (first < last)
                    {
                        request.entry->slab->upload_raw(bounce + first - begin,
                                                        request.entry->offset + copy.destination + first - copy.source,
                                                        last - first, true);
                    }
                }
            }
            else { request.entry->slab->upload_raw(bounce, request.entry->offset + begin, size, true); }
        }

        ~Impl()
        {
            {
                std::lock_guard lock(mutex);
                stop = true;
            }
            work_ready.notify_all();
            for (auto& thread : threads) { thread.join(); }
            for (int fd : fds)
            {
                if (fd >= 0) { close(fd); }
            }
        }

        using Bounce = std::unique_ptr<uint8_t, decltype(&std::free)>;
        void start_worker()
        {
            void* raw = nullptr;
            if (posix_memalign(&raw, index.alignment, index.source_record_size) != 0) { throw std::bad_alloc(); }
            Bounce bounce(static_cast<uint8_t*>(raw), &std::free);
            threads.emplace_back([this, buf = std::move(bounce)] { worker(buf.get()); });
        }
        void worker(uint8_t* data)
        {
            uint64_t seen = 0;
            for (;;)
            {
                {
                    std::unique_lock lock(mutex);
                    work_ready.wait(lock, [&] { return stop || generation != seen; });
                    if (stop) { return; }
                    seen = generation;
                }
                for (;;)
                {
                    size_t i;
                    {
                        std::lock_guard lock(mutex);
                        if (generation != seen || next >= batch.size() * chunks) { break; }
                        i = next++;
                    }
                    try
                    {
                        read_one(batch[i / chunks], i % chunks, data);
                    }
                    catch (const std::exception& e)
                    {
                        std::lock_guard lock(mutex);
                        if (error.empty()) { error = e.what(); }
                    }
                    std::lock_guard lock(mutex);
                    const bool request_done = --parts_left[i / chunks] == 0;
                    if (--remaining == 0 || request_done) { work_done.notify_all(); }
                }
            }
        }
    };

    ExpertStore::ExpertStore(const ExpertIndex& index, uint32_t io_threads) : impl_(std::make_unique<Impl>(index))
    {
        for (const auto& path : index.layer_files)
        {
            const bool buffered = env_u64("SIMA_LLIMA_EXPERT_BUFFERED_IO", 0) != 0;
            int fd              = path.empty() ? -1 : open(path.c_str(), O_RDONLY | (buffered ? 0 : O_DIRECT));
            bool direct         = !buffered && fd >= 0;
            if (fd < 0 && !path.empty())
            {
                fd = open(path.c_str(), O_RDONLY); // e.g. tmpfs, NFS
            }
            if (fd < 0 && !path.empty())
            {
                throw std::runtime_error(fmt::format("Cannot open expert file {}: {}", path, std::strerror(errno)));
            }
            impl_->fds.push_back(fd);
            impl_->direct.push_back(direct);
        }
        for (uint32_t t = 0; t < std::max<uint32_t>(1, io_threads); ++t) { impl_->start_worker(); }
    }

    ExpertStore::~ExpertStore() = default;

    void ExpertStore::start(std::span<const Request> requests)
    {
        if (requests.empty()) { return; }
        std::lock_guard lock(impl_->mutex);
        if (impl_->remaining != 0) { throw std::logic_error("ExpertStore: previous batch still running"); }
        impl_->batch.assign(requests.begin(), requests.end());
        impl_->next = 0;
        // Split records only when there are fewer records than threads to keep busy.
        const uint64_t threads = impl_->threads.size();
        impl_->chunks          = (impl_->index.requantizer || requests.size() >= threads) ?
                                     1 :
                                     (threads + requests.size() - 1) / requests.size();
        impl_->chunk_size =
            ((impl_->index.source_record_size + impl_->chunks - 1) / impl_->chunks + 4095) / 4096 * 4096;
        impl_->remaining = requests.size() * impl_->chunks;
        impl_->parts_left.assign(requests.size(), impl_->chunks);
        impl_->error.clear();
        ++impl_->generation;
        impl_->work_ready.notify_all();
    }

    void ExpertStore::wait()
    {
        std::unique_lock lock(impl_->mutex);
        impl_->work_done.wait(lock, [&] { return impl_->remaining == 0; });
        if (!impl_->error.empty())
        {
            std::string error = std::move(impl_->error);
            impl_->error.clear();
            throw std::runtime_error(error);
        }
    }

    void ExpertStore::wait_for(size_t index)
    {
        std::unique_lock lock(impl_->mutex);
        if (index >= impl_->parts_left.size()) { throw std::out_of_range("ExpertStore::wait_for: no such request"); }
        impl_->work_done.wait(lock, [&] { return impl_->parts_left[index] == 0 || !impl_->error.empty(); });
        if (!impl_->error.empty())
        {
            std::string error = std::move(impl_->error);
            impl_->error.clear();
            throw std::runtime_error(error);
        }
    }

    ExpertSlotPool::ExpertSlotPool(const ExpertIndex& index,
                                   const std::filesystem::path& template_elf,
                                   uint32_t num_slots,
                                   const std::vector<MlaBufferSlice>& ifms,
                                   const std::vector<MlaBufferSlice>& ofms) : index_(index)
    {
        slots_.reserve(num_slots);
        for (uint32_t s = 0; s < num_slots; ++s)
        {
            slots_.push_back({ std::make_unique<MlaModelWithBuffer>(template_elf, ifms, ofms) });
            slots_.back().lru = lru_.insert(lru_.end(), s);
        }
        slot_of_entry_.reserve(num_slots * 2);
    }

    FusedExpertTemplate::FusedExpertTemplate(const ExpertIndex& index,
                                             const std::filesystem::path& template_elf,
                                             uint32_t num_slots,
                                             uint32_t num_instances,
                                             const std::vector<MlaBufferSlice>& ifms,
                                             const std::vector<MlaBufferSlice>& ofms) : num_slots_(num_slots)
    {
        // Port order is the sorted section name; single-digit slot ids keep the renamed names in
        // slot-major order under plain string comparison.
        if (num_slots == 0 || num_slots > 10)
        {
            throw std::invalid_argument(fmt::format("Fused expert template supports 1-10 slots, got {}", num_slots));
        }
        const std::string base = "experts.0.";

        for (uint32_t slot = 0; slot < num_slots; ++slot)
        {
            for (const auto& section : index.sections)
            {
                const auto at = section.name.find(base);
                if (at == std::string::npos)
                {
                    throw std::runtime_error(
                        fmt::format("Expert record section {} does not name expert 0", section.name));
                }
                std::string name = section.name;
                name.replace(at, base.size(), fmt::format("experts.{}.", slot));
                ports_.emplace(std::move(name), Port { slot, section.offset, section.size });
            }
        }

        for (uint32_t i = 0; i < num_instances; ++i)
        {
            instances_.push_back(std::make_unique<MlaModelWithBuffer>(template_elf, ifms, ofms));
        }
    }

    MlaModelWithBuffer& FusedExpertTemplate::bind(std::span<const uint32_t> entry_ids, ExpertCache& cache)
    {
        if (entry_ids.size() != num_slots_)
        {
            throw std::invalid_argument(
                fmt::format("Fused expert template needs {} entries, got {}", num_slots_, entry_ids.size()));
        }
        const auto start = std::chrono::steady_clock::now();
        std::map<std::string, MlaRelocBinding> relocs;
        for (const auto& [name, port] : ports_)
        {
            const auto& entry = cache.entry(entry_ids[port.slot]);
            relocs.emplace(name, MlaRelocBinding { entry.slab, entry.offset + port.offset, port.size });
        }
        auto& model = *instances_[next_];
        next_       = (next_ + 1) % instances_.size();
        model.bind_expert_sections(std::move(relocs));
        ++rebinds_;
        rebind_ns_ +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        return model;
    }

    MlaModelWithBuffer& ExpertSlotPool::slot_for(uint32_t entry_id, ExpertCache& cache)
    {
        // O(1): a slot already bound to this entry is reused; otherwise the least recently used
        // slot not used in this batch is rebound.
        Slot* chosen = nullptr;
        if (const auto found = slot_of_entry_.find(entry_id); found != slot_of_entry_.end())
        {
            chosen = &slots_[found->second];
        }
        else
        {
            for (auto it = lru_.rbegin(); it != lru_.rend(); ++it)
            {
                if (slots_[*it].used_epoch != epoch_)
                {
                    chosen = &slots_[*it];
                    break;
                }
            }
            if (!chosen) { throw std::runtime_error("Every expert template slot is in use by this batch"); }
            const auto rebind_start = std::chrono::steady_clock::now();
            const auto& entry       = cache.entry(entry_id);
            std::map<std::string, MlaRelocBinding> relocs;
            for (const auto& section : index_.sections)
            {
                relocs.emplace(section.name,
                               MlaRelocBinding { entry.slab, entry.offset + section.offset, section.size });
            }
            chosen->model->bind_expert_sections(std::move(relocs));
            // Publish the binding only after Runner has validated every relocation.
            if (chosen->entry_id >= 0) { slot_of_entry_.erase(static_cast<uint32_t>(chosen->entry_id)); }
            slot_of_entry_[entry_id] = static_cast<uint32_t>(chosen - slots_.data());
            chosen->entry_id         = entry_id;
            ++rebinds_;
            rebind_ns_ +=
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - rebind_start)
                    .count();
        }
        lru_.splice(lru_.begin(), lru_, chosen->lru);
        chosen->used_epoch = epoch_;
        return *chosen->model;
    }

    std::unique_ptr<ExpertPredictor>
    ExpertPredictor::load(const std::filesystem::path& file, uint32_t num_layers, uint32_t num_experts, uint32_t hidden)
    {
        std::ifstream in(file, std::ios::binary);
        if (!in) { return nullptr; }
        auto predictor          = std::make_unique<ExpertPredictor>();
        predictor->num_layers_  = num_layers;
        predictor->num_experts_ = num_experts;
        predictor->hidden_      = hidden;
        const size_t count      = static_cast<size_t>(num_layers) * num_experts * hidden;
        std::vector<uint16_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(count * 2));
        if (static_cast<size_t>(in.gcount()) != count * 2)
        {
            throw std::runtime_error(fmt::format("Router gate file {} is truncated", file));
        }
        predictor->gates_.resize(count);
        predictor->row_scales_.resize(static_cast<size_t>(num_layers) * num_experts);
        std::vector<float> row(hidden);
        for (size_t r = 0; r < predictor->row_scales_.size(); ++r)
        {
            float amax = 0.0f;
            for (uint32_t i = 0; i < hidden; ++i)
            {
                const uint32_t bits = static_cast<uint32_t>(raw[r * hidden + i]) << 16; // BF16 -> FP32
                std::memcpy(&row[i], &bits, 4);
                amax = std::max(amax, std::fabs(row[i]));
            }
            const float scale         = amax > 0.0f ? amax / 127.0f : 1.0f;
            predictor->row_scales_[r] = scale;
            for (uint32_t i = 0; i < hidden; ++i)
            {
                predictor->gates_[r * hidden + i] = static_cast<int8_t>(std::lrint(row[i] / scale));
            }
        }
        return predictor;
    }

    std::vector<uint32_t> ExpertPredictor::predict(uint32_t layer, std::span<const float> x, uint32_t k) const
    {
        // INT8 x INT8 dot products (1 MB of weights per layer), split across cores.
        float amax = 0.0f;
        for (const float v : x) { amax = std::max(amax, std::fabs(v)); }
        const float x_scale = amax > 0.0f ? amax / 127.0f : 1.0f;
        std::vector<int8_t> xq(hidden_);
        for (uint32_t i = 0; i < hidden_; ++i) { xq[i] = static_cast<int8_t>(std::lrint(x[i] / x_scale)); }
        const int8_t* w        = gates_.data() + static_cast<size_t>(layer) * num_experts_ * hidden_;
        const float* row_scale = row_scales_.data() + static_cast<size_t>(layer) * num_experts_;
        std::vector<std::pair<float, uint32_t>> scores(num_experts_);
        const int8_t* xp      = xq.data();
        const uint32_t hidden = hidden_;
#pragma omp parallel for num_threads(4) schedule(static)
        for (int e = 0; e < static_cast<int>(num_experts_); ++e)
        {
            const int8_t* r = w + static_cast<size_t>(e) * hidden;
            int32_t acc     = 0;
            for (uint32_t i = 0; i < hidden; ++i) { acc += int32_t(r[i]) * int32_t(xp[i]); }
            scores[e] = { acc * row_scale[e], static_cast<uint32_t>(e) };
        }
        k = std::min(k, num_experts_);
        std::partial_sort(scores.begin(), scores.begin() + k, scores.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint32_t> top(k);
        for (uint32_t i = 0; i < k; ++i) { top[i] = scores[i].second; }
        return top;
    }

    ExpertStreamingOptions ExpertStreamingOptions::from_env(const std::filesystem::path& default_dir, uint32_t top_k)
    {
        ExpertStreamingOptions options;
        const std::string dir       = get_env_string("SIMA_LLIMA_EXPERT_DIR", std::string {});
        options.dir                 = dir.empty() ? default_dir : std::filesystem::path(dir);
        options.cache_bytes         = env_u64("SIMA_LLIMA_EXPERT_CACHE_BYTES", std::numeric_limits<uint64_t>::max());
        options.prefill_cache_bytes = env_u64("SIMA_LLIMA_EXPERT_PREFILL_CACHE_BYTES", options.prefill_cache_bytes);
        options.slab_bytes          = env_u64("SIMA_LLIMA_EXPERT_SLAB_BYTES", options.slab_bytes);
        options.io_threads = static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_IO_THREADS", options.io_threads));
        options.slots      = static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_SLOTS", 0)); // 0 = auto
        options.prefetch_ahead =
            static_cast<uint32_t>(std::clamp<uint64_t>(env_u64("SIMA_LLIMA_EXPERT_PREFETCH_AHEAD", 1), 1, 2));
        options.prefetch_io_threads   = static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_PREFETCH_IO_THREADS", 0));
        options.prefetch_low_priority = env_u64("SIMA_LLIMA_EXPERT_PREFETCH_LOW_PRIORITY", 1) != 0;
        options.prefetch_topk =
            static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_PREFETCH_TOPK", options.prefetch_topk));
        options.prefill_slots =
            static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_PREFILL_SLOTS", options.prefill_slots));
        options.fused = env_u64("SIMA_LLIMA_EXPERT_FUSED", 0) != 0;
        options.prefill_batch =
            static_cast<uint32_t>(env_u64("SIMA_LLIMA_EXPERT_PREFILL_BATCH", options.prefill_batch));
        if (options.prefill_batch == 0)
        {
            throw std::invalid_argument("SIMA_LLIMA_EXPERT_PREFILL_BATCH must be at least 1");
        }
        if (options.slots != 0 && options.slots < top_k)
        {
            throw std::invalid_argument(fmt::format(
                "SIMA_LLIMA_EXPERT_SLOTS={} is below top_k={}; one token's experts must fit", options.slots, top_k));
        }
        return options;
    }

} // namespace simaai::llima
