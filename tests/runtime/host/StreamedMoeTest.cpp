// Host tests of the streamed-MoE components that need no MLA: the PCIe protocol, the transport and
// reader against a fake data queue, the reader's record parts, the NVMe source on temporary layer
// files (into host-memory MlaBuffers), the expert cache and slot pool, the predictor and settings.
#include "MlaBuffer.hpp"
#include "TestSupport.hpp"
#include "VlmConfig.hpp"
#include "language/ImageTokenLayout.hpp"
#include "language/streamed_moe/ExpertCache.hpp"
#include "language/streamed_moe/ExpertPredictor.hpp"
#include "language/streamed_moe/ExpertReader.hpp"
#include "language/streamed_moe/ExpertRecords.hpp"
#include "language/streamed_moe/ExpertSlotPool.hpp"
#include "language/streamed_moe/GroupedQwen.hpp"
#include "language/streamed_moe/NvmeExpertSource.hpp"
#include "language/streamed_moe/PcieExpertTransport.hpp"
#include "language/streamed_moe/PcieProtocol.hpp"
#include "language/streamed_moe/QwenExpertBudget.hpp"
#include "language/streamed_moe/StreamingSettings.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

// The host tests link no MLA runtime: MlaBuffer is plain host memory here (the members the NVMe
// source uses).
namespace simaai::llima
{
    MlaBuffer::MlaBuffer(std::string name, std::vector<size_t> shape, std::string dtype, bool align_last_dim) :
        name_(std::move(name)), shape_(std::move(shape)), dtype_(std::move(dtype)), elem_size_(1),
        align_last_dim_(align_last_dim), size_(1), size_padded_(0)
    {
        for (const size_t dim : shape_) { size_ *= dim; }
        size_padded_ = size_;
    }

    MlaBuffer::~MlaBuffer()
    {
        std::free(virtual_addr_);
    }

    void MlaBuffer::allocate()
    {
        virtual_addr_ = std::calloc(size_padded_, 1);
    }

    void MlaBuffer::upload_raw(const void* data, size_t destination_offset, size_t size, bool)
    {
        if (destination_offset > size_padded_ || size > size_padded_ - destination_offset)
        {
            throw std::out_of_range("Upload outside the buffer");
        }
        std::memcpy(static_cast<uint8_t*>(virtual_addr_) + destination_offset, data, size);
    }
} // namespace simaai::llima

using namespace simaai::llima;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

namespace
{
    void test_protocol()
    {
        const auto need = pcie::make_need(7, 42, 3, 11, 1'622'016, 2, true);
        require(need.pieces == 2 && need.piece == 811'008 && need.urgent && need.run == 42, "Two-piece need");
        const auto words = pcie::encode_need(need);
        require(words[6] == 42 && words[5] == 1, "Need run and urgency");
        const auto decoded = pcie::decode_needs(words);
        require(decoded.size() == 1 && decoded[0] == need, "Need round trip");
        require(pcie::is_valid_need(need, 1'622'016) && !pcie::is_valid_need(need, 1'622'016 + 4096 * 3)
                    && !pcie::is_valid_need(pcie::make_need(7, 0, 3, 11, 1'622'016, 2, true), 1'622'016),
                "Needs are checked against the host's record size and need a run");

        std::vector<uint32_t> two(words.begin(), words.end());
        const auto whole = pcie::encode_need(pcie::make_need(8, 42, 0, 1, 4096 * 3, 1, false));
        two.insert(two.end(), whole.begin(), whole.end());
        const auto both = pcie::decode_needs(two);
        require(both.size() == 2 && both[1].pieces == 1 && !both[1].urgent && both[1].token == 8, "Two needs");
        require(pcie::decode_needs(std::span(two).first(10)).empty(), "Partial needs rejected");
        // Aligned pieces may cover a small record with fewer frames than asked.
        const auto small = pcie::make_need(9, 42, 0, 0, 4096, 2, false);
        require(small.pieces == 1 && small.piece == 4096 && pcie::expand_frames(small, 4096).size() == 1,
                "Small record in one frame");

        const auto frames = pcie::expand_frames(need, 1'622'016);
        require(frames.size() == 2 && frames[0].frame_id == 7 * pcie::MaxPieces && frames[1].frame_id == 7 * 16 + 1
                    && frames[1].offset == 811'008 && frames[0].size + frames[1].size == 1'622'016,
                "Frames of a two-piece need");
        require(pcie::expand_frames(pcie::make_need(5, 42, 0, 0, 8192, 1, false), 8192).at(0).frame_id == 5 * 16,
                "Whole-record frame id");
        const auto ref = pcie::decode_frame_id(7 * 16 + 1);
        require(ref.token == 7 && ref.piece == 1, "Frame id decode");
        require(pcie::compute_piece_bytes(10'000, 3) % pcie::PieceAlignment == 0, "Piece alignment");
    }

    // A fake libsimaaipep: needs notified by the card are served by a "host" that writes each
    // frame; get_data copies the frame bytes to the physical address (a host pointer here).
    struct FakeQueue
    {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<uint32_t> frames;                   // frame ids ready to pull
        std::map<uint32_t, std::vector<uint8_t>> data; // frame id -> bytes
        std::vector<uint32_t> landed;
        uint64_t record_size = 0;
        std::atomic<int> notifications { 0 };
        bool drop_next = false;
    };
    FakeQueue* s_queue = nullptr;

    uint8_t record_byte(uint32_t layer, uint32_t expert, uint64_t offset)
    {
        return static_cast<uint8_t>(layer * 31 + expert * 7 + offset);
    }

    PepApi make_fake_api()
    {
        PepApi api;
        api.init_ctx = [](PepApi::Ctx*) {
            return 0;
        };
        api.deinit_ctx = [](PepApi::Ctx*) {
            return 0;
        };
        api.data_queue_created = [](uint32_t) {
            return 1;
        };
        api.svc_open = [](const char*, void** handle) {
            *handle = s_queue;
            return 0;
        };
        api.svc_close = [](void*) {
        };
        api.wait_for_req_timeout = [](PepApi::Ctx*, int timeout_ms) {
            std::unique_lock lock(s_queue->mutex);
            return s_queue->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                        [] { return !s_queue->frames.empty(); }) ?
                       0 :
                       -1;
        };
        api.read_req = [](PepApi::Ctx*, PepApi::Request* request) {
            std::lock_guard lock(s_queue->mutex);
            if (s_queue->frames.empty()) { return -1; }
            request->frame_id = s_queue->frames.front();
            s_queue->frames.pop_front();
            return 0;
        };
        api.get_data = [](PepApi::Ctx*, PepApi::Request* request, uint64_t phys, size_t* size) {
            std::lock_guard lock(s_queue->mutex);
            const auto& bytes = s_queue->data.at(request->frame_id);
            *size             = std::min(*size, bytes.size());
            std::memcpy(reinterpret_cast<void*>(phys), bytes.data(), *size);
            return 0;
        };
        api.svc_notify = [](void*, PepApi::Note* note, unsigned*) {
            const std::span words(static_cast<const uint32_t*>(note->payload), note->payload_len / 4);
            ++s_queue->notifications;
            std::lock_guard lock(s_queue->mutex);
            if (std::strcmp(note->tag, pcie::LandedTag) == 0)
            {
                for (const uint32_t frame_id : words) { s_queue->landed.push_back(frame_id); }
                return 0;
            }
            for (const auto& need : pcie::decode_needs(words))
            {
                if (s_queue->drop_next)
                {
                    s_queue->drop_next = false;
                    continue;
                }
                for (const auto& frame : pcie::expand_frames(need, s_queue->record_size))
                {
                    std::vector<uint8_t> bytes(frame.size);
                    for (uint64_t i = 0; i < frame.size; ++i)
                    {
                        bytes[i] = record_byte(need.layer, need.expert, frame.offset + i);
                    }
                    s_queue->data[frame.frame_id] = std::move(bytes);
                    s_queue->frames.push_back(frame.frame_id);
                }
            }
            s_queue->cv.notify_all();
            return 0;
        };
        return api;
    }

    void check_record(const std::vector<uint8_t>& buffer, uint32_t layer, uint32_t expert)
    {
        for (uint64_t i = 0; i < buffer.size(); ++i)
        {
            if (buffer[i] != record_byte(layer, expert, i)) { throw std::runtime_error("Record landed wrong bytes"); }
        }
    }

    void test_transport(uint32_t pieces, bool async_ack)
    {
        FakeQueue queue;
        queue.record_size = 3 * 4096 + 100;
        s_queue           = &queue;
        {
            PcieExpertTransport transport(make_fake_api(), { 4, pieces, async_ack, 2000, 100 });
            std::vector<std::vector<uint8_t>> landing(5, std::vector<uint8_t>(queue.record_size));
            std::vector<PcieExpertTransport::Record> records;
            for (uint32_t i = 0; i < landing.size(); ++i)
            {
                records.push_back({ i, 2 * i, reinterpret_cast<uint64_t>(landing[i].data()) });
            }
            transport.fetch(std::span(records).first(1), queue.record_size, true);
            transport.fetch(std::span(records).subspan(1), queue.record_size, false);
            for (uint32_t i = 0; i < landing.size(); ++i) { check_record(landing[i], i, 2 * i); }
            const auto stats = transport.get_stats();
            require(stats.records == 5 && stats.pieces == 5 * pieces, "Transport counted records and pieces");

            // ExpertReader over the transport, several records per request.
            std::vector<std::vector<uint8_t>> more(9, std::vector<uint8_t>(queue.record_size));
            std::vector<ExpertReader::Request> requests;
            for (uint32_t i = 0; i < more.size(); ++i)
            {
                requests.push_back({ { 5, i }, reinterpret_cast<uint64_t>(more[i].data()), i });
            }
            std::atomic<int> landed_calls { 0 };
            ExpertReader reader(
                [&](std::span<const ExpertReader::Request> batch, uint32_t, uint32_t, bool urgent) {
                    std::vector<PcieExpertTransport::Record> recs;
                    for (const auto& r : batch) { recs.push_back({ r.key.layer, r.key.expert, r.phys }); }
                    transport.fetch(recs, queue.record_size, urgent);
                },
                3, 4, [&](const ExpertReader::Request&, bool ok) { landed_calls += ok; });
            reader.start(requests);
            reader.wait_for(0);
            reader.wait();
            require(landed_calls == 9, "Reader reported every landed record");
            for (uint32_t i = 0; i < more.size(); ++i) { check_record(more[i], 5, i); }

            // A record the host never sends fails its fetch after the timeout.
            {
                std::lock_guard lock(queue.mutex);
                queue.drop_next = true;
            }
            require_throws<std::runtime_error>(
                [&] { transport.fetch(std::span(records).first(1), queue.record_size, true); },
                "A missing record did not time out");
        }
        // Every landed frame was acknowledged (the host may then reuse its buffer).
        require(queue.landed.size() == (5 + 9) * pieces, "Every frame was acknowledged");
        s_queue = nullptr;
    }

    void test_reader_parts()
    {
        // One record, four threads: the record is read as four parts by different calls.
        {
            std::mutex mutex;
            std::condition_variable cv;
            std::set<uint32_t> parts_seen;
            bool release_last = false;
            std::atomic<int> landed { 0 };
            std::atomic<bool> waited { false };
            const std::vector<ExpertReader::Request> requests { { { 0, 1 }, 0, 7 } };
            ExpertReader reader(
                [&](std::span<const ExpertReader::Request> batch, uint32_t part, uint32_t num_parts, bool) {
                    require(batch.size() == 1 && num_parts == 4, "One record in four parts");
                    std::unique_lock lock(mutex);
                    parts_seen.insert(part);
                    cv.notify_all();
                    if (part == 3)
                    {
                        cv.wait(lock, [&] { return release_last; });
                    }
                },
                4, 8,
                [&](const ExpertReader::Request& r, bool) {
                    require(r.entry == 7, "Landed request");
                    ++landed;
                },
                /*max_parts=*/4);
            reader.start(requests);
            std::thread waiter([&] {
                reader.wait_for(0);
                waited = true;
            });
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [&] { return parts_seen.size() == 4; });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            require(!waited && landed == 0, "wait_for returned before every part landed");
            {
                std::lock_guard lock(mutex);
                release_last = true;
            }
            cv.notify_all();
            waiter.join();
            reader.wait();
            require(waited && landed == 1, "The record landed once, after all its parts");
        }
        // As many records as threads: whole records, records_per_request per call.
        {
            std::mutex mutex;
            std::vector<int> fetched(6, 0);
            std::atomic<int> landed { 0 };
            std::vector<ExpertReader::Request> requests;
            for (uint32_t i = 0; i < fetched.size(); ++i) { requests.push_back({ { 1, i }, 0, i }); }
            ExpertReader reader(
                [&](std::span<const ExpertReader::Request> batch, uint32_t part, uint32_t num_parts, bool) {
                    require(part == 0 && num_parts == 1 && batch.size() <= 2, "Whole records");
                    std::lock_guard lock(mutex);
                    for (const auto& r : batch) { ++fetched[r.entry]; }
                },
                3, 2, [&](const ExpertReader::Request&, bool ok) { landed += ok; }, /*max_parts=*/4);
            reader.read(requests);
            require(landed == 6 && std::all_of(fetched.begin(), fetched.end(), [](int n) { return n == 1; }),
                    "Each record read and landed once");
        }
        // Parts are capped by max_parts; a failed part fails its record and the batch.
        {
            std::atomic<int> landed { 0 };
            std::atomic<int> done { 0 };
            std::atomic<int> calls { 0 };
            const std::vector<ExpertReader::Request> requests { { { 0, 0 }, 0, 0 }, { { 0, 1 }, 0, 1 } };
            ExpertReader reader(
                [&](std::span<const ExpertReader::Request> batch, uint32_t part, uint32_t num_parts, bool) {
                    require(num_parts == 2, "Parts capped by max_parts");
                    ++calls;
                    if (batch[0].entry == 1 && part == 1) { throw std::runtime_error("part failed"); }
                },
                8, 1,
                [&](const ExpertReader::Request& r, bool ok) {
                    require(ok == (r.entry == 0), "A failed record was reported landed");
                    landed += ok;
                    ++done;
                },
                /*max_parts=*/2);
            reader.start(requests);
            require_throws<std::runtime_error>([&] { reader.wait_for(1); }, "A failed part did not fail wait_for");
            reader.wait_for(0);
            require_throws<std::runtime_error>([&] { reader.wait(); }, "wait lost the failure");
            require_throws<std::runtime_error>([&] { reader.wait_for(1); }, "wait_for lost the failure");
            reader.wait_quietly();
            require(calls == 4 && landed == 1 && done == 2, "Every part ran; each record reported once");
            reader.start(requests);
            require_throws<std::runtime_error>([&] { reader.wait(); }, "A failed part did not fail wait");
        }
    }

    // A fresh directory under the system temporary directory, removed with the object.
    struct TempDir
    {
        std::filesystem::path path;
        TempDir()
        {
            path = std::filesystem::temp_directory_path() / ("llima_nvme_expert_test_" + std::to_string(::getpid()));
            std::filesystem::remove_all(path);
            std::filesystem::create_directories(path);
        }
        ~TempDir() { std::filesystem::remove_all(path); }
    };

    void write_layer_file(const std::filesystem::path& path,
                          uint32_t layer,
                          uint32_t experts,
                          uint64_t record_size,
                          uint64_t extra = 0)
    {
        std::ofstream out(path, std::ios::binary);
        for (uint32_t e = 0; e < experts; ++e)
        {
            for (uint64_t i = 0; i < record_size; ++i) { out.put(static_cast<char>(record_byte(layer, e, i))); }
        }
        for (uint64_t i = 0; i < extra; ++i) { out.put(0); }
    }

    bool contains(const std::string& text, std::initializer_list<std::string_view> parts)
    {
        return std::all_of(parts.begin(), parts.end(), [&](auto part) { return text.find(part) != std::string::npos; });
    }

    void test_nvme_source()
    {
        TempDir dir;
        const uint32_t layers = 2, experts = 3;
        const uint64_t record = 3 * NvmeExpertSource::PartAlignment;
        for (uint32_t l = 0; l < layers; ++l)
        {
            write_layer_file(dir.path / NvmeExpertSource::get_layer_file_name(l), l, experts, record);
        }
        NvmeExpertSource source(dir.path, layers, experts, record);
        require(source.get_max_parts() == 3, "One part per aligned block at most");
        uint64_t begin = 0, size = 0;
        source.get_part_range(1, 2, begin, size);
        require(begin == 2 * NvmeExpertSource::PartAlignment && size == NvmeExpertSource::PartAlignment,
                "Parts are rounded to the alignment");
        source.get_part_range(3, 4, begin, size);
        require(size == 0, "A part beyond the record is empty");

        // Two records into one slab, at their entry offsets; every part count.
        MlaBuffer slab("expert_slab0", { static_cast<size_t>(2 * record) }, "int8", false);
        slab.allocate();
        const std::vector<ExpertReader::Request> requests { { { 1, 2 }, 0, 0, &slab, 0 },
                                                            { { 0, 1 }, 0, 1, &slab, record } };
        const auto* bytes = static_cast<const uint8_t*>(slab.get_virtual_addr());
        const auto check  = [&](const char* what) {
            for (uint64_t i = 0; i < record; ++i)
            {
                require(bytes[i] == record_byte(1, 2, i) && bytes[record + i] == record_byte(0, 1, i), what);
            }
        };
        for (const uint32_t num_parts : { 1u, 2u, 3u, 4u })
        {
            std::memset(slab.get_virtual_addr(), 0, 2 * record);
            for (uint32_t part = 0; part < num_parts; ++part) { source.fetch(requests, part, num_parts); }
            check("NVMe source read wrong bytes");
        }

        // Through the reader: one record split across its threads.
        std::memset(slab.get_virtual_addr(), 0, 2 * record);
        ExpertReader reader([&](std::span<const ExpertReader::Request> batch, uint32_t part, uint32_t num_parts,
                                bool) { source.fetch(batch, part, num_parts); },
                            4, NvmeExpertSource::RecordsPerRequest, {}, source.get_max_parts());
        reader.read(std::span(requests).first(1));
        reader.read(std::span(requests).subspan(1));
        check("Reader over the NVMe source read wrong bytes");

        require_throws<std::out_of_range>(
            [&] { source.fetch(std::vector<ExpertReader::Request> { { { 2, 0 }, 0, 0, &slab, 0 } }, 0, 1); },
            "Layer outside the files accepted");

        // A file shorter than its records at read time: the error names layer, expert and file.
        std::filesystem::resize_file(dir.path / "layer_1.bin", 2 * record + NvmeExpertSource::PartAlignment);
        std::string error;
        try
        {
            source.fetch(std::span(requests).first(1), 0, 1);
        }
        catch (const std::runtime_error& e)
        {
            error = e.what();
        }
        require(contains(error, { "layer 1", "expert 2", "layer_1.bin", "end of file" }), "Short read error: " + error);

        // Wrong size and missing files are rejected when the source opens them.
        write_layer_file(dir.path / "layer_1.bin", 1, experts, record, 1);
        error.clear();
        try
        {
            NvmeExpertSource bad(dir.path, layers, experts, record);
        }
        catch (const std::runtime_error& e)
        {
            error = e.what();
        }
        require(contains(error, { "layer_1.bin", "layer 1" }), "Wrong file size error: " + error);
        require_throws<std::runtime_error>([&] { NvmeExpertSource missing(dir.path, layers + 1, experts, record); },
                                           "Missing layer file accepted");
        require_throws<std::runtime_error>([&] { NvmeExpertSource odd(dir.path, layers, experts, record + 1); },
                                           "Unaligned record size accepted");
    }

    void test_cache()
    {
        // 2 layers x 4 experts, 3 entries, 2 records per slab.
        const auto layout = pack_relocation_sections({ 4096, 4096, 4096 }, 2 * 4096);
        ExpertCache cache(2, 4, layout.placements);
        require(cache.get_num_entries() == 3 && layout.slab_sizes.size() == 2, "Cache slabs");
        require(cache.get_entry(1).slab == 0 && cache.get_entry(1).offset == 4096 && cache.get_entry(2).slab == 1,
                "Entry placement");
        require_throws<std::invalid_argument>([] { ExpertCache empty(2, 4, {}); }, "Empty cache accepted");
        require_throws<std::invalid_argument>([] { ExpertCache large(1, 1, std::vector<RelocationPlacement>(2)); },
                                              "More entries than records accepted");
        bool miss = false;
        cache.set_pin_batches(1);
        // Each miss is read and its fill ended, as StreamedMoe does when the read lands.
        const auto fill = [&](ExpertKey key, bool low_priority = false) {
            const uint32_t id = cache.acquire(key, miss, low_priority, !low_priority);
            if (miss) { cache.end_fill(id, true); }
            return id;
        };
        const uint32_t a = cache.acquire({ 0, 0 }, miss);
        require(miss && cache.is_filling(a), "First acquire misses and fills");
        cache.end_fill(a, true);
        cache.acquire({ 0, 0 }, miss);
        require(!miss && cache.contains({ 0, 0 }) && !cache.is_filling(a), "Second acquire hits");
        cache.begin_batch();
        fill({ 0, 1 });
        cache.begin_batch();
        fill({ 0, 2 });
        cache.begin_batch();
        // Least recently used is (0, 0): it is evicted for a new key.
        const uint32_t d = fill({ 1, 3 });
        require(d == a && !cache.contains({ 0, 0 }), "LRU eviction");
        // A low-priority fill is evicted before used entries.
        cache.begin_batch();
        fill({ 1, 0 }, true);
        cache.begin_batch();
        fill({ 1, 1 });
        require(!cache.contains({ 1, 0 }) && cache.contains({ 1, 3 }), "Low-priority fill evicted first");
        // An entry whose read has not landed is never evicted, even unpinned.
        cache.begin_batch();
        const uint32_t pending = cache.acquire({ 0, 3 }, miss, true, false);
        cache.begin_batch();
        cache.begin_batch();
        fill({ 1, 2 });
        fill({ 0, 1 });
        require(cache.contains({ 0, 3 }) && cache.is_filling(pending), "A filling entry was evicted");
        // A failed read empties its entry: the next acquire reads it again.
        cache.end_fill(pending, false);
        require(!cache.contains({ 0, 3 }) && !cache.is_filling(pending), "A failed read left its key cached");
        // Pinned entries are never evicted.
        cache.set_pin_batches(3);
        cache.begin_batch();
        fill({ 0, 3 });
        fill({ 1, 2 });
        fill({ 0, 1 });
        require_throws<std::runtime_error>([&] { cache.acquire({ 0, 2 }, miss); }, "A pinned entry was evicted");
        const auto usage = cache.get_usage();
        require(!usage.empty() && usage.front().key == ExpertKey { 0, 0 } && usage.front().uses == 2, "Usage counts");
        require_throws<std::out_of_range>([&] { cache.acquire({ 0, 4 }, miss); }, "Out-of-range expert accepted");
    }

    void test_slot_pool()
    {
        std::vector<std::pair<uint32_t, uint32_t>> binds;
        ExpertSlotPool pool(2, [&](uint32_t slot, uint32_t entry) { binds.emplace_back(slot, entry); });
        pool.bind_all(5);
        require(binds.size() == 2 && pool.get_rebinds() == 0, "Bind all");
        pool.begin_batch();
        require(pool.allocate_slot(1) == 1 && pool.allocate_slot(0) == 0 && binds.size() == 2, "Bound slots reused");
        require_throws<std::runtime_error>([&] { pool.allocate_slot(4); }, "A slot of this batch was rebound");
        pool.begin_batch();
        pool.allocate_slot(0);
        // Slot 1 is the least recently used one not used in this batch.
        require(pool.allocate_slot(4) == 1 && binds.back() == std::make_pair(1u, 4u) && pool.get_rebinds() == 1,
                "Rebind of the LRU slot");
        require(pool.allocate_slot(4) == 1 && pool.get_rebinds() == 1, "Rebound slot reused");
    }

    uint16_t to_bf16(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        return static_cast<uint16_t>(bits >> 16);
    }

    void test_predictor()
    {
        // 2 layers x 4 experts x 3 hidden: layer 1's expert e responds to channel e % 3.
        std::vector<uint16_t> gates(2 * 4 * 3, to_bf16(0.0f));
        for (uint32_t e = 0; e < 4; ++e) { gates[(1 * 4 + e) * 3 + e % 3] = to_bf16(1.0f + 0.25f * e); }
        ExpertPredictor predictor(gates, 2, 4, 3);
        const std::vector<float> x { 0.0f, 1.0f, 0.1f };
        const auto top = predictor.predict(1, x, 2);
        require(top.size() == 2 && top[0] == 1 && top[1] == 2, "Prediction ranks by gate score");
        require(predictor.predict(1, x, 10).size() == 4, "k capped at the experts");
        require_throws<std::out_of_range>([&] { (void) predictor.predict(2, x, 1); }, "Layer outside the gates");
        require_throws<std::invalid_argument>(
            [&] { ExpertPredictor bad(std::span<const uint16_t>(gates).first(5), 2, 4, 3); }, "Short gates accepted");
    }

    void test_records()
    {
        const char* index = R"({"format": "sima-llima-expert-records/1", "num_layers": 2, "num_experts": 4,
            "record_size": 8192, "section_alignment": 4096,
            "sections": [{"name": "reloc_a", "offset": 0, "size": 4000}, {"name": "reloc_b", "offset": 4096, "size": 16}]})";
        const auto parsed = ExpertIndex::parse(index, "n1");
        require(parsed.record_size == 8192 && parsed.sections.size() == 2 && parsed.sections[1].offset == 4096,
                "Record index parse");
        require_throws<std::runtime_error>(
            [] {
                ExpertIndex::parse(R"({"format": "sima-llima-expert-records/1", "num_layers": 2, "num_experts": 4,
                    "record_size": 8192, "sections": [{"name": "a", "offset": 100, "size": 16}]})",
                                   "n1");
            },
            "Misaligned section accepted");
        require_throws<std::runtime_error>([] { ExpertIndex::parse(R"({"format": "other"})", "n1"); },
                                           "Unknown format accepted");
    }

    void test_kv_heads()
    {
        const auto gemma = nlohmann::json::parse(R"({"num_attention_heads": 16, "num_key_value_heads": 2,
            "sliding_num_key_value_heads": 8, "head_dim": 512, "sliding_head_dim": 256, "swa_enable": true})")
                               .get<AttentionBlockConfig>();
        require(gemma.get_num_key_value_heads(LayerType::FullAttention) == 2
                    && gemma.get_num_key_value_heads(LayerType::SlidingAttention) == 8
                    && gemma.get_kv_size(LayerType::SlidingAttention) == 8 * 256,
                "Gemma 4 per-layer KV heads");
        const auto other = nlohmann::json::parse(R"({"num_attention_heads": 16, "num_key_value_heads": 2,
            "sliding_num_key_value_heads": null, "head_dim": 128, "swa_enable": false})")
                               .get<AttentionBlockConfig>();
        require(other.get_num_key_value_heads(LayerType::SlidingAttention) == 2, "Uniform KV heads");
    }

    void test_grouped_qwen()
    {
        namespace q = simaai::llima::grouped_qwen;
        std::vector<int32_t> indices(128 * 8, -1);
        for (int row = 0; row < 33; ++row)
        {
            for (int j = 0; j < 8; ++j) { indices[row * 8 + j] = j; }
        }
        const auto slots = q::pack(indices, 33);
        require(slots.size() == 24, "Popular experts must span multiple slots");
        std::vector<unsigned> seen(33 * 8);
        for (const auto& slot : slots)
        {
            require(slot.count <= 16, "Expert slot overflow");
            for (uint32_t j = 0; j < slot.count; ++j)
            {
                const auto sel = slot.selection[j];
                require(slot.expert == sel % 8 && sel < seen.size(), "Incorrect token routing");
                ++seen[sel];
            }
        }
        require(std::all_of(seen.begin(), seen.end(), [](auto n) { return n == 1; }), "Lost or duplicated route");
        require_throws<std::out_of_range>([&] { q::pack(indices, 34); }, "Invalid expert accepted");
        for (unsigned layer = 0; layer < 40; ++layer)
        {
            std::vector<Eigen::bfloat16> weights(8, Eigen::bfloat16(0.125f));
            require(q::decode_count(weights, layer, true, false) == 8, "Prefill must keep full routing");
            require(q::decode_count(weights, layer, false, true) == 8, "Full decode pruned");
            const auto n = layer < 4 || layer >= 32 ? 4u : 2u;
            require(q::decode_count(weights, layer, true, true) == n, "Incorrect reduced policy");
            require(std::abs(float(weights[0]) - 0.125f / std::pow(n / 8.0f, 0.65f)) < 0.002f,
                    "Incorrect retained mass scaling");
        }
        const auto config = StreamedMoeConfig::parse(R"({"lm_cfg": {"num_hidden_layers": 40, "hidden_size": 2048,
            "moe_cfg": {"streamed_experts": true, "num_experts": 256, "num_experts_per_tok": 8,
            "split_expert_int4": true}}, "expert_streaming": {"qwen35_grouped": "full"}})");
        require(config.settings.qwen35_grouped == "full", "Failed to parse grouped settings");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"qwen35_grouped": "full"}})"); },
            "Invalid model accepted");
    }

    void check_merged_prompt_routing(const simaai::llima::QwenExpertBudget& policy)
    {
        namespace q = simaai::llima::grouped_qwen;
        // A 196-cell image and 148 text tokens straddle the two-group boundary after merging.
        for (const double fraction : { 0.4, 0.5 })
        {
            const auto tokens = 148 + simaai::llima::count_kept_image_tokens(196, fraction);
            require(tokens == (fraction == 0.4 ? 266 : 246), "Unexpected merged prompt length");
            const auto rows = static_cast<uint16_t>(tokens % q::Tokens);
            std::vector<int32_t> ids(q::Tokens * q::Slots, -1);
            std::vector<Eigen::bfloat16> weights(ids.size(), Eigen::bfloat16(0.125f));
            // Invalid padding IDs must never reach expert selection or packing.
            for (size_t i = 0; i < rows * q::Slots; ++i) { ids[i] = static_cast<int32_t>(i % 16); }
            policy.select_prefill(ids, weights, rows, 5, true);
            std::vector<bool> routed(rows);
            for (const auto& slot : q::pack(ids, rows, weights))
            {
                for (uint32_t j = 0; j < slot.count; ++j)
                {
                    const auto i = slot.selection[j];
                    require(i < rows * q::Slots && slot.expert == static_cast<uint32_t>(ids[i]),
                            "Merged prefill routed padding or selected the wrong expert");
                    routed[i / q::Slots] = true;
                }
            }
            require(std::all_of(routed.begin(), routed.end(), [](bool hit) { return hit; }),
                    "A merged prompt row has no expert");
        }
    }

    void test_qwen_budget()
    {
        using BF     = Eigen::bfloat16;
        using Policy = simaai::llima::QwenExpertBudget;
        namespace q  = simaai::llima::grouped_qwen;
        std::string mask;
        for (unsigned i = 0; i < 39; ++i) { mask += std::string(40, 'f') + std::string(24, '0') + "\n"; }
        const auto parse = [](const std::string& s) {
            std::istringstream in(s);
            return Policy(in);
        };
        require_throws<std::invalid_argument>([&] { parse(mask); }, "Truncated bank mask accepted");
        require_throws<std::invalid_argument>([&] { parse(mask + std::string(64, '0')); }, "Incomplete final layer");
        mask += std::string(64, 'f');
        require_throws<std::invalid_argument>([&] { parse(mask + "\nf"); }, "Trailing mask accepted");
        require_throws<std::invalid_argument>([&] { parse("z" + mask.substr(1)); }, "Invalid mask character");
        const auto policy = parse(mask);
        check_merged_prompt_routing(policy);
        require(policy.resident(38, 159) && !policy.resident(38, 160) && policy.resident(39, 255),
                "Incorrect mask ordering");
        require(uint64_t(Policy::Resident + Policy::Scratch) * 1585152 == 10500046848ULL,
                "Incorrect expert allocation");

        std::array<BF, 8> probabilities {};
        probabilities.fill(BF(0.125f));
        require(Policy::decode_count(probabilities, 4, true) == 8, "Diffuse distribution pruned");
        probabilities[0] = BF(0.25f);
        probabilities[7] = BF(0.f);
        require(Policy::decode_count(probabilities, 4, false) == 8, "Last prefill row pruned");
        require(Policy::decode_count(probabilities, 3, true) == 8 && Policy::decode_count(probabilities, 34, true) == 8,
                "Outer decode layers pruned");
        require(Policy::decode_count(probabilities, 33, true) == 4, "Concentrated decode kept all eight routes");
        require(std::abs(float(probabilities[0]) - 0.25f / std::pow(.625f, .65f)) < .002f, "Retained mass scaling");

        std::vector<int32_t> ids(128 * 8);
        std::vector<BF> weights(ids.size(), BF(.125f));
        // The first row has no resident matches. Other rows repeatedly use the same eight experts.
        for (size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<int32_t>(i % 8 + (i < 8 ? 200 : 0)); }
        weights[2] = BF(.25f);
        weights[7] = BF(0.f);
        policy.select_prefill(ids, weights, 128, 5, true);
        const auto slots = q::pack(ids, 128, weights);
        require(slots.front().expert == 202 && slots.front().count == 1, "Missing strongest fallback route");
        std::array<unsigned, 128> hits {};
        for (const auto& slot : slots)
        {
            require(slot.count <= q::Rows, "Slot exceeds its template");
            for (uint32_t i = 0; i < slot.count; ++i)
            {
                const auto k = slot.selection[i];
                require(float(weights[k]) > 0 && slot.expert == static_cast<uint32_t>(ids[k]), "Packed invalid route");
                ++hits[k / 8];
            }
        }
        require(hits[0] == 1 && std::all_of(hits.begin(), hits.end(), [](auto count) { return count > 0; }),
                "Prefill row has no routed expert");
        require_throws<std::invalid_argument>([&] { policy.select_prefill(ids, weights, 129, 0, false); },
                                              "Invalid rows");
        weights[0] = BF(-1.f);
        require_throws<std::runtime_error>([&] { policy.select_prefill(ids, weights, 128, 0, false); },
                                           "Negative weight");
    }

    void test_settings()
    {
        const auto defaults = StreamedMoeConfig::parse(R"({"lm_cfg": {"moe_cfg": {"num_experts": 256,
            "num_experts_per_tok": 8, "streamed_experts": true, "norm_topk_prob": true,
            "shared_expert_intermediate_size": 512, "dense_split": true, "linear_out_proj_in_router": [2, 33]}},
            "expert_streaming": {}})");
        const auto& s       = defaults.settings;
        require(defaults.units.streamed_experts && defaults.units.uses_dense_unit(1)
                    && !defaults.units.uses_dense_unit(128),
                "Units");
        require(defaults.units.runs_out_proj_in_router(1, 33) && !defaults.units.runs_out_proj_in_router(1, 3),
                "Out-proj layers");
        require(s.cache_bytes == 8'000'000'000ULL && s.prefill_slots == 72 && s.prefetch_topk == 10
                    && s.prefetch_far_topk == 8 && !s.fixed_order && s.pcie.queue == 4 && s.preload.keep_free == 1500
                    && !s.debug.stats,
                "Defaults");
        const auto custom = StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"cache_bytes": 5,
            "pcie": {"queue": 5}, "debug": {"stats": true}}})");
        require(custom.settings.cache_bytes == 5 && custom.settings.pcie.queue == 5
                    && custom.settings.prefetch_topk == 10 && custom.settings.debug.stats
                    && !custom.units.streamed_experts,
                "Partial settings keep the other defaults");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"cache_byte": 5}})"); },
            "Unknown setting accepted");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"pcie": {"pieces": 2}}})"); },
            "Unknown PCIe setting accepted");

        // Expert source: PCIe by default; NVMe needs its records directory.
        require(s.source == ExpertStreamingSettings::Source::Pcie && s.nvme.records_dir.empty(), "PCIe by default");
        const auto nvme = StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"source": "nvme",
            "nvme": {"records_dir": "/media/nvme/records"}, "pcie": {"queue": 4}}})");
        require(nvme.settings.source == ExpertStreamingSettings::Source::Nvme
                    && nvme.settings.nvme.records_dir == "/media/nvme/records",
                "NVMe source");
        require(StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"source": "pcie",
            "nvme": {"records_dir": ""}}})")
                        .settings.source
                    == ExpertStreamingSettings::Source::Pcie,
                "PCIe source with empty NVMe settings");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"source": "nvme"}})"); },
            "NVMe source without records_dir accepted");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"source": "disk"}})"); },
            "Unknown source accepted");
        require_throws<std::runtime_error>(
            [] { StreamedMoeConfig::parse(R"({"lm_cfg": {}, "expert_streaming": {"nvme": {"dir": "x"}}})"); },
            "Unknown NVMe setting accepted");

        ExpertStreamingSettings::Debug debug;
        StreamedMoeConfig::apply_debug_override(debug,
                                                "stats,route_dump=/data/route.txt,verify_crc,usage_file=/data/u.txt");
        require(debug.stats && debug.route_dump == "/data/route.txt" && debug.verify_crc
                    && debug.usage_file == "/data/u.txt",
                "Debug override");
        require_throws<std::runtime_error>([&] { StreamedMoeConfig::apply_debug_override(debug, "bogus"); },
                                           "Unknown debug option accepted");
        require_throws<std::runtime_error>([&] { StreamedMoeConfig::apply_debug_override(debug, "route_dump"); },
                                           "Debug option without its value accepted");
    }
} // namespace

int main()
{
    try
    {
        test_protocol();
        test_transport(1, false);
        test_transport(2, true);
        test_reader_parts();
        test_nvme_source();
        test_cache();
        test_slot_pool();
        test_predictor();
        test_records();
        test_grouped_qwen();
        test_qwen_budget();
        test_settings();
        test_kv_heads();
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "streamed MoE host tests passed\n";
    return 0;
}
