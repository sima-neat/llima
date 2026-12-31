#pragma once

// Card side of the PCIe expert-record transport (protocol: language/streamed_moe/PcieProtocol.hpp). Records
// land by the card's eDMA straight into MLA cache slabs at their physical address; no CPU copy.
// One dispatcher thread reads the data queue (a queue is read by one thread) and pulls each
// frame to the waiting record's address. The PCIe service library (libsimaaipep.so) is loaded
// at run time, so builds need no PCIe headers.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace simaai::llima
{

    // Entry points of libsimaaipep.so used by the transport. Structure layouts follow the
    // library's C ABI.
    struct PepApi
    {
        struct Ctx
        {
            int ctype;
            uint32_t queue;
            int fd;
        };
        struct BufferCommon
        {
            unsigned qid;
            unsigned long size;
            unsigned long data_size;
            char private_data[128];
        };
        struct Buffer
        {
            BufferCommon bcom;
            void* data;
            uint64_t pdata;
        };
        struct Request
        {
            unsigned req, seq_id, frame_id, atag, qid;
            Buffer buffer;
        };
        struct Note
        {
            uint32_t type, severity;
            const char* tag;
            const void* payload;
            size_t payload_len;
            uint64_t id, timestamp_ns;
            uint32_t origin;
            char tag_buf[32];
        };
        // Note::type of an event.
        static constexpr uint32_t EventNote = 1;
        // Ctx::ctype of a card-side data-queue reader.
        static constexpr int CardReader = 1;

        int (*init_ctx)(Ctx*)                              = nullptr;
        int (*deinit_ctx)(Ctx*)                            = nullptr;
        int (*wait_for_req_timeout)(Ctx*, int)             = nullptr;
        int (*read_req)(Ctx*, Request*)                    = nullptr;
        int (*get_data)(Ctx*, Request*, uint64_t, size_t*) = nullptr;
        int (*data_queue_created)(uint32_t)                = nullptr;
        int (*svc_open)(const char*, void**)               = nullptr;
        int (*svc_notify)(void*, Note*, unsigned*)         = nullptr;
        void (*svc_close)(void*)                           = nullptr;

        // Loads the entry points from libsimaaipep.so; throws when it is missing.
        static PepApi load();
    };

    class PcieExpertTransport
    {
    public:

        // Transport tuning. Each record is requested as this many pieces, so the host reads piece
        // k+1 while the card pulls piece k.
        static constexpr uint32_t Pieces = 2;
        // Demand reads (a layer waits for them) are marked urgent, so the host serves them before
        // queued read-ahead.
        static constexpr bool DemandReadsFirst = true;
        // Landed acknowledgements and single needs are batched by a notifier thread, so the request
        // rate is not bound by one daemon round trip per record.
        static constexpr bool AsyncAck = true;
        // Records named per request notification, for the same reason.
        static constexpr uint32_t RecordsPerRequest = 8;
        // A record still missing after this long means the host server is gone; its request fails.
        static constexpr uint32_t TimeoutMs = 30000;

        // Tests vary the tuning; streamed MoE sets only the queue.
        struct Options
        {
            uint32_t queue      = 4;
            uint32_t pieces     = Pieces;
            bool async_ack      = AsyncAck;
            uint32_t timeout_ms = TimeoutMs;
            // How long to wait for the host server to create the queue at start-up.
            uint32_t queue_wait_ms = 10000;
        };
        // One record to fetch: its key and the physical address it lands at.
        struct Record
        {
            uint32_t layer  = 0;
            uint32_t expert = 0;
            uint64_t phys   = 0;
        };
        struct Stats
        {
            uint64_t records = 0, pieces = 0, bytes = 0;
            uint64_t dma_ns = 0, fetch_ns = 0, notify_calls = 0, notify_ns = 0;
        };

        PcieExpertTransport(PepApi api, Options options);
        ~PcieExpertTransport();
        PcieExpertTransport(const PcieExpertTransport&)            = delete;
        PcieExpertTransport& operator=(const PcieExpertTransport&) = delete;

        // The process-wide transport, closed when its last user releases it (not at static
        // destruction, when logging and the PCIe library may be gone); calls must name one queue.
        static std::shared_ptr<PcieExpertTransport> get_instance(const Options& options);

        // Requests records of record_size bytes and blocks until all have landed. urgent: demand
        // reads, served by the host before read-ahead. Several records go in one notification.
        void fetch(std::span<const Record> records, uint64_t record_size, bool urgent);
        [[nodiscard]] Stats get_stats() const;

    private:

        struct Pending
        {
            uint64_t phys    = 0;
            uint64_t size    = 0;
            uint64_t piece   = 0;
            uint32_t missing = 0; // bit k: piece k not yet landed
            std::string error;
        };

        void dispatch();
        void notify_words(const char* tag, std::span<const uint32_t> words);
        void send_notifications();
        void send_landed(uint32_t frame_id);

        PepApi api_;
        Options options_;
        PepApi::Ctx ctx_ {};
        void* svc_ = nullptr;
        mutable std::mutex mutex_;
        std::mutex notify_mutex_;
        std::condition_variable done_;
        std::unordered_map<uint32_t, Pending*> pending_;
        uint32_t run_           = 0;
        uint32_t next_token_    = 1;
        uint32_t pulling_token_ = 0; // record the dispatcher is pulling into (0: none)
        std::atomic<bool> stop_ { false };
        // Asynchronous notifications (Options::async_ack): landed pairs and single needs.
        std::mutex note_mutex_;
        std::condition_variable note_cv_;
        std::vector<uint32_t> landed_;
        std::vector<uint32_t> needs_;
        Stats stats_;
        std::thread dispatcher_;
        std::thread notifier_;
    };

} // namespace simaai::llima
