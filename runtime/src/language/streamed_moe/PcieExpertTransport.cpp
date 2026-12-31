#include "language/streamed_moe/PcieExpertTransport.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "language/streamed_moe/PcieProtocol.hpp"

namespace simaai::llima
{

    namespace
    {
        uint64_t get_ns_since(std::chrono::steady_clock::time_point start)
        {
            return static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
        }

        // Calls slower than this are logged: on a healthy link they take well under a millisecond.
        constexpr uint64_t SlowCallNs = 10'000'000;
    } // namespace

    PepApi PepApi::load()
    {
        void* library = dlopen("libsimaaipep.so", RTLD_NOW | RTLD_LOCAL);
        if (!library) { throw std::runtime_error(fmt::format("PCIe expert transport: {}", dlerror())); }
        const auto symbol = [library](const char* name) {
            void* function = dlsym(library, name);
            if (!function)
            {
                throw std::runtime_error(fmt::format("PCIe expert transport: no {} in libsimaaipep.so", name));
            }
            return function;
        };
        PepApi api;
        api.init_ctx   = reinterpret_cast<decltype(api.init_ctx)>(symbol("si_pep_init_ctx"));
        api.deinit_ctx = reinterpret_cast<decltype(api.deinit_ctx)>(symbol("si_pep_deinit_ctx"));
        api.wait_for_req_timeout =
            reinterpret_cast<decltype(api.wait_for_req_timeout)>(symbol("si_pep_wait_for_req_timeout"));
        api.read_req = reinterpret_cast<decltype(api.read_req)>(symbol("si_pep_read_req"));
        api.get_data = reinterpret_cast<decltype(api.get_data)>(symbol("si_pep_get_data"));
        api.data_queue_created =
            reinterpret_cast<decltype(api.data_queue_created)>(symbol("si_pep_data_queue_created"));
        api.svc_open   = reinterpret_cast<decltype(api.svc_open)>(symbol("simaai_svc_open"));
        api.svc_notify = reinterpret_cast<decltype(api.svc_notify)>(symbol("simaai_svc_notify"));
        api.svc_close  = reinterpret_cast<decltype(api.svc_close)>(symbol("simaai_svc_close"));
        return api;
    }

    PcieExpertTransport::PcieExpertTransport(PepApi api, Options options) : api_(api), options_(options)
    {
        // A random run id tells the host a new run started; a random first token keeps frames a
        // previous run left in the queue from matching this run's requests.
        std::random_device random;
        run_        = std::uniform_int_distribution<uint32_t>(1, UINT32_MAX)(random);
        next_token_ = std::uniform_int_distribution<uint32_t>(1, pcie::MaxToken / 2)(random);
        if (options_.pieces == 0 || options_.pieces > pcie::MaxPieces)
        {
            throw std::invalid_argument(
                fmt::format("PCIe expert transport: pieces must be 1..{}, got {}", pcie::MaxPieces, options_.pieces));
        }
        const auto wait_start = std::chrono::steady_clock::now();
        while (!api_.data_queue_created(options_.queue))
        {
            if (get_ns_since(wait_start) > uint64_t { options_.queue_wait_ms } * 1'000'000)
            {
                throw std::runtime_error(fmt::format(
                    "PCIe data queue {} does not exist: start the host expert server (llima-pcie-expert-server) first",
                    options_.queue));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        ctx_ = PepApi::Ctx { PepApi::CardReader, options_.queue, 0 };
        if (api_.init_ctx(&ctx_) != 0)
        {
            throw std::runtime_error(fmt::format("PCIe data queue {}: si_pep_init_ctx failed", options_.queue));
        }
        if (api_.svc_open(nullptr, &svc_) < 0)
        {
            api_.deinit_ctx(&ctx_);
            throw std::runtime_error("PCIe expert transport: cannot open the PCIe service");
        }
        dispatcher_ = std::thread([this] { dispatch(); });
        if (options_.async_ack)
        {
            notifier_ = std::thread([this] { send_notifications(); });
        }
        spdlog::info("PCIe expert transport: data queue {}, {} piece(s) per record{}", options_.queue, options_.pieces,
                     options_.async_ack ? ", asynchronous notifications" : "");
    }

    PcieExpertTransport::~PcieExpertTransport()
    {
        stop_ = true;
        note_cv_.notify_all();
        if (dispatcher_.joinable()) { dispatcher_.join(); }
        if (notifier_.joinable()) { notifier_.join(); }
        api_.deinit_ctx(&ctx_);
        if (svc_) { api_.svc_close(svc_); }
        const auto stats = get_stats();
        spdlog::info("PCIe expert transport: {} records, {} pieces, {:.1f} MB, DMA {:.3f} ms per piece", stats.records,
                     stats.pieces, static_cast<double>(stats.bytes) / 1e6,
                     stats.pieces ? static_cast<double>(stats.dma_ns) / 1e6 / static_cast<double>(stats.pieces) : 0.0);
    }

    std::shared_ptr<PcieExpertTransport> PcieExpertTransport::get_instance(const Options& options)
    {
        static std::mutex s_mutex;
        static std::weak_ptr<PcieExpertTransport> s_transport;
        std::lock_guard lock(s_mutex);
        auto transport = s_transport.lock();
        if (!transport)
        {
            transport   = std::make_shared<PcieExpertTransport>(PepApi::load(), options);
            s_transport = transport;
        }
        else if (transport->options_.queue != options.queue)
        {
            throw std::runtime_error(fmt::format("PCIe expert transport already serves queue {}, not {}",
                                                 transport->options_.queue, options.queue));
        }
        return transport;
    }

    PcieExpertTransport::Stats PcieExpertTransport::get_stats() const
    {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    void PcieExpertTransport::notify_words(const char* tag, std::span<const uint32_t> words)
    {
        PepApi::Note note {};
        note.type        = PepApi::EventNote;
        note.tag         = tag;
        note.payload     = words.data();
        note.payload_len = words.size() * sizeof(uint32_t);
        const auto start = std::chrono::steady_clock::now();
        int ret          = 0;
        {
            std::lock_guard lock(notify_mutex_);
            unsigned subscribers = 0;
            ret                  = api_.svc_notify(svc_, &note, &subscribers);
        }
        const uint64_t ns = get_ns_since(start);
        if (ns > SlowCallNs) { spdlog::warn("PCIe expert transport: {} notification took {:.1f} ms", tag, ns / 1e6); }
        {
            std::lock_guard lock(mutex_);
            ++stats_.notify_calls;
            stats_.notify_ns += ns;
        }
        if (ret < 0)
        {
            throw std::runtime_error(fmt::format("PCIe expert transport: {} notification failed ({})", tag, ret));
        }
    }

    void PcieExpertTransport::fetch(std::span<const Record> records, uint64_t record_size, bool urgent)
    {
        if (records.empty()) { return; }
        const auto start = std::chrono::steady_clock::now();
        std::vector<Pending> pending(records.size());
        std::vector<uint32_t> tokens(records.size());
        std::vector<uint32_t> words;
        words.reserve(records.size() * pcie::NeedWords);
        {
            std::lock_guard lock(mutex_);
            for (size_t i = 0; i < records.size(); ++i)
            {
                if (next_token_ >= pcie::MaxToken) { next_token_ = 1; }
                tokens[i]           = next_token_++;
                const auto need     = pcie::make_need(tokens[i], run_, records[i].layer, records[i].expert, record_size,
                                                      options_.pieces, urgent);
                pending[i].phys     = records[i].phys;
                pending[i].size     = record_size;
                pending[i].piece    = need.piece;
                pending[i].missing  = (1u << need.pieces) - 1;
                pending_[tokens[i]] = &pending[i];
                const auto encoded  = pcie::encode_need(need);
                words.insert(words.end(), encoded.begin(), encoded.end());
            }
        }
        const auto forget = [&] {
            std::lock_guard lock(mutex_);
            for (const uint32_t token : tokens) { pending_.erase(token); }
        };
        try
        {
            if (options_.async_ack && records.size() == 1)
            {
                // A single need goes with the notifier's next notification, batched with others.
                {
                    std::lock_guard lock(note_mutex_);
                    needs_.insert(needs_.end(), words.begin(), words.end());
                }
                note_cv_.notify_one();
            }
            else
            {
                const size_t chunk = pcie::MaxNeedsPerNotification * pcie::NeedWords;
                for (size_t at = 0; at < words.size(); at += chunk)
                {
                    notify_words(pcie::NeedTag, std::span(words).subspan(at, std::min(chunk, words.size() - at)));
                }
            }
        }
        catch (...)
        {
            forget();
            throw;
        }
        std::unique_lock lock(mutex_);
        const bool landed = done_.wait_for(lock, std::chrono::milliseconds(options_.timeout_ms), [&] {
            return std::all_of(pending.begin(), pending.end(), [](const Pending& p) { return p.missing == 0; });
        });
        if (!landed)
        {
            for (const uint32_t token : tokens) { pending_.erase(token); }
            // A pull into one of these records may be running: it must finish before they go.
            done_.wait(lock, [&] { return std::find(tokens.begin(), tokens.end(), pulling_token_) == tokens.end(); });
            throw std::runtime_error(fmt::format(
                "PCIe expert transport: record {}/{} did not arrive within {} ms (is the host expert server running?)",
                records[0].layer, records[0].expert, options_.timeout_ms));
        }
        stats_.records += records.size();
        stats_.fetch_ns += get_ns_since(start);
        for (const auto& p : pending)
        {
            if (!p.error.empty()) { throw std::runtime_error(p.error); }
        }
    }

    void PcieExpertTransport::dispatch()
    {
        while (!stop_)
        {
            const auto wait_start = std::chrono::steady_clock::now();
            if (api_.wait_for_req_timeout(&ctx_, 100) != 0) { continue; }
            const uint64_t waited_ns = get_ns_since(wait_start);
            PepApi::Request request {};
            if (api_.read_req(&ctx_, &request) != 0) { continue; }
            const auto frame = pcie::decode_frame_id(request.frame_id);
            Pending* pending = nullptr;
            size_t waiting   = 0;
            {
                std::lock_guard lock(mutex_);
                const auto it = pending_.find(frame.token);
                if (it != pending_.end() && (it->second->missing >> frame.piece & 1u))
                {
                    pending        = it->second;
                    pulling_token_ = frame.token;
                }
                waiting = pending_.size();
            }
            if (waited_ns > SlowCallNs && waiting)
            {
                spdlog::warn("PCIe expert transport: waited {:.1f} ms for a frame with {} records pending",
                             waited_ns / 1e6, waiting);
            }
            if (!pending)
            {
                // Its fetch timed out, or it is a repeat or from a previous run: drop it, free the host's buffer.
                spdlog::warn("PCIe expert transport: unexpected frame {}", request.frame_id);
                send_landed(request.frame_id);
                continue;
            }
            const uint64_t begin   = static_cast<uint64_t>(frame.piece) * pending->piece;
            const uint64_t want    = begin < pending->size ? std::min(pending->piece, pending->size - begin) : 0;
            size_t got             = want;
            const auto pull_start  = std::chrono::steady_clock::now();
            const int ret          = want ? api_.get_data(&ctx_, &request, pending->phys + begin, &got) : 0;
            const uint64_t pull_ns = get_ns_since(pull_start);
            if (pull_ns > SlowCallNs)
            {
                spdlog::warn("PCIe expert transport: pull of frame {} took {:.1f} ms", request.frame_id, pull_ns / 1e6);
            }
            {
                std::lock_guard lock(mutex_);
                if (ret != 0 || got != want)
                {
                    pending->error = fmt::format("PCIe expert transport: frame {}: get_data {} ({} of {} bytes)",
                                                 request.frame_id, ret, got, want);
                }
                ++stats_.pieces;
                stats_.bytes += got;
                stats_.dma_ns += pull_ns;
                pending->missing &= ~(1u << frame.piece);
                if (pending->missing == 0) { pending_.erase(frame.token); }
                pulling_token_ = 0;
            }
            // The host may reuse the frame's buffer only after this: a buffer rewritten while the
            // DMA still reads it lands another record's bytes.
            send_landed(request.frame_id);
            done_.notify_all();
        }
    }

    void PcieExpertTransport::send_landed(uint32_t frame_id)
    {
        if (options_.async_ack)
        {
            {
                std::lock_guard lock(note_mutex_);
                landed_.push_back(frame_id);
            }
            note_cv_.notify_one();
            return;
        }
        try
        {
            notify_words(pcie::LandedTag, std::span(&frame_id, 1));
        }
        catch (const std::exception& error)
        {
            spdlog::warn("{}", error.what());
        }
    }

    void PcieExpertTransport::send_notifications()
    {
        std::vector<uint32_t> landed;
        std::vector<uint32_t> needs;
        for (;;)
        {
            {
                std::unique_lock lock(note_mutex_);
                note_cv_.wait_for(lock, std::chrono::milliseconds(100),
                                  [&] { return stop_ || !landed_.empty() || !needs_.empty(); });
                if (stop_ && landed_.empty() && needs_.empty()) { return; }
                landed.swap(landed_);
                needs.swap(needs_);
            }
            try
            {
                // Needs first: a layer waits for them.
                const size_t need_chunk = pcie::MaxNeedsPerNotification * pcie::NeedWords;
                for (size_t at = 0; at < needs.size(); at += need_chunk)
                {
                    notify_words(pcie::NeedTag, std::span(needs).subspan(at, std::min(need_chunk, needs.size() - at)));
                }
                const size_t landed_chunk = pcie::MaxLandedPerNotification;
                for (size_t at = 0; at < landed.size(); at += landed_chunk)
                {
                    notify_words(pcie::LandedTag,
                                 std::span(landed).subspan(at, std::min(landed_chunk, landed.size() - at)));
                }
            }
            catch (const std::exception& error)
            {
                // A lost need times out its fetch; a lost landed pair is recovered by the host.
                spdlog::warn("{}", error.what());
            }
            landed.clear();
            needs.clear();
        }
    }

} // namespace simaai::llima
