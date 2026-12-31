#pragma once

// Host side of the streamed-MoE PCIe transport (protocol: runtime/src/language/streamed_moe/PcieProtocol.hpp).
// The card names each record it needs ("llima_need"); the server reads the record from its local
// record tree (<records>/<layer>/<expert>.bin) into a free transmit buffer and writes it to the
// data queue as one frame per piece; a buffer is reused only once the card reports the frame
// landed ("llima_landed"). At most `inflight` frames are written and not yet acknowledged.
// Threads: a receiver (needs, acks), `readers` record readers, and the writer (the caller of
// run()), which writes demand (urgent) frames first. Records must be on local disk.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "language/streamed_moe/PcieProtocol.hpp"

namespace simaai::llima::pcie
{

    // Transport the server runs on (the PCIe service and data queue, or a fake in tests).
    class ServerIo
    {
    public:

        virtual ~ServerIo() = default;
        // Waits up to timeout_ms for a notification; returns false when none arrived.
        virtual bool receive(std::string& tag, std::vector<uint32_t>& words, int timeout_ms) = 0;
        // Writes one frame to the data queue; returns 0 on success.
        virtual int write_frame(const uint8_t* data, size_t size, uint32_t frame_id) = 0;
    };

    struct ServerOptions
    {
        std::string records;       // record tree root
        uint64_t record_size = 0;  // bytes per record
        uint32_t buffers     = 20; // transmit buffers
        uint32_t inflight    = 16; // frames written and not yet acknowledged
        uint32_t readers     = 3;  // record reader threads
        // A frame unacknowledged this long frees its buffer anyway (a lost landed notification).
        double ack_timeout_s = 2.0;
        // Set (e.g. by a signal handler) to stop the server; polled by the receiver.
        const std::atomic<bool>* stop_requested     = nullptr;
        std::function<void(const std::string&)> log = [](const std::string& line) {
            std::fputs((line + "\n").c_str(), stdout);
            std::fflush(stdout);
        };
    };

    struct ServerStats
    {
        uint64_t frames = 0, urgent = 0, short_reads = 0, write_errors = 0, card_runs = 0, recovered = 0, bad_needs = 0;
        double read_s = 0, write_s = 0;
    };

    class ExpertServer
    {
    public:

        ExpertServer(ServerIo& io, ServerOptions options) : io_(io), options_(std::move(options))
        {
            if (options_.record_size == 0 || options_.buffers == 0 || options_.inflight == 0)
            {
                throw std::invalid_argument("record_size, buffers and inflight must be positive");
            }
            options_.inflight = std::min(options_.inflight, options_.buffers);
            pool_.assign(options_.buffers, std::vector<uint8_t>(options_.record_size));
            for (uint32_t i = 0; i < options_.buffers; ++i) { free_.push_back(static_cast<int>(i)); }
        }

        // Serves until stop(); returns the counters.
        ServerStats run()
        {
            std::thread receiver([this] { receive_loop(); });
            std::vector<std::thread> readers;
            for (uint32_t t = 0; t < std::max<uint32_t>(options_.readers, 1); ++t)
            {
                readers.emplace_back([this] { read_loop(); });
            }
            write_loop();
            stop();
            for (auto& t : readers) { t.join(); }
            receiver.join();
            std::lock_guard lock(mutex_);
            return stats_;
        }

        void stop()
        {
            {
                std::lock_guard lock(mutex_);
                stop_ = true;
            }
            cv_.notify_all();
        }

    private:

        using Clock = std::chrono::steady_clock;
        struct Job
        {
            Frame frame;
            uint32_t layer = 0, expert = 0;
            bool urgent  = false;
            uint64_t run = 0;
        };
        struct Ready
        {
            Job job;
            int buffer = 0;
        };

        // Reads and writes slower than this are logged.
        static constexpr double SlowS = 0.010;

        static double seconds_since(Clock::time_point t)
        {
            return std::chrono::duration<double>(Clock::now() - t).count();
        }

        // Returns a transmit buffer to the free list (mutex_ held).
        void release(int buffer)
        {
            free_.push_back(buffer);
            cv_.notify_all();
        }

        void receive_loop()
        {
            std::string tag;
            std::vector<uint32_t> words;
            while (!stop_)
            {
                if (options_.stop_requested && *options_.stop_requested)
                {
                    stop();
                    break;
                }
                if (!io_.receive(tag, words, 200)) { continue; }
                if (tag == NeedTag) { add_needs(words); }
                else if (tag == LandedTag) { release_landed(words); }
            }
        }

        void add_needs(std::span<const uint32_t> words)
        {
            const auto needs = decode_needs(words);
            std::lock_guard lock(mutex_);
            if (needs.empty() && !words.empty())
            {
                ++stats_.bad_needs;
                options_.log("server: dropped a need notification of " + std::to_string(words.size()) + " words");
            }
            for (const auto& need : needs)
            {
                if (!is_valid_need(need, options_.record_size))
                {
                    // E.g. the package's records differ from this server's (another record size).
                    ++stats_.bad_needs;
                    options_.log("server: dropped need for record " + std::to_string(need.layer) + "/"
                                 + std::to_string(need.expert) + ": " + std::to_string(need.pieces) + " pieces of "
                                 + std::to_string(need.piece) + " bytes do not match record size "
                                 + std::to_string(options_.record_size));
                    continue;
                }
                if (need.run != card_run_)
                {
                    // A new card run: the previous run's frames will never be acknowledged.
                    options_.log("server: new card run; releasing " + std::to_string(inflight_.size()) + " buffers");
                    for (const auto& [frame, entry] : inflight_) { release(entry.first); }
                    inflight_.clear();
                    urgent_.clear();
                    normal_.clear();
                    card_run_ = need.run;
                    ++run_;
                    ++stats_.card_runs;
                }
                for (const auto& frame : expand_frames(need, options_.record_size))
                {
                    (need.urgent ? urgent_ : normal_).push_back({ frame, need.layer, need.expert, need.urgent, run_ });
                }
            }
            cv_.notify_all();
        }

        void release_landed(std::span<const uint32_t> words)
        {
            std::lock_guard lock(mutex_);
            for (const uint32_t frame_id : words)
            {
                const auto it = inflight_.find(frame_id);
                if (it == inflight_.end()) { continue; }
                release(it->second.first);
                inflight_.erase(it);
            }
        }

        void read_loop()
        {
            for (;;)
            {
                Job job;
                int buffer = 0;
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait(lock, [&] { return stop_ || ((!urgent_.empty() || !normal_.empty()) && !free_.empty()); });
                    if (stop_) { return; }
                    auto& queue = urgent_.empty() ? normal_ : urgent_;
                    job         = queue.front();
                    queue.pop_front();
                    buffer = free_.back();
                    free_.pop_back();
                }
                const auto t0 = Clock::now();
                const std::string path =
                    options_.records + "/" + std::to_string(job.layer) + "/" + std::to_string(job.expert) + ".bin";
                size_t got   = 0;
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0)
                {
                    auto* data = pool_[static_cast<size_t>(buffer)].data();
                    while (got < job.frame.size)
                    {
                        const ssize_t n =
                            ::pread(fd, data + got, job.frame.size - got, static_cast<off_t>(job.frame.offset + got));
                        if (n <= 0) { break; }
                        got += static_cast<size_t>(n);
                    }
                    ::close(fd);
                }
                const double read_s = seconds_since(t0);
                if (read_s > SlowS)
                {
                    options_.log("server: read of " + path + " took " + std::to_string(read_s * 1e3) + " ms");
                }
                std::lock_guard lock(mutex_);
                stats_.read_s += read_s;
                if (got != job.frame.size || job.run != run_)
                {
                    if (got != job.frame.size)
                    {
                        ++stats_.short_reads;
                        options_.log("server: short record " + path + ": " + std::to_string(got) + " bytes");
                    }
                    release(buffer);
                    continue;
                }
                ready_.push_back({ job, buffer });
                cv_.notify_all();
            }
        }

        void write_loop()
        {
            auto last_free = Clock::now();
            while (!stop_)
            {
                Ready ready;
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait_for(lock, std::chrono::milliseconds(200),
                                 [&] { return stop_ || (!ready_.empty() && inflight_.size() < options_.inflight); });
                    if (stop_) { break; }
                    if (ready_.empty()) { continue; }
                    if (inflight_.size() >= options_.inflight)
                    {
                        // Lost acknowledgements: after ack_timeout_s without room, reuse the oldest.
                        if (seconds_since(last_free) > options_.ack_timeout_s && !inflight_.empty())
                        {
                            const auto oldest =
                                std::min_element(inflight_.begin(), inflight_.end(), [](const auto& a, const auto& b) {
                                    return a.second.second < b.second.second;
                                });
                            options_.log("server: frame " + std::to_string(oldest->first)
                                         + " not acknowledged; reusing its buffer");
                            release(oldest->second.first);
                            inflight_.erase(oldest);
                            ++stats_.recovered;
                            last_free = Clock::now();
                        }
                        continue;
                    }
                    const auto urgent =
                        std::find_if(ready_.begin(), ready_.end(), [](const Ready& r) { return r.job.urgent; });
                    const auto pick = urgent != ready_.end() ? urgent : ready_.begin();
                    ready           = *pick;
                    ready_.erase(pick);
                    if (ready.job.run != run_)
                    {
                        release(ready.buffer);
                        continue;
                    }
                    if (const auto it = inflight_.find(ready.job.frame.frame_id); it != inflight_.end())
                    {
                        release(it->second.first);
                    }
                    inflight_[ready.job.frame.frame_id] = { ready.buffer, ++sequence_ };
                    last_free                           = Clock::now();
                }
                const auto t0 = Clock::now();
                const int rc  = io_.write_frame(pool_[static_cast<size_t>(ready.buffer)].data(), ready.job.frame.size,
                                                ready.job.frame.frame_id);
                const double write_s = seconds_since(t0);
                if (write_s > SlowS)
                {
                    options_.log("server: write of frame " + std::to_string(ready.job.frame.frame_id) + " took "
                                 + std::to_string(write_s * 1e3) + " ms");
                }
                std::lock_guard lock(mutex_);
                stats_.write_s += write_s;
                ++stats_.frames;
                stats_.urgent += ready.job.urgent;
                if (rc != 0)
                {
                    ++stats_.write_errors;
                    options_.log("server: write of frame " + std::to_string(ready.job.frame.frame_id)
                                 + " failed: " + std::to_string(rc));
                    const auto it = inflight_.find(ready.job.frame.frame_id);
                    if (it != inflight_.end())
                    {
                        release(it->second.first);
                        inflight_.erase(it);
                    }
                }
                if (stats_.frames % 20000 == 0)
                {
                    options_.log("server: " + std::to_string(stats_.frames) + " frames ("
                                 + std::to_string(stats_.urgent) + " urgent), read "
                                 + std::to_string(stats_.read_s / double(stats_.frames) * 1e3) + " ms, write "
                                 + std::to_string(stats_.write_s / double(stats_.frames) * 1e3) + " ms per frame");
                }
            }
        }

        ServerIo& io_;
        ServerOptions options_;
        std::vector<std::vector<uint8_t>> pool_;
        std::mutex mutex_;
        std::condition_variable cv_;
        std::atomic<bool> stop_ { false };
        std::deque<Job> urgent_, normal_;
        std::deque<Ready> ready_;
        std::vector<int> free_;
        // frame id -> (buffer, write sequence)
        std::unordered_map<uint32_t, std::pair<int, uint64_t>> inflight_;
        uint64_t sequence_ = 0;
        uint64_t run_      = 0; // card runs seen; jobs of an older run are dropped
        uint32_t card_run_ = 0; // run id of the current card run
        ServerStats stats_;
    };

} // namespace simaai::llima::pcie
