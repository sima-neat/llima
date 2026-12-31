// ExpertServer against a fake data queue: whole-record and pieced needs, urgent first, landed
// acknowledgements, new card runs, needs of another record size, missing records.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "ExpertServer.hpp"

using namespace simaai::llima::pcie;

namespace
{
    void require(bool ok, const char* what)
    {
        if (!ok) { throw std::runtime_error(what); }
    }

    uint8_t byte_at(uint32_t layer, uint32_t expert, uint64_t offset)
    {
        return static_cast<uint8_t>(layer * 13 + expert * 5 + offset);
    }

    class FakeIo : public ServerIo
    {
    public:

        void send(const char* tag, std::vector<uint32_t> words)
        {
            std::lock_guard lock(mutex_);
            notes_.push_back({ tag, std::move(words) });
            cv_.notify_all();
        }
        bool receive(std::string& tag, std::vector<uint32_t>& words, int timeout_ms) override
        {
            std::unique_lock lock(mutex_);
            if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return !notes_.empty(); }))
            {
                return false;
            }
            tag   = notes_.front().first;
            words = notes_.front().second;
            notes_.pop_front();
            return true;
        }
        int write_frame(const uint8_t* data, size_t size, uint32_t frame_id) override
        {
            std::lock_guard lock(mutex_);
            frames_[frame_id] = std::vector<uint8_t>(data, data + size);
            order_.push_back(frame_id);
            cv_.notify_all();
            return 0;
        }
        bool wait_frames(size_t count)
        {
            std::unique_lock lock(mutex_);
            return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return order_.size() >= count; });
        }
        bool wait_frame(uint32_t frame_id)
        {
            std::unique_lock lock(mutex_);
            return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return frames_.contains(frame_id); });
        }
        std::vector<uint8_t> get(uint32_t frame_id)
        {
            std::lock_guard lock(mutex_);
            return frames_.at(frame_id);
        }
        size_t count()
        {
            std::lock_guard lock(mutex_);
            return order_.size();
        }

    private:

        std::map<uint32_t, std::vector<uint8_t>> frames_;
        std::vector<uint32_t> order_;

        std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<std::pair<std::string, std::vector<uint32_t>>> notes_;
    };

    std::vector<uint32_t> needs(std::initializer_list<Need> list)
    {
        std::vector<uint32_t> words;
        for (const auto& need : list)
        {
            const auto w = encode_need(need);
            words.insert(words.end(), w.begin(), w.end());
        }
        return words;
    }
} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: " << argv[0] << " <scratch dir>\n";
        return 2;
    }
    const std::filesystem::path root = std::filesystem::path(argv[1]) / "records";
    const uint64_t record_size       = 3 * 4096 + 512;
    try
    {
        for (uint32_t layer = 0; layer < 2; ++layer)
        {
            std::filesystem::create_directories(root / std::to_string(layer));
            for (uint32_t expert = 0; expert < 4; ++expert)
            {
                std::ofstream out(root / std::to_string(layer) / (std::to_string(expert) + ".bin"), std::ios::binary);
                for (uint64_t i = 0; i < record_size; ++i) { out.put(static_cast<char>(byte_at(layer, expert, i))); }
            }
        }
        FakeIo io;
        ServerOptions options;
        options.records     = root.string();
        options.record_size = record_size;
        options.buffers     = 4;
        options.inflight    = 3;
        options.log         = [](const std::string& line) {
            std::cout << line << '\n';
        };
        ExpertServer server(io, options);
        ServerStats stats;
        std::thread thread([&] { stats = server.run(); });
        // Stops the server when a check fails, so the failure is reported.
        struct Joiner
        {
            ExpertServer& server;
            std::thread& thread;
            ~Joiner()
            {
                if (thread.joinable())
                {
                    server.stop();
                    thread.join();
                }
            }
        } joiner { server, thread };

        // A whole record and a two-piece record.
        const uint32_t run = 7;
        io.send(NeedTag, needs({ make_need(1, run, 0, 2, record_size, 1, false),
                                 make_need(2, run, 1, 3, record_size, 2, true) }));
        require(io.wait_frames(3), "frames written");
        const auto whole = io.get(1 * MaxPieces);
        require(whole.size() == record_size && whole[100] == byte_at(0, 2, 100), "whole record bytes");
        const uint64_t piece = compute_piece_bytes(record_size, 2);
        require(io.get(2 * MaxPieces).size() == piece && io.get(2 * MaxPieces + 1).size() == record_size - piece
                    && io.get(2 * MaxPieces + 1)[0] == byte_at(1, 3, piece),
                "pieced record bytes");
        // Inflight is full (3 frames, none acknowledged): the next need waits for an ack.
        io.send(NeedTag, needs({ make_need(3, run, 1, 1, record_size, 1, false) }));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        require(io.count() == 3, "inflight limit holds");
        io.send(LandedTag, { 1 * MaxPieces, 2 * MaxPieces, 2 * MaxPieces + 1 });
        require(io.wait_frames(4) && io.get(3 * MaxPieces)[7] == byte_at(1, 1, 7), "frame after acknowledgement");
        // Fill the inflight window again with never-acknowledged frames of this card run.
        io.send(NeedTag, needs({ make_need(5000, run, 0, 0, record_size, 1, true),
                                 make_need(5001, run, 0, 1, record_size, 1, true) }));
        require(io.wait_frame(5000 * MaxPieces) && io.wait_frame(5001 * MaxPieces) && io.count() == 6,
                "frames of the first run");
        // A new card run (another run id): the old run's buffers are released, so its first need is
        // served although nothing was acknowledged, even with a token the old run used.
        io.send(NeedTag, needs({ make_need(3, run + 1, 1, 0, record_size, 1, false) }));
        require(io.wait_frames(7) && io.get(3 * MaxPieces)[1] == byte_at(1, 0, 1), "new card run served");
        // A need for records of another size is dropped, not served truncated.
        io.send(NeedTag, needs({ make_need(6, run + 1, 0, 3, record_size + 4096, 2, false) }));
        // A missing record is skipped (the card times it out).
        io.send(NeedTag, needs({ make_need(5, run + 1, 9, 9, record_size, 1, false) }));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        require(io.count() == 7, "bad and missing needs write nothing");
        server.stop();
        thread.join();
        require(stats.card_runs == 2 && stats.bad_needs == 1 && stats.short_reads == 1, "server counters");
        std::filesystem::remove_all(root);
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "expert server tests passed\n";
    return 0;
}
