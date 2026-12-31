// llima-pcie-expert-server: serves streamed-MoE expert records to a Modalix PCIe card over one
// data queue (see ExpertServer.hpp and runtime/src/language/streamed_moe/PcieProtocol.hpp).

#include <atomic>
#include <csignal>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>

extern "C"
{
#include <simaai/simaai_svc.h>
#include <simapcie.h>
}

#include "ExpertServer.hpp"

namespace
{
    using namespace simaai::llima::pcie;

    std::atomic<bool> s_stop { false };
    static_assert(std::atomic<bool>::is_always_lock_free, "the stop flag is set from a signal handler");

    void on_signal(int)
    {
        s_stop = true;
    }

    // Data queue + management notifications of the host PCIe driver.
    class PcieIo : public ServerIo
    {
    public:

        PcieIo(uint32_t queue, uint32_t entries, size_t buffer_bytes)
        {
            if (simaai_svc_open_card(0, &svc_) < 0) { throw std::runtime_error("cannot open the PCIe service"); }
            if (simaai_svc_subscribe(svc_, NeedTag) < 0 || simaai_svc_subscribe(svc_, LandedTag) < 0)
            {
                simaai_svc_close(svc_);
                throw std::runtime_error("cannot subscribe to the card's notifications");
            }
            // DMA buffers are allocated once here: the driver needs physically contiguous chunks,
            // which a host whose page cache fills RAM may not find later (see README.md).
            if (si_mla_init(&dev_, queue, entries, entries, buffer_bytes, 0, 40) != 0 || si_mla_open(&dev_) != 0)
            {
                simaai_svc_close(svc_);
                throw std::runtime_error("cannot open data queue " + std::to_string(queue));
            }
        }
        ~PcieIo() override
        {
            si_mla_close(&dev_);
            simaai_svc_close(svc_);
        }

        bool receive(std::string& tag, std::vector<uint32_t>& words, int timeout_ms) override
        {
            simaai_svc_note note {};
            if (simaai_svc_recv(svc_, &note, buffer_.data(), buffer_.size(), timeout_ms) != 0 || !note.tag)
            {
                return false;
            }
            tag                 = note.tag;
            const auto* payload = static_cast<const uint32_t*>(note.payload);
            words.assign(payload, payload + note.payload_len / sizeof(uint32_t));
            return true;
        }

        int write_frame(const uint8_t* data, size_t size, uint32_t frame_id) override
        {
            uint32_t handle = 0;
            return si_mla_write(&dev_, 0x1000, const_cast<uint8_t*>(data), size, 0, frame_id, &handle);
        }

    private:

        simaai_svc* svc_ = nullptr;
        si_mla_dev_t dev_ {};
        std::vector<uint8_t> buffer_ = std::vector<uint8_t>(64 * 1024);
    };

    void usage(const char* name)
    {
        std::fprintf(stderr,
                     "usage: %s --records <dir> --record-size <bytes> [--queue 4] [--buffers 20] [--inflight 16]\n"
                     "          [--readers 3] [--entries 8]\n",
                     name);
    }
} // namespace

int main(int argc, char** argv)
{
    ServerOptions options;
    options.stop_requested = &s_stop;
    uint32_t queue         = 4;
    uint32_t entries       = 8;
    try
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string_view arg = argv[i];
            const auto value           = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value of " + std::string(arg)); }
                return argv[++i];
            };
            if (arg == "--records") { options.records = value(); }
            else if (arg == "--record-size") { options.record_size = std::stoull(value()); }
            else if (arg == "--queue") { queue = static_cast<uint32_t>(std::stoul(value())); }
            else if (arg == "--buffers") { options.buffers = static_cast<uint32_t>(std::stoul(value())); }
            else if (arg == "--inflight") { options.inflight = static_cast<uint32_t>(std::stoul(value())); }
            else if (arg == "--readers") { options.readers = static_cast<uint32_t>(std::stoul(value())); }
            else if (arg == "--entries") { entries = static_cast<uint32_t>(std::stoul(value())); }
            else { throw std::invalid_argument("unknown option " + std::string(arg)); }
        }
        if (options.records.empty() || options.record_size == 0)
        {
            throw std::invalid_argument("--records and a positive --record-size are required");
        }
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        usage(argv[0]);
        return 2;
    }
    std::signal(SIGTERM, on_signal);
    std::signal(SIGINT, on_signal);
    try
    {
        // Transmit buffers hold one frame each; the driver's are at least 4 MB.
        PcieIo io(queue, entries, std::max<size_t>(4u << 20, options.record_size));
        ExpertServer server(io, options);
        options.log("server: queue " + std::to_string(queue) + " open, records " + options.records + ", "
                    + std::to_string(options.record_size) + " B, " + std::to_string(options.readers) + " readers, pid "
                    + std::to_string(getpid()));
        const auto stats = server.run();
        options.log("server: stopped; " + std::to_string(stats.frames) + " frames (" + std::to_string(stats.urgent)
                    + " urgent), " + std::to_string(stats.short_reads) + " short reads, "
                    + std::to_string(stats.write_errors) + " write errors, " + std::to_string(stats.bad_needs)
                    + " bad needs, " + std::to_string(stats.card_runs) + " card runs, "
                    + std::to_string(stats.recovered) + " unacknowledged frames recovered");
    }
    catch (const std::exception& error)
    {
        options.log(std::string("server: ") + error.what());
        return 1;
    }
    return 0;
}
