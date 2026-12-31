#include "language/streamed_moe/NvmeExpertSource.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>

#include <fmt/format.h>
#include <fmt/std.h>
#include <spdlog/spdlog.h>

#include "MlaBuffer.hpp"

namespace simaai::llima
{

    namespace
    {
        // Block-aligned bounce buffer of the calling thread, at least size bytes.
        uint8_t* get_bounce_buffer(uint64_t size)
        {
            thread_local std::unique_ptr<uint8_t, decltype(&std::free)> s_buffer(nullptr, &std::free);
            thread_local uint64_t s_capacity = 0;
            if (s_capacity < size)
            {
                void* raw = nullptr;
                if (posix_memalign(&raw, NvmeExpertSource::PartAlignment, size) != 0) { throw std::bad_alloc(); }
                s_buffer.reset(static_cast<uint8_t*>(raw));
                s_capacity = size;
            }
            return s_buffer.get();
        }
    } // namespace

    NvmeExpertSource::NvmeExpertSource(const std::filesystem::path& dir,
                                       uint32_t num_layers,
                                       uint32_t num_experts,
                                       uint64_t record_size) : num_experts_(num_experts), record_size_(record_size)
    {
        if (record_size == 0 || record_size % PartAlignment != 0)
        {
            throw std::runtime_error(
                fmt::format("Expert record size {} is not a multiple of {} bytes", record_size, PartAlignment));
        }
        const uint64_t expected = static_cast<uint64_t>(num_experts) * record_size;
        bool direct             = true;
        try
        {
            for (uint32_t layer = 0; layer < num_layers; ++layer)
            {
                const auto path = dir / get_layer_file_name(layer);
                int fd          = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                if (fd < 0 && errno == EINVAL)
                {
                    // The file system does not support O_DIRECT (e.g. tmpfs, NFS).
                    fd     = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                    direct = false;
                }
                if (fd < 0)
                {
                    throw std::runtime_error(
                        fmt::format("Cannot open expert record file {}: {}", path, std::strerror(errno)));
                }
                fds_.push_back(fd);
                paths_.push_back(path);
                struct stat info
                {};
                if (::fstat(fd, &info) != 0)
                {
                    throw std::runtime_error(
                        fmt::format("Cannot stat expert record file {}: {}", path, std::strerror(errno)));
                }
                if (static_cast<uint64_t>(info.st_size) != expected)
                {
                    throw std::runtime_error(fmt::format(
                        "Expert record file {} of layer {} has {} bytes, expected {} ({} experts x {} bytes)", path,
                        layer, static_cast<uint64_t>(info.st_size), expected, num_experts, record_size));
                }
            }
        }
        catch (...)
        {
            for (const int fd : fds_) { ::close(fd); }
            throw;
        }
        if (!direct)
        {
            spdlog::warn("Expert record files in {} do not support O_DIRECT; reading them through the page cache", dir);
        }
        spdlog::info("NVMe expert source: {} layer files of {} records of {} bytes in {}", num_layers, num_experts,
                     record_size, dir);
    }

    NvmeExpertSource::~NvmeExpertSource()
    {
        for (const int fd : fds_) { ::close(fd); }
    }

    std::string NvmeExpertSource::get_layer_file_name(uint32_t layer)
    {
        return fmt::format("layer_{}.bin", layer);
    }

    uint32_t NvmeExpertSource::get_max_parts() const
    {
        return static_cast<uint32_t>(std::min<uint64_t>(record_size_ / PartAlignment, UINT32_MAX));
    }

    void NvmeExpertSource::get_part_range(uint32_t part, uint32_t num_parts, uint64_t& begin, uint64_t& size) const
    {
        if (num_parts == 0 || part >= num_parts) { throw std::out_of_range("NvmeExpertSource: no such record part"); }
        const uint64_t blocks      = record_size_ / PartAlignment;
        const uint64_t part_blocks = (blocks + num_parts - 1) / num_parts;
        begin                      = std::min<uint64_t>(part * part_blocks, blocks) * PartAlignment;
        size                       = std::min<uint64_t>(part_blocks * PartAlignment, record_size_ - begin);
    }

    void
    NvmeExpertSource::fetch(std::span<const ExpertReader::Request> requests, uint32_t part, uint32_t num_parts) const
    {
        uint64_t begin = 0;
        uint64_t size  = 0;
        get_part_range(part, num_parts, begin, size);
        if (size == 0) { return; }
        uint8_t* bounce = get_bounce_buffer(size);
        for (const auto& request : requests)
        {
            const auto& key = request.key;
            if (key.layer >= fds_.size() || key.expert >= num_experts_)
            {
                throw std::out_of_range(
                    fmt::format("Expert layer {} expert {} is outside the expert record files", key.layer, key.expert));
            }
            if (request.slab == nullptr) { throw std::logic_error("NvmeExpertSource: request without a slab"); }
            const int fd         = fds_[key.layer];
            const uint64_t start = static_cast<uint64_t>(key.expert) * record_size_ + begin;
            uint64_t done        = 0;
            while (done < size)
            {
                const ssize_t n = ::pread(fd, bounce + done, size - done, static_cast<off_t>(start + done));
                if (n < 0 && errno == EINTR) { continue; }
                if (n <= 0)
                {
                    throw std::runtime_error(fmt::format(
                        "Expert record read failed: layer {} expert {} in {} at byte {}: {}", key.layer, key.expert,
                        paths_[key.layer], start + done, n == 0 ? "end of file" : std::strerror(errno)));
                }
                done += static_cast<uint64_t>(n);
            }
            request.slab->upload_raw(bounce, request.offset + begin, size, true);
        }
    }

} // namespace simaai::llima
