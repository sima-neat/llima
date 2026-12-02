#include "language/EmbeddingOffload.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <system_error>
#include <unistd.h>
#include <unordered_map>

namespace simaai::llima
{

    EmbeddingOffloadMode get_embedding_offload_mode()
    {
        const char*       value = std::getenv("SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD");
        const std::string mode  = value ? value : "auto";
        if (mode == "auto")
        {
            return EmbeddingOffloadMode::Auto;
        }
        if (mode == "off")
        {
            return EmbeddingOffloadMode::Off;
        }
        if (mode == "on")
        {
            return EmbeddingOffloadMode::On;
        }
        throw std::runtime_error("SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD must be auto, off or on");
    }

    bool is_embedding_device_on_nvme(const std::filesystem::path& device)
    {
        std::error_code ec;
        auto            disk = std::filesystem::canonical(device, ec);
        if (ec)
        {
            return false;
        }
        if (std::filesystem::exists(disk / "partition", ec))
        {
            disk = disk.parent_path();
        }
        // Check the kernel's device class and transport, not a mount/disk name.
        const auto subsystem = std::filesystem::canonical(disk / "device/subsystem", ec);
        if (ec || subsystem.filename() != "nvme")
        {
            return false;
        }
        std::string transport;
        std::ifstream(disk / "device/transport") >> transport;
        return transport == "pcie";
    }

    bool is_embedding_file_on_nvme(const std::filesystem::path& path)
    {
        struct stat st
        {};
        if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode))
        {
            return false;
        }
        return is_embedding_device_on_nvme(
            std::filesystem::path("/sys/dev/block") / (std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev))));
    }

    DiskEmbeddingTable::DiskEmbeddingTable(
        const std::filesystem::path& path,
        size_t                       rows,
        size_t                       row_bytes) :
        rows_(rows), row_bytes_(row_bytes), path_(path)
    {
        if (!rows || !row_bytes || row_bytes > static_cast<size_t>(std::numeric_limits<off_t>::max()) / rows)
        {
            throw std::runtime_error("Invalid embedding table dimensions");
        }
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0)
        {
            throw std::system_error(errno, std::generic_category(), "Open embedding " + path.string());
        }
        try
        {
            struct stat st
            {};
            if (fstat(fd_, &st))
            {
                throw std::system_error(errno, std::generic_category(), "fstat embedding");
            }
            if (!S_ISREG(st.st_mode) || st.st_size < 0 || static_cast<uint64_t>(st.st_size) != rows * row_bytes)
            {
                throw std::runtime_error("Invalid embedding file size: " + path.string());
            }
            posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
        }
        catch (...)
        {
            close(fd_);
            throw;
        }
    }

    DiskEmbeddingTable::~DiskEmbeddingTable()
    {
        if (fd_ >= 0)
        {
            close(fd_);
        }
    }

    void DiskEmbeddingTable::gather(std::span<const uint32_t> ids, void* destination, size_t stride)
    {
        if (stride < row_bytes_ || (!destination && !ids.empty()))
        {
            throw std::runtime_error("Invalid embedding destination");
        }
        for (auto id : ids)
        {
            if (id >= rows_)
            {
                throw std::out_of_range("Embedding token ID exceeds vocabulary");
            }
        }
        auto* dst      = static_cast<uint8_t*>(destination);
        auto  read_row = [this](uint32_t id, uint8_t* row) {
            const size_t offset = static_cast<size_t>(id) * row_bytes_;
            size_t       done   = 0;
            while (done < row_bytes_)
            {
                const auto n = pread(fd_, row + done, row_bytes_ - done, offset + done);
                if (n < 0 && errno == EINTR)
                {
                    continue;
                }
                if (n < 0)
                {
                    throw std::system_error(errno, std::generic_category(), "Read embedding " + path_.string());
                }
                if (n == 0)
                {
                    throw std::runtime_error("Short embedding read: " + path_.string());
                }
                done += static_cast<size_t>(n);
            }
        };
        // Decode has no duplicates: read directly without allocating gather metadata.
        if (ids.size() == 1)
        {
            read_row(ids.front(), dst);
            return;
        }
        std::unordered_map<uint32_t, size_t> seen;
        seen.reserve(ids.size());
        std::vector<size_t> unique_rows;
        unique_rows.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i)
        {
            if (seen.emplace(ids[i], i).second)
            {
                unique_rows.push_back(i);
            }
        }
        std::exception_ptr error;
// Reuse the runtime's OpenMP pool. Reads target disjoint staging rows;
// duplicate copies wait for the implicit barrier. All workers finish before
// an exception escapes, so buffers cannot be released with I/O in flight.
#pragma omp parallel for num_threads(8) if (unique_rows.size() >= 8)
        for (size_t task = 0; task < unique_rows.size(); ++task)
        {
            try
            {
                const size_t i = unique_rows[task];
                read_row(ids[i], dst + i * stride);
            }
            catch (...)
            {
#pragma omp critical(llima_embedding_read_error)
                {
                    if (!error)
                    {
                        error = std::current_exception();
                    }
                }
            }
        }
        if (error)
        {
            std::rethrow_exception(error);
        }
        for (size_t i = 0; i < ids.size(); ++i)
        {
            const size_t source = seen.at(ids[i]);
            if (source != i)
            {
                std::memcpy(dst + i * stride, dst + source * stride, row_bytes_);
            }
        }
    }

} // namespace simaai::llima
