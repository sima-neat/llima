#pragma once

// Expert source on the card's local storage: the expert records of every layer in one file,
// records_dir/layer_<L>.bin, expert e at byte e x record_size (sima_lmm.host.expert_streaming
// records writes them). Each layer file is opened once with O_DIRECT (buffered when the file
// system does not support it). A read goes into a block-aligned bounce buffer of the reading
// thread and is copied into the record's cache slab (MlaBuffer::upload_raw, which flushes the CPU
// cache), since MLA buffers are not guaranteed O_DIRECT targets.

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "language/streamed_moe/ExpertReader.hpp"

namespace simaai::llima
{

    class NvmeExpertSource
    {
    public:

        // Read granularity: O_DIRECT needs block-aligned offsets, sizes and buffers, and records are
        // whole blocks (the record format aligns them to 4 KiB).
        static constexpr uint64_t PartAlignment = 4096;
        // Records per reader request: a reader thread reads one record (or one part of it) at a
        // time, so a batch spreads over all threads.
        static constexpr uint32_t RecordsPerRequest = 1;

        // Opens dir/layer_<L>.bin for every layer and checks each holds num_experts records of
        // record_size bytes.
        NvmeExpertSource(const std::filesystem::path& dir,
                         uint32_t num_layers,
                         uint32_t num_experts,
                         uint64_t record_size);
        ~NvmeExpertSource();
        NvmeExpertSource(const NvmeExpertSource&)            = delete;
        NvmeExpertSource& operator=(const NvmeExpertSource&) = delete;

        [[nodiscard]] static std::string get_layer_file_name(uint32_t layer);
        // Most parts a record can be split into (one per aligned block).
        [[nodiscard]] uint32_t get_max_parts() const;
        // Bytes [begin, begin + size) of a record read as part `part` of `num_parts`; size is 0
        // when the record has fewer aligned blocks than parts.
        void get_part_range(uint32_t part, uint32_t num_parts, uint64_t& begin, uint64_t& size) const;
        // Reads part `part` of `num_parts` of each request into its slab at its offset (an
        // ExpertReader::FetchFunction). Safe to call from several threads.
        void fetch(std::span<const ExpertReader::Request> requests, uint32_t part, uint32_t num_parts) const;

    private:

        std::vector<std::filesystem::path> paths_;
        std::vector<int> fds_;
        uint32_t num_experts_;
        uint64_t record_size_;
    };

} // namespace simaai::llima
