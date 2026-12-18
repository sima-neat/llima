#pragma once
// Optional experimental conversion from the immutable INT8 bank into block INT4 cache.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <vector>
namespace simaai::llima
{
    struct ExpertRequantizer
    {
        struct Projection
        {
            uint32_t rows, width;
            uint64_t filter_offset, scale_offset;
            std::vector<uint32_t> source_filter, source_scale, lo, hi, scale;
        };
        uint64_t source_size = 0, destination_size = 0;
        std::vector<Projection> projections;
        static std::vector<uint32_t> read_map(const std::filesystem::path& path, size_t count, uint64_t bound)
        {
            if (std::filesystem::file_size(path) != count * sizeof(uint32_t))
            {
                throw std::invalid_argument("Requantization map size mismatch");
            }
            std::ifstream f(path, std::ios::binary);
            std::vector<uint32_t> v(count);
            if (!f.read(reinterpret_cast<char*>(v.data()), count * sizeof(uint32_t)))
            {
                throw std::runtime_error("Requantization map read failed");
            }
            for (auto x : v)
            {
                if (x >= bound) { throw std::invalid_argument("Requantization map out of bounds"); }
            }
            return v;
        }
        explicit ExpertRequantizer(const std::filesystem::path& path)
        {
            std::ifstream f(path);
            const auto j     = nlohmann::json::parse(f);
            const auto dir   = path.parent_path();
            source_size      = j.at("source_record_size");
            destination_size = j.at("record_size");
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (const auto& item : j.at("projections"))
            {
                Projection p;
                p.rows            = item.at("rows");
                p.width           = item.at("width");
                p.filter_offset   = item.at("filter_offset");
                p.scale_offset    = item.at("scale_offset");
                const uint64_t fs = item.at("filter_size"), ss = item.at("scale_size");
                if (!p.rows || !p.width || p.rows > 4096 || p.width > 4096)
                {
                    throw std::invalid_argument("Invalid requantization dimensions");
                }
                for (auto [offset, size] : { std::pair { p.filter_offset, fs }, std::pair { p.scale_offset, ss } })
                {
                    if (offset > destination_size || size > destination_size - offset)
                    {
                        throw std::invalid_argument("Requantization destination out of bounds");
                    }
                    for (auto [a, b] : ranges)
                    {
                        if (offset < a + b && a < offset + size)
                        {
                            throw std::invalid_argument("Requantization destinations overlap");
                        }
                    }
                    ranges.emplace_back(offset, size);
                }
                p.source_filter =
                    read_map(dir / item.at("source_filter").get<std::string>(), size_t(p.rows) * p.width, source_size);
                p.source_scale = read_map(dir / item.at("source_scale").get<std::string>(), p.rows * 2, source_size);
                p.lo           = read_map(dir / item.at("lo").get<std::string>(), fs, uint64_t(p.rows) * p.width + 1);
                p.hi           = read_map(dir / item.at("hi").get<std::string>(), fs, uint64_t(p.rows) * p.width + 1);
                p.scale        = read_map(dir / item.at("scale").get<std::string>(), ss, p.rows * 2 + 1);
                projections.push_back(std::move(p));
            }
            if (projections.empty()) { throw std::invalid_argument("Empty requantization configuration"); }
        }
        void convert(std::span<const uint8_t> source, std::span<uint8_t> dest) const
        {
            if (source.size() != source_size || dest.size() != destination_size)
            {
                throw std::invalid_argument("Requantization record size mismatch");
            }
            std::fill(dest.begin(), dest.end(), 0);
            for (const auto& p : projections)
            {
                std::vector<uint8_t> q(size_t(p.rows) * p.width + 1, 0), scales(p.rows * 2 + 1, 0);
                for (uint32_t row = 0; row < p.rows; ++row)
                {
                    const size_t start = size_t(row) * p.width;
                    int maximum        = 0;
                    for (uint32_t col = 0; col < p.width; ++col)
                    {
                        maximum =
                            std::max(maximum, std::abs(int(static_cast<int8_t>(source[p.source_filter[start + col]]))));
                    }
                    const uint16_t old_bits = uint16_t(source[p.source_scale[row * 2]])
                                              | (uint16_t(source[p.source_scale[row * 2 + 1]]) << 8);
                    const float old_scale = std::bit_cast<float>(uint32_t(old_bits) << 16);
                    const float scale     = old_scale * (float(maximum) / 7.f);
                    if (!std::isfinite(scale) || scale < 0)
                    {
                        throw std::runtime_error("Invalid source quantization scale");
                    }
                    const uint32_t bits = std::bit_cast<uint32_t>(scale);
                    const uint16_t bf   = uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
                    scales[row * 2 + 1] = bf & 255;
                    scales[row * 2 + 2] = bf >> 8;
                    for (uint32_t col = 0; col < p.width; ++col)
                    {
                        const int x = static_cast<int8_t>(source[p.source_filter[start + col]]);
                        const int value =
                            maximum ? std::clamp(int(std::nearbyint(float(x) * 7.f / float(maximum))), -7, 7) : 0;
                        q[start + col + 1] = uint8_t(value) & 15;
                    }
                }
                for (size_t i = 0; i < p.lo.size(); ++i) { dest[p.filter_offset + i] = q[p.lo[i]] | (q[p.hi[i]] << 4); }
                for (size_t i = 0; i < p.scale.size(); ++i) { dest[p.scale_offset + i] = scales[p.scale[i]]; }
            }
        }
    };
} // namespace simaai::llima
