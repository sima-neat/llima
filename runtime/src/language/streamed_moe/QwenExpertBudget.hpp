#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace simaai::llima
{
    // Optional Qwen3.5-35B-A3B routing policy. Each model owns its resident set.
    class QwenExpertBudget
    {
        using BF = Eigen::bfloat16;
        std::array<std::array<bool, 256>, 40> eligible_ {};

    public:

        static constexpr uint32_t Resident = 39 * 160 + 256;
        static constexpr uint32_t Scratch  = 128; // At most one nonresident route per prefill row.

        // Forty 256-bit masks, highest bit first. The last layer also runs single-token
        // routing at the end of prefill and stays fully resident.
        explicit QwenExpertBudget(std::istream& in)
        {
            std::string bits;
            for (size_t layer = 0; layer < eligible_.size(); ++layer)
            {
                auto& row = eligible_[layer];
                if (!(in >> bits) || bits.size() != 64
                    || bits.find_first_not_of("0123456789abcdef") != std::string::npos)
                {
                    throw std::invalid_argument("Expected 40 lines of 64 hexadecimal digits");
                }
                for (size_t j = 0; j < 64; ++j)
                {
                    unsigned byte = bits[j] <= '9' ? bits[j] - '0' : bits[j] - 'a' + 10;
                    for (unsigned i = 0; i < 4; ++i) { row[j * 4 + i] = (byte & (8 >> i)) != 0; }
                }
                auto n = std::count(row.begin(), row.end(), true);
                if (n != (layer == 39 ? 256 : 160)) { throw std::invalid_argument("Unexpected resident count"); }
            }
            if (in >> bits) { throw std::invalid_argument("Trailing mask data"); }
        }

        [[nodiscard]] bool resident(uint32_t layer, uint32_t expert) const { return eligible_.at(layer).at(expert); }

        // Only reduce decode when the first four normalized weights carry enough mass.
        [[nodiscard]] static size_t decode_count(std::span<BF> weights, uint8_t layer, bool decode)
        {
            if (weights.size() != 8 || layer >= 40) { throw std::invalid_argument("Expected Qwen top-8 routing"); }
            if (!decode || layer < 4 || layer >= 34) { return 8; }
            float mass = 0;
            for (const auto value : weights.first<4>()) { mass += float(value); }
            if (!std::isfinite(mass)) { throw std::runtime_error("Invalid Qwen router mass"); }
            if (mass < .56f) { return 8; }
            const float divisor = std::pow(mass, .65f);
            for (auto& value : weights.first<4>()) { value = BF(float(value) / divisor); }
            return 4;
        }

        // Each prefill slot evaluates up to sixteen rows of a single trained expert.
        // Rank candidate slots by the importance of their routes, favoring the
        // instruction at the end of a multi-image prompt. Keep the original row order
        // for packing. Allow overflow to give every valid token at least one expert.
        void select_prefill(std::span<const int32_t> ids, std::span<BF> weights, int rows, int layer, bool images) const
        {
            if (layer < 0 || layer >= 39 || rows < 1 || rows > 128 || ids.size() != weights.size()
                || int(weights.size()) < 8 * rows)
            {
                throw std::invalid_argument("Unexpected Qwen prefill shape");
            }
            // Retain more routes in the first three and final three multi-token layers.
            const int limit = (images ? 40 : 88) + ((layer < 3 || layer >= 36) ? 16 : 0);
            struct Candidate
            {
                float gain;
                int id;
                int offset;
            };
            // Splitting at 16 rows accounts for the actual cost of a popular expert.
            std::array<std::vector<int>, 256> grouped;
            std::vector<Candidate> options;
            options.reserve(160 + rows / 2);
            std::array<float, 128> mass {};
            for (int i = 0; i < 8 * rows; ++i)
            {
                if (!std::isfinite(float(weights[i])) || float(weights[i]) < 0)
                {
                    throw std::runtime_error("Invalid router value");
                }
                if (eligible_[layer].at(ids[i])) { grouped[ids[i]].push_back(i); }
            }
            for (int e = 0; e < 256; ++e)
            {
                auto& g = grouped[e];
                if (g.size() > 16)
                {
                    std::sort(g.begin(), g.end(), [&](int a, int b) { return weights[a] > weights[b]; });
                }
                for (int a = 0; a < int(g.size()); a += 16)
                {
                    float gain = 0;
                    for (int j = a; j < std::min(a + 16, int(g.size())); j++)
                    {
                        const float x = float(weights[g[j]]);
                        gain += x * (x + .04f) * (images && g[j] / 8 >= rows - 16 ? 2.f : 1.f);
                    }
                    options.push_back({ gain, e, a });
                }
            }
            std::sort(options.begin(), options.end(), [](auto a, auto b) { return a.gain > b.gain; });
            std::array<bool, 1024> keep {};
            for (int k = 0; k < std::min(limit, int(options.size())); k++)
            {
                const auto& opt = options[k];
                const auto& g   = grouped[opt.id];
                for (int j = opt.offset; j < std::min(opt.offset + 16, int(g.size())); j++)
                {
                    keep[g[j]] = true;
                    mass[g[j] / 8] += float(weights[g[j]]);
                }
            }
            for (int r = 0; r < rows; r++)
            {
                if (mass[r] <= 0)
                {
                    int local = -1, any = r * 8;
                    for (int j = r * 8; j < r * 8 + 8; j++)
                    {
                        if (weights[j] > weights[any]) { any = j; }
                        if (eligible_[layer][ids[j]] && (local < 0 || weights[j] > weights[local])) { local = j; }
                    }
                    // A token with no positive resident route gets its strongest trained
                    // expert from the original NVMe bank in a temporary record.
                    const int best = local >= 0 && float(weights[local]) > 0 ? local : any;
                    if (!(float(weights[best]) > 0)) { throw std::runtime_error("Empty prefill route"); }
                    keep[best] = true;
                    mass[r]    = float(weights[best]);
                }
                float scale = std::pow(std::max(mass[r], .16f), -.65f);
                for (int i = 8 * r; i < 8 * r + 8; i++) { weights[i] = BF(keep[i] ? float(weights[i]) * scale : 0.f); }
            }
        }
    };
} // namespace simaai::llima
