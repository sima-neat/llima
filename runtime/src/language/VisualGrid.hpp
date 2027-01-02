#pragma once

#include <algorithm>
#include <charconv>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <Eigen/Core>

#include "VlmConfig.hpp"

namespace simaai::llima
{
    // The projector always writes a full square grid. Only the language input is compacted.
    struct VisualGrid
    {
        uint16_t source;
        uint16_t columns;
        uint16_t rows;

        [[nodiscard]] uint16_t tokens() const { return columns * rows; }

        static std::optional<VisualGrid>
        parse(const VlmConfig& cfg, std::string_view value, double image_token_merge = 0.0)
        {
            if (cfg.model_type != "vlm-qwen3_5" || !cfg.vm_cfg || !cfg.mm_cfg || !cfg.lm_cfg.is_moe()
                || cfg.lm_cfg.hidden_size != 2048 || cfg.vm_cfg->spatial_merge_size != 2
                || cfg.pipeline_cfg.quantize_embeddings || !cfg.vm_cfg->deepstack_visual_indexes.empty())
            {
                throw std::invalid_argument("Visual pooling requires Qwen3.5 MoE BF16 image embeddings");
            }
            const auto& patches = cfg.vm_cfg->num_spatial_patches;
            if (patches.size() != 2 || patches[0] != patches[1] || (patches[0] != 8 && patches[0] != 28))
            {
                throw std::invalid_argument("Expected a 128 or 448 pixel encoder");
            }
            const uint16_t side = patches[0] / 2;
            if (cfg.mm_cfg->mm_tokens_per_image != side * side)
            {
                throw std::invalid_argument("Image token count does not match the projector");
            }
            const auto dimension = [side](std::string_view text) {
                uint16_t n              = 0;
                const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
                if (error != std::errc {} || end != text.data() + text.size() || !n || n > side)
                {
                    throw std::invalid_argument("Visual grid must be N or WxH within the projected grid");
                }
                return n;
            };
            const auto sep   = value.find('x');
            const uint16_t w = dimension(value.substr(0, sep));
            const uint16_t h = sep == value.npos ? w : dimension(value.substr(sep + 1));
            if (w == side && h == side) { return std::nullopt; }
            // Pooling reads the full projector grid. ToMe has already removed some of its cells.
            if (image_token_merge > 0.0)
            {
                throw std::invalid_argument("Unset COUPANG_VISUAL_GRID before using image token merging");
            }
            return VisualGrid { side, w, h };
        }

        [[nodiscard]] VlmConfig position_config(VlmConfig cfg) const
        {
            cfg.mm_cfg->mm_tokens_per_image = tokens();
            cfg.vm_cfg->num_spatial_patches = { static_cast<uint16_t>(2 * rows), static_cast<uint16_t>(2 * columns) };
            return cfg;
        }

        // Text rows are gathered later. Read a whole image before overwriting any of its input.
        void compact(std::vector<uint32_t>& ids, uint32_t image_id, std::span<Eigen::bfloat16> data) const
        {
            constexpr size_t width = 2048;
            const size_t full      = source * source;
            if (data.size() < ids.size() * width) { throw std::invalid_argument("Short image embedding buffer"); }
            std::vector<Eigen::bfloat16> pooled(tokens() * width);
            size_t out = 0;
            for (size_t pos = 0; pos < ids.size();)
            {
                if (ids[pos] != image_id)
                {
                    ids[out++] = ids[pos++];
                    continue;
                }
                if (pos + full > ids.size() || !std::all_of(ids.begin() + pos, ids.begin() + pos + full, [=](auto id) {
                        return id == image_id;
                    }))
                {
                    throw std::invalid_argument("Incomplete visual feature span");
                }
                for (unsigned y = 0; y < rows; ++y)
                {
                    const unsigned y0 = y * source / rows;
                    const unsigned y1 = (y + 1) * source / rows;
                    for (unsigned x = 0; x < columns; ++x)
                    {
                        const unsigned x0                 = x * source / columns;
                        const unsigned x1                 = (x + 1) * source / columns;
                        Eigen::Array<float, width, 1> sum = Eigen::Array<float, width, 1>::Zero();
                        for (unsigned i = y0; i < y1; ++i)
                        {
                            for (unsigned j = x0; j < x1; ++j)
                            {
                                const auto* row = data.data() + (pos + i * source + j) * width;
                                sum += Eigen::Map<const Eigen::Array<Eigen::bfloat16, width, 1>>(row).cast<float>();
                            }
                        }
                        Eigen::Map<Eigen::Array<Eigen::bfloat16, width, 1>> dst(pooled.data()
                                                                                + (y * columns + x) * width);
                        dst = (sum / float((y1 - y0) * (x1 - x0))).cast<Eigen::bfloat16>();
                    }
                }
                std::copy(pooled.begin(), pooled.end(), data.begin() + out * width);
                std::fill_n(ids.begin() + out, tokens(), image_id);
                out += tokens();
                pos += full;
            }
            ids.resize(out);
            std::fill(data.begin() + out * width, data.end(), Eigen::bfloat16(0));
        }
    };
} // namespace simaai::llima
