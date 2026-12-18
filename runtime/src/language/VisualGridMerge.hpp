#pragma once
#include "MlaBuffer.hpp"
#include "VlmConfig.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace simaai::llima
{

    // A square encoder can feed a rectangular grid to the language model.
    // Keep the original stride for reading projected rows and the compact
    // dimensions for placeholder counts and multimodal rotary positions.
    struct VisualGrid
    {
        unsigned source;
        unsigned columns;
        unsigned rows;
        unsigned tokens() const { return columns * rows; }
    };

    inline std::optional<VisualGrid> visual_grid(const VlmConfig& cfg)
    {
        const char* setting = std::getenv("COUPANG_VISUAL_GRID");
        if (!setting || !*setting) { return std::nullopt; }
        if (cfg.model_type != "vlm-qwen3_5" || !cfg.vm_cfg || !cfg.mm_cfg || cfg.lm_cfg.hidden_size != 2048
            || cfg.vm_cfg->spatial_merge_size != 2 || cfg.pipeline_cfg.quantize_embeddings
            || !cfg.vm_cfg->deepstack_visual_indexes.empty())
        {
            throw std::invalid_argument("Spatial pooling requires Qwen3.5 BF16 image features");
        }

        const auto& patches = cfg.vm_cfg->num_spatial_patches;
        if (patches.size() != 2 || patches[0] != patches[1] || (patches[0] != 8 && patches[0] != 28))
        {
            throw std::invalid_argument("Expected the 128 or 448 pixel Qwen3.5 encoder");
        }
        const unsigned source = patches[0] / 2;
        if (cfg.mm_cfg->mm_tokens_per_image != source * source)
        {
            throw std::invalid_argument("Image token count does not match the projector");
        }

        const auto dimension = [source](std::string_view value) {
            unsigned n        = 0;
            auto [end, error] = std::from_chars(value.begin(), value.end(), n);
            if (error != std::errc {} || end != value.end() || n == 0 || n > source)
            {
                throw std::invalid_argument("COUPANG_VISUAL_GRID expects N or WxH within the projector");
            }
            return n;
        };
        std::string_view value(setting);
        const auto sep         = value.find('x');
        const unsigned columns = dimension(value.substr(0, sep));
        const unsigned rows    = sep == value.npos ? columns : dimension(value.substr(sep + 1));
        if (columns == source && rows == source) { return std::nullopt; }
        return VisualGrid { source, columns, rows };
    }

    inline void merge_visual_grid(std::vector<uint32_t>& ids, uint32_t image_id, MlaBuffer* buf, VisualGrid grid)
    {
        constexpr size_t width = 2048;
        const size_t full      = grid.source * grid.source;
        if (buf->get_dtype() != "bfloat16" || buf->get_num_elems() < ids.size() * width
            || buf->get_buf_len() != buf->get_num_elems() * sizeof(Eigen::bfloat16))
        {
            throw std::invalid_argument("Expected contiguous BF16 image embeddings");
        }
        // Read each image before writing its contracted rows. Earlier destinations
        // never overlap a later image. Wait for the vision executor before mapping.
        buf->invalidate_cache();
        auto* rows = static_cast<Eigen::bfloat16*>(buf->get_virtual_addr());
        std::vector<uint32_t> compact;
        compact.reserve(ids.size());
        std::vector<Eigen::bfloat16> pooled(grid.tokens() * width);
        size_t cursor = 0;
        while (cursor < ids.size())
        {
            const auto first = std::find(ids.begin() + cursor, ids.end(), image_id);
            if (first == ids.end()) { break; }
            const size_t start = first - ids.begin();
            if (start + full > ids.size()
                || !std::all_of(ids.begin() + start, ids.begin() + start + full,
                                [image_id](auto id) { return id == image_id; }))
            {
                throw std::invalid_argument("Unexpected visual feature span");
            }
            compact.insert(compact.end(), ids.begin() + cursor, ids.begin() + start);
            for (unsigned y = 0; y < grid.rows; ++y)
            {
                for (unsigned x = 0; x < grid.columns; ++x)
                {
                    const unsigned y0                = y * grid.source / grid.rows;
                    const unsigned y1                = (y + 1) * grid.source / grid.rows;
                    const unsigned x0                = x * grid.source / grid.columns;
                    const unsigned x1                = (x + 1) * grid.source / grid.columns;
                    Eigen::Array<float, 2048, 1> sum = Eigen::Array<float, 2048, 1>::Zero();
                    for (unsigned i = y0; i < y1; ++i)
                    {
                        for (unsigned j = x0; j < x1; ++j)
                        {
                            sum += Eigen::Map<const Eigen::Array<Eigen::bfloat16, 2048, 1>>(
                                       rows + (start + i * grid.source + j) * width)
                                       .cast<float>();
                        }
                    }
                    Eigen::Map<Eigen::Array<Eigen::bfloat16, 2048, 1>> dst(pooled.data()
                                                                           + (y * grid.columns + x) * width);
                    dst = (sum / float((y1 - y0) * (x1 - x0))).cast<Eigen::bfloat16>();
                }
            }
            std::copy(pooled.begin(), pooled.end(), rows + compact.size() * width);
            compact.insert(compact.end(), grid.tokens(), image_id);
            cursor = start + full;
        }
        compact.insert(compact.end(), ids.begin() + cursor, ids.end());
        std::fill(rows + compact.size() * width, rows + buf->get_num_elems(), Eigen::bfloat16(0));
        buf->flush_cache();
        ids.swap(compact);
    }
} // namespace simaai::llima
