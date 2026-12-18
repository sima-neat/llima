#pragma once
#include "MlaBuffer.hpp"
#include "VlmConfig.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace simaai::llima
{

    // Experimental static spatial pooling after the trained 14x14 visual projector.
    // The physical vision output stays at full size. The LM sees a compact grid.
    inline unsigned visual_grid_side(const VlmConfig& cfg)
    {
        const char* setting = std::getenv("COUPANG_VISUAL_GRID");
        if (!setting || !*setting) { return 0; }
        std::string_view value(setting);
        unsigned side     = 0;
        auto [end, error] = std::from_chars(value.begin(), value.end(), side);
        if (error != std::errc {} || end != value.end() || side < 1 || side > 14)
        {
            throw std::invalid_argument("COUPANG_VISUAL_GRID must be 1..14");
        }
        if (cfg.model_type != "vlm-qwen3_5" || !cfg.vm_cfg || !cfg.mm_cfg || cfg.mm_cfg->mm_tokens_per_image != 196
            || cfg.lm_cfg.hidden_size != 2048 || cfg.vm_cfg->num_spatial_patches != std::vector<uint16_t> { 28, 28 }
            || cfg.vm_cfg->spatial_merge_size != 2 || cfg.pipeline_cfg.quantize_embeddings
            || !cfg.vm_cfg->deepstack_visual_indexes.empty())
        {
            throw std::invalid_argument("Spatial pooling requires Qwen3.5 448 BF16 image features");
        }
        return side == 14 ? 0 : side;
    }

    inline void merge_visual_grid(std::vector<uint32_t>& ids, uint32_t image_id, MlaBuffer* buf, unsigned side)
    {
        constexpr size_t width = 2048, full = 196;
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
        std::vector<Eigen::bfloat16> pooled(side * side * width);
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
            for (unsigned y = 0; y < side; ++y)
            {
                for (unsigned x = 0; x < side; ++x)
                {
                    unsigned y0 = y * 14 / side, y1 = (y + 1) * 14 / side, x0 = x * 14 / side, x1 = (x + 1) * 14 / side;
                    Eigen::Array<float, 2048, 1> sum = Eigen::Array<float, 2048, 1>::Zero();
                    for (unsigned i = y0; i < y1; ++i)
                    {
                        for (unsigned j = x0; j < x1; ++j)
                        {
                            sum += Eigen::Map<const Eigen::Array<Eigen::bfloat16, 2048, 1>>(
                                       rows + (start + i * 14 + j) * width)
                                       .cast<float>();
                        }
                    }
                    Eigen::Map<Eigen::Array<Eigen::bfloat16, 2048, 1>> dst(pooled.data() + (y * side + x) * width);
                    dst = (sum / float((y1 - y0) * (x1 - x0))).cast<Eigen::bfloat16>();
                }
            }
            std::copy(pooled.begin(), pooled.end(), rows + compact.size() * width);
            compact.insert(compact.end(), side * side, image_id);
            cursor = start + full;
        }
        compact.insert(compact.end(), ids.begin() + cursor, ids.end());
        std::fill(rows + compact.size() * width, rows + buf->get_num_elems(), Eigen::bfloat16(0));
        buf->flush_cache();
        ids.swap(compact);
    }
} // namespace simaai::llima
