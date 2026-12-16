#pragma once

#include <cassert>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "EigenTypes.hpp"
#include "VlmConfig.hpp"
#include "language/ImageTokenLayout.hpp"


namespace simaai::llima
{

    // Host-side real and imaginary rotary position values indexed by token position.
    struct RopeTable
    {
        std::vector<Eigen::bfloat16> re;
        std::vector<Eigen::bfloat16> im;
    };


    RopeTable calc_freq_real_imag(uint16_t max_num_tokens,
                                  const std::string& rope_type,
                                  double theta,
                                  uint16_t rope_dimension_count,
                                  uint16_t layer_head_dim,
                                  const RopeScalingConfig& rope_scaling_cfg,
                                  bool full_width);


    // Channels per token of the freq_real / freq_imag tables of a layer type.
    uint32_t rope_table_width(const VlmConfig& vlm_cfg, LayerType layer_type);


    // image_layouts, when given, holds each image's kept tokens after image token merging; they keep their
    // full-grid positions.
    RopeTable calc_mrope_with_image(const VlmConfig& vlm_cfg,
                                    const RopeTable& master_rope_table,
                                    uint32_t image_token_id,
                                    std::span<const uint32_t> input_token_ids,
                                    std::span<const ImageTokenLayout> image_layouts = {});


} // namespace simaai::llima
