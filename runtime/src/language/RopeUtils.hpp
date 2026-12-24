#pragma once

#include <cassert>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "EigenTypes.hpp"
#include "VlmConfig.hpp"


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


    RopeTable calc_mrope_with_image(const VlmConfig& vlm_cfg,
                                    const RopeTable& master_rope_table,
                                    uint32_t image_token_id,
                                    std::span<const uint32_t> input_token_ids);


    // RoPE position of each prefix row: cumsum(valid) - 1, so padding rows repeat the previous
    // position (leading padding rows take 0).
    std::vector<int32_t> make_prefix_positions(std::span<const uint8_t> valid);


    // Multimodal RoPE rows of a prefix, one per row of `valid`: the valid rows, in order, take the
    // Qwen-VL positions of their sequence (a text row one position, each run of image rows the
    // temporal/height/width grid of whole images); padding rows are zero.
    RopeTable make_prefix_mrope(const VlmConfig& vlm_cfg,
                                const RopeTable& master_rope_table,
                                std::span<const uint8_t> valid,
                                std::span<const uint8_t> image);


} // namespace simaai::llima
