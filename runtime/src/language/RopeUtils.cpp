#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <numbers>

#include <fmt/format.h>

#include "Utils.hpp"
#include "language/RopeUtils.hpp"


namespace simaai::llima
{

    namespace
    {
        Eigen::ArrayXf calc_rope_scaling_llama3(const Eigen::ArrayXf& inv_freq,
                                                const RopeScalingConfig& rope_scaling_cfg)
        {
            const auto& factor                           = rope_scaling_cfg.factor;
            const auto& low_freq_factor                  = rope_scaling_cfg.low_freq_factor;
            const auto& high_freq_factor                 = rope_scaling_cfg.high_freq_factor;
            const auto& original_max_position_embeddings = (rope_scaling_cfg.original_max_position_embeddings);
            double low_freq_wavelen                      = original_max_position_embeddings / low_freq_factor;
            double high_freq_wavelen                     = original_max_position_embeddings / high_freq_factor;
            auto wavelen                                 = (2 * std::numbers::pi) / inv_freq;
            // wavelen < high_freq_wavelen: do nothing
            // wavelen > low_freq_wavelen: divide by factor
            // otherwise: interpolate between the two, using a smooth factor
            Eigen::ArrayXf smooth_factor =
                ((original_max_position_embeddings / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor));
            Eigen::ArrayXf smoothed_inv_freq = ((1 - smooth_factor) * inv_freq / factor + smooth_factor * inv_freq);
            Eigen::ArrayXf inv_freq_llama =
                (wavelen < high_freq_wavelen)
                    .select(inv_freq, (wavelen > low_freq_wavelen).select(inv_freq / factor, smoothed_inv_freq));
            return inv_freq_llama;
        }


        Eigen::ArrayXf calc_rope_scaling_longrope(const Eigen::ArrayXf& inv_freq,
                                                  const RopeScalingConfig& rope_scaling_cfg,
                                                  uint16_t max_num_tokens)
        {
            if (max_num_tokens > rope_scaling_cfg.original_max_position_embeddings)
            {
                assert(rope_scaling_cfg.long_factor.has_value());
                auto long_factor = Eigen::Map<const Eigen::ArrayXd>(rope_scaling_cfg.long_factor.value().data(),
                                                                    rope_scaling_cfg.long_factor.value().size())
                                       .cast<float>();
                assert(long_factor.size() <= inv_freq.size());
                return inv_freq.segment(0, long_factor.size()) / long_factor;
            }
            else
            {
                assert(rope_scaling_cfg.short_factor.has_value());
                auto short_factor = Eigen::Map<const Eigen::ArrayXd>(rope_scaling_cfg.short_factor.value().data(),
                                                                     rope_scaling_cfg.short_factor.value().size())
                                        .cast<float>();
                assert(short_factor.size() <= inv_freq.size());
                return inv_freq.segment(0, short_factor.size()) / short_factor;
            }
        }
    } // namespace

    // rope_dimension_count controls the active width of the rotary table.
    // Proportional RoPE spaces the active frequencies over the full layer head dim;
    // other RoPE variants space them over the active rotary dim itself.
    // YaRN attention factor (mscale): scales cos/sin so attention magnitude is preserved
    // after frequency interpolation. Matches HF get_mscale in _compute_yarn_parameters.
    namespace
    {
        double get_yarn_attention_factor(double factor)
        {
            if (factor <= 1.0) { return 1.0; }
            return 0.1 * std::log(factor) + 1.0;
        }
    } // namespace

    // YaRN inv_freq: ramp between extrapolation (unscaled inv_freq) and interpolation
    // (inv_freq / factor) across the rotary dimensions; `base` is rope_theta.
    // Mirrors HF _compute_yarn_parameters (find_correction_range + ramp).
    namespace
    {
        Eigen::ArrayXf calc_rope_scaling_yarn(const Eigen::ArrayXf& inv_freq,
                                              const RopeScalingConfig& cfg,
                                              double base,
                                              uint16_t rope_dimension_count)
        {
            const double factor   = cfg.factor;
            const double orig_max = static_cast<double>(cfg.original_max_position_embeddings);
            const int dim         = rope_dimension_count;

            auto find_correction_dim = [&](double num_rotations) {
                return (dim * std::log(orig_max / (num_rotations * 2.0 * std::numbers::pi))) / (2.0 * std::log(base));
            };
            double low  = find_correction_dim(cfg.beta_fast);
            double high = find_correction_dim(cfg.beta_slow);
            if (cfg.truncate)
            {
                low  = std::floor(low);
                high = std::ceil(high);
            }
            low  = std::max(low, 0.0);
            high = std::min(high, static_cast<double>(dim - 1));
            if (high == low) { high += 0.001; }

            const Eigen::Index n = inv_freq.size(); // = dim / 2
            Eigen::ArrayXf ramp =
                ((Eigen::ArrayXf::LinSpaced(n, 0, static_cast<float>(n - 1)) - static_cast<float>(low))
                 / static_cast<float>(high - low))
                    .cwiseMax(0.0f)
                    .cwiseMin(1.0f);
            Eigen::ArrayXf extrapolation_factor = 1.0f - ramp;

            Eigen::ArrayXf interpolation = inv_freq / static_cast<float>(factor);
            return interpolation * (1.0f - extrapolation_factor) + inv_freq * extrapolation_factor;
        }
    } // namespace

    // Channel layout of a rotation over layer_head_dim channels: {half_rope_dim, imag_start}.
    // The rotation pairs channel i with channel imag_start + i for i < half_rope_dim and leaves
    // every other channel unchanged. Partial RoPE rotates a prefix of the head and passes the
    // tail through; proportional RoPE (Gemma4 full-attention layers) keeps the imaginary half at
    // layer_head_dim / 2, so an unrotated segment sits between the halves.
    //
    // The frequency tables the language pre models consume are laid out to match: each frequency
    // appears on both channels of its pair, with the sin of the real channel i negated, and
    // unrotated channels hold the neutral rotation of cos 1 and sin 0. This is the runtime side of
    // that contract; the compiler builds the same layout in sima_lmm/utils.py rope_channel_layout
    // and consumes it in language_pre_model.py.
    namespace
    {
        std::pair<uint16_t, uint16_t>
        rope_channel_layout(uint16_t rope_dimension_count, uint16_t layer_head_dim, bool proportional)
        {
            const uint16_t half_rope_dim = rope_dimension_count / 2;
            const uint16_t imag_start    = proportional ? layer_head_dim / 2 : half_rope_dim;
            assert(imag_start + half_rope_dim <= layer_head_dim);
            return { half_rope_dim, imag_start };
        }
    } // namespace


    // The result is layer_head_dim wide per token, in the layout rope_channel_layout describes.
    RopeTable calc_freq_real_imag(uint16_t max_num_tokens,
                                  const std::string& rope_type,
                                  double theta,
                                  uint16_t rope_dimension_count,
                                  uint16_t layer_head_dim,
                                  const RopeScalingConfig& rope_scaling_cfg)
    {
        assert(rope_dimension_count % 2 == 0);
        assert(layer_head_dim % 2 == 0);
        const auto [half_rope_dim, imag_start] =
            rope_channel_layout(rope_dimension_count, layer_head_dim, rope_type == "proportional");
        uint16_t frequency_denominator = (rope_type == "proportional" ? layer_head_dim : rope_dimension_count);
        auto inv_freq_seq              = Eigen::ArrayXd::LinSpaced(half_rope_dim, 0, rope_dimension_count - 2);
        Eigen::ArrayXf inv_freq = Eigen::pow(theta, inv_freq_seq / frequency_denominator).inverse().cast<float>();
        Eigen::ArrayXf scaled_inv_freq;
        // YaRN scales cos/sin by an attention factor (mscale); 1.0 for every other type.
        float yarn_attention_factor = 1.0f;
        if (rope_type.empty() || rope_type == "default" || rope_type == "mrope" || rope_type == "proportional")
        {
            scaled_inv_freq = inv_freq;
        }
        else if (rope_type == "linear") { scaled_inv_freq = inv_freq / rope_scaling_cfg.factor; }
        else if (rope_type == "llama3") { scaled_inv_freq = calc_rope_scaling_llama3(inv_freq, rope_scaling_cfg); }
        else if (rope_type == "longrope")
        {
            scaled_inv_freq = calc_rope_scaling_longrope(inv_freq, rope_scaling_cfg, max_num_tokens);
        }
        else if (rope_type == "yarn")
        {
            scaled_inv_freq = calc_rope_scaling_yarn(inv_freq, rope_scaling_cfg, theta, rope_dimension_count);
            // An explicitly configured attention_factor overrides the derived mscale.
            yarn_attention_factor = static_cast<float>(
                rope_scaling_cfg.attention_factor.value_or(get_yarn_attention_factor(rope_scaling_cfg.factor)));
        }
        else { throw std::runtime_error(fmt::format("{} rope type is not supported", rope_type)); }

        const auto num_scaled_freq = std::min<Eigen::Index>(scaled_inv_freq.size(), half_rope_dim);
        auto token_idx_seq         = Eigen::ArrayXf::LinSpaced(max_num_tokens, 0, max_num_tokens - 1);

        // Use row major type.
        MatrixXXf scaled_inv_freq_span =
            (token_idx_seq.matrix() * scaled_inv_freq.head(num_scaled_freq).matrix().transpose());
        MatrixXXf re_float = scaled_inv_freq_span.array().cos().matrix();
        MatrixXXf im_float = scaled_inv_freq_span.array().sin().matrix();
        if (rope_type == "longrope" && rope_scaling_cfg.attention_factor.has_value())
        {
            re_float *= rope_scaling_cfg.attention_factor.value();
            im_float *= rope_scaling_cfg.attention_factor.value();
        }
        else if (rope_type == "yarn")
        {
            // YaRN mscale: scale cos/sin to preserve attention magnitude.
            re_float *= yarn_attention_factor;
            im_float *= yarn_attention_factor;
        }

        // Each frequency lands on both channels of its rotation pair. The pre model multiplies sin
        // by a pure channel swap of the data, so the sin of the real channel carries the minus sign
        // of the rotation: out[i] = x[i] * cos - x[imag_start + i] * sin. Channels the rotation
        // does not reach keep the neutral rotation of cos 1 and sin 0: the tail of a partial
        // rotation, the middle segment of a proportional one, and any frequency the scaling dropped.
        MatrixXXbf re = MatrixXXbf::Ones(max_num_tokens, layer_head_dim);
        MatrixXXbf im = MatrixXXbf::Zero(max_num_tokens, layer_head_dim);
        for (const uint16_t start : { uint16_t(0), imag_start })
        {
            const float sign                                    = start == 0 ? -1.0f : 1.0f;
            re.block(0, start, max_num_tokens, num_scaled_freq) = re_float.cast<Eigen::bfloat16>();
            im.block(0, start, max_num_tokens, num_scaled_freq) = (sign * im_float).cast<Eigen::bfloat16>();
        }

        std::vector<Eigen::bfloat16> re_vec(static_cast<size_t>(max_num_tokens) * layer_head_dim);
        std::vector<Eigen::bfloat16> im_vec(static_cast<size_t>(max_num_tokens) * layer_head_dim);
        std::copy_n(re.data(), re_vec.size(), re_vec.data());
        std::copy_n(im.data(), im_vec.size(), im_vec.data());
        return { std::move(re_vec), std::move(im_vec) };
    }


    RopeTable calc_mrope_with_image(const VlmConfig& vlm_cfg,
                                    const RopeTable& master_rope_table,
                                    uint32_t image_token_id,
                                    std::span<const uint32_t> input_token_ids)
    {
        // Map the pre-calculated rope table in std::vector back to Eigen array. The table is
        // layer_head_dim wide, so every mrope section lives twice in it: once at the real half and
        // once at the imaginary half.  See rope_channel_layout.
        const auto& max_num_tokens             = vlm_cfg.pipeline_cfg.max_num_tokens;
        const auto& rope_cfg                   = vlm_cfg.lm_cfg.rope_cfg;
        uint16_t table_width                   = master_rope_table.re.size() / max_num_tokens;
        const auto layer_head_dim              = vlm_cfg.lm_cfg.attn_cfg.get_head_dim(LayerType::FullAttention);
        const auto [half_rope_dim, imag_start] = rope_channel_layout(
            static_cast<uint16_t>(rope_cfg.get_rope_dimension_count(LayerType::FullAttention)),
            static_cast<uint16_t>(layer_head_dim), rope_cfg.rope_scaling.rope_type == "proportional");
        assert(table_width == layer_head_dim);
        const std::array<uint16_t, 2> halves { 0, imag_start };
        Eigen::Map<const ArrayXXbf> master_re(master_rope_table.re.data(), max_num_tokens, table_width);
        Eigen::Map<const ArrayXXbf> master_im(master_rope_table.im.data(), max_num_tokens, table_width);

        // Since image size is fixed at the compile time, so the number of patches (or grids) per each
        // side is fixed.
        const auto& vm_cfg              = vlm_cfg.vm_cfg.value();
        size_t num_grids_h              = vm_cfg.num_spatial_patches[0] / vm_cfg.spatial_merge_size;
        size_t num_grids_w              = vm_cfg.num_spatial_patches[1] / vm_cfg.spatial_merge_size;
        const auto& mm_tokens_per_image = vlm_cfg.mm_cfg.value().mm_tokens_per_image;
        assert(num_grids_h * num_grids_w == mm_tokens_per_image);
        size_t max_num_grids_hw = std::max(num_grids_h, num_grids_w);

        // Get mrope parameters.
        const auto& rope_scaling = vlm_cfg.lm_cfg.rope_cfg.rope_scaling;
        assert(rope_scaling.mrope_section.has_value());
        const auto& mrope_sections    = rope_scaling.mrope_section.value();
        const auto& mrope_interleaved = rope_scaling.mrope_interleaved;

        // Construct the updated rope table.  Channels the mrope sections do not reach keep the
        // neutral rotation of cos 1 and sin 0, as calc_freq_real_imag leaves them.
        RopeTable updated_rope_table;
        updated_rope_table.re.assign(static_cast<size_t>(max_num_tokens) * table_width, Eigen::bfloat16 { 1.0f });
        updated_rope_table.im.assign(static_cast<size_t>(max_num_tokens) * table_width, Eigen::bfloat16 { 0.0f });
        Eigen::Map<ArrayXXbf> updated_re(updated_rope_table.re.data(), max_num_tokens, table_width);
        Eigen::Map<ArrayXXbf> updated_im(updated_rope_table.im.data(), max_num_tokens, table_width);

        size_t pos_idx   = 0;
        size_t token_idx = 0;
        size_t image_idx = 0;
        while (true)
        {
            assert(token_idx <= input_token_ids.size());

            // Find the first image token.
            auto it = std::find(input_token_ids.begin() + token_idx, input_token_ids.end(), image_token_id);

            // Fill the table for text tokens.
            size_t num_text_tokens;
            if (it == input_token_ids.end()) { num_text_tokens = max_num_tokens - token_idx; }
            else { num_text_tokens = std::distance(input_token_ids.begin(), it) - token_idx; }
            if (num_text_tokens > 0)
            {
                updated_re.block(token_idx, 0, num_text_tokens, table_width) =
                    (master_re.block(pos_idx, 0, num_text_tokens, table_width));
                updated_im.block(token_idx, 0, num_text_tokens, table_width) =
                    (master_im.block(pos_idx, 0, num_text_tokens, table_width));

                if (it == input_token_ids.end()) { break; }

                pos_idx += num_text_tokens;
                token_idx += num_text_tokens;
            }

            if (token_idx + mm_tokens_per_image > input_token_ids.size())
            {
                throw std::runtime_error("Not enough of input tokens for image " + std::to_string(image_idx));
            }

            // Fill the table for image tokens.
            if (mrope_interleaved)
            {
                assert(mrope_sections[0] >= mrope_sections[1] && mrope_sections[0] >= mrope_sections[2]);
                size_t temporal_offset = 0;
                size_t height_offset   = mrope_sections[0];
                size_t width_offset    = height_offset + mrope_sections[1];
                size_t curr_token_idx  = token_idx;

                for (size_t i = 0; i < num_grids_h; ++i)
                {
                    for (size_t j = 0; j < num_grids_w; ++j)
                    {
                        // Temporal.
                        updated_re.row(curr_token_idx) = master_re.row(pos_idx);
                        for (const size_t base : halves)
                        {
                            // Height.
                            updated_re(curr_token_idx, Eigen::seqN(base + 1, mrope_sections[1], Eigen::fix<3>)) =
                                master_re(pos_idx + i, Eigen::seqN(base + 1, mrope_sections[1], Eigen::fix<3>));
                            // Width.
                            updated_re(curr_token_idx, Eigen::seqN(base + 2, mrope_sections[2], Eigen::fix<3>)) =
                                master_re(pos_idx + j, Eigen::seqN(base + 2, mrope_sections[2], Eigen::fix<3>));
                        }
                        ++curr_token_idx;
                    }
                }
                curr_token_idx = token_idx;
                for (size_t i = 0; i < num_grids_h; ++i)
                {
                    for (size_t j = 0; j < num_grids_w; ++j)
                    {
                        // Temporal.
                        updated_im.row(curr_token_idx) = master_im.row(pos_idx);
                        for (const size_t base : halves)
                        {
                            // Height.
                            updated_im(curr_token_idx, Eigen::seqN(base + 1, mrope_sections[1], Eigen::fix<3>)) =
                                master_im(pos_idx + i, Eigen::seqN(base + 1, mrope_sections[1], Eigen::fix<3>));
                            // Width.
                            updated_im(curr_token_idx, Eigen::seqN(base + 2, mrope_sections[2], Eigen::fix<3>)) =
                                master_im(pos_idx + j, Eigen::seqN(base + 2, mrope_sections[2], Eigen::fix<3>));
                        }
                        ++curr_token_idx;
                    }
                }
            }
            else
            {
                size_t temporal_offset = 0;
                size_t height_offset   = mrope_sections[0];
                size_t width_offset    = height_offset + mrope_sections[1];
                size_t curr_token_idx  = token_idx;
                for (size_t i = 0; i < num_grids_h; ++i)
                {
                    for (size_t j = 0; j < num_grids_w; ++j)
                    {
                        for (const size_t base : halves)
                        {
                            // Temporal.
                            updated_re.block(curr_token_idx, base + temporal_offset, 1, mrope_sections[0]) =
                                (master_re.block(pos_idx, base + temporal_offset, 1, mrope_sections[0]));
                            // Height.
                            updated_re.block(curr_token_idx, base + height_offset, 1, mrope_sections[1]) =
                                (master_re.block(pos_idx + i, base + height_offset, 1, mrope_sections[1]));
                            // Width.
                            updated_re.block(curr_token_idx, base + width_offset, 1, mrope_sections[2]) =
                                (master_re.block(pos_idx + j, base + width_offset, 1, mrope_sections[2]));
                        }
                        ++curr_token_idx;
                    }
                }
                curr_token_idx = token_idx;
                for (size_t i = 0; i < num_grids_h; ++i)
                {
                    for (size_t j = 0; j < num_grids_w; ++j)
                    {
                        for (const size_t base : halves)
                        {
                            // Temporal.
                            updated_im.block(curr_token_idx, base + temporal_offset, 1, mrope_sections[0]) =
                                (master_im.block(pos_idx, base + temporal_offset, 1, mrope_sections[0]));
                            // Height.
                            updated_im.block(curr_token_idx, base + height_offset, 1, mrope_sections[1]) =
                                (master_im.block(pos_idx + i, base + height_offset, 1, mrope_sections[1]));
                            // Width.
                            updated_im.block(curr_token_idx, base + width_offset, 1, mrope_sections[2]) =
                                (master_im.block(pos_idx + j, base + width_offset, 1, mrope_sections[2]));
                        }
                        ++curr_token_idx;
                    }
                }
            }
            ++image_idx;
            pos_idx += max_num_grids_hw;
            token_idx += mm_tokens_per_image;
        }
        return updated_rope_table;
    }


} // namespace simaai::llima
