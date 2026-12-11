#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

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

    // {half_rope_dim, imag_start}: channel i pairs with imag_start + i for i < half_rope_dim.
    // Mirrors rope_channel_layout in sima_lmm/utils.py.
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


    // full_width: layer_head_dim-wide signed tables, mirroring calc_freq_real_imag in
    // sima_lmm/utils.py. Otherwise half-width (cos, sin) tables, rope_dimension_count / 2 wide.
    RopeTable calc_freq_real_imag(uint16_t max_num_tokens,
                                  const std::string& rope_type,
                                  double theta,
                                  uint16_t rope_dimension_count,
                                  uint16_t layer_head_dim,
                                  const RopeScalingConfig& rope_scaling_cfg,
                                  bool full_width)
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

        // Channels outside the rotation keep cos 1 and sin 0. Full-width tables repeat each
        // frequency on both channels of its pair, with the real channel's sin negated.
        const uint16_t table_width                      = full_width ? layer_head_dim : half_rope_dim;
        MatrixXXbf re                                   = MatrixXXbf::Ones(max_num_tokens, table_width);
        MatrixXXbf im                                   = MatrixXXbf::Zero(max_num_tokens, table_width);
        re.block(0, 0, max_num_tokens, num_scaled_freq) = re_float.cast<Eigen::bfloat16>();
        if (full_width)
        {
            im.block(0, 0, max_num_tokens, num_scaled_freq)          = (-im_float).cast<Eigen::bfloat16>();
            re.block(0, imag_start, max_num_tokens, num_scaled_freq) = re_float.cast<Eigen::bfloat16>();
            im.block(0, imag_start, max_num_tokens, num_scaled_freq) = im_float.cast<Eigen::bfloat16>();
        }
        else { im.block(0, 0, max_num_tokens, num_scaled_freq) = im_float.cast<Eigen::bfloat16>(); }

        std::vector<Eigen::bfloat16> re_vec(static_cast<size_t>(max_num_tokens) * table_width);
        std::vector<Eigen::bfloat16> im_vec(static_cast<size_t>(max_num_tokens) * table_width);
        std::copy_n(re.data(), re_vec.size(), re_vec.data());
        std::copy_n(im.data(), im_vec.size(), im_vec.data());
        return { std::move(re_vec), std::move(im_vec) };
    }


    uint32_t rope_table_width(const VlmConfig& vlm_cfg, LayerType layer_type)
    {
        const auto& rope_cfg = vlm_cfg.lm_cfg.rope_cfg;
        return rope_cfg.rope_full_width ? vlm_cfg.lm_cfg.attn_cfg.get_head_dim(layer_type) :
                                          rope_cfg.get_rope_dimension_count(layer_type) / 2;
    }


    RopeTable calc_mrope_with_image(const VlmConfig& vlm_cfg,
                                    const RopeTable& master_rope_table,
                                    uint32_t image_token_id,
                                    std::span<const uint32_t> input_token_ids)
    {
        // Map the pre-calculated rope table in std::vector back to Eigen array. Each mrope
        // section appears in both halves of a full-width table and once in a half-width one.
        const auto& max_num_tokens             = vlm_cfg.pipeline_cfg.max_num_tokens;
        const auto& rope_cfg                   = vlm_cfg.lm_cfg.rope_cfg;
        uint16_t table_width                   = master_rope_table.re.size() / max_num_tokens;
        const auto layer_head_dim              = vlm_cfg.lm_cfg.attn_cfg.get_head_dim(LayerType::FullAttention);
        const auto [half_rope_dim, imag_start] = rope_channel_layout(
            static_cast<uint16_t>(rope_cfg.get_rope_dimension_count(LayerType::FullAttention)),
            static_cast<uint16_t>(layer_head_dim), rope_cfg.rope_scaling.rope_type == "proportional");
        const bool full_width = rope_cfg.rope_full_width;
        assert(table_width == (full_width ? layer_head_dim : half_rope_dim));
        const std::array<uint16_t, 2> section_starts { 0, imag_start };
        const std::span<const uint16_t> halves(section_starts.data(), full_width ? 2 : 1);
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

        // Construct the updated rope table; channels outside the sections keep cos 1 and sin 0.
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


    std::vector<int32_t> make_prefix_positions(std::span<const uint8_t> valid)
    {
        std::vector<int32_t> positions(valid.size());
        int32_t count = 0;
        for (size_t row = 0; row < positions.size(); ++row)
        {
            count += valid[row] != 0;
            positions[row] = std::max(count - 1, 0);
        }
        return positions;
    }


    RopeTable make_prefix_mrope(const VlmConfig& vlm_cfg,
                                const RopeTable& master_rope_table,
                                std::span<const uint8_t> valid,
                                std::span<const uint8_t> image)
    {
        if (!image.empty() && image.size() != valid.size())
        {
            throw std::invalid_argument("M-RoPE image flags must cover every prefix row");
        }
        const size_t max_num_tokens = vlm_cfg.pipeline_cfg.max_num_tokens;
        if (valid.size() > max_num_tokens || master_rope_table.re.size() % max_num_tokens != 0)
        {
            throw std::invalid_argument("The prefix is wider than the M-RoPE table");
        }
        const size_t per_image = vlm_cfg.mm_cfg.has_value() ? vlm_cfg.mm_cfg->mm_tokens_per_image : 0;
        // The valid rows as one sequence; the walk finds images by a placeholder ID.
        constexpr uint32_t image_row = std::numeric_limits<uint32_t>::max();
        std::vector<uint32_t> ids;
        size_t image_run = 0;
        for (size_t row = 0; row <= valid.size(); ++row)
        {
            const bool is_image = row < valid.size() && valid[row] && !image.empty() && image[row];
            if (is_image) { ++image_run; }
            else if (image_run)
            {
                if (per_image == 0 || image_run % per_image != 0)
                {
                    throw std::invalid_argument(
                        fmt::format("An image run of {} prefix rows is not a whole number of {}-token images",
                                    image_run, per_image));
                }
                image_run = 0;
            }
            if (row < valid.size() && valid[row]) { ids.push_back(is_image ? image_row : 0); }
        }
        const size_t dim = master_rope_table.re.size() / max_num_tokens;
        RopeTable rows;
        rows.re.assign(valid.size() * dim, Eigen::bfloat16 { 0.0f });
        rows.im.assign(rows.re.size(), Eigen::bfloat16 { 0.0f });
        if (ids.empty()) { return rows; }
        const auto sequence = calc_mrope_with_image(vlm_cfg, master_rope_table, image_row, ids);
        size_t index        = 0;
        for (size_t row = 0; row < valid.size(); ++row)
        {
            if (!valid[row]) { continue; }
            std::copy_n(sequence.re.data() + index * dim, dim, rows.re.data() + row * dim);
            std::copy_n(sequence.im.data() + index * dim, dim, rows.im.data() + row * dim);
            ++index;
        }
        return rows;
    }


    uint32_t make_prefix_mrope_next_position(const VlmConfig& vlm_cfg,
                                             std::span<const uint8_t> valid,
                                             std::span<const uint8_t> image)
    {
        if (!image.empty() && image.size() != valid.size())
        {
            throw std::invalid_argument("M-RoPE image flags must cover every prefix row");
        }
        size_t text_rows  = 0;
        size_t image_rows = 0;
        for (size_t row = 0; row < valid.size(); ++row)
        {
            if (!valid[row]) { continue; }
            if (!image.empty() && image[row]) { ++image_rows; }
            else { ++text_rows; }
        }
        if (image_rows == 0) { return static_cast<uint32_t>(text_rows); }
        const auto& vm_cfg     = vlm_cfg.vm_cfg.value();
        const size_t per_image = vlm_cfg.mm_cfg.value().mm_tokens_per_image;
        if (per_image == 0 || image_rows % per_image != 0)
        {
            throw std::invalid_argument(
                fmt::format("{} image rows are not a whole number of {}-token images", image_rows, per_image));
        }
        // As calc_mrope_with_image: each image advances the position by max(grid h, grid w).
        const size_t grid = std::max<size_t>(vm_cfg.num_spatial_patches[0] / vm_cfg.spatial_merge_size,
                                             vm_cfg.num_spatial_patches[1] / vm_cfg.spatial_merge_size);
        return static_cast<uint32_t>(text_rows + image_rows / per_image * grid);
    }


} // namespace simaai::llima
