#include "TestSupport.hpp"
#include "language/RopeUtils.hpp"
#include "language/VisualGrid.hpp"

#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using namespace simaai::llima;
using simaai::llima::test::require;

namespace
{
    struct Case
    {
        std::string rope_type;
        uint16_t rope_dimension_count;
        uint16_t head_dim;
        RopeScalingConfig scaling;
    };

    RopeScalingConfig scaling_of(const std::string& rope_type)
    {
        RopeScalingConfig scaling {};
        scaling.factor    = 1.0;
        scaling.rope_type = rope_type;
        return scaling;
    }

    uint16_t bits(Eigen::bfloat16 value)
    {
        return std::bit_cast<uint16_t>(value);
    }

    // A full-width table is the half-width one expanded: each (cos, sin) pair fills channel i and
    // imag_start + i with the real channel's sin negated, and the other channels hold cos 1, sin 0.
    void require_expansion(const RopeTable& half,
                           const RopeTable& full,
                           size_t tokens,
                           size_t half_width,
                           size_t imag_start,
                           size_t head_dim,
                           const std::string& name)
    {
        require(half.re.size() == tokens * half_width && half.im.size() == half.re.size(),
                name + ": half-width table is not rope_dimension_count / 2 wide");
        require(full.re.size() == tokens * head_dim && full.im.size() == full.re.size(),
                name + ": full-width table is not head_dim wide");
        for (size_t t = 0; t < tokens; ++t)
        {
            std::vector<bool> rotated(head_dim, false);
            for (size_t i = 0; i < half_width; ++i)
            {
                const auto re = half.re[t * half_width + i];
                const auto im = half.im[t * half_width + i];
                require(bits(full.re[t * head_dim + i]) == bits(re)
                            && bits(full.re[t * head_dim + imag_start + i]) == bits(re),
                        name + ": cos is not repeated on both channels of its pair");
                // Compared as values: a dropped frequency's sin 0 may be stored as +0 or -0.
                require(static_cast<float>(full.im[t * head_dim + i]) == -static_cast<float>(im)
                            && bits(full.im[t * head_dim + imag_start + i]) == bits(im),
                        name + ": sin is not negated on the real channel");
                rotated[i] = rotated[imag_start + i] = true;
            }
            for (size_t c = 0; c < head_dim; ++c)
            {
                if (rotated[c]) { continue; }
                require(static_cast<float>(full.re[t * head_dim + c]) == 1.0f
                            && static_cast<float>(full.im[t * head_dim + c]) == 0.0f,
                        name + ": an unrotated channel is not cos 1, sin 0");
            }
        }
    }

    VlmConfig mrope_config(bool interleaved, bool full_width)
    {
        VlmConfig cfg {};
        cfg.pipeline_cfg.max_num_tokens          = 16;
        cfg.lm_cfg.attn_cfg.head_dim             = 32;
        cfg.lm_cfg.rope_cfg.rope_theta           = 10000.0;
        cfg.lm_cfg.rope_cfg.rope_dimension_count = 32;
        cfg.lm_cfg.rope_cfg.rope_full_width      = full_width;
        cfg.lm_cfg.rope_cfg.rope_scaling         = scaling_of("mrope");
        cfg.lm_cfg.rope_cfg.rope_scaling.mrope_section =
            interleaved ? std::vector<size_t> { 6, 5, 5 } : std::vector<size_t> { 4, 6, 6 };
        cfg.lm_cfg.rope_cfg.rope_scaling.mrope_interleaved = interleaved;
        VisionModelConfig vision {};
        vision.num_spatial_patches = { 4, 4 };
        vision.spatial_merge_size  = 2;
        cfg.vm_cfg                 = vision;
        MmConnectionConfig mm {};
        mm.mm_tokens_per_image = 4;
        cfg.mm_cfg             = mm;
        return cfg;
    }

    void test_visual_grid()
    {
        auto cfg       = mrope_config(false, false);
        cfg.model_type = "vlm-qwen3_5";
        cfg.lm_cfg.moe_cfg.emplace();
        cfg.lm_cfg.hidden_size               = 2048;
        cfg.pipeline_cfg.max_num_tokens      = 128;
        cfg.pipeline_cfg.quantize_embeddings = false;
        cfg.vm_cfg->num_spatial_patches      = { 8, 8 };
        cfg.mm_cfg->mm_tokens_per_image      = 16;
        require(!VisualGrid::parse(cfg, "4"), "Identity grid should bypass pooling");
        require(!VisualGrid::parse(cfg, "4", 0.5), "Identity grid should leave token merging enabled");
        simaai::llima::test::require_throws<std::invalid_argument>([&] { VisualGrid::parse(cfg, "4x3", 0.5); },
                                                                   "Pooling accepted a merged image");
        const auto grid = VisualGrid::parse(cfg, "4x3").value();
        auto positions  = grid.position_config(cfg);
        require(positions.vm_cfg->num_spatial_patches == std::vector<uint16_t> { 6, 8 }
                    && positions.mm_cfg->mm_tokens_per_image == 12 && cfg.mm_cfg->mm_tokens_per_image == 16,
                "Incorrect rectangular rotary grid");
        std::vector<uint32_t> ids { 1 };
        std::vector<Eigen::bfloat16> features(128 * 2048, Eigen::bfloat16(0.0f));
        for (unsigned i = 0; i < 6; ++i)
        {
            for (unsigned j = 0; j < 16; ++j)
            {
                features[ids.size() * 2048] = Eigen::bfloat16(float(16 * i + j));
                ids.push_back(9);
            }
            ids.push_back(2);
        }
        grid.compact(ids, 9, features);
        require(ids.size() == 79 && ids.front() == 1, "Incorrect compact prompt length");
        for (unsigned i = 0; i < 6; ++i)
        {
            const auto start = 1 + i * 13;
            require(ids[start] == 9 && ids[start + 12] == 2, "Image placeholder shift");
            require(float(features[start * 2048]) == 16 * i && float(features[(start + 8) * 2048]) == 16 * i + 10,
                    "Pooled image order or average changed");
        }
        const auto& rope  = positions.lm_cfg.rope_cfg;
        const auto master = calc_freq_real_imag(128, "mrope", rope.rope_theta, 32, 32, rope.rope_scaling, false);
        const auto table  = calc_mrope_with_image(positions, master, 9, ids);
        // First image starts at 1. Its last row uses height 3 and width 4.
        require(table.re[12 * 16 + 4] == master.re[3 * 16 + 4] && table.re[12 * 16 + 10] == master.re[4 * 16 + 10],
                "Wrong mRoPE image coordinates");
        simaai::llima::test::require_throws<std::invalid_argument>([&] { VisualGrid::parse(cfg, "5x3"); },
                                                                   "Oversized visual grid accepted");
        std::vector<uint32_t> short_ids { 1, 9, 2 };
        simaai::llima::test::require_throws<std::invalid_argument>([&] { grid.compact(short_ids, 9, features); },
                                                                   "Incomplete visual span accepted");
    }

    void check_qwen35_merged_positions(bool full_width)
    {
        // Qwen3.5-4B rotates 64 of 256 channels. Two different selections keep 147 of 196 cells each.
        auto cfg                        = mrope_config(true, full_width);
        cfg.pipeline_cfg.max_num_tokens = 512;
        cfg.lm_cfg.attn_cfg.head_dim    = 256;
        cfg.vm_cfg->num_spatial_patches = { 28, 28 };
        cfg.mm_cfg->mm_tokens_per_image = 196;
        auto& rope                      = cfg.lm_cfg.rope_cfg;
        rope.rope_theta                 = 10000000;
        rope.rope_dimension_count       = 64;
        rope.rope_scaling.mrope_section = { 11, 11, 10 };
        const auto master = calc_freq_real_imag(512, "mrope", rope.rope_theta, 64, 256, rope.rope_scaling, full_width);
        std::vector<ImageTokenLayout> layouts(2);
        std::vector<uint32_t> ids { 1, 2, 3 };
        for (size_t image = 0; image < layouts.size(); ++image)
        {
            for (uint16_t cell = 0; cell < 196; ++cell)
            {
                if (cell % 4 != 2 * image) { layouts[image].cells.push_back(cell); }
            }
            ids.insert(ids.end(), 147, 9);
            ids.push_back(4);
        }
        const auto table     = calc_mrope_with_image(cfg, master, 9, ids, layouts);
        const size_t width   = full_width ? 256 : 32;
        const auto check_row = [&](size_t row, size_t time, size_t height, size_t column) {
            for (size_t c = 0; c < width; ++c)
            {
                const auto axis = (c % 32) % 3;
                const auto pos  = axis == 1 ? height : axis == 2 ? column : time;
                require(bits(table.re[row * width + c]) == bits(master.re[pos * width + c])
                            && bits(table.im[row * width + c]) == bits(master.im[pos * width + c]),
                        "Qwen3.5 merged M-RoPE position differs from the original grid");
            }
        };
        size_t row = 3;
        size_t pos = 3;
        for (const auto& layout : layouts)
        {
            for (const auto cell : layout.cells) { check_row(row++, pos, pos + cell / 14, pos + cell % 14); }
            pos += 14;
            check_row(row++, pos, pos, pos);
            ++pos;
        }
        // A DFlash verification block follows the last text token.
        for (size_t i = 0; i < 16; ++i) { check_row(row + i, pos + i, pos + i, pos + i); }

        // A 1x14 grid still spans 14 positions after merging down to seven tokens.
        cfg.vm_cfg->num_spatial_patches = { 2, 28 };
        cfg.mm_cfg->mm_tokens_per_image = 14;
        const std::vector<uint32_t> narrow_ids(7, 9);
        const std::vector<ImageTokenLayout> narrow_layout { { { 1, 3, 5, 7, 9, 11, 13 } } };
        simaai::llima::test::require_throws<std::invalid_argument>(
            [&] { calc_mrope_with_image(cfg, master, 9, narrow_ids, narrow_layout); },
            "Merged single-row grid exceeded the master M-RoPE table");
    }
} // namespace

int main()
{
    try
    {
        test_visual_grid();
        check_qwen35_merged_positions(false);
        check_qwen35_merged_positions(true);
        // Models compiled before full-width tables have no rope_full_width field.
        const auto legacy = nlohmann::json::parse(R"({"rope_theta": 10000.0, "rope_local_base_freq": 10000.0})");
        require(!legacy.get<RopeConfig>().rope_full_width, "A config without rope_full_width selected full width");
        auto current               = legacy;
        current["rope_full_width"] = true;
        require(current.get<RopeConfig>().rope_full_width, "rope_full_width: true was not read");

        RopeScalingConfig longrope                = scaling_of("longrope");
        longrope.original_max_position_embeddings = 4096;
        longrope.short_factor                     = std::vector<double>(12, 1.5); // 4 of 16 frequencies dropped
        longrope.long_factor                      = longrope.short_factor;
        const std::vector<Case> cases             = {
            { "default", 32, 32, scaling_of("default") },
            { "default", 16, 32, scaling_of("default") },
            { "proportional", 16, 64, scaling_of("proportional") },
            { "longrope", 32, 32, longrope },
        };
        constexpr uint16_t tokens = 8;
        for (const auto& c : cases)
        {
            const std::string name =
                c.rope_type + " " + std::to_string(c.rope_dimension_count) + "/" + std::to_string(c.head_dim);
            const auto half =
                calc_freq_real_imag(tokens, c.rope_type, 10000.0, c.rope_dimension_count, c.head_dim, c.scaling, false);
            const auto full =
                calc_freq_real_imag(tokens, c.rope_type, 10000.0, c.rope_dimension_count, c.head_dim, c.scaling, true);
            const size_t half_width = c.rope_dimension_count / 2;
            const size_t imag_start = c.rope_type == "proportional" ? c.head_dim / 2 : half_width;
            require_expansion(half, full, tokens, half_width, imag_start, c.head_dim, name);
        }
        for (const size_t t : { 0, 1, 7 })
        {
            require(static_cast<float>(
                        calc_freq_real_imag(tokens, "longrope", 10000.0, 32, 32, longrope, false).re[t * 16 + 15])
                        == 1.0f,
                    "A frequency dropped by the scaling is not cos 1 in the half-width table");
        }

        // 3 text tokens, one 2x2-grid image, then text: mRoPE positions in both layouts.
        const std::vector<uint32_t> ids = { 1, 2, 3, 9, 9, 9, 9, 4, 5 };
        for (const bool interleaved : { false, true })
        {
            const auto half_cfg = mrope_config(interleaved, false);
            const auto full_cfg = mrope_config(interleaved, true);
            require(rope_table_width(half_cfg, LayerType::FullAttention) == 16
                        && rope_table_width(full_cfg, LayerType::FullAttention) == 32,
                    "rope_table_width does not follow rope_full_width");
            const auto& rope = half_cfg.lm_cfg.rope_cfg;
            const auto half  = calc_mrope_with_image(
                half_cfg, calc_freq_real_imag(16, "mrope", rope.rope_theta, 32, 32, rope.rope_scaling, false), 9, ids);
            const auto full = calc_mrope_with_image(
                full_cfg, calc_freq_real_imag(16, "mrope", rope.rope_theta, 32, 32, rope.rope_scaling, true), 9, ids);
            require_expansion(half, full, 16, 16, 16, 32, interleaved ? "interleaved mrope" : "mrope");

            // Image token merging: an image that keeps cells 0, 2 and 3 of its 2x2 grid. Its tokens take
            // the full prompt's rows of those cells, and the text after it the same positions.
            const std::vector<uint32_t> merged_ids = { 1, 2, 3, 9, 9, 9, 4, 5 };
            const std::vector<ImageTokenLayout> layouts { { { 0, 2, 3 } } };
            for (const bool wide : { false, true })
            {
                const auto& cfg    = wide ? full_cfg : half_cfg;
                const auto master  = calc_freq_real_imag(16, "mrope", rope.rope_theta, 32, 32, rope.rope_scaling, wide);
                const auto whole   = calc_mrope_with_image(cfg, master, 9, ids);
                const auto merged  = calc_mrope_with_image(cfg, master, 9, merged_ids, layouts);
                const size_t width = wide ? 32 : 16;
                const std::vector<size_t> full_rows = { 0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
                for (size_t row = 0; row < full_rows.size(); ++row)
                {
                    for (size_t c = 0; c < width; ++c)
                    {
                        require(bits(merged.re[row * width + c]) == bits(whole.re[full_rows[row] * width + c])
                                    && bits(merged.im[row * width + c]) == bits(whole.im[full_rows[row] * width + c]),
                                "merged image rows do not follow their grid cells");
                    }
                }
                // A layout cell outside the grid is rejected.
                const std::vector<ImageTokenLayout> bad { { { 0, 2, 4 } } };
                require(simaai::llima::test::throws<std::runtime_error>(
                            [&] { calc_mrope_with_image(cfg, master, 9, merged_ids, bad); }),
                        "a cell outside the image grid was accepted");
            }
        }

        std::cout << "PASS rope_tables\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL rope_tables: " << error.what() << '\n';
        return 1;
    }
}
