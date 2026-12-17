#include "action/ActionHost.hpp"
#include "ActionModel.hpp"
#include "CameraRecipeReference.hpp"
#include "MemoryLayoutSupport.hpp"
#include "TestSupport.hpp"
#include "action/ActionConfig.hpp"
#include "action/CameraProcessors.hpp"
#include "action/ContractRecipe.hpp"
#include "action/EpisodeMemoryStage.hpp"
#include "action/Fixtures.hpp"
#include "action/PolicyCheck.hpp"
#include "language/PrefixCheck.hpp"
#include "language/RopeUtils.hpp"
#include "package/ModelConfigs.hpp"
#include "vlm/CameraTransform.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <tuple>

#include <cnpy.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>

using namespace simaai::llima;
using namespace simaai::llima::action;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

namespace
{

    bool visible(const std::vector<Eigen::bfloat16>& mask, size_t columns, size_t row, size_t column)
    {
        return static_cast<float>(mask[row * columns + column]) == 0.0f;
    }

    // openpi make_att_2d_masks, then the engine's relaxation: padding queries are not masked.
    bool reference_visible(const std::vector<int>& att, const std::vector<int>& pad, size_t i, size_t j)
    {
        const int cum_i = std::accumulate(att.begin(), att.begin() + i + 1, 0);
        const int cum_j = std::accumulate(att.begin(), att.begin() + j + 1, 0);
        return pad[j] && cum_j <= cum_i;
    }

    // The element-wise prefix mask the engine built before row replication; the byte-exact reference.
    std::vector<Eigen::bfloat16> reference_prefix_mask(const PrefixLayout& layout)
    {
        const size_t width = layout.valid.size();
        std::vector<Eigen::bfloat16> mask(width * width, MaskHidden);
        for (size_t query = 0; query < width; ++query)
        {
            auto* row = mask.data() + query * width;
            for (size_t key = 0; key < width; ++key)
            {
                if (layout.valid[key] && layout.cumulative[key] <= layout.cumulative[query]) { row[key] = MaskVisible; }
            }
        }
        return mask;
    }

    // The mask as write_prefix_mask lays it out in an MLA buffer (rows padded to 16 bytes), read back
    // without the padding.
    std::vector<Eigen::bfloat16> prefix_mask(const PrefixLayout& layout)
    {
        const size_t width     = layout.valid.size();
        const size_t row_bytes = (width * sizeof(Eigen::bfloat16) + 15) / 16 * 16;
        std::vector<std::byte> device(width * row_bytes, std::byte { 0x7f });
        write_prefix_mask(layout, device, row_bytes);
        std::vector<Eigen::bfloat16> mask(width * width);
        for (size_t row = 0; row < width; ++row)
        {
            std::memcpy(mask.data() + row * width, device.data() + row * row_bytes, width * sizeof(Eigen::bfloat16));
        }
        return mask;
    }

    bool same_bytes(const std::vector<Eigen::bfloat16>& a, const std::vector<Eigen::bfloat16>& b)
    {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Eigen::bfloat16)) == 0;
    }

    // Row replication gives the reference bytes; no valid row is fully hidden; all values finite.
    void check_prefix_mask(const PrefixLayout& layout, const char* what)
    {
        const auto mask = prefix_mask(layout);
        require(same_bytes(mask, reference_prefix_mask(layout)),
                std::string(what) + ": mask differs from the reference");
        const size_t width = layout.valid.size();
        for (size_t query = 0; query < width; ++query)
        {
            bool sees = false;
            for (size_t key = 0; key < width; ++key)
            {
                const float value = static_cast<float>(mask[query * width + key]);
                require(std::isfinite(value), std::string(what) + ": non-finite mask value");
                sees = sees || value == 0.0f;
            }
            require(!layout.valid[query] || sees, std::string(what) + ": a valid row hides every key");
        }
    }

    void test_masks()
    {
        const auto image = [](uint32_t slot, uint32_t rows) {
            return PrefixSegment { PrefixSegment::Kind::Image, slot, "", rows, 0, false };
        };
        const auto text = [](uint32_t rows) {
            return PrefixSegment { PrefixSegment::Kind::Language, 0, "", rows, 0, false };
        };
        // π0.5: three image slots (one always masked) and language, every att 0, padded group.
        std::vector<PrefixSegment> pi05 { image(0, 16), image(1, 16), image(2, 16), text(20) };
        pi05[2].always_masked = true;
        check_prefix_mask(make_prefix_layout(pi05, 80, std::vector<uint8_t> { 1, 1, 1 }, 7), "pi0.5");
        // SmolVLA: two cameras, language, then a state row with att 1.
        const std::vector<PrefixSegment> smolvla { image(0, 8),
                                                   image(1, 8),
                                                   text(12),
                                                   { PrefixSegment::Kind::State, 0, "observation.state", 1, 1,
                                                     false } };
        check_prefix_mask(make_prefix_layout(smolvla, 32, std::vector<uint8_t> { 1, 1 }, 5), "SmolVLA");
        // An odd width pads every row (177 BF16 values = 354 bytes, rows of 368).
        check_prefix_mask(make_prefix_layout(smolvla, 177, std::vector<uint8_t> { 1, 1 }, 5), "SmolVLA width 177");
        // An absent first camera: its rows are padding, and no query sees them.
        const auto absent = make_prefix_layout(smolvla, 32, std::vector<uint8_t> { 0, 1 }, 5);
        check_prefix_mask(absent, "absent camera");
        const auto mask = prefix_mask(absent);
        for (size_t query = 0; query < 32; ++query)
        {
            for (size_t key = 0; key < 8; ++key)
            {
                require(!absent.valid[key] && static_cast<float>(mask[query * 32 + key]) != 0.0f,
                        "A query sees an absent camera's row");
            }
        }
    }

    void test_prefix_layout()
    {
        // Two cameras (the second absent), a 4-row language segment with 2 real tokens, one state row,
        // padded to a group of 12 rows.
        const std::vector<PrefixSegment> segments {
            { PrefixSegment::Kind::Image, 0, "", 3, 0, false },
            { PrefixSegment::Kind::Image, 1, "", 3, 0, false },
            { PrefixSegment::Kind::Language, 0, "", 4, 0, false },
            { PrefixSegment::Kind::State, 0, "state", 1, 1, false },
        };
        const std::vector<uint8_t> present { 1, 0 };
        const auto layout = make_prefix_layout(segments, 12, present, 2);
        const std::vector<int> pad { 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0 };
        const std::vector<int> att { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0 };
        require(layout.valid_rows == 6, "Valid prefix rows");
        const auto mask = prefix_mask(layout);
        for (size_t i = 0; i < 12; ++i)
        {
            for (size_t j = 0; j < 12; ++j)
            {
                require(visible(mask, 12, i, j) == reference_visible(att, pad, i, j), "Prefix mask differs");
            }
        }
        const auto positions = make_prefix_positions(layout.valid);
        const std::vector<int32_t> expected { 0, 1, 2, 2, 2, 2, 3, 4, 4, 4, 5, 5 };
        require(positions == expected, "Prefix positions are not cumsum(valid) - 1");

        // Joint: prefix columns then 2 action columns; cross: prefix columns only.
        const auto joint = make_head_mask(layout, MaskKind::Joint, SuffixAttention::Causal, 2, 2, 16);
        for (size_t j = 0; j < 14; ++j)
        {
            require(visible(joint, 16, 1, j) == (j < 12 && pad[j]), "Joint mask prefix columns");
        }
        require(visible(joint, 16, 0, 14) && !visible(joint, 16, 0, 15) && visible(joint, 16, 1, 15),
                "Causal action columns");
        const auto both = make_head_mask(layout, MaskKind::Joint, SuffixAttention::Bidirectional, 2, 2, 16);
        require(visible(both, 16, 0, 15), "Bidirectional action columns");
        const auto cross = make_head_mask(layout, MaskKind::Cross, SuffixAttention::Bidirectional, 2, 2, 12);
        for (size_t j = 0; j < 12; ++j) { require(visible(cross, 12, 0, j) == bool(pad[j]), "Cross mask"); }

        // Prefix-token masks: one row over 16 columns; columns past the prefix are hidden.
        const std::vector<int> image { 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0 };
        for (const auto kind : { MaskKind::Valid, MaskKind::Image, MaskKind::Text })
        {
            const auto head = make_head_mask(layout, kind, SuffixAttention::Bidirectional, 2, 1, 16);
            require(head.size() == 16, "Prefix-token mask is one row");
            for (size_t j = 0; j < 16; ++j)
            {
                const bool expected = j < 12 && pad[j]
                                      && (kind == MaskKind::Image ? image[j] == 1 :
                                          kind == MaskKind::Text  ? image[j] == 0 :
                                                                    true);
                require(visible(head, 16, 0, j) == expected, "Valid/image/text mask");
            }
        }
        require(!has_action_rows(MaskKind::Valid) && has_action_rows(MaskKind::Cross), "Mask row kinds");


        // π0.5's joint mask: 712 prefix keys + 50 actions = 762 BF16 values (1524 bytes), not a multiple
        // of 8, so each row sits in a 1536-byte MLA row and the 12-byte gap is left alone.
        const std::vector<PrefixSegment> pi05 {
            { PrefixSegment::Kind::Image, 0, "", 256, 0, false },
            { PrefixSegment::Kind::Image, 1, "", 256, 0, false },
            { PrefixSegment::Kind::Language, 0, "", 200, 0, false },
        };
        const auto wide            = make_prefix_layout(pi05, 712, std::vector<uint8_t> { 1, 1 }, 10);
        const auto joint_wide      = make_head_mask(wide, MaskKind::Joint, SuffixAttention::Causal, 50, 50, 762);
        constexpr size_t row_bytes = 1536;
        std::vector<std::byte> device(50 * row_bytes, std::byte { 0xAB });
        write_mask_rows(joint_wide, 762, device, row_bytes);
        for (size_t query = 0; query < 50; ++query)
        {
            const auto* row = reinterpret_cast<const Eigen::bfloat16*>(device.data() + query * row_bytes);
            for (size_t key = 0; key < 762; ++key)
            {
                const bool expected = key < 712 ? key < 522 : key - 712 <= query;
                require((static_cast<float>(row[key]) == 0.0f) == expected, "Padded joint mask row");
            }
            for (size_t byte = 762 * 2; byte < row_bytes; ++byte)
            {
                require(device[query * row_bytes + byte] == std::byte { 0xAB }, "The row gap was written");
            }
        }
        require_throws<std::logic_error>([&] { write_mask_rows(joint_wide, 762, device, 1524 - 2); },
                                         "Rows narrower than the mask were accepted");
        require_throws<std::logic_error>(
            [&] { write_mask_rows(joint_wide, 762, std::span(device).first(49 * row_bytes), row_bytes); },
            "A buffer short of a row was accepted");
    }

    void test_mrope()
    {
        // A 2 x 3 grid image (non-square) between text rows, with padding rows, against positions worked
        // out by hand: text 0 1, image temporal 2 / height 2 + i / width 2 + j, text after it from
        // 2 + max(2, 3) = 5. Each mrope section of the 6 frequencies appears once in a half-width table
        // (a package compiled without rope_full_width) and in both halves of a full-width one.
        VlmConfig cfg;
        cfg.pipeline_cfg.max_num_tokens = 32;
        cfg.vm_cfg.emplace();
        cfg.vm_cfg->num_spatial_patches = { 4, 6 };
        cfg.vm_cfg->spatial_merge_size  = 2;
        cfg.mm_cfg.emplace();
        cfg.mm_cfg->mm_tokens_per_image                = 6;
        cfg.lm_cfg.attn_cfg.head_dim                   = 12;
        cfg.lm_cfg.rope_cfg.rope_dimension_count       = 12;
        cfg.lm_cfg.rope_cfg.rope_scaling.mrope_section = std::vector<size_t> { 2, 2, 2 };
        constexpr size_t half                          = 6;
        std::vector<uint8_t> valid(16, 0);
        std::vector<uint8_t> image(16, 0);
        for (const int row : { 0, 1, 2, 3, 4, 5, 6, 7, 10, 11 }) { valid[row] = 1; }
        for (int row = 2; row < 8; ++row) { image[row] = 1; }
        for (const bool full_width : { false, true })
        {
            cfg.lm_cfg.rope_cfg.rope_full_width = full_width;
            const size_t dim                    = rope_table_width(cfg, LayerType::FullAttention);
            require(dim == (full_width ? 2 * half : half), "The M-RoPE table width follows rope_full_width");
            RopeTable master;
            for (size_t pos = 0; pos < 32; ++pos)
            {
                for (size_t c = 0; c < dim; ++c)
                {
                    master.re.emplace_back(static_cast<float>(pos * 16 + c));
                    master.im.emplace_back(-static_cast<float>(pos * 16 + c));
                }
            }
            for (const bool interleaved : { false, true })
            {
                cfg.lm_cfg.rope_cfg.rope_scaling.mrope_interleaved = interleaved;
                const auto rows                                    = make_prefix_mrope(cfg, master, valid, image);
                require(rows.re.size() == 16 * dim && rows.im.size() == 16 * dim, "M-RoPE rows cover the prefix");
                for (size_t row = 0; row < 16; ++row)
                {
                    for (size_t c = 0; c < dim; ++c)
                    {
                        const size_t d = c % half; // the frequency of channel c
                        float expected = 0.0f;
                        if (row < 2) { expected = static_cast<float>(row * 16 + c); }
                        else if (row >= 10 && row < 12) { expected = static_cast<float>((row - 5) * 16 + c); }
                        else if (row < 8)
                        {
                            const size_t i       = (row - 2) / 3;
                            const size_t j       = (row - 2) % 3;
                            const size_t section = interleaved ? (d % 3) : d / 2;
                            const size_t pos     = section == 0 ? 2 : section == 1 ? 2 + i : 2 + j;
                            expected             = static_cast<float>(pos * 16 + c);
                        }
                        require(static_cast<float>(rows.re[row * dim + c]) == expected
                                    && static_cast<float>(rows.im[row * dim + c]) == -expected,
                                full_width ? "Full-width M-RoPE prefix rows" : "Half-width M-RoPE prefix rows");
                    }
                }
            }
        }
        cfg.lm_cfg.rope_cfg.rope_full_width = false;
        RopeTable master;
        for (size_t value = 0; value < 32 * half; ++value)
        {
            master.re.emplace_back(static_cast<float>(value));
            master.im.emplace_back(static_cast<float>(value));
        }
        image[7] = 0;
        require_throws<std::invalid_argument>([&] { make_prefix_mrope(cfg, master, valid, image); },
                                              "A partial image run was accepted");
        const std::vector<int32_t> positions { 0, 0, 1, 1, 2 };
        require(make_prefix_positions(std::vector<uint8_t> { 0, 1, 1, 0, 1 }) == positions,
                "Positions with leading padding");
    }

    void test_prompt()
    {
        InstructionSpec spec;
        spec.template_text = "Task: {task}, State: {state};\nAction: ";
        spec.state_bins    = 256;
        spec.strip         = true;
        spec.replacements  = { { "_", " " }, { "\n", " " } };
        const std::vector<float> state { -1.5f, -1.0f, 0.0f, 0.999f, 1.0f };
        require(build_prompt(spec, "  pick_up\nthe cube ", state)
                    == "Task: pick up the cube, State: -1 0 128 255 255;\nAction: ",
                "pi0.5 prompt and state bins");
        InstructionSpec plain;
        plain.append_newline = true;
        require(build_prompt(plain, "fold", {}) == "fold\n" && build_prompt(plain, "fold\n", {}) == "fold\n",
                "append_newline");

        // GR00T: a default instruction, lower case, letters/digits/space/underscore only.
        InstructionSpec groot;
        groot.default_text = "Pick Up the cube!";
        groot.strip        = true;
        groot.lower        = true;
        groot.keep_alnum   = true;
        require(build_prompt(groot, "", {}) == "pick up the cube", "Default instruction, cleaned");
        require(build_prompt(groot, " Place_it, NOW.\t", {}) == "place_it now", "Lower and keep");
        require_throws<std::invalid_argument>([&] { build_prompt(groot, "caf\xc3\xa9", {}); },
                                              "A non-ASCII instruction was cleaned");
        try
        {
            build_prompt(groot, "caf\xc3\xa9", {});
        }
        catch (const std::invalid_argument& error)
        {
            require(std::string_view(error.what()).find("instruction.clean_text.lower") != std::string_view::npos,
                    "The refusal names the field");
        }
        groot.lower = false;
        require(build_prompt(groot, "Up!", {}) == "Up", "Keep without lower");
        groot.keep_alnum = false;
        require(build_prompt(groot, "caf\xc3\xa9", {}) == "caf\xc3\xa9", "No cleaning keeps any text");
    }

    void test_numerics()
    {
        Normalization quantiles;
        quantiles.mode = NormalizationMode::Quantiles;
        quantiles.low  = { -2.0f, 1.0f };
        quantiles.high = { 2.0f, 1.0f };
        const std::vector<float> state { 0.0f, 1.0f };
        auto normalized = normalize(state, quantiles);
        require(normalized[0] == 0.0f && normalized[1] == -1.0f, "Quantile normalization");
        unnormalize(normalized, quantiles);
        require(std::abs(normalized[0]) < 1e-6f && std::abs(normalized[1] - 1.0f) < 1e-6f, "Quantile round trip");

        // no_range: a dimension without range normalizes to 0 and unnormalizes to low exactly; the others
        // keep the formula. Without the field, a zero spread keeps the epsilon (above: -1 forward).
        Normalization ranged;
        ranged.mode     = NormalizationMode::MinMax;
        ranged.low      = { -2.0f, 0.1f };
        ranged.high     = { 2.0f, 0.1f };
        ranged.no_range = { 0, 1 };
        normalized      = normalize(std::vector<float> { 1.0f, 7.0f }, ranged);
        require(normalized == std::vector<float> { 0.5f, 0.0f }, "no_range normalizes to 0");
        normalized = { 0.5f, 0.9f };
        unnormalize(normalized, ranged);
        require(normalized == std::vector<float> { 1.0f, 0.1f }, "no_range unnormalizes to low exactly");

        std::vector<float> values { 1.0f, 1.00390625f, 1.01171875f };
        std::vector<Eigen::bfloat16> encoded(3);
        encode_bf16(values, encoded, "test");
        std::vector<float> decoded(3);
        decode_bf16(encoded, decoded, "test");
        require(decoded[0] == 1.0f && decoded[1] == 1.0f && decoded[2] == 1.015625f, "BF16 round to nearest even");
        values[1] = std::numeric_limits<float>::max();
        require_throws<NonFiniteActionError>([&] { encode_bf16(values, encoded, "test"); },
                                             "A value rounding to BF16 infinity was accepted");
        values[1] = std::nanf("");
        require_throws<NonFiniteActionError>([&] { encode_bf16(values, encoded, "test"); }, "NaN encoded");
        encoded[0] = std::numeric_limits<Eigen::bfloat16>::infinity();
        require_throws<NonFiniteActionError>([&] { decode_bf16(encoded, decoded, "test"); }, "Inf decoded");

        std::vector<float> x { 1.0f, 2.0f };
        // The products are exact, so a fused multiply-add gives the same values as separate rounding.
        euler_step(x, std::vector<float> { 4.0f, -4.0f }, -0.25f);
        require(x[0] == 0.0f && x[1] == 3.0f, "Euler step with signed dt");
    }

    void test_postprocess()
    {
        ActionConfig config;
        config.action_dim                = 2;
        config.relative_state_index      = { 1, -1 };
        config.clip                      = std::pair { -1.0f, 1.0f };
        config.action_normalization.mode = NormalizationMode::MinMax;
        config.action_normalization.low  = { 0.0f, 0.0f };
        config.action_normalization.high = { 10.0f, 10.0f };
        // Two steps of three lanes; the third lane is padding.
        const std::vector<float> x { 0.0f, 2.0f, 9.0f, -1.0f, 1.0f, 9.0f };
        const std::vector<float> raw_state { 100.0f, 200.0f };
        // Dimension 0 adds state 1; dimension 1 is absolute.
        auto actions = postprocess_actions(x, 2, 3, config, raw_state, false);
        require(actions == std::vector<float> { 205.0f, 10.0f, 200.0f, 10.0f }, "Clip, unnormalize, relative");
        // Per-step statistics: row k unnormalizes step k.
        config.action_normalization.rows = 2;
        config.action_normalization.low  = { 0.0f, 0.0f, 1.0f, 1.0f };
        config.action_normalization.high = { 10.0f, 10.0f, 3.0f, 3.0f };
        actions                          = postprocess_actions(x, 2, 3, config, raw_state, false);
        require(actions == std::vector<float> { 205.0f, 10.0f, 201.0f, 3.0f }, "Per-step statistics");
        // no_range per step row: the masked value is low exactly, before the relative state is added.
        config.action_normalization.low      = { 0.0f, 0.0f, 0.3f, 1.0f };
        config.action_normalization.high     = { 10.0f, 10.0f, 0.3f, 3.0f };
        config.action_normalization.no_range = { 0, 0, 1, 0 };
        actions                              = postprocess_actions(x, 2, 3, config, raw_state, false);
        require(actions == std::vector<float> { 205.0f, 10.0f, 200.0f + 0.3f, 3.0f }, "Per-step no_range");
        config.action_normalization.no_range.clear();
        config.action_normalization.low  = { 0.0f, 0.0f, 1.0f, 1.0f };
        config.action_normalization.high = { 10.0f, 10.0f, 3.0f, 3.0f };
        const auto model                 = postprocess_actions(x, 2, 3, config, raw_state, true);
        require(model == std::vector<float> { 0.0f, 1.0f, -1.0f, 1.0f }, "Model coordinates are clipped only");

        // The state is clipped in both modes: after normalization, and as received in model coordinates.
        config.state_normalization.mode = NormalizationMode::MeanStd;
        config.state_normalization.mean = { 0.0f, 0.0f };
        config.state_normalization.std  = { 1.0f, 1.0f };
        require(make_model_state(std::vector<float> { 3.0f, -0.5f }, true, config)
                    == std::vector<float> { 1.0f, -0.5f },
                "A model-coordinate state is clipped");
        require(make_model_state(std::vector<float> { -7.0f, 0.25f }, false, config)
                    == std::vector<float> { -1.0f, 0.25f },
                "A robot state is normalized, then clipped");
        config.clip.reset();
        require(make_model_state(std::vector<float> { 3.0f, -0.5f }, true, config)
                    == std::vector<float> { 3.0f, -0.5f },
                "Without normalization.clip the state is untouched");
        require(postprocess_actions(x, 2, 3, config, raw_state, true) == std::vector<float> { 0.0f, 2.0f, -1.0f, 1.0f },
                "Without normalization.clip the actions are untouched");

        // actions.stop: on robot units only. The second step's stop lane (1.0 after unnormalization) is above the
        // threshold, so its other lane becomes 0 in robot units; model coordinates keep the model's values.
        ActionConfig stopping;
        stopping.action_dim                = 2;
        stopping.relative_state_index      = { -1, -1 };
        stopping.clip                      = std::pair { -1.0f, 1.0f };
        stopping.action_normalization.mode = NormalizationMode::MinMax;
        stopping.action_normalization.low  = { 0.0f, 0.0f };
        stopping.action_normalization.high = { 4.0f, 1.0f };
        stopping.stop                      = StopRule { 1, 0.7f, { 0 } };
        const std::vector<float> chunk { 0.5f, -0.5f, 0.5f, 1.0f };
        require(postprocess_actions(chunk, 2, 2, stopping, raw_state, false)
                    == std::vector<float> { 3.0f, 0.25f, 0.0f, 1.0f },
                "The stop rule zeroes a stopped robot-unit row");
        require(postprocess_actions(chunk, 2, 2, stopping, raw_state, true) == chunk,
                "The stop rule leaves model coordinates as computed");
    }

    UnitPort port(std::string name, std::vector<uint32_t> shape, std::string bind, BindKind kind, std::string target)
    {
        UnitPort result;
        result.name       = std::move(name);
        result.dtype      = "bfloat16";
        result.shape      = shape;
        result.dram_shape = std::move(shape);
        result.bind       = std::move(bind);
        result.kind       = kind;
        result.target     = std::move(target);
        return result;
    }

    // Packages compiled before head_dim-wide RoPE tables have no lm_cfg.rope_cfg.rope_full_width: the engine
    // keeps half-width tables for them and full-width ones for packages that set it. Every consumer of
    // the table width must agree: the prefix's RoPE rows (test_mrope covers M-RoPE) come from the host
    // table, and the expert's joint (at the row after the valid prefix) and cross (from row 0) RoPE
    // inputs bind the backbone's global_freq_real/imag, whose rows are rope_table_width() wide.
    void test_rope_width_compat()
    {
        constexpr size_t context = 16, head_dim = 16;
        ActionConfig config;
        config.horizon              = 2;
        config.action_lanes         = 4;
        config.integrator.num_steps = 3;
        config.step_tables          = { { "adarms", "npy_files/step_adarms.npy", { 3, 5, 6 } } };
        config.prefix_tokens        = 8;
        config.prefix_rows          = 7;
        for (const bool full_width_package : { false, true })
        {
            auto rope = nlohmann::json::parse(R"({"rope_theta": 10000.0, "rope_local_base_freq": 10000.0})");
            if (full_width_package) { rope["rope_full_width"] = true; }
            VlmConfig cfg;
            cfg.pipeline_cfg.max_num_tokens            = context;
            cfg.lm_cfg.attn_cfg.head_dim               = head_dim;
            cfg.lm_cfg.rope_cfg                        = rope.get<RopeConfig>();
            cfg.lm_cfg.rope_cfg.rope_dimension_count   = head_dim;
            cfg.lm_cfg.rope_cfg.rope_scaling.factor    = 1.0;
            cfg.lm_cfg.rope_cfg.rope_scaling.rope_type = "default";
            const std::string style = full_width_package ? "full-width package" : "package without rope_full_width";
            const size_t width      = rope_table_width(cfg, LayerType::FullAttention);
            require(width == (full_width_package ? head_dim : head_dim / 2), style + ": RoPE table width");
            // The host table the prefix rows are copied from (upload_rope_rows takes the buffer's width).
            const auto& rc   = cfg.lm_cfg.rope_cfg;
            const auto table = calc_freq_real_imag(context, "default", rc.rope_theta, head_dim, head_dim,
                                                   rc.rope_scaling, rc.rope_full_width);
            require(table.re.size() == context * width && table.im.size() == context * width,
                    style + ": the host RoPE table is not as wide as the buffers");
            const auto backbone = [&](const std::string& name) -> std::optional<std::vector<size_t>> {
                if (name == "global_freq_real" || name == "global_freq_imag")
                {
                    return std::vector<size_t> { context, width };
                }
                return std::nullopt;
            };
            for (const bool joint : { true, false })
            {
                for (const size_t compiled : { head_dim / 2, head_dim })
                {
                    Unit step { "expert", "elf_files/expert.elf", UnitPhase::Step, {}, {} };
                    const uint32_t c = static_cast<uint32_t>(compiled);
                    step.inputs      = {
                        port("x", { 1, 2, 4 }, "input:actions", BindKind::Actions, "actions"),
                        port("ada", { 1, 5, 6 }, "table:adarms", BindKind::Table, "adarms"),
                        port("re", { 1, 1, 2, c }, "backbone:global_freq_real", BindKind::Backbone, "global_freq_real"),
                        port("im", { 1, 1, 2, c }, "backbone:global_freq_imag", BindKind::Backbone, "global_freq_imag"),
                        joint ? port("mask", { 1, 2, 10 }, "mask:joint", BindKind::Mask, "joint") :
                                     port("mask", { 1, 2, 8 }, "mask:cross", BindKind::Mask, "cross"),
                    };
                    if (joint)
                    {
                        for (const size_t i : { 2, 3 })
                        {
                            step.inputs[i].begin        = { "prefix_valid" };
                            step.inputs[i].begin_is_row = true;
                        }
                    }
                    step.outputs = { port("v", { 1, 2, 4 }, "buffer:velocity", BindKind::Buffer, "velocity") };
                    const std::string what = style + (joint ? ", joint" : ", cross") + " RoPE inputs compiled "
                                             + std::to_string(compiled) + " wide";
                    if (compiled == width) { validate_units(config, { step }, backbone); }
                    else
                    {
                        require_throws<std::runtime_error>([&] { validate_units(config, { step }, backbone); },
                                                           what + " were accepted");
                    }
                }
            }
        }
    }

    void test_units()
    {
        ActionConfig config;
        config.horizon              = 2;
        config.action_lanes         = 4;
        config.integrator.num_steps = 3;
        config.step_tables          = { { "adarms", "npy_files/step_adarms.npy", { 3, 5, 6 } } };
        // The prefix group (8 keys, 7 rows) is narrower than the context (16 rows of cache and RoPE).
        config.prefix_tokens = 8;
        config.prefix_rows   = 7;
        const auto backbone  = [](const std::string& name) -> std::optional<std::vector<size_t>> {
            if (name == "global_freq_real") { return std::vector<size_t> { 16, 8 }; }
            if (name == "cache_key_l0") { return std::vector<size_t> { 1, 16, 32 }; }
            return std::nullopt;
        };
        Unit step { "expert", "elf_files/expert.elf", UnitPhase::Step, {}, {} };
        step.inputs                        = { port("x", { 1, 2, 4 }, "input:actions", BindKind::Actions, "actions"),
                                               port("ada", { 1, 5, 6 }, "table:adarms", BindKind::Table, "adarms"),
                                               port("rope", { 1, 1, 2, 8 }, "backbone:global_freq_real", BindKind::Backbone,
                                                    "global_freq_real"),
                                               port("mask", { 1, 2, 10 }, "mask:joint", BindKind::Mask, "joint"),
                                               port("k", { 1, 1, 8, 32 }, "backbone:cache_key_l0", BindKind::Backbone, "cache_key_l0") };
        step.inputs[2].begin               = { "prefix_valid" };
        step.inputs[2].begin_is_row        = true;
        step.inputs[4].dram_shape          = { 1, 1, 16, 32 };
        step.inputs[4].explicit_dram_shape = true;
        step.outputs = { port("v", { 1, 2, 4 }, "buffer:velocity", BindKind::Buffer, "velocity") };
        validate_units(config, { step }, backbone);

        // One begin value offsets the row dimension of the bound buffer.
        auto offsets = resolve_begin(step.inputs[2], 2, "rope");
        require(offsets.begin == std::vector<uint32_t> { 0, 0 } && offsets.prefix_valid_dim == 0u, "Row begin");
        offsets = resolve_begin(step.inputs[2], 3, "rope");
        require(offsets.prefix_valid_dim == 1u, "Row begin of a strided buffer");

        auto broken                 = step;
        broken.inputs[4].dram_shape = { 1, 1, 8, 32 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A cache bound with another DRAM shape was accepted");
        broken                 = step;
        broken.inputs[1].shape = broken.inputs[1].dram_shape = { 1, 5, 5 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A step table row of the wrong size was accepted");
        broken = step;
        broken.inputs.push_back(port("h", { 4 }, "buffer:hidden", BindKind::Buffer, "hidden"));
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A buffer read before it is written was accepted");
        broken                        = step;
        broken.outputs.front().target = "out";
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A step without a velocity was accepted");
        broken                 = step;
        broken.inputs[3].shape = broken.inputs[3].dram_shape = { 1, 3, 10 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A mask with other query rows was accepted");
        broken                 = step;
        broken.inputs[3].shape = broken.inputs[3].dram_shape = { 1, 2, 18 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A joint mask over the context instead of the group was accepted");
        broken = step;
        broken.inputs.push_back(port("cross", { 1, 2, 8 }, "mask:cross", BindKind::Mask, "cross"));
        validate_units(config, { broken }, backbone);
        broken.inputs.back().shape = broken.inputs.back().dram_shape = { 1, 2, 16 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "A cross mask over the context was accepted");
        auto long_prefix        = config;
        long_prefix.prefix_rows = 15;
        require_throws<std::runtime_error>([&] { validate_units(long_prefix, { step }, backbone); },
                                           "Action RoPE rows past the context table were accepted");
        long_prefix.prefix_rows = 14;
        validate_units(long_prefix, { step }, backbone);
        broken                 = step;
        broken.inputs[4].shape = { 1, 1, 17, 32 };
        require_throws<std::runtime_error>([&] { validate_units(config, { broken }, backbone); },
                                           "Cache rows past the context were accepted");
        // A port's MLA size: dram_shape rows padded to 16 bytes (the ELF's port descriptors hold the same).
        require(mla_port_bytes(step.outputs[0]) == 32 && mla_port_bytes(step.inputs[4]) == 16 * 64, "MLA port sizes");

        // A state segment needs a request unit writing its prefix row.
        auto with_state           = config;
        with_state.segments       = { { PrefixSegment::Kind::Language, 0, "", 3, 0, false },
                                      { PrefixSegment::Kind::State, 0, "observation.state", 1, 1, false } };
        const auto prefix_buffers = [&](const std::string& name) -> std::optional<std::vector<size_t>> {
            if (name == "input_embeds") { return std::vector<size_t> { 8, 6 }; }
            return backbone(name);
        };
        Unit encoder { "state_encoder", "elf_files/state_encoder.elf", UnitPhase::Request, {}, {} };
        encoder.inputs  = { port("state", { 1, 4 }, "input:state", BindKind::State, "state") };
        encoder.outputs = { port("row", { 1, 6 }, "backbone:input_embeds", BindKind::Backbone, "input_embeds") };
        encoder.outputs.front().begin        = { "2" };
        encoder.outputs.front().begin_is_row = true;
        encoder.writes_prefix                = true;
        require_throws<std::runtime_error>([&] { validate_units(with_state, { encoder, step }, prefix_buffers); },
                                           "A state row written at the wrong row was accepted");
        encoder.outputs.front().begin = { "3" };
        validate_units(with_state, { encoder, step }, prefix_buffers);
        // Only backbone:input_embeds may be written by a unit (that bind, not a part name, puts a unit
        // before the prefix).
        auto writer = encoder;
        writer.outputs.front() =
            port("k", { 1, 1, 8, 32 }, "backbone:cache_key_l0", BindKind::Backbone, "cache_key_l0");
        writer.outputs.front().dram_shape          = { 1, 1, 16, 32 };
        writer.outputs.front().explicit_dram_shape = true;
        require_throws<std::runtime_error>(
            [&] { validate_units(with_state, { encoder, writer, step }, prefix_buffers); },
            "A unit writing a backbone cache was accepted");
        require_throws<std::runtime_error>([&] { validate_units(with_state, { step }, prefix_buffers); },
                                           "A state segment without a writer was accepted");

        // As in training (Hugging Face truncation): the BOS stays, content is cut on the truncation side.
        InstructionSpec spec;
        spec.max_tokens = 4;
        spec.add_bos    = true;
        const std::vector<uint32_t> prompt { 2, 11, 12, 13, 14, 15 }; // BOS 2, content 11..15.
        auto ids = prompt;
        require(fit_instruction_tokens(ids, spec) && ids == std::vector<uint32_t> { 2, 11, 12, 13 },
                "Right truncation keeps the BOS and the first content tokens");
        spec.truncation = InstructionSpec::Truncation::Left;
        ids             = prompt;
        require(fit_instruction_tokens(ids, spec) && ids == std::vector<uint32_t> { 2, 13, 14, 15 },
                "Left truncation keeps the BOS and the last content tokens");
        spec.add_bos = false;
        ids          = prompt;
        require(fit_instruction_tokens(ids, spec) && ids == std::vector<uint32_t> { 12, 13, 14, 15 },
                "Left truncation without a BOS keeps the last tokens");
        spec.truncation = InstructionSpec::Truncation::None;
        ids             = { 2, 11, 12, 13 };
        require(!fit_instruction_tokens(ids, spec) && ids.size() == 4, "A prompt of max_tokens fits");
        ids = prompt;
        try
        {
            fit_instruction_tokens(ids, spec);
            throw std::runtime_error("truncation none cut a long prompt");
        }
        catch (const std::invalid_argument& error)
        {
            const std::string_view what = error.what();
            require(what.find("6 tokens") != std::string_view::npos && what.find("at most 4") != std::string_view::npos
                        && ids == prompt,
                    "truncation none refuses, naming the token count and the compiled maximum");
        }

        check_tokenizer_vocabulary(257152, 257152);
        check_tokenizer_vocabulary(151665, 151936);
        require_throws<std::runtime_error>([] { check_tokenizer_vocabulary(5, 257152); },
                                           "A 5-token tokenizer was accepted");
        require_throws<std::runtime_error>([] { check_tokenizer_vocabulary(257153, 257152); },
                                           "Token IDs beyond the embedding table were accepted");
    }

    void write_json(const std::filesystem::path& path, const nlohmann::ordered_json& json)
    {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream(path) << json.dump(2);
    }

    // A prefix whose language model has linear-attention layers, or whose units read rows counted from the
    // end of the valid rows or the RoPE position after them.
    void test_memory_slot()
    {
        // A right-aligned embeds segment: [slot 6 rows][system 2][image 2 x 3][language 4][padding]. Its valid rows
        // are its last ones, so the valid rows are contiguous and number like the compacted sequence.
        VlmConfig cfg;
        cfg.pipeline_cfg.max_num_tokens = 32;
        cfg.vm_cfg.emplace();
        cfg.vm_cfg->num_spatial_patches = { 4, 6 };
        cfg.vm_cfg->spatial_merge_size  = 2;
        cfg.mm_cfg.emplace();
        cfg.mm_cfg->mm_tokens_per_image                = 6;
        cfg.lm_cfg.attn_cfg.head_dim                   = 12;
        cfg.lm_cfg.rope_cfg.rope_dimension_count       = 12;
        cfg.lm_cfg.rope_cfg.rope_scaling.mrope_section = std::vector<size_t> { 2, 2, 2 };
        constexpr size_t dim                           = 6; // a half-width table: rope_full_width unset
        RopeTable master;
        for (size_t pos = 0; pos < 32; ++pos)
        {
            for (size_t d = 0; d < dim; ++d)
            {
                master.re.emplace_back(static_cast<float>(pos * 8 + d));
                master.im.emplace_back(-static_cast<float>(pos * 8 + d));
            }
        }
        const std::vector<PrefixSegment> slotted { { PrefixSegment::Kind::Embeds, 0, "memory_encoder", 6, 0, false },
                                                   { PrefixSegment::Kind::Constant, 0, "", 2, 0, false, { 1, 2 } },
                                                   { PrefixSegment::Kind::Image, 0, "front", 6, 0, false },
                                                   { PrefixSegment::Kind::Language, 0, "", 4, 0, false } };
        const std::vector<uint8_t> present { 1 };
        for (const uint32_t block : { 0u, 2u, 4u, 6u })
        {
            const std::vector<uint32_t> counts { block };
            const auto layout = make_prefix_layout(slotted, 24, present, 3, counts);
            require(embeds_written(layout, 0) == (block > 0) && layout.valid_rows == block + 2 + 6 + 3,
                    fmt::format("block of {} rows", block));
            // Leading padding, then one contiguous run.
            for (size_t row = 0; row < layout.valid.size(); ++row)
            {
                const bool expected = row >= 6 - block && row < 6 + 2 + 6 + 3;
                require((layout.valid[row] != 0) == expected, fmt::format("block {} row {} validity", block, row));
            }
            // The same rows without padding: the block as leading text rows.
            std::vector<PrefixSegment> compacted(slotted.begin() + 1, slotted.end());
            if (block > 0)
            {
                compacted.insert(compacted.begin(), { PrefixSegment::Kind::Constant, 0, "", block, 0, false,
                                                      std::vector<uint32_t>(block, 0) });
            }
            const auto shorter = make_prefix_layout(compacted, 24, present, 3);
            const auto rows    = make_prefix_mrope(cfg, master, layout.valid, layout.image);
            const auto want    = make_prefix_mrope(cfg, master, shorter.valid, shorter.image);
            const size_t lead  = 6 - block;
            for (size_t row = 0; row < shorter.valid_rows; ++row)
            {
                for (size_t d = 0; d < dim; ++d)
                {
                    require(static_cast<float>(rows.re[(lead + row) * dim + d])
                                == static_cast<float>(want.re[row * dim + d]),
                            fmt::format("block {}: position of valid row {}", block, row));
                }
            }
        }
        require(!embeds_written(make_prefix_layout(slotted, 24, present, 3), 0), "no count: no block");
        require_throws<std::invalid_argument>(
            [&] { make_prefix_layout(slotted, 24, present, 3, std::vector<uint32_t> { 7 }); },
            "A block larger than its segment was accepted");
        require_throws<std::invalid_argument>(
            [&] { make_prefix_layout(slotted, 24, present, 3, std::vector<uint32_t> { 1, 1 }); },
            "Counts for missing embeds segments were accepted");

        // Load checks: the embeds segment first, no always-masked segment.
        ActionConfig config;
        config.segments = slotted;
        config.cameras.resize(1);
        config.cameras[0].key = "front";
        check_language_last(config);
        std::swap(config.segments[0], config.segments[1]);
        require_throws<std::runtime_error>([&] { check_language_last(config); },
                                           "An embeds segment after another segment was accepted");
        config.segments                  = slotted;
        config.segments[1].always_masked = true;
        require_throws<std::runtime_error>([&] { check_language_last(config); },
                                           "An always-masked segment in a contiguous prefix was accepted");

        // Units: the embeds segment needs its writer; input:<name> needs a host component filling it.
        config.segments             = slotted;
        config.horizon              = 2;
        config.action_lanes         = 4;
        config.integrator.num_steps = 1;
        config.prefix_tokens        = 24;
        config.prefix_rows          = 18;
        const auto backbone         = [](const std::string& name) -> std::optional<std::vector<size_t>> {
            if (name == "input_embeds") { return std::vector<size_t> { 24, 8 }; }
            return std::nullopt;
        };
        Unit step { "expert", "elf_files/expert.elf", UnitPhase::Step, {}, {} };
        step.inputs  = { port("x", { 1, 2, 4 }, "input:actions", BindKind::Actions, "actions") };
        step.outputs = { port("v", { 1, 2, 4 }, "buffer:velocity", BindKind::Buffer, "velocity") };
        Unit writer { "memory_encoder", "elf_files/memory_encoder.elf", UnitPhase::Request, {}, {} };
        writer.inputs  = { port("gate", { 1, 1, 6, 1 }, "input:memory_gate", BindKind::Input, "memory_gate") };
        writer.outputs = { port("rows", { 1, 1, 6, 8 }, "backbone:input_embeds", BindKind::Backbone, "input_embeds") };
        writer.outputs[0].begin        = { "0" };
        writer.outputs[0].begin_is_row = true;
        writer.writes_prefix           = true;
        const std::vector<std::string_view> fed { "memory_gate" };
        validate_units(config, { writer, step }, backbone, fed);
        require_throws<std::runtime_error>([&] { validate_units(config, { writer, step }, backbone); },
                                           "An input nothing fills was accepted");
        require_throws<std::runtime_error>([&] { validate_units(config, { step }, backbone, fed); },
                                           "An embeds segment without its writer was accepted");
    }

    void test_mixed_prefix()
    {
        // Moving begin entries: the number of valid rows, n rows before their end, the next position.
        UnitPort hidden =
            port("hidden", { 1, 1, 1, 16 }, "backbone:prefix_hidden", BindKind::Backbone, "prefix_hidden");
        hidden.begin = { "prefix_valid-2", "0" };
        auto offsets = resolve_begin(hidden, 2, "hidden");
        require(offsets.prefix_valid_dim == 0u && offsets.origin == PrefixOrigin::End && offsets.before_end == 2,
                "prefix_valid-<n> begin");
        hidden.begin        = { "prefix_next_position" };
        hidden.begin_is_row = true;
        offsets             = resolve_begin(hidden, 2, "rope");
        require(offsets.prefix_valid_dim == 0u && offsets.origin == PrefixOrigin::NextPosition,
                "prefix_next_position begin");
        hidden.begin_is_row = false;
        for (const auto* bad : { "prefix_valid-", "prefix_valid-0", "prefix_valid-x", "prefix_valid-2x" })
        {
            hidden.begin = { bad, "0" };
            require_throws<std::runtime_error>([&] { resolve_begin(hidden, 2, "hidden"); },
                                               fmt::format("begin {} was accepted", bad));
        }
        hidden.begin = { "prefix_valid-1", "prefix_valid" };
        require_throws<std::runtime_error>([&] { resolve_begin(hidden, 2, "hidden"); },
                                           "Two moving begin entries were accepted");

        // Bounds: n rows before the end of a full prefix must lie inside the buffer and the prefix.
        ActionConfig config;
        config.horizon              = 2;
        config.action_lanes         = 4;
        config.integrator.num_steps = 1;
        config.prefix_tokens        = 8;
        config.prefix_rows          = 7;
        const auto backbone         = [](const std::string& name) -> std::optional<std::vector<size_t>> {
            if (name == "prefix_hidden") { return std::vector<size_t> { 8, 16 }; }
            return std::nullopt;
        };
        Unit prior { "prior", "elf_files/prior.elf", UnitPhase::Request, {}, {} };
        prior.inputs          = { port("hidden", { 1, 1, 1, 16 }, "backbone:prefix_hidden", BindKind::Backbone,
                                       "prefix_hidden") };
        prior.inputs[0].begin = { "prefix_valid-2", "0" };
        prior.outputs         = { port("logits", { 1, 4 }, "buffer:source_logits", BindKind::Buffer, "source_logits") };
        Unit step { "expert", "elf_files/expert.elf", UnitPhase::Step, {}, {} };
        step.inputs  = { port("x", { 1, 2, 4 }, "input:actions", BindKind::Actions, "actions") };
        step.outputs = { port("v", { 1, 2, 4 }, "buffer:velocity", BindKind::Buffer, "velocity") };
        validate_units(config, { prior, step }, backbone);
        prior.inputs[0].begin = { "prefix_valid-8", "0" };
        require_throws<std::runtime_error>([&] { validate_units(config, { prior, step }, backbone); },
                                           "A row before the start of the prefix was accepted");

        // The end of the valid rows and the linear layers' flags.
        PrefixLayout layout;
        layout.valid = { 0, 0, 1, 1, 0, 1, 1, 0 };
        require(find_valid_end(layout) == 7, "End of the valid rows after masked rows");
        const auto flags = make_valid_flags(layout, 10);
        const std::vector<float> expected { 0, 0, 1, 1, 0, 1, 1, 0, 0, 0 };
        for (size_t row = 0; row < expected.size(); ++row)
        {
            require(static_cast<float>(flags[row]) == expected[row], fmt::format("Valid flag of row {}", row));
        }
        layout.valid.assign(8, 0);
        require(find_valid_end(layout) == 0, "End of a prefix without valid rows");

        // The language segment last, and no optional camera.
        config.segments = { { PrefixSegment::Kind::Constant, 0, "", 2, 0, false },
                            { PrefixSegment::Kind::Image, 0, "front", 3, 0, false },
                            { PrefixSegment::Kind::Language, 0, "", 2, 0, false } };
        config.cameras.resize(1);
        config.cameras[0].key = "front";
        check_language_last(config);
        config.cameras[0].optional = true;
        require_throws<std::runtime_error>([&] { check_language_last(config); }, "An optional camera was accepted");
        config.cameras[0].optional = false;
        std::swap(config.segments[1], config.segments[2]);
        require_throws<std::runtime_error>([&] { check_language_last(config); },
                                           "A language segment before the image was accepted");

        // The M-RoPE position after the prefix of test_mrope: text 0 1, a 2 x 3 image, text 5 6 -> 7.
        VlmConfig cfg;
        cfg.vm_cfg.emplace();
        cfg.vm_cfg->num_spatial_patches = { 4, 6 };
        cfg.vm_cfg->spatial_merge_size  = 2;
        cfg.mm_cfg.emplace();
        cfg.mm_cfg->mm_tokens_per_image = 6;
        std::vector<uint8_t> valid(16, 0);
        std::vector<uint8_t> image(16, 0);
        for (const int row : { 0, 1, 2, 3, 4, 5, 6, 7, 10, 11 }) { valid[row] = 1; }
        for (int row = 2; row < 8; ++row) { image[row] = 1; }
        require(make_prefix_mrope_next_position(cfg, valid, image) == 7, "M-RoPE next position");
        require(make_prefix_mrope_next_position(cfg, valid, {}) == 10, "Next position without images");
        valid[7] = 0;
        require_throws<std::invalid_argument>([&] { make_prefix_mrope_next_position(cfg, valid, image); },
                                              "A partial image was accepted");
    }


    // flow_start against the compile side's worked cases (FP64 values of every step), and the stop rule.
    int check_flow_source(const std::filesystem::path& cases_file)
    {
        try
        {
            const auto document = nlohmann::json::parse(std::ifstream(cases_file));
            size_t cases        = 0;
            for (const auto& item : document.at("cases"))
            {
                const auto name    = item.at("name").get<std::string>();
                const auto horizon = item.at("horizon").get<uint32_t>();
                const auto& tables = item.at("tables");
                const auto flat    = [](const nlohmann::json& json) {
                    std::vector<float> values;
                    std::function<void(const nlohmann::json&)> walk = [&](const nlohmann::json& node) {
                        if (node.is_array())
                        {
                            for (const auto& child : node) { walk(child); }
                        }
                        else { values.push_back(node.get<float>()); }
                    };
                    walk(json);
                    return values;
                };
                FlowSource source;
                source.type                  = FlowSource::Type::TemplateMixture;
                source.logit_shift           = flat(tables.at("logit_shift"));
                source.components            = static_cast<uint32_t>(source.logit_shift.size());
                source.lanes                 = 3;
                source.noise_scale           = item.at("noise_scale").get<float>();
                source.max_normalized_length = item.at("max_normalized_length").get<float>();
                source.max_abs_yaw           = item.at("max_abs_yaw").get<float>();
                source.length_scale          = flat(tables.at("length_scale")).front();
                source.action_min            = flat(tables.at("action_min"));
                source.action_max            = flat(tables.at("action_max"));
                source.template_distance     = flat(tables.at("template_distance"));
                source.template_yaw          = flat(tables.at("template_yaw"));
                source.template_z            = flat(tables.at("template_z"));
                source.noise_cholesky        = flat(tables.at("noise_cholesky"));
                const auto lanes             = static_cast<uint32_t>(item.at("eps").at(0).size());
                auto x                       = flat(item.at("eps"));
                const auto eps               = x;
                const auto expected          = flat(item.at("expected").at("x0"));
                const auto m =
                    flow_start(source, flat(item.at("logits")), flat(item.at("coefficients")), x, horizon, lanes);
                require(m == item.at("expected").at("m").get<uint32_t>(), fmt::format("{}: template {}", name, m));
                require(x.size() == expected.size(), fmt::format("{}: x0 size", name));
                for (size_t i = 0; i < x.size(); ++i)
                {
                    const bool draw = i % lanes >= 3;
                    require(draw ? x[i] == eps[i] : std::abs(x[i] - expected[i]) <= 1e-5f,
                            fmt::format("{}: x0[{}] = {} against {}", name, i, x[i], expected[i]));
                }
                ++cases;
            }
            require(cases >= 3, "Fewer than three worked cases");

            // NumPy's float32 summation order: eight running sums from eight values on.
            std::vector<float> values(12);
            for (size_t i = 0; i < values.size(); ++i) { values[i] = 1.0f / static_cast<float>(3 + i * 7); }
            std::array<float, 8> r {};
            std::copy_n(values.begin(), 8, r.begin());
            float pairwise = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            for (size_t i = 8; i < 12; ++i) { pairwise += values[i]; }
            require(numpy_sum(values) == pairwise, "NumPy summation order");
            require(numpy_sum(std::span(values).first(3)) == (values[0] + values[1]) + values[2], "Short NumPy sum");

            // Stop rule: strictly greater than the threshold; the stop value is kept.
            std::vector<float> actions { 1, 2, 3, 0.71f, 1, 2, 3, 0.7f, 1, 2, 3, 0.2f };
            apply_stop_rule(actions, 3, 4, StopRule { 3, 0.7f, { 0, 1, 2 } });
            require(actions == std::vector<float> { 0, 0, 0, 0.71f, 1, 2, 3, 0.7f, 1, 2, 3, 0.2f }, "Stop rule");

            FlowSource source;
            source.components = 2;
            source.lanes      = 3;
            std::vector<float> x(8);
            require_throws<std::invalid_argument>(
                [&] { flow_start(source, std::vector<float>(3), std::vector<float>(4), x, 2, 4); },
                "Logits of the wrong size were accepted");
            std::cout << "FLOW_SOURCE cases=" << cases << " result=PASS\n";
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << "FLOW_SOURCE result=FAIL: " << error.what() << '\n';
            return 1;
        }
    }


    void test_config(const std::filesystem::path& root)
    {
        nlohmann::ordered_json vla {
            { "family", "pi05" },
            { "versions", { { "llima", "0.7.0" }, { "platform", "3.0.1" } } },
            { "prefix",
              { { "tokens", 8 },
                { "rows", 6 },
                { "segments",
                  { { { "kind", "image" }, { "key", "base" }, { "rows", 2 } },
                    { { "kind", "language" }, { "rows", 4 } } } } } },
            { "head", { { "horizon", 2 }, { "action_dim", 3 }, { "action_lanes", 4 } } },
            { "integrator", { { "method", "euler" }, { "num_steps", 3 }, { "t_start", 1.0 }, { "dt", -1.0 / 3 } } },
            { "step_tables", { { "adarms", { { "file", "npy_files/step_adarms.npy" }, { "shape", { 3, 8 } } } } } },
        };
        nlohmann::ordered_json contract {
            { "cameras", { { { "key", "base" }, { "height", 480 }, { "width", 640 }, { "padding", "left_top" } } } },
            { "state", { { "key", "observation.state" }, { "size", 2 } } },
            { "actions", { { "key", "action" }, { "size", 3 }, { "relative_state_index", { 0, -1, 2 } } } },
            { "instruction",
              { { "max_tokens", 4 },
                { "add_bos", true },
                { "template", "{task}" },
                { "clean_text",
                  { { "strip", true },
                    { "replace",
                      nlohmann::ordered_json::array({ nlohmann::ordered_json::array({ "_", " " }) }) } } } } },
            { "normalization",
              { { "state", { { "mode", "mean_std" }, { "eps", 1e-6 }, { "mean", { 0, 0 } }, { "std", { 1, 1 } } } },
                { "clip", { -1, 1 } } } },
        };
        write_json(root / "devkit/vla_config.json", vla);
        write_json(root / "devkit/policy_contract.json", contract);
        DiskFileProvider files(root);
        // Relative actions need a state value per action dimension.
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "Relative actions without state");
        contract["state"]["size"]                  = 3;
        contract["normalization"]["state"]["mean"] = { 0, 0, 0 };
        contract["normalization"]["state"]["std"]  = { 1, 1, 1 };
        write_json(root / "devkit/policy_contract.json", contract);
        const auto config = load_action_config(files);
        require(config.cameras.front().pad_left_top
                    && config.cameras.front().resize == CameraSpec::Resize::ResizeWithPad && config.clip
                    && config.action_dim == 3 && config.state_dim == 3 && config.action_lanes == 4
                    && config.prefix_tokens == 8 && config.prefix_rows == 6 && config.segments.front().slot == 0
                    && config.instruction.strip && config.instruction.replacements.size() == 1
                    && config.state_normalization.mode == NormalizationMode::MeanStd
                    && config.state_normalization.epsilon == 1e-6f,
                "Contract fields");
        require_throws<std::runtime_error>([&] { check_versions(config, "0.8.0", "3.0.1"); },
                                           "Another LLiMa release was accepted");
        check_versions(config, "0.7.2", "3.0.1");
        auto unversioned             = config;
        unversioned.platform_version = "";
        require_throws<std::runtime_error>([&] { check_versions(unversioned, "0.7.0", "3.0.1"); },
                                           "A package without its platform release was accepted");

        require(config.relative_state_index == std::vector<int32_t> { 0, -1, 2 }, "Relative state indices");
        contract["actions"]["relative_state_index"] = { 0, -1, 3 };
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "A state index out of range was accepted");
        contract["actions"].erase("relative_state_index");
        contract["actions"]["relative"] = { true, false, false };
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "Relative flags without state indices were accepted");
        contract["actions"]["relative"] = { false, false, false };
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).relative_state_index.empty(), "All-absolute flags");
        contract["actions"].erase("relative");

        // Action statistics: [dim], or one [dim] row per returned step (nested).
        using JsonArray                     = nlohmann::ordered_json;
        contract["normalization"]["action"] = {
            { "mode", "quantiles" },
            { "q01", JsonArray::array({ JsonArray::array({ 0, 0, 0 }), JsonArray::array({ 1, 1, 1 }) }) },
            { "q99", JsonArray::array({ JsonArray::array({ 1, 1, 1 }), JsonArray::array({ 2, 2, 2 }) }) }
        };
        write_json(root / "devkit/policy_contract.json", contract);
        {
            const auto stats = load_action_config(files).action_normalization;
            require(stats.rows == 2 && stats.low == std::vector<float> { 0, 0, 0, 1, 1, 1 },
                    "Per-step action statistics");
        }
        contract["normalization"]["action"]["q01"].push_back(JsonArray::array({ 2, 2, 2 }));
        contract["normalization"]["action"]["q99"].push_back(JsonArray::array({ 3, 3, 3 }));
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "Statistics rows other than the returned horizon were accepted");
        contract["normalization"]["action"]["q01"] = JsonArray::array({ JsonArray::array({ 0, 0 }) });
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "A short statistics row was accepted");
        for (auto malformed : { JsonArray::array({ JsonArray::array({ 0, 0, 0 }), 1 }),
                                JsonArray::array({ JsonArray::array({ 0, "x", 0 }) }), JsonArray::array({ "q" }) })
        {
            contract["normalization"]["action"]["q01"] = malformed;
            write_json(root / "devkit/policy_contract.json", contract);
            try
            {
                load_action_config(files);
                throw std::logic_error("Malformed statistics were accepted");
            }
            catch (const std::runtime_error& error)
            {
                require(std::string_view(error.what()).find("normalization.action.q01") != std::string_view::npos,
                        "Malformed statistics name the field");
            }
        }
        contract["normalization"]["action"] = { { "mode", "quantiles" },
                                                { "q01", { 0, 0, 0 } },
                                                { "q99", { 1, 1, 1 } } };
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).action_normalization.rows == 1, "One row of action statistics");
        require(load_action_config(files).action_normalization.no_range.empty(), "No no_range field, no mask");
        // LeRobot QUANTILE10: mode "quantiles" with q10/q90 when the contract has no q01.
        contract["normalization"]["action"] = { { "mode", "quantiles" },
                                                { "q10", { 0, 1, 2 } },
                                                { "q90", { 3, 4, 5 } } };
        write_json(root / "devkit/policy_contract.json", contract);
        {
            const auto stats = load_action_config(files).action_normalization;
            require(stats.mode == NormalizationMode::Quantiles && stats.low == std::vector<float> { 0, 1, 2 }
                        && stats.high == std::vector<float> { 3, 4, 5 },
                    "q10/q90 quantile statistics");
        }
        contract["normalization"]["action"]["q01"] = { 0, 0, 0 };
        contract["normalization"]["action"]["q99"] = { 1, 1, 1 };
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).action_normalization.high == std::vector<float> { 1, 1, 1 },
                "q01/q99 come first");
        contract["normalization"]["action"] = { { "mode", "quantiles" },
                                                { "min", { 0, 0, 0 } },
                                                { "max", { 1, 1, 1 } } };
        write_json(root / "devkit/policy_contract.json", contract);
        try
        {
            load_action_config(files);
            throw std::logic_error("Quantiles without q01/q99 or q10/q90 were accepted");
        }
        catch (const std::runtime_error& error)
        {
            require(std::string_view(error.what()).find("needs q01 and q99, or q10 and q90") != std::string_view::npos,
                    "Quantiles without statistics name both pairs");
        }

        // no_range: booleans of the bounds' shape; an unmasked dimension needs a range.
        contract["normalization"]["action"] = { { "mode", "min_max" },
                                                { "min", { 0, 2, 0 } },
                                                { "max", { 1, 2, 1 } },
                                                { "no_range", { false, true, false } } };
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).action_normalization.no_range == std::vector<uint8_t> { 0, 1, 0 },
                "no_range [dim]");
        const auto refused = [&](const char* what, const char* field) {
            write_json(root / "devkit/policy_contract.json", contract);
            try
            {
                load_action_config(files);
                throw std::logic_error(what);
            }
            catch (const std::runtime_error& error)
            {
                require(std::string_view(error.what()).find(field) != std::string_view::npos, what);
            }
        };
        contract["normalization"]["action"]["no_range"] = { false, false, false };
        refused("An unmasked dimension without range was accepted", "dimension 1");
        contract["normalization"]["action"]["no_range"] = { false, true };
        refused("A short no_range was accepted", "normalization.action.no_range");
        contract["normalization"]["action"]["no_range"] = { 0, 1, 0 };
        refused("A no_range of numbers was accepted", "normalization.action.no_range");
        contract["normalization"]["action"]["no_range"] =
            JsonArray::array({ JsonArray::array({ false, true, false }), JsonArray::array({ false, true, false }) });
        refused("Rows of no_range for one row of bounds were accepted", "normalization.action.no_range");
        contract["normalization"]["action"]["min"] =
            JsonArray::array({ JsonArray::array({ 0, 2, 0 }), JsonArray::array({ 0, 0, 5 }) });
        contract["normalization"]["action"]["max"] =
            JsonArray::array({ JsonArray::array({ 1, 2, 1 }), JsonArray::array({ 1, 1, 5 }) });
        contract["normalization"]["action"]["no_range"] =
            JsonArray::array({ JsonArray::array({ false, true, false }), JsonArray::array({ false, false, true }) });
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).action_normalization.no_range == std::vector<uint8_t> { 0, 1, 0, 0, 0, 1 },
                "no_range [rows][dim]");
        contract["normalization"]["action"]["no_range"] = { false, true, false };
        refused("Flat no_range for rows of bounds was accepted", "normalization.action.no_range");
        contract["normalization"]["action"]["no_range"] =
            JsonArray::array({ JsonArray::array({ false, true, false }), JsonArray::array({ false, false, false }) });
        refused("An unmasked dimension of a row without range was accepted", "dimension 2 of row 1");
        contract["normalization"]["state"]["no_range"] = { false, false, false };
        contract["normalization"].erase("action");
        refused("no_range with mean_std was accepted", "normalization.state.no_range");
        contract["normalization"]["state"].erase("no_range");
        write_json(root / "devkit/policy_contract.json", contract);
        contract["normalization"].erase("action");
        write_json(root / "devkit/policy_contract.json", contract);

        contract["instruction"]["truncation"] = "none";
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).instruction.truncation == InstructionSpec::Truncation::None,
                "instruction.truncation none");
        contract["instruction"]["truncation"] = "middle";
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "An unknown truncation was accepted");
        contract["instruction"].erase("truncation");
        write_json(root / "devkit/policy_contract.json", contract);

        // actions.stop: lane, threshold and zero lanes; the stop lane and lanes past the action are refused.
        {
            auto stopped               = contract;
            stopped["actions"]["stop"] = { { "lane", 2 }, { "threshold", 0.7 }, { "zero_lanes", { 0, 1 } } };
            write_json(root / "devkit/policy_contract.json", stopped);
            const auto rule = load_action_config(files).stop;
            require(rule && rule->lane == 2 && rule->threshold == 0.7f
                        && rule->zero_lanes == std::vector<uint32_t> { 0, 1 },
                    "actions.stop fields");
            const auto refused = [&](nlohmann::ordered_json stop, const char* message) {
                auto broken               = contract;
                broken["actions"]["stop"] = std::move(stop);
                write_json(root / "devkit/policy_contract.json", broken);
                require_throws<std::runtime_error>([&] { load_action_config(files); }, message);
            };
            refused({ { "lane", 3 }, { "threshold", 0.7 }, { "zero_lanes", { 0 } } }, "A stop lane past the actions");
            refused({ { "lane", 2 }, { "threshold", 0.7 }, { "zero_lanes", { 2 } } }, "The stop lane as a zero lane");
            refused({ { "lane", 2 }, { "threshold", 0.7 }, { "zero_lanes", { 3 } } }, "A zero lane past the actions");
            refused({ { "lane", 2 }, { "zero_lanes", { 0 } } }, "A stop rule without a threshold");
            write_json(root / "devkit/policy_contract.json", contract);
            require(!load_action_config(files).stop, "No actions.stop, no stop rule");
        }

        // memory.mode: the causal rule loads; a block without a mode or with another mode is refused, naming the
        // file and the field.
        {
            auto remembering      = contract;
            remembering["memory"] = { { "mode", "causal" },  { "window", 240 },        { "tau_action", 0.25 },
                                      { "max_segment", 40 }, { "min_gap", 4 },         { "live_tail", true },
                                      { "max_events", 12 },  { "tokens_per_event", 6 } };
            write_json(root / "devkit/policy_contract.json", remembering);
            require(load_action_config(files).memory.has_value(), "A causal memory block");
            const auto refused = [&](const nlohmann::ordered_json& memory, const std::string& expected) {
                auto broken      = contract;
                broken["memory"] = memory;
                write_json(root / "devkit/policy_contract.json", broken);
                try
                {
                    (void) load_action_config(files);
                }
                catch (const std::runtime_error& error)
                {
                    const std::string what = error.what();
                    require(what.find("devkit/policy_contract.json") != std::string::npos
                                && what.find("memory.mode") != std::string::npos
                                && what.find(expected) != std::string::npos,
                            "The refusal names the file and the field: " + what);
                    return;
                }
                require(false, "A memory block was accepted with " + expected);
            };
            auto without_mode = remembering["memory"];
            without_mode.erase("mode");
            refused(without_mode, "has no mode");
            auto other_mode    = remembering["memory"];
            other_mode["mode"] = "nms";
            refused(other_mode, "\"nms\": only the causal rule is supported");
            other_mode["mode"] = 1;
            refused(other_mode, "has no mode");
            write_json(root / "devkit/policy_contract.json", contract);
        }

        // head.suffix_state_lanes: the suffix gains a state row, so joint and cross masks have horizon + 1 rows.
        {
            require(load_action_config(files).suffix_rows() == 2, "No suffix state row: horizon rows");
            auto with_state                          = vla;
            with_state["head"]["suffix_state_lanes"] = 2;
            write_json(root / "devkit/vla_config.json", with_state);
            const auto parsed = load_action_config(files);
            require(parsed.suffix_state_lanes == 2 && parsed.suffix_rows() == 3, "Suffix state row: horizon + 1 rows");
            write_json(root / "devkit/vla_config.json", vla);
        }

        // flow_source: absent and "normal" are the normal source; a template mixture reads its tables with
        // their declared shapes (K = 2 components, 3 lanes, horizon 2).
        {
            require(load_action_config(files).flow_source.type == FlowSource::Type::Normal, "No flow_source");
            const auto table = [&](const std::string& name, const std::vector<size_t>& shape, float first) {
                size_t count = 1;
                for (const auto dim : shape) { count *= dim; }
                std::vector<float> values(count);
                std::iota(values.begin(), values.end(), first);
                std::filesystem::create_directories(root / "npy_files");
                cnpy::npy_save((root / ("npy_files/source_" + name + ".npy")).string(), values.data(),
                               shape.empty() ? std::vector<size_t> { 1 } : shape); // cnpy writes no 0-d array
                return nlohmann::ordered_json { { "file", "npy_files/source_" + name + ".npy" }, { "shape", shape } };
            };
            nlohmann::ordered_json source {
                { "type", "template_mixture" },
                { "mean", "length_yaw" },
                { "components", 2 },
                { "lanes", 3 },
                { "noise_scale", 0.5 },
                { "max_normalized_length", 2.0 },
                { "max_abs_yaw", 1.5 },
                { "tables",
                  { { "logit_shift", table("logit_shift", { 2 }, 1.0f) },
                    { "length_scale", table("length_scale", {}, 3.0f) },
                    { "action_min", table("action_min", { 3 }, -3.0f) },
                    { "action_max", table("action_max", { 3 }, 1.0f) },
                    { "template_distance", table("template_distance", { 2, 2 }, 0.0f) },
                    { "template_yaw", table("template_yaw", { 2, 2 }, 0.0f) },
                    { "template_z", table("template_z", { 2, 2 }, 0.0f) },
                    { "noise_cholesky", table("noise_cholesky", { 2, 6, 6 }, 0.0f) } } },
            };
            auto mixed           = vla;
            mixed["flow_source"] = source;
            write_json(root / "devkit/vla_config.json", mixed);
            const auto parsed = load_action_config(files).flow_source;
            require(parsed.type == FlowSource::Type::TemplateMixture && parsed.components == 2 && parsed.lanes == 3
                        && parsed.noise_scale == 0.5f && parsed.max_normalized_length == 2.0f
                        && parsed.max_abs_yaw == 1.5f && parsed.length_scale == 3.0f
                        && parsed.logit_shift == std::vector<float> { 1, 2 }
                        && parsed.action_min == std::vector<float> { -3, -2, -1 } && parsed.template_z.size() == 4
                        && parsed.noise_cholesky.size() == 72 && parsed.noise_cholesky.back() == 71.0f,
                    "template_mixture fields and tables");
            const auto refused = [&](const std::function<void(nlohmann::ordered_json&)>& edit, const char* message) {
                auto broken = mixed;
                edit(broken["flow_source"]);
                write_json(root / "devkit/vla_config.json", broken);
                require_throws<std::runtime_error>([&] { load_action_config(files); }, message);
            };
            refused([](auto& j) { j["type"] = "uniform"; }, "An unknown source type");
            refused([](auto& j) { j["mean"] = "zero"; }, "A mean other than length_yaw");
            refused([](auto& j) { j["components"] = 0; }, "Zero components");
            refused([](auto& j) { j["lanes"] = 2; }, "Lanes other than 3");
            refused([](auto& j) { j["tables"].erase("template_z"); }, "A missing table");
            refused([](auto& j) { j["tables"]["noise_cholesky"]["shape"] = { 2, 6, 5 }; }, "A wrong declared shape");
            refused([](auto& j) { j["tables"]["template_yaw"]["file"] = "npy_files/source_logit_shift.npy"; },
                    "A file of other size than its declared shape");
            refused([](auto& j) { j["tables"]["logit_shift"]["dtype"] = "float16"; }, "A float16 table");
            mixed["flow_source"] = { { "type", "normal" } };
            write_json(root / "devkit/vla_config.json", mixed);
            require(load_action_config(files).flow_source.type == FlowSource::Type::Normal, "flow_source normal");
            write_json(root / "devkit/vla_config.json", vla);
        }

        // GR00T cameras: shortest_edge_crop with area interpolation and Qwen patches; encoder_resize required.
        {
            auto groot          = contract;
            groot["cameras"][0] = { { "key", "base" },        { "height", 256 },
                                    { "width", 352 },         { "source_height", 480 },
                                    { "source_width", 640 },  { "resize", "shortest_edge_crop" },
                                    { "shortest_edge", 256 }, { "crop_fraction", 0.95 },
                                    { "letter_box", false },  { "interpolation", "area" },
                                    { "patchify", "qwen" },   { "encoder_resize", "torch_bicubic" } };
            write_json(root / "devkit/policy_contract.json", groot);
            const auto parsed  = load_action_config(files);
            const auto& camera = parsed.cameras.front();
            require(camera.resize == CameraSpec::Resize::ShortestEdgeCrop && camera.shortest_edge == 256
                        && camera.crop_fraction == 0.95 && camera.patchify == CameraSpec::Patchify::Qwen
                        && camera.patch_size == 0 && camera.source_width == 640
                        && camera.encoder_resize == CameraSpec::EncoderResize::TorchBicubic,
                    "shortest_edge_crop camera fields");
            check_camera_sizes(parsed, 256, 352, 16);
            require_throws<std::runtime_error>([&] { check_camera_sizes(parsed, 256, 256, 16); },
                                               "A camera size other than the vision input was accepted");
            groot["cameras"][0]["crop_fraction"] = nullptr;
            write_json(root / "devkit/policy_contract.json", groot);
            require(!load_action_config(files).cameras.front().crop_fraction, "A null crop_fraction means no crop");
            const auto refused = [&](const char* field, nlohmann::ordered_json value, const char* message) {
                auto broken = groot;
                if (value.is_null()) { broken["cameras"][0].erase(field); }
                else { broken["cameras"][0][field] = value; }
                write_json(root / "devkit/policy_contract.json", broken);
                require_throws<std::runtime_error>([&] { load_action_config(files); }, message);
            };
            refused("encoder_resize", nullptr, "Qwen patches without encoder_resize were accepted");
            refused("encoder_resize", "bilinear", "An unknown encoder_resize was accepted");
            refused("interpolation", "bicubic", "shortest_edge_crop with bicubic was accepted");
            refused("resize", "square_crop", "square_crop was accepted");
            refused("source_height", nullptr, "shortest_edge_crop without the source size was accepted");

            // SigLIP2 raster patches: patch_size required, and checked against the encoder's.
            auto siglip                        = groot;
            siglip["cameras"][0]["height"]     = 252;
            siglip["cameras"][0]["width"]      = 252;
            siglip["cameras"][0]["patchify"]   = "siglip2";
            siglip["cameras"][0]["patch_size"] = 14;
            write_json(root / "devkit/policy_contract.json", siglip);
            const auto raster = load_action_config(files);
            require(raster.cameras.front().patchify == CameraSpec::Patchify::Siglip2
                        && raster.cameras.front().patch_size == 14,
                    "patchify siglip2 with patch_size");
            check_camera_sizes(raster, 252, 252, 14);
            try
            {
                check_camera_sizes(raster, 252, 252, 16);
                throw std::logic_error("A patch_size other than the encoder's was accepted");
            }
            catch (const std::runtime_error& error)
            {
                require(std::string_view(error.what())
                                .find("camera base: patch_size 14 differs from the vision "
                                      "encoder's 16")
                            != std::string_view::npos,
                        "The patch_size refusal names the camera and both sizes");
            }
            groot = siglip;
            refused("patch_size", nullptr, "patchify siglip2 without patch_size was accepted");
            refused("patchify", "none", "patch_size without patchify was accepted");
            refused("patchify", "siglip", "An unknown patchify was accepted");
            write_json(root / "devkit/policy_contract.json", contract);
        }

        // Camera padding is "center" or "left_top"; the old pad_anchor field is refused. add_bos is required.
        contract["cameras"][0]["padding"] = "top_left";
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "Padding top_left was accepted");
        contract["cameras"][0].erase("padding");
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "A resize_with_pad camera without padding was accepted");
        contract["cameras"][0]["padding"] = "left_top";
        contract["instruction"].erase("add_bos");
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "A contract without add_bos was accepted");
        contract["instruction"]["add_bos"] = true;
        write_json(root / "devkit/policy_contract.json", contract);

        // Constant segments carry one token ID per row; cleaning fields and the default instruction.
        vla["prefix"]["segments"].push_back(
            { { "kind", "constant" }, { "rows", 2 }, { "att", 1 }, { "tokens", { 7, 9 } } });
        vla["prefix"]["rows"]                          = 8;
        contract["instruction"]["default"]             = "pick";
        contract["instruction"]["clean_text"]["lower"] = true;
        contract["instruction"]["clean_text"]["keep"]  = "alnum_space_underscore";
        write_json(root / "devkit/vla_config.json", vla);
        write_json(root / "devkit/policy_contract.json", contract);
        {
            const auto constant = load_action_config(files);
            require(constant.segments.back().tokens == std::vector<uint32_t> { 7, 9 }
                        && constant.segments.back().att == 1 && constant.instruction.default_text == "pick"
                        && constant.instruction.lower && constant.instruction.keep_alnum,
                    "Constant tokens and cleaning fields");
        }
        vla["prefix"]["segments"].back()["tokens"] = { 7 };
        write_json(root / "devkit/vla_config.json", vla);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "A constant segment with too few tokens was accepted");
        vla["prefix"]["segments"].back().erase("tokens");
        write_json(root / "devkit/vla_config.json", vla);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "A constant segment without tokens was accepted");
        contract["instruction"]["clean_text"]["keep"] = "letters";
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "An unknown keep was accepted");
        vla["prefix"]["segments"].erase(2);
        vla["prefix"]["rows"] = 6;
        contract["instruction"].erase("default");
        contract["instruction"]["clean_text"].erase("lower");
        contract["instruction"]["clean_text"].erase("keep");
        write_json(root / "devkit/vla_config.json", vla);
        write_json(root / "devkit/policy_contract.json", contract);

        require(config.output_horizon == config.horizon, "The returned horizon defaults to the compiled one");
        contract["actions"]["horizon"] = 3;
        write_json(root / "devkit/policy_contract.json", contract);
        require_throws<std::runtime_error>([&] { load_action_config(files); },
                                           "More returned actions than the head computes were accepted");
        contract["actions"]["horizon"] = 1;
        write_json(root / "devkit/policy_contract.json", contract);
        require(load_action_config(files).output_horizon == 1, "A shorter returned horizon");
        contract["actions"].erase("horizon");
        write_json(root / "devkit/policy_contract.json", contract);

        vla["step_tables"]["adarms"]["shape"] = { 10, 8 };
        write_json(root / "devkit/vla_config.json", vla);
        require_throws<std::runtime_error>([&] { load_action_config(files); }, "Another step count was accepted");

        // Units run in file order, not key order.
        write_json(root / "devkit/units.json",
                   nlohmann::ordered_json { { "units",
                                              { { "expert_1",
                                                  { { "elf", "expert_1_stage1_mla.elf" },
                                                    { "inputs",
                                                      { { { "port", 1 },
                                                          { "name", "b" },
                                                          { "dtype", "bfloat16" },
                                                          { "shape", { 1 } },
                                                          { "bind", "table:adarms" } },
                                                        { { "port", 0 },
                                                          { "name", "a" },
                                                          { "dtype", "bfloat16" },
                                                          { "shape", { 1 } },
                                                          { "bind", "input:actions" } } } },
                                                    { "outputs",
                                                      { { { "name", "v" },
                                                          { "dtype", "bfloat16" },
                                                          { "shape", { 1 } },
                                                          { "bind", "buffer:velocity" } } } } } },
                                                { "expert_0",
                                                  { { "elf", "elf_files/expert_0_stage1_mla.elf" },
                                                    { "phase", "request" },
                                                    { "inputs", nlohmann::ordered_json::array() },
                                                    { "outputs", nlohmann::ordered_json::array() } } } } } });
        const auto units = load_units(files);
        require(units.size() == 2 && units[0].name == "expert_1" && units[1].phase == UnitPhase::Request,
                "Units keep file order");
        require(units[0].inputs[0].name == "a" && units[0].elf == "elf_files/expert_1_stage1_mla.elf",
                "Ports follow MLA order");
    }

} // namespace

namespace
{

    // Shapes of the buffers a prefix-only LanguageModel defines (LanguageModelBuffers.cpp).
    std::optional<std::vector<size_t>> prefix_buffer_shape(const VlmConfig& cfg, const std::string& name)
    {
        const auto& language = cfg.lm_cfg;
        const size_t rows    = cfg.pipeline_cfg.max_num_tokens;
        const size_t width   = cfg.pipeline_cfg.input_token_group_size;
        for (uint8_t layer = 0; layer < language.num_hidden_layers; ++layer)
        {
            if (name == fmt::format("cache_key_l{}", layer) || name == fmt::format("cache_val_l{}", layer))
            {
                return std::vector<size_t> { language.attn_cfg.num_key_value_heads, rows,
                                             language.attn_cfg.get_head_dim(language.layer_types[layer]) };
            }
        }
        if (name == "global_freq_real" || name == "global_freq_imag")
        {
            return std::vector<size_t> { rows, rope_table_width(cfg, LayerType::FullAttention) };
        }
        if (name == "input_embeds" || (name == "prefix_hidden" && cfg.prefix->keeps_hidden()))
        {
            return std::vector<size_t> { width, language.hidden_size };
        }
        return std::nullopt;
    }

    // Host-side load of a compiled action-model directory: every check that needs no accelerator.
    // `golden`: the compile side's golden package (tests/data/action), whose versions are pinned to
    // 0.0.0 so it does not change with each release; every other check applies.
    int check_package(const std::filesystem::path& root,
                      const std::optional<std::filesystem::path>& fixtures_dir,
                      bool golden = false)
    {
        DiskFileProvider files(root);
        int failures = 0;
        auto stage   = [&](const char* name, bool ready, const auto& check) {
            if (!ready)
            {
                std::cout << "SKIP " << name << " (an earlier stage failed)\n";
                return;
            }
            try
            {
                check();
                std::cout << "OK   " << name << '\n';
            }
            catch (const std::exception& error)
            {
                std::cout << "FAIL " << name << ": " << error.what() << '\n';
                ++failures;
            }
        };
        std::optional<ActionConfig> config;
        std::optional<VlmConfig> backbone;
        stage("vla_config + policy_contract", true, [&] { config = load_action_config(files); });
        if (golden)
        {
            // The release comparison is skipped; both fields must still be present and well formed.
            stage("version fields", config.has_value(), [&] {
                for (const auto& [field, value] : { std::pair { "llima", &config->llima_version },
                                                    std::pair { "platform", &config->platform_version } })
                {
                    unsigned major = 0, minor = 0, patch = 0;
                    char end = 0;
                    if (std::sscanf(value->c_str(), "%u.%u.%u%c", &major, &minor, &patch, &end) != 3)
                    {
                        throw std::runtime_error(
                            fmt::format("versions.{} \"{}\" is not MAJOR.MINOR.PATCH", field, *value));
                    }
                }
                std::cout << "     (release comparison skipped: the golden package pins " << config->llima_version
                          << ")\n";
            });
        }
        else
        {
            stage("versions", config.has_value(), [&] { check_versions(*config, "0.7.0", "3.0.1"); });
        }
        stage("backbone", true, [&] {
            const auto document = nlohmann::json::parse(std::ifstream(root / "devkit/vla_config.json"));
            backbone            = document.at("backbone").get<VlmConfig>();
            backbone->set_prefix(document.at("prefix").get<PrefixConfig>());
        });
        stage("prefix backbone", backbone.has_value(), [&] { validate_prefix_backbone(*backbone); });
        stage("camera sizes", config && backbone, [&] {
            if (backbone->vm_cfg && backbone->vm_cfg->image_sizes.size() == 2)
            {
                check_camera_sizes(*config, backbone->vm_cfg->image_sizes[0], backbone->vm_cfg->image_sizes[1],
                                   backbone->vm_cfg->spatial_patch_size);
            }
        });
        stage("prefix segments", config && backbone, [&] {
            if (config->prefix_tokens != backbone->pipeline_cfg.input_token_group_size)
            {
                throw std::runtime_error("prefix.tokens differs from the compiled group");
            }
            const std::vector<uint8_t> present(config->cameras.size(), 1);
            const auto layout = make_prefix_layout(config->segments, config->prefix_tokens, present, 10);
            std::cout << "     prefix rows " << config->prefix_rows << " of " << config->prefix_tokens
                      << ", valid with all cameras and 10 tokens: " << layout.valid_rows << '\n';
        });
        stage("units", config && backbone, [&] {
            const auto units = load_units(files);
            validate_units(
                *config, units, [&](const std::string& name) { return prefix_buffer_shape(*backbone, name); },
                config->memory ? std::span<const std::string_view>(MemoryEncoderInputs::Names) :
                                 std::span<const std::string_view> {});
            std::cout << "     " << units.size() << " units\n";
        });
        if (fixtures_dir)
        {
            stage("fixtures", config && backbone, [&] {
                const auto fixtures = load_fixtures(*fixtures_dir, *config);
                validate_fixtures(fixtures, *config, backbone->lm_cfg.token_cfg.vocab_size);
                if (!fixtures.envelope) { throw std::runtime_error("fixtures.json has no envelope"); }
                const auto& envelope = *fixtures.envelope;
                std::cout << fmt::format("     {} samples; envelope precision={} space={} gate={} min_cosine={} "
                                         "max_mean_abs={}\n",
                                         fixtures.samples.size(), envelope.precision,
                                         envelope.model_space ? "model_coordinates" : "robot", envelope.gate,
                                         envelope.min_cosine, envelope.max_mean_abs);
                for (const auto& sample : fixtures.samples)
                {
                    size_t cameras = 0;
                    for (const auto& image : sample.images) { cameras += image.has_value(); }
                    std::cout << fmt::format("     {}: {} cameras, {} tokens, state {}, noise {}, actions {}\n",
                                             sample.name, cameras, sample.tokens.size(), sample.state.size(),
                                             sample.noise.size(), sample.expected.size());
                }
            });
        }
        std::cout << "PACKAGE " << root.string() << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    }

    // A fixture file the model calls for: present, of the expected element size. The failure names the file.
    cnpy::NpyArray load_model_array(const std::filesystem::path& path, size_t word_size)
    {
        if (!std::filesystem::exists(path)) { throw std::runtime_error(fmt::format("missing {}", path.string())); }
        auto array = cnpy::npy_load(path.string());
        if (array.word_size != word_size)
        {
            throw std::runtime_error(
                fmt::format("{} has {}-byte values, expected {}", path.string(), array.word_size, word_size));
        }
        return array;
    }

    template <class T_Value>
    std::vector<T_Value> model_values(const std::filesystem::path& path)
    {
        const auto array = load_model_array(path, sizeof(T_Value));
        return { array.data<T_Value>(), array.data<T_Value>() + array.num_vals };
    }

    cv::Mat uint8_image(const cnpy::NpyArray& array, const std::string& what)
    {
        if (array.word_size != 1 || array.shape.size() != 3 || array.shape[2] != 3)
        {
            throw std::runtime_error(fmt::format("{} is not a uint8 HWC image", what));
        }
        cv::Mat mat(static_cast<int>(array.shape[0]), static_cast<int>(array.shape[1]), CV_8UC3);
        std::memcpy(mat.data, array.data<uint8_t>(), mat.total() * 3);
        return mat;
    }

    // ---- Camera recipes: the recipe's steps, run by the host reference, give the engine transform's bytes.

    cv::Mat recipe_frame(int height, int width, unsigned seed)
    {
        cv::Mat image(height, width, CV_8UC3);
        uint32_t state = seed * 2654435761u + 1;
        for (size_t i = 0; i < image.total() * 3; ++i)
        {
            state         = state * 1664525u + 1013904223u;
            image.data[i] = static_cast<uint8_t>((state >> 24) ^ ((i / 3) % 251));
        }
        return image;
    }

    VlmConfig recipe_backbone(const char* type, int height, int width, int patch, int merge, int temporal)
    {
        VlmConfig cfg;
        cfg.model_type                  = type;
        cfg.vm_cfg                      = VisionModelConfig {};
        cfg.vm_cfg->image_sizes         = { static_cast<uint16_t>(height), static_cast<uint16_t>(width) };
        cfg.vm_cfg->spatial_patch_size  = static_cast<uint16_t>(patch);
        cfg.vm_cfg->spatial_merge_size  = static_cast<uint16_t>(merge);
        cfg.vm_cfg->temporal_patch_size = static_cast<uint16_t>(temporal);
        cfg.vm_cfg->cls_embed           = false;
        if (patch > 0)
        {
            cfg.vm_cfg->num_spatial_patches = { static_cast<uint16_t>(height / patch),
                                                static_cast<uint16_t>(width / patch) };
        }
        return cfg;
    }

    std::string describe(const std::vector<CameraStep>& steps)
    {
        std::string text;
        for (const auto& s : steps)
        {
            text += fmt::format("[sampler {} src ({},{},{},{}) dst ({},{},{},{}) canvas {}x{}{}] ",
                                static_cast<int>(s.sampler), s.source.x, s.source.y, s.source.width, s.source.height,
                                s.destination.x, s.destination.y, s.destination.width, s.destination.height, s.width,
                                s.height, s.output == CameraStep::Output::UInt8 ? " u8" : " bf16");
        }
        return text;
    }

    void test_camera_recipes(const std::filesystem::path& root)
    {
        write_json(root / "recipe/devkit/preprocessor_config.json", { { "rescale_factor", 1.0 / 255.0 },
                                                                      { "image_mean", { 0.5, 0.5, 0.5 } },
                                                                      { "image_std", { 0.5, 0.5, 0.5 } } });
        DiskFileProvider files(root / "recipe");
        struct Model
        {
            const char* name;
            VlmConfig backbone;
            CameraSpec camera;
            std::vector<std::pair<int, int>> frames; // height, width
        };
        std::vector<Model> models;
        {
            CameraSpec pi05;
            pi05.key    = "pi05";
            pi05.height = pi05.width = 224;
            pi05.resize              = CameraSpec::Resize::ResizeWithPad;
            pi05.interpolation       = CameraSpec::Interpolation::Bilinear;
            pi05.mean                = { 0.5, 0.5, 0.5 };
            pi05.std                 = { 0.5, 0.5, 0.5 };
            models.push_back({ "pi0.5",
                               recipe_backbone("vlm-paligemma", 224, 224, 0, 1, 1),
                               pi05,
                               { { 256, 256 }, { 480, 640 }, { 640, 480 }, { 201, 333 }, { 100, 150 } } });
            auto smolvla   = pi05;
            smolvla.key    = "smolvla";
            smolvla.height = smolvla.width = 512;
            smolvla.pad_left_top           = true;
            models.push_back({ "SmolVLA",
                               recipe_backbone("vlm-paligemma", 512, 512, 0, 1, 1),
                               smolvla,
                               { { 256, 256 }, { 480, 640 }, { 640, 480 }, { 201, 333 }, { 200, 300 } } });
        }
        {
            CameraSpec n17;
            n17.key            = "n17";
            n17.height         = 256;
            n17.width          = 352;
            n17.resize         = CameraSpec::Resize::ShortestEdgeCrop;
            n17.interpolation  = CameraSpec::Interpolation::Area;
            n17.shortest_edge  = 256;
            n17.crop_fraction  = 0.95;
            n17.patchify       = CameraSpec::Patchify::Qwen;
            n17.encoder_resize = CameraSpec::EncoderResize::TorchBicubic;
            models.push_back({ "GR00T N1.7",
                               recipe_backbone("vlm-qwen3_vl", 256, 352, 16, 2, 2),
                               n17,
                               { { 480, 640 }, { 640, 480 }, { 257, 383 } } });
            auto n16   = n17;
            n16.key    = "n16";
            n16.height = n16.width = 252;
            n16.letter_box         = true;
            n16.patchify           = CameraSpec::Patchify::Siglip2;
            n16.patch_size         = 14;
            n16.encoder_resize     = CameraSpec::EncoderResize::PillowBicubic;
            models.push_back({ "GR00T N1.6",
                               recipe_backbone("vlm-eagle", 252, 252, 14, 0, 1),
                               n16,
                               { { 256, 256 }, { 480, 640 }, { 640, 480 }, { 301, 199 } } });
            auto square   = n17;
            square.key    = "n17_square";
            square.height = square.width = 256;
            models.push_back(
                { "GR00T N1.7 square", recipe_backbone("vlm-qwen3_vl", 256, 256, 16, 2, 2), square, { { 256, 256 } } });
        }
        unsigned seed = 1;
        for (auto& model : models)
        {
            for (const auto& [height, width] : model.frames)
            {
                model.camera.source_height = static_cast<uint32_t>(height);
                model.camera.source_width  = static_cast<uint32_t>(width);
                ActionConfig config;
                config.cameras        = { model.camera };
                const auto processors = make_camera_processors(config, model.backbone, files);
                std::optional<ImageProcessorSettings> settings;
                if (model.camera.resize == CameraSpec::Resize::ShortestEdgeCrop)
                {
                    settings = read_image_processor_settings(model.backbone, files);
                }
                const auto steps       = make_camera_recipe(model.camera, model.backbone, settings,
                                                            static_cast<uint32_t>(height), static_cast<uint32_t>(width));
                const auto frame       = recipe_frame(height, width, seed++);
                const auto want        = processors.front()->preprocess(frame);
                const auto got         = test::run_camera_recipe(frame, steps);
                const std::string what = fmt::format("{} {}x{} recipe {}", model.name, height, width, describe(steps));
                require(got.size() == want.size(), what + ": output size");
                size_t differing = 0;
                for (size_t i = 0; i < got.size(); ++i)
                {
                    differing +=
                        Eigen::numext::bit_cast<uint16_t>(got[i]) != Eigen::numext::bit_cast<uint16_t>(want[i]);
                }
                if (differing) { std::cerr << what << ": " << differing << " values differ\n"; }
                require(differing == 0, what + ": the recipe gives the transform's bytes");
            }
        }

        // The numbers a caller maps onto Preproc, for the delivered contracts' frame sizes.
        const auto recipe = [&](const Model& model, int height, int width) {
            auto camera          = model.camera;
            camera.source_height = static_cast<uint32_t>(height);
            camera.source_width  = static_cast<uint32_t>(width);
            std::optional<ImageProcessorSettings> settings;
            if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop)
            {
                settings = read_image_processor_settings(model.backbone, files);
            }
            return make_camera_recipe(camera, model.backbone, settings, static_cast<uint32_t>(height),
                                      static_cast<uint32_t>(width));
        };
        using Sampler = CameraStep::Sampler;
        {
            const auto steps = recipe(models[0], 256, 256);
            require(steps.size() == 1 && steps[0].sampler == Sampler::BilinearFp32
                        && steps[0].destination == ImageRect { 0, 0, 224, 224 } && steps[0].rescale_divisor == 255.0f
                        && (*steps[0].mean)[0] == 0.5f && (*steps[0].divisor)[0] == 0.5f && !steps[0].patches,
                    "pi0.5 256 x 256: one bilinear step");
            require(recipe(models[0], 480, 640)[0].destination == ImageRect { 0, 28, 224, 168 },
                    "pi0.5 480 x 640: centred");
            require(recipe(models[1], 480, 640)[0].destination == ImageRect { 0, 128, 512, 384 },
                    "SmolVLA 480 x 640: bottom right");
            require(recipe(models[0], 224, 224)[0].sampler == Sampler::Identity, "pi0.5 224 x 224: no resize");
        }
        {
            const auto steps = recipe(models[2], 480, 640);
            require(steps.size() == 3 && steps[0].sampler == Sampler::AreaOpenCv && steps[0].width == 341
                        && steps[0].height == 256 && steps[1].source == ImageRect { 9, 6, 323, 243 }
                        && steps[1].width == 340 && steps[2].sampler == Sampler::BicubicAntialiasedQ15
                        && steps[2].width == 352 && (*steps[2].mean)[0] == 127.5f && (*steps[2].divisor)[0] == 127.5f
                        && steps[2].patches == CameraStep::Patches { 16, 2, 2, CameraStep::PatchOrder::ChannelMajor },
                    "GR00T N1.7 480 x 640: " + describe(steps));
        }
        {
            const auto square = recipe(models[3], 256, 256);
            require(square.size() == 2 && square[0].source == ImageRect { 6, 6, 243, 243 } && square[0].width == 256
                        && square[1].sampler == Sampler::BicubicAntialiasedQ22
                        && square[1].patches == CameraStep::Patches { 14, 1, 1, CameraStep::PatchOrder::PixelMajor },
                    "GR00T N1.6 256 x 256: " + describe(square));
            const auto wide = recipe(models[3], 480, 640);
            require(wide.size() == 3 && wide[0].source == ImageRect { 0, -80, 640, 640 } && wide[0].width == 256,
                    "GR00T N1.6 480 x 640: a letterbox reaching outside the frame: " + describe(wide));
        }
        {
            // The encoder input has the cropped frame's size: the patch step keeps the encoder's bicubic (a copy
            // at equal sizes), never Identity, which Preproc refuses for patch output.
            const auto steps = recipe(models[4], 256, 256);
            require(steps.size() == 2 && steps[0].sampler == Sampler::AreaOpenCv
                        && steps[0].source == ImageRect { 6, 6, 243, 243 } && steps[0].width == 256
                        && steps[1].sampler == Sampler::BicubicAntialiasedQ15
                        && steps[1].source == ImageRect { 0, 0, 256, 256 }
                        && steps[1].destination == ImageRect { 0, 0, 256, 256 }
                        && steps[1].patches == CameraStep::Patches { 16, 2, 2, CameraStep::PatchOrder::ChannelMajor },
                    "GR00T N1.7 256 x 256 with a 256 x 256 encoder: " + describe(steps));
        }
        // The source size each camera input reports always has a recipe: the compiled frame size for a fixed-size
        // camera, the encoder canvas for an any-size one; a fixed-size camera refuses every other size.
        for (const auto& [index, source_height, source_width] :
             { std::tuple { 0u, 0u, 0u }, std::tuple { 1u, 480u, 640u }, std::tuple { 2u, 480u, 640u },
               std::tuple { 3u, 480u, 640u } })
        {
            const auto& model    = models[index];
            auto camera          = model.camera;
            camera.source_height = source_height; // SmolVLA: a source size in the contract does not fix it.
            camera.source_width  = source_width;
            const auto input     = make_camera_input(camera, { camera.height, camera.width, 3 }, 0);
            const bool fixed     = camera.resize == CameraSpec::Resize::ShortestEdgeCrop;
            require(input.key == camera.key && input.source_height == (fixed ? source_height : 0)
                        && input.source_width == (fixed ? source_width : 0),
                    fmt::format("{}: source size {} x {}", model.name, input.source_height, input.source_width));
            std::optional<ImageProcessorSettings> settings;
            if (fixed) { settings = read_image_processor_settings(model.backbone, files); }
            const uint32_t height = fixed ? input.source_height : camera.height;
            const uint32_t width  = fixed ? input.source_width : camera.width;
            require(!make_camera_recipe(camera, model.backbone, settings, height, width).empty(),
                    fmt::format("{} {} x {}: a recipe at the reported size", model.name, height, width));
            if (fixed)
            {
                require_throws<std::invalid_argument>(
                    [&] { (void) make_camera_recipe(camera, model.backbone, settings, height, width + 2); },
                    fmt::format("{}: a frame other than the source size got a recipe", model.name));
            }
        }
        require_throws<std::invalid_argument>([&] { (void) recipe(models[2], 480, 0); }, "An empty frame was accepted");
        auto bicubic                 = models[0];
        bicubic.camera.interpolation = CameraSpec::Interpolation::Bicubic;
        require_throws<std::invalid_argument>([&] { (void) recipe(bicubic, 256, 256); },
                                              "A bicubic resize_with_pad got a step form");
    }

    // ---- Request validation, images or prepared inputs.

    void test_check_request()
    {
        ActionConfig config;
        CameraSpec front;
        front.key                     = "front";
        CameraSpec side               = front;
        side.key                      = "side";
        side.optional                 = true;
        config.cameras                = { front, side };
        config.state_dim              = 2;
        config.horizon                = 2;
        config.action_lanes           = 2;
        config.instruction.max_tokens = 4;
        const std::vector<CameraInput> inputs { { "front", { 4, 4, 3 }, "bfloat16", 96 },
                                                { "side", { 4, 4, 3 }, "bfloat16", 96 } };
        const std::vector<float> state { 0.0f, 0.0f };
        const cv::Mat image(4, 4, CV_8UC3, cv::Scalar::all(1));
        const cv::Mat none;
        const auto request = [&](std::vector<cv::Mat> images, std::vector<PreparedCamera> prepared) {
            return std::pair { std::move(images), std::move(prepared) };
        };
        const auto check = [&](const std::pair<std::vector<cv::Mat>, std::vector<PreparedCamera>>& parts, bool mrope) {
            ActionRequest r;
            r.images   = parts.first;
            r.prepared = parts.second;
            r.state    = state;
            check_request(r, config, inputs, mrope);
        };
        const auto refused = [&](const std::pair<std::vector<cv::Mat>, std::vector<PreparedCamera>>& parts,
                                 const char* needle, const char* what, bool mrope = false) {
            try
            {
                check(parts, mrope);
                throw std::logic_error(what);
            }
            catch (const std::invalid_argument& error)
            {
                require(std::string_view(error.what()).find(needle) != std::string_view::npos,
                        std::string(what) + ": " + error.what());
            }
        };
        const PreparedCamera ok { 3, 0, 96 };
        check(request({ image, image }, {}), false);
        check(request({}, { ok, ok }), false);
        check(request({ none, image }, { ok, {} }), false);
        check(request({}, { ok, {} }), false); // the optional camera absent
        refused(request({ image, none }, { ok, {} }), "both an image and a prepared input", "Image and prepared");
        refused(request({}, { {}, ok }), "Camera front is required", "A required camera with neither");
        refused(request({}, { ok, {} }), "M-RoPE", "An absent camera under M-RoPE", true);
        refused(request({}, { { 3, 0, 95 }, {} }), "Camera front: a prepared input of 95 bytes", "Wrong size");
        refused(request({}, { { 3, 8, 96 }, {} }), "Camera front: prepared offset 8 is not a multiple of 16",
                "Misaligned offset");
        refused(request({}, { ok }), "camera images or prepared inputs", "One prepared entry for two cameras");
        refused(request({ image }, {}), "camera images or prepared inputs", "One image for two cameras");
        const std::vector<cv::Mat> both { image, image };
        ActionRequest r;
        r.images = both;
        r.state  = state;
        check_request(r, config, {}, false); // images need no encoder-input description
        std::vector<PreparedCamera> without_vision { ok, {} };
        r.images   = {};
        r.prepared = without_vision;
        try
        {
            check_request(r, config, {}, false);
            throw std::logic_error("A prepared input without a vision model was accepted");
        }
        catch (const std::invalid_argument& error)
        {
            require(std::string_view(error.what()).find("no vision input") != std::string_view::npos, error.what());
        }
    }

    // Stage-by-stage check of the host side against the float model's values written into a fixture
    // (<sample>/model/...). The stage list follows the contract, vla_config and the units' binds; a file a
    // stage needs and the fixture lacks is a failure that names it, and files no stage needs are ignored.
    // `embeds_valid`: per embeds segment, its valid rows in this request (an episode step: the memory's rows).
    int check_reference(const std::filesystem::path& root,
                        const std::filesystem::path& sample_dir,
                        std::span<const uint32_t> embeds_valid = {})
    {
        DiskFileProvider files(root);
        const auto config   = load_action_config(files);
        const auto units    = load_units(files);
        const auto document = nlohmann::json::parse(std::ifstream(root / "devkit/vla_config.json"));
        auto backbone       = document.at("backbone").get<VlmConfig>();
        backbone.set_prefix(document.at("prefix").get<PrefixConfig>());
        const auto sample = load_fixture_sample(sample_dir, config);
        const auto model  = sample_dir / "model";

        int failures = 0;
        auto stage   = [&](const std::string& name, const auto& check) {
            try
            {
                const std::string detail = check();
                std::cout << "OK   " << name << (detail.empty() ? "" : ": " + detail) << '\n';
            }
            catch (const std::exception& error)
            {
                std::cout << "FAIL " << name << ": " << error.what() << '\n';
                ++failures;
            }
        };
        const auto flags = [&](const char* name) {
            return model_values<uint8_t>(model / fmt::format("{}.npy", name));
        };

        // Cameras: the request path's processor on the request frame against the float model's encoder
        // input rounded to BF16 (nearest even), tolerance 0. Of the differing values, those one step away
        // whose float reference lies within 1/100 of a step of the rounding boundary are near-ties.
        const auto processors = make_camera_processors(config, backbone, files);
        std::optional<ImageProcessorSettings> settings;
        for (const auto& camera : config.cameras)
        {
            if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop && !settings)
            {
                settings = read_image_processor_settings(backbone, files);
            }
        }
        for (size_t slot = 0; slot < config.cameras.size(); ++slot)
        {
            const auto& camera = config.cameras[slot];
            // A camera without a request frame is a missing camera: the layout flags stage covers it.
            if (!sample.images[slot]) { continue; }
            stage(fmt::format("camera {}", camera.key), [&] {
                const auto frame = uint8_image(*sample.images[slot], "request/" + camera.key + ".npy");
                std::string detail;
                if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop)
                {
                    const auto path = model / "transformed" / (camera.key + ".npy");
                    const auto want = uint8_image(load_model_array(path, 1), path.string());
                    const auto got =
                        shortest_edge_crop(frame, ImageProcessor::ShortestEdgeCrop {
                                                      camera.shortest_edge, camera.crop_fraction, camera.letter_box });
                    if (got.size() != want.size())
                    {
                        throw std::runtime_error(fmt::format("transformed {} x {} against {} x {}", got.rows, got.cols,
                                                             want.rows, want.cols));
                    }
                    size_t differing = 0;
                    for (size_t i = 0; i < got.total() * 3; ++i) { differing += got.data[i] != want.data[i]; }
                    if (differing)
                    {
                        throw std::runtime_error(
                            fmt::format("transformed: {} of {} values differ", differing, got.total() * 3));
                    }
                    detail = fmt::format("transformed 0 of {} differ; ", got.total() * 3);
                }
                const auto got  = processors[slot]->preprocess(frame);
                const auto want = model_values<float>(model / "pixel_values" / (camera.key + ".npy"));
                if (got.size() != want.size())
                {
                    throw std::runtime_error(fmt::format("{} encoder values against {}", got.size(), want.size()));
                }
                size_t differing = 0, one_step = 0, near_ties = 0;
                for (size_t i = 0; i < want.size(); ++i)
                {
                    const auto expected = std::bit_cast<uint16_t>(Eigen::bfloat16(want[i]));
                    const auto value    = std::bit_cast<uint16_t>(got[i]);
                    if (value == expected) { continue; }
                    ++differing;
                    const auto order = [](uint16_t b) {
                        return (b & 0x8000) ? -int(b & 0x7fff) : int(b);
                    };
                    if (std::abs(order(value) - order(expected)) == 1)
                    {
                        ++one_step;
                        const uint32_t low = std::bit_cast<uint32_t>(want[i]) & 0xffffu;
                        near_ties += std::abs(static_cast<int>(low) - 0x8000) < 0x10000 / 100;
                    }
                }
                detail += fmt::format("{} of {} BF16 values differ", differing, want.size());
                // The camera recipe, run by the host reference, against the same reference values.
                const auto steps = make_camera_recipe(camera, backbone, settings, static_cast<uint32_t>(frame.rows),
                                                      static_cast<uint32_t>(frame.cols));
                const auto from_recipe  = test::run_camera_recipe(frame, steps);
                size_t recipe_differing = from_recipe.size() == want.size() ? 0 : want.size();
                for (size_t i = 0; i < want.size() && i < from_recipe.size(); ++i)
                {
                    recipe_differing +=
                        std::bit_cast<uint16_t>(Eigen::bfloat16(want[i])) != std::bit_cast<uint16_t>(from_recipe[i]);
                }
                detail += fmt::format("; recipe ({} steps) {} differ", steps.size(), recipe_differing);
                if (differing || recipe_differing)
                {
                    throw std::runtime_error(
                        fmt::format("{} ({} one step away, {} of them near-ties)", detail, one_step, near_ties));
                }
                return detail;
            });
        }

        const auto state_norm = make_model_state(sample.state, false, config);
        stage("state", [&] {
            float worst = 0.0f;
            for (size_t i = 0; i < sample.state_norm.size(); ++i)
            {
                worst = std::max(worst, std::abs(state_norm[i] - sample.state_norm[i]));
            }
            if (worst > 1e-6f) { throw std::runtime_error(fmt::format("max |diff| {}", worst)); }
            return fmt::format("max |diff| {:.2e}", worst);
        });

        // Prompt (the tokens themselves need the tokenizer: the device check runs them).
        stage("prompt text", [&] {
            const auto prompt = build_prompt(config.instruction, sample.instruction, state_norm);
            const auto path   = model / "prompt.txt";
            std::ifstream stream(path);
            if (!stream) { throw std::runtime_error(fmt::format("missing {}", path.string())); }
            const std::string expected((std::istreambuf_iterator<char>(stream)), {});
            if (prompt != expected)
            {
                throw std::runtime_error(fmt::format("\"{}\" against \"{}\"", prompt, expected));
            }
            return fmt::format("\"{}\"", prompt);
        });

        // Layout: valid, image and att flags per row.
        std::vector<uint8_t> present;
        for (const auto& image : sample.images) { present.push_back(image.has_value()); }
        const auto layout = make_prefix_layout(config.segments, config.prefix_tokens, present,
                                               static_cast<uint32_t>(sample.tokens.size()), embeds_valid);
        std::vector<uint8_t> valid(layout.valid.begin(), layout.valid.end());
        stage("layout flags", [&] {
            const auto want_valid = flags("valid");
            const auto want_image = flags("image");
            const auto want_att   = flags("att");
            if (want_valid.size() != layout.valid.size() || want_image.size() != layout.valid.size()
                || want_att.size() != layout.valid.size())
            {
                throw std::runtime_error(fmt::format("{} rows against {}", want_valid.size(), layout.valid.size()));
            }
            int32_t cumulative = 0;
            for (size_t row = 0; row < want_valid.size(); ++row)
            {
                cumulative += want_att[row];
                if (layout.valid[row] != want_valid[row] || (want_valid[row] && layout.image[row] != want_image[row])
                    || (want_valid[row] && static_cast<int32_t>(layout.cumulative[row]) != cumulative))
                {
                    throw std::runtime_error(fmt::format("row {}: valid {}/{} image {}/{} cumulative att {}/{}", row,
                                                         layout.valid[row], want_valid[row], layout.image[row],
                                                         want_image[row], layout.cumulative[row], cumulative));
                }
            }
            return fmt::format("{} valid rows, {} image rows", layout.valid_rows,
                               std::count(want_image.begin(), want_image.end(), 1));
        });

        // Prefix mask: the rows of valid queries (padding queries are don't-care).
        stage("prefix mask", [&] {
            const size_t width = config.prefix_tokens;
            std::vector<std::byte> mask(width * width * 2);
            write_prefix_mask(layout, mask, width * 2);
            const auto want = flags("prefix_mask");
            if (want.size() != width * width)
            {
                throw std::runtime_error(fmt::format("{} values against {} x {}", want.size(), width, width));
            }
            size_t differing = 0;
            for (size_t q = 0; q < width; ++q)
            {
                if (!layout.valid[q]) { continue; }
                for (size_t k = 0; k < width; ++k)
                {
                    Eigen::bfloat16 v;
                    std::memcpy(&v, mask.data() + (q * width + k) * 2, 2);
                    differing += (static_cast<float>(v) == 0.0f) != (want[q * width + k] != 0);
                }
            }
            if (differing) { throw std::runtime_error(fmt::format("{} values of valid query rows differ", differing)); }
            return std::string("valid query rows identical");
        });

        // Positions: M-RoPE rows for an M-RoPE backbone, otherwise 1-D positions of the valid rows.
        if (backbone.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope")
        {
            stage("positions (M-RoPE rows)", [&] {
                const auto& rope = backbone.lm_cfg.rope_cfg;
                const auto master =
                    calc_freq_real_imag(backbone.pipeline_cfg.max_num_tokens, rope.rope_scaling.rope_type,
                                        rope.rope_theta, rope.get_rope_dimension_count(LayerType::FullAttention),
                                        backbone.lm_cfg.attn_cfg.get_head_dim(LayerType::FullAttention),
                                        rope.rope_scaling, rope.rope_full_width);
                const auto rows      = make_prefix_mrope(backbone, master, valid, layout.image);
                const auto want_real = model_values<float>(model / "mrope_real.npy");
                const auto want_imag = model_values<float>(model / "mrope_imag.npy");
                // The reference may give every frequency of the head; past the rotary ones it is the identity
                // (cos 1, sin 0), which the engine's table leaves out.
                const size_t dim    = want_real.size() / valid.size();
                const size_t rotary = rows.re.size() / valid.size();
                if (rows.re.size() != rotary * valid.size() || want_real.size() != dim * valid.size()
                    || want_imag.size() != want_real.size() || rotary == 0 || rotary > dim)
                {
                    throw std::runtime_error(fmt::format("{} values against {}", rows.re.size(), want_real.size()));
                }
                float worst     = 0.0f;
                size_t worst_at = 0;
                for (size_t i = 0; i < want_real.size(); ++i)
                {
                    const size_t row = i / dim, column = i % dim;
                    const bool rotated = column < rotary;
                    const float re     = rotated ? static_cast<float>(rows.re[row * rotary + column]) : 1.0f;
                    const float im     = rotated ? static_cast<float>(rows.im[row * rotary + column]) : 0.0f;
                    for (const auto [got, want] : { std::pair { re, want_real[i] }, std::pair { im, want_imag[i] } })
                    {
                        if (std::abs(got - want) > worst)
                        {
                            worst    = std::abs(got - want);
                            worst_at = i;
                        }
                    }
                }
                // The engine's table is BF16, which keeps 8 significant bits: 2^-8 of a value up to 1.
                if (worst > 1.0f / 256)
                {
                    throw std::runtime_error(
                        fmt::format("max |diff| {} at row {} column {}", worst, worst_at / dim, worst_at % dim));
                }
                return fmt::format("max |diff| {:.2e} (BF16 table)", worst);
            });
        }
        else
        {
            stage("positions", [&] {
                const auto got  = make_prefix_positions(valid);
                const auto want = model_values<int32_t>(model / "positions.npy");
                if (want.size() != got.size())
                {
                    throw std::runtime_error(fmt::format("{} rows against {}", want.size(), got.size()));
                }
                // Padding rows are masked out, so only valid rows decide; padding rows are reported.
                size_t differing = 0, padding_differing = 0;
                for (size_t row = 0; row < got.size(); ++row)
                {
                    (layout.valid[row] ? differing : padding_differing) += got[row] != want[row];
                }
                if (differing) { throw std::runtime_error(fmt::format("{} valid rows differ", differing)); }
                return fmt::format("{} valid rows identical; {} padding rows differ", layout.valid_rows,
                                   padding_differing);
            });
        }

        // One stage per mask:<m> an input port binds, at that port's shape (as the request path uploads it).
        std::vector<std::string> masks_done;
        for (const auto& unit : units)
        {
            for (const auto& port : unit.inputs)
            {
                if (port.kind != BindKind::Mask
                    || std::find(masks_done.begin(), masks_done.end(), port.target) != masks_done.end())
                {
                    continue;
                }
                masks_done.push_back(port.target);
                stage(fmt::format("mask {}", port.target), [&] {
                    const auto kind        = find_mask_kind(port.target).value();
                    const uint32_t rows    = has_action_rows(kind) ?
                                                 config.suffix_rows() :
                                                 static_cast<uint32_t>(port.shape[port.shape.size() - 2]);
                    const uint32_t columns = port.shape.back();
                    const auto got =
                        make_head_mask(layout, kind, config.suffix_attention, config.suffix_rows(), rows, columns);
                    const auto want = model_values<float>(model / fmt::format("mask_{}.npy", port.target));
                    if (want.size() != got.size())
                    {
                        throw std::runtime_error(
                            fmt::format("{} values against the port's {} x {}", want.size(), rows, columns));
                    }
                    size_t differing = 0;
                    for (size_t i = 0; i < want.size(); ++i)
                    {
                        differing += (static_cast<float>(got[i]) == 0.0f) != (want[i] == 0.0f);
                    }
                    if (differing)
                    {
                        throw std::runtime_error(fmt::format("{} of {} values differ", differing, want.size()));
                    }
                    return fmt::format("{} x {} identical", rows, columns);
                });
            }
        }

        // Actions: the expected model-coordinate chunk through clip, per-step statistics and relative state.
        stage("actions", [&] {
            const uint32_t dim = config.action_dim;
            std::vector<float> x(static_cast<size_t>(config.horizon) * config.action_lanes, 0.0f);
            for (uint32_t step = 0; step < config.output_horizon; ++step)
            {
                std::copy_n(sample.expected_norm.data() + step * dim, dim,
                            x.data() + static_cast<size_t>(step) * config.action_lanes);
            }
            const auto got =
                postprocess_actions(x, config.output_horizon, config.action_lanes, config, sample.state, false);
            float worst = 0.0f;
            for (size_t i = 0; i < sample.expected.size(); ++i)
            {
                worst = std::max(worst, std::abs(got[i] - sample.expected[i]));
            }
            if (worst > 1e-3f) { throw std::runtime_error(fmt::format("max |diff| {}", worst)); }
            return fmt::format("{} x {}, max |diff| {:.2e}", config.output_horizon, dim, worst);
        });
        std::cout << "REFERENCE " << sample_dir.string() << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    }

    // ---- Recorded episodes of a policy with memory: the memory in the loop, as the request path runs it.

    // The memory's device as the host sees it: the image rows hold the features of the last request frame
    // the vision ran on (every value the frame's step + 1), and the encoder inputs keep what was written.
    struct ReplayDevice final : MemoryDevice
    {
        size_t frame_values = 0;
        float rows_frame    = 0.0f;
        std::array<std::vector<float>, MemoryEncoderInputs::Count> inputs;

        void queue_vision(uint64_t step) { rows_frame = static_cast<float>(step + 1); }
        void read_frame(bool, MemoryFeatures& features) override
        {
            features.assign(frame_values, Eigen::bfloat16 { rows_frame });
        }
        void
        write(MemoryEncoderInputs::Input input, std::span<const float> values, std::span<const uint8_t> rows) override
        {
            test::write_rows(inputs[input], values, rows);
        }
        void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
        {
            write(MemoryEncoderInputs::Mask, test::widen(values), rows);
        }
        void write_anchor_block(size_t block, std::span<const Eigen::bfloat16> values) override
        {
            auto& anchors = inputs[MemoryEncoderInputs::Anchors];
            anchors.resize(std::max(anchors.size(), (block + 1) * values.size()));
            std::transform(values.begin(), values.end(),
                           anchors.begin() + static_cast<std::ptrdiff_t>(block * values.size()),
                           [](Eigen::bfloat16 v) { return static_cast<float>(v); });
        }
    };

    uint16_t bf16_bits(float value)
    {
        return std::bit_cast<uint16_t>(Eigen::bfloat16(value));
    }

    // Replays every recorded episode through the engine's memory stage, loaded as the engine loads it (tables,
    // shapes and dtypes from the package), and compares per step what reaches the device with the compile
    // side's stage values: the five computed inputs value for value in BF16 (the segments within one BF16
    // step, the engine normalizing in its own float order; the mask's closed value is
    // the compiled dtype's lowest), the anchors' frame of every block, the memory's rows against the
    // fixtures, then the request's host stages (check_reference) with the memory's rows in the layout.
    // The vision's features and the encoder need the accelerator: the anchors are checked by frame (every
    // block the engine fills from frame f holds the same values in every step's record, an empty block zero).
    int check_episodes(const std::filesystem::path& root)
    {
        DiskFileProvider files(root);
        const auto config   = load_action_config(files);
        const auto units    = load_units(files);
        const auto document = nlohmann::json::parse(std::ifstream(root / "devkit/vla_config.json"));
        auto backbone       = document.at("backbone").get<VlmConfig>();
        const auto dir      = root / "fixtures";
        const auto fixtures = load_fixtures(dir, config);
        const auto recorded = nlohmann::json::parse(std::ifstream(dir / "fixtures.json"));
        if (!config.memory || fixtures.episodes.empty())
        {
            std::cout << "FAIL the package has no memory or no recorded episodes\n";
            return 1;
        }
        const auto port = [&](std::string_view name) -> const UnitPort* {
            for (const auto& unit : units)
            {
                for (const auto& input : unit.inputs)
                {
                    if (input.kind == BindKind::Input && input.target == name) { return &input; }
                }
            }
            return nullptr;
        };
        const auto mask_port = port(MemoryEncoderInputs::Names[MemoryEncoderInputs::Mask]);
        auto inputs          = load_memory_encoder_inputs(
            config, files, backbone.lm_cfg.hidden_size,
            [&](std::string_view name) -> std::optional<std::vector<uint32_t>> {
                const auto* found = port(name);
                return found ? std::optional(found->shape) : std::nullopt;
            },
            mask_port ? mask_port->dtype : std::string());
        const auto shape = inputs.shape();
        EpisodeMemoryStage stage(config, std::move(inputs));
        ReplayDevice device;
        device.frame_values = static_cast<size_t>(shape.anchor_rows) * shape.anchor_width;
        const size_t block  = device.frame_values;
        const auto closed   = static_cast<float>(std::numeric_limits<Eigen::bfloat16>::lowest());

        int failures           = 0;
        size_t frames_anchored = 0;
        for (const auto& episode : fixtures.episodes)
        {
            // From the records, per frame step of this episode.
            std::map<uint64_t, std::vector<uint16_t>> frame_features;
            stage.clear();
            device.inputs = {};
            for (const size_t index : episode.steps)
            {
                const auto& sample = fixtures.samples[index];
                const auto model   = dir / sample.name / "model";
                ActionRequest request;
                request.history     = sample.history_actions;
                const uint32_t rows = stage.begin(request, device);
                device.queue_vision(stage.update().request_step);
                stage.write_inputs(device, nullptr);
                std::vector<std::string> problems;
                for (const auto& entry : recorded.at("samples"))
                {
                    if (entry.at("id") != sample.name || !entry.contains("embeds_valid")) { continue; }
                    if (entry.at("embeds_valid").get<uint32_t>() != rows)
                    {
                        problems.push_back(
                            fmt::format("{} memory rows, recorded {}", rows, entry.at("embeds_valid").get<uint32_t>()));
                    }
                }
                size_t compared = 0, one_step = 0;
                if (rows > 0)
                {
                    // The engine keeps each event's anchors in place; the records state the slots' layout.
                    const auto layout = test::slot_layout(shape, static_cast<uint32_t>(stage.update().segments.size()),
                                                          device.inputs[MemoryEncoderInputs::Mask],
                                                          device.inputs[MemoryEncoderInputs::Anchors], closed);
                    for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
                    {
                        const auto name = MemoryEncoderInputs::Names[input];
                        const auto want = model_values<float>(model / fmt::format("{}.npy", name));
                        const auto& got = input == MemoryEncoderInputs::Mask    ? layout.mask :
                                          input == MemoryEncoderInputs::Anchors ? layout.anchors :
                                                                                  device.inputs[input];
                        if (got.size() != want.size())
                        {
                            problems.push_back(fmt::format("{}: {} values against {}", name, got.size(), want.size()));
                            continue;
                        }
                        size_t differing = 0;
                        if (input == MemoryEncoderInputs::Anchors)
                        {
                            for (size_t b = 0; b * block < got.size(); ++b)
                            {
                                const auto from = want.begin() + static_cast<std::ptrdiff_t>(b * block);
                                std::vector<uint16_t> bits(block);
                                std::transform(from, from + static_cast<std::ptrdiff_t>(block), bits.begin(),
                                               bf16_bits);
                                if (got[b * block] == 0.0f)
                                {
                                    differing +=
                                        std::any_of(bits.begin(), bits.end(), [](uint16_t v) { return v != 0; });
                                    continue;
                                }
                                const auto frame          = static_cast<uint64_t>(got[b * block]) - 1;
                                const auto [known, added] = frame_features.try_emplace(frame, bits);
                                differing += !added && known->second != bits;
                            }
                        }
                        else
                        {
                            for (size_t i = 0; i < want.size(); ++i)
                            {
                                if (input == MemoryEncoderInputs::Mask)
                                {
                                    const bool open = want[i] == 0.0f;
                                    differing += open ? got[i] != 0.0f : got[i] != closed;
                                }
                                else if (input == MemoryEncoderInputs::Segments)
                                {
                                    // The engine normalizes the executed rows in its own float order: a value
                                    // next to a BF16 rounding boundary may land one BF16 step away.
                                    const int step = std::abs(static_cast<int>(bf16_bits(got[i]))
                                                              - static_cast<int>(bf16_bits(want[i])));
                                    differing += step > 1;
                                    one_step += step == 1;
                                }
                                else { differing += bf16_bits(got[i]) != bf16_bits(want[i]); }
                            }
                        }
                        compared += want.size();
                        if (differing) { problems.push_back(fmt::format("{}: {} values differ", name, differing)); }
                    }
                }
                std::cout << fmt::format("{} {}: step {}, {} events, {} memory rows, {} input values compared ({} "
                                         "segment values one BF16 step away){}\n",
                                         problems.empty() ? "OK  " : "FAIL", sample.name, stage.update().request_step,
                                         stage.update().segments.size(), rows, compared, one_step,
                                         problems.empty() ? "" : ": " + fmt::format("{}", fmt::join(problems, "; ")));
                failures += !problems.empty();
                const std::array<uint32_t, 1> embeds_valid { rows };
                failures += check_reference(root, dir / sample.name, embeds_valid);
                stage.commit(sample.expected);
            }
            frames_anchored += frame_features.size();
        }
        std::cout << fmt::format("EPISODES {} episodes, {} frames anchored, failures={}\n", fixtures.episodes.size(),
                                 frames_anchored, failures);
        return failures ? 1 : 0;
    }


    // ---- The `llima run` check of an action model: gate, report and status on synthetic results.

    void test_policy_check(const std::filesystem::path& root)
    {
        const auto fidelity = compare(std::vector<float> { 1, 0, 0, 1 }, std::vector<float> { 1, 0, 0, 0.5f });
        require(std::abs(fidelity.mean_abs - 0.125) < 1e-12 && fidelity.max_at == 3 && fidelity.cosine < 1.0,
                "compare: mean error, worst index, cosine");
        require_throws<std::invalid_argument>([] { (void) compare(std::vector<float> { 1 }, std::vector<float> {}); },
                                              "Actions of different lengths were compared");
        // A zero chunk matches only another zero chunk, as in the compiler's fidelity report.
        const std::vector<float> zeros(4, 0.0f), one { 1, 0, 0, 0 };
        require(compare(zeros, zeros).cosine == 1.0 && compare(zeros, one).cosine == 0.0
                    && compare(one, zeros).cosine == 0.0,
                "compare: zero chunks");

        const FixtureEnvelope bar { "A_BF16_W_INT8", true, true, 0.995, 0.03 };
        const FixtureResult still { "s00", compare(zeros, zeros), compare(zeros, zeros) };
        require(judge(std::span(&still, 1), bar).within, "judge: a zero chunk that matches meets the bar");
        const auto result = [](const char* name, double cosine, double mean_abs) {
            return FixtureResult { name, { 0.9, 0.5, 1.0, 0 }, { cosine, mean_abs, 0.1, 0 } };
        };
        // The mean decides: one request below the bar does not fail the build.
        PolicyReport report { bar,
                              { result("s00", 0.999, 0.01), result("s01", 0.993, 0.02) },
                              {},
                              { 20, 309.2, 312, 1, 2 } };
        report.verdict = judge(report.results, bar);
        require(report.verdict.within && std::abs(report.verdict.cosine - 0.996) < 1e-12
                    && report.verdict.robot_mean_abs == 0.5 && check_status(report) == CheckPassed,
                "judge: the mean over the requests meets the bar");
        const auto pass = format_report(report);
        for (const char* line :
             { "DevKit actions against the floating-point policy on 2 recorded requests\n",
               "Precision A_BF16_W_INT8, compared in normalized action units\n", "s01          0.99300      0.02000\n",
               "mean         0.99600      0.01500\n", "bar         >= 0.995      <= 0.03\n", "mean error 0.50000\n",
               "Latency p50 309.2 ms, p90 312.0 ms (20 requests after 1 warm-up)\nPASS\n" })
        {
            require(pass.find(line) != std::string::npos, "pass report lacks: " + std::string(line) + pass);
        }

        report.results[1] = result("s01", 0.980, 0.04);
        report.verdict    = judge(report.results, bar);
        const auto fail   = format_report(report);
        require(!report.verdict.within && check_status(report) == CheckFailed
                    && fail.find("FAIL: mean cosine 0.98950 is below the bar 0.995\n") != std::string::npos
                    && fail.find("FAIL: mean error 0.03000") == std::string::npos
                    && fail.find("Raise the precision") != std::string::npos && fail.find("PASS") == std::string::npos,
                "fail report: " + fail);

        // A package without a bar reports only.
        report.envelope     = { "A_BF16_W_INT4", false, true, 0.0, 0.0 };
        const auto reported = format_report(report);
        require(check_status(report) == CheckPassed && reported.find("REPORT ONLY") != std::string::npos
                    && reported.find("\nbar ") == std::string::npos && reported.find("FAIL") == std::string::npos,
                "report only: " + reported);

        // The bar comes from fixtures.json: a gated envelope without one is refused.
        ActionConfig config;
        config.cameras.clear();
        const auto dir = root / "policy_fixtures";
        std::filesystem::create_directories(dir);
        write_json(dir / "fixtures.json",
                   { { "envelope", { { "precision", "BF16" }, { "gate", true }, { "min_cosine", 0.999 } } },
                     { "samples", nlohmann::ordered_json::array() } });
        require_throws<std::exception>([&] { (void) load_fixtures(dir, config); },
                                       "A gated envelope without max_mean_abs was accepted");
        write_json(dir / "fixtures.json",
                   { { "envelope", { { "gate", false } } }, { "samples", nlohmann::ordered_json::array() } });
        require_throws<std::runtime_error>([&] { (void) load_fixtures(dir, config); },
                                           "Fixtures without samples were accepted");
    }

    // ---- A package directory holds one model: every loader (language, action, Whisper) runs
    // check_one_model before it reads a configuration, and refuses two.

    void test_one_model_per_package(const std::filesystem::path& root)
    {
        const auto dir = root / "two_models";
        write_json(dir / "devkit/vla_config.json", nlohmann::ordered_json::object());
        DiskFileProvider files(dir);
        check_one_model(files);
        const auto refusal = [&]() -> std::string {
            try
            {
                check_one_model(files);
            }
            catch (const std::exception& error)
            {
                return error.what();
            }
            return "";
        };
        for (const auto* other : { "devkit/vlm_config.json", "devkit/whisper_config.json" })
        {
            write_json(dir / other, nlohmann::ordered_json::object());
            const auto message = refusal();
            require(message.find("devkit/vla_config.json") != std::string::npos
                        && message.find(other) != std::string::npos
                        && message.find("a package directory holds one model") != std::string::npos,
                    fmt::format("A package with {} and devkit/vla_config.json was accepted: '{}'", other, message));
            std::filesystem::remove(dir / other);
        }
    }

} // namespace

int main(int argc, char** argv)
{
    // `--platform <built> <manifest>`: the platform release the runtime is compiled with must be
    // deps/manifest.json's platform-version, MAJOR.MINOR.PATCH. An empty or stale value would refuse
    // every model at load with a version error.
    if (argc == 4 && std::string_view(argv[1]) == "--platform")
    {
        try
        {
            const std::string built = argv[2];
            const auto manifest     = nlohmann::json::parse(std::ifstream(argv[3]));
            const auto expected     = manifest.at("platform-version").get<std::string>();
            unsigned major = 0, minor = 0, patch = 0;
            char end = 0;
            if (std::sscanf(built.c_str(), "%u.%u.%u%c", &major, &minor, &patch, &end) != 3)
            {
                throw std::runtime_error(
                    fmt::format("the runtime's platform version \"{}\" is not MAJOR.MINOR.PATCH", built));
            }
            if (built != expected)
            {
                throw std::runtime_error(
                    fmt::format("the runtime is built for platform {}, {} says {}", built, argv[3], expected));
            }
            std::cout << "PLATFORM " << built << " result=PASS\n";
            return 0;
        }
        catch (const std::exception& error)
        {
            std::cerr << "PLATFORM result=FAIL: " << error.what() << '\n';
            return 1;
        }
    }
    // `--reference <model dir> <fixture sample dir>`: the host stages against the float model's values the
    // compile wrote into the fixture.
    if (argc == 4 && std::string_view(argv[1]) == "--reference") { return check_reference(argv[2], argv[3]); }
    // `--episodes <model dir>`: the recorded episodes of a policy with memory, the memory in the loop.
    if (argc == 3 && std::string_view(argv[1]) == "--episodes") { return check_episodes(argv[2]); }
    // `--flow-source <worked_cases.json>`: the flow source's host math against the compile side's cases.
    if (argc == 3 && std::string_view(argv[1]) == "--flow-source") { return check_flow_source(argv[2]); }
    // `--golden <dir>`: the compile side's golden package, parsed and validated like a real one.
    if (argc == 3 && std::string_view(argv[1]) == "--golden")
    {
        // A missing golden directory is a failure, never a skip: the test must not pass by not running.
        if (!std::filesystem::is_regular_file(std::filesystem::path(argv[2]) / "devkit/vla_config.json"))
        {
            std::cerr << "FAIL golden package not found: " << argv[2]
                      << "/devkit/vla_config.json is missing (tests/data/action comes from the compile side)\n";
            return 1;
        }
        return check_package(argv[2], std::nullopt, true);
    }
    // With a directory argument, check that compiled package instead of the unit tests.
    if (argc > 1)
    {
        return check_package(argv[1], argc > 2 ? std::optional<std::filesystem::path>(argv[2]) : std::nullopt);
    }
    const auto root = std::filesystem::temp_directory_path() / "sima_lmm_action_host_test";
    try
    {
        std::filesystem::remove_all(root);
        test_prefix_layout();
        test_masks();
        test_mrope();
        test_prompt();
        test_numerics();
        test_postprocess();
        test_units();
        test_mixed_prefix();
        test_memory_slot();
        test_rope_width_compat();
        test_config(root);
        test_camera_recipes(root);
        test_check_request();
        test_policy_check(root);
        test_one_model_per_package(root);
        std::filesystem::remove_all(root);
        std::cout << "ACTION_HOST result=PASS\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
