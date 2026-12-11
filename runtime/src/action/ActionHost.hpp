#pragma once

// Host (A65) steps of an action model that do not touch the accelerator.
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Core>

#include "ActionModel.hpp"
#include "action/ActionConfig.hpp"

namespace simaai::llima::action
{

    // Additive attention-mask values, as the compiled cache programs expect them.
    // MaskHidden must stay finite: a padding or absent-camera query row may hide every key, and with
    // -inf its softmax would be NaN, which the next layer would carry into that row's K/V. A finite
    // lowest gives such a row uniform weights instead; every valid row sees at least itself.
    inline const Eigen::bfloat16 MaskVisible = Eigen::bfloat16 { 0.0f };
    inline const Eigen::bfloat16 MaskHidden  = std::numeric_limits<Eigen::bfloat16>::lowest();

    std::vector<float> normalize(std::span<const float> values, const Normalization& normalization);
    void normalize_in_place(std::span<float> values, const Normalization& normalization);
    // `row` selects the statistics row of per-step statistics; it is ignored for one row.
    void unnormalize(std::span<float> values, const Normalization& normalization, size_t row = 0);
    void clip(std::span<float> values, const std::optional<std::pair<float, float>>& bounds);

    // Refuses a tokenizer whose IDs do not cover the embedding table: more tokens than rows, or fewer
    // than the rows minus the table's alignment padding (a failed conversion leaves a few tokens).
    void check_tokenizer_vocabulary(size_t tokenizer_tokens, size_t embedding_rows);

    // Fits tokenized prompt IDs (BOS first when spec.add_bos) into spec.max_tokens as in training: the
    // BOS stays and content tokens are cut on spec.truncation's side; Truncation::None refuses a longer
    // prompt with std::invalid_argument. Returns whether tokens were dropped.
    bool fit_instruction_tokens(std::vector<uint32_t>& ids, const InstructionSpec& spec);

    // Instruction text with the task and, when configured, the state bins.
    std::string
    build_prompt(const InstructionSpec& spec, std::string_view instruction, std::span<const float> normalized_state);

    // Per-row validity and attention groups of one prefix, padded to the compiled group width.
    struct PrefixLayout
    {
        std::vector<uint8_t> valid;       // 1 for rows that carry data.
        std::vector<uint32_t> cumulative; // Cumulative `att` of each row.
        std::vector<uint8_t> image;       // 1 for rows of image segments.
        uint32_t valid_rows = 0;
        // Per embeds segment, in segment order: its valid rows, counted from the end of the segment.
        std::vector<uint32_t> embeds_valid;
        // Set only for packages that bind them (begin prefix_valid-<n>, prefix_next_position): the last
        // valid row + 1, and the RoPE position after it.
        uint32_t valid_end     = 0;
        uint32_t next_position = 0;
    };
    // `present[slot]` says whether camera `slot` has an image; `language_valid` counts the real tokens;
    // `embeds_valid` gives each embeds segment's valid rows (counted from its end; empty: none valid).
    PrefixLayout make_prefix_layout(std::span<const PrefixSegment> segments,
                                    uint32_t width,
                                    std::span<const uint8_t> present,
                                    uint32_t language_valid,
                                    std::span<const uint32_t> embeds_valid = {});
    // The unit writing embeds segment `index` (in segment order) runs only when the segment has valid rows.
    [[nodiscard]] inline bool embeds_written(const PrefixLayout& layout, size_t index)
    {
        return index < layout.embeds_valid.size() && layout.embeds_valid[index] > 0;
    }
    // make_att_2d_masks over the rows: row i sees row j when j is valid and cum[j] <= cum[i]. Padding
    // rows are not masked as queries.
    // Writes the [width, width] mask into `out`, one row every `row_bytes` (at least width BF16 values;
    // MLA rows are padded to 16 bytes). Rows with equal cumulative `att` are identical, so each
    // distinct row is built once and copied.
    void write_prefix_mask(const PrefixLayout& layout, std::span<std::byte> out, size_t row_bytes);

    // The last valid row + 1 (0 when no row is valid).
    uint32_t find_valid_end(const PrefixLayout& layout);
    // Per-row flags of a linear-attention layer: 1 for valid rows, 0 for padding, `rows` values (rows past
    // the layout are padding).
    std::vector<Eigen::bfloat16> make_valid_flags(const PrefixLayout& layout, size_t rows);
    // A prefix read from the end of its valid rows, run by linear-attention layers, or with an embeds
    // segment needs its valid rows contiguous in every request: the language segment last (the reference's
    // order), an embeds segment only first (its padding leads), no always-masked segment and no optional
    // camera; throws naming the field otherwise.
    void check_language_last(const ActionConfig& config);

    // x0 of a template-mixture flow source, FP32 operation for operation as the package's statement of it
    // (steps 1-7): `x` holds the request's draws [horizon, lanes] on entry and x0 on return; `logits`
    // [K] and `coefficients` [K, 2] are the prior unit's outputs. Returns the template (the first
    // maximum of logits + logit_shift).
    uint32_t flow_start(const FlowSource& source,
                        std::span<const float> logits,
                        std::span<const float> coefficients,
                        std::span<float> x,
                        uint32_t horizon,
                        uint32_t lanes);
    // A float32 sum in NumPy's order (pairwise_sum: eight running sums for eight values or more).
    float numpy_sum(std::span<const float> values);
    // actions.stop on unnormalized actions [rows, dim]: a row whose stop lane is greater than the threshold
    // gets zero in the zero lanes.
    void apply_stop_rule(std::span<float> actions, uint32_t rows, uint32_t dim, const StopRule& rule);

    // A head's mask, [rows, columns]. Joint: the action queries over [prefix | horizon actions] (rows =
    // horizon). Cross: the action queries over the prefix. Valid, image, text: the prefix tokens a
    // head may see, the same in every row. Columns past the prefix are hidden, except joint's last
    // `horizon` columns.
    std::vector<Eigen::bfloat16> make_head_mask(const PrefixLayout& layout,
                                                MaskKind kind,
                                                SuffixAttention attention,
                                                uint32_t horizon,
                                                uint32_t rows,
                                                uint32_t columns);
    // Writes `values` ([rows, columns] BF16) into `out`, one row every `row_bytes` (MLA rows are padded
    // to 16 bytes, so a width that is not a multiple of 8 leaves a gap after each row).
    void write_mask_rows(std::span<const Eigen::bfloat16> values,
                         uint32_t columns,
                         std::span<std::byte> out,
                         size_t row_bytes);

    // Round to nearest even; throws NonFiniteActionError naming `what` on a non-finite value.
    void encode_bf16(std::span<const float> values, std::span<Eigen::bfloat16> out, std::string_view what);
    void decode_bf16(std::span<const Eigen::bfloat16> values, std::span<float> out, std::string_view what);

    // x += dt * v
    void euler_step(std::span<float> x, std::span<const float> velocity, float dt);

    // The state the model is fed: normalized unless it already is (model coordinates), then clipped to
    // normalization.clip in both cases.
    // What a caller prepares for `camera`: the encoder input (`shape` of BF16, `bytes`) and the frame size the
    // camera accepts (0 x 0: any).
    CameraInput make_camera_input(const CameraSpec& camera, std::vector<uint32_t> shape, uint64_t bytes);

    // Refuses a request that does not match the compiled model (std::invalid_argument naming the camera or
    // field): per camera at most one of an image and a prepared input, a required camera has one, a prepared
    // input has the camera's encoder-input size and an aligned offset, state, tokens and noise sizes. `mrope`:
    // the backbone's positions need every camera.
    // A history is accepted by a policy with a memory only: one finite action per executed step.
    void check_history(std::span<const float> history, const ActionConfig& config);

    void check_request(const ActionRequest& request,
                       const ActionConfig& config,
                       std::span<const CameraInput> camera_inputs,
                       bool mrope);

    std::vector<float>
    make_model_state(std::span<const float> state, bool model_coordinates, const ActionConfig& config);

    // The first `horizon` rows of the normalized sample x [rows, lanes] as robot actions [horizon, action_dim].
    // Robot actions get actions.stop; model coordinates are only clipped.
    std::vector<float> postprocess_actions(std::span<const float> x,
                                           uint32_t horizon,
                                           uint32_t lanes,
                                           const ActionConfig& config,
                                           std::span<const float> raw_state,
                                           bool model_coordinates);

} // namespace simaai::llima::action
