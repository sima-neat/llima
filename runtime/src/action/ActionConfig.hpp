#pragma once

// Private action-model package description: devkit/vla_config.json, devkit/policy_contract.json and
// devkit/units.json. Parsing validates what the engine relies on and names the offending field.
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "FileProvider.hpp"

namespace simaai::llima::action
{

    // One run of prefix rows (make_att_2d_masks semantics: a row sees every non-padding row
    // whose cumulative `att` is not larger than its own).
    struct PrefixSegment
    {
        enum class Kind
        {
            Image,
            Language,
            State,
            Constant,
            // Rows a request unit writes (its output binds backbone:input_embeds at the segment's first row).
            // A host component gives the valid count per request, counted from the END of the segment; the
            // rows before them are masked leading padding and the unit does not run when none is valid.
            Embeds
        };
        Kind kind;
        uint32_t slot = 0; // Camera index of an image segment ("slot", or the camera "key").
        std::string key;   // Camera or state key; the writer part of an embeds segment.
        uint32_t rows      = 0;
        uint8_t att        = 0;
        bool always_masked = false;
        std::vector<uint32_t> tokens; // Constant segments: the token IDs whose embeddings fill the rows.
    };

    // Per-step constant fed to a unit port, one row per integration step.
    struct StepTable
    {
        std::string name;
        std::string file;
        std::vector<size_t> shape;
    };

    enum class SuffixAttention
    {
        Bidirectional,
        Causal
    };

    // Fixed-step flow-matching integration.
    struct Integrator
    {
        uint32_t num_steps = 0;
        float t_start      = 0.0f;
        float dt           = 0.0f; // Signed: x += dt * v.
    };

    // How one camera image becomes encoder input.
    struct CameraSpec
    {
        std::string key;
        uint32_t height = 0;
        uint32_t width  = 0;
        bool optional   = false;
        // How a frame reaches the encoder size: a plain resize, resize keeping the aspect ratio and
        // padding (openpi/LeRobot), or the shortest edge to `shortest_edge`, a centre crop of
        // `crop_fraction`, and the shortest edge again (frames must be source_height x source_width).
        enum class Resize
        {
            Resize,
            ResizeWithPad,
            ShortestEdgeCrop
        } resize          = Resize::ResizeWithPad;
        bool pad_left_top = false; // Padding on the left and the top (padding "left_top"); else centre.
        enum class Interpolation
        {
            Bilinear,
            Bicubic,
            Area
        } interpolation        = Interpolation::Bilinear;
        uint32_t shortest_edge = 0;
        std::optional<double> crop_fraction; // Absent: no crop.
        bool letter_box        = false;
        uint32_t source_height = 0; // The frame size the model was compiled for (0: any).
        uint32_t source_width  = 0;
        // Whether frames must be source_height x source_width: only shortest_edge_crop is defined for one size.
        [[nodiscard]] bool fixed_source_size() const { return resize == Resize::ShortestEdgeCrop; }
        // The encoder's input: pixels (none), patches in merge groups (`qwen`), or raster patches of patch_size
        // (`siglip2`).
        enum class Patchify
        {
            None,
            Qwen,
            Siglip2
        } patchify          = Patchify::None;
        uint32_t patch_size = 0; // The contract's patch_size (0: not given); checked against the encoder's.
        // The resize to the encoder size before patchify: torchvision's uint8 antialiased bicubic or Pillow's.
        enum class EncoderResize
        {
            None,
            TorchBicubic,
            PillowBicubic
        } encoder_resize = EncoderResize::None;
        std::vector<double> mean; // Applied after scaling to [0, 1] ...
        std::vector<double> std;
        std::optional<std::pair<double, double>> range; // ... or a linear map of [0, 1] onto this range.
    };

    enum class NormalizationMode
    {
        Identity,
        MeanStd,
        MinMax,
        Quantiles
    };

    // Statistics for one concatenated vector (state or action).
    struct Normalization
    {
        NormalizationMode mode = NormalizationMode::Identity;
        // MeanStd: x' = (x - mean) / (std + epsilon).
        std::vector<float> mean;
        std::vector<float> std;
        // MinMax (min, max) and Quantiles (q01, q99): x' = 2 (x - low) / (high - low) - 1, with epsilon
        // for a zero spread.
        std::vector<float> low;
        std::vector<float> high;
        // Range modes, optional (empty when the contract has no no_range): per value, a dimension
        // without a range (min == max). It normalizes to 0 and unnormalizes to low exactly; the others
        // then all have high != low and need no epsilon.
        std::vector<uint8_t> no_range;
        float epsilon = 1e-8f;
        // Rows of statistics: 1, or one row per returned action step (row-major [rows, dimensions]).
        uint32_t rows = 1;
    };

    struct InstructionSpec
    {
        std::string tokenizer = "devkit/tokenizer.json";
        uint32_t max_tokens   = 0;
        std::string template_text; // "{task}" and "{state}" placeholders; empty = the task alone.
        uint32_t state_bins = 0;   // Non-zero writes the normalized state as bin indices into {state}.
        std::pair<float, float> state_range { -1.0f, 1.0f }; // Range the bins divide.
        std::string default_text;                            // Used when the request's instruction is empty.
        // clean_text, in this order: strip surrounding whitespace, lowercase, keep only letters, digits,
        // whitespace and '_' (keep: alnum_space_underscore), then the replacements. lower and keep follow
        // Python's ASCII rules and refuse an instruction with other characters.
        bool strip      = false;
        bool lower      = false;
        bool keep_alnum = false;
        std::vector<std::pair<std::string, std::string>> replacements;
        bool append_newline = false;
        bool add_bos        = true;
        // A prompt longer than max_tokens: cut on the right or the left (the BOS stays), or refuse (none).
        enum class Truncation
        {
            Right,
            Left,
            None
        } truncation = Truncation::Right;
    };

    // The event rule of a policy with an episode memory (policy_contract memory); see action/EpisodeMemory.hpp.
    struct EventRule
    {
        uint32_t window           = 0;     // Executed steps the rule looks at: the most recent ones.
        float threshold           = 0.0f;  // An action change (Euclidean, normalized) above this closes an event.
        uint32_t max_segment      = 0;     // A segment of this many steps closes an event.
        uint32_t min_gap          = 0;     // Steps after a close before the next one.
        bool live_tail            = false; // The last executed step always closes an event.
        uint32_t max_events       = 0;     // Most recent events kept.
        uint32_t tokens_per_event = 0;
        uint32_t max_age          = 0; // Rows of the age table (0: as the table has).
    };

    // Where the flow starts (vla_config.json "flow_source"; absent: normal). TemplateMixture: the leading
    // `lanes` lanes start around a mean trajectory chosen from K templates, each a per-step distance, yaw
    // and height. A prior unit's logits pick the template and its two coefficients shape it; the `length_yaw`
    // mean scales the template in length (distance and height times a length, capped) and turns it in yaw
    // (every step's yaw shifted evenly so the total yaw is a capped angle), then takes each step's planar
    // components from its distance and yaw (cos, sin) and its height as the third, normalized to the action
    // range. The template's Cholesky factor shapes the draws around that mean (flow_start).
    struct FlowSource
    {
        enum class Type
        {
            Normal,
            TemplateMixture
        } type                      = Type::Normal;
        uint32_t components         = 0;
        uint32_t lanes              = 0;
        float noise_scale           = 0.0f;
        float max_normalized_length = 0.0f;
        float max_abs_yaw           = 0.0f;
        // FP32 tables, row-major: logit_shift [K], length_scale [], action_min/max [lanes],
        // template_distance/yaw/z [K, horizon], noise_cholesky [K, horizon * lanes, horizon * lanes].
        std::vector<float> logit_shift;
        float length_scale = 0.0f;
        std::vector<float> action_min;
        std::vector<float> action_max;
        std::vector<float> template_distance;
        std::vector<float> template_yaw;
        std::vector<float> template_z;
        std::vector<float> noise_cholesky;
    };
    // The prior unit's outputs a template mixture reads: [K] logits and [K, 2] (length, yaw) coefficients.
    inline constexpr const char* SourceLogitsBuffer       = "source_logits";
    inline constexpr const char* SourceCoefficientsBuffer = "source_coefficients";

    // policy_contract.json actions.stop: after unnormalization, a step whose `lane` value is greater than
    // `threshold` gets zero in `zero_lanes` (the stop value itself is kept).
    struct StopRule
    {
        uint32_t lane   = 0;
        float threshold = 0.0f;
        std::vector<uint32_t> zero_lanes;
    };

    struct ActionConfig
    {
        std::string family;
        std::string model_type;
        // Compile-time versions; the runtime refuses packages built for another LLiMa release.
        std::string llima_version;
        std::string platform_version;

        uint16_t prefix_tokens = 0; // Compiled prefix width (one input group).
        uint32_t prefix_rows   = 0; // Rows the segments cover; the rest is padding.
        std::vector<PrefixSegment> segments;

        uint32_t horizon        = 0; // Action rows the head computes (head.horizon).
        uint32_t output_horizon = 0; // Leading rows returned (policy_contract actions.horizon).
        uint32_t action_lanes   = 0;
        uint32_t state_lanes    = 0;
        // head.suffix_state_lanes: the head's suffix is [state row ; horizon action rows]; 0 = no state row.
        uint32_t suffix_state_lanes = 0;
        // Query rows of the head's suffix (joint and cross masks): the action rows plus the state row if any.
        uint32_t suffix_rows() const { return horizon + (suffix_state_lanes ? 1u : 0u); }
        SuffixAttention suffix_attention = SuffixAttention::Bidirectional;
        Integrator integrator;
        std::vector<StepTable> step_tables;

        std::vector<CameraSpec> cameras;
        std::vector<std::string> state_keys;
        uint32_t state_dim  = 0;
        uint32_t action_dim = 0;
        // Per action dimension: the raw state index to add, or -1 for an absolute dimension. Empty = absolute.
        std::vector<int32_t> relative_state_index;
        Normalization state_normalization;
        Normalization action_normalization;
        // Bounds of the normalized coordinate space (policy_contract normalization.clip), applied to the
        // normalized state on input and to the normalized actions on output.
        std::optional<std::pair<float, float>> clip;
        InstructionSpec instruction;
        std::optional<EventRule> memory; // Present for a policy whose requests build an episode memory.
        FlowSource flow_source;
        std::optional<StopRule> stop;
    };

    ActionConfig load_action_config(FileProvider& files);
    // Refuses a package that does not name, or was compiled for another, LLiMa or platform release
    // (major.minor).
    void check_versions(const ActionConfig& config, std::string_view llima, std::string_view platform);

    // A shortest_edge_crop camera's height x width must be the vision graph's input size, and a camera's
    // patch_size the encoder's.
    void check_camera_sizes(const ActionConfig& config,
                            uint32_t encoder_height,
                            uint32_t encoder_width,
                            uint32_t encoder_patch);

    // What a unit port binds (units.json "bind": "<kind>:<target>"):
    //   backbone:<buffer>  a buffer of the prefix language model (cache_key_l{i}, cache_val_l{i},
    //                      global_freq_real/imag, prefix_hidden, input_embeds)
    //   buffer:<name>      a device buffer an output produces for later units; buffer:velocity is the
    //                      step result the host integrates
    //   table:<name>       row `step` of a step table (vla_config.json step_tables)
    //   input:state        the normalized state, zero padded
    //   input:actions      the action sample x of the step
    //   input:<name>       an input a host component of the policy fills per request (it declares the name)
    //   mask:joint|cross   the action queries' mask over [prefix | actions] or over the prefix
    enum class BindKind
    {
        Backbone,
        Buffer,
        Table,
        State,
        Actions,
        Input,
        Mask
    };

    // The action queries' attention mask a mask:<name> port takes.
    enum class MaskKind
    {
        Joint, // mask:joint, the action queries over [prefix | actions]
        Cross, // mask:cross, the action queries over the prefix
        Valid, // mask:valid, every valid prefix token (any number of identical rows)
        Image, // mask:image, valid image tokens of the prefix
        Text   // mask:text, valid prefix tokens that are not image tokens
    };
    // The mask kind a mask:<name> binding names, or nothing for an unknown name.
    std::optional<MaskKind> find_mask_kind(std::string_view name);
    // Joint and cross masks have one row per action token; prefix-token masks any number of rows.
    [[nodiscard]] inline bool has_action_rows(MaskKind kind)
    {
        return kind == MaskKind::Joint || kind == MaskKind::Cross;
    }

    // One port of a compiled unit, in MLA port order.
    struct UnitPort
    {
        std::string name;
        std::string dtype;
        std::vector<uint32_t> shape;      // Logical shape.
        std::vector<uint32_t> dram_shape; // DRAM shape; the logical shape when units.json gives none.
        bool explicit_dram_shape = false;
        std::string bind;
        BindKind kind = BindKind::Buffer;
        std::string target;
        // "begin": a list with one entry per dimension, or one value that offsets the row (second
        // to last) dimension of the bound buffer. Entries are numbers or "prefix_valid".
        std::vector<std::string> begin;
        bool begin_is_row = false;
    };

    enum class UnitPhase
    {
        Request,
        Step
    };

    struct Unit
    {
        std::string name;
        std::string elf;
        UnitPhase phase = UnitPhase::Step;
        std::vector<UnitPort> inputs;
        std::vector<UnitPort> outputs;
        // A request unit that writes a backbone buffer (a state row of the prefix) runs before the prefix.
        bool writes_prefix = false;
    };

    // Units in file order; bindings are checked for syntax.
    std::vector<Unit> load_units(FileProvider& files);

    // Offsets of a port in its buffer, in the buffer's rank, and the dimension prefix_valid is added to.
    // A port's size in MLA memory: its dram_shape (the shape when absent) with rows padded to 16 bytes.
    size_t mla_port_bytes(const UnitPort& port);

    // The begin entry that moves with the request's prefix:
    //   prefix_valid          the number of valid prefix rows
    //   prefix_valid-<n>      n rows before the end of the valid rows (the last valid row + 1 - n); for a
    //                         prefix whose language segment is last
    //   prefix_next_position  the RoPE position after the last valid row (M-RoPE: as the prefix numbers it)
    enum class PrefixOrigin
    {
        Valid,
        End,
        NextPosition
    };
    struct PortOffsets
    {
        std::vector<uint32_t> begin;
        std::optional<size_t> prefix_valid_dim; // The dimension the moving entry offsets.
        PrefixOrigin origin = PrefixOrigin::Valid;
        uint32_t before_end = 0; // prefix_valid-<n>: n.
    };
    PortOffsets resolve_begin(const UnitPort& port, size_t rank, std::string_view where);

    // Shape of a backbone buffer, or nothing when the prefix model defines no such buffer.
    using BackboneShapeLookup = std::function<std::optional<std::vector<size_t>>(const std::string&)>;
    // Checks every binding against the configuration and the backbone, and that each device buffer
    // is written before it is read. `host_inputs`: the input:<name> ports the policy's host components
    // fill. Throws std::runtime_error naming the unit and port.
    void validate_units(const ActionConfig& config,
                        const std::vector<Unit>& units,
                        const BackboneShapeLookup& backbone,
                        std::span<const std::string_view> host_inputs = {});

} // namespace simaai::llima::action
