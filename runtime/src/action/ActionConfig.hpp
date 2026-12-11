#pragma once

// Private action-model package description: devkit/vla_config.json, devkit/policy_contract.json and
// devkit/units.json. Parsing validates what the engine relies on and names the offending field.
#include <cstdint>
#include <functional>
#include <optional>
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
            Constant
        };
        Kind kind;
        uint32_t slot = 0; // Camera index of an image segment ("slot", or the camera "key").
        std::string key;   // Camera or state key.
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
        // padding (openpi/LeRobot), or GR00T's shortest edge to `shortest_edge`, a centre crop of
        // `crop_fraction`, and the shortest edge again (frames must be source_height x source_width).
        enum class Resize
        {
            Resize,
            ResizeWithPad,
            ShortestEdgeCrop
        } resize          = Resize::ResizeWithPad;
        bool pad_left_top = false; // Padding on the left and the top (SmolVLA, padding "left_top"); else centre.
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
        // The encoder's input: pixels (none), Qwen-VL patches, or SigLIP2 raster patches of patch_size.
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

    // The event rule of a policy with a flight memory (policy_contract memory); see action/FlightMemory.hpp.
    struct EventRule
    {
        uint32_t window           = 0;     // Executed steps the rule looks at: the most recent ones.
        float threshold           = 0.0f;  // An action change (Euclidean, normalized) above this closes an event.
        uint32_t max_segment      = 0;     // A segment of this many steps closes an event.
        uint32_t min_gap          = 0;     // Steps after a close before the next one.
        bool live_tail            = false; // The last executed step always closes an event.
        uint32_t max_events       = 0;     // Most recent events kept.
        uint32_t tokens_per_event = 0;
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

        uint32_t horizon                 = 0; // Action rows the head computes (head.horizon).
        uint32_t output_horizon          = 0; // Leading rows returned (policy_contract actions.horizon).
        uint32_t action_lanes            = 0;
        uint32_t state_lanes             = 0;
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
        std::optional<EventRule> memory; // Present for a policy whose requests build a flight memory.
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
    //   mask:joint|cross   the action queries' mask over [prefix | actions] or over the prefix
    enum class BindKind
    {
        Backbone,
        Buffer,
        Table,
        State,
        Actions,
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

    struct PortOffsets
    {
        std::vector<uint32_t> begin;
        std::optional<size_t> prefix_valid_dim;
    };
    PortOffsets resolve_begin(const UnitPort& port, size_t rank, std::string_view where);

    // Shape of a backbone buffer, or nothing when the prefix model defines no such buffer.
    using BackboneShapeLookup = std::function<std::optional<std::vector<size_t>>(const std::string&)>;
    // Checks every binding against the configuration and the backbone, and that each device buffer
    // is written before it is read. Throws std::runtime_error naming the unit and port.
    void
    validate_units(const ActionConfig& config, const std::vector<Unit>& units, const BackboneShapeLookup& backbone);

} // namespace simaai::llima::action
