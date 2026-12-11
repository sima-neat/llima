#pragma once
// The episode memory in a policy's request path: the episode so far (EpisodeMemory), the vision features of
// the frames its events are anchored at, and the memory encoder's inputs (MemoryEncoderInputs). Built at load
// for a policy with memory only; a policy without memory has none and its requests do nothing of this.
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "ActionModel.hpp"
#include "FileProvider.hpp"
#include "action/ActionConfig.hpp"
#include "action/EpisodeMemory.hpp"
#include "action/MemoryEncoderInputs.hpp"

namespace simaai::llima::action
{

    // What the memory needs from the accelerator; the engine implements it over its device buffers.
    class MemoryDevice
    {
    public:

        virtual ~MemoryDevice() = default;
        // Reads the vision features of the frame the prefix's image rows hold into `features`, resized to
        // them. `run_queued`: the request's vision is queued and runs first.
        virtual void read_frame(bool run_queued, MemoryFeatures& features) = 0;
        // Writes the rows of an input (along its last dimension) flagged in `rows`; `values` is all of it.
        virtual void
        write(MemoryEncoderInputs::Input input, std::span<const float> values, std::span<const uint8_t> rows) = 0;
        // The rows of the mask (BF16, see MemoryEncoderInputs::mask) flagged in `rows`; `values` is all of it.
        virtual void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) = 0;
        // One anchor block (one frame position: two per slot) of memory_anchors.
        virtual void write_anchor_block(size_t block, std::span<const Eigen::bfloat16> values) = 0;
    };

    // Host times of the memory in one request (profile mode); -1: that part did not run.
    struct MemoryTiming
    {
        double read_ms   = -1; // Reading the request frame's features, including the queue run before it.
        double build_ms  = -1;
        double upload_ms = -1;
        // Of upload_ms, per input (in MemoryEncoderInputs::Input order; the anchors: every block written); 0:
        // not written.
        std::array<double, MemoryEncoderInputs::Count> input_ms {};
    };

    class EpisodeMemoryStage
    {
    public:

        EpisodeMemoryStage(const ActionConfig& config, MemoryEncoderInputs inputs);

        // Before the request's vision is queued: the request's view of the episode. The executed rows are the
        // request's history or, without one, the previous answer. Every anchor is the nearest request frame
        // the memory has; the previous request's frame is read here, while
        // the device still holds it, when the memory has not kept it. Returns the memory block's prefix rows,
        // counted from the end of the embeds segment (0: no block, the encoder does not run).
        uint32_t begin(const ActionRequest& request, MemoryDevice& device);
        // After the request's vision is queued: reads the request frame's features when an event is anchored
        // at it, then writes the encoder inputs that changed.
        void write_inputs(MemoryDevice& device, MemoryTiming* timing);
        // After a successful request: its answer [horizon, action_dim] in robot units, as the policy executes
        // it. A request that failed before this point leaves the episode as it was.
        void commit(std::span<const float> robot_actions);
        // A new episode.
        void clear();

        [[nodiscard]] const MemoryUpdate& update() const { return update_; }
        [[nodiscard]] const EpisodeMemory& memory() const { return memory_; }

    private:

        const ActionConfig& config_;
        EpisodeMemory memory_;
        MemoryEncoderInputs inputs_;
        MemoryUpdate update_;
        std::vector<float> executed_;
        std::vector<const MemoryFeatures*> anchor_features_;
        // The step of the frame the device's image rows hold, after a committed request.
        std::optional<uint64_t> device_frame_;
    };

    // Looks up a units.json input:<name> port's shape (nothing when no unit reads it).
    using InputShapeLookup = std::function<std::optional<std::vector<uint32_t>>(std::string_view)>;
    // The memory encoder of a policy with memory, checked against its package: one embeds segment, first,
    // of prompt_rows + max_events · tokens_per_event rows; one camera, whose image segment rows are the
    // anchors' rows; `hidden` the prefix width (and the features' width); every input of
    // MemoryEncoderInputs read by a unit in its shape (leading 1s aside). Throws std::runtime_error naming
    // the file and field.
    MemoryEncoderShape make_memory_encoder_shape(const ActionConfig& config,
                                                 uint32_t hidden,
                                                 uint32_t prompt_rows,
                                                 uint32_t age_rows,
                                                 const InputShapeLookup& input_shape);

    // The memory encoder's inputs of a policy with memory, as its package defines them: the age table
    // (npy_files/memory_age_embedding.npy, float32 [max_age, hidden]) and the prompt's embedding rows
    // (npy_files/memory_prompt_embedding.npy, float32 [P, hidden]), the shape make_memory_encoder_shape
    // checks, and as the mask's closed value the lowest BF16 value whatever its compiled dtype (`mask_dtype`,
    // float32 or bfloat16). Throws std::runtime_error naming the file and field.
    MemoryEncoderInputs load_memory_encoder_inputs(const ActionConfig& config,
                                                   FileProvider& files,
                                                   uint32_t hidden,
                                                   const InputShapeLookup& input_shape,
                                                   std::string_view mask_dtype);

} // namespace simaai::llima::action
