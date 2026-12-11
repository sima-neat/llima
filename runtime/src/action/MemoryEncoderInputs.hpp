#pragma once
// The inputs of a memory encoder, the request unit that writes a policy's episode memory into the prefix: one
// slot per event, the events of a request in the LAST slots (oldest first), so the block of rows it writes
// ends where the slot ends and its valid rows are contiguous with the rows after it.
#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <Eigen/Core>

#include "action/EpisodeMemory.hpp"

namespace simaai::llima::action
{

    struct MemoryEncoderShape
    {
        uint32_t events           = 0; // E: slots.
        uint32_t segment_rows     = 0; // L: rows of a slot's segment; a segment has 1 .. L-1 steps.
        uint32_t action_dim       = 0; // A
        uint32_t anchor_rows      = 0; // K: rows of one frame's vision features.
        uint32_t anchor_width     = 0; // d'
        uint32_t tokens_per_event = 0; // Q: rows the encoder writes per event.
        uint32_t prompt_rows      = 0; // P: rows of the block's lead text, before the first event's rows.
        uint32_t width            = 0; // d: the prefix's hidden width.
        [[nodiscard]] uint32_t slot_rows() const { return prompt_rows + events * tokens_per_event; }
    };

    // Builds the inputs for each request of an episode; every buffer is sized at construction.
    //   memory_segments [E, L, A]       slot s rows 0..len-1: the event's executed rows; else 0
    //   memory_pool     [E, E·L]        row s: 1/len at columns s·L .. s·L+len-1; else 0
    //   memory_anchors  [E·2K, d']      E pair positions of 2K rows: the features of the frame at an event's
    //                                   start, then its end. An event keeps its position while it is in the
    //                                   memory (a ring), so a new event writes one pair and a request the live
    //                                   tail's end block only; the slots do not move the anchors.
    //   memory_mask     [E·Q, E·2K]     additive: 0 for slot s's Q rows on the 2K columns of its event's pair
    //                                   position, `closed` elsewhere; an empty slot keeps only the first column of
    //                                   a position no event holds open (finite result)
    //   memory_slot     [P + E·Q, d]    added to the encoder's rows: the age row of event k on its Q rows
    //                                   (age_table[min(n-1-k, max_age-1)], 0 = newest) and the prompt on the
    //                                   P rows before the first event's rows; else 0
    //   memory_gate     [P + E·Q, 1]    multiplies the encoder's own rows: 1 on the events' rows, else 0
    // The block is the last P + Q·n rows of the slot; with no events nothing is valid and the encoder need not run.
    class MemoryEncoderInputs
    {
    public:

        enum Input : size_t
        {
            Segments,
            Pool,
            Anchors,
            Mask,
            Slot,
            Gate,
            Count
        };
        // The units.json names (input:<name>) of the inputs, in Input order.
        static constexpr std::array<std::string_view, Count> Names { "memory_segments", "memory_pool", "memory_anchors",
                                                                     "memory_mask",     "memory_slot", "memory_gate" };

        // `age_table` [max_age, d] and `prompt` [P, d]; `closed` is the mask value of a hidden column, held in
        // BF16 (a float32 mask port takes it widened).
        MemoryEncoderInputs(const MemoryEncoderShape& shape,
                            std::vector<float> age_table,
                            std::vector<float> prompt,
                            float closed);

        [[nodiscard]] const MemoryEncoderShape& shape() const { return shape_; }
        // The dimensions of each input, row-major as above.
        [[nodiscard]] static std::vector<size_t> dimensions(const MemoryEncoderShape& shape, Input input);

        // Fills the inputs of `update` with `anchors[i]` the features of update.anchors[i]. Returns the
        // block's rows (0 with no events). Throws std::invalid_argument for more events than slots, a
        // segment of L or more steps or features of another size.
        uint32_t build(const MemoryUpdate& update, std::span<const MemoryFeatures* const> anchors);

        // The float inputs (all but Anchors and Mask).
        [[nodiscard]] std::span<const float> values(Input input) const;
        // The mask, kept in BF16: a build rewrites only the spans a slot opened or closed.
        [[nodiscard]] std::span<const Eigen::bfloat16> mask() const { return mask_; }
        // An anchor block the last build changed, in BF16 as the vision writes it: the features it was given
        // (valid while they are) or zero. There is no copy of the anchors on the host.
        [[nodiscard]] std::span<const Eigen::bfloat16> anchor_block(size_t block) const;
        [[nodiscard]] size_t anchor_block_values() const
        {
            return static_cast<size_t>(shape_.anchor_rows) * shape_.anchor_width;
        }

        // What the last build changed since the build before it: an input, or one anchor block (2 per pair
        // position; a block of the request's own frame always changes, a kept frame's features never do).
        // The first build after construction or forget() changes everything.
        [[nodiscard]] bool changed(Input input) const { return changed_[input] != 0; }
        // Of a changed input other than the anchors, the rows (along its last dimension) the last build changed.
        [[nodiscard]] std::span<const uint8_t> changed_rows(Input input) const { return changed_rows_[input]; }
        [[nodiscard]] std::span<const uint8_t> changed_blocks() const { return changed_blocks_; }
        // The copies of the inputs are gone (a new episode reuses frame steps): the next build changes all.
        void forget();

    private:

        MemoryEncoderShape shape_;
        std::vector<float> age_table_;
        std::vector<float> prompt_;
        Eigen::bfloat16 closed_ { 0.0f };
        std::array<std::vector<float>, Count> values_;
        std::vector<Eigen::bfloat16> mask_;
        std::vector<const MemoryFeatures*> block_features_; // Per block the last build changed: its features or null.
        std::vector<Eigen::bfloat16> zero_block_;
        std::array<uint8_t, Count> changed_ {};
        std::vector<uint8_t> changed_blocks_;
        // Per anchor block, the frame step its features are from (Empty: zero); the events of the last build.
        static constexpr uint64_t Empty   = ~uint64_t { 0 };
        static constexpr uint32_t Unbuilt = ~uint32_t { 0 };
        std::vector<uint64_t> block_frames_;
        uint32_t built_events_ = Unbuilt;
        std::vector<uint32_t> next_positions_; // Per event of the build, its pair position.
        std::vector<uint8_t> claimed_;         // Per pair position, held by an event of the build.
        // Per slot, its mask rows' state (2 x position, + 1: empty); per slot row, what it holds.
        std::vector<uint32_t> slot_codes_;
        std::vector<uint32_t> row_codes_;
        std::array<std::vector<uint8_t>, Count> changed_rows_;
    };

} // namespace simaai::llima::action
