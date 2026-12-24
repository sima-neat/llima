// The episode memory in the request path (action/EpisodeMemoryStage.hpp) and the memory encoder's inputs
// (action/MemoryEncoderInputs.hpp), against a device that counts what the memory reads and writes.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <cnpy.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>

#include "ActionModel.hpp"
#include "MemoryLayoutSupport.hpp"
#include "TestSupport.hpp"
#include "action/ActionConfig.hpp"
#include "action/EpisodeMemoryStage.hpp"
#include "action/MemoryEncoderInputs.hpp"

using namespace simaai::llima;
using namespace simaai::llima::action;
using simaai::llima::test::require;
using simaai::llima::test::require_throws;

namespace
{
    using Input = MemoryEncoderInputs::Input;

    // A device whose image rows hold the features of frame `frame` (every value equals the frame's step).
    struct CountingDevice final : MemoryDevice
    {
        size_t frame_values = 0;
        float frame         = 0.0f;
        size_t reads        = 0;
        size_t queue_runs   = 0;
        std::vector<Input> writes;
        std::vector<size_t> blocks;
        std::array<size_t, MemoryEncoderInputs::Count> rows {}; // Rows written per input.

        void read_frame(bool run_queued, MemoryFeatures& features) override
        {
            ++reads;
            queue_runs += run_queued;
            features.assign(frame_values, Eigen::bfloat16 { frame });
        }
        void write(Input input, std::span<const float>, std::span<const uint8_t> flags) override
        {
            writes.push_back(input);
            rows[input] += static_cast<size_t>(std::count(flags.begin(), flags.end(), 1));
        }
        void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
        {
            write(MemoryEncoderInputs::Mask, test::widen(values), rows);
        }
        void write_anchor_block(size_t block, std::span<const Eigen::bfloat16>) override { blocks.push_back(block); }
        void reset()
        {
            reads = queue_runs = 0;
            writes.clear();
            blocks.clear();
            rows.fill(0);
        }
        [[nodiscard]] size_t touched() const { return reads + queue_runs + writes.size() + blocks.size(); }
    };

    // Small encoder: 3 slots, segments of up to 41 steps, 1 action value, 2 x 3 features, 2 rows per
    // event, 1 prompt row, width 3.
    MemoryEncoderShape small_shape()
    {
        return { 3, 42, 1, 2, 3, 2, 1, 3 };
    }

    ActionConfig memory_config(uint32_t max_events = 3)
    {
        ActionConfig config;
        config.action_dim                = 1;
        config.state_dim                 = 1;
        config.horizon                   = 4;
        config.output_horizon            = 4;
        config.action_lanes              = 1;
        config.action_normalization.mode = NormalizationMode::MinMax;
        config.action_normalization.low  = { -1.0f };
        config.action_normalization.high = { 1.0f };
        config.memory                    = EventRule { 240, 0.25f, 40, 4, true, max_events, 2, 0 };
        CameraSpec camera;
        camera.key = "front";
        config.cameras.push_back(camera);
        return config;
    }

    MemoryEncoderInputs small_inputs()
    {
        // Age rows 10 and 11 (two ages), prompt row 7.
        return MemoryEncoderInputs(small_shape(), { 10, 10, 10, 11, 11, 11 }, { 7, 7, 7 }, -100.0f);
    }

    ActionRequest request_with(std::span<const float> executed)
    {
        ActionRequest request;
        request.history = executed;
        return request;
    }

    std::string text(const std::vector<Segment>& segments)
    {
        std::string out;
        for (const auto& s : segments) { out += fmt::format("({},{})", s.start, s.end); }
        return out;
    }

    void test_inputs_and_requests()
    {
        const auto config = memory_config();
        EpisodeMemoryStage stage(config, small_inputs());
        CountingDevice device;
        device.frame_values = 6;
        const std::vector<float> answer(4, 0.0f);

        // A first request: no block, nothing read, written or run.
        device.frame = 0;
        require(stage.begin({}, device) == 0, "a first request has no block");
        stage.write_inputs(device, nullptr);
        stage.commit(answer);
        require(device.touched() == 0, "a first request touches the device");

        // The second: the previous frame is read once, before the vision; step 3 (the live tail) snaps to this
        // request's frame (step 4), read after its vision ran.
        device.frame        = 0;
        const uint32_t rows = stage.begin({}, device);
        require(rows == 1 + 2 * 2 && device.reads == 1 && device.queue_runs == 0
                    && text(stage.update().segments) == "(0,0)(0,3)",
                fmt::format("second request: {} rows, {}", rows, text(stage.update().segments)));
        device.frame = 4;
        stage.write_inputs(device, nullptr);
        require(device.reads == 2 && device.queue_runs == 1, "the request frame is read after the queue ran");
        require(device.writes.size() == 5 && device.blocks.size() == 6, "a first block writes every input");
        stage.commit(answer);

        // A failed request: nothing committed, the retry sees the same episode.
        device.reset();
        device.frame = 4;
        stage.begin({}, device);
        require(device.reads == 0, "a kept frame is not read again");
        device.frame = 8;
        stage.write_inputs(device, nullptr);
        const auto failed = text(stage.update().segments);
        const auto step   = stage.update().request_step;
        device.reset();
        stage.begin({}, device);
        require(text(stage.update().segments) == failed && stage.update().request_step == step
                    && stage.memory().steps() == 4,
                "a failed request leaves the episode as it was");
        device.frame = 8;
        stage.write_inputs(device, nullptr);
        // Same number of events: segments and pool, and only the block whose frame moved (the tail's end).
        require(device.writes == std::vector<Input> { MemoryEncoderInputs::Segments, MemoryEncoderInputs::Pool }
                    && device.blocks == std::vector<size_t> { 3 },
                fmt::format("unchanged inputs are not written again: {} inputs, {} blocks", device.writes.size(),
                            device.blocks.size()));
        stage.commit(answer);

        // clear() starts a new episode: no block, and the next block writes everything again.
        stage.clear();
        device.reset();
        require(stage.begin({}, device) == 0 && device.reads == 0, "a new episode");
    }

    void test_input_values()
    {
        // Two events in three slots: slot 0 empty, slot 1 = (0,0), slot 2 = (0,3) anchored at frames 0 and 4; a
        // first build puts the events in pair positions 0 and 1, the empty slot sees position 2.
        const auto config = memory_config();
        EpisodeMemoryStage stage(config, small_inputs());
        CountingDevice device;
        device.frame_values = 6;
        stage.begin({}, device);
        stage.commit(std::vector<float> { 0.25f, 0.5f, 0.5f, 0.5f }); // normalized over [-1, 1]: the same
        stage.begin({}, device);

        MemoryEncoderInputs inputs = small_inputs();
        const auto& update         = stage.update();
        MemoryFeatures zero(6, Eigen::bfloat16 { 0.0f });
        MemoryFeatures four(6, Eigen::bfloat16 { 4.0f });
        std::vector<const MemoryFeatures*> features;
        for (const auto& anchor : update.anchors) { features.push_back(anchor.frame == 4 ? &four : &zero); }
        require(inputs.build(update, features) == 5, "1 prompt row and 2 x 2 event rows");

        const auto segments = inputs.values(MemoryEncoderInputs::Segments);
        require(segments[0] == 0 && segments[42] == 0.25f && segments[43] == 0 && segments[84] == 0.25f
                    && segments[85] == 0.5f && segments[87] == 0.5f && segments[88] == 0,
                "segments in the last slots");
        const auto pool = inputs.values(MemoryEncoderInputs::Pool);
        require(pool[126 + 42] == 1.0f && pool[126 + 43] == 0 && pool[252 + 84] == 0.25f && pool[252 + 87] == 0.25f
                    && pool[252 + 88] == 0 && std::count(pool.begin(), pool.end(), 0.0f) == 378 - 5,
                "the pool's means");
        const auto mask = test::widen(inputs.mask());
        for (size_t row = 0; row < 6; ++row)
        {
            for (size_t column = 0; column < 12; ++column)
            {
                const size_t slot = row / 2;
                const bool open   = slot == 0 ? column == 8 : column / 4 == slot - 1;
                require((mask[row * 12 + column] == 0.0f) == open && (open || mask[row * 12 + column] == -100.0f),
                        fmt::format("mask row {} column {}", row, column));
            }
        }
        const auto slot = inputs.values(MemoryEncoderInputs::Slot);
        const auto gate = inputs.values(MemoryEncoderInputs::Gate);
        const std::vector<float> slot_rows { 0, 0, 7, 11, 11, 10, 10 }; // prompt before the block; ages 1 then 0
        const std::vector<float> gates { 0, 0, 0, 1, 1, 1, 1 };
        for (size_t row = 0; row < 7; ++row)
        {
            require(slot[row * 3] == slot_rows[row] && slot[row * 3 + 2] == slot_rows[row] && gate[row] == gates[row],
                    fmt::format("slot row {}", row));
        }
        const std::vector<float> blocks { 0, 0, 0, 4, 0, 0 };
        for (size_t block = 0; block < 6; ++block)
        {
            const auto anchors = inputs.anchor_block(block);
            require(anchors.size() == 6 && static_cast<float>(anchors[0]) == blocks[block]
                        && static_cast<float>(anchors[5]) == blocks[block],
                    fmt::format("anchor block {}", block));
        }
        MemoryFeatures short_features(5, Eigen::bfloat16 { 0.0f });
        features.back() = &short_features;
        require_throws<std::invalid_argument>([&] { inputs.build(update, features); }, "features of another size");
    }

    // An update of events over steps 0 .. 11 whose anchors are the frames at their ends (frame = step); the
    // newest event's end is the request's frame when `request_frame`.
    MemoryUpdate events_update(const std::vector<Segment>& segments, bool request_frame)
    {
        MemoryUpdate update;
        update.window.resize(12);
        for (size_t step = 0; step < update.window.size(); ++step)
        {
            update.window[step] = static_cast<float>(step) / 16.0f;
        }
        update.segments = segments;
        for (const auto& segment : segments)
        {
            std::array<uint32_t, 2> ends {};
            for (size_t end = 0; end < 2; ++end)
            {
                const uint64_t step = end ? segment.end : segment.start;
                const auto found    = std::find_if(update.anchors.begin(), update.anchors.end(),
                                                   [&](const AnchorSource& anchor) { return anchor.step == step; });
                ends[end]           = static_cast<uint32_t>(found - update.anchors.begin());
                if (found == update.anchors.end())
                {
                    update.anchors.push_back({ step, step, AnchorSource::Kind::Kept });
                }
            }
            update.event_anchors.push_back(ends);
        }
        if (request_frame && !segments.empty())
        {
            update.anchors[update.event_anchors.back()[1]].kind = AnchorSource::Kind::Request;
        }
        return update;
    }

    // Which rows and anchor blocks a build of the memory encoder's inputs changes, the parts a request uploads:
    // the first build, the same events again, an event added, and the oldest event dropped when the slots are
    // full.
    void test_changed_rows_and_blocks()
    {
        using Flags                = std::vector<uint8_t>;
        MemoryEncoderInputs inputs = small_inputs();
        std::array<MemoryFeatures, 12> frames;
        for (size_t step = 0; step < frames.size(); ++step)
        {
            frames[step].assign(6, Eigen::bfloat16 { static_cast<float>(step) });
        }
        const auto build = [&](const MemoryUpdate& update) {
            std::vector<const MemoryFeatures*> features;
            for (const auto& anchor : update.anchors) { features.push_back(&frames[anchor.frame]); }
            return inputs.build(update, features);
        };
        const auto rows = [&](Input input) {
            const auto changed = inputs.changed_rows(input);
            return Flags(changed.begin(), changed.end());
        };
        // The inputs the last build changed, the rows of the mask, slot and gate, and the anchor blocks.
        const auto expect = [&](std::string_view name, std::array<bool, MemoryEncoderInputs::Count> changed,
                                const Flags& mask, const Flags& slot, const Flags& gate, const Flags& blocks) {
            for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
            {
                require(
                    inputs.changed(static_cast<Input>(input)) == changed[input],
                    fmt::format("{}: {} changed is not {}", name, MemoryEncoderInputs::Names[input], changed[input]));
            }
            require(rows(MemoryEncoderInputs::Segments) == Flags(3 * 42, 1)
                        && rows(MemoryEncoderInputs::Pool) == Flags(3, 1),
                    fmt::format("{}: the segments and the pool are rewritten every build", name));
            require(rows(MemoryEncoderInputs::Mask) == mask,
                    fmt::format("{}: mask rows {}", name, rows(MemoryEncoderInputs::Mask)));
            require(rows(MemoryEncoderInputs::Slot) == slot,
                    fmt::format("{}: slot rows {}", name, rows(MemoryEncoderInputs::Slot)));
            require(rows(MemoryEncoderInputs::Gate) == gate,
                    fmt::format("{}: gate rows {}", name, rows(MemoryEncoderInputs::Gate)));
            const auto changed_blocks = inputs.changed_blocks();
            require(Flags(changed_blocks.begin(), changed_blocks.end()) == blocks,
                    fmt::format("{}: anchor blocks {}", name, Flags(changed_blocks.begin(), changed_blocks.end())));
            for (size_t block = 0; block < blocks.size(); ++block)
            {
                if (blocks[block])
                {
                    require(inputs.anchor_block(block).size() == 6, "a changed block has its features");
                    continue;
                }
                require_throws<std::logic_error>([&] { (void) inputs.anchor_block(block); },
                                                 "an unchanged block has nothing to upload");
            }
        };
        const auto first_value = [&](size_t block) {
            return static_cast<float>(inputs.anchor_block(block)[0]);
        };
        constexpr bool yes = true, no = false;
        const Segment a { 0, 2 }, b { 2, 5 }, c { 5, 8 }, d { 8, 11 };

        // First build, one event in the last slot at pair position 0: every row and block; the free positions'
        // blocks are zero.
        require(build(events_update({ a }, true)) == 3, "1 prompt row and 2 event rows");
        expect("first build", { yes, yes, yes, yes, yes, yes }, Flags(6, 1), Flags(7, 1), Flags(7, 1), Flags(6, 1));
        require(first_value(1) == 2.0f && first_value(2) == 0.0f, "the event's end at its position, zero elsewhere");

        // The same events, every anchor kept: only the segments and the pool.
        build(events_update({ a }, false));
        expect("no change", { yes, yes, no, no, no, no }, Flags(6, 0), Flags(7, 0), Flags(7, 0), Flags(6, 0));
        // The same events with the request's frame at the newest end: that block too.
        build(events_update({ a }, true));
        expect("request frame", { yes, yes, yes, no, no, no }, Flags(6, 0), Flags(7, 0), Flags(7, 0),
               Flags { 0, 1, 0, 0, 0, 0 });

        // An event added: it takes the next free position (blocks 2, 3); every slot's event moved, so every mask
        // row; the prompt row moves up one slot and the older event's rows age.
        require(build(events_update({ a, b }, true)) == 5, "1 prompt row and 2 x 2 event rows");
        expect("event added", { yes, yes, yes, yes, yes, yes }, Flags(6, 1), Flags { 0, 0, 1, 1, 1, 0, 0 },
               Flags { 0, 0, 0, 1, 1, 0, 0 }, Flags { 0, 0, 1, 1, 0, 0 });
        require(build(events_update({ a, b, c }, true)) == 7, "the slots are full");
        expect("slots filled", { yes, yes, yes, yes, yes, yes }, Flags(6, 1), Flags { 1, 1, 1, 0, 0, 0, 0 },
               Flags { 0, 1, 1, 0, 0, 0, 0 }, Flags { 0, 0, 0, 0, 1, 1 });

        // The oldest event dropped when full: the new event takes its position (blocks 0, 1); the slots keep their
        // ages, so the slot rows and the gate do not change; every slot's event moved, so every mask row.
        require(build(events_update({ b, c, d }, true)) == 7, "still full");
        expect("event dropped", { yes, yes, yes, yes, no, no }, Flags(6, 1), Flags(7, 0), Flags(7, 0),
               Flags { 1, 1, 0, 0, 0, 0 });
        require(first_value(0) == 8.0f && first_value(1) == 11.0f, "the new event's frames at the dropped position");

        // forget(): the next build changes everything again.
        inputs.forget();
        build(events_update({ b, c, d }, false));
        expect("after forget", { yes, yes, yes, yes, yes, yes }, Flags(6, 1), Flags(7, 1), Flags(7, 1), Flags(6, 1));
    }

    void test_first_request_with_history()
    {
        // Executed steps before the first request: the only frame is the request's, every anchor snaps to it.
        const auto config = memory_config();
        EpisodeMemoryStage stage(config, small_inputs());
        CountingDevice device;
        device.frame_values = 6;
        const std::vector<float> executed(5, 0.0f);
        const uint32_t rows = stage.begin(request_with(executed), device);
        require(rows == 5 && device.reads == 0 && text(stage.update().segments) == "(0,0)(0,4)",
                "first request with history: " + text(stage.update().segments));
        for (const auto& anchor : stage.update().anchors)
        {
            require(anchor.kind == AnchorSource::Kind::Request && anchor.frame == 5, "anchors snap to the request");
        }
        stage.write_inputs(device, nullptr);
        require(device.reads == 1 && device.queue_runs == 1, "the request frame is read once");
        stage.commit(std::vector<float>(4, 0.0f));
        require(stage.memory().steps() == 5 && stage.memory().features(5) != nullptr, "committed with its frame");
    }

    // A device as the engine drives it: queueing a request's vision overwrites the image rows with that
    // request's frame at once, and the device keeps the last anchor block written to each position.
    struct VisionDevice final : MemoryDevice
    {
        size_t frame_values       = 6;
        float rows_frame          = 0.0f;
        std::vector<float> blocks = std::vector<float>(6, -1.0f);

        void queue_vision(uint64_t step) { rows_frame = static_cast<float>(step); }
        void read_frame(bool, MemoryFeatures& features) override
        {
            features.assign(frame_values, Eigen::bfloat16 { rows_frame });
        }
        void write(Input, std::span<const float>, std::span<const uint8_t>) override {}
        void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
        {
            write(MemoryEncoderInputs::Mask, test::widen(values), rows);
        }
        void write_anchor_block(size_t block, std::span<const Eigen::bfloat16> values) override
        {
            blocks[block] = static_cast<float>(values.front());
        }
    };

    // The anchors after each request of an episode of six requests; the requests in `fail` fail once after
    // their vision was queued and are retried. Without the live tail a request's own frame is often no anchor:
    // the next request reads it from the image rows, before its vision.
    std::vector<std::vector<float>> anchors_of_episode(const std::vector<int>& fail, bool live_tail)
    {
        auto config              = memory_config();
        config.memory->live_tail = live_tail;
        EpisodeMemoryStage stage(config, small_inputs());
        VisionDevice device;
        std::vector<std::vector<float>> anchors;
        for (int request = 0; request < 6; ++request)
        {
            const std::vector<float> answer(4, request % 2 == 0 ? -0.5f : 0.5f);
            const bool fails = std::find(fail.begin(), fail.end(), request) != fail.end();
            for (int attempt = fails ? 0 : 1; attempt < 2; ++attempt)
            {
                stage.begin({}, device);
                device.queue_vision(stage.update().request_step);
                stage.write_inputs(device, nullptr);
                if (attempt == 1) { stage.commit(answer); } // A failed attempt commits nothing.
            }
            anchors.push_back(device.blocks);
        }
        return anchors;
    }

    void test_retry_after_the_vision()
    {
        // A failed request's vision overwrote the image rows that held the previous request's frame; the retry
        // must not read them as that frame.
        for (const bool live_tail : { true, false })
        {
            const auto expected = anchors_of_episode({}, live_tail);
            require(std::find(expected.back().begin(), expected.back().end(), 12.0f) != expected.back().end(),
                    "the episode anchors an event at an earlier request's frame");
            for (const auto& fail : std::vector<std::vector<int>> { { 1 }, { 2 }, { 1, 2 }, { 3, 5 } })
            {
                require(anchors_of_episode(fail, live_tail) == expected,
                        fmt::format("a retry after request {} failed changes the anchors (live tail {})", fail.front(),
                                    live_tail));
            }
        }
    }

    // A device whose image rows hold the frame step + 1 and that keeps every input written.
    struct KeepingDevice final : MemoryDevice
    {
        size_t frame_values = 6;
        float rows_frame    = 0.0f;
        std::array<std::vector<float>, MemoryEncoderInputs::Count> inputs;
        std::vector<size_t> blocks;

        void queue_vision(uint64_t step) { rows_frame = static_cast<float>(step + 1); }
        void read_frame(bool, MemoryFeatures& features) override
        {
            features.assign(frame_values, Eigen::bfloat16 { rows_frame });
        }
        void write(Input input, std::span<const float> values, std::span<const uint8_t> rows) override
        {
            test::write_rows(inputs[input], values, rows);
        }
        void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
        {
            write(MemoryEncoderInputs::Mask, test::widen(values), rows);
        }
        void write_anchor_block(size_t block, std::span<const Eigen::bfloat16> values) override
        {
            blocks.push_back(block);
            auto& anchors = inputs[MemoryEncoderInputs::Anchors];
            anchors.resize(std::max(anchors.size(), (block + 1) * values.size()));
            for (size_t i = 0; i < values.size(); ++i)
            {
                anchors[block * values.size() + i] = static_cast<float>(values[i]);
            }
        }
    };

    void test_anchor_ring()
    {
        // More events than slots: after the first block a request writes at most a new event's pair and the
        // live tail's end block, an event never moves, and in the slots' layout every slot sees its event's
        // frames.
        const auto config = memory_config();
        EpisodeMemoryStage stage(config, small_inputs());
        KeepingDevice device;
        size_t most = 0, full = 0, blocks = 0;
        bool built = false;
        for (int request = 0; request < 24; ++request)
        {
            device.blocks.clear();
            const uint32_t rows = stage.begin({}, device);
            device.queue_vision(stage.update().request_step);
            stage.write_inputs(device, nullptr);
            const auto& update = stage.update();
            const auto n       = static_cast<uint32_t>(update.segments.size());
            if (rows > 0)
            {
                if (built) { most = std::max(most, device.blocks.size()); }
                built = true;
                blocks += device.blocks.size();
                full += n == 3;
                const auto layout = test::slot_layout(small_shape(), n, device.inputs[MemoryEncoderInputs::Mask],
                                                      device.inputs[MemoryEncoderInputs::Anchors], -100.0f);
                for (uint32_t k = 0; k < n; ++k)
                {
                    const size_t slot = 3 - n + k;
                    for (size_t end = 0; end < 2; ++end)
                    {
                        const auto want = static_cast<float>(update.anchors[update.event_anchors[k][end]].frame + 1);
                        require(layout.anchors[(2 * slot + end) * 6] == want
                                    && layout.anchors[(2 * slot + end) * 6 + 5] == want,
                                fmt::format("request {}: slot {} end {} holds {}, not frame {}", request, slot, end,
                                            layout.anchors[(2 * slot + end) * 6], want - 1));
                    }
                }
            }
            stage.commit(std::vector<float>(4, (request / 2) % 2 == 0 ? -0.5f : 0.5f));
        }
        require(full > 2 && most <= 3, fmt::format("ring: {} full requests, at most {} blocks", full, most));
        std::cout << fmt::format("anchor ring: {} requests with every slot used, {} blocks written, at most {} per "
                                 "request after the first\n",
                                 full, blocks, most);
    }

    // A device that checks each write: the flagged rows are exactly the rows whose values changed (the
    // segments and pool, rewritten every request, excepted), and counts the bytes written per input.
    struct RowCheckingDevice final : MemoryDevice
    {
        size_t frame_values = 6;
        float rows_frame    = 0.0f;
        std::array<std::vector<float>, MemoryEncoderInputs::Count> inputs;
        std::array<size_t, MemoryEncoderInputs::Count> bytes {};
        std::vector<std::string> problems;

        void read_frame(bool, MemoryFeatures& features) override
        {
            features.assign(frame_values, Eigen::bfloat16 { rows_frame });
        }
        void write(Input input, std::span<const float> values, std::span<const uint8_t> rows) override
        {
            auto& kept         = inputs[input];
            const size_t width = values.size() / rows.size();
            for (size_t row = 0; row < rows.size() && kept.size() == values.size(); ++row)
            {
                const bool differs = !std::equal(values.begin() + static_cast<std::ptrdiff_t>(row * width),
                                                 values.begin() + static_cast<std::ptrdiff_t>((row + 1) * width),
                                                 kept.begin() + static_cast<std::ptrdiff_t>(row * width));
                const bool every   = input == MemoryEncoderInputs::Segments || input == MemoryEncoderInputs::Pool;
                if (differs && !rows[row])
                {
                    problems.push_back(
                        fmt::format("{} row {} changed, not written", MemoryEncoderInputs::Names[input], row));
                }
                if (!differs && rows[row] && !every)
                {
                    problems.push_back(
                        fmt::format("{} row {} written, not changed", MemoryEncoderInputs::Names[input], row));
                }
            }
            bytes[input] += static_cast<size_t>(std::count(rows.begin(), rows.end(), 1)) * width * 2;
            test::write_rows(kept, values, rows);
        }
        void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
        {
            write(MemoryEncoderInputs::Mask, test::widen(values), rows);
        }
        void write_anchor_block(size_t, std::span<const Eigen::bfloat16> values) override
        {
            bytes[MemoryEncoderInputs::Anchors] += values.size() * 2;
        }
    };

    void test_written_rows()
    {
        // Over an episode with more events than slots: a request writes only the rows that changed; the bytes
        // written per input on the requests whose events changed (a new event, or the oldest one dropped).
        const auto config = memory_config();
        EpisodeMemoryStage stage(config, small_inputs());
        RowCheckingDevice device;
        size_t previous = 0, commits = 0;
        uint64_t previous_head = 0;
        std::array<size_t, MemoryEncoderInputs::Count> commit_bytes {};
        bool built = false;
        for (int request = 0; request < 24; ++request)
        {
            device.bytes.fill(0);
            const uint32_t rows = stage.begin({}, device);
            device.rows_frame   = static_cast<float>(stage.update().request_step + 1);
            stage.write_inputs(device, nullptr);
            const size_t n      = stage.update().segments.size();
            const uint64_t head = n ? stage.update().segments.front().start : 0;
            if (rows > 0 && built && (n != previous || head != previous_head))
            {
                ++commits;
                for (size_t i = 0; i < commit_bytes.size(); ++i) { commit_bytes[i] += device.bytes[i]; }
            }
            built         = built || rows > 0;
            previous      = n;
            previous_head = head;
            stage.commit(std::vector<float>(4, (request / 2) % 2 == 0 ? -0.5f : 0.5f));
        }
        require(device.problems.empty(), device.problems.empty() ? "" : device.problems.front());
        require(commits > 2, fmt::format("{} requests changed the events", commits));
        std::string line;
        for (size_t i = 0; i < commit_bytes.size(); ++i)
        {
            line += fmt::format(" {}={}", MemoryEncoderInputs::Names[i], commit_bytes[i] / commits);
        }
        std::cout << fmt::format("written rows: exact; mean BF16 bytes per request whose events changed ({}):{} "
                                 "(of mask {}, slot {}, gate {})\n",
                                 commits, line, 6 * 12 * 2, 7 * 3 * 2, 7 * 2);
    }

    void test_load_checks()
    {
        auto config       = memory_config();
        config.segments   = { { PrefixSegment::Kind::Embeds, 0, "memory_encoder", 7, 0, false },
                              { PrefixSegment::Kind::Image, 0, "front", 2, 0, false },
                              { PrefixSegment::Kind::Language, 0, "", 4, 0, false } };
        const auto shape  = small_shape();
        const auto inputs = [&](std::string_view name) -> std::optional<std::vector<uint32_t>> {
            for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
            {
                if (MemoryEncoderInputs::Names[input] != name) { continue; }
                std::vector<uint32_t> dims { 1, 1 };
                for (const auto d : MemoryEncoderInputs::dimensions(shape, static_cast<Input>(input)))
                {
                    dims.push_back(static_cast<uint32_t>(d));
                }
                return dims;
            }
            return std::nullopt;
        };
        const auto made = make_memory_encoder_shape(config, 3, 1, 2, inputs);
        require(made.segment_rows == 42 && made.anchor_rows == 2 && made.slot_rows() == 7, "the encoder's shape");
        const auto refused = [&](const ActionConfig& c, const InputShapeLookup& lookup, std::string_view field,
                                 uint32_t age_rows = 2) {
            try
            {
                (void) make_memory_encoder_shape(c, 3, 1, age_rows, lookup);
            }
            catch (const std::runtime_error& error)
            {
                require(std::string(error.what()).find(field) != std::string::npos,
                        fmt::format("refusal names {}: {}", field, error.what()));
                return;
            }
            require(false, fmt::format("accepted without {}", field));
        };
        auto wrong             = config;
        wrong.segments[0].rows = 6;
        refused(wrong, inputs, "prefix.segments[0]");
        wrong = config;
        std::swap(wrong.segments[0], wrong.segments[1]);
        refused(wrong, inputs, "prefix.segments[1]");
        wrong = config;
        wrong.cameras.push_back(wrong.cameras.front());
        refused(wrong, inputs, "cameras");
        wrong                 = config;
        wrong.memory->max_age = 3;
        refused(wrong, inputs, "memory.max_age");
        refused(
            config,
            [&](std::string_view name) -> std::optional<std::vector<uint32_t>> {
                if (name == "memory_gate") { return std::nullopt; }
                return inputs(name);
            },
            "input:memory_gate");
        refused(
            config,
            [&](std::string_view name) -> std::optional<std::vector<uint32_t>> {
                if (name == "memory_segments") { return std::vector<uint32_t> { 1, 3, 41, 1 }; }
                return inputs(name);
            },
            "memory.max_segment");
    }

    // Worst cases of the store and the device traffic over long episodes, per execution pattern. Prints them.
    void test_worst_cases()
    {
        auto config    = memory_config(12);
        config.horizon = config.output_horizon = 12;
        const MemoryEncoderShape shape { 12, 42, 1, 2, 3, 6, 4, 3 };
        for (const uint32_t executed_per_request : { 0u, 1u, 4u, 12u })
        {
            EpisodeMemoryStage stage(config, MemoryEncoderInputs(shape, std::vector<float>(3 * 4, 1.0f),
                                                                 std::vector<float>(4 * 3, 2.0f), -1.0f));
            CountingDevice device;
            device.frame_values = 6;
            size_t kept = 0, reads = 0, blocks = 0, step = 0;
            std::vector<float> executed;
            for (int request = 0; request < 600; ++request)
            {
                executed.clear();
                for (uint32_t i = 0; i < executed_per_request; ++i, ++step)
                {
                    executed.push_back(((step / 7) % 3) * 0.5f - 0.5f); // a change every 7 steps
                }
                device.reset();
                stage.begin(request_with(executed), device);
                stage.write_inputs(device, nullptr);
                std::vector<float> answer(12);
                for (size_t i = 0; i < answer.size(); ++i) { answer[i] = ((request + i / 5) % 3) * 0.5f - 0.5f; }
                stage.commit(answer);
                kept   = std::max(kept, stage.memory().kept_frames());
                reads  = std::max(reads, device.reads);
                blocks = std::max(blocks, device.blocks.size());
            }
            require(kept <= config.memory->window + 2, fmt::format("kept frames {}", kept));
            require(reads <= 2, fmt::format("frame reads per request {}", reads));
            std::cout << fmt::format("worst case, {} executed per request{}: kept frames {} ({:.2f} MiB at 64 x 1024 "
                                     "BF16), frame reads per request {}, anchor blocks written {} ({:.2f} MiB)\n",
                                     executed_per_request, executed_per_request ? "" : " (none: the previous answer)",
                                     kept, kept * 64.0 * 1024 * 2 / (1 << 20), reads, blocks,
                                     blocks * 64.0 * 1024 * 2 / (1 << 20));
        }
    }

    // Host time to build the family-sized inputs when every block moves (a new event), and to copy them.
    void test_build_time()
    {
        const MemoryEncoderShape shape { 12, 42, 4, 64, 1024, 6, 4, 1024 };
        auto config       = memory_config(12);
        config.action_dim = 4;
        config.action_normalization.low.assign(4, -1.0f);
        config.action_normalization.high.assign(4, 1.0f);
        MemoryEncoderInputs inputs(shape, std::vector<float>(32 * 1024, 0.5f), std::vector<float>(4 * 1024, 0.25f),
                                   -1.0f);
        EpisodeMemory memory(*config.memory, 4);
        MemoryUpdate update;
        std::vector<float> executed;
        for (int step = 0; step < 240; ++step) { executed.insert(executed.end(), 4, step % 20 < 10 ? 0.5f : -0.5f); }
        memory.begin(executed, update);
        std::vector<MemoryFeatures> frames(update.anchors.size(), MemoryFeatures(64 * 1024, Eigen::bfloat16 { 1.0f }));
        std::vector<const MemoryFeatures*> features;
        for (const auto& frame : frames) { features.push_back(&frame); }
        std::vector<Eigen::bfloat16> device(2 * shape.events * inputs.anchor_block_values());
        double build = 0, copy = 0;
        constexpr int runs = 20;
        for (int run = 0; run < runs; ++run)
        {
            inputs.forget();
            const auto started = std::chrono::steady_clock::now();
            inputs.build(update, features);
            const auto built = std::chrono::steady_clock::now();
            for (size_t block = 0; block < 2 * shape.events; ++block)
            {
                const auto from = inputs.anchor_block(block);
                std::memcpy(device.data() + block * from.size(), from.data(), from.size() * sizeof(Eigen::bfloat16));
            }
            const auto copied = std::chrono::steady_clock::now();
            build += std::chrono::duration<double, std::milli>(built - started).count();
            copy += std::chrono::duration<double, std::milli>(copied - built).count();
        }
        std::cout << fmt::format("family-sized inputs, {} events, every block new: build {:.3f} ms, anchors copy "
                                 "{:.3f} ms (host, mean of {})\n",
                                 update.segments.size(), build / runs, copy / runs, runs);
    }


    // ---- Generated cases of the compile side's NumPy statement of the memory (rule, anchors at request
    // frames, the six inputs), replayed through the engine's memory stage.

    std::vector<float> case_values(const std::filesystem::path& path)
    {
        const auto array = cnpy::npy_load(path.string());
        if (array.word_size != sizeof(float)) { throw std::runtime_error(path.string() + " is not float32"); }
        return { array.data<float>(), array.data<float>() + array.num_vals };
    }

    // The image rows hold the features of the last frame the vision ran on (the case's feature table).
    struct CaseDevice final : MemoryDevice
    {
        const std::vector<float>* features = nullptr;
        size_t frame_values                = 0;
        uint64_t rows_frame                = 0;
        std::array<std::vector<float>, MemoryEncoderInputs::Count> inputs;

        void read_frame(bool, MemoryFeatures& out) override
        {
            out.resize(frame_values);
            for (size_t i = 0; i < frame_values; ++i)
            {
                out[i] = Eigen::bfloat16((*features)[rows_frame * frame_values + i]);
            }
        }
        void write(Input input, std::span<const float> values, std::span<const uint8_t> rows) override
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
            for (size_t i = 0; i < values.size(); ++i)
            {
                anchors[block * values.size() + i] = static_cast<float>(values[i]);
            }
        }
    };

    // `<dir>/cases.json` and per case its rows, feature table, tables and each request's expected inputs.
    int check_cases(const std::filesystem::path& dir)
    {
        const auto cases = nlohmann::json::parse(std::ifstream(dir / "cases.json"));
        size_t requests = 0, compared = 0, events = 0;
        int failures      = 0;
        const auto closed = static_cast<float>(std::numeric_limits<Eigen::bfloat16>::lowest());
        for (const auto& c : cases)
        {
            const auto name = c.at("name").get<std::string>();
            const auto root = dir / name;
            const auto& r   = c.at("rule");
            ActionConfig config;
            config.action_dim                = c.at("A");
            config.horizon                   = c.at("horizon");
            config.output_horizon            = config.horizon;
            config.action_normalization.mode = NormalizationMode::Identity;
            config.memory = EventRule { r.at("window"),    r.at("tau"),        r.at("max_segment"), r.at("min_gap"),
                                        r.at("live_tail"), r.at("max_events"), c.at("Q"),           0 };
            const MemoryEncoderShape shape { c.at("E"),  c.at("L"), c.at("A"), c.at("K"),
                                             c.at("dp"), c.at("Q"), c.at("P"), c.at("d") };
            EpisodeMemoryStage stage(config, MemoryEncoderInputs(shape, case_values(root / "ages.npy"),
                                                                 case_values(root / "prompt.npy"), closed));
            const auto rows     = case_values(root / "rows.npy");
            const auto features = case_values(root / "features.npy");
            CaseDevice device;
            device.features     = &features;
            device.frame_values = static_cast<size_t>(shape.anchor_rows) * shape.anchor_width;
            const size_t dim    = config.action_dim;
            uint64_t previous   = 0;
            size_t index        = 0;
            for (const auto& request_case : c.at("requests"))
            {
                const uint64_t step = request_case.at("step");
                ActionRequest request;
                request.model_coordinates = true;
                if (!request_case.at("assumed").get<bool>())
                {
                    request.history = std::span(rows).subspan(previous * dim, (step - previous) * dim);
                }
                const uint32_t block = stage.begin(request, device);
                device.rows_frame    = step;
                stage.write_inputs(device, nullptr);
                std::vector<std::string> problems;
                const auto& update = stage.update();
                if (update.request_step != step)
                {
                    problems.push_back(fmt::format("request step {}", update.request_step));
                }
                const auto& want_events = request_case.at("segments");
                if (update.segments.size() != want_events.size())
                {
                    problems.push_back(fmt::format("{} events against {}", update.segments.size(), want_events.size()));
                }
                for (size_t k = 0; k < std::min(update.segments.size(), want_events.size()); ++k)
                {
                    const auto& e      = want_events[k];
                    const auto& [s, t] = update.event_anchors[k];
                    const auto start   = update.anchors[s].frame;
                    const auto end     = update.anchors[t].frame;
                    if (update.segments[k].start != e[0] || update.segments[k].end != e[1] || start != e[2]
                        || end != e[3])
                    {
                        problems.push_back(fmt::format("event {}: ({},{}) frames {},{} against ({},{}) frames {},{}", k,
                                                       update.segments[k].start, update.segments[k].end, start, end,
                                                       e[0].get<uint64_t>(), e[1].get<uint64_t>(), e[2].get<uint64_t>(),
                                                       e[3].get<uint64_t>()));
                    }
                }
                if ((block == 0) != want_events.empty()) { problems.push_back(fmt::format("{} block rows", block)); }
                if (block > 0)
                {
                    const auto layout = test::slot_layout(shape, static_cast<uint32_t>(update.segments.size()),
                                                          device.inputs[MemoryEncoderInputs::Mask],
                                                          device.inputs[MemoryEncoderInputs::Anchors], closed);
                    for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
                    {
                        const auto want =
                            case_values(root / fmt::format("r{:02d}_{}.npy", index, MemoryEncoderInputs::Names[input]));
                        const auto& got  = input == MemoryEncoderInputs::Mask    ? layout.mask :
                                           input == MemoryEncoderInputs::Anchors ? layout.anchors :
                                                                                   device.inputs[input];
                        size_t differing = got.size() == want.size() ? 0 : want.size();
                        for (size_t i = 0; i < std::min(got.size(), want.size()); ++i)
                        {
                            // The cases close the mask with the float lowest, the engine with the BF16 lowest.
                            const bool closes = input == MemoryEncoderInputs::Mask && want[i] != 0.0f;
                            differing += closes ? got[i] != closed : got[i] != want[i];
                        }
                        compared += want.size();
                        if (differing)
                        {
                            problems.push_back(fmt::format("{}: {} of {} values differ",
                                                           MemoryEncoderInputs::Names[input], differing, want.size()));
                        }
                    }
                }
                if (!problems.empty())
                {
                    std::cout << fmt::format("FAIL {} request {} (step {}): {}\n", name, index, step,
                                             fmt::format("{}", fmt::join(problems, "; ")));
                    ++failures;
                }
                events += update.segments.size();
                // The answer: the next `horizon` executed rows (a later request without history assumes them).
                std::vector<float> answer(config.horizon * dim, 0.0f);
                const size_t available = std::min(answer.size(), rows.size() - std::min(rows.size(), step * dim));
                std::copy_n(rows.begin() + static_cast<std::ptrdiff_t>(step * dim), available, answer.begin());
                stage.commit(answer);
                previous = step;
                ++index;
                ++requests;
            }
        }
        std::cout << fmt::format("CASES {} cases, {} requests, {} events, {} input values compared, failures={}\n",
                                 cases.size(), requests, events, compared, failures);
        return failures ? 1 : 0;
    }

} // namespace

int main(int argc, char** argv)
{
    // `--memory-cases <dir>`: generated cases of the compile side's NumPy statement of the memory.
    if (argc == 3 && std::string_view(argv[1]) == "--memory-cases") { return check_cases(argv[2]); }
    try
    {
        test_inputs_and_requests();
        test_input_values();
        test_changed_rows_and_blocks();
        test_first_request_with_history();
        test_retry_after_the_vision();
        test_anchor_ring();
        test_written_rows();
        test_load_checks();
        test_worst_cases();
        test_build_time();
    }
    catch (const std::exception& error)
    {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << "episode memory stage tests passed\n";
    return 0;
}
