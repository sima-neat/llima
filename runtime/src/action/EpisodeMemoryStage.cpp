#include "action/EpisodeMemoryStage.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "package/PackageFiles.hpp"

namespace simaai::llima::action
{

    namespace
    {
        using Clock = std::chrono::steady_clock;

        double elapsed_ms(Clock::time_point since)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        }

        constexpr const char* MemoryAgeTable    = "npy_files/memory_age_embedding.npy";
        constexpr const char* MemoryPromptTable = "npy_files/memory_prompt_embedding.npy";

        std::vector<float> load_rows(FileProvider& files, const char* name, uint32_t width)
        {
            const auto array = load_npy(files, name);
            if (array.word_size != sizeof(float) || array.shape.size() != 2 || array.shape[1] != width)
            {
                throw std::runtime_error(fmt::format("{} must be float32 [rows, {}]", name, width));
            }
            return { array.data<float>(), array.data<float>() + array.num_vals };
        }
    } // namespace


    EpisodeMemoryStage::EpisodeMemoryStage(const ActionConfig& config, MemoryEncoderInputs inputs) :
        config_(config), memory_(config.memory.value(), config.action_dim), inputs_(std::move(inputs))
    {
        // Steady-state storage up front: the window and an answer, the events and their anchors.
        const auto& rule    = *config_.memory;
        const size_t answer = static_cast<size_t>(config_.output_horizon) * config_.action_dim;
        const size_t closes = static_cast<size_t>(rule.window) + 1;
        update_.window.reserve(static_cast<size_t>(rule.window) * config_.action_dim + answer);
        update_.closes.reserve(closes);
        update_.segments.reserve(closes);
        update_.anchors.reserve(2 * static_cast<size_t>(rule.max_events));
        update_.event_anchors.reserve(rule.max_events);
        update_.frames.reserve(static_cast<size_t>(rule.window) + 2);
        update_.new_features.reserve(1);
        executed_.reserve(answer);
        anchor_features_.reserve(2 * static_cast<size_t>(rule.max_events));
    }


    uint32_t EpisodeMemoryStage::begin(const ActionRequest& request, MemoryDevice& device)
    {
        if (device_frame_ && !memory_.features(*device_frame_))
        {
            auto features = memory_.take_storage();
            device.read_frame(false, features);
            memory_.keep(*device_frame_, std::move(features));
        }
        device_frame_.reset();

        const auto history = request.history;
        if (history.empty() || request.model_coordinates) { executed_.assign(history.begin(), history.end()); }
        else { executed_rows(history, config_, executed_); }
        memory_.begin(executed_, update_);
        const uint32_t events = static_cast<uint32_t>(update_.segments.size());
        const auto& shape     = inputs_.shape();
        return events == 0 ? 0 : shape.prompt_rows + events * shape.tokens_per_event;
    }


    void EpisodeMemoryStage::write_inputs(MemoryDevice& device, MemoryTiming* timing)
    {
        if (!update_.present()) { return; }
        const auto started = Clock::now();
        // The live tail ends at the step before this request, so its frame is nearly always this request's.
        const bool reads_request = std::any_of(update_.anchors.begin(), update_.anchors.end(),
                                               [](const auto& a) { return a.kind == AnchorSource::Kind::Request; });
        if (reads_request)
        {
            auto features = memory_.take_storage();
            device.read_frame(true, features);
            update_.new_features.emplace_back(update_.request_step, std::move(features));
            if (timing) { timing->read_ms = elapsed_ms(started); }
        }
        const auto build_started = Clock::now();
        anchor_features_.clear();
        for (const auto& anchor : update_.anchors)
        {
            switch (anchor.kind)
            {
                case AnchorSource::Kind::Kept: anchor_features_.push_back(memory_.features(anchor.frame)); break;
                case AnchorSource::Kind::Request:
                    anchor_features_.push_back(&update_.new_features.back().second);
                    break;
            }
        }
        inputs_.build(update_, anchor_features_);
        const auto upload_started = Clock::now();
        if (timing) { timing->input_ms.fill(0.0); }
        for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
        {
            const auto which = static_cast<MemoryEncoderInputs::Input>(input);
            if (which != MemoryEncoderInputs::Anchors && inputs_.changed(which))
            {
                const auto started = Clock::now();
                if (which == MemoryEncoderInputs::Mask)
                {
                    device.write_mask(inputs_.mask(), inputs_.changed_rows(which));
                }
                else { device.write(which, inputs_.values(which), inputs_.changed_rows(which)); }
                if (timing) { timing->input_ms[input] = elapsed_ms(started); }
            }
        }
        const auto blocks_started = Clock::now();
        const auto blocks         = inputs_.changed_blocks();
        for (size_t block = 0; block < blocks.size(); ++block)
        {
            if (blocks[block]) { device.write_anchor_block(block, inputs_.anchor_block(block)); }
        }
        if (timing)
        {
            timing->input_ms[MemoryEncoderInputs::Anchors] = elapsed_ms(blocks_started);
            timing->build_ms  = std::chrono::duration<double, std::milli>(upload_started - build_started).count();
            timing->upload_ms = elapsed_ms(upload_started);
        }
    }


    void EpisodeMemoryStage::commit(std::span<const float> robot_actions)
    {
        executed_rows(robot_actions, config_, executed_);
        memory_.commit(update_, executed_);
        device_frame_ = update_.request_step;
    }


    void EpisodeMemoryStage::clear()
    {
        memory_.clear();
        inputs_.forget();
        device_frame_.reset();
    }


    MemoryEncoderShape make_memory_encoder_shape(const ActionConfig& config,
                                                 uint32_t hidden,
                                                 uint32_t prompt_rows,
                                                 uint32_t age_rows,
                                                 const InputShapeLookup& input_shape)
    {
        const auto& rule = config.memory.value();
        MemoryEncoderShape shape;
        shape.events           = rule.max_events;
        shape.action_dim       = config.action_dim;
        shape.tokens_per_event = rule.tokens_per_event;
        shape.prompt_rows      = prompt_rows;
        shape.width            = hidden;
        shape.anchor_width     = hidden;
        if (rule.max_age != 0 && rule.max_age != age_rows)
        {
            throw std::runtime_error(fmt::format(
                "policy_contract.json: memory.max_age is {}; the age table has {} rows", rule.max_age, age_rows));
        }
        if (config.cameras.size() != 1)
        {
            throw std::runtime_error(fmt::format("policy_contract.json: cameras: a policy with memory anchors its "
                                                 "events at the frames of one camera, not {}",
                                                 config.cameras.size()));
        }
        size_t embeds = 0;
        for (size_t i = 0; i < config.segments.size(); ++i)
        {
            const auto& segment = config.segments[i];
            if (segment.kind == PrefixSegment::Kind::Image && !segment.always_masked)
            {
                shape.anchor_rows = segment.rows;
            }
            if (segment.kind != PrefixSegment::Kind::Embeds) { continue; }
            ++embeds;
            if (i != 0 || segment.rows != shape.slot_rows())
            {
                throw std::runtime_error(
                    fmt::format("vla_config.json: prefix.segments[{}]: the memory's embeds segment "
                                "is the first, of {} + {} x {} = {} rows (it has {})",
                                i, prompt_rows, shape.events, shape.tokens_per_event, shape.slot_rows(), segment.rows));
            }
        }
        if (embeds != 1)
        {
            throw std::runtime_error(fmt::format("vla_config.json: prefix.segments: a policy with memory writes one "
                                                 "embeds segment, not {}",
                                                 embeds));
        }
        if (shape.anchor_rows == 0)
        {
            throw std::runtime_error("vla_config.json: prefix.segments: a policy with memory needs its camera's image "
                                     "segment");
        }
        // The segment rows L come from the encoder; the others must agree with the package.
        const auto segments = input_shape(MemoryEncoderInputs::Names[MemoryEncoderInputs::Segments]);
        if (!segments || segments->size() < 2)
        {
            throw std::runtime_error("units.json: a policy with memory needs a unit reading input:memory_segments");
        }
        shape.segment_rows = (*segments)[segments->size() - 2];
        if (shape.segment_rows <= rule.max_segment + 1)
        {
            throw std::runtime_error(fmt::format("units.json: input:memory_segments has {} rows per event; a segment "
                                                 "of memory.max_segment {} needs {}",
                                                 shape.segment_rows, rule.max_segment, rule.max_segment + 2));
        }
        for (size_t input = 0; input < MemoryEncoderInputs::Count; ++input)
        {
            const auto name   = MemoryEncoderInputs::Names[input];
            const auto wanted = MemoryEncoderInputs::dimensions(shape, static_cast<MemoryEncoderInputs::Input>(input));
            const auto found  = input_shape(name);
            std::vector<size_t> squeezed;
            if (found)
            {
                auto first = std::find_if(found->begin(), found->end(), [](uint32_t d) { return d != 1; });
                if (first == found->end()) { first = found->end() - 1; }
                squeezed.assign(first, found->end());
            }
            auto expected = wanted;
            while (expected.size() > 1 && expected.front() == 1) { expected.erase(expected.begin()); }
            if (squeezed != expected)
            {
                throw std::runtime_error(fmt::format(
                    "units.json: input:{} must be [{}] (leading 1s aside), got {}", name, fmt::join(wanted, ", "),
                    found ? fmt::format("[{}]", fmt::join(*found, ", ")) : std::string("no unit reading it")));
            }
        }
        return shape;
    }


    MemoryEncoderInputs load_memory_encoder_inputs(const ActionConfig& config,
                                                   FileProvider& files,
                                                   uint32_t hidden,
                                                   const InputShapeLookup& input_shape,
                                                   std::string_view mask_dtype)
    {
        // The mask is kept in BF16 for either port dtype (a float32 port takes it widened).
        const auto closed = static_cast<float>(std::numeric_limits<Eigen::bfloat16>::lowest());
        if (mask_dtype != "float32" && mask_dtype != "bfloat16")
        {
            throw std::runtime_error(fmt::format("units.json: input:{} is {}; a memory mask is float32 or bfloat16",
                                                 MemoryEncoderInputs::Names[MemoryEncoderInputs::Mask], mask_dtype));
        }
        auto ages        = load_rows(files, MemoryAgeTable, hidden);
        auto prompt      = load_rows(files, MemoryPromptTable, hidden);
        const auto shape = make_memory_encoder_shape(config, hidden, static_cast<uint32_t>(prompt.size() / hidden),
                                                     static_cast<uint32_t>(ages.size() / hidden), input_shape);
        return MemoryEncoderInputs(shape, std::move(ages), std::move(prompt), closed);
    }

} // namespace simaai::llima::action
