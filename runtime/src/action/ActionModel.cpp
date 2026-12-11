#include "ActionModel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <list>

#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <sys/stat.h>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "GenerationTypes.hpp"
#include "ImageProcessor.hpp"
#include "TextStreamer.hpp"
#include "Tokenizer.hpp"
#include "action/ActionConfig.hpp"
#include "action/ActionHost.hpp"
#include "action/ActionProgram.hpp"
#include "action/CameraProcessors.hpp"
#include "action/ContractRecipe.hpp"
#include "action/EpisodeMemoryStage.hpp"
#include "language/LanguageModelState.hpp"
#include "language/LayerExecutor.hpp"
#include "language/LinearLayerPorts.hpp"
#include "language/RequestScope.hpp"
#include "language/RopeUtils.hpp"
#include "mla/RuntimeContext.hpp"
#include "package/PackageFiles.hpp"
#include "text/TokenizerVocab.hpp"
#include "vlm/ImageProcessorSettings.hpp"
#include "vlm/VisionModel.hpp"

namespace simaai::llima
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double elapsed_ms(Clock::time_point since)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        }

        // One accelerator phase in profile mode: wall time including its host-side queueing, and the
        // MLA statistics of its queue.
        struct PhaseTime
        {
            double wall_ms   = 0;
            double tile_ms   = 0;
            size_t jobs      = 0;
            double queue_ms  = 0; // First submit to last wait.
            double submit_ms = 0; // Host time inside the submit calls.
            double reap_ms   = 0; // Summed per-job submit-to-reap time.

            void add_queue(const RuntimeContext::QueueStats& stats)
            {
                submit_ms += stats.submit_us / 1000.0;
                reap_ms += stats.reap_us / 1000.0;
                tile_ms += stats.tile_us / 1000.0;
                queue_ms += stats.wall_us / 1000.0;
                jobs += stats.jobs;
            }
        };

        // Phases of one request in profile mode (SIMA_LLIMA_RUN_PROFILE), logged as one line.
        struct RequestTiming
        {
            double host_ms = 0; // Inputs: state, prompt and tokens, images, prefix layout, noise.
            // Parts of host_ms: the prompt and its tokens, each camera's preprocessing, the prefix layout.
            double prompt_ms = 0;
            std::vector<double> image_ms;
            std::vector<double> adopt_ms; // Per prepared camera: the MLA import or the cache lookup (-1: not prepared).
            double layout_ms = 0;
            double source_ms = -1; // Template-mixture source: run the request units, read the prior, x0 (-1: none).
            double masks_ms  = 0;  // Part of the prefix phase: prefix mask, head masks (when the layout changed).
            PhaseTime vision;
            PhaseTime prefix;        // Prefix inputs, units writing prefix rows, and the prefix itself.
            PhaseTime request;       // Units after the prefix (K/V producers).
            PhaseTime steps;         // Every step's queue.
            double step_host_ms = 0; // Per step: encode, upload and queue x; read v; Euler.
            double post_ms      = 0;
            double total_ms     = 0;
            action::MemoryTiming memory; // Policies with memory.
        };

        // The episode memory's view of the device: the prefix's image rows, where the vision writes the request
        // frame's features, and the memory encoder's inputs.
        class DeviceMemory final : public action::MemoryDevice
        {
        public:

            DeviceMemory(MlaBuffer& embeds, action::ActionProgram& program, uint32_t image_row, uint32_t image_rows) :
                embeds_(embeds), program_(program), image_rows_(image_rows),
                width_(static_cast<uint32_t>(embeds.get_shape().back())),
                pitch_(embeds.get_buf_len(std::vector<uint32_t> { 1, width_ })),
                offset_(static_cast<size_t>(image_row) * pitch_)
            {}

            void read_frame(bool run_queued, action::MemoryFeatures& features) override
            {
                if (run_queued) { MlaModelWithBuffer::run_queue(); }
                embeds_.invalidate_cache(offset_, image_rows_ * pitch_);
                features.resize(static_cast<size_t>(image_rows_) * width_);
                const auto* rows = static_cast<const std::byte*>(embeds_.get_virtual_addr()) + offset_;
                for (size_t row = 0; row < image_rows_; ++row)
                {
                    std::memcpy(features.data() + row * width_, rows + row * pitch_, width_ * sizeof(Eigen::bfloat16));
                }
            }

            void write(action::MemoryEncoderInputs::Input input,
                       std::span<const float> values,
                       std::span<const uint8_t> rows) override
            {
                program_.upload_input(action::MemoryEncoderInputs::Names[input], values, rows);
            }

            void write_mask(std::span<const Eigen::bfloat16> values, std::span<const uint8_t> rows) override
            {
                program_.upload_input(action::MemoryEncoderInputs::Names[action::MemoryEncoderInputs::Mask], values,
                                      rows);
            }

            void write_anchor_block(size_t block, std::span<const Eigen::bfloat16> values) override
            {
                program_.upload_input_rows(action::MemoryEncoderInputs::Names[action::MemoryEncoderInputs::Anchors],
                                           block * image_rows_, values);
            }

        private:

            MlaBuffer& embeds_;
            action::ActionProgram& program_;
            uint32_t image_rows_ = 0;
            uint32_t width_      = 0;
            size_t pitch_        = 0;
            size_t offset_       = 0;
        };

    } // namespace


    struct ActionModel::Impl
    {
        Impl(const std::filesystem::path& model_path, ActionModelOptions options);

        // Host-side inputs of one request.
        struct PreparedInputs
        {
            std::vector<float> state; // Normalized and clipped.
            std::vector<uint32_t> tokens;
            std::vector<uint8_t> present; // Per camera.
            std::vector<std::vector<Eigen::bfloat16>> pixels;
            std::vector<MlaBuffer*> adopted; // Per camera: the caller's prepared encoder input, or null.
            action::PrefixLayout layout;
            bool layout_changed = true;
            std::vector<float> x; // The flow-matching sample, [compiled horizon, action lanes].
        };

        ActionResult run(const ActionRequest& request);
        void validate(const ActionRequest& request) const;
        // `memory_rows`: the memory block's rows (policies with memory).
        PreparedInputs prepare_inputs(const ActionRequest& request, RequestTiming* timing, uint32_t memory_rows);
        // Queues the images, the prefix and the request units; runs the MLA queue only in profile mode.
        void queue_request_phase(const PreparedInputs& inputs, RequestTiming* timing);
        // The step loop: the first step's queue also runs everything queue_request_phase left queued.
        void integrate(std::vector<float>& x,
                       const action::PrefixLayout& prefix,
                       RequestScope& scope,
                       RequestTiming* timing);
        // Profile mode: runs the queued phase and records it.
        static void finish_phase(PhaseTime& phase, Clock::time_point started);
        std::vector<uint32_t> make_tokens(const ActionRequest& request, std::span<const float> normalized_state);
        void write_constant_rows();
        // A template-mixture source: runs what is queued, reads the prior unit's outputs and turns the draws
        // in x into x0.
        // Returns the mixture component the flow starts from.
        uint32_t start_flow(std::vector<float>& x, RequestTiming* timing);
        std::vector<float> source_logits;
        std::vector<float> source_coefficients;

        std::shared_ptr<FileProvider> files;
        action::ActionConfig config;
        std::shared_ptr<ModelResources<VlmConfig>> resources;
        std::unique_ptr<Tokenizer> tokenizer;
        std::unique_ptr<TextStreamer> streamer;
        std::unique_ptr<VisionModel> vision;
        std::vector<std::unique_ptr<ImageProcessor>> image_processors; // Per camera.
        std::unique_ptr<LanguageModel> language;
        std::unique_ptr<action::ActionProgram> program;
        // Policies with an episode memory only.
        std::unique_ptr<action::EpisodeMemoryStage> memory;
        std::unique_ptr<DeviceMemory> memory_device;
        ActionModelInfo info;

        // First prefix row of each camera's image segment, and of the language segment.
        std::vector<std::optional<uint32_t>> camera_rows;
        uint32_t language_row = 0;
        // Last prefix layout uploaded; an unchanged layout keeps the device mask and RoPE rows.
        std::optional<action::PrefixLayout> uploaded_layout;
        // Prefix-only language models with linear-attention layers: their per-row valid flags (null otherwise).
        MlaBuffer* linear_valid_flags = nullptr;
        // Whether a unit binds a row counted from the end of the valid rows, or the next RoPE position.
        bool needs_valid_end     = false;
        bool needs_next_position = false;
        std::mt19937_64 generator { std::random_device {}() };
        // SIMA_LLIMA_RUN_PROFILE: run each phase as its own queue and log its times.
        const bool profile = get_env_flag("SIMA_LLIMA_RUN_PROFILE", false);
        std::mutex mutex;
        std::optional<ImageProcessorSettings> processor_settings; // Read when a camera needs them.

        // Imports of callers' prepared encoder inputs, per camera, most recently used first. A dma-buf is
        // identified by its inode while the import's duplicate fd keeps it alive; the offset is part of the key.
        struct AdoptedInput
        {
            dev_t device    = 0;
            ino_t inode     = 0;
            uint64_t offset = 0;
            std::unique_ptr<MlaBuffer> buffer;
        };
        static constexpr size_t MaxAdoptedPerCamera = 8;
        std::vector<std::list<AdoptedInput>> adopted_inputs;
        MlaBuffer* adopt(size_t slot, const PreparedCamera& prepared);
    };


    ActionModel::Impl::Impl(const std::filesystem::path& model_path, ActionModelOptions options) :
        files(options.files ? std::move(options.files) : std::make_shared<DiskFileProvider>(model_path)),
        config(action::load_action_config(*files))
    {
        static_assert(sizeof(SIMA_LMM_PLATFORM_VERSION) > 1, "SIMA_LMM_PLATFORM_VERSION is empty");
        action::check_versions(config, SIMA_LMM_PACKAGE_VERSION, SIMA_LMM_PLATFORM_VERSION);
        resources            = ModelResources<VlmConfig>::acquire(model_path, files);
        const auto& backbone = resources->cfg;
        if (!backbone.prefix)
        {
            throw std::runtime_error(
                fmt::format("{} has a vlm_config.json; it is not an action-model package", model_path.string()));
        }
        if (backbone.prefix->tokens != config.prefix_tokens)
        {
            throw std::runtime_error("vla_config.json: prefix.tokens disagrees with the backbone prefix");
        }

        tokenizer = Tokenizer::from_hf_json(*files->open_stream(config.instruction.tokenizer));
        action::check_tokenizer_vocabulary(get_vocab_size(*tokenizer), backbone.lm_cfg.token_cfg.vocab_size);
        streamer = std::make_unique<TextStreamer>(tokenizer.get(), std::nullopt, [](const std::string&, bool, bool) {});

        // Rows of each segment.
        camera_rows.resize(config.cameras.size());
        uint32_t row = 0;
        for (const auto& segment : config.segments)
        {
            if (segment.kind == action::PrefixSegment::Kind::Image && !segment.always_masked)
            {
                if (!backbone.mm_cfg || backbone.mm_cfg->mm_tokens_per_image != segment.rows)
                {
                    throw std::runtime_error(fmt::format("vla_config.json: an image segment has {} rows; the encoder "
                                                         "writes {}",
                                                         segment.rows,
                                                         backbone.mm_cfg ? backbone.mm_cfg->mm_tokens_per_image : 0));
                }
                if (camera_rows[segment.slot])
                {
                    throw std::runtime_error(
                        fmt::format("vla_config.json: camera slot {} appears twice", segment.slot));
                }
                camera_rows[segment.slot] = row;
            }
            if (segment.kind == action::PrefixSegment::Kind::Language) { language_row = row; }
            row += segment.rows;
        }

        const bool uses_images =
            std::any_of(camera_rows.begin(), camera_rows.end(), [](auto r) { return r.has_value(); });
        if (uses_images)
        {
            if (!backbone.supports_image()) { throw std::runtime_error("The backbone has no image encoder"); }
            if (backbone.vm_cfg && backbone.vm_cfg->image_sizes.size() == 2)
            {
                action::check_camera_sizes(config, backbone.vm_cfg->image_sizes[0], backbone.vm_cfg->image_sizes[1],
                                           backbone.vm_cfg->spatial_patch_size);
            }
            vision = std::make_unique<VisionModel>(model_path, files);
            vision->define_input_slots(config.cameras.size());
            image_processors = action::make_camera_processors(config, backbone, *files);
            // What a caller must prepare per camera: the buffer vision_ifm is sized by, checked against the
            // first vision program's input descriptor.
            const auto shape = ImageProcessor::encoder_input_shape(backbone);
            uint64_t bytes   = 2;
            for (const auto dim : shape) { bytes *= dim; }
            if (const auto described = vision->get_input_bytes(); described != 0 && described != bytes)
            {
                throw std::runtime_error(fmt::format("The vision graph's input takes {} bytes; the encoder input "
                                                     "[{}] of BF16 has {}",
                                                     described, fmt::join(shape, ", "), bytes));
            }
            for (const auto& camera : config.cameras)
            {
                info.camera_inputs.push_back(action::make_camera_input(camera, shape, bytes));
                if (camera.resize == action::CameraSpec::Resize::ShortestEdgeCrop && !processor_settings)
                {
                    processor_settings = read_image_processor_settings(backbone, *files);
                }
            }
            adopted_inputs.resize(config.cameras.size());
        }

        language = std::make_unique<LanguageModel>(model_path, std::set<uint32_t> {}, std::nullopt, std::nullopt,
                                                   *streamer, files, 1);
        language->get_buffer("input_embeds").clear();
        // Deepstack features are added at every prefix row; only image rows are written per request.
        for (size_t i = 0; backbone.vm_cfg && i < backbone.vm_cfg->deepstack_visual_indexes.size(); ++i)
        {
            language->get_buffer(fmt::format("deepstack_feature_l{}_active_cache", i)).clear();
        }
        write_constant_rows();
        const auto host_inputs = config.memory ? std::span<const std::string_view>(action::MemoryEncoderInputs::Names) :
                                                 std::span<const std::string_view> {};
        program                = std::make_unique<action::ActionProgram>(
            config, action::load_units(*files), *files,
            [this](const std::string& name) -> MlaBuffer* {
                return language->has_buffer(name) ? &language->get_buffer(name) : nullptr;
            },
            host_inputs);
        needs_valid_end     = program->binds_prefix_end();
        needs_next_position = program->binds_next_position();
        if (language->has_linear_attention_layers())
        {
            // Each prefix starts from a zero state the linear layers read; nothing writes it.
            language->get_buffer(std::string(LinearPrefixZeroConv)).clear();
            language->get_buffer(std::string(LinearPrefixZeroState)).clear();
            linear_valid_flags = &language->get_buffer("linear_valid_mask");
        }
        const bool has_embeds = std::any_of(config.segments.begin(), config.segments.end(), [](const auto& segment) {
            return segment.kind == action::PrefixSegment::Kind::Embeds;
        });
        if (has_embeds && !config.memory)
        {
            throw std::runtime_error("vla_config.json: an embeds segment needs the policy component that fills it "
                                     "(policy_contract.json memory)");
        }
        if (linear_valid_flags || needs_valid_end || has_embeds) { action::check_language_last(config); }
        if (config.memory)
        {
            // The anchors are the rows the vision writes into the prefix: plain BF16 features.
            if (backbone.pipeline_cfg.quantize_embeddings
                || (backbone.vm_cfg && !backbone.vm_cfg->deepstack_visual_indexes.empty()))
            {
                throw std::runtime_error("vlm_config.json: a policy with memory needs unquantized embeddings and no "
                                         "deepstack features");
            }
            auto inputs = action::load_memory_encoder_inputs(
                config, *files, backbone.lm_cfg.hidden_size,
                [this](std::string_view name) { return program->get_input_shape(name); },
                program->get_input_dtype(action::MemoryEncoderInputs::Names[action::MemoryEncoderInputs::Mask]));
            const uint32_t anchor_rows = inputs.shape().anchor_rows;
            memory                     = std::make_unique<action::EpisodeMemoryStage>(config, std::move(inputs));
            memory_device              = std::make_unique<DeviceMemory>(language->get_buffer("input_embeds"), *program,
                                                                        camera_rows.front().value(), anchor_rows);
        }
        if (config.flow_source.type == action::FlowSource::Type::TemplateMixture)
        {
            const size_t k = config.flow_source.components;
            for (const auto& [name, count] :
                 { std::pair { action::SourceLogitsBuffer, k }, std::pair { action::SourceCoefficientsBuffer, 2 * k } })
            {
                if (program->get_output_size(name) != count)
                {
                    throw std::runtime_error(fmt::format("units.json: a template-mixture source needs a unit writing "
                                                         "buffer:{} of {} values",
                                                         name, count));
                }
            }
            source_logits.resize(k);
            source_coefficients.resize(2 * k);
        }

        info.family           = config.family;
        info.state_keys       = config.state_keys;
        info.state_dim        = config.state_dim;
        info.action_dim       = config.action_dim;
        info.action_lanes     = config.action_lanes;
        info.horizon          = config.output_horizon;
        info.compiled_horizon = config.horizon;
        info.num_steps        = config.integrator.num_steps;
        for (const auto& camera : config.cameras) { info.cameras.emplace_back(camera.key); }
        resources->logger->info("Action model {} loaded: {} cameras, {} prefix rows, {} units, {} steps", config.family,
                                config.cameras.size(), config.prefix_tokens, program->get_unit_count(),
                                config.integrator.num_steps);
    }


    void ActionModel::Impl::write_constant_rows()
    {
        uint32_t row = 0;
        for (const auto& segment : config.segments)
        {
            if (segment.kind == action::PrefixSegment::Kind::Constant)
            {
                language->write_prefix_embeddings(segment.tokens, static_cast<uint16_t>(row));
            }
            row += segment.rows;
        }
    }


    void ActionModel::Impl::validate(const ActionRequest& request) const
    {
        action::check_request(request, config, info.camera_inputs,
                              resources->cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope");
    }


    std::vector<uint32_t> ActionModel::Impl::make_tokens(const ActionRequest& request,
                                                         std::span<const float> normalized_state)
    {
        if (!request.tokens.empty()) { return { request.tokens.begin(), request.tokens.end() }; }
        const auto prompt = action::build_prompt(config.instruction, request.instruction, normalized_state);
        auto ids          = tokenizer->encode(prompt, config.instruction.add_bos);
        const auto count  = ids.size();
        if (action::fit_instruction_tokens(ids, config.instruction))
        {
            resources->logger->warn("Instruction truncated from {} to {} tokens", count, ids.size());
        }
        return ids;
    }


    ActionModel::Impl::PreparedInputs
    ActionModel::Impl::prepare_inputs(const ActionRequest& request, RequestTiming* timing, uint32_t memory_rows)
    {
        PreparedInputs inputs;
        inputs.state  = action::make_model_state(request.state, request.model_coordinates, config);
        auto started  = Clock::now();
        inputs.tokens = make_tokens(request, inputs.state);
        if (timing)
        {
            timing->prompt_ms = elapsed_ms(started);
            timing->image_ms.assign(config.cameras.size(), 0.0);
            timing->adopt_ms.assign(config.cameras.size(), -1.0);
        }
        inputs.present.resize(config.cameras.size());
        inputs.pixels.resize(config.cameras.size());
        inputs.adopted.assign(config.cameras.size(), nullptr);
        std::vector<size_t> cameras;
        for (size_t slot = 0; slot < config.cameras.size(); ++slot)
        {
            if (!request.prepared.empty() && request.prepared[slot].dmabuf_fd >= 0)
            {
                const auto adopt_started = Clock::now();
                inputs.adopted[slot]     = adopt(slot, request.prepared[slot]);
                inputs.present[slot]     = 1;
                if (timing) { timing->adopt_ms[slot] = elapsed_ms(adopt_started); }
                continue;
            }
            inputs.present[slot] = !request.images.empty() && !request.images[slot].empty();
            if (inputs.present[slot] && camera_rows[slot]) { cameras.push_back(slot); }
        }
        const auto preprocess = [&](size_t slot) {
            const auto camera_started = Clock::now();
            inputs.pixels[slot]       = image_processors[slot]->preprocess(request.images[slot]);
            if (timing) { timing->image_ms[slot] = elapsed_ms(camera_started); }
        };
        {
            // Every camera after the first on its own thread, the first on this one. The futures join in
            // slot order, so a failure surfaces as the serial path's would. A resize on a worker thread
            // does not get OpenCV's pool (A65, a 512 x 512 camera: 5.9 against 1.3 ms); resizing every camera
            // here first would save about 2 ms, not worth the split.
            std::vector<std::future<void>> others;
            for (size_t i = 1; i < cameras.size(); ++i)
            {
                others.push_back(std::async(std::launch::async, preprocess, cameras[i]));
            }
            if (!cameras.empty()) { preprocess(cameras.front()); }
            for (auto& other : others) { other.get(); }
        }
        started       = Clock::now();
        inputs.layout = action::make_prefix_layout(
            config.segments, language->get_prefix_width(), inputs.present, static_cast<uint32_t>(inputs.tokens.size()),
            memory ? std::span<const uint32_t>(&memory_rows, 1) : std::span<const uint32_t> {});
        if (needs_valid_end) { inputs.layout.valid_end = action::find_valid_end(inputs.layout); }
        if (needs_next_position)
        {
            inputs.layout.next_position =
                resources->cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope" ?
                    make_prefix_mrope_next_position(resources->cfg, inputs.layout.valid, inputs.layout.image) :
                    inputs.layout.valid_rows;
        }
        inputs.layout_changed = !uploaded_layout || uploaded_layout->valid != inputs.layout.valid
                                || uploaded_layout->cumulative != inputs.layout.cumulative;
        if (timing) { timing->layout_ms = elapsed_ms(started); }
        inputs.x.resize(static_cast<size_t>(config.horizon) * config.action_lanes);
        if (request.noise.empty())
        {
            std::normal_distribution<float> normal;
            for (auto& value : inputs.x) { value = normal(generator); }
        }
        else { std::copy(request.noise.begin(), request.noise.end(), inputs.x.begin()); }
        return inputs;
    }


    void ActionModel::Impl::finish_phase(PhaseTime& phase, Clock::time_point started)
    {
        RuntimeContext::get_instance().last_queue = {};
        MlaModelWithBuffer::run_queue();
        phase.add_queue(RuntimeContext::get_instance().last_queue);
        phase.wall_ms += elapsed_ms(started);
    }


    void ActionModel::Impl::queue_request_phase(const PreparedInputs& inputs, RequestTiming* timing)
    {
        auto started = Clock::now();
        for (size_t slot = 0; slot < config.cameras.size(); ++slot)
        {
            if (!inputs.present[slot] || !camera_rows[slot]) { continue; }
            auto outputs = language->make_prefix_image_outputs(*camera_rows[slot]);
            if (inputs.adopted[slot]) { vision->queue_model(MlaBufferSlice { inputs.adopted[slot] }, &outputs); }
            else { vision->queue_model(slot, inputs.pixels[slot], &outputs); }
        }
        if (timing)
        {
            finish_phase(timing->vision, started);
            started = Clock::now();
        }
        if (memory) { memory->write_inputs(*memory_device, timing ? &timing->memory : nullptr); }

        program->upload_state(inputs.state);
        // An unchanged layout keeps the device masks and RoPE rows.
        uploaded_layout.reset();
        if (inputs.layout_changed)
        {
            const auto masks_started = Clock::now();
            const auto mask          = language->map_prefix_mask();
            action::write_prefix_mask(inputs.layout, mask.bytes, mask.row_bytes);
            language->flush_prefix_mask();
            program->upload_masks(inputs.layout);
            if (linear_valid_flags)
            {
                const auto flags = action::make_valid_flags(inputs.layout, linear_valid_flags->get_shape().front());
                linear_valid_flags->upload(flags.data());
            }
            if (timing) { timing->masks_ms = elapsed_ms(masks_started); }
        }
        program->queue_request(true, inputs.layout);
        language->queue_prefix({ .token_ids = inputs.tokens,
                                 .token_row = static_cast<uint16_t>(language_row),
                                 .valid     = inputs.layout_changed ? std::span<const uint8_t>(inputs.layout.valid) :
                                                                      std::span<const uint8_t> {},
                                 .image     = inputs.layout.image });
        if (timing)
        {
            finish_phase(timing->prefix, started);
            started = Clock::now();
        }

        program->queue_request(false, inputs.layout);
        if (timing) { finish_phase(timing->request, started); }
    }


    void ActionModel::Impl::integrate(std::vector<float>& x,
                                      const action::PrefixLayout& prefix,
                                      RequestScope& scope,
                                      RequestTiming* timing)
    {
        std::vector<float> velocity(x.size());
        const auto& integrator = config.integrator;
        for (uint32_t step = 0; step < integrator.num_steps; ++step)
        {
            scope.throw_if_cancelled();
            auto started = Clock::now();
            program->upload_actions(x);
            program->queue_step(step, prefix);
            if (timing)
            {
                timing->step_host_ms += elapsed_ms(started);
                started = Clock::now();
                finish_phase(timing->steps, started);
                started = Clock::now();
            }
            else { MlaModelWithBuffer::run_queue(); }
            program->download_velocity(velocity);
            action::euler_step(x, velocity, integrator.dt);
            if (timing) { timing->step_host_ms += elapsed_ms(started); }
        }
    }


    ActionResult ActionModel::Impl::run(const ActionRequest& request)
    {
        std::lock_guard lock(mutex);
        validate(request);
        if (request.stop.stop_requested()) { throw RequestCancelledError("Request was interrupted"); }
        const auto started = Clock::now();
        RequestTiming timing;
        RequestTiming* phases = profile ? &timing : nullptr;

        // The memory's view of the episode comes first: it may read the previous frame before the vision runs.
        const uint32_t memory_rows = memory ? memory->begin(request, *memory_device) : 0;
        auto inputs                = prepare_inputs(request, phases, memory_rows);
        timing.host_ms             = elapsed_ms(started);

        // Accelerator work: one queue for the images, the prefix, the producers and the first step;
        // then one queue per step, synchronized where the host integrates the velocity.
        TextStreamer::RequestOptions silent;
        silent.streaming = false;
        RequestScope scope(*language, nullptr, std::move(silent), request.stop);
        scope.start();
        std::optional<uint32_t> source_component;
        {
            auto execution = LayerExecutor::lock_execution();
            queue_request_phase(inputs, phases);
            if (config.flow_source.type == action::FlowSource::Type::TemplateMixture)
            {
                source_component = start_flow(inputs.x, phases);
            }
            integrate(inputs.x, inputs.layout, scope, phases);
            uploaded_layout = std::move(inputs.layout);
        }
        scope.finish();
        scope.throw_if_cancelled();

        const auto post_started = Clock::now();
        ActionResult result;
        result.horizon          = config.output_horizon;
        result.action_dim       = config.action_dim;
        result.source_component = source_component;
        result.actions = action::postprocess_actions(inputs.x, config.output_horizon, config.action_lanes, config,
                                                     request.state, request.model_coordinates);
        if (memory)
        {
            // The memory keeps what the robot executes: the answer in robot units, the stop rule applied.
            if (request.model_coordinates)
            {
                memory->commit(action::postprocess_actions(inputs.x, config.output_horizon, config.action_lanes, config,
                                                           request.state, false));
            }
            else { memory->commit(result.actions); }
        }
        if (phases)
        {
            timing.post_ms  = elapsed_ms(post_started);
            timing.total_ms = elapsed_ms(started);
            // Keys are stable; tools parse this line.
            const auto phase = [](const char* name, const PhaseTime& t) {
                return fmt::format("{0}_ms={1:.3f} {0}_mla_ms={2:.3f} {0}_tile_ms={3:.3f} {0}_jobs={4} "
                                   "{0}_submit_ms={5:.3f} {0}_reap_ms={6:.3f}",
                                   name, t.wall_ms, t.queue_ms, t.tile_ms, t.jobs, t.submit_ms, t.reap_ms);
            };
            std::string images;
            for (size_t slot = 0; slot < timing.image_ms.size(); ++slot)
            {
                // A prepared camera has no camera transform: its key is the import (or cache lookup) instead.
                if (timing.adopt_ms[slot] >= 0.0)
                {
                    images += fmt::format(" host_adopt{}_ms={:.3f}", slot, timing.adopt_ms[slot]);
                }
                else { images += fmt::format(" host_image{}_ms={:.3f}", slot, timing.image_ms[slot]); }
            }
            if (timing.source_ms >= 0.0) { images += fmt::format(" host_source_ms={:.3f}", timing.source_ms); }
            if (memory)
            {
                const auto& m = timing.memory;
                images += fmt::format(" memory_events={} host_memory_read_ms={:.3f} host_memory_build_ms={:.3f} "
                                      "host_memory_upload_ms={:.3f}",
                                      memory->update().segments.size(), m.read_ms, m.build_ms, m.upload_ms);
                for (size_t input = 0; input < action::MemoryEncoderInputs::Count; ++input)
                {
                    images +=
                        fmt::format(" host_{}_ms={:.3f}", action::MemoryEncoderInputs::Names[input], m.input_ms[input]);
                }
            }
            resources->logger->info("action-timing host_ms={:.3f} host_prompt_ms={:.3f}{} host_layout_ms={:.3f} "
                                    "masks_ms={:.3f} {} {} {} {} step_host_ms={:.3f} post_ms={:.3f} total_ms={:.3f}",
                                    timing.host_ms, timing.prompt_ms, images, timing.layout_ms, timing.masks_ms,
                                    phase("vision", timing.vision), phase("prefix", timing.prefix),
                                    phase("request", timing.request), phase("steps", timing.steps), timing.step_host_ms,
                                    timing.post_ms, timing.total_ms);
        }
        return result;
    }


    uint32_t ActionModel::Impl::start_flow(std::vector<float>& x, RequestTiming* timing)
    {
        const auto started = Clock::now();
        // The prior unit runs after the prefix; its outputs decide x0 before the first step.
        MlaModelWithBuffer::run_queue();
        program->download_output(action::SourceLogitsBuffer, source_logits);
        program->download_output(action::SourceCoefficientsBuffer, source_coefficients);
        const auto chosen = action::flow_start(config.flow_source, source_logits, source_coefficients, x,
                                               config.horizon, config.action_lanes);
        if (timing)
        {
            timing->source_ms = elapsed_ms(started);
            // Keys are stable; tools parse this line: the template chosen and the prior's logits as read.
            resources->logger->info("action-source template={} logits={:.6f}", chosen, fmt::join(source_logits, ","));
        }
        return chosen;
    }


    MlaBuffer* ActionModel::Impl::adopt(size_t slot, const PreparedCamera& prepared)
    {
        const auto& key = config.cameras[slot].key;
        struct stat status
        {};
        if (fstat(prepared.dmabuf_fd, &status) != 0)
        {
            throw std::invalid_argument(fmt::format("Camera {}: prepared fd {} is not open", key, prepared.dmabuf_fd));
        }
        auto& cache = adopted_inputs[slot];
        for (auto it = cache.begin(); it != cache.end(); ++it)
        {
            if (it->device == status.st_dev && it->inode == status.st_ino && it->offset == prepared.offset)
            {
                cache.splice(cache.begin(), cache, it);
                return cache.front().buffer.get();
            }
        }
        const auto& input = info.camera_inputs[slot];
        AdoptedInput adopted { status.st_dev, status.st_ino, prepared.offset,
                               MlaBuffer::adopt(fmt::format("prepared_{}", key), prepared.dmabuf_fd, prepared.offset,
                                                std::vector<size_t>(input.shape.begin(), input.shape.end()),
                                                input.dtype) };
        try
        {
            import_mla_buffer(*adopted.buffer);
        }
        catch (const std::exception& error)
        {
            throw std::invalid_argument(
                fmt::format("Camera {}: the prepared dma-buf cannot be imported: {}", key, error.what()));
        }
        cache.push_front(std::move(adopted));
        if (cache.size() > MaxAdoptedPerCamera) { cache.pop_back(); }
        return cache.front().buffer.get();
    }


    ActionModel::ActionModel(std::filesystem::path model_path, ActionModelOptions options) :
        impl_(std::make_unique<Impl>(model_path, std::move(options)))
    {}

    ActionModel::~ActionModel() = default;

    ActionResult ActionModel::run(const ActionRequest& request)
    {
        return impl_->run(request);
    }


    void ActionModel::clear_caches()
    {
        std::lock_guard lock(impl_->mutex);
        impl_->uploaded_layout.reset();
        impl_->program->forget_uploads();
        if (impl_->memory) { impl_->memory->clear(); }
    }

    const ActionModelInfo& ActionModel::get_info() const
    {
        return impl_->info;
    }

    std::vector<CameraStep> ActionModel::camera_recipe(size_t camera, uint32_t height, uint32_t width) const
    {
        if (camera >= impl_->config.cameras.size())
        {
            throw std::invalid_argument(
                fmt::format("Camera {} is outside the model's {}", camera, impl_->config.cameras.size()));
        }
        return action::make_camera_recipe(impl_->config.cameras[camera], impl_->resources->cfg,
                                          impl_->processor_settings, height, width);
    }

} // namespace simaai::llima
