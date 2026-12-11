// Device check of a compiled action model, with what `llima run` checks (action/PolicyRun.hpp,
// frontends/ActionCheck.hpp) plus the worst fixture, per-dimension errors, prepared inputs and phases.
//
// usage: sima_lmm_action_model_test <model dir> <fixtures dir> [--repeat N] [--min-cos C] [--max-mae E]
//        [--profile] [--prepared] [--dump DIR]
//        --dump writes each sample's robot-unit and model-coordinate actions to DIR/<sample>_{robot,model}.npy;
//        with --profile and a template-mixture source also the prior's logits and the chosen template
//        (<sample>_{logits,template}.npy, and a SOURCE line).
//        Fixtures with episodes: each episode is replayed in order from a new episode (clear_caches) with every
//        step's recorded history, once in robot units and once in model coordinates; per step a STEP line with
//        the robot pass's request time (and, with --profile, its phases).
//        --prepared hands every camera to the engine as a prepared encoder input: the engine's own transform
//        written into a dma-buf from the linux,cma heap (the memory the EV74 reaches), one buffer per sample and
//        camera. Each sample's actions must equal the image path's bit for bit.
//        --profile sets SIMA_LLIMA_RUN_PROFILE and prints the p50 of each phase the engine logs.
//        (--min-cos and --max-mae override the envelope of the mean gate)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <cnpy.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/spdlog.h>

#include <simaai/simaai_heap.h>

#include "ActionModel.hpp"
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "action/CameraProcessors.hpp"
#include "action/EpisodeMemory.hpp"
#include "action/Fixtures.hpp"
#include "action/PolicyCheck.hpp"
#include "action/PolicyRun.hpp"

namespace
{
    using namespace simaai::llima;
    using simaai::llima::test::require;

    // Mean absolute error of each action dimension, over all steps of all fixtures.
    class DimensionErrors
    {
    public:

        explicit DimensionErrors(uint32_t dim) : sums_(dim, 0.0) {}

        void add(const std::vector<float>& actual, const std::vector<float>& expected)
        {
            for (size_t i = 0; i < actual.size(); ++i)
            {
                sums_[i % sums_.size()] += std::abs(double(actual[i]) - expected[i]);
            }
            rows_ += actual.size() / sums_.size();
        }

        [[nodiscard]] std::string format() const
        {
            std::string text = "[";
            for (size_t d = 0; d < sums_.size(); ++d)
            {
                text += fmt::format("{}{:.5f}", d ? " " : "", rows_ ? sums_[d] / rows_ : 0.0);
            }
            return text + "]";
        }

    private:

        std::vector<double> sums_;
        size_t rows_ = 0;
    };

    // Collects the engine's "action-timing key=value ..." lines and prints the p50 of each key.
    class PhaseLog
    {
    public:

        void attach()
        {
            auto logger = spdlog::get("llima");
            require(logger != nullptr, "The runtime logger is not set up");
            logger->sinks().push_back(
                std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& message) {
                    const std::string_view text(message.payload.data(), message.payload.size());
                    if (text.starts_with("action-source "))
                    {
                        std::lock_guard lock(mutex_);
                        source_ = std::string(text.substr(std::string_view("action-source ").size()));
                        return;
                    }
                    if (!text.starts_with("action-timing ")) { return; }
                    {
                        std::lock_guard lock(mutex_);
                        lines_.emplace_back(text.substr(std::string_view("action-timing ").size()));
                        ++received_;
                    }
                    arrived_.notify_all();
                }));
            attached_ = true;
        }

        // The runtime logs asynchronously: waits (at most 5 s) until the phase line of every request run so
        // far has arrived, so last_source() and last_line() belong to the last request. No-op when detached.
        void wait_for_request(size_t requests)
        {
            if (!attached_) { return; }
            std::unique_lock lock(mutex_);
            arrived_.wait_for(lock, std::chrono::seconds(5), [&] { return received_ >= requests; });
        }

        // Every value of the keys starting with `prefix`, in request order.
        void print_values(std::string_view prefix)
        {
            std::lock_guard lock(mutex_);
            std::string text = fmt::format("VALUES {}:", prefix);
            for (const auto& line : lines_)
            {
                std::istringstream fields(line);
                std::string field;
                while (fields >> field)
                {
                    if (field.starts_with(prefix)) { text += " " + field; }
                }
            }
            std::cout << text << '\n';
        }

        // The last request's template-mixture source line ("template=M logits=a,b,..."; empty: none).
        std::string last_source()
        {
            std::lock_guard lock(mutex_);
            return source_;
        }

        void clear()
        {
            std::lock_guard lock(mutex_);
            lines_.clear();
        }

        // The last request's phase line (empty: none).
        std::string last_line()
        {
            std::lock_guard lock(mutex_);
            return lines_.empty() ? std::string() : lines_.back();
        }

        void print_p50()
        {
            std::lock_guard lock(mutex_);
            std::vector<std::string> keys;
            std::map<std::string, std::vector<double>> values;
            for (const auto& line : lines_)
            {
                std::istringstream fields(line);
                std::string field;
                while (fields >> field)
                {
                    const auto equals = field.find('=');
                    if (equals == std::string::npos) { continue; }
                    const auto key = field.substr(0, equals);
                    if (!values.contains(key)) { keys.push_back(key); }
                    values[key].push_back(std::stod(field.substr(equals + 1)));
                }
            }
            std::string text = fmt::format("PHASES requests={} p50:", lines_.size());
            for (const auto& key : keys)
            {
                auto& list = values[key];
                std::sort(list.begin(), list.end());
                text += fmt::format(" {}={:.3f}", key, list[list.size() / 2]);
            }
            std::cout << text << '\n';
        }

    private:

        std::mutex mutex_;
        std::condition_variable arrived_;
        std::vector<std::string> lines_;
        std::string source_;
        size_t received_ = 0;
        bool attached_   = false;
    };

    // "template=M logits=a,b,..." as the template and the logits.
    std::pair<int, std::vector<float>> parse_source(const std::string& line)
    {
        int chosen = -1;
        std::vector<float> logits;
        std::istringstream fields(line);
        std::string field;
        while (fields >> field)
        {
            if (field.starts_with("template=")) { chosen = std::stoi(field.substr(9)); }
            if (field.starts_with("logits="))
            {
                std::istringstream values(field.substr(7));
                std::string value;
                while (std::getline(values, value, ',')) { logits.push_back(std::stof(value)); }
            }
        }
        return { chosen, logits };
    }

    // Encoder inputs made by the engine's own transform in dma-bufs from the linux,cma heap: per sample, per
    // camera, a PreparedCamera (fd -1 for an absent camera).
    class PreparedPool
    {
    public:

        PreparedPool(const std::filesystem::path& model_dir,
                     const action::ActionConfig& config,
                     const action::Fixtures& fixtures,
                     const ActionModelInfo& info)
        {
            DiskFileProvider files(model_dir);
            const auto document = nlohmann::json::parse(*files.open_stream("devkit/vla_config.json"));
            auto backbone       = document.at("backbone").get<VlmConfig>();
            backbone.set_prefix(document.at("prefix").get<PrefixConfig>());
            const auto processors = action::make_camera_processors(config, backbone, files);
            simaai_heap_t* heap   = simaai_heap_open("linux,cma");
            require(heap != nullptr, "The linux,cma heap cannot be opened");
            for (const auto& sample : fixtures.samples)
            {
                auto& prepared = inputs_.emplace_back(config.cameras.size());
                for (size_t k = 0; k < config.cameras.size(); ++k)
                {
                    if (!sample.images[k]) { continue; }
                    const auto& array = *sample.images[k];
                    const cv::Mat frame(static_cast<int>(array.shape[0]), static_cast<int>(array.shape[1]), CV_8UC3,
                                        const_cast<char*>(array.data<char>()));
                    const auto values  = processors[k]->preprocess(frame);
                    const size_t bytes = values.size() * sizeof(values[0]);
                    require(bytes == info.camera_inputs[k].bytes, "The transform's size is not the camera input's");
                    auto* buffer = simaai_heap_alloc(heap, bytes, SIMAAI_HEAP_FLAG_DEFAULT);
                    require(buffer != nullptr, "A linux,cma buffer cannot be allocated");
                    buffers_.push_back(buffer);
                    void* address = simaai_dmabuf_map(buffer);
                    require(address != nullptr, "A linux,cma buffer cannot be mapped");
                    std::memcpy(address, values.data(), bytes);
                    require(simaai_dmabuf_flush(buffer) == 0, "A linux,cma buffer cannot be flushed");
                    prepared[k] = { simaai_dmabuf_get_fd(buffer), 0, bytes };
                }
            }
            simaai_heap_close(heap);
        }
        ~PreparedPool()
        {
            for (auto* buffer : buffers_) { simaai_dmabuf_free(buffer); }
        }
        PreparedPool(const PreparedPool&)            = delete;
        PreparedPool& operator=(const PreparedPool&) = delete;

        [[nodiscard]] std::span<const PreparedCamera> at(size_t sample) const { return inputs_.at(sample); }

    private:

        std::vector<simaai_dmabuf*> buffers_;
        std::vector<std::vector<PreparedCamera>> inputs_;
    };

    // The process's resident memory and the system's available memory (kB), from /proc.
    long long proc_field(const char* file, std::string_view key)
    {
        std::ifstream in(file);
        std::string line;
        while (std::getline(in, line))
        {
            if (line.starts_with(key)) { return std::stoll(line.substr(key.size())); }
        }
        return -1LL;
    }

    std::string memory_line(const char* when)
    {
        return fmt::format("MEMORY {} rss_kb={} mem_available_kb={}\n", when, proc_field("/proc/self/status", "VmRSS:"),
                           proc_field("/proc/meminfo", "MemAvailable:"));
    }

} // namespace

int main(int argc, char** argv)
{
    using Clock = std::chrono::steady_clock;
    try
    {
        require(argc >= 3, "usage: sima_lmm_action_model_test <model dir> <fixtures dir> [--repeat N] "
                           "[--min-cos C] [--max-mae E] [--profile]");
        const std::filesystem::path model_dir = argv[1];
        DiskFileProvider files(model_dir);
        const auto config = action::load_action_config(files);
        // The robot units' name, when the contract gives one (actions.unit), for the error lines.
        std::string action_unit;
        {
            const auto contract = nlohmann::json::parse(*files.open_stream("devkit/policy_contract.json"));
            if (contract.contains("actions") && contract["actions"].is_object() && contract["actions"].contains("unit"))
            {
                action_unit = " " + contract["actions"]["unit"].get<std::string>();
            }
        }
        const auto fixtures = action::load_fixtures(argv[2], config);
        size_t repeat       = 50;
        // Fixture copies without fixtures.json are gated on the A_BF16_W_INT8 bar.
        auto envelope = fixtures.envelope.value_or(action::FixtureEnvelope { "", true, true, 0.995, 0.03 });
        bool profile  = false;
        bool prepared = false;
        std::filesystem::path dump_dir; // --dump: each sample's robot and model actions as .npy
        for (int i = 3; i < argc; ++i)
        {
            const std::string flag = argv[i];
            if (flag == "--profile")
            {
                profile = true;
                continue;
            }
            if (flag == "--prepared")
            {
                prepared = true;
                continue;
            }
            require(i + 1 < argc, flag + " needs a value");
            const std::string value = argv[++i];
            if (flag == "--repeat") { repeat = std::stoul(value); }
            else if (flag == "--min-cos") { envelope.min_cosine = std::stod(value); }
            else if (flag == "--max-mae") { envelope.max_mean_abs = std::stod(value); }
            else if (flag == "--dump") { dump_dir = value; }
            else { throw std::invalid_argument("Unknown option " + flag); }
        }
        // The engine reads the switch when it loads; the runtime when it connects.
        if (profile) { setenv("SIMA_LLIMA_RUN_PROFILE", "1", 1); }

        simaai::llima::test::Connection connection("/tmp/sima_lmm_action_model_test.log", spdlog::level::info);
        // The engine's per-request "action-timing" lines, captured from the shared runtime logger that the
        // model's own logger is cloned from (so before the model loads).
        PhaseLog phase_log;
        if (profile) { phase_log.attach(); }
        std::cout << memory_line("before_load");
        const auto available_before = proc_field("/proc/meminfo", "MemAvailable:");
        const auto load_start       = Clock::now();
        ActionModel model(model_dir);
        const auto& info = model.get_info();
        size_t requests  = 0; // Requests run so far, to match each with its phase line.
        const auto run   = [&](const ActionRequest& request) {
            auto actions = model.run(request).actions;
            phase_log.wait_for_request(++requests);
            return actions;
        };
        // load_mem_mb: system memory the loaded model takes (MemAvailable before minus after).
        std::cout << fmt::format("ACTION_MODEL family={} cameras={} steps={} horizon={} action_dim={} load_s={:.1f} "
                                 "load_mem_mb={}\n",
                                 info.family, info.cameras.size(), info.num_steps, info.horizon, info.action_dim,
                                 std::chrono::duration<double>(Clock::now() - load_start).count(),
                                 (available_before - proc_field("/proc/meminfo", "MemAvailable:")) / 1024);
        std::cout << memory_line("after_load");
        std::cout << fmt::format("ENVELOPE precision={} space={} gate={} min_cos={} max_mae={}\n", envelope.precision,
                                 envelope.model_space ? "model_coordinates" : "robot", envelope.gate,
                                 envelope.min_cosine, envelope.max_mean_abs);

        // Per fixture; the envelope gates the mean over the fixture set (one gripper flip near the end of
        // a chunk can dominate a single fixture's cosine).
        std::vector<action::FixtureResult> rows;
        const uint32_t dim = info.action_dim;
        std::unique_ptr<PreparedPool> pool;
        if (prepared) { pool = std::make_unique<PreparedPool>(model_dir, config, fixtures, info); }
        size_t identical = 0;
        // The sample's request; with --prepared, the prepared inputs of sample `index` instead of the images.
        const auto request_of = [&](size_t index, std::span<const cv::Mat> images, bool model_coordinates) {
            auto request = action::fixture_request(fixtures.samples[index], images, model_coordinates);
            if (pool)
            {
                request.images   = {};
                request.prepared = pool->at(index);
            }
            return request;
        };
        // Episodes: every step's robot and model actions and source, replayed in episode order up front.
        struct EpisodeStep
        {
            std::vector<float> robot, model;
            std::string source;
        };
        std::vector<EpisodeStep> episode_steps(fixtures.samples.size());
        const bool episodes = !fixtures.episodes.empty();
        if (episodes)
        {
            require(!pool, "--prepared does not replay episodes");
            // One discarded request first (cold caches, first-touch page faults), as the timed requests have.
            {
                const auto& first = fixtures.samples[fixtures.episodes.front().steps.front()];
                const auto views  = action::fixture_images(first);
                run(action::fixture_request(first, views, false));
                model.clear_caches();
            }
            for (const bool model_coordinates : { false, true })
            {
                for (const auto& episode : fixtures.episodes)
                {
                    model.clear_caches();
                    for (const size_t index : episode.steps)
                    {
                        const auto& sample    = fixtures.samples[index];
                        const auto views      = action::fixture_images(sample);
                        const auto normalized = model_coordinates ?
                                                    action::executed_rows(sample.history_actions, config) :
                                                    std::vector<float> {};
                        auto request          = action::fixture_request(sample, views, model_coordinates);
                        request.history       = model_coordinates ? std::span<const float>(normalized) :
                                                                    std::span<const float>(sample.history_actions);
                        const auto start      = Clock::now();
                        auto actions          = run(request);
                        const double ms       = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                        auto& step            = episode_steps[index];
                        if (model_coordinates)
                        {
                            step.model = std::move(actions);
                            continue;
                        }
                        step.robot  = std::move(actions);
                        step.source = phase_log.last_source();
                        std::cout << fmt::format("STEP {} episode={} history={} request_ms={:.2f} {}\n", sample.name,
                                                 episode.name, sample.history_actions.size() / info.action_dim, ms,
                                                 phase_log.last_line());
                    }
                }
            }
        }
        std::vector<std::vector<cv::Mat>> images;
        images.reserve(fixtures.samples.size()); // The timed requests refer to these views.
        std::vector<ActionRequest> timed;
        DimensionErrors robot_dims(dim);
        DimensionErrors model_dims(dim);
        for (size_t index = 0; index < fixtures.samples.size(); ++index)
        {
            const auto& sample       = fixtures.samples[index];
            const auto& views        = images.emplace_back(action::fixture_images(sample));
            const auto& robot        = timed.emplace_back(request_of(index, views, false));
            const auto robot_actions = episodes ? episode_steps[index].robot : run(robot);
            // The template-mixture source of this request (profile mode only).
            const auto [chosen, logits] =
                parse_source(episodes ? episode_steps[index].source : phase_log.last_source());
            if (pool)
            {
                // The image path on the same request: the prepared path must give the same bits.
                ActionRequest from_images = robot;
                from_images.prepared      = {};
                from_images.images        = views;
                identical += run(from_images) == robot_actions;
            }
            const auto model_actions = episodes ? episode_steps[index].model : run(request_of(index, views, true));
            const auto nonfinite     = [](const std::vector<float>& values) {
                return std::count_if(values.begin(), values.end(), [](float v) { return !std::isfinite(v); });
            };
            // Rows of the chunk that differ from every earlier row (a repeated row shows as fewer).
            const auto distinct_rows = [dim](const std::vector<float>& values) {
                size_t count = 0;
                for (size_t row = 0; row * dim < values.size(); ++row)
                {
                    bool repeated = false;
                    for (size_t earlier = 0; earlier < row && !repeated; ++earlier)
                    {
                        repeated = std::equal(values.begin() + row * dim, values.begin() + (row + 1) * dim,
                                              values.begin() + earlier * dim);
                    }
                    count += !repeated;
                }
                return count;
            };
            std::cout << fmt::format("ACTIONS {} shape=[{}, {}] nonfinite robot={} model={} distinct_rows robot={} "
                                     "model={}\n",
                                     sample.name, robot_actions.size() / dim, dim, nonfinite(robot_actions),
                                     nonfinite(model_actions), distinct_rows(robot_actions),
                                     distinct_rows(model_actions));
            if (!dump_dir.empty())
            {
                std::filesystem::create_directories(dump_dir);
                const std::vector<size_t> shape = { robot_actions.size() / dim, dim };
                cnpy::npy_save((dump_dir / (sample.name + "_robot.npy")).string(), robot_actions.data(), shape);
                cnpy::npy_save((dump_dir / (sample.name + "_model.npy")).string(), model_actions.data(), shape);
                if (!logits.empty())
                {
                    cnpy::npy_save((dump_dir / (sample.name + "_logits.npy")).string(), logits.data(),
                                   { logits.size() });
                    const std::vector<int32_t> chosen_template { chosen };
                    cnpy::npy_save((dump_dir / (sample.name + "_template.npy")).string(), chosen_template.data(),
                                   { 1 });
                }
            }
            if (!logits.empty())
            {
                std::cout << fmt::format("SOURCE {} template={} logits={:.5f}\n", sample.name, chosen,
                                         fmt::join(logits, ","));
            }
            rows.push_back({ sample.name, action::compare(robot_actions, sample.expected),
                             action::compare(model_actions, sample.expected_norm) });
            robot_dims.add(robot_actions, sample.expected);
            model_dims.add(model_actions, sample.expected_norm);
            const auto& row = rows.back();
            std::cout << fmt::format("SAMPLE {} robot cos={:.5f} mae={:.5f} max={:.5f} | model cos={:.5f} mae={:.5f} "
                                     "max={:.5f}\n",
                                     row.name, row.robot.cosine, row.robot.mean_abs, row.robot.max_abs,
                                     row.model.cosine, row.model.mean_abs, row.model.max_abs);
            // The largest robot-unit error: where it is, the engine's value, the fixture's value, and the
            // model-coordinate values there (a sign change near 0 is a decision moved by one step).
            const size_t at = row.robot.max_at;
            std::cout << fmt::format("WORST_ELEMENT {} step={} dim={} robot got={:.5f} want={:.5f} | model got={:.5f} "
                                     "want={:.5f}\n",
                                     row.name, at / dim, at % dim, robot_actions[at], sample.expected[at],
                                     model_actions[at], sample.expected_norm[at]);
        }

        const auto verdict     = action::judge(rows, envelope);
        const double robot_cos = verdict.robot_cosine;
        const double robot_mae = verdict.robot_mean_abs;
        const double model_cos = verdict.model_cosine;
        const double model_mae = verdict.model_mean_abs;
        const bool model_space = envelope.model_space;
        const auto worst       = std::min_element(rows.begin(), rows.end(),
                                                  [&](const action::FixtureResult& a, const action::FixtureResult& b) {
                                                return (model_space ? a.model.cosine : a.robot.cosine)
                                                       < (model_space ? b.model.cosine : b.robot.cosine);
                                            });
        std::cout << fmt::format("MEAN robot cos={:.5f} mae={:.5f} | model cos={:.5f} mae={:.5f}\n", robot_cos,
                                 robot_mae, model_cos, model_mae);
        std::cout << fmt::format("WORST {} ({} cos={:.5f} mae={:.5f})\n", worst->name, model_space ? "model" : "robot",
                                 model_space ? worst->model.cosine : worst->robot.cosine,
                                 model_space ? worst->model.mean_abs : worst->robot.mean_abs);
        // The largest single robot-unit error over all fixtures (what a robot owner reads).
        const auto largest = std::max_element(rows.begin(), rows.end(),
                                              [](const action::FixtureResult& a, const action::FixtureResult& b) {
                                                  return a.robot.max_abs < b.robot.max_abs;
                                              });
        std::cout << fmt::format("MAX_ROBOT_ERROR {:.5f}{} ({} step={} dim={})\n", largest->robot.max_abs, action_unit,
                                 largest->name, largest->robot.max_at / dim, largest->robot.max_at % dim);
        std::cout << "DIMENSIONS robot mae=" << robot_dims.format() << " | model mae=" << model_dims.format() << '\n';
        if (pool)
        {
            std::cout << fmt::format("PREPARED identical_to_images={}/{}\n", identical, fixtures.samples.size());
            // Each sample's first request imports its buffers; the following ones find them in the cache.
            if (profile) { phase_log.print_values("host_adopt"); }
        }
        const double gated_cos = verdict.cosine;
        const double gated_mae = verdict.mean_abs;
        const bool within      = verdict.within;
        const bool pass        = (within || !envelope.gate) && (!pool || identical == fixtures.samples.size());
        std::cout << fmt::format("GATE {} mean cos={:.5f} (min {}) mean mae={:.5f} (max {}): {}\n",
                                 model_space ? "model_coordinates" : "robot", gated_cos, envelope.min_cosine, gated_mae,
                                 envelope.max_mean_abs, within ? "WITHIN" : "OUTSIDE");

        // Latency of whole requests (robot coordinates), cycling through the samples, as `llima run` times
        // them: one request (cold caches, first-touch page faults) is run and discarded first.
        // Episodes: the timed requests run as one new episode whose history is each previous answer; the STEP
        // lines time the recorded episodes.
        if (episodes) { model.clear_caches(); }
        run(timed.front());
        phase_log.clear();
        const auto latency = action::summarize_latency(action::time_requests(model, timed, repeat));
        if (latency.runs != 0)
        {
            std::cout << fmt::format(
                "LATENCY runs={} warmup=1 p50_ms={:.2f} p90_ms={:.2f} min_ms={:.2f} max_ms={:.2f}{}\n", latency.runs,
                latency.p50, latency.p90, latency.min, latency.max,
                profile ? " (profile mode: each phase waits for its queue)" : "");
        }
        std::cout << memory_line("after_last_request");
        if (profile) { phase_log.print_p50(); }
        connection.close();
        std::cout << "ACTION_MODEL result=" << (pass ? "PASS" : "FAIL") << '\n';
        return pass ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
