#include "action/Fixtures.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace simaai::llima::action
{

    namespace
    {
        template <class T_Value>
        std::vector<T_Value> load_npy_values(const std::filesystem::path& path)
        {
            if (!std::filesystem::exists(path)) { throw std::runtime_error("Missing fixture file " + path.string()); }
            // cnpy::npy_load takes the address of its buffer's first element, which an array of zero values
            // (a flight step without events) does not have: read the header first and load only arrays that
            // hold values. npy_load takes a path, so it opens the file again.
            size_t word_size = 0;
            std::vector<size_t> shape;
            bool fortran_order = false;
            {
                const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.string().c_str(), "rb"),
                                                                              &std::fclose);
                if (!file) { throw std::runtime_error("Cannot open fixture file " + path.string()); }
                cnpy::parse_npy_header(file.get(), word_size, shape, fortran_order);
            }
            if (word_size != sizeof(T_Value)) { throw std::runtime_error("Unexpected dtype in " + path.string()); }
            if (std::find(shape.begin(), shape.end(), size_t { 0 }) != shape.end()) { return {}; }
            const auto array = cnpy::npy_load(path.string());
            const auto* data = array.data<T_Value>();
            return { data, data + array.num_vals };
        }

    } // namespace


    FixtureSample load_fixture_sample(const std::filesystem::path& dir, const ActionConfig& config)
    {
        FixtureSample sample;
        sample.name = dir.filename().string();
        for (const auto& camera : config.cameras)
        {
            const auto path = dir / "request" / (camera.key + ".npy");
            if (!std::filesystem::exists(path))
            {
                sample.images.emplace_back();
                continue;
            }
            auto array = cnpy::npy_load(path.string());
            if (array.word_size != 1 || array.shape.size() != 3 || array.shape[2] != 3)
            {
                throw std::runtime_error("Camera fixtures must be uint8 HWC RGB: " + path.string());
            }
            sample.images.emplace_back(std::move(array));
        }
        sample.state = load_npy_values<float>(dir / "request/state.npy");
        std::ifstream instruction(dir / "request/instruction.txt");
        sample.instruction.assign(std::istreambuf_iterator<char>(instruction), {});
        for (const auto id : load_npy_values<int32_t>(dir / "model/tokens.npy"))
        {
            if (id < 0) { throw std::runtime_error("Negative token ID in " + dir.string()); }
            sample.tokens.push_back(static_cast<uint32_t>(id));
        }
        sample.state_norm    = load_npy_values<float>(dir / "model/state_norm.npy");
        sample.noise         = load_npy_values<float>(dir / "noise.npy");
        sample.expected      = load_npy_values<float>(dir / "expected/actions.npy");
        sample.expected_norm = load_npy_values<float>(dir / "expected/actions_norm.npy");
        return sample;
    }

    namespace
    {
        void load_flight_step(FixtureSample& sample, const std::filesystem::path& dir)
        {
            const auto frames = dir / "request/history/frames.npy";
            if (std::filesystem::exists(frames))
            {
                auto array = cnpy::npy_load(frames.string());
                if (array.word_size != 1 || array.shape.size() != 4 || array.shape[3] != 3)
                {
                    throw std::runtime_error("History frames must be uint8 [n, H, W, 3]: " + frames.string());
                }
                if (array.shape[0] > 0) { sample.history_frames = std::move(array); }
            }
            const auto actions = dir / "request/history/actions.npy";
            if (std::filesystem::exists(actions)) { sample.history_actions = load_npy_values<float>(actions); }
            sample.expected_segments = load_npy_values<int64_t>(dir / "expected/segments.npy");
            const auto stop          = dir / "expected/stop.npy";
            if (std::filesystem::exists(stop)) { sample.expected_stop = load_npy_values<uint8_t>(stop); }
        }

    } // namespace

    Fixtures load_fixtures(const std::filesystem::path& dir, const ActionConfig& config)
    {
        Fixtures fixtures;
        std::vector<std::filesystem::path> samples;
        const auto index = dir / "fixtures.json";
        if (std::filesystem::exists(index))
        {
            const auto json = nlohmann::json::parse(std::ifstream(index));
            if (json.contains("envelope"))
            {
                const auto& envelope = json["envelope"];
                auto& parsed         = fixtures.envelope.emplace();
                parsed.precision     = envelope.value("precision", std::string());
                parsed.gate          = envelope.value("gate", true);
                const auto space     = envelope.value("space", std::string("model_coordinates"));
                if (space != "model_coordinates" && space != "robot")
                {
                    throw std::runtime_error("fixtures.json: unknown envelope space " + space);
                }
                parsed.model_space = space == "model_coordinates";
                // A gated envelope names its bar; an ungated one may not have one.
                if (parsed.gate)
                {
                    parsed.min_cosine   = envelope.at("min_cosine").get<double>();
                    parsed.max_mean_abs = envelope.at("max_mean_abs").get<double>();
                }
            }
            if (json.contains("flights"))
            {
                // The flights give the samples and their order; "samples" may list the same steps.
                for (const auto& flight : json["flights"])
                {
                    auto& parsed = fixtures.flights.emplace_back();
                    parsed.name  = flight.at("id").get<std::string>();
                    for (const auto& step : flight.at("steps"))
                    {
                        parsed.steps.push_back(samples.size());
                        samples.push_back(dir / step.get<std::string>());
                    }
                    if (parsed.steps.empty()) { throw std::runtime_error("Flight " + parsed.name + " has no steps"); }
                }
            }
            else
            {
                for (const auto& sample : json.at("samples"))
                {
                    samples.push_back(dir / sample.at("id").get<std::string>());
                }
            }
        }
        else
        {
            for (const auto& entry : std::filesystem::directory_iterator(dir))
            {
                if (entry.is_directory() && std::filesystem::exists(entry.path() / "noise.npy"))
                {
                    samples.push_back(entry.path());
                }
            }
            std::sort(samples.begin(), samples.end());
        }
        if (samples.empty()) { throw std::runtime_error("No fixture samples in " + dir.string()); }
        for (const auto& sample : samples) { fixtures.samples.emplace_back(load_fixture_sample(sample, config)); }
        if (!fixtures.flights.empty())
        {
            for (size_t i = 0; i < samples.size(); ++i) { load_flight_step(fixtures.samples[i], samples[i]); }
        }
        return fixtures;
    }

    void validate_fixtures(const Fixtures& fixtures, const ActionConfig& config, size_t vocab_size)
    {
        const size_t lanes   = static_cast<size_t>(config.horizon) * config.action_lanes;
        const size_t actions = static_cast<size_t>(config.output_horizon) * config.action_dim;
        for (const auto& sample : fixtures.samples)
        {
            auto require = [&](bool ok, const std::string& what) {
                if (!ok) { throw std::runtime_error(fmt::format("Fixture {}: {}", sample.name, what)); }
            };
            for (size_t i = 0; i < config.cameras.size(); ++i)
            {
                require(sample.images[i] || config.cameras[i].optional,
                        fmt::format("camera {} is required", config.cameras[i].key));
            }
            require(sample.state.size() == config.state_dim && sample.state_norm.size() == config.state_dim,
                    fmt::format("state needs {} values", config.state_dim));
            require(
                !sample.tokens.empty() && sample.tokens.size() <= config.instruction.max_tokens,
                fmt::format("{} tokens; the model takes 1 to {}", sample.tokens.size(), config.instruction.max_tokens));
            for (const auto id : sample.tokens)
            {
                require(id < vocab_size, fmt::format("token {} is outside the vocabulary of {}", id, vocab_size));
            }
            require(sample.noise.size() == lanes,
                    fmt::format("noise needs [{}, {}]", config.horizon, config.action_lanes));
            require(sample.expected.size() == actions && sample.expected_norm.size() == actions,
                    fmt::format("expected actions need [{}, {}]", config.output_horizon, config.action_dim));
            const size_t frames = sample.history_frames ? sample.history_frames->shape[0] : 0;
            require(sample.history_actions.size() == frames * config.action_dim,
                    fmt::format("{} history frames need [{}, {}] history actions", frames, frames, config.action_dim));
            require(sample.expected_segments.size() % 2 == 0, "expected segments need [m, 2]");
            require(sample.expected_stop.empty() || sample.expected_stop.size() == config.output_horizon,
                    fmt::format("expected stops need [{}]", config.output_horizon));
        }
        if (!fixtures.flights.empty() && !config.memory)
        {
            throw std::runtime_error("The fixtures record flights; this policy has no flight memory");
        }
    }

} // namespace simaai::llima::action
