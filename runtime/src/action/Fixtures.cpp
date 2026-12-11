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
            // (an episode step without events) does not have: read the header first and load only arrays that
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

        // The recorded decisions in `expected` (expected/ or expected_request_frames/), where recorded.
        void load_recorded_decisions(FixtureSample& sample, const std::filesystem::path& expected)
        {
            const auto stop = expected / "stop.npy";
            if (std::filesystem::exists(stop)) { sample.expected_stop = load_npy_values<uint8_t>(stop); }
            const auto chosen = expected / "template.npy";
            if (std::filesystem::exists(chosen))
            {
                const auto values = load_npy_values<int32_t>(chosen);
                if (values.size() != 1) { throw std::runtime_error("Expected one template in " + chosen.string()); }
                sample.expected_template = values.front();
            }
        }

        template <class T_Value>
        T_Value decision_field(const nlohmann::json& check, const std::string& name, const std::string& key)
        {
            if (!check.contains(key))
            {
                throw std::runtime_error(fmt::format("fixtures.json: envelope.decisions.{} needs \"{}\"", name, key));
            }
            try
            {
                return check.at(key).get<T_Value>();
            }
            catch (const nlohmann::json::exception& error)
            {
                throw std::runtime_error(
                    fmt::format("fixtures.json: invalid envelope.decisions.{}.{}: {}", name, key, error.what()));
            }
        }

        DecisionChecks parse_decisions(const nlohmann::json& decisions)
        {
            DecisionChecks checks;
            const auto common = [](const nlohmann::json& check, DecisionCheck& parsed) {
                parsed.min_agreement = check.value("min_agreement", 1.0);
                parsed.gate          = check.value("gate", false);
                if (!(parsed.min_agreement >= 0.0 && parsed.min_agreement <= 1.0))
                {
                    throw std::runtime_error("fixtures.json: a decision's min_agreement must be within [0, 1]");
                }
            };
            if (decisions.contains("template")) { common(decisions["template"], checks.template_choice.emplace()); }
            if (decisions.contains("stop"))
            {
                const auto& stop = decisions["stop"];
                auto& parsed     = checks.stop.emplace();
                common(stop, parsed);
                parsed.lane      = decision_field<uint32_t>(stop, "stop", "lane");
                parsed.threshold = decision_field<float>(stop, "stop", "threshold");
                parsed.tie_band  = stop.value("tie_band", 0.0f);
                if (!(parsed.tie_band >= 0.0f))
                {
                    throw std::runtime_error("fixtures.json: envelope.decisions.stop.tie_band must not be negative");
                }
            }
            if (decisions.contains("endpoint"))
            {
                const auto& endpoint = decisions["endpoint"];
                auto& parsed         = checks.endpoint.emplace();
                parsed.max_error     = decision_field<double>(endpoint, "endpoint", "max_error");
                parsed.gate          = endpoint.value("gate", false);
                parsed.lanes         = decision_field<std::vector<uint32_t>>(endpoint, "endpoint", "lanes");
                if (parsed.lanes.empty())
                {
                    throw std::runtime_error("fixtures.json: envelope.decisions.endpoint.lanes is empty");
                }
            }
            return checks;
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
        load_recorded_decisions(sample, dir / "expected");
        return sample;
    }

    namespace
    {
        // Returns whether the step's expected values are those anchored at request frames.
        bool load_episode_step(FixtureSample& sample, const std::filesystem::path& dir)
        {
            const auto actions = dir / "request/history/actions.npy";
            if (std::filesystem::exists(actions)) { sample.history_actions = load_npy_values<float>(actions); }
            sample.expected_segments = load_npy_values<int64_t>(dir / "expected/segments.npy");
            // The engine anchors events at request frames: with those values recorded, they are its target.
            const auto expected = dir / "expected_request_frames";
            if (!std::filesystem::is_directory(expected)) { return false; }
            sample.expected      = load_npy_values<float>(expected / "actions.npy");
            sample.expected_norm = load_npy_values<float>(expected / "actions_norm.npy");
            sample.expected_stop.clear();
            sample.expected_template.reset();
            load_recorded_decisions(sample, expected);
            return true;
        }

    } // namespace

    Fixtures load_fixtures(const std::filesystem::path& dir, const ActionConfig& config)
    {
        Fixtures fixtures;
        std::vector<std::filesystem::path> samples;
        nlohmann::json entries = nlohmann::json::object(); // fixtures.json "samples" by id.
        const auto index       = dir / "fixtures.json";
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
                if (envelope.contains("decisions")) { parsed.decisions = parse_decisions(envelope["decisions"]); }
            }
            for (const auto& entry : json.value("samples", nlohmann::json::array()))
            {
                if (entry.contains("id")) { entries[entry["id"].get<std::string>()] = entry; }
            }
            if (json.contains("episodes"))
            {
                // The episodes give the samples and their order; "samples" may list the same steps.
                for (const auto& episode : json["episodes"])
                {
                    auto& parsed = fixtures.episodes.emplace_back();
                    parsed.name  = episode.at("id").get<std::string>();
                    for (const auto& step : episode.at("steps"))
                    {
                        parsed.steps.push_back(samples.size());
                        samples.push_back(dir / step.get<std::string>());
                    }
                    if (parsed.steps.empty()) { throw std::runtime_error("Episode " + parsed.name + " has no steps"); }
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
        for (size_t i = 0; i < samples.size(); ++i)
        {
            auto& sample              = fixtures.samples[i];
            const bool request_frames = !fixtures.episodes.empty() && load_episode_step(sample, samples[i]);
            sample.at_request_frames  = request_frames;
            // The margin of the template the loaded expected values hold.
            const auto key   = request_frames ? "template_margin_request_frames" : "template_margin";
            const auto entry = entries.find(sample.name);
            if (entry != entries.end() && entry->contains(key))
            {
                sample.template_margin = entry->at(key).get<double>();
            }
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
            require(sample.history_actions.size() % config.action_dim == 0,
                    fmt::format("history actions need [n, {}]", config.action_dim));
            require(sample.expected_segments.size() % 2 == 0, "expected segments need [m, 2]");
            require(sample.expected_stop.empty() || sample.expected_stop.size() == config.output_horizon,
                    fmt::format("expected stops need [{}]", config.output_horizon));
        }
        if (fixtures.envelope)
        {
            const auto& checks = fixtures.envelope->decisions;
            const auto within  = [&](uint32_t lane) {
                return lane < config.action_dim;
            };
            if ((checks.stop && !within(checks.stop->lane))
                || (checks.endpoint && !std::ranges::all_of(checks.endpoint->lanes, within)))
            {
                throw std::runtime_error(
                    fmt::format("fixtures.json: a decision names a lane past the {} actions", config.action_dim));
            }
            for (const auto& sample : fixtures.samples)
            {
                if ((checks.stop && sample.expected_stop.empty())
                    || (checks.template_choice && !sample.expected_template))
                {
                    throw std::runtime_error(fmt::format(
                        "Fixture {}: the envelope checks decisions its expected values do not record", sample.name));
                }
            }
        }
        if (!fixtures.episodes.empty() && !config.memory)
        {
            throw std::runtime_error("The fixtures record episodes; this policy has no episode memory");
        }
    }

} // namespace simaai::llima::action
