#include "action/PolicyCheck.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <fmt/format.h>

#include "action/FlightMemory.hpp"

namespace simaai::llima::action
{

    Fidelity compare(std::span<const float> actual, std::span<const float> expected)
    {
        if (actual.size() != expected.size() || actual.empty())
        {
            throw std::invalid_argument(
                fmt::format("{} actions to compare with {} recorded ones", actual.size(), expected.size()));
        }
        double dot = 0, norm_a = 0, norm_e = 0, sum = 0, max_abs = 0;
        size_t max_at = 0;
        for (size_t i = 0; i < actual.size(); ++i)
        {
            dot += double(actual[i]) * expected[i];
            norm_a += double(actual[i]) * actual[i];
            norm_e += double(expected[i]) * expected[i];
            const double error = std::abs(double(actual[i]) - expected[i]);
            sum += error;
            if (error > max_abs)
            {
                max_abs = error;
                max_at  = i;
            }
        }
        // A zero chunk has no direction: it matches only another zero chunk (as the compiler's fidelity report).
        const double norm   = std::sqrt(norm_a * norm_e);
        const double cosine = norm > 0 ? dot / norm : double(std::ranges::equal(actual, expected));
        return { cosine, sum / actual.size(), max_abs, max_at };
    }


    PolicyVerdict judge(std::span<const FixtureResult> results, const FixtureEnvelope& envelope)
    {
        if (results.empty()) { throw std::invalid_argument("No results to judge"); }
        // The mean over the requests (one gripper flip near the end of a chunk can dominate one request's
        // cosine).
        const auto mean_of = [&](auto field) {
            double sum = 0;
            for (const auto& result : results) { sum += field(result); }
            return sum / results.size();
        };
        PolicyVerdict verdict;
        verdict.robot_cosine   = mean_of([](const FixtureResult& r) { return r.robot.cosine; });
        verdict.robot_mean_abs = mean_of([](const FixtureResult& r) { return r.robot.mean_abs; });
        verdict.model_cosine   = mean_of([](const FixtureResult& r) { return r.model.cosine; });
        verdict.model_mean_abs = mean_of([](const FixtureResult& r) { return r.model.mean_abs; });
        verdict.cosine         = envelope.model_space ? verdict.model_cosine : verdict.robot_cosine;
        verdict.mean_abs       = envelope.model_space ? verdict.model_mean_abs : verdict.robot_mean_abs;
        verdict.within         = verdict.cosine >= envelope.min_cosine && verdict.mean_abs <= envelope.max_mean_abs;
        return verdict;
    }


    Latency summarize_latency(std::vector<double> milliseconds)
    {
        if (milliseconds.empty()) { return {}; }
        std::sort(milliseconds.begin(), milliseconds.end());
        const auto at = [&](double q) {
            return milliseconds[static_cast<size_t>(q * (milliseconds.size() - 1))];
        };
        return { milliseconds.size(), at(0.5), at(0.9), milliseconds.front(), milliseconds.back() };
    }


    std::vector<cv::Mat> fixture_images(const FixtureSample& sample)
    {
        std::vector<cv::Mat> images;
        for (const auto& array : sample.images)
        {
            if (!array)
            {
                images.emplace_back();
                continue;
            }
            images.emplace_back(static_cast<int>(array->shape[0]), static_cast<int>(array->shape[1]), CV_8UC3,
                                const_cast<char*>(array->data<char>()));
        }
        return images;
    }


    ActionRequest fixture_request(const FixtureSample& sample, std::span<const cv::Mat> images, bool model_coordinates)
    {
        ActionRequest request;
        request.images = images;
        request.noise  = sample.noise;
        if (model_coordinates)
        {
            request.state             = sample.state_norm;
            request.tokens            = sample.tokens;
            request.model_coordinates = true;
        }
        else
        {
            request.state       = sample.state;
            request.instruction = sample.instruction;
        }
        return request;
    }


    namespace
    {
        std::vector<cv::Mat> history_images(const FixtureSample& sample)
        {
            std::vector<cv::Mat> images;
            if (!sample.history_frames) { return images; }
            const auto& array  = *sample.history_frames;
            const size_t frame = array.shape[1] * array.shape[2] * 3;
            for (size_t i = 0; i < array.shape[0]; ++i)
            {
                images.emplace_back(static_cast<int>(array.shape[1]), static_cast<int>(array.shape[2]), CV_8UC3,
                                    const_cast<char*>(array.data<char>() + i * frame));
            }
            return images;
        }

    } // namespace


    std::vector<FixtureResult> replay_flights(const Fixtures& fixtures,
                                              const ActionConfig& config,
                                              const RunPolicy& run,
                                              const std::function<void()>& new_flight)
    {
        std::vector<FixtureResult> results(fixtures.samples.size());
        for (const bool model_coordinates : { false, true })
        {
            for (const auto& flight : fixtures.flights)
            {
                new_flight();
                for (const size_t index : flight.steps)
                {
                    const auto& sample = fixtures.samples[index];
                    const auto images  = fixture_images(sample);
                    const auto history = history_images(sample);
                    const auto normalized =
                        model_coordinates ? executed_rows(sample.history_actions, config) : std::vector<float> {};
                    auto request            = fixture_request(sample, images, model_coordinates);
                    request.history.images  = history;
                    request.history.actions = model_coordinates ? std::span<const float>(normalized) :
                                                                  std::span<const float>(sample.history_actions);
                    const auto actions      = run(request);
                    auto& result            = results[index];
                    result.name             = sample.name;
                    if (model_coordinates) { result.model = compare(actions, sample.expected_norm); }
                    else { result.robot = compare(actions, sample.expected); }
                }
            }
        }
        return results;
    }


    double event_agreement(const Fixtures& fixtures, const FixtureFlight& flight, const ActionConfig& config)
    {
        if (!config.memory) { throw std::invalid_argument("This policy has no flight memory"); }
        FlightMemory memory(*config.memory, config.action_dim);
        size_t agree = 0;
        for (const size_t index : flight.steps)
        {
            const auto& sample = fixtures.samples[index];
            auto update        = memory.begin(executed_rows(sample.history_actions, config));
            std::vector<int64_t> segments;
            for (const auto& segment : update.segments)
            {
                segments.push_back(static_cast<int64_t>(segment.start));
                segments.push_back(static_cast<int64_t>(segment.end));
            }
            agree += segments == sample.expected_segments;
            // A step without history assumes the previous answer: the recorded one stands for it.
            memory.commit(std::move(update), executed_rows(sample.expected, config));
        }
        return static_cast<double>(agree) / flight.steps.size();
    }


    double stop_agreement(std::span<const float> actions,
                          std::span<const uint8_t> expected_stop,
                          uint32_t dim,
                          uint32_t lane,
                          float threshold)
    {
        if (dim == 0 || lane >= dim || actions.size() != expected_stop.size() * dim || expected_stop.empty())
        {
            throw std::invalid_argument("Stops to compare need one recorded stop per waypoint");
        }
        size_t agree = 0;
        for (size_t i = 0; i < expected_stop.size(); ++i)
        {
            agree += (actions[i * dim + lane] > threshold) == (expected_stop[i] != 0);
        }
        return static_cast<double>(agree) / expected_stop.size();
    }


    int check_status(const PolicyReport& report)
    {
        return !report.envelope.gate || report.verdict.within ? CheckPassed : CheckFailed;
    }


    std::string format_report(const PolicyReport& report)
    {
        const auto& envelope = report.envelope;
        const auto& verdict  = report.verdict;
        const char* units    = envelope.model_space ? "normalized action units" : "robot action units";
        std::string text     = fmt::format("DevKit actions against the floating-point policy on {} recorded requests\n",
                                           report.results.size());
        text += fmt::format("Precision {}, compared in {}\n", envelope.precision, units);
        if (report.flights.empty())
        {
            text += fmt::format("{:<10}{:>10}{:>13}\n", "request", "cosine", "mean error");
            for (const auto& result : report.results)
            {
                const auto& fidelity = envelope.model_space ? result.model : result.robot;
                text += fmt::format("{:<10}{:>10.5f}{:>13.5f}\n", result.name, fidelity.cosine, fidelity.mean_abs);
            }
        }
        else
        {
            // One row per flight: the means over its steps, its worst step and its memory events.
            text += fmt::format("{} flights, every step in order with its recorded history\n", report.flights.size());
            text += fmt::format("{:<10}{:>6}{:>10}{:>13}{:>12}{:>8}\n", "flight", "steps", "cosine", "mean error",
                                "worst step", "events");
            for (const auto& flight : report.flights)
            {
                const auto steps = std::span(report.results).subspan(flight.first, flight.steps);
                double cosine = 0, mean_abs = 0, worst = -1;
                std::string worst_name;
                for (const auto& result : steps)
                {
                    const auto& fidelity = envelope.model_space ? result.model : result.robot;
                    cosine += fidelity.cosine;
                    mean_abs += fidelity.mean_abs;
                    if (fidelity.mean_abs > worst)
                    {
                        worst      = fidelity.mean_abs;
                        worst_name = result.name;
                    }
                }
                text += fmt::format("{:<10}{:>6}{:>10.5f}{:>13.5f}{:>12}{:>8.3f}\n", flight.name, flight.steps,
                                    cosine / flight.steps, mean_abs / flight.steps, worst_name, flight.events);
            }
        }
        text += fmt::format("{:<10}{:>10.5f}{:>13.5f}\n", "mean", verdict.cosine, verdict.mean_abs);
        if (envelope.gate)
        {
            text += fmt::format("{:<10}{:>10}{:>13}\n", "bar", fmt::format(">= {}", envelope.min_cosine),
                                fmt::format("<= {}", envelope.max_mean_abs));
        }
        if (envelope.model_space)
        {
            text += fmt::format("Robot action units (instruction text and state as sent by a robot): mean error "
                                "{:.5f}\n",
                                verdict.robot_mean_abs);
        }
        const auto& latency = report.latency;
        text += fmt::format("Latency p50 {:.1f} ms, p90 {:.1f} ms ({} requests after 1 warm-up)\n", latency.p50,
                            latency.p90, latency.runs);
        if (!envelope.gate)
        {
            return text
                   + fmt::format("REPORT ONLY: this package has no accuracy bar for precision {}\n",
                                 envelope.precision);
        }
        if (verdict.within) { return text + "PASS\n"; }
        if (verdict.cosine < envelope.min_cosine)
        {
            text += fmt::format("FAIL: mean cosine {:.5f} is below the bar {}\n", verdict.cosine, envelope.min_cosine);
        }
        if (verdict.mean_abs > envelope.max_mean_abs)
        {
            text +=
                fmt::format("FAIL: mean error {:.5f} is above the bar {}\n", verdict.mean_abs, envelope.max_mean_abs);
        }
        return text
               + "Raise the precision of a part of the policy and compile again (see \"Quantizing a VLA for "
                 "LLiMa\").\n";
    }

} // namespace simaai::llima::action
