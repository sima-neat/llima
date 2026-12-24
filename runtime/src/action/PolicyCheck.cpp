#include "action/PolicyCheck.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <fmt/format.h>

#include "action/EpisodeMemory.hpp"

namespace simaai::llima::action
{

    namespace
    {
        // The fewest agreeing requests a decision check with `min_agreement` accepts.
        size_t required(double min_agreement, size_t requests)
        {
            return static_cast<size_t>(std::ceil(min_agreement * static_cast<double>(requests) - 1e-9));
        }

    } // namespace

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
        const auto& checks     = envelope.decisions;
        verdict.decisions      = summarize_decisions(results, checks);
        const auto& summary    = verdict.decisions;
        const auto meets       = [](size_t agree, size_t requests, double min_agreement) {
            return agree >= required(min_agreement, requests);
        };
        verdict.decisions_within =
            !(checks.stop && checks.stop->gate
              && !meets(summary.stop_agree, summary.stop_requests, checks.stop->min_agreement))
            && !(checks.template_choice && checks.template_choice->gate
                 && !meets(summary.template_agree, summary.template_requests, checks.template_choice->min_agreement))
            && !(checks.endpoint && checks.endpoint->gate && summary.endpoint_within != summary.endpoint_requests);
        return verdict;
    }


    DecisionResult judge_decisions(const ActionResult& answer,
                                   const FixtureSample& sample,
                                   const DecisionChecks& checks,
                                   uint32_t action_dim)
    {
        DecisionResult result;
        const auto missing = [&](const char* what) {
            return std::invalid_argument(fmt::format("Fixture {}: {}", sample.name, what));
        };
        if (checks.stop)
        {
            if (sample.expected_stop.empty()) { throw missing("the stop check needs expected stop.npy"); }
            const auto& stop = *checks.stop;
            result.stop = stop_agreement(answer.actions, sample.expected_stop, action_dim, stop.lane, stop.threshold,
                                         stop.tie_band)
                          == 1.0;
        }
        if (checks.template_choice)
        {
            if (!sample.expected_template) { throw missing("the template check needs expected template.npy"); }
            if (!answer.source_component)
            {
                throw missing("the template check needs a policy with a template mixture");
            }
            result.chosen_template          = static_cast<int32_t>(*answer.source_component);
            result.expected_template        = sample.expected_template;
            result.template_margin          = sample.template_margin;
            result.margin_at_request_frames = sample.at_request_frames;
        }
        if (checks.endpoint)
        {
            if (action_dim == 0 || answer.actions.size() != sample.expected.size()
                || answer.actions.size() < action_dim)
            {
                throw missing("the end point needs the recorded actions");
            }
            const size_t last = answer.actions.size() - action_dim;
            double squared    = 0;
            for (const auto lane : checks.endpoint->lanes)
            {
                if (lane >= action_dim) { throw missing("the end point names a lane past the actions"); }
                const double d = double(answer.actions[last + lane]) - sample.expected[last + lane];
                squared += d * d;
            }
            result.endpoint = std::sqrt(squared);
        }
        return result;
    }


    DecisionSummary summarize_decisions(std::span<const FixtureResult> results, const DecisionChecks& checks)
    {
        DecisionSummary summary;
        double endpoint_sum = 0;
        for (const auto& result : results)
        {
            const auto& d = result.decisions;
            if (d.stop)
            {
                ++summary.stop_requests;
                summary.stop_agree += *d.stop;
            }
            if (d.chosen_template && d.expected_template)
            {
                ++summary.template_requests;
                summary.template_agree += *d.chosen_template == *d.expected_template;
            }
            if (d.endpoint)
            {
                ++summary.endpoint_requests;
                summary.endpoint_within += checks.endpoint && *d.endpoint <= checks.endpoint->max_error;
                endpoint_sum += *d.endpoint;
                if (summary.endpoint_worst.empty() || *d.endpoint > summary.endpoint_max)
                {
                    summary.endpoint_max   = *d.endpoint;
                    summary.endpoint_worst = result.name;
                }
            }
        }
        if (summary.endpoint_requests > 0) { summary.endpoint_mean = endpoint_sum / summary.endpoint_requests; }
        return summary;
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


    std::vector<FixtureResult> replay_episodes(const Fixtures& fixtures,
                                               const ActionConfig& config,
                                               const RunPolicy& run,
                                               const std::function<void()>& new_episode)
    {
        std::vector<FixtureResult> results(fixtures.samples.size());
        for (const bool model_coordinates : { false, true })
        {
            for (const auto& episode : fixtures.episodes)
            {
                new_episode();
                for (const size_t index : episode.steps)
                {
                    const auto& sample = fixtures.samples[index];
                    const auto images  = fixture_images(sample);
                    const auto normalized =
                        model_coordinates ? executed_rows(sample.history_actions, config) : std::vector<float> {};
                    auto request      = fixture_request(sample, images, model_coordinates);
                    request.history   = model_coordinates ? std::span<const float>(normalized) :
                                                            std::span<const float>(sample.history_actions);
                    const auto answer = run(request);
                    auto& result      = results[index];
                    result.name       = sample.name;
                    if (model_coordinates) { result.model = compare(answer.actions, sample.expected_norm); }
                    else
                    {
                        result.robot = compare(answer.actions, sample.expected);
                        if (fixtures.envelope)
                        {
                            result.decisions =
                                judge_decisions(answer, sample, fixtures.envelope->decisions, config.action_dim);
                        }
                    }
                }
            }
        }
        return results;
    }


    double event_agreement(const Fixtures& fixtures, const FixtureEpisode& episode, const ActionConfig& config)
    {
        if (!config.memory) { throw std::invalid_argument("This policy has no episode memory"); }
        EpisodeMemory memory(*config.memory, config.action_dim);
        size_t agree = 0;
        for (const size_t index : episode.steps)
        {
            const auto& sample = fixtures.samples[index];
            MemoryUpdate update;
            memory.begin(executed_rows(sample.history_actions, config), update);
            std::vector<int64_t> segments;
            for (const auto& segment : update.segments)
            {
                segments.push_back(static_cast<int64_t>(segment.start));
                segments.push_back(static_cast<int64_t>(segment.end));
            }
            agree += segments == sample.expected_segments;
            // A step without history assumes the previous answer: the recorded one stands for it.
            memory.commit(update, executed_rows(sample.expected, config));
        }
        return static_cast<double>(agree) / episode.steps.size();
    }


    double stop_agreement(std::span<const float> actions,
                          std::span<const uint8_t> expected_stop,
                          uint32_t dim,
                          uint32_t lane,
                          float threshold,
                          float tie_band)
    {
        if (dim == 0 || lane >= dim || actions.size() != expected_stop.size() * dim || expected_stop.empty())
        {
            throw std::invalid_argument("Stops to compare need one recorded stop per waypoint");
        }
        size_t agree = 0;
        for (size_t i = 0; i < expected_stop.size(); ++i)
        {
            const float value = actions[i * dim + lane];
            agree += std::abs(value - threshold) <= tie_band || (value > threshold) == (expected_stop[i] != 0);
        }
        return static_cast<double>(agree) / expected_stop.size();
    }


    int check_status(const PolicyReport& report)
    {
        const bool bar = !report.envelope.gate || report.verdict.within;
        return bar && report.verdict.decisions_within ? CheckPassed : CheckFailed;
    }


    namespace
    {
        std::string agreement(size_t agree, size_t requests)
        {
            return fmt::format("{}/{}", agree, requests);
        }

        std::string gate_text(bool gate, double min_agreement, size_t requests)
        {
            return gate ? fmt::format("bar {} of {}", required(min_agreement, requests), requests) : "report only";
        }

        // The decision lines after the accuracy table; `failures` collects the gated checks that fall short.
        std::string format_decisions(const PolicyReport& report, std::string& failures)
        {
            const auto& checks  = report.envelope.decisions;
            const auto& summary = report.verdict.decisions;
            if (!checks.stop && !checks.template_choice && !checks.endpoint) { return {}; }
            std::string text =
                "Decisions of the robot-unit answers against the floating-point policy (the reference)\n";
            if (checks.stop)
            {
                const auto& stop = *checks.stop;
                text +=
                    fmt::format("{:<11}{} of {} requests stop where the reference does (lane {} above {}, ties within "
                                "{} agree); {}\n",
                                "stop", summary.stop_agree, summary.stop_requests, stop.lane, stop.threshold,
                                stop.tie_band, gate_text(stop.gate, stop.min_agreement, summary.stop_requests));
                if (stop.gate && summary.stop_agree < required(stop.min_agreement, summary.stop_requests))
                {
                    failures += fmt::format("FAIL: {} of {} requests stop where the reference does, the bar is {}\n",
                                            summary.stop_agree, summary.stop_requests,
                                            required(stop.min_agreement, summary.stop_requests));
                }
            }
            if (checks.template_choice)
            {
                const auto& check = *checks.template_choice;
                text += fmt::format("{:<11}{} of {} requests start from the reference's template; {}\n", "template",
                                    summary.template_agree, summary.template_requests,
                                    gate_text(check.gate, check.min_agreement, summary.template_requests));
                for (const auto& result : report.results)
                {
                    const auto& d = result.decisions;
                    if (!d.chosen_template || !d.expected_template || *d.chosen_template == *d.expected_template)
                    {
                        continue;
                    }
                    text += fmt::format("{:<11}{}: template {}, the reference's {}{}\n", "", result.name,
                                        *d.chosen_template, *d.expected_template,
                                        d.template_margin ?
                                            fmt::format(" (recorded margin{} {:.3f})",
                                                        d.margin_at_request_frames ? " at the request frames" : "",
                                                        *d.template_margin) :
                                            std::string());
                }
                if (check.gate && summary.template_agree < required(check.min_agreement, summary.template_requests))
                {
                    failures += fmt::format("FAIL: {} of {} requests start from the reference's template, the bar is "
                                            "{}\n",
                                            summary.template_agree, summary.template_requests,
                                            required(check.min_agreement, summary.template_requests));
                }
            }
            if (checks.endpoint)
            {
                const auto& check = *checks.endpoint;
                text += fmt::format(
                    "{:<11}{} of {} requests end within {} robot units of the reference (mean {:.3f}, "
                    "max {:.3f} at {}); {}\n",
                    "end point", summary.endpoint_within, summary.endpoint_requests, check.max_error,
                    summary.endpoint_mean, summary.endpoint_max, summary.endpoint_worst,
                    check.gate ? fmt::format("bar {} of {}", summary.endpoint_requests, summary.endpoint_requests) :
                                 std::string("report only"));
                if (check.gate && summary.endpoint_within != summary.endpoint_requests)
                {
                    failures += fmt::format("FAIL: the end point of {} requests is more than {} robot units away\n",
                                            summary.endpoint_requests - summary.endpoint_within, check.max_error);
                }
            }
            return text;
        }

    } // namespace


    std::string format_report(const PolicyReport& report)
    {
        const auto& envelope = report.envelope;
        const auto& verdict  = report.verdict;
        const auto& checks   = envelope.decisions;
        const char* units    = envelope.model_space ? "normalized action units" : "robot action units";
        std::string text     = fmt::format("DevKit actions against the floating-point policy on {} recorded requests\n",
                                           report.results.size());
        text += fmt::format("Precision {}, compared in {}\n", envelope.precision, units);
        if (report.episodes.empty())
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
            // One row per episode: the means over its steps, its worst step, its memory events and the decisions
            // the envelope checks (agreeing steps; the largest end-point distance).
            text += fmt::format("{} episodes, every step in order with its recorded history\n", report.episodes.size());
            text += fmt::format("{:<10}{:>6}{:>10}{:>13}{:>12}{:>8}", "episode", "steps", "cosine", "mean error",
                                "worst step", "events");
            if (checks.stop) { text += fmt::format("{:>7}", "stop"); }
            if (checks.template_choice) { text += fmt::format("{:>10}", "template"); }
            if (checks.endpoint) { text += fmt::format("{:>11}", "end point"); }
            text += "\n";
            for (const auto& episode : report.episodes)
            {
                const auto steps = std::span(report.results).subspan(episode.first, episode.steps);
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
                text += fmt::format("{:<10}{:>6}{:>10.5f}{:>13.5f}{:>12}{:>8.3f}", episode.name, episode.steps,
                                    cosine / episode.steps, mean_abs / episode.steps, worst_name, episode.events);
                const auto decided = summarize_decisions(steps, checks);
                if (checks.stop) { text += fmt::format("{:>7}", agreement(decided.stop_agree, decided.stop_requests)); }
                if (checks.template_choice)
                {
                    text += fmt::format("{:>10}", agreement(decided.template_agree, decided.template_requests));
                }
                if (checks.endpoint) { text += fmt::format("{:>11.3f}", decided.endpoint_max); }
                text += "\n";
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
        std::string decision_failures;
        text += format_decisions(report, decision_failures);
        const auto& latency = report.latency;
        text += fmt::format("Latency p50 {:.1f} ms, p90 {:.1f} ms ({} requests after 1 warm-up)\n", latency.p50,
                            latency.p90, latency.runs);
        if (!envelope.gate)
        {
            return text
                   + fmt::format("REPORT ONLY: this package has no accuracy bar for precision {}\n", envelope.precision)
                   + decision_failures;
        }
        if (verdict.within && decision_failures.empty()) { return text + "PASS\n"; }
        if (verdict.cosine < envelope.min_cosine)
        {
            text += fmt::format("FAIL: mean cosine {:.5f} is below the bar {}\n", verdict.cosine, envelope.min_cosine);
        }
        if (verdict.mean_abs > envelope.max_mean_abs)
        {
            text +=
                fmt::format("FAIL: mean error {:.5f} is above the bar {}\n", verdict.mean_abs, envelope.max_mean_abs);
        }
        text += decision_failures;
        if (verdict.within) { return text; }
        return text
               + "Raise the precision of a part of the policy and compile again (see \"Quantizing a VLA for "
                 "LLiMa\").\n";
    }

} // namespace simaai::llima::action
