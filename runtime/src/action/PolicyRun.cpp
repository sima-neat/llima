#include "action/PolicyRun.hpp"

#include <chrono>
#include <exception>
#include <iostream>

#include <fmt/format.h>

#include "FileProvider.hpp"
#include "action/ActionConfig.hpp"

namespace simaai::llima::action
{

    namespace
    {
        PolicyReport check_episodes(ActionModel& model,
                                    const ActionConfig& config,
                                    const Fixtures& fixtures,
                                    PolicyReport report,
                                    size_t repeat);
    } // namespace


    PolicyReport check_policy(ActionModel& model,
                              const ActionConfig& config,
                              const Fixtures& fixtures,
                              const FixtureEnvelope& envelope,
                              size_t repeat)
    {
        PolicyReport report;
        report.envelope = envelope;
        if (!fixtures.episodes.empty()) { return check_episodes(model, config, fixtures, std::move(report), repeat); }
        std::vector<std::vector<cv::Mat>> images;
        images.reserve(fixtures.samples.size()); // The requests refer to these views.
        std::vector<ActionRequest> robot_requests;
        for (const auto& sample : fixtures.samples)
        {
            const auto& views        = images.emplace_back(fixture_images(sample));
            const auto& robot        = robot_requests.emplace_back(fixture_request(sample, views, false));
            const auto robot_answer  = model.run(robot);
            const auto model_actions = model.run(fixture_request(sample, views, true)).actions;
            report.results.push_back({ sample.name, compare(robot_answer.actions, sample.expected),
                                       compare(model_actions, sample.expected_norm),
                                       judge_decisions(robot_answer, sample, envelope.decisions, config.action_dim) });
        }
        report.verdict = judge(report.results, envelope);
        // The first request after the accuracy pass is run and discarded (first-touch effects).
        model.run(robot_requests.front());
        report.latency = summarize_latency(time_requests(model, robot_requests, repeat));
        return report;
    }


    namespace
    {
        PolicyReport check_episodes(ActionModel& model,
                                    const ActionConfig& config,
                                    const Fixtures& fixtures,
                                    PolicyReport report,
                                    size_t repeat)
        {
            const auto run = [&](const ActionRequest& request) {
                return model.run(request);
            };
            const auto new_episode = [&] {
                model.clear_caches();
            };
            report.results = replay_episodes(fixtures, config, run, new_episode);
            for (const auto& episode : fixtures.episodes)
            {
                report.episodes.push_back({ episode.name, episode.steps.front(), episode.steps.size(),
                                            event_agreement(fixtures, episode, config) });
            }
            report.verdict = judge(report.results, report.envelope);
            // Timing replays the episodes in order (memory as on an episode) after one discarded first request.
            std::vector<double> milliseconds;
            bool warm = false;
            while (milliseconds.size() < repeat)
            {
                replay_episodes(
                    fixtures, config,
                    [&](const ActionRequest& request) {
                        using Clock      = std::chrono::steady_clock;
                        const auto start = Clock::now();
                        auto result      = model.run(request);
                        if (warm && milliseconds.size() < repeat)
                        {
                            milliseconds.push_back(
                                std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                        }
                        warm = true;
                        return result;
                    },
                    new_episode);
            }
            report.latency = summarize_latency(std::move(milliseconds));
            return report;
        }
    } // namespace


    std::vector<double> time_requests(ActionModel& model, std::span<const ActionRequest> requests, size_t repeat)
    {
        using Clock = std::chrono::steady_clock;
        std::vector<double> milliseconds;
        milliseconds.reserve(repeat);
        for (size_t i = 0; i < repeat; ++i)
        {
            const auto start = Clock::now();
            model.run(requests[i % requests.size()]);
            milliseconds.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        return milliseconds;
    }

    int run_policy_check(const std::filesystem::path& model_path, size_t repeat)
    {
        try
        {
            const auto fixtures_dir = model_path / "fixtures";
            if (!std::filesystem::is_regular_file(fixtures_dir / "fixtures.json"))
            {
                std::cout << fmt::format("{} has no recorded requests (fixtures/fixtures.json). Compile the policy "
                                         "with --data to record them, then deploy it again.\n",
                                         model_path.string())
                          << std::flush;
                return CheckNotRun;
            }
            DiskFileProvider files(model_path);
            const auto config   = load_action_config(files);
            const auto fixtures = load_fixtures(fixtures_dir, config);
            if (!fixtures.envelope)
            {
                std::cout << "fixtures/fixtures.json has no envelope: compile the policy again with --data.\n"
                          << std::flush;
                return CheckNotRun;
            }
            std::cout << "Loading the policy\n" << std::flush;
            ActionModel model(model_path);
            const auto report = check_policy(model, config, fixtures, *fixtures.envelope, repeat);
            std::cout << format_report(report) << std::flush;
            return check_status(report);
        }
        catch (const std::exception& error)
        {
            std::cout << "The check could not run: " << error.what() << '\n' << std::flush;
            return CheckNotRun;
        }
    }

} // namespace simaai::llima::action
