#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <utility>

using namespace simaai::llima;

namespace
{
    using simaai::llima::test::Require;
    using simaai::llima::test::RequireThrows;

    void Exercise(const std::filesystem::path& path, const char* draft_path)
    {
        VisionLanguageModel model(path, { .MaxCacheSlots = 2 });
        if (draft_path)
        {
            VisionLanguageModel draft(draft_path);
            model.SetDraftVlm(&draft);
        }
        Require(model.GetCacheCount() == 0, "construction retained a warmup context");
        Require(model.GetCacheBytesPerSlot() > 0, "missing per-slot memory accounting");
        auto        chat          = model.CreateChat();
        std::string system_prompt = "You are concise.";
        for (int i = 0; i < 80; ++i)
        {
            system_prompt += " Use precise words.";
        }
        chat.SetSystemPrompt(system_prompt);
        chat.AddQuery("What is the capital of Germany?");
        auto other = model.CreateChat();
        other.SetSystemPrompt("Answer briefly. " + system_prompt);
        other.AddQuery("What is the capital of France?");
        GenerationOptions oversized { .MaxNewTokens = UINT16_MAX, .RejectOversizedPrompt = true, .CacheId = "rejected" };
        Require(test::Throws<std::length_error>([&] { model.Generate(chat, oversized); }) && model.GetCacheCount() == 0,
                "Invalid first use claimed a slot");
        auto run = [&](const Chat& prompt, std::optional<std::string> id, bool created, bool warm) {
            GenerationOptions options;
            options.MaxNewTokens       = 24;
            options.PerformanceSummary = false;
            options.CacheId            = std::move(id);
            options.Callbacks.Text     = [](const std::string&, bool, bool) {
            };
            auto result = model.Generate(prompt, options);
            Require(result.Finish != FinishReason::Cancelled, "unexpected cancellation");
            Require(!test::Trim(result.Text).empty(), "missing generated text");
            Require(result.Performance.CacheCreated == created, "wrong cache creation metric");
            Require((result.Performance.CachedPromptTokens > 0) == warm, "wrong cached-token metric");
            return std::pair { std::move(result.TokenIds), result.Performance.AcceptedDraftTokens };
        };
        const auto a = run(chat, "a", true, false);
        const auto b = run(other, "b", true, false);
        for (int i = 0; i < 3; ++i)
        {
            Require(run(chat, "a", false, true) == a, "switching contexts changed A output");
            Require(run(other, "b", false, true) == b, "switching contexts changed B output");
        }
        for (const auto id : { std::optional<std::string> { "c" }, std::optional<std::string> {} })
        {
            RequireThrows<CacheCapacityError>([&] { run(chat, id, true, false); }, "new context bypassed capacity limit");
        }
        RequireThrows<CacheCapacityError>([&] { model.RunModelForLogits(a.first); },
                                          "An unnamed scoring request bypassed cache capacity");
        RequireThrows<CacheCapacityError>([&] { model.RunModelForLoglikelihood(a.first, 0, a.first); },
                                          "An unnamed log-likelihood request bypassed cache capacity");
        RequireThrows<CacheCapacityError>([&] { model.RunModelForTtnt(a.first, { .MaxNewTokens = 1 }); },
                                          "An unnamed timing request bypassed cache capacity");
        Require(run(chat, "a", false, true) == a, "Rejected scoring changed A");
        Require(run(other, "b", false, true) == b, "Rejected timing changed B");
        Require(model.GetCacheCount() == 2, "capacity failure changed assignments");
        Require(!model.RemoveCache("missing"), "missing cache was removed");
        Require(model.RemoveCache("a"), "failed to remove A");
        Require(run(chat, std::nullopt, true, false) == a, "unnamed context changed output");
        Require(run(other, "b", false, true) == b, "removing A invalidated B");
        model.ClearCaches();
        Require(model.GetCacheCount() == 0, "clear did not release assignments");
        Require(run(chat, "a", true, false) == a, "recreated A changed output");
        Require(run(other, "b", true, false) == b, "recreated B changed output");

        // Failed/cancelled requests invalidate only their selected context.
        std::stop_source stop;
        stop.request_stop();
        GenerationOptions cancelled;
        cancelled.CacheId      = "a";
        cancelled.Stop         = stop.get_token();
        cancelled.MaxNewTokens = 24;
        Require(model.Generate(chat, cancelled).Finish == FinishReason::Cancelled,
                "pre-cancelled request completed");
        Require(run(other, "b", false, true) == b, "cancelling A invalidated B");
        Require(run(chat, "a", false, true) == a, "pre-cancelled A lost its cache");
        GenerationOptions active_cancel;
        active_cancel.MaxNewTokens   = 512;
        active_cancel.CacheId        = "a";
        bool   busy_rejected         = false;
        size_t workspace_bytes       = 0;
        active_cancel.Callbacks.Info = [&](const std::string& key, double) {
            if (key != "ttft")
            {
                return;
            }
            Require(model.GetCacheCount() == 2, "cache count is unavailable during generation");
            workspace_bytes = model.GetWorkspaceMemoryBytes();
            busy_rejected   = test::Throws<std::logic_error>([&] { model.ClearCaches(); });
            model.StopModel();
        };
        auto story = model.CreateChat();
        story.AddQuery("Write a long detailed story about a journey through space.");
        Require(model.Generate(story, active_cancel).Finish == FinishReason::Cancelled,
                "active cancellation failed");
        Require(busy_rejected, "cache control from a callback did not reject the busy model");
        Require(workspace_bytes > 0 && workspace_bytes == model.GetWorkspaceMemoryBytes(),
                "workspace memory snapshot changed after cancellation");
        Require(run(other, "b", false, true) == b, "active cancellation of A invalidated B");
        Require(run(chat, "a", false, false) == a, "cancelled A was not safely rebuilt");
        Require(model.RemoveCache("a"), "failed to remove A before first-use cancellation");
        active_cancel.CacheId = "cancelled-first-use";
        Require(model.Generate(story, active_cancel).Finish == FinishReason::Cancelled,
                "first-use cancellation failed");
        Require(model.GetCacheCount() == 1, "cancelled first use claimed a slot");
        Require(run(other, "b", false, true) == b, "first-use cancellation invalidated B");
        std::stop_source  stop_at_end;
        GenerationOptions terminal_cancel { .MaxNewTokens = 24, .Stop = stop_at_end.get_token(), .PerformanceSummary = false, .CacheId = "terminal-cancelled" };
        terminal_cancel.Callbacks.Info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL")
            {
                stop_at_end.request_stop();
            }
        };
        Require(model.Generate(chat, terminal_cancel).Finish == FinishReason::Cancelled,
                "terminal callback cancelled too late to affect the result");
        Require(model.GetCacheCount() == 1, "cancellation from the terminal callback retained a new slot");
        Require(run(chat, "a", true, false) == a, "cancelled first use left the slot unusable");
        RequireThrows<std::invalid_argument>([&] { run(chat, "", false, false); }, "empty cache ID accepted");
        model.ClearCaches();
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto path = argc > 1 ? std::filesystem::path(argv[1]) :
                                     test::ResolveModelDir("SIMA_TEST_LLIMA_TEXT_MODEL",
                                                           test::DefaultTextModelName,
                                                           "text",
                                                           "devkit/vlm_config.json");

        test::Connection connection("/tmp/sima_lmm_cache_contexts_test.log", spdlog::level::info);
        Exercise(path, argc > 2 ? argv[2] : nullptr);
        connection.Close();
        std::cout << "CACHE_CONTEXTS result=PASS\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "CACHE_CONTEXTS result=FAIL error=" << error.what() << '\n';
        return 1;
    }
}
