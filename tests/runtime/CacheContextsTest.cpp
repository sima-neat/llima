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
    using simaai::llima::test::require;
    using simaai::llima::test::require_throws;

    void exercise(const std::filesystem::path& path, const char* draft_path)
    {
        VisionLanguageModel model(path, { .max_cache_slots = 2 });
        if (draft_path)
        {
            VisionLanguageModel draft(draft_path);
            model.set_draft_vlm(&draft);
        }
        require(model.get_cache_count() == 0, "construction retained a warmup context");
        require(model.get_cache_bytes_per_slot() > 0, "missing per-slot memory accounting");
        auto chat                 = model.create_chat();
        std::string system_prompt = "You are concise.";
        for (int i = 0; i < 80; ++i) { system_prompt += " Use precise words."; }
        chat.set_system_prompt(system_prompt);
        chat.add_query("What is the capital of Germany?");
        auto other = model.create_chat();
        other.set_system_prompt("Answer briefly. " + system_prompt);
        other.add_query("What is the capital of France?");
        GenerationOptions oversized { .max_new_tokens          = UINT16_MAX,
                                      .reject_oversized_prompt = true,
                                      .cache_id                = "rejected" };
        require(test::throws<std::length_error>([&] { model.generate(chat, oversized); })
                    && model.get_cache_count() == 0,
                "Invalid first use claimed a slot");
        auto run = [&](const Chat& prompt, std::optional<std::string> id, bool created, bool warm) {
            GenerationOptions options;
            options.max_new_tokens      = 24;
            options.performance_summary = false;
            options.cache_id            = std::move(id);
            options.callbacks.text      = [](const std::string&, bool, bool) {
            };
            auto result = model.generate(prompt, options);
            require(result.finish != FinishReason::Cancelled, "unexpected cancellation");
            require(!test::trim(result.text).empty(), "missing generated text");
            require(result.performance.cache_created == created, "wrong cache creation metric");
            require((result.performance.cached_prompt_tokens > 0) == warm, "wrong cached-token metric");
            return std::pair { std::move(result.token_ids), result.performance.accepted_draft_tokens };
        };
        const auto a = run(chat, "a", true, false);
        const auto b = run(other, "b", true, false);
        for (int i = 0; i < 3; ++i)
        {
            require(run(chat, "a", false, true) == a, "switching contexts changed A output");
            require(run(other, "b", false, true) == b, "switching contexts changed B output");
        }
        // The shorter chat is a prefix of the longer one. Its answer must not come from the old response.
        auto longer = chat;
        longer.add_response("Paris");
        longer.add_query("Thanks.");
        run(longer, "a", false, true);
        require(run(chat, "a", false, true) == a, "a longer chat changed the shorter chat's output");
        for (const auto id : { std::optional<std::string> { "c" }, std::optional<std::string> {} })
        {
            require_throws<CacheCapacityError>([&] { run(chat, id, true, false); },
                                               "new context bypassed capacity limit");
        }
        require_throws<CacheCapacityError>([&] { model.run_model_for_logits(a.first); },
                                           "An unnamed scoring request bypassed cache capacity");
        require_throws<CacheCapacityError>([&] { model.run_model_for_loglikelihood(a.first, 0, a.first); },
                                           "An unnamed log-likelihood request bypassed cache capacity");
        require_throws<CacheCapacityError>([&] { model.run_model_for_ttnt(a.first, { .max_new_tokens = 1 }); },
                                           "An unnamed timing request bypassed cache capacity");
        require(run(chat, "a", false, true) == a, "Rejected scoring changed A");
        require(run(other, "b", false, true) == b, "Rejected timing changed B");
        require(model.get_cache_count() == 2, "capacity failure changed assignments");
        require(!model.remove_cache("missing"), "missing cache was removed");
        require(model.remove_cache("a"), "failed to remove A");
        require(run(chat, std::nullopt, true, false) == a, "unnamed context changed output");
        require(run(other, "b", false, true) == b, "removing A invalidated B");
        model.clear_caches();
        require(model.get_cache_count() == 0, "clear did not release assignments");
        require(run(chat, "a", true, false) == a, "recreated A changed output");
        require(run(other, "b", true, false) == b, "recreated B changed output");

        // Failed/cancelled requests invalidate only their selected context.
        std::stop_source stop;
        stop.request_stop();
        GenerationOptions cancelled;
        cancelled.cache_id       = "a";
        cancelled.stop           = stop.get_token();
        cancelled.max_new_tokens = 24;
        require(model.generate(chat, cancelled).finish == FinishReason::Cancelled, "pre-cancelled request completed");
        require(run(other, "b", false, true) == b, "cancelling A invalidated B");
        require(run(chat, "a", false, true) == a, "pre-cancelled A lost its cache");
        GenerationOptions active_cancel;
        active_cancel.max_new_tokens = 512;
        active_cancel.cache_id       = "a";
        bool busy_rejected           = false;
        size_t workspace_bytes       = 0;
        active_cancel.callbacks.info = [&](const std::string& key, double) {
            if (key != "ttft") { return; }
            require(model.get_cache_count() == 2, "cache count is unavailable during generation");
            workspace_bytes = model.get_workspace_memory_bytes();
            busy_rejected   = test::throws<std::logic_error>([&] { model.clear_caches(); });
            model.stop_model();
        };
        auto story = model.create_chat();
        story.add_query("Write a long detailed story about a journey through space.");
        require(model.generate(story, active_cancel).finish == FinishReason::Cancelled, "active cancellation failed");
        require(busy_rejected, "cache control from a callback did not reject the busy model");
        require(workspace_bytes > 0 && workspace_bytes == model.get_workspace_memory_bytes(),
                "workspace memory snapshot changed after cancellation");
        require(run(other, "b", false, true) == b, "active cancellation of A invalidated B");
        require(run(chat, "a", false, false) == a, "cancelled A was not safely rebuilt");
        require(model.remove_cache("a"), "failed to remove A before first-use cancellation");
        active_cancel.cache_id = "cancelled-first-use";
        require(model.generate(story, active_cancel).finish == FinishReason::Cancelled,
                "first-use cancellation failed");
        require(model.get_cache_count() == 1, "cancelled first use claimed a slot");
        require(run(other, "b", false, true) == b, "first-use cancellation invalidated B");
        std::stop_source stop_at_end;
        GenerationOptions terminal_cancel { .max_new_tokens      = 24,
                                            .stop                = stop_at_end.get_token(),
                                            .performance_summary = false,
                                            .cache_id            = "terminal-cancelled" };
        terminal_cancel.callbacks.info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL") { stop_at_end.request_stop(); }
        };
        require(model.generate(chat, terminal_cancel).finish == FinishReason::Cancelled,
                "terminal callback cancelled too late to affect the result");
        require(model.get_cache_count() == 1, "cancellation from the terminal callback retained a new slot");
        require(run(chat, "a", true, false) == a, "cancelled first use left the slot unusable");
        require_throws<std::invalid_argument>([&] { run(chat, "", false, false); }, "empty cache ID accepted");
        model.clear_caches();
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        const auto path = argc > 1 ? std::filesystem::path(argv[1]) :
                                     test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName,
                                                             "text", "devkit/vlm_config.json");

        test::Connection connection("/tmp/sima_lmm_cache_contexts_test.log", spdlog::level::info);
        exercise(path, argc > 2 ? argv[2] : nullptr);
        connection.close();
        std::cout << "CACHE_CONTEXTS result=PASS\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "CACHE_CONTEXTS result=FAIL error=" << error.what() << '\n';
        return 1;
    }
}
