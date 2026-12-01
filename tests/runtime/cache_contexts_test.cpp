#include "runtime_test_utils.hpp"
#include "setup.hpp"
#include "vision_language_model.hpp"

#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>

using namespace simaai::llima;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void exercise(const std::filesystem::path& path, const char* draft_path) {
    VisionLanguageModel model(path, {.max_cache_slots = 2});
    if (draft_path) {
        VisionLanguageModel draft(draft_path);
        model.set_draft_vlm(&draft);
    }
    require(model.cache_count() == 0, "construction retained a warmup context");
    require(model.cache_bytes_per_slot() > 0, "missing per-slot memory accounting");
    auto chat = model.create_chat();
    std::string system_prompt = "You are concise.";
    for (int i = 0; i < 80; ++i) system_prompt += " Use precise words.";
    chat.set_system_prompt(system_prompt);
    chat.add_query("What is the capital of Germany?");
    auto other = model.create_chat();
    other.set_system_prompt("Answer briefly. " + system_prompt);
    other.add_query("What is the capital of France?");
    GenerationOptions oversized{.max_new_tokens = UINT16_MAX, .reject_oversized_prompt = true,
                                 .cache_id = "rejected"};
    bool rejected = false;
    try { model.generate(chat, oversized); }
    catch (const std::length_error&) { rejected = true; }
    require(rejected && model.cache_count() == 0, "Invalid first use claimed a slot");
    auto run = [&](const Chat& prompt, std::optional<std::string> id, bool created,
                   bool warm) {
        GenerationOptions options;
        options.max_new_tokens = 24;
        options.performance_summary = false;
        options.cache_id = id;
        options.callbacks.text = [](const std::string&, bool, bool) {};
        auto result = model.generate(prompt, options);
        require(result.finish != ChatResult::Finish::Cancelled, "unexpected cancellation");
        require(!test::trim(result.text).empty(), "missing generated text");
        require(result.performance.cache_created == created, "wrong cache creation metric");
        require((result.performance.cached_prompt_tokens > 0) == warm, "wrong cached-token metric");
        return std::pair{std::move(result.token_ids), result.performance.accepted_draft_tokens};
    };
    const auto a = run(chat, "a", true, false);
    const auto b = run(other, "b", true, false);
    for (int i = 0; i < 3; ++i) {
        require(run(chat, "a", false, true) == a, "switching contexts changed A output");
        require(run(other, "b", false, true) == b, "switching contexts changed B output");
    }
    for (const auto id : {std::optional<std::string>{"c"}, std::optional<std::string>{}}) {
        bool capacity = false;
        try { run(chat, id, true, false); }
        catch (const CacheCapacityError&) { capacity = true; }
        require(capacity, "new context bypassed capacity limit");
    }
    const auto require_full = [&](auto operation) {
        try {
            operation();
        } catch (const CacheCapacityError&) {
            return;
        }
        throw std::runtime_error("An unnamed scoring or timing request bypassed cache capacity");
    };
    require_full([&] { model.run_model_for_logits(a.first); });
    require_full([&] { model.run_model_for_loglikelihood(a.first, 0, a.first); });
    require_full([&] { model.run_model_for_ttnt(a.first, {.max_new_tokens = 1}); });
    require(run(chat, "a", false, true) == a, "Rejected scoring changed A");
    require(run(other, "b", false, true) == b, "Rejected timing changed B");
    require(model.cache_count() == 2, "capacity failure changed assignments");
    require(!model.remove_cache("missing"), "missing cache was removed");
    require(model.remove_cache("a"), "failed to remove A");
    require(run(chat, std::nullopt, true, false) == a, "unnamed context changed output");
    require(run(other, "b", false, true) == b, "removing A invalidated B");
    model.clear_caches();
    require(model.cache_count() == 0, "clear did not release assignments");
    require(run(chat, "a", true, false) == a, "recreated A changed output");
    require(run(other, "b", true, false) == b, "recreated B changed output");

    // Failed/cancelled requests invalidate only their selected context.
    std::stop_source stop;
    stop.request_stop();
    GenerationOptions cancelled;
    cancelled.cache_id = "a";
    cancelled.stop = stop.get_token();
    cancelled.max_new_tokens = 24;
    require(model.generate(chat, cancelled).finish == ChatResult::Finish::Cancelled,
            "pre-cancelled request completed");
    require(run(other, "b", false, true) == b, "cancelling A invalidated B");
    require(run(chat, "a", false, true) == a, "pre-cancelled A lost its cache");
    GenerationOptions active_cancel;
    active_cancel.max_new_tokens = 512;
    active_cancel.cache_id = "a";
    bool busy_rejected = false;
    size_t workspace_bytes = 0;
    active_cancel.callbacks.info = [&](const std::string& key, double) {
        if (key != "ttft") return;
        require(model.cache_count() == 2, "cache count is unavailable during generation");
        workspace_bytes = model.workspace_memory_bytes();
        try { model.clear_caches(); }
        catch (const std::logic_error&) { busy_rejected = true; }
        model.stop_model();
    };
    auto story = model.create_chat();
    story.add_query("Write a long detailed story about a journey through space.");
    require(model.generate(story, active_cancel).finish == ChatResult::Finish::Cancelled,
            "active cancellation failed");
    require(busy_rejected, "cache control from a callback did not reject the busy model");
    require(workspace_bytes > 0 && workspace_bytes == model.workspace_memory_bytes(),
            "workspace memory snapshot changed after cancellation");
    require(run(other, "b", false, true) == b, "active cancellation of A invalidated B");
    require(run(chat, "a", false, false) == a, "cancelled A was not safely rebuilt");
    require(model.remove_cache("a"), "failed to remove A before first-use cancellation");
    active_cancel.cache_id = "cancelled-first-use";
    require(model.generate(story, active_cancel).finish == ChatResult::Finish::Cancelled,
            "first-use cancellation failed");
    require(model.cache_count() == 1, "cancelled first use claimed a slot");
    require(run(other, "b", false, true) == b, "first-use cancellation invalidated B");
    std::stop_source stop_at_end;
    GenerationOptions terminal_cancel{.max_new_tokens = 24, .stop = stop_at_end.get_token(),
                                     .performance_summary = false, .cache_id = "terminal-cancelled"};
    terminal_cancel.callbacks.info = [&](const std::string& key, double) {
        if (key == "END" || key == "FULL") stop_at_end.request_stop();
    };
    require(model.generate(chat, terminal_cancel).finish == ChatResult::Finish::Cancelled,
            "terminal callback cancelled too late to affect the result");
    require(model.cache_count() == 1, "cancellation from the terminal callback retained a new slot");
    require(run(chat, "a", true, false) == a, "cancelled first use left the slot unusable");
    bool invalid = false;
    try { run(chat, "", false, false); }
    catch (const std::invalid_argument&) { invalid = true; }
    require(invalid, "empty cache ID accepted");
    model.clear_caches();
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto path = argc > 1 ? std::filesystem::path(argv[1]) :
            test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL",
                test::kDefaultTextModelName, "text", "devkit/vlm_config.json");
        connect({}, "/tmp/sima_lmm_cache_contexts_test.log", spdlog::level::info);
        try { exercise(path, argc > 2 ? argv[2] : nullptr); }
        catch (...) { disconnect(); throw; }
        disconnect();
        std::cout << "CACHE_CONTEXTS result=PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CACHE_CONTEXTS result=FAIL error=" << error.what() << '\n';
        return 1;
    }
}
