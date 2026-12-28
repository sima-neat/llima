#include "LanguageModelTestAccess.hpp"
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"
#include "vlm/VlmHelper.hpp"
#include <algorithm>
#include <atomic>
#include <csignal>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace simaai::llima;
using json = nlohmann::ordered_json;
namespace
{
    VisionLanguageModel* s_active_model = nullptr;
    void interrupt(int)
    {
        if (s_active_model) { s_active_model->stop_model(); }
    }
    using simaai::llima::test::require;
    using simaai::llima::test::require_throws;

    void check_direct_pair(const std::filesystem::path& target_root, const std::filesystem::path& draft_root)
    {
        const auto cfg = json::parse(std::ifstream(target_root / "devkit/vlm_config.json")).get<VlmConfig>();
        auto trace     = GenerationTrace::install();
        VlmHelper helper(cfg, target_root / "devkit", std::string(""), std::nullopt);
        TextStreamer target_stream(helper.get_tokenizer()), draft_stream(helper.get_tokenizer());
        target_stream.disable();
        draft_stream.disable();
        LanguageModel target(target_root, helper.get_stop_token_ids(), helper.get_image_token_id(),
                             helper.get_pad_token_id(), target_stream);
        auto make_draft = [&] {
            return std::make_unique<LanguageModel>(draft_root, helper.get_stop_token_ids(), std::nullopt,
                                                   helper.get_pad_token_id(), draft_stream);
        };
        auto draft   = make_draft();
        auto prepare = [&](const std::string& query) {
            Chat chat(helper);
            chat.clear_system_prompt();
            chat.set_enable_thinking(false);
            chat.add_query(query);
            return helper.preprocess(chat).input_token_ids;
        };
        const auto a         = prepare("List the first eight prime numbers, one per line.");
        const auto b         = prepare("Write a short paragraph about the moon.");
        const auto limit_for = [&](const auto& prompt) {
            return static_cast<uint16_t>(prompt.size() + cfg.lm_cfg.get_single_num_tokens() + 12);
        };
        auto generate = [&](const std::vector<uint32_t>& prompt) {
            GenerationPerformanceResult performance;
            auto result = target.run_model(
                prompt, { .max_total_tokens = limit_for(prompt), .performance = &performance }, draft.get());
            require(result && !result->empty(), "Direct speculative generation did not return tokens");
            require(performance.accepted_draft_tokens.has_value(),
                    "Direct generation did not run speculative decoding");
            return std::pair { std::move(*result), *performance.accepted_draft_tokens };
        };

        const auto gold_a = generate(a);
        if (cfg.lm_cfg.speculative_decoding_cfg->is_eagle3())
        {
            require(generate(a) == gold_a, "Exact EAGLE3 prompt reuse changed output or draft acceptance");
        }
        const auto gold_b = generate(b);
        require(generate(a) == gold_a && generate(b) == gold_b,
                "Direct speculative output or draft acceptance changed after prompt reuse");
        const std::vector<uint32_t> invalid { cfg.lm_cfg.token_cfg.vocab_size };
        require_throws([&] { generate(invalid); }, "Direct speculative request accepted an invalid token");
        require(LanguageModelTestAccess::get_kv_cache_len(*draft) == 0
                    && LanguageModelTestAccess::get_kv_cache_len(target) == 0,
                "A failed direct request retained target or draft cache state");
        require(generate(b) == gold_b, "Direct speculative error recovery changed output or draft acceptance");
        std::stop_source stop_at_first_token;
        trace->cancel_at("Time to the first token: ", stop_at_first_token);
        const auto interrupted = target.run_model(
            a, { .max_total_tokens = limit_for(a), .stop = stop_at_first_token.get_token() }, draft.get());
        require(stop_at_first_token.stop_requested(), "The direct speculative request never reached its first token");
        require(!interrupted, "Direct speculative generation returned tokens after cancellation");
        require(LanguageModelTestAccess::get_kv_cache_len(*draft) == 0, "Cancellation retained the draft cache");
        require(LanguageModelTestAccess::get_kv_cache_len(target) == 0, "Cancellation retained the target cache");
        require(generate(b) == gold_b, "Cancellation changed direct speculative output or draft acceptance");
        require(LanguageModelTestAccess::get_kv_cache_len(target) > 0, "Recovery did not populate the target cache");
        const auto previous_length       = LanguageModelTestAccess::get_kv_cache_len(target);
        const auto previous_draft_length = LanguageModelTestAccess::get_kv_cache_len(*draft);
        require_throws([&] { target.run_model(a, { .max_total_tokens = limit_for(a) }, &target); },
                       "Direct speculative generation accepted the target as its own draft");
        require(LanguageModelTestAccess::get_kv_cache_len(target) == previous_length
                    && LanguageModelTestAccess::get_kv_cache_len(*draft) == previous_draft_length,
                "Rejecting an incompatible draft changed a model cache");
        auto replacement = make_draft();
        target.attach_draft(*replacement);
        require(LanguageModelTestAccess::get_kv_cache_len(target) == 0,
                "Replacing a draft runner over the same package retained the old pair's cache");
        draft = std::move(replacement);
        require(generate(a) == gold_a, "Replacing the draft runner changed output or draft acceptance");
        std::cout << "Direct speculative pairing passed\n";
    }

    static_assert(std::is_aggregate_v<GenerationOptions>);
    static_assert(std::is_aggregate_v<TokenRunOptions>);

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc == 4 && std::string_view(argv[1]) == "--direct-pair")
        {
            test::Connection connection("/tmp/llima-direct-pair.log", spdlog::level::warn);
            check_direct_pair(argv[2], argv[3]);
            connection.close();
            return 0;
        }
        const auto root = argc > 1 ? std::filesystem::path(argv[1]) :
                                     test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName,
                                                             "generation text", "devkit/vlm_config.json");
        const auto cfg  = json::parse(std::ifstream(root / "devkit/vlm_config.json")).get<VlmConfig>();

        test::Connection connection("/tmp/llima-request-generation.log", spdlog::level::warn);

        auto trace = GenerationTrace::install(cfg.lm_cfg.is_dflash() ? spdlog::level::debug : spdlog::level::info);
        std::signal(SIGINT, interrupt);
        auto first = std::make_unique<VisionLanguageModel>(
            root,
            ModelOptions { .system_prompt = std::string {}, .max_cache_slots = cfg.lm_cfg.is_dflash() ? 2u : 1u });
        s_active_model = first.get();
        std::unique_ptr<VisionLanguageModel> draft;
        std::weak_ptr<FileProvider> draft_files;
        if (argc > 2 && std::string_view(argv[2]) != "-")
        {
            const std::filesystem::path draft_root(argv[2]);
            auto files  = std::make_shared<DiskFileProvider>(draft_root);
            draft_files = files;
            draft       = std::make_unique<VisionLanguageModel>(draft_root, ModelOptions { .files = std::move(files) });
            first->set_draft_vlm(draft.get());
        }
        VlmHelper helper(cfg, root / "devkit", std::string(""), std::nullopt);
        std::string prefix;
        for (int i = 0; i < 24; ++i) { prefix += "Reference note: keep each answer clear and accurate. "; }
        auto make_prompt = [&](const std::string& query) {
            Chat chat(helper);
            chat.clear_system_prompt();
            chat.set_enable_thinking(false);
            chat.add_query(prefix + query);
            return chat;
        };
        const auto primes = make_prompt("List the first eight prime numbers, one per line.");
        const auto moon   = make_prompt("Write a short paragraph about the moon.");
        const auto a      = helper.preprocess(primes).input_token_ids;
        const auto b      = helper.preprocess(moon).input_token_ids;
        auto generate     = [&](const std::vector<uint32_t>& input) {
            return first->run_model(input, { .max_new_tokens = 64 });
        };
        const auto gold_a = generate(a);
        const auto gold_b = generate(b);
        require(!gold_a.empty() && !gold_b.empty(), "Fresh references are empty");
        require(generate(a) == gold_a && generate(b) == gold_b, "Branched prompt reuse changed output");

        if (!cfg.lm_cfg.is_spec_decode())
        {
            TextStreamer stream(helper.get_tokenizer());
            stream.disable();
            LanguageModel direct(root, helper.get_stop_token_ids(), helper.get_image_token_id(),
                                 helper.get_pad_token_id(), stream);
            const auto output = direct.run_model(a, { .max_total_tokens = static_cast<uint16_t>(a.size() + 64) });
            require(output && *output == gold_a, "Automatic token staging changed ordinary output");
            const auto cached = LanguageModelTestAccess::get_kv_cache_len(direct);
            std::stop_source stopped;
            stopped.request_stop();
            require(!direct.run_model(b, { .stop = stopped.get_token() })
                        && LanguageModelTestAccess::get_kv_cache_len(direct) == cached,
                    "A pre-cancelled token request changed the cache");
        }
        const auto workspace = first->get_workspace_memory_bytes();

        std::atomic<bool> busy_rejected = false;
        GenerationOptions cancel_options { .max_new_tokens = 512 };
        cancel_options.callbacks.info = [&](const std::string& key, double) {
            if (key != "ttft") { return; }
            busy_rejected = test::throws<std::logic_error>([&] { first->unset_reloc(); })
                            && test::throws<std::logic_error>([&] { first->set_reloc("unused"); })
                            && first->get_workspace_memory_bytes() == workspace;
            first->stop_model();
        };
        auto cancel_chat = first->create_chat();
        cancel_chat.clear_system_prompt();
        cancel_chat.set_enable_thinking(false);
        cancel_chat.add_query("Write a long detailed story about a journey through space.");
        const auto cancelled = first->generate(cancel_chat, cancel_options);
        require(busy_rejected, "A busy workspace operation was not rejected from the callback");
        require(cancelled.finish == FinishReason::Cancelled, "Cancelled request returned a completed response");
        require(generate(a) == gold_a, "Cancellation recovery differs from fresh reference");
        const std::vector<uint32_t> invalid { cfg.lm_cfg.token_cfg.vocab_size };
        require_throws([&] { first->run_model(invalid, { .max_new_tokens = 64 }); },
                       "Out-of-vocabulary token was accepted");
        require(generate(b) == gold_b, "Exception recovery differs from fresh reference");
        std::cout << json { { "case", "cancel_exception_recovery" }, { "runtime_ok", true } }.dump() << '\n';

        if (draft && cfg.lm_cfg.is_dflash())
        {
            first->clear_caches();
            const GenerationOptions surviving_options { .max_new_tokens      = 64,
                                                        .stop_token_ids      = std::set<uint32_t> {},
                                                        .performance_summary = false,
                                                        .cache_id            = "verify-survivor" };
            const auto reference = first->generate(primes, surviving_options);
            require(reference.performance.accepted_draft_tokens.value_or(0) > 0,
                    "DFlash reference must exercise draft acceptance");
            GenerationOptions block_options { .max_new_tokens = 128, .stop_token_ids = std::set<uint32_t> {} };
            block_options.cache_id = "verify-cancelled";
            std::stop_source stop_at_verification;
            trace->cancel_at("DFlash target verification completed", stop_at_verification);
            block_options.stop           = stop_at_verification.get_token();
            bool streamed_first_token    = false;
            bool streamed_verified_token = false;
            bool signalled_full          = false;
            block_options.callbacks.info = [&](const std::string& key, double) {
                if (key == "ttft") { streamed_first_token = true; }
                if (key == "tps") { streamed_verified_token = true; }
                if (key == "FULL") { signalled_full = true; }
            };
            const auto interrupted = first->generate(cancel_chat, block_options);
            require(stop_at_verification.stop_requested(), "DFlash never completed target verification");
            require(interrupted.finish == FinishReason::Cancelled && streamed_first_token && !streamed_verified_token
                        && !signalled_full,
                    "DFlash published verification output or completed after cancellation");
            require(first->get_cache_count() == 1, "Cancelled DFlash request retained a new slot");
            const auto resumed = first->generate(primes, surviving_options);
            require(resumed.performance.cached_prompt_tokens > 0 && resumed.token_ids == reference.token_ids
                        && resumed.performance.accepted_draft_tokens == reference.performance.accepted_draft_tokens,
                    "DFlash verification cancellation changed the other slot");
            require(first->remove_cache("verify-survivor"), "DFlash survivor slot was lost");
            require(generate(a) == gold_a, "DFlash block cancellation left stale state");
        }

        std::atomic<unsigned> request_chunks      = 0;
        std::atomic<unsigned> request_events      = 0;
        std::atomic<unsigned> request_completions = 0;
        GenerationOptions options { .max_new_tokens = 16 };
        options.callbacks.text = [&](const std::string&, bool end, bool) {
            ++request_chunks;
            if (end) { ++request_completions; }
        };
        options.callbacks.info = [&](const std::string&, double) {
            ++request_events;
        };
        auto option_chat = first->create_chat();
        option_chat.add_query("Name three planets.");
        require(first->generate(option_chat, options).finish != FinishReason::Cancelled, "Request options failed");
        require(request_chunks > 0 && request_events > 0 && request_completions == 1,
                "Generation returned before its callbacks completed");
        const auto chunks                 = request_chunks.load();
        const auto events                 = request_events.load();
        std::atomic<unsigned> next_chunks = 0;
        first->generate(option_chat,
                        { .max_new_tokens = 16, .callbacks = { .text = [&](const std::string&, bool, bool) {
                                                    ++next_chunks;
                                                } } });
        require(next_chunks > 0 && request_chunks == chunks && request_events == events,
                "Request callbacks leaked into a later request");
        std::cout << json { { "case", "request_callback_isolation" }, { "runtime_ok", true } }.dump() << '\n';

        options.callbacks.info = [](const std::string& key, double) {
            if (key == "ttft") { throw std::runtime_error("Intentional request callback failure"); }
        };
        require_throws([&] { first->generate(option_chat, options); }, "Callback exception was swallowed");
        require(generate(a) == gold_a, "Callback exception left the next request corrupted");

        unsigned completions   = 0;
        options.callbacks.info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL")
            {
                ++completions;
                first->stop_model();
            }
        };
        require(first->generate(option_chat, options).finish == FinishReason::Cancelled,
                "Cancellation from the terminal callback arrived after result assembly");
        require(completions == 1, "Streaming completion was delivered more than once");

        std::stop_source raw_stop;
        TokenGenerationOptions raw_options { .max_new_tokens = 16, .stop = raw_stop.get_token() };
        raw_options.callbacks.info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL") { raw_stop.request_stop(); }
        };
        require_throws<RequestCancelledError>([&] { first->run_model(a, raw_options); },
                                              "The raw-token callback could not cancel its request");

        std::stop_source retired;
        options.stop                       = retired.get_token();
        options.max_new_tokens             = 32;
        options.stop_token_ids             = std::set<uint32_t> {};
        options.performance_summary        = false;
        options.preserve_structural_tokens = false;
        options.callbacks.info.reset();
        const auto reference = first->generate(option_chat, options);
        require(reference.finish == FinishReason::Length && !reference.token_ids.empty(),
                "Expected the token budget to end the request");
        require(reference.text == helper.get_tokenizer()->decode(reference.token_ids, true)
                    && reference.performance.generated_tokens == reference.token_ids.size(),
                "ChatResult text or metrics disagree with its token IDs");

        std::stop_source current;
        options.stop           = current.get_token();
        options.callbacks.info = [&](const std::string& key, double) {
            if (key == "ttft") { retired.request_stop(); }
        };
        auto next = first->generate(option_chat, options);
        require(retired.stop_requested() && next.finish == reference.finish && next.token_ids == reference.token_ids,
                "Stopping a completed request interrupted the next request");

        options.stop           = retired.get_token();
        options.callbacks.info = [](const std::string&, double) {
            throw std::runtime_error("Pre-cancel callback");
        };
        const auto skipped = first->generate(option_chat, options);
        require(skipped.finish == FinishReason::Cancelled && skipped.token_ids.empty() && skipped.text.empty()
                    && skipped.performance.generated_tokens == 0 && skipped.performance.prompt_tokens == 0,
                "An already-cancelled request generated output");
        require_throws<RequestCancelledError>([&] { first->run_model(a, { .stop = options.stop }); },
                                              "Pre-cancelled token generation succeeded");
        require_throws<RequestCancelledError>([&] { first->run_model_for_ttnt(a, { .stop = options.stop }); },
                                              "Pre-cancelled timing request succeeded");
        require_throws<RequestCancelledError>([&] { first->run_model_for_logits(a, options.stop); },
                                              "Pre-cancelled logits request succeeded");
        require_throws<RequestCancelledError>(
            [&] { first->run_model_for_loglikelihood(a, 0, a, { .stop = options.stop }); },
            "Pre-cancelled log-likelihood request succeeded");
        options.stop           = current.get_token();
        options.callbacks.info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL") { current.request_stop(); }
        };
        next = first->generate(option_chat, options);
        require(next.finish == FinishReason::Cancelled && next.token_ids.empty() && next.text.empty()
                    && next.performance.prompt_tokens == 0,
                "A terminal callback cancelled too late to affect ChatResult");

        require(a.size() != b.size(), "Prompt-count checks need prompts of different lengths");
        // EAGLE3 drops its reusable prefix when it stops at the token budget.
        const bool keeps_prompt       = !draft || cfg.lm_cfg.is_dflash() || cfg.lm_cfg.is_gemma4_mtp_target();
        const auto check_prompt_count = [&](const Chat& prompt, size_t expected) {
            const GenerationOptions count_options { .max_new_tokens = 64, .performance_summary = false };
            first->clear_caches();
            const auto cold = first->generate(prompt, count_options).performance;
            const auto warm = first->generate(prompt, count_options).performance;
            require(cold.cached_prompt_tokens == 0 && (!keeps_prompt || warm.cached_prompt_tokens > 0),
                    "Prompt-count checks did not run cold and then warm");
            require(cold.prompt_tokens == expected && warm.prompt_tokens == expected,
                    "The prompt count must be the full prompt length, cold or reused");
        };
        check_prompt_count(primes, a.size());
        check_prompt_count(moon, b.size());

        require(generate(a) == gold_a, "Warming the timing prompt changed generated tokens");
        trace->reset();
        const auto timing            = first->run_model_for_ttnt(a);
        const auto prefill_positions = trace->get_positions();
        require(!prefill_positions.empty() && prefill_positions.front() == 0,
                "Timing reused a preceding text request instead of starting cold");
        require(timing.prompt_tokens == a.size(), "Timing reported the wrong prompt length");
        require(timing.generated_tokens > 1, "Nested prefill leaked its output limit into decode");
        require(generate(a) == gold_a, "Performance request left stale prompt state");
        if (!draft)
        {
            const std::set<uint32_t> no_stops;
            TokenGenerationOptions limits { .max_new_tokens = 4, .stop_token_ids = no_stops };
            const auto four_tokens = first->run_model(a, limits);
            require(four_tokens.size() == 4, "Ordinary generation ignored the token budget");
            for (uint16_t budget : { 0, 1, 4, 40 })
            {
                const auto metrics =
                    first->run_model_for_ttnt(a, { .max_new_tokens = budget, .stop_token_ids = no_stops });
                require(metrics.generated_tokens == budget && metrics.token_durations.size() == budget,
                        "Ordinary timing must report exactly one sample per emitted token");
            }
            limits.stop_token_ids = std::set { four_tokens.front() };
            const auto stopped    = first->run_model_for_ttnt(
                a, { .max_new_tokens = limits.max_new_tokens, .stop_token_ids = limits.stop_token_ids });
            require(stopped.generated_tokens == 1 && stopped.token_durations.size() == 1,
                    "An immediate stop token must have exactly one timing sample");
            const auto late_raw_stop =
                std::find_if(gold_a.begin() + 1, gold_a.end(), [&](uint32_t token) { return token != gold_a.front(); });
            require(late_raw_stop != gold_a.end(), "Need a distinct late stop token for profiling");
            const auto profiled =
                first->run_model_for_ttnt(a, { .max_new_tokens = 64, .stop_token_ids = std::set { *late_raw_stop } });
            const size_t sampled = std::distance(gold_a.begin(), late_raw_stop) + 1;
            require(profiled.generated_tokens == sampled && profiled.token_durations.size() == sampled,
                    "Profiling omitted the later stop token's timing");
            const auto late_stop = std::find_if(reference.token_ids.begin() + 1, reference.token_ids.end(),
                                                [&](uint32_t token) { return token != reference.token_ids.front(); });
            require(late_stop != reference.token_ids.end(), "Need a distinct late stop token");
            const auto stopped_chat = first->generate(option_chat, { .max_new_tokens      = 32,
                                                                     .stop_token_ids      = std::set { *late_stop },
                                                                     .performance_summary = false,
                                                                     .preserve_structural_tokens = false });
            require(stopped_chat.finish == FinishReason::Stop
                        && stopped_chat.token_ids == std::vector<uint32_t>(reference.token_ids.begin(), late_stop)
                        && stopped_chat.performance.token_durations.size() == stopped_chat.performance.generated_tokens
                        && stopped_chat.performance.generated_tokens == stopped_chat.token_ids.size(),
                    "A later stop token left an extra timing sample");
        }
        if (cfg.pipeline_cfg.return_logits && !draft)
        {
            const auto suffix = std::span<const uint32_t>(b).last(2);
            first->clear_caches();
            first->run_model_for_loglikelihood(b, b.size() - 2, suffix);
            require(first->get_cache_count() == 0, "Grouped scoring retained the unnamed context");
            require(generate(a) == gold_a, "Scoring left stale generation history");
        }
        std::cout << json { { "case", "metrics_scoring_recovery" }, { "runtime_ok", true } }.dump() << '\n';

        auto independent_chat = first->create_chat();
        independent_chat.set_system_prompt("Only this conversation has a custom system prompt.");
        require(first->create_chat().get_messages().empty(), "Chat mutated shared system-prompt defaults");

        // Another wrapper leases the same programs/resources. Releasing the first must not unload it.
        auto survivor = std::make_unique<VisionLanguageModel>(root, ModelOptions { .system_prompt = std::string {} });
        if (draft) { survivor->set_draft_vlm(draft.get()); }
        auto concurrent_a = std::async(std::launch::async, [&] { return generate(a); });
        auto concurrent_b =
            std::async(std::launch::async, [&] { return survivor->run_model(b, { .max_new_tokens = 64 }); });
        const auto result_a = concurrent_a.get();
        const auto result_b = concurrent_b.get();
        require(result_a == gold_a, "Concurrent first workspace differs from its fresh reference");
        require(result_b == gold_b, "Concurrent second workspace differs from its fresh reference");
        std::cout << json { { "case", "concurrent_workspaces" }, { "runtime_ok", true } }.dump() << '\n';
        if (draft)
        {
            require(survivor->run_model(a, { .max_new_tokens = 64 }) == gold_a,
                    "Shared draft workspace changed the new target's output");
            require(generate(a) == gold_a, "Another target corrupted this target's paired draft context");
        }
        if (draft && (cfg.lm_cfg.is_dflash() || cfg.lm_cfg.is_gemma4_mtp_target()))
        {
            const GenerationOptions acceptance_options { .max_new_tokens             = 64,
                                                         .stop_token_ids             = std::set<uint32_t> {},
                                                         .callbacks                  = { .text =
                                                                                             [](const std::string&, bool, bool) {
                                                                            } },
                                                         .performance_summary        = false,
                                                         .preserve_structural_tokens = false };
            first->clear_caches();
            const auto cold = first->generate(primes, acceptance_options);
            require(cold.token_ids.size() == 64 && cold.performance.cached_prompt_tokens == 0
                        && cold.performance.accepted_draft_tokens.value_or(0) > 0,
                    "The cold reference did not exercise draft acceptance");
            std::cout << json {
                { "case", "draft_acceptance" },
                { "accepted", *cold.performance.accepted_draft_tokens },
                { "generated", cold.token_ids.size() }
            }.dump() << '\n';

            const auto warm = first->generate(primes, acceptance_options);
            require(warm.performance.cached_prompt_tokens > 0 && warm.token_ids == cold.token_ids
                        && warm.performance.accepted_draft_tokens == cold.performance.accepted_draft_tokens,
                    "Reusing the prompt changed output or draft acceptance");
            survivor->generate(moon, acceptance_options);
            const auto after_handoff = first->generate(primes, acceptance_options);
            require(after_handoff.performance.cached_prompt_tokens == 0 && after_handoff.token_ids == cold.token_ids
                        && after_handoff.performance.accepted_draft_tokens == cold.performance.accepted_draft_tokens,
                    "Handing off the draft changed output or draft acceptance");
        }
        s_active_model     = nullptr;
        auto detached_chat = first->create_chat();
        if (draft)
        {
            s_active_model = survivor.get();
            GenerationOptions teardown_options { .max_new_tokens = 16 };
            teardown_options.callbacks.info = [&](const std::string& key, double) {
                if (key == "END" || key == "FULL") { first.reset(); }
            };
            auto teardown_chat = survivor->create_chat();
            teardown_chat.add_query("Name one planet.");
            require(survivor->generate(teardown_chat, teardown_options).finish != FinishReason::Cancelled,
                    "Callback teardown of another target sharing this draft failed");
            require(!first, "The callback did not release the other target");
        }
        else
        {
            GenerationOptions callback_options { .max_new_tokens = 16 };
            callback_options.callbacks.info = [&](const std::string& key, double) {
                if (key == "END" || key == "FULL")
                {
                    require(survivor->run_model(a, { .max_new_tokens = 64 }) == gold_a,
                            "Cross-model callback generation differs from the reference");
                }
            };
            require(first->generate(option_chat, callback_options).finish != FinishReason::Cancelled,
                    "Cross-model callback generation blocked completion");
            first.reset();
        }
        if (draft)
        {
            draft.reset();
            require(!draft_files.expired(), "Surviving target released its draft runtime assets");
        }
        // The target retains language execution after the draft facade is released.
        s_active_model = survivor.get();
        detached_chat.add_query("Name a planet.");
        require(detached_chat.get_last_query() == "Name a planet.", "Chat retained a released helper");
        detached_chat.update_last_query("Name one planet only.");
        require(survivor->generate(detached_chat, { .max_new_tokens = 16 }).finish != FinishReason::Cancelled,
                "Detached chat cannot use the surviving model");
        require(survivor->run_model(a, { .max_new_tokens = 64 }) == gold_a,
                "Releasing one wrapper unloaded or corrupted the surviving wrapper");
        s_active_model = nullptr;
        survivor.reset();
        require(draft_files.expired(), "Draft runtime assets leaked after the last target was released");
        std::cout << json { { "case", "shared_program_lifetime" }, { "runtime_ok", true } }.dump() << '\n';
        connection.close();
    }
    catch (const std::exception& e)
    {
        std::cerr << "Request generation test failed: " << e.what() << '\n';
        return 1;
    }
    std::cout << "Request generation test passed\n";
    return 0;
}
