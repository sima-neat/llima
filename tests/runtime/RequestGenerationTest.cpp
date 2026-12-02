#include "LanguageModelTestAccess.hpp"
#include "RuntimeTestUtils.hpp"
#include "Setup.hpp"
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
    VisionLanguageModel* s_ActiveModel = nullptr;
    void                 Interrupt(int)
    {
        if (s_ActiveModel)
        {
            s_ActiveModel->StopModel();
        }
    }
    void Require(bool value, const char* message)
    {
        if (!value)
        {
            throw std::runtime_error(message);
        }
    }
    template <class T_Function>
    void ExpectRejected(T_Function&& action, const char* message)
    {
        try
        {
            action();
        }
        catch (const std::exception&)
        {
            return;
        }
        throw std::runtime_error(message);
    }

    template <class T_Operation>
    void RequireCancelled(T_Operation&& operation, const char* message)
    {
        try
        {
            operation();
        }
        catch (const RequestCancelledError&)
        {
            return;
        }
        throw std::runtime_error(message);
    }

    void CheckDirectPair(const std::filesystem::path& target_root, const std::filesystem::path& draft_root)
    {
        const auto   cfg   = json::parse(std::ifstream(target_root / "devkit/vlm_config.json")).get<VlmConfig>();
        auto         trace = GenerationTrace::Install();
        VlmHelper    helper(cfg, target_root / "devkit", std::string(""), std::nullopt);
        TextStreamer target_stream(helper.GetTokenizer()), draft_stream(helper.GetTokenizer());
        target_stream.Disable();
        draft_stream.Disable();
        LanguageModel target(target_root, helper.GetStopTokenIds(), helper.GetImageTokenId(), helper.GetPadTokenId(), target_stream);
        auto          make_draft = [&] {
            return std::make_unique<LanguageModel>(draft_root, helper.GetStopTokenIds(), std::nullopt, helper.GetPadTokenId(), draft_stream);
        };
        auto draft   = make_draft();
        auto prepare = [&](const std::string& query) {
            Chat chat(helper);
            chat.ClearSystemPrompt();
            chat.SetEnableThinking(false);
            chat.AddQuery(query);
            return helper.Preprocess(chat).InputTokenIds;
        };
        const auto a         = prepare("List the first eight prime numbers, one per line.");
        const auto b         = prepare("Write a short paragraph about the moon.");
        const auto limit_for = [&](const auto& prompt) {
            return static_cast<uint16_t>(prompt.size() + cfg.lm_cfg.GetSingleNumTokens() + 12);
        };
        auto generate = [&](const std::vector<uint32_t>& prompt) {
            GenerationPerformanceResult performance;
            auto                        result = target.RunModel(prompt, { .MaxTotalTokens = limit_for(prompt), .Performance = &performance }, draft.get());
            Require(result && !result->empty(), "Direct speculative generation did not return tokens");
            Require(performance.AcceptedDraftTokens.has_value(), "Direct generation did not run speculative decoding");
            return std::pair { std::move(*result), *performance.AcceptedDraftTokens };
        };

        const auto gold_a = generate(a);
        if (cfg.lm_cfg.speculative_decoding_cfg->IsEagle3())
        {
            Require(generate(a) == gold_a, "Exact EAGLE3 prompt reuse changed output or draft acceptance");
        }
        const auto gold_b = generate(b);
        Require(generate(a) == gold_a && generate(b) == gold_b,
                "Direct speculative output or draft acceptance changed after prompt reuse");
        const std::vector<uint32_t> invalid { cfg.lm_cfg.token_cfg.vocab_size };
        ExpectRejected([&] { generate(invalid); }, "Direct speculative request accepted an invalid token");
        Require(LanguageModelTestAccess::GetKvCacheLen(*draft) == 0 && LanguageModelTestAccess::GetKvCacheLen(target) == 0,
                "A failed direct request retained target or draft cache state");
        Require(generate(b) == gold_b, "Direct speculative error recovery changed output or draft acceptance");
        std::stop_source stop_at_first_token;
        trace->CancelAt("Time to the first token: ", stop_at_first_token);
        const auto interrupted = target.RunModel(a, { .MaxTotalTokens = limit_for(a), .Stop = stop_at_first_token.get_token() }, draft.get());
        Require(stop_at_first_token.stop_requested(), "The direct speculative request never reached its first token");
        Require(!interrupted, "Direct speculative generation returned tokens after cancellation");
        Require(LanguageModelTestAccess::GetKvCacheLen(*draft) == 0, "Cancellation retained the draft cache");
        Require(LanguageModelTestAccess::GetKvCacheLen(target) == 0, "Cancellation retained the target cache");
        Require(generate(b) == gold_b, "Cancellation changed direct speculative output or draft acceptance");
        Require(LanguageModelTestAccess::GetKvCacheLen(target) > 0, "Recovery did not populate the target cache");
        const auto previous_length       = LanguageModelTestAccess::GetKvCacheLen(target);
        const auto previous_draft_length = LanguageModelTestAccess::GetKvCacheLen(*draft);
        ExpectRejected([&] { target.RunModel(a, { .MaxTotalTokens = limit_for(a) }, &target); },
                       "Direct speculative generation accepted the target as its own draft");
        Require(LanguageModelTestAccess::GetKvCacheLen(target) == previous_length && LanguageModelTestAccess::GetKvCacheLen(*draft) == previous_draft_length,
                "Rejecting an incompatible draft changed a model cache");
        auto replacement = make_draft();
        target.AttachDraft(*replacement);
        Require(LanguageModelTestAccess::GetKvCacheLen(target) == 0,
                "Replacing a draft runner over the same package retained the old pair's cache");
        draft = std::move(replacement);
        Require(generate(a) == gold_a, "Replacing the draft runner changed output or draft acceptance");
        std::cout << "Direct speculative pairing passed\n";
    }

    static_assert(std::is_aggregate_v<GenerationOptions>);
    static_assert(std::is_aggregate_v<TokenRunOptions>);

} // namespace

int main(int argc, char** argv)
{
    bool connected = false;
    try
    {
        if (argc == 4 && std::string_view(argv[1]) == "--direct-pair")
        {
            Connect({}, "/tmp/llima-direct-pair.log", spdlog::level::warn);
            connected = true;
            CheckDirectPair(argv[2], argv[3]);
            Disconnect();
            return 0;
        }
        const auto root = argc > 1 ? std::filesystem::path(argv[1]) : test::ResolveModelDir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName, "generation text", "devkit/vlm_config.json");
        const auto cfg  = json::parse(std::ifstream(root / "devkit/vlm_config.json")).get<VlmConfig>();
        Connect({}, "/tmp/llima-request-generation.log", spdlog::level::warn);
        connected  = true;
        auto trace = GenerationTrace::Install(cfg.lm_cfg.IsDflash() ? spdlog::level::debug : spdlog::level::info);
        std::signal(SIGINT, Interrupt);
        auto first    = std::make_unique<VisionLanguageModel>(root, ModelOptions { .SystemPrompt = std::string {}, .MaxCacheSlots = cfg.lm_cfg.IsDflash() ? 2u : 1u });
        s_ActiveModel = first.get();
        std::unique_ptr<VisionLanguageModel> draft;
        std::weak_ptr<FileProvider>          draft_files;
        if (argc > 2 && std::string_view(argv[2]) != "-")
        {
            const std::filesystem::path draft_root(argv[2]);
            auto                        files = std::make_shared<DiskFileProvider>(draft_root);
            draft_files                       = files;
            draft                             = std::make_unique<VisionLanguageModel>(
                draft_root,
                ModelOptions { .Files = std::move(files) });
            first->SetDraftVlm(draft.get());
        }
        VlmHelper   helper(cfg, root / "devkit", std::string(""), std::nullopt);
        std::string prefix;
        for (int i = 0; i < 24; ++i)
        {
            prefix += "Reference note: keep each answer clear and accurate. ";
        }
        auto make_prompt = [&](const std::string& query) {
            Chat chat(helper);
            chat.ClearSystemPrompt();
            chat.SetEnableThinking(false);
            chat.AddQuery(prefix + query);
            return chat;
        };
        const auto primes   = make_prompt("List the first eight prime numbers, one per line.");
        const auto moon     = make_prompt("Write a short paragraph about the moon.");
        const auto a        = helper.Preprocess(primes).InputTokenIds;
        const auto b        = helper.Preprocess(moon).InputTokenIds;
        auto       generate = [&](const std::vector<uint32_t>& input) {
            return first->RunModel(input, { .MaxNewTokens = 64 });
        };
        const auto gold_a = generate(a);
        const auto gold_b = generate(b);
        Require(!gold_a.empty() && !gold_b.empty(), "Fresh references are empty");
        Require(generate(a) == gold_a && generate(b) == gold_b, "Branched prompt reuse changed output");

        if (!cfg.lm_cfg.IsSpecDecode())
        {
            TextStreamer stream(helper.GetTokenizer());
            stream.Disable();
            LanguageModel direct(root, helper.GetStopTokenIds(), helper.GetImageTokenId(), helper.GetPadTokenId(), stream);
            const auto    output = direct.RunModel(a,
                                                   { .MaxTotalTokens = static_cast<uint16_t>(a.size() + 64) });
            Require(output && *output == gold_a, "Automatic token staging changed ordinary output");
            const auto       cached = LanguageModelTestAccess::GetKvCacheLen(direct);
            std::stop_source stopped;
            stopped.request_stop();
            Require(!direct.RunModel(b, { .Stop = stopped.get_token() }) && LanguageModelTestAccess::GetKvCacheLen(direct) == cached,
                    "A pre-cancelled token request changed the cache");
        }
        const auto workspace = first->GetWorkspaceMemoryBytes();

        std::atomic<bool> busy_rejected = false;
        GenerationOptions cancel_options { .MaxNewTokens = 512 };
        cancel_options.Callbacks.Info = [&](const std::string& key, double) {
            if (key != "ttft")
            {
                return;
            }
            const auto busy = [](auto&& action) {
                try
                {
                    action();
                }
                catch (const std::logic_error&)
                {
                    return true;
                }
                return false;
            };
            busy_rejected = busy([&] { first->UnsetReloc(); })
                            && busy([&] { first->SetReloc("unused"); })
                            && first->GetWorkspaceMemoryBytes() == workspace;
            first->StopModel();
        };
        auto cancel_chat = first->CreateChat();
        cancel_chat.ClearSystemPrompt();
        cancel_chat.SetEnableThinking(false);
        cancel_chat.AddQuery("Write a long detailed story about a journey through space.");
        const auto cancelled = first->Generate(cancel_chat, cancel_options);
        Require(busy_rejected, "A busy workspace operation was not rejected from the callback");
        Require(cancelled.Finish == FinishReason::Cancelled, "Cancelled request returned a completed response");
        Require(generate(a) == gold_a, "Cancellation recovery differs from fresh reference");
        const std::vector<uint32_t> invalid { cfg.lm_cfg.token_cfg.vocab_size };
        ExpectRejected([&] { first->RunModel(invalid, { .MaxNewTokens = 64 }); }, "Out-of-vocabulary token was accepted");
        Require(generate(b) == gold_b, "Exception recovery differs from fresh reference");
        std::cout << json { { "case", "cancel_exception_recovery" }, { "runtime_ok", true } }.dump() << '\n';

        if (draft && cfg.lm_cfg.IsDflash())
        {
            first->ClearCaches();
            const GenerationOptions surviving_options {
                .MaxNewTokens       = 64,
                .StopTokenIds       = std::set<uint32_t> {},
                .PerformanceSummary = false,
                .CacheId            = "verify-survivor"
            };
            const auto reference = first->Generate(primes, surviving_options);
            Require(reference.Performance.AcceptedDraftTokens.value_or(0) > 0,
                    "DFlash reference must exercise draft acceptance");
            GenerationOptions block_options { .MaxNewTokens = 128, .StopTokenIds = std::set<uint32_t> {} };
            block_options.CacheId = "verify-cancelled";
            std::stop_source stop_at_verification;
            trace->CancelAt("DFlash target verification completed", stop_at_verification);
            block_options.Stop           = stop_at_verification.get_token();
            bool streamed_first_token    = false;
            bool streamed_verified_token = false;
            bool signalled_full          = false;
            block_options.Callbacks.Info = [&](const std::string& key, double) {
                if (key == "ttft")
                {
                    streamed_first_token = true;
                }
                if (key == "tps")
                {
                    streamed_verified_token = true;
                }
                if (key == "FULL")
                {
                    signalled_full = true;
                }
            };
            const auto interrupted = first->Generate(cancel_chat, block_options);
            Require(stop_at_verification.stop_requested(), "DFlash never completed target verification");
            Require(interrupted.Finish == FinishReason::Cancelled && streamed_first_token && !streamed_verified_token && !signalled_full,
                    "DFlash published verification output or completed after cancellation");
            Require(first->GetCacheCount() == 1, "Cancelled DFlash request retained a new slot");
            const auto resumed = first->Generate(primes, surviving_options);
            Require(resumed.Performance.CachedPromptTokens > 0 && resumed.TokenIds == reference.TokenIds && resumed.Performance.AcceptedDraftTokens == reference.Performance.AcceptedDraftTokens,
                    "DFlash verification cancellation changed the other slot");
            Require(first->RemoveCache("verify-survivor"), "DFlash survivor slot was lost");
            Require(generate(a) == gold_a, "DFlash block cancellation left stale state");
        }

        std::atomic<unsigned> request_chunks      = 0;
        std::atomic<unsigned> request_events      = 0;
        std::atomic<unsigned> request_completions = 0;
        GenerationOptions     options { .MaxNewTokens = 16 };
        options.Callbacks.Text = [&](const std::string&, bool end, bool) {
            ++request_chunks;
            if (end)
            {
                ++request_completions;
            }
        };
        options.Callbacks.Info = [&](const std::string&, double) {
            ++request_events;
        };
        auto option_chat = first->CreateChat();
        option_chat.AddQuery("Name three planets.");
        Require(first->Generate(option_chat, options).Finish != FinishReason::Cancelled, "Request options failed");
        Require(request_chunks > 0 && request_events > 0 && request_completions == 1,
                "Generation returned before its callbacks completed");
        const auto            chunks      = request_chunks.load();
        const auto            events      = request_events.load();
        std::atomic<unsigned> next_chunks = 0;
        first->Generate(option_chat, { .MaxNewTokens = 16, .Callbacks = { .Text = [&](const std::string&, bool, bool) {
                                                               ++next_chunks;
                                                           } } });
        Require(next_chunks > 0 && request_chunks == chunks && request_events == events,
                "Request callbacks leaked into a later request");
        std::cout << json { { "case", "request_callback_isolation" }, { "runtime_ok", true } }.dump() << '\n';

        options.Callbacks.Info = [](const std::string& key, double) {
            if (key == "ttft")
            {
                throw std::runtime_error("Intentional request callback failure");
            }
        };
        ExpectRejected([&] { first->Generate(option_chat, options); }, "Callback exception was swallowed");
        Require(generate(a) == gold_a, "Callback exception left the next request corrupted");

        unsigned completions   = 0;
        options.Callbacks.Info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL")
            {
                ++completions;
                first->StopModel();
            }
        };
        Require(first->Generate(option_chat, options).Finish == FinishReason::Cancelled,
                "Cancellation from the terminal callback arrived after result assembly");
        Require(completions == 1, "Streaming completion was delivered more than once");

        std::stop_source       raw_stop;
        TokenGenerationOptions raw_options { .MaxNewTokens = 16, .Stop = raw_stop.get_token() };
        raw_options.Callbacks.Info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL")
            {
                raw_stop.request_stop();
            }
        };
        RequireCancelled([&] { first->RunModel(a, raw_options); },
                         "The raw-token callback could not cancel its request");

        std::stop_source retired;
        options.Stop                     = retired.get_token();
        options.MaxNewTokens             = 32;
        options.StopTokenIds             = std::set<uint32_t> {};
        options.PerformanceSummary       = false;
        options.PreserveStructuralTokens = false;
        options.Callbacks.Info.reset();
        const auto reference = first->Generate(option_chat, options);
        Require(reference.Finish == FinishReason::Length && !reference.TokenIds.empty(),
                "Expected the token budget to end the request");
        Require(reference.Text == helper.GetTokenizer()->Decode(reference.TokenIds, true)
                    && reference.Performance.GeneratedTokens == reference.TokenIds.size(),
                "ChatResult text or metrics disagree with its token IDs");

        std::stop_source current;
        options.Stop           = current.get_token();
        options.Callbacks.Info = [&](const std::string& key, double) {
            if (key == "ttft")
            {
                retired.request_stop();
            }
        };
        auto next = first->Generate(option_chat, options);
        Require(retired.stop_requested() && next.Finish == reference.Finish && next.TokenIds == reference.TokenIds,
                "Stopping a completed request interrupted the next request");

        options.Stop           = retired.get_token();
        options.Callbacks.Info = [](const std::string&, double) {
            throw std::runtime_error("Pre-cancel callback");
        };
        const auto skipped = first->Generate(option_chat, options);
        Require(skipped.Finish == FinishReason::Cancelled && skipped.TokenIds.empty()
                    && skipped.Text.empty() && skipped.Performance.GeneratedTokens == 0,
                "An already-cancelled request generated output");
        RequireCancelled([&] { first->RunModel(a, { .Stop = options.Stop }); },
                         "Pre-cancelled token generation succeeded");
        RequireCancelled([&] { first->RunModelForTtnt(a, { .Stop = options.Stop }); },
                         "Pre-cancelled timing request succeeded");
        RequireCancelled([&] { first->RunModelForLogits(a, options.Stop); },
                         "Pre-cancelled logits request succeeded");
        RequireCancelled([&] { first->RunModelForLoglikelihood(a, 0, a, { .Stop = options.Stop }); },
                         "Pre-cancelled log-likelihood request succeeded");
        options.Stop           = current.get_token();
        options.Callbacks.Info = [&](const std::string& key, double) {
            if (key == "END" || key == "FULL")
            {
                current.request_stop();
            }
        };
        next = first->Generate(option_chat, options);
        Require(next.Finish == FinishReason::Cancelled && next.TokenIds.empty() && next.Text.empty(),
                "A terminal callback cancelled too late to affect ChatResult");

        Require(generate(a) == gold_a, "Warming the timing prompt changed generated tokens");
        trace->Reset();
        const auto timing            = first->RunModelForTtnt(a);
        const auto prefill_positions = trace->GetPositions();
        Require(!prefill_positions.empty() && prefill_positions.front() == 0,
                "Timing reused a preceding text request instead of starting cold");
        Require(timing.GeneratedTokens > 1, "Nested prefill leaked its output limit into decode");
        Require(generate(a) == gold_a, "Performance request left stale prompt state");
        if (!draft)
        {
            const std::set<uint32_t> no_stops;
            TokenGenerationOptions   limits { .MaxNewTokens = 4, .StopTokenIds = no_stops };
            const auto               four_tokens = first->RunModel(a, limits);
            Require(four_tokens.size() == 4, "Ordinary generation ignored the token budget");
            for (uint16_t budget : { 0, 1, 4, 40 })
            {
                const auto metrics = first->RunModelForTtnt(a,
                                                            { .MaxNewTokens = budget, .StopTokenIds = no_stops });
                Require(metrics.GeneratedTokens == budget && metrics.TokenDurations.size() == budget,
                        "Ordinary timing must report exactly one sample per emitted token");
            }
            limits.StopTokenIds = std::set { four_tokens.front() };
            const auto stopped  = first->RunModelForTtnt(a,
                                                         { .MaxNewTokens = limits.MaxNewTokens, .StopTokenIds = limits.StopTokenIds });
            Require(stopped.GeneratedTokens == 1 && stopped.TokenDurations.size() == 1,
                    "An immediate stop token must have exactly one timing sample");
            const auto late_raw_stop = std::find_if(gold_a.begin() + 1, gold_a.end(), [&](uint32_t token) { return token != gold_a.front(); });
            Require(late_raw_stop != gold_a.end(), "Need a distinct late stop token for profiling");
            const auto   profiled = first->RunModelForTtnt(a,
                                                           { .MaxNewTokens = 64, .StopTokenIds = std::set { *late_raw_stop } });
            const size_t sampled  = std::distance(gold_a.begin(), late_raw_stop) + 1;
            Require(profiled.GeneratedTokens == sampled && profiled.TokenDurations.size() == sampled,
                    "Profiling omitted the later stop token's timing");
            const auto late_stop = std::find_if(
                reference.TokenIds.begin() + 1,
                reference.TokenIds.end(),
                [&](uint32_t token) { return token != reference.TokenIds.front(); });
            Require(late_stop != reference.TokenIds.end(), "Need a distinct late stop token");
            const auto stopped_chat = first->Generate(option_chat,
                                                      { .MaxNewTokens = 32, .StopTokenIds = std::set { *late_stop }, .PerformanceSummary = false, .PreserveStructuralTokens = false });
            Require(stopped_chat.Finish == FinishReason::Stop && stopped_chat.TokenIds == std::vector<uint32_t>(reference.TokenIds.begin(), late_stop) && stopped_chat.Performance.TokenDurations.size() == stopped_chat.Performance.GeneratedTokens && stopped_chat.Performance.GeneratedTokens == stopped_chat.TokenIds.size(),
                    "A later stop token left an extra timing sample");
        }
        if (cfg.pipeline_cfg.return_logits && !draft)
        {
            const auto suffix = std::span<const uint32_t>(b).last(2);
            first->ClearCaches();
            first->RunModelForLoglikelihood(b, b.size() - 2, suffix);
            Require(first->GetCacheCount() == 0, "Grouped scoring retained the unnamed context");
            Require(generate(a) == gold_a, "Scoring left stale generation history");
        }
        std::cout << json { { "case", "metrics_scoring_recovery" }, { "runtime_ok", true } }.dump() << '\n';

        auto independent_chat = first->CreateChat();
        independent_chat.SetSystemPrompt("Only this conversation has a custom system prompt.");
        Require(first->CreateChat().GetMessages().empty(), "Chat mutated shared system-prompt defaults");

        // Another wrapper leases the same programs/resources. Releasing the first must not unload it.
        auto survivor = std::make_unique<VisionLanguageModel>(root, ModelOptions { .SystemPrompt = std::string {} });
        if (draft)
        {
            survivor->SetDraftVlm(draft.get());
        }
        auto       concurrent_a = std::async(std::launch::async, [&] { return generate(a); });
        auto       concurrent_b = std::async(std::launch::async, [&] {
            return survivor->RunModel(b, { .MaxNewTokens = 64 });
        });
        const auto result_a     = concurrent_a.get();
        const auto result_b     = concurrent_b.get();
        Require(result_a == gold_a, "Concurrent first workspace differs from its fresh reference");
        Require(result_b == gold_b, "Concurrent second workspace differs from its fresh reference");
        std::cout << json { { "case", "concurrent_workspaces" }, { "runtime_ok", true } }.dump() << '\n';
        if (draft)
        {
            Require(survivor->RunModel(a, { .MaxNewTokens = 64 }) == gold_a,
                    "Shared draft workspace changed the new target's output");
            Require(generate(a) == gold_a,
                    "Another target corrupted this target's paired draft context");
        }
        if (draft && (cfg.lm_cfg.IsDflash() || cfg.lm_cfg.IsGemma4MtpTarget()))
        {
            const GenerationOptions acceptance_options {
                .MaxNewTokens             = 64,
                .StopTokenIds             = std::set<uint32_t> {},
                .Callbacks                = { .Text = [](const std::string&, bool, bool) {
                } },
                .PerformanceSummary       = false,
                .PreserveStructuralTokens = false
            };
            first->ClearCaches();
            const auto cold = first->Generate(primes, acceptance_options);
            Require(cold.TokenIds.size() == 64 && cold.Performance.CachedPromptTokens == 0 && cold.Performance.AcceptedDraftTokens.value_or(0) > 0,
                    "The cold reference did not exercise draft acceptance");
            std::cout << json { { "case", "draft_acceptance" },
                                { "accepted", *cold.Performance.AcceptedDraftTokens },
                                { "generated", cold.TokenIds.size() } }
                             .dump()
                      << '\n';

            const auto warm = first->Generate(primes, acceptance_options);
            Require(warm.Performance.CachedPromptTokens > 0 && warm.TokenIds == cold.TokenIds && warm.Performance.AcceptedDraftTokens == cold.Performance.AcceptedDraftTokens,
                    "Reusing the prompt changed output or draft acceptance");
            survivor->Generate(moon, acceptance_options);
            const auto after_handoff = first->Generate(primes, acceptance_options);
            Require(after_handoff.Performance.CachedPromptTokens == 0 && after_handoff.TokenIds == cold.TokenIds && after_handoff.Performance.AcceptedDraftTokens == cold.Performance.AcceptedDraftTokens,
                    "Handing off the draft changed output or draft acceptance");
        }
        s_ActiveModel      = nullptr;
        auto detached_chat = first->CreateChat();
        if (draft)
        {
            s_ActiveModel = survivor.get();
            GenerationOptions teardown_options { .MaxNewTokens = 16 };
            teardown_options.Callbacks.Info = [&](const std::string& key, double) {
                if (key == "END" || key == "FULL")
                {
                    first.reset();
                }
            };
            auto teardown_chat = survivor->CreateChat();
            teardown_chat.AddQuery("Name one planet.");
            Require(survivor->Generate(teardown_chat, teardown_options).Finish != FinishReason::Cancelled,
                    "Callback teardown of another target sharing this draft failed");
            Require(!first, "The callback did not release the other target");
        }
        else
        {
            GenerationOptions callback_options { .MaxNewTokens = 16 };
            callback_options.Callbacks.Info = [&](const std::string& key, double) {
                if (key == "END" || key == "FULL")
                {
                    Require(survivor->RunModel(a, { .MaxNewTokens = 64 }) == gold_a,
                            "Cross-model callback generation differs from the reference");
                }
            };
            Require(first->Generate(option_chat, callback_options).Finish != FinishReason::Cancelled,
                    "Cross-model callback generation blocked completion");
            first.reset();
        }
        if (draft)
        {
            draft.reset();
            Require(!draft_files.expired(), "Surviving target released its draft runtime assets");
        }
        // The target retains language execution after the draft facade is released.
        s_ActiveModel = survivor.get();
        detached_chat.AddQuery("Name a planet.");
        Require(detached_chat.GetLastQuery() == "Name a planet.", "Chat retained a released helper");
        detached_chat.UpdateLastQuery("Name one planet only.");
        Require(survivor->Generate(detached_chat, { .MaxNewTokens = 16 }).Finish != FinishReason::Cancelled,
                "Detached chat cannot use the surviving model");
        Require(survivor->RunModel(a, { .MaxNewTokens = 64 }) == gold_a,
                "Releasing one wrapper unloaded or corrupted the surviving wrapper");
        s_ActiveModel = nullptr;
        survivor.reset();
        Require(draft_files.expired(), "Draft runtime assets leaked after the last target was released");
        std::cout << json { { "case", "shared_program_lifetime" }, { "runtime_ok", true } }.dump() << '\n';
        Disconnect();
        connected = false;
    }
    catch (const std::exception& e)
    {
        if (connected)
        {
            try
            {
                Disconnect();
            }
            catch (...)
            {}
        }
        std::cerr << "Request generation test failed: " << e.what() << '\n';
        return 1;
    }
    std::cout << "Request generation test passed\n";
    return 0;
}
