#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "LanguageModelTestAccess.hpp"
#include "Setup.hpp"
#include "VisionLanguageModel.hpp"
#include "vlm/VlmHelper.hpp"

namespace
{

    using namespace simaai::llima;

    void Require(bool condition, const std::string& message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }

    struct Result
    {
        std::optional<std::vector<uint32_t>> Tokens;
        GenerationPerformanceResult          Performance;
        std::vector<size_t>                  PrefillPositions;
    };

} // namespace

// Deliberately manual until a compiled MTP pair is available in the CI fixture
// manifest. Both arguments are individual deployed target/draft directories.
int main(int argc, char** argv)
{
    using namespace simaai::llima;
    bool connected = false;
    try
    {
        Require(argc == 3, "Usage: sima_lmm_gemma4_mtp_cache_test TARGET_DIR DRAFT_DIR");
        const std::filesystem::path target_dir(argv[1]);
        const auto                  cfg = nlohmann::json::parse(
                             std::ifstream(target_dir / "devkit/vlm_config.json"))
                             .get<VlmConfig>();
        Require(cfg.lm_cfg.IsGemma4MtpTarget(), "Expected a Gemma4 MTP target");
        const size_t group   = cfg.pipeline_cfg.input_token_group_size;
        const auto&  offsets = cfg.pipeline_cfg.input_token_group_offsets;
        Require(group > 17 && offsets.has_value(), "Test requires grouped prefill");
        for (size_t offset : { size_t { 0 }, group, 2 * group })
        {
            Require(std::find(offsets->begin(), offsets->end(), offset) != offsets->end(),
                    "Test requires the first three prefill group offsets");
        }
        Require(3 * group + 64 < cfg.pipeline_cfg.max_num_tokens,
                "Test prompts exceed the model's context capacity");
        const auto tokenizer = Tokenizer::FromHfJson(target_dir / "devkit/tokenizer.json");
        const auto seed      = tokenizer->Encode("The capital of Germany is Berlin. ", true);
        const auto other     = tokenizer->Encode("Different", false);
        Require(!seed.empty() && !other.empty(), "Tokenizer produced no test tokens");
        const uint32_t replacement = other.front();

        // Gemma byte-fallback encodes the ideographic space as three token
        // IDs. A draft/target boundary inside it must not flush an incomplete
        // UTF-8 prefix as replacement characters.
        const std::string ideographic_space = "\xE3\x80\x80";
        const auto        byte_tokens       = tokenizer->Encode(ideographic_space, false);
        Require(byte_tokens.size() > 1, "Test requires a split UTF-8 token sequence");
        std::string streamed_space;
        {
            TextStreamer utf8_streamer(tokenizer.get());
            utf8_streamer.SetTextCallback(
                [&](const std::string& text, bool, bool) { streamed_space += text; });
            for (size_t i = 0; i < byte_tokens.size(); ++i)
            {
                utf8_streamer.Put(byte_tokens[i], i == 0);
            }
            utf8_streamer.End();
        }
        Require(streamed_space == ideographic_space,
                "Draft provenance boundary corrupted a split UTF-8 character");

        Connect({}, "/tmp/llima-gemma4-mtp-cache.log", spdlog::level::info);
        connected  = true;
        auto trace = GenerationTrace::Install();

        std::vector<uint32_t> public_prompt, public_reference;
        {
            TextStreamer streamer(tokenizer.get());
            streamer.Disable();
            LanguageModel target(target_dir, {}, std::nullopt, std::nullopt, streamer);
            LanguageModel draft(argv[2], {}, std::nullopt, std::nullopt, streamer);

            auto run = [&](const std::vector<uint32_t>& prompt,
                           uint16_t                     generated = 16,
                           bool                         cancel    = false) {
                GenerationPerformanceResult performance;
                trace->Reset();
                std::stop_source stop;
                if (cancel)
                {
                    trace->CancelAt("Processing token no. ", stop);
                }
                auto tokens = target.RunModel(
                    prompt,
                    { .MaxTotalTokens = static_cast<uint16_t>(prompt.size() + generated),
                      .Stop           = stop.get_token(),
                      .Performance    = &performance },
                    &draft);
                Require(!cancel || stop.stop_requested(), "Test never reached the first prefill dispatch");
                if (!cancel)
                {
                    Require(
                        tokens.has_value() && !tokens->empty()
                            && tokens->size() <= generated,
                        "MTP produced no tokens or exceeded the requested count");
                    Require(!performance.TokenDurations.empty(), "Missing TTFT metric");
                    std::cout << "prompt=" << prompt.size()
                              << " cached=" << performance.CachedPromptTokens
                              << " prefill_calls=" << trace->GetPositions().size()
                              << " ttft=" << performance.TokenDurations.front() << '\n';
                }
                return Result { std::move(tokens), std::move(performance), trace->GetPositions() };
            };
            auto reset_cache = [&] {
                LanguageModelTestAccess::ResetCache(target);
                LanguageModelTestAccess::ResetCache(draft);
            };
            auto cold_reference = [&](const std::vector<uint32_t>& prompt) {
                reset_cache();
                auto result = run(prompt);
                Require(result.Performance.CachedPromptTokens == 0,
                        "Reference must start from a cold cache");
                return result;
            };
            auto make_prompt = [&](size_t size) {
                std::vector<uint32_t> prompt(size);
                for (size_t i = 0; i < size; ++i)
                {
                    prompt[i] = seed[i % seed.size()];
                }
                return prompt;
            };

            // Verify group boundaries, including exact matches with no decode
            // round (one output token), where a saved next token can be stale.
            for (size_t length : { size_t { 1 }, group - 1, group, group + 1, 2 * group + 1 })
            {
                reset_cache();
                const auto prompt = make_prompt(length);
                const auto cold   = run(prompt, 1);
                const auto warm   = run(prompt, 1);
                Require(cold.Tokens == warm.Tokens, "Repeated prompt changed its next token");
                Require(cold.Performance.CachedPromptTokens == 0,
                        "Initial prompt should use a cold cache");
                Require(warm.Performance.CachedPromptTokens == (length - 1) / group * group,
                        "Repeated prompt must report skipped prefill rows");
                Require(warm.PrefillPositions == std::vector<size_t> { (length - 1) / group * group },
                        "Full match must run only the final prefill group");
            }

            reset_cache();
            const auto prompt_a = make_prompt(2 * group + 1);
            const auto a1       = run(prompt_a);

            // Include all returned tokens, including the final unprocessed
            // bonus. Reuse must stop at the committed KV length, even if the
            // physical buffer still contains extra verification rows.
            auto continuation = prompt_a;
            continuation.insert(continuation.end(), a1.Tokens->begin(), a1.Tokens->end());
            const auto committed         = LanguageModelTestAccess::GetKvCacheLen(target);
            const auto continuation_warm = run(continuation);
            const auto continuation_cold = cold_reference(continuation);
            Require(continuation_warm.Tokens == continuation_cold.Tokens,
                    "Continuation differs between warm and cold prefill");
            Require(continuation_warm.Performance.CachedPromptTokens == committed / group * group,
                    "Continuation reused uncommitted speculative KV");

            auto         partial  = prompt_a;
            const size_t mismatch = group + 17;
            Require(partial[mismatch] != replacement, "Test needs a distinct suffix token");
            partial[mismatch] = replacement;
            reset_cache();
            run(prompt_a);
            const auto partial_warm = run(partial);
            const auto partial_cold = cold_reference(partial);
            Require(partial_warm.Tokens == partial_cold.Tokens,
                    "Partial-prefix reuse changed generated tokens");
            Require(partial_warm.Performance.CachedPromptTokens == group,
                    "Partial-prefix match has the wrong length");
            Require(partial_warm.PrefillPositions == std::vector<size_t> { group, 2 * group },
                    "Partial-prefix reuse did not skip the first prefill group");

            // A logical KV truncation must win over a longer token history.
            LanguageModelTestAccess::TruncateKv(target, static_cast<uint16_t>(group));
            const auto truncated = run(partial);
            Require(truncated.Performance.CachedPromptTokens == group && truncated.Tokens == partial_cold.Tokens,
                    "Reuse exceeded the valid KV length after truncation");

            // Stop synchronously at the first prefill dispatch, then verify the
            // single cache is invalidated and can recover cleanly.
            const auto reference = cold_reference(prompt_a);
            public_prompt        = prompt_a;
            public_reference     = *reference.Tokens;
            reset_cache();
            const auto interrupted = run(prompt_a, 16, true);
            Require(!interrupted.Tokens.has_value(), "Prefill ignored cancellation");
            Require(LanguageModelTestAccess::GetKvCacheLen(target) == 0, "Interrupted target KV remains valid");
            const auto recovered = run(prompt_a);
            Require(recovered.Performance.CachedPromptTokens == 0,
                    "Recovery must recompute from an empty cache");
            Require(recovered.Tokens == reference.Tokens, "Recovery changed generated tokens");

            // Exercise reuse across sliding-window and long-context mask
            // buckets, rather than testing only short system prompts.
            reset_cache();
            const size_t long_group = std::min<size_t>(4096, cfg.pipeline_cfg.max_num_tokens / 2)
                                      / group * group;
            Require(std::find(offsets->begin(), offsets->end(), long_group) != offsets->end(),
                    "Long-prefix test requires its final prefill group offset");
            auto       long_prompt = make_prompt(long_group + 1);
            const auto long_cold   = run(long_prompt);
            const auto long_warm   = run(long_prompt);
            Require(long_warm.Tokens == long_cold.Tokens,
                    "Long-prefix reuse changed generated tokens");
            Require(long_warm.Performance.CachedPromptTokens == long_group
                        && long_warm.PrefillPositions == std::vector<size_t> { long_group },
                    "Long-prefix reuse did not skip all earlier prefill groups");
        }
        {
            VlmHelper                   helper(cfg, target_dir / "devkit", std::nullopt, std::nullopt);
            const auto                  default_stop_tokens = helper.GetStopTokenIds();
            const auto                  default_stop        = std::find_if(public_reference.begin(), public_reference.end(), [&](uint32_t token) { return default_stop_tokens.contains(token); });
            const std::vector<uint32_t> default_reference(public_reference.begin(),
                                                          default_stop == public_reference.end() ? default_stop : default_stop + 1);
            VisionLanguageModel         target(target_dir, { .MaxCacheSlots = 2 }), draft(argv[2]);
            target.SetDraftVlm(&draft);
            const TokenGenerationOptions options { .MaxNewTokens = 16 };
            Require(target.RunModel(public_prompt, { .MaxNewTokens = 16, .StopTokenIds = std::set<uint32_t> {} })
                        == public_reference,
                    "Public token-ID generation differs from direct MTP generation");
            Require(target.RunModel(public_prompt,
                                    { .MaxNewTokens = 1, .StopTokenIds = std::set<uint32_t> {} })
                        == std::vector<uint32_t> { public_reference.front() },
                    "Public token-ID generation ignored the token limit");

            Require(public_reference.size() > 1, "Stop-token test needs multiple output tokens");
            const uint32_t              stop_token = public_reference[1];
            const auto                  stop       = std::find(public_reference.begin(), public_reference.end(), stop_token);
            const std::vector<uint32_t> stopped_reference(public_reference.begin(), stop + 1);
            Require(target.RunModel(public_prompt, { .MaxNewTokens = 16, .StopTokenIds = std::set { stop_token } })
                        == stopped_reference,
                    "Public MTP generation ignored the stop-token override");
            Require(target.RunModel(public_prompt, options) == default_reference,
                    "Public MTP generation did not restore its default stop tokens");
            const auto performance = target.RunModelForTtnt(public_prompt, { .MaxNewTokens = options.MaxNewTokens });
            Require(performance.GeneratedTokens == default_reference.size()
                        && performance.AcceptedDraftTokens.has_value(),
                    "Public timing request did not dispatch through MTP");

            bool rejected_empty = false;
            try
            {
                target.RunModel(std::span<const uint32_t> {},
                                { .MaxNewTokens = 16, .StopTokenIds = std::set { stop_token } });
            }
            catch (const std::runtime_error& error)
            {
                rejected_empty = std::string(error.what())
                                 == "Gemma4 MTP generation requires at least one input token";
            }
            Require(rejected_empty, "Public MTP generation did not reject an empty prompt");
            Require(target.RunModel(public_prompt, options) == default_reference,
                    "Failed token-ID request did not restore its stop tokens");

            std::atomic<bool> stream_ended = false;
            GenerationOptions stream_options { .MaxNewTokens = 1 };
            stream_options.Callbacks.Text = [&](const std::string&, bool end, bool) {
                if (end)
                {
                    stream_ended.store(true);
                }
            };
            auto chat = target.CreateChat();
            chat.AddQuery("What is the capital of Germany?");
            Require(!target.Generate(chat, stream_options).TokenIds.empty(), "Chat failed after token-ID requests");
            Require(stream_ended.load(), "Token-ID request did not re-enable chat streaming");
            std::cout << "Gemma4 MTP public dispatch tests passed\n";
        }
        Disconnect();
        connected = false;
        std::cout << "Gemma4 MTP prefix-cache tests passed\n";
    }
    catch (const std::exception& error)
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
        std::cerr << "Gemma4 MTP prefix-cache test failed: " << error.what() << '\n';
        return 1;
    }
}
