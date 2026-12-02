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
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"
#include "vlm/VlmHelper.hpp"

namespace
{

    using namespace simaai::llima;

    using simaai::llima::test::require;

    struct Result
    {
        std::optional<std::vector<uint32_t>> tokens;
        GenerationPerformanceResult          performance;
        std::vector<size_t>                  prefill_positions;
    };

} // namespace

// Deliberately manual until a compiled MTP pair is available in the CI fixture
// manifest. Both arguments are individual deployed target/draft directories.
int main(int argc, char** argv)
{
    using namespace simaai::llima;
    try
    {
        require(argc == 3, "Usage: sima_lmm_gemma4_mtp_cache_test TARGET_DIR DRAFT_DIR");
        const std::filesystem::path target_dir(argv[1]);
        const auto                  cfg = nlohmann::json::parse(
                             std::ifstream(target_dir / "devkit/vlm_config.json"))
                             .get<VlmConfig>();
        require(cfg.lm_cfg.is_gemma4_mtp_target(), "Expected a Gemma4 MTP target");
        const size_t group   = cfg.pipeline_cfg.input_token_group_size;
        const auto&  offsets = cfg.pipeline_cfg.input_token_group_offsets;
        require(group > 17 && offsets.has_value(), "Test requires grouped prefill");
        for (size_t offset : { size_t { 0 }, group, 2 * group })
        {
            require(std::find(offsets->begin(), offsets->end(), offset) != offsets->end(),
                    "Test requires the first three prefill group offsets");
        }
        require(3 * group + 64 < cfg.pipeline_cfg.max_num_tokens,
                "Test prompts exceed the model's context capacity");
        const auto tokenizer = Tokenizer::from_hf_json(target_dir / "devkit/tokenizer.json");
        const auto seed      = tokenizer->encode("The capital of Germany is Berlin. ", true);
        const auto other     = tokenizer->encode("Different", false);
        require(!seed.empty() && !other.empty(), "Tokenizer produced no test tokens");
        const uint32_t replacement = other.front();

        // Gemma byte-fallback encodes the ideographic space as three token
        // IDs. A draft/target boundary inside it must not flush an incomplete
        // UTF-8 prefix as replacement characters.
        const std::string ideographic_space = "\xE3\x80\x80";
        const auto        byte_tokens       = tokenizer->encode(ideographic_space, false);
        require(byte_tokens.size() > 1, "Test requires a split UTF-8 token sequence");
        std::string streamed_space;
        {
            TextStreamer utf8_streamer(tokenizer.get());
            utf8_streamer.set_text_callback(
                [&](const std::string& text, bool, bool) { streamed_space += text; });
            for (size_t i = 0; i < byte_tokens.size(); ++i)
            {
                utf8_streamer.put(byte_tokens[i], i == 0);
            }
            utf8_streamer.end();
        }
        require(streamed_space == ideographic_space,
                "Draft provenance boundary corrupted a split UTF-8 character");

        test::Connection connection("/tmp/llima-gemma4-mtp-cache.log", spdlog::level::info);

        auto trace = GenerationTrace::install();

        std::vector<uint32_t> public_prompt, public_reference;
        {
            TextStreamer streamer(tokenizer.get());
            streamer.disable();
            LanguageModel target(target_dir, {}, std::nullopt, std::nullopt, streamer);
            LanguageModel draft(argv[2], {}, std::nullopt, std::nullopt, streamer);

            auto run = [&](const std::vector<uint32_t>& prompt,
                           uint16_t                     generated = 16,
                           bool                         cancel    = false) {
                GenerationPerformanceResult performance;
                trace->reset();
                std::stop_source stop;
                if (cancel)
                {
                    trace->cancel_at("Processing token no. ", stop);
                }
                auto tokens = target.run_model(
                    prompt,
                    { .max_total_tokens = static_cast<uint16_t>(prompt.size() + generated),
                      .stop             = stop.get_token(),
                      .performance      = &performance },
                    &draft);
                require(!cancel || stop.stop_requested(), "Test never reached the first prefill dispatch");
                if (!cancel)
                {
                    require(
                        tokens.has_value() && !tokens->empty()
                            && tokens->size() <= generated,
                        "MTP produced no tokens or exceeded the requested count");
                    require(!performance.token_durations.empty(), "Missing TTFT metric");
                    std::cout << "prompt=" << prompt.size()
                              << " cached=" << performance.cached_prompt_tokens
                              << " prefill_calls=" << trace->get_positions().size()
                              << " ttft=" << performance.token_durations.front() << '\n';
                }
                return Result { std::move(tokens), std::move(performance), trace->get_positions() };
            };
            auto reset_cache = [&] {
                LanguageModelTestAccess::reset_cache(target);
                LanguageModelTestAccess::reset_cache(draft);
            };
            auto cold_reference = [&](const std::vector<uint32_t>& prompt) {
                reset_cache();
                auto result = run(prompt);
                require(result.performance.cached_prompt_tokens == 0,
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
                require(cold.tokens == warm.tokens, "Repeated prompt changed its next token");
                require(cold.performance.cached_prompt_tokens == 0,
                        "Initial prompt should use a cold cache");
                require(warm.performance.cached_prompt_tokens == (length - 1) / group * group,
                        "Repeated prompt must report skipped prefill rows");
                require(warm.prefill_positions == std::vector<size_t> { (length - 1) / group * group },
                        "Full match must run only the final prefill group");
            }

            reset_cache();
            const auto prompt_a = make_prompt(2 * group + 1);
            const auto a1       = run(prompt_a);

            // Include all returned tokens, including the final unprocessed
            // bonus. Reuse must stop at the committed KV length, even if the
            // physical buffer still contains extra verification rows.
            auto continuation = prompt_a;
            continuation.insert(continuation.end(), a1.tokens->begin(), a1.tokens->end());
            const auto committed         = LanguageModelTestAccess::get_kv_cache_len(target);
            const auto continuation_warm = run(continuation);
            const auto continuation_cold = cold_reference(continuation);
            require(continuation_warm.tokens == continuation_cold.tokens,
                    "Continuation differs between warm and cold prefill");
            require(continuation_warm.performance.cached_prompt_tokens == committed / group * group,
                    "Continuation reused uncommitted speculative KV");

            auto         partial  = prompt_a;
            const size_t mismatch = group + 17;
            require(partial[mismatch] != replacement, "Test needs a distinct suffix token");
            partial[mismatch] = replacement;
            reset_cache();
            run(prompt_a);
            const auto partial_warm = run(partial);
            const auto partial_cold = cold_reference(partial);
            require(partial_warm.tokens == partial_cold.tokens,
                    "Partial-prefix reuse changed generated tokens");
            require(partial_warm.performance.cached_prompt_tokens == group,
                    "Partial-prefix match has the wrong length");
            require(partial_warm.prefill_positions == std::vector<size_t> { group, 2 * group },
                    "Partial-prefix reuse did not skip the first prefill group");

            // A logical KV truncation must win over a longer token history.
            LanguageModelTestAccess::truncate_kv(target, static_cast<uint16_t>(group));
            const auto truncated = run(partial);
            require(truncated.performance.cached_prompt_tokens == group && truncated.tokens == partial_cold.tokens,
                    "Reuse exceeded the valid KV length after truncation");

            // Stop synchronously at the first prefill dispatch, then verify the
            // single cache is invalidated and can recover cleanly.
            const auto reference = cold_reference(prompt_a);
            public_prompt        = prompt_a;
            public_reference     = *reference.tokens;
            reset_cache();
            const auto interrupted = run(prompt_a, 16, true);
            require(!interrupted.tokens.has_value(), "Prefill ignored cancellation");
            require(LanguageModelTestAccess::get_kv_cache_len(target) == 0, "Interrupted target KV remains valid");
            const auto recovered = run(prompt_a);
            require(recovered.performance.cached_prompt_tokens == 0,
                    "Recovery must recompute from an empty cache");
            require(recovered.tokens == reference.tokens, "Recovery changed generated tokens");

            // Exercise reuse across sliding-window and long-context mask
            // buckets, rather than testing only short system prompts.
            reset_cache();
            const size_t long_group = std::min<size_t>(4096, cfg.pipeline_cfg.max_num_tokens / 2)
                                      / group * group;
            require(std::find(offsets->begin(), offsets->end(), long_group) != offsets->end(),
                    "Long-prefix test requires its final prefill group offset");
            auto       long_prompt = make_prompt(long_group + 1);
            const auto long_cold   = run(long_prompt);
            const auto long_warm   = run(long_prompt);
            require(long_warm.tokens == long_cold.tokens,
                    "Long-prefix reuse changed generated tokens");
            require(long_warm.performance.cached_prompt_tokens == long_group
                        && long_warm.prefill_positions == std::vector<size_t> { long_group },
                    "Long-prefix reuse did not skip all earlier prefill groups");
        }
        {
            VlmHelper                   helper(cfg, target_dir / "devkit", std::nullopt, std::nullopt);
            const auto                  default_stop_tokens = helper.get_stop_token_ids();
            const auto                  default_stop        = std::find_if(public_reference.begin(), public_reference.end(), [&](uint32_t token) { return default_stop_tokens.contains(token); });
            const std::vector<uint32_t> default_reference(public_reference.begin(),
                                                          default_stop == public_reference.end() ? default_stop : default_stop + 1);
            VisionLanguageModel         target(target_dir, { .max_cache_slots = 2 }), draft(argv[2]);
            target.set_draft_vlm(&draft);
            const TokenGenerationOptions options { .max_new_tokens = 16 };
            require(target.run_model(public_prompt, { .max_new_tokens = 16, .stop_token_ids = std::set<uint32_t> {} })
                        == public_reference,
                    "Public token-ID generation differs from direct MTP generation");
            require(target.run_model(public_prompt,
                                     { .max_new_tokens = 1, .stop_token_ids = std::set<uint32_t> {} })
                        == std::vector<uint32_t> { public_reference.front() },
                    "Public token-ID generation ignored the token limit");

            require(public_reference.size() > 1, "Stop-token test needs multiple output tokens");
            const uint32_t              stop_token = public_reference[1];
            const auto                  stop       = std::find(public_reference.begin(), public_reference.end(), stop_token);
            const std::vector<uint32_t> stopped_reference(public_reference.begin(), stop + 1);
            require(target.run_model(public_prompt, { .max_new_tokens = 16, .stop_token_ids = std::set { stop_token } })
                        == stopped_reference,
                    "Public MTP generation ignored the stop-token override");
            require(target.run_model(public_prompt, options) == default_reference,
                    "Public MTP generation did not restore its default stop tokens");
            const auto performance = target.run_model_for_ttnt(public_prompt, { .max_new_tokens = options.max_new_tokens });
            require(performance.generated_tokens == default_reference.size()
                        && performance.accepted_draft_tokens.has_value(),
                    "Public timing request did not dispatch through MTP");

            bool rejected_empty = false;
            try
            {
                target.run_model(std::span<const uint32_t> {},
                                 { .max_new_tokens = 16, .stop_token_ids = std::set { stop_token } });
            }
            catch (const std::runtime_error& error)
            {
                rejected_empty = std::string(error.what())
                                 == "Gemma4 MTP generation requires at least one input token";
            }
            require(rejected_empty, "Public MTP generation did not reject an empty prompt");
            require(target.run_model(public_prompt, options) == default_reference,
                    "Failed token-ID request did not restore its stop tokens");

            std::atomic<bool> stream_ended = false;
            GenerationOptions stream_options { .max_new_tokens = 1 };
            stream_options.callbacks.text = [&](const std::string&, bool end, bool) {
                if (end)
                {
                    stream_ended.store(true);
                }
            };
            auto chat = target.create_chat();
            chat.add_query("What is the capital of Germany?");
            require(!target.generate(chat, stream_options).token_ids.empty(), "Chat failed after token-ID requests");
            require(stream_ended.load(), "Token-ID request did not re-enable chat streaming");
            std::cout << "Gemma4 MTP public dispatch tests passed\n";
        }
        connection.close();
        std::cout << "Gemma4 MTP prefix-cache tests passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "Gemma4 MTP prefix-cache test failed: " << error.what() << '\n';
        return 1;
    }
}
