#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>
#include <unordered_set>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "Tokenizer.hpp"
#include "VisionLanguageModel.hpp"

namespace
{
    uint64_t get_allocated_bytes()
    {
        uint64_t                     total = 0;
        std::unordered_set<uint64_t> seen;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fdinfo"))
        {
            std::ifstream info(entry.path());
            std::string   line;
            uint64_t      inode = 0;
            uint64_t      size  = 0;
            bool          dms   = false;
            while (std::getline(info, line))
            {
                if (line.starts_with("ino:\t"))
                {
                    inode = std::stoull(line.substr(5));
                }
                else if (line.starts_with("size:\t"))
                {
                    size = std::stoull(line.substr(6));
                }
                else if (line == "exp_name:\tsimaai,dms")
                {
                    dms = true;
                }
            }
            // MLA-RT may duplicate an imported fd. Count the underlying DMA-BUF
            // inode once so this reflects allocated DMS storage rather than handles.
            if (dms && inode && seen.insert(inode).second)
            {
                total += size;
            }
        }
        return total;
    }
} // namespace

int main(int argc, char** argv)
{
    using namespace simaai::llima;
    try
    {
        const auto dir         = argc > 1 ? std::filesystem::path(argv[1]) : test::resolve_model_dir("SIMA_TEST_LLIMA_EMBEDDING_MODEL", "Gemma-4-E2B-it-TextOnly-GPTQ-a16w4", "embedding offload", "devkit/vlm_config.json");
        const auto cfg         = nlohmann::json::parse(std::ifstream(dir / "devkit/vlm_config.json"));
        uint64_t   table_bytes = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir / "devkit"))
        {
            if (!entry.path().filename().string().ends_with("_embeddings.bin"))
            {
                continue;
            }
            table_bytes += entry.file_size();
        }
        if (!table_bytes)
        {
            throw std::runtime_error("No raw embedding tables found");
        }
        const auto tokenizer = Tokenizer::from_hf_json(dir / "devkit/tokenizer.json");
        const auto seed      = tokenizer->encode("The capital of Germany is Berlin. Explain the answer in simple words. ", true);

        test::Connection connection("/tmp/llima-embedding-generation.log", spdlog::level::warn);

        nlohmann::json baseline;
        const auto     memory_baseline = get_allocated_bytes();
        uint64_t       resident_bytes  = 0;
        for (const char* mode : { "off", "auto" })
        {
            setenv("SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD", mode, 1);
            const bool resident = std::string_view(mode) == "off";
            auto       compare  = [&](const std::string& key, const nlohmann::json& value) {
                if (resident)
                {
                    baseline[key] = value;
                }
                else if (baseline.at(key) != value)
                {
                    throw std::runtime_error("Resident/offloaded mismatch: " + key);
                }
            };
            {
                VisionLanguageModel model(dir);
                const auto          loaded_bytes = get_allocated_bytes();
                if (resident)
                {
                    resident_bytes = loaded_bytes;
                }
                else
                {
                    // Allow allocator accounting granularity, but fail if auto stayed resident.
                    if (loaded_bytes >= resident_bytes || resident_bytes - loaded_bytes < table_bytes / 2)
                    {
                        throw std::runtime_error("Automatic offload did not release embedding-table DRAM");
                    }
                    std::cout << "Embedding DRAM saved: " << resident_bytes - loaded_bytes << " bytes\n";
                }
                if (argc <= 2)
                {
                    const TokenGenerationOptions eight_tokens { .max_new_tokens = 8, .stop_token_ids = std::set<uint32_t> {} };
                    for (const size_t count : { 8, 127, 128, 129, 257 })
                    {
                        std::vector<uint32_t> ids(count);
                        for (size_t i = 0; i < count; ++i)
                        {
                            ids[i] = seed[i % seed.size()];
                        }
                        // Exercise scattered rows as well as repeated-token deduplication.
                        if (count == 257)
                        {
                            for (size_t i = 0; i < count; ++i)
                            {
                                ids[i] = 1000 + 31 * i;
                            }
                        }
                        const auto output   = model.run_model(ids, eight_tokens);
                        const auto repeated = model.run_model(ids, eight_tokens);
                        if (output.empty() || output != repeated)
                        {
                            throw std::runtime_error("Repeated request mismatch");
                        }
                        compare(std::to_string(count), output);
                    }
                    std::vector<uint32_t> long_prompt(1024, seed.front());
                    std::jthread          cancel([&] {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        model.stop_model();
                    });
                    const bool            interrupted = test::throws<RequestCancelledError>([&] {
                        model.run_model(long_prompt, { .max_new_tokens = 1024, .stop_token_ids = std::set<uint32_t> {} });
                    });
                    cancel.join();
                    if (!interrupted)
                    {
                        throw std::runtime_error("Generation did not honor cancellation");
                    }
                    const auto recovered = model.run_model(seed, eight_tokens);
                    if (recovered.empty())
                    {
                        throw std::runtime_error("Generation failed after cancellation");
                    }
                    compare("after_cancel", recovered);
                    if (model.supports_image())
                    {
                        auto chat = model.create_chat();
                        chat.add_image(test::resolve_asset("sjc.jpg"));
                        chat.add_query("Describe the image briefly.");
                        const auto result = model.generate(chat, { .max_new_tokens = 12, .callbacks = { .text = [](const std::string&, bool, bool) {
                                                                                         } } })
                                                .text;
                        if (result.empty())
                        {
                            throw std::runtime_error("Missing image response");
                        }
                        compare("image", result);
                    }
                    if (cfg["pipeline_cfg"].value("return_logits", false)
                        || cfg["lm_cfg"].value("lm_head_num_splits", 1) > 1)
                    {
                        auto                  values = model.run_model_for_logits(std::span<const uint32_t>(seed).first(3));
                        std::vector<uint16_t> bits(values.size());
                        std::memcpy(bits.data(), values.data(), bits.size() * sizeof(uint16_t));
                        compare("logits", bits);
                    }
                    if (cfg["pipeline_cfg"].value("return_logits", false))
                    {
                        for (bool grouped : { false, true })
                        {
                            const auto score = model.run_model_for_loglikelihood(
                                std::span<const uint32_t>(seed).first(3),
                                1,
                                std::span<const uint32_t>(seed).subspan(1, 2),
                                { .use_group_prefill = grouped });
                            compare(grouped ? "grouped_logprob" : "serial_logprob", score.logprob);
                        }
                    }
                }
                else
                {
                    VisionLanguageModel draft(argv[2]);
                    model.set_draft_vlm(&draft);
                    auto chat = model.create_chat();
                    chat.add_query("Explain why Berlin is the capital of Germany.");
                    const auto response = model.generate(chat, { .max_new_tokens = 32, .callbacks = { .text = [](const std::string&, bool, bool) {
                                                                                       } } })
                                              .text;
                    if (response.empty())
                    {
                        throw std::runtime_error("Empty speculative response");
                    }
                    compare("speculative", response);
                    const auto repeated = model.generate(chat, { .max_new_tokens = 32, .callbacks = { .text = [](const std::string&, bool, bool) {
                                                                                       } } })
                                              .text;
                    if (repeated != response)
                    {
                        throw std::runtime_error("Repeated speculative request mismatch");
                    }
                    compare("speculative_repeat", repeated);
                    model.set_draft_vlm(nullptr);
                }
            }
            if (get_allocated_bytes() != memory_baseline)
            {
                throw std::runtime_error("SiMa allocation leak after model teardown");
            }
        }
        connection.close();
        std::cout << "Embedding offload generation comparison passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
