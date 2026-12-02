#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <thread>
#include <unordered_set>

#include "RuntimeTestUtils.hpp"
#include "Setup.hpp"
#include "Tokenizer.hpp"
#include "VisionLanguageModel.hpp"

namespace
{
    uint64_t GetAllocatedBytes()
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
    bool connected = false;
    try
    {
        const auto dir         = argc > 1 ? std::filesystem::path(argv[1]) : test::ResolveModelDir("SIMA_TEST_LLIMA_EMBEDDING_MODEL", "Gemma-4-E2B-it-TextOnly-GPTQ-a16w4", "embedding offload", "devkit/vlm_config.json");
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
        const auto tokenizer = Tokenizer::FromHfJson(dir / "devkit/tokenizer.json");
        const auto seed      = tokenizer->Encode("The capital of Germany is Berlin. Explain the answer in simple words. ", true);
        Connect({}, "/tmp/llima-embedding-generation.log", spdlog::level::warn);
        connected = true;
        nlohmann::json baseline;
        const auto     memory_baseline = GetAllocatedBytes();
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
                const auto          loaded_bytes = GetAllocatedBytes();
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
                    const TokenGenerationOptions eight_tokens { .MaxNewTokens = 8, .StopTokenIds = std::set<uint32_t> {} };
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
                        const auto output   = model.RunModel(ids, eight_tokens);
                        const auto repeated = model.RunModel(ids, eight_tokens);
                        if (output.empty() || output != repeated)
                        {
                            throw std::runtime_error("Repeated request mismatch");
                        }
                        compare(std::to_string(count), output);
                    }
                    std::vector<uint32_t> long_prompt(1024, seed.front());
                    std::jthread          cancel([&] {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        model.StopModel();
                    });
                    bool                  interrupted = false;
                    try
                    {
                        model.RunModel(long_prompt,
                                       { .MaxNewTokens = 1024, .StopTokenIds = std::set<uint32_t> {} });
                    }
                    catch (const RequestCancelledError&)
                    {
                        interrupted = true;
                    }
                    cancel.join();
                    if (!interrupted)
                    {
                        throw std::runtime_error("Generation did not honor cancellation");
                    }
                    const auto recovered = model.RunModel(seed, eight_tokens);
                    if (recovered.empty())
                    {
                        throw std::runtime_error("Generation failed after cancellation");
                    }
                    compare("after_cancel", recovered);
                    if (model.SupportsImage())
                    {
                        auto chat = model.CreateChat();
                        chat.AddImage(test::ResolveAsset("sjc.jpg"));
                        chat.AddQuery("Describe the image briefly.");
                        const auto result = model.Generate(chat, { .MaxNewTokens = 12, .Callbacks = { .Text = [](const std::string&, bool, bool) {
                                                                                       } } })
                                                .Text;
                        if (result.empty())
                        {
                            throw std::runtime_error("Missing image response");
                        }
                        compare("image", result);
                    }
                    if (cfg["pipeline_cfg"].value("return_logits", false)
                        || cfg["lm_cfg"].value("lm_head_num_splits", 1) > 1)
                    {
                        auto                  values = model.RunModelForLogits(std::span<const uint32_t>(seed).first(3));
                        std::vector<uint16_t> bits(values.size());
                        std::memcpy(bits.data(), values.data(), bits.size() * sizeof(uint16_t));
                        compare("logits", bits);
                    }
                    if (cfg["pipeline_cfg"].value("return_logits", false))
                    {
                        for (bool grouped : { false, true })
                        {
                            const auto score = model.RunModelForLoglikelihood(
                                std::span<const uint32_t>(seed).first(3),
                                1,
                                std::span<const uint32_t>(seed).subspan(1, 2),
                                { .UseGroupPrefill = grouped });
                            compare(grouped ? "grouped_logprob" : "serial_logprob", score.Logprob);
                        }
                    }
                }
                else
                {
                    VisionLanguageModel draft(argv[2]);
                    model.SetDraftVlm(&draft);
                    auto chat = model.CreateChat();
                    chat.AddQuery("Explain why Berlin is the capital of Germany.");
                    const auto response = model.Generate(chat, { .MaxNewTokens = 32, .Callbacks = { .Text = [](const std::string&, bool, bool) {
                                                                                     } } })
                                              .Text;
                    if (response.empty())
                    {
                        throw std::runtime_error("Empty speculative response");
                    }
                    compare("speculative", response);
                    const auto repeated = model.Generate(chat, { .MaxNewTokens = 32, .Callbacks = { .Text = [](const std::string&, bool, bool) {
                                                                                     } } })
                                              .Text;
                    if (repeated != response)
                    {
                        throw std::runtime_error("Repeated speculative request mismatch");
                    }
                    compare("speculative_repeat", repeated);
                    model.SetDraftVlm(nullptr);
                }
            }
            if (GetAllocatedBytes() != memory_baseline)
            {
                throw std::runtime_error("SiMa allocation leak after model teardown");
            }
        }
        Disconnect();
        connected = false;
        std::cout << "Embedding offload generation comparison passed\n";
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
        std::cerr << error.what() << '\n';
        return 1;
    }
}
