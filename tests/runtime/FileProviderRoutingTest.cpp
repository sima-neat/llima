// Routing test for the LLiMa file seam (PCIe GenAI).
//
// The unit test FileProviderTest.cpp proves DiskFileProvider behaves like a
// direct disk read. This test proves the other half: that LLiMa actually goes
// THROUGH a FileProvider for its model files instead of opening paths directly.
//
// It does this with a spy provider: a decorator that wraps a real
// DiskFileProvider, records every name LLiMa asks for, and then delegates the
// real read so the model still loads. Because package resources share one provider
// instance down into LanguageModel, the single spy sees every load-time read.
//
// A missed routing site is invisible on disk today (it just reads the same
// file directly) and only breaks later under a PCIe provider. This test turns
// "we believe all sites route" into "the model could not load its config, ELF,
// tokenizer or embeddings without asking the provider first" -- so a reverted
// routing site fails here, on a normal board, before any PCIe run.
//
// Scope: it asserts the sites that ALWAYS fire for a plain text model
// (vlm_config.json, an ELF, a tokenizer source, an embeddings source) and
// prints the full manifest of requested names for inspection. It deliberately
// does not assert the conditional sites (chat_template.jinja vs .json, EAGLE3
// d2t.npy, per-layer embeddings, relocation .npy, the VLM preprocessor) --
// those do not all exist for one model, so asserting them would fail on
// correct code.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <istream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/common.h>

#include "FileProvider.hpp"
#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

namespace
{

    constexpr const char* ModelEnv = "SIMA_TEST_LLIMA_TEXT_MODEL";

    using simaai::llima::test::expect;

    // Wraps a real DiskFileProvider, records every requested name, then delegates.
    // The model loads for real; we inspect the recording afterwards.
    class SpyFileProvider : public simaai::llima::FileProvider
    {
    public:

        explicit SpyFileProvider(std::filesystem::path root) :
            disk_(std::move(root)) {}

        std::filesystem::path get_path(std::string_view name) override
        {
            record("get_path", name);
            return disk_.get_path(name);
        }

        std::unique_ptr<std::istream> open_stream(std::string_view name) override
        {
            record("open_stream", name);
            return disk_.open_stream(name);
        }

        void release(std::string_view name) override
        {
            record("release", name);
            disk_.release(name);
        }

        std::filesystem::path reserve(std::string_view name) override
        {
            reserved_.emplace_back(name);
            return disk_.reserve(name);
        }

        [[nodiscard]] const std::vector<std::string>& get_names() const { return names_; }

        [[nodiscard]] const std::vector<std::string>& get_reserved() const { return reserved_; }

        // True if any requested name contains the given substring.
        [[nodiscard]] bool was_requested(std::string_view needle) const
        {
            return std::any_of(
                names_.begin(),
                names_.end(),
                [&](const std::string& n) {
                    return n.find(needle) != std::string::npos;
                });
        }

    private:

        simaai::llima::DiskFileProvider disk_;
        std::vector<std::string>        names_;
        std::vector<std::string>        reserved_;

        void record(const char* how, std::string_view name)
        {
            names_.emplace_back(name);
            std::cout << "SPY " << how << ' ' << name << '\n';
        }
    };

} // namespace

int main()
{
    try
    {
        const std::filesystem::path model_dir =
            simaai::llima::test::resolve_model_dir(
                ModelEnv,
                simaai::llima::test::DefaultTextModelName,
                "LLiMa text",
                "devkit/vlm_config.json");
        std::cout << "LLIMA_LLM model_dir=" << model_dir << '\n';

        // Embedding offload reads available raw tables directly from disk.
        // Disable it so the resident provider path (sites 10/11) is under test.
        ::setenv("SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD", "off", 1);

        simaai::llima::test::Connection connection(
            "/tmp/sima_lmm_file_provider_routing_test.log",
            spdlog::level::info);

        auto spy = std::make_shared<SpyFileProvider>(model_dir);
        {
            // Constructing the model runs every load-time read site (config,
            // tokenizer, ELF definitions, embeddings, scales) plus a warmup.
            simaai::llima::VisionLanguageModel model(
                model_dir,
                { .files = spy });
        }

        connection.close();

        std::cout << "SPY recorded " << spy->get_names().size()
                  << " file request(s)\n";

        // Always-present sites for a plain text model. If any of these were
        // reverted to a direct disk read, the spy would not have seen them.
        expect(spy->was_requested("devkit/vlm_config.json"),
               "vlm_config.json must be read through the provider (site 1)");
        // ELFs (site 9) are not GetPath'd: they are Reserve()d at define time
        // and fetched at load time (a deferred pull), checked below.
        expect(spy->was_requested("tokenizer.json") || spy->was_requested(".gguf"),
               "the tokenizer source (tokenizer.json or GGUF) must go through "
               "the provider (sites 2/4)");
        expect(spy->was_requested("_embeddings.bin") || spy->was_requested("_embeddings.npy"),
               "the token embeddings must be read through the provider "
               "(sites 10/11)");

        const auto& reserved         = spy->get_reserved();
        const bool  any_elf_reserved = std::any_of(
            reserved.begin(),
            reserved.end(),
            [](const std::string& n) { return n.find("elf_files/") != std::string::npos; });
        expect(any_elf_reserved,
               "ELF paths must be RESERVED at define time (deferred pull), not get_path'd "
               "(site 9)");

        // Guard against a silent no-op provider: a real load asks for many
        // files, so an almost-empty manifest means routing collapsed.
        expect(spy->get_names().size() >= 4,
               "expected several file requests through the provider");
    }
    catch (const std::exception& error)
    {
        std::cerr << "File provider routing test failed: " << error.what() << '\n';
        return 1;
    }

    return simaai::llima::test::finish_expectations("File provider routing test");
}
