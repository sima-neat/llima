#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace simaai::llima
{
    class FileProvider;
    struct ZonosConditioning
    {
        std::map<std::string, double> values;
        std::span<const float> speaker_embedding;
    };

    class ZonosModel
    {
    public:

        explicit ZonosModel(const std::filesystem::path& root);
        ZonosModel(const std::filesystem::path& root, std::shared_ptr<FileProvider> files);
        ~ZonosModel();
        // The callback consumes finalized mono samples at 44.1 kHz before generation proceeds.
        void synthesize(
            const std::string& text,
            const std::string& voice,
            const std::string& language,
            uint32_t seed,
            int max_rows,
            const std::function<void(std::span<const float>)>& audio,
            const std::function<bool()>& keep_running = [] { return true; },
            const ZonosConditioning& conditioning     = {});

    private:

        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace simaai::llima
