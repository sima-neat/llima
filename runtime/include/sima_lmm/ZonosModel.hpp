#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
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

    enum class ZonosWaveformMode
    {
        Synchronous,
        Pipelined
    };

    class ZonosModel
    {
    public:

        explicit ZonosModel(const std::filesystem::path& root);
        ZonosModel(const std::filesystem::path& root, std::shared_ptr<FileProvider> files);
        ~ZonosModel();
        // Use the remaining model context and require the full utterance.
        static constexpr int FullContext = std::numeric_limits<int>::max();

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

        // Pipelined mode may decode ahead by one audio chunk. Callbacks stay ordered on the calling thread.
        void synthesize_with_mode(
            ZonosWaveformMode mode,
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
