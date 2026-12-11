#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace simaai::llima
{

    inline constexpr int ZacFramesPerChunk = 4;

    using ZonosRow = std::vector<int32_t>;

    struct ZonosLayout
    {
        int group, capacity, experts, books, codebook_size, pad, stop, text_pad, overlap;
        std::vector<std::string> mixers;
    };

    struct ZonosSampling
    {
        float temperature, top_p, min_p, repetition_penalty;
        int top_k, repetition_window, repetition_books;
    };

    struct ZonosRoutes
    {
        std::vector<int> ids;
        std::vector<float> weights;
    };

    ZonosRoutes zonos_routes(std::span<const float> scores, std::span<const float> bias, int valid);
    std::vector<ZonosRow> zonos_prompt(const ZonosLayout&,
                                       const ZonosRow& text_ids,
                                       int controls,
                                       int silence,
                                       const ZonosRow& silence_frame);

    // Buffers belong to one utterance. A backend may bind MLA buffers directly.
    // The host verification backend exchanges the same part calls with ModelGraph.
    struct ZonosGraphCalls
    {
        std::function<void(int rows, int valid, int position, const ZonosRow& input_row)> begin;
        std::function<void(int layer, int rows, int valid, int position)> mixer;
        std::function<void(int layer, int rows)> dense;
        std::function<ZonosRoutes(int layer, int rows, int valid)> router;
        std::function<void(int layer, int rows, std::span<const int> selected, const ZonosRoutes&)> experts;
        std::function<void(int layer, int rows)> combine;
        std::function<std::vector<float>()> logits;
        std::function<void(const std::vector<ZonosRow>&)> codec;
        std::function<void()> flush;
    };

    enum class ZonosOutput
    {
        DelayedRows,
        AudioOnly
    };

    class ZonosSession
    {
    public:

        explicit ZonosSession(ZonosLayout layout);
        // Synchronous codec callbacks provide backpressure. A false continue callback
        // cancels the utterance between rows without flushing partial output.
        std::vector<ZonosRow> generate(
            const std::vector<ZonosRow>& prompt,
            int silence_count,
            const ZonosSampling&,
            uint32_t seed,
            int budget,
            const ZonosGraphCalls&,
            const std::function<bool()>& keep_running      = [] { return true; },
            const std::function<float()>& exponential_draw = {},
            ZonosOutput output                             = ZonosOutput::DelayedRows) const;

    private:

        ZonosLayout layout_;
    };

} // namespace simaai::llima
