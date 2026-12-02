#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::llima
{

    // A token generation, scoring, or timing request was cancelled.
    class RequestCancelledError : public std::runtime_error
    {
    public:

        using std::runtime_error::runtime_error;
    };

    // A new cache identity cannot be assigned until an existing identity is removed.
    class CacheCapacityError : public std::runtime_error
    {
    public:

        using std::runtime_error::runtime_error;
    };

    // Timing/status events and finalized text chunks for one request.
    // Text callbacks receive (text, stream_end, from_draft).
    using InfoCallback = std::function<void(const std::string&, double)>;
    using TextCallback = std::function<void(const std::string&, bool, bool)>;

    // Text and status callbacks selected for one generation or transcription request.
    // The request holds its model locks during callbacks. Avoid calls that acquire
    // those locks, such as generation on the same model or another target sharing
    // its draft. Callbacks can request cancellation. Exceptions fail the request.
    struct StreamCallbacks
    {
        std::optional<InfoCallback> Info;
        std::optional<TextCallback> Text;
    };

    using PreservedTokens = std::vector<std::pair<uint32_t, std::string>>;

    // Log-probability of the continuation and whether greedy decoding would produce every scored token.
    struct LogLikelihoodResult
    {
        double Logprob;
        bool   IsGreedy;
    };

    // Timing and token counts collected for one generation, including draft acceptance.
    struct GenerationPerformanceResult
    {
        std::vector<double>     TokenDurations;
        uint32_t                GeneratedTokens = 0;
        std::optional<uint32_t> AcceptedDraftTokens;
        uint32_t                CachedPromptTokens = 0;
        bool                    CacheCreated       = false;
    };

    enum class FinishReason
    {
        Stop,
        Length,
        Cancelled
    };

    // Completed generation output: token IDs, decoded text, finish reason and performance.
    struct ChatResult
    {
        std::vector<uint32_t>       TokenIds;
        std::string                 Text;
        FinishReason                Finish = FinishReason::Stop;
        GenerationPerformanceResult Performance;
    };

} // namespace simaai::llima
