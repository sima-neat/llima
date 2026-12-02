#pragma once

#include "language/LanguageModelState.hpp"

namespace simaai::llima {

// Owns cancellation, streaming, and cleanup for one language operation.
// The caller must keep the target and optional draft alive and prevent concurrent use.
class RequestScope {
  public:
    RequestScope(LanguageModel& target, LanguageModel* draft = nullptr,
                 TextStreamer::RequestOptions stream = {}, std::stop_token stop = {},
                 std::optional<std::set<uint32_t>> stop_ids = std::nullopt,
                 std::optional<std::string> cache_id = std::nullopt);
    ~RequestScope();
    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;

    // Select the cache and start execution after validating inputs.
    void start();
    void start_token_request();
    void set_image_identity(std::string identity);
    void invalidate_prompt_reuse();
    // Wait for callbacks before recording the final cancellation state.
    void finish(GenerationPerformanceResult* performance = nullptr);
    void throw_if_cancelled() const;
    bool IsCancelled() const { return _completed ? _cancelled_at_finish : _request.IsCancelled(); }
    bool IsLengthLimitReached() const { return _request.length_limit_reached; }
    LanguageModel* GetDraft() const { return _draft; }

  private:
    void close(bool retain_cache, bool invalidate_cache);

    LanguageModel& _target;
    LanguageModel* _draft;
    RequestState _request;
    std::optional<std::string> _cache_id;
    TextStreamer::RequestOptions _stream;
    std::optional<CacheSlots::Selection> _selection;
    bool _completed = false;
    bool _cancelled_at_finish = false;
};

} // namespace simaai::llima
