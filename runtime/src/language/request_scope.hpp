#pragma once

#include "language/language_model_state.hpp"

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

    // Called after input validation, before touching cache state.
    void select_cache();
    // Wait for callbacks before recording the final cancellation state.
    void finish(GenerationPerformanceResult* performance = nullptr);
    bool cancelled() const { return _completed ? _cancelled_at_finish : _request.cancelled(); }
    bool length_limit_reached() const { return _request.length_limit_reached; }
    LanguageModel* draft() const { return _draft; }

  private:
    LanguageModel& _target;
    LanguageModel* _draft;
    RequestState _request;
    std::optional<std::string> _cache_id;
    TextStreamer::RequestOptions _stream;
    std::optional<InfoCallback> _info;
    bool _selected = false;
    bool _new_target_cache = false;
    bool _retain_cache = false;
    bool _completed = false;
    bool _cancelled_at_finish = false;
};

} // namespace simaai::llima
