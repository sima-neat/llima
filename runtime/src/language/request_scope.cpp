#include "language/request_scope.hpp"

namespace simaai::llima {

RequestScope::RequestScope(LanguageModel& target, LanguageModel* draft,
                           TextStreamer::RequestOptions stream, std::stop_token stop,
                           std::optional<std::set<uint32_t>> stop_ids,
                           std::optional<std::string> cache_id)
    : _target(target), _draft(draft),
      _request{{stop_ids ? std::move(*stop_ids) : target._request_control->defaults.stop_token_ids,
                target._request_control->defaults.max_num_tokens}, std::move(stop),
               RequestState::Interrupt(target._request_control->interrupts), std::nullopt},
      _cache_id(std::move(cache_id)), _stream(std::move(stream)) {
    if (target._request_control->active || (draft && draft->_request_control->active))
        throw std::logic_error("Language model already has an active request");
    if (draft) _request.draft_interrupt.emplace(draft->_request_control->interrupts);
}

void RequestScope::start() {
    const auto selection = _target._select_cache(_cache_id, _draft);
    try {
        _target._request_control->text_streamer.begin_request(std::move(_stream));
    } catch (...) {
        if (selection.assigned_new_id) _target._release_cache(_cache_id);
        throw;
    }
    _request.metrics_model = &_target;
    _target._request_control->active = &_request;
    if (_draft) _draft->_request_control->active = &_request;
    _selection = selection;
}

void RequestScope::finish(GenerationPerformanceResult* performance) {
    if (_completed) return;
    if (!_selection) {
        _cancelled_at_finish = _request.cancelled();
        _completed = true;
        return;
    }
    auto info = _target._request_control->text_streamer._finish_request();
    const bool has_cache = !_target._active_cache->cached_token_ids.empty();
    if (info && _request.report_cache_metrics) {
        info("cached_prompt_tokens", _request.cancelled() ? 0 : _request.cached_prompt_tokens);
        info("cache_created", !_request.cancelled() && has_cache && _selection->assigned_new_id);
    }
    _cancelled_at_finish = _request.cancelled();
    const bool retain_cache = !_cancelled_at_finish && has_cache;
    if (performance) {
        performance->cache_created = retain_cache && _selection->assigned_new_id;
        performance->cached_prompt_tokens = _cancelled_at_finish ? 0 : _request.cached_prompt_tokens;
    }
    close(retain_cache, _cancelled_at_finish);
    _completed = true;
}

RequestScope::~RequestScope() {
    if (!_selection) return;
    MLAModelWithBuffer::discard_queue();
    // Preserve the original exception while releasing request callbacks.
    try { _target._request_control->text_streamer.finish(); } catch (...) {}
    close(false, true);
}

void RequestScope::close(bool retain_cache, bool invalidate_cache) {
    if (invalidate_cache) {
        _target.invalidate_prompt_reuse();
        if (_draft) _draft->invalidate_prompt_reuse();
    }
    if (!retain_cache && _selection->assigned_new_id) {
        _target._release_cache(_cache_id);
        if (_draft) _draft->_reset_cache_slot(_selection->index);
    }
    _target._workspace->capture_state_checkpoints = false;
    _target._workspace->rolling_checkpoint_slot = 0;
    _target._workspace->writable_checkpoint_slots = 0;
    _target._request_control->active = nullptr;
    if (_draft) _draft->_request_control->active = nullptr;
    _selection.reset();
}

} // namespace simaai::llima
