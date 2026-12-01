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
        if (selection.assigned_new_id) _target._remove_cache(_cache_id, _draft);
        throw;
    }
    _target._request_control->active = &_request;
    if (_draft) _draft->_request_control->active = &_request;
    _selection = selection;
}

void RequestScope::start_token_request() {
    throw_if_cancelled();
    start();
    set_image_identity({});
}

void RequestScope::set_image_identity(std::string identity) {
    if (_draft) _draft->set_image_identity(identity);
    _target.set_image_identity(std::move(identity));
}

void RequestScope::invalidate_prompt_reuse() {
    _target.invalidate_prompt_reuse();
    if (_draft) _draft->invalidate_prompt_reuse();
}

void RequestScope::throw_if_cancelled() const {
    if (cancelled()) throw RequestCancelledError("Request was interrupted");
}

void RequestScope::finish(GenerationPerformanceResult* performance) {
    if (_completed) return;
    if (!_selection) {
        _cancelled_at_finish = _request.cancelled();
        _completed = true;
        return;
    }
    _target._request_control->text_streamer.finish();
    const bool has_cache = !_target._active_cache->cached_token_ids.empty();
    _cancelled_at_finish = _request.cancelled();
    const bool retain_cache = !_cancelled_at_finish && has_cache;
    if (performance) {
        performance->cache_created = retain_cache && _selection->assigned_new_id;
        if (_cancelled_at_finish) performance->cached_prompt_tokens = 0;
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
    if (!retain_cache && _selection->assigned_new_id) {
        _target._remove_cache(_cache_id, _draft);
    } else if (invalidate_cache) {
        invalidate_prompt_reuse();
    }
    _target._workspace->checkpoints = {};
    _target._request_control->active = nullptr;
    if (_draft) _draft->_request_control->active = nullptr;
    _selection.reset();
}

} // namespace simaai::llima
