#include "language/request_scope.hpp"

namespace simaai::llima {

RequestScope::RequestScope(LanguageModel& target, LanguageModel* draft,
                           TextStreamer::RequestOptions stream, std::stop_token stop,
                           std::optional<std::set<uint32_t>> stop_ids,
                           std::optional<std::string> cache_id)
    : _target(target), _draft(draft),
      _request{{stop_ids ? std::move(*stop_ids) : target._run->defaults.stop_token_ids,
                target._run->defaults.max_num_tokens}, std::move(stop),
               RequestState::Interrupt(target._run->interrupts), std::nullopt},
      _cache_id(std::move(cache_id)), _stream(std::move(stream)) {
    if (target._run->active || (draft && draft->_run->active))
        throw std::logic_error("Language model already has an active request");
    if (draft) _request.draft_interrupt.emplace(draft->_run->interrupts);
}

void RequestScope::start() {
    const auto selection = _target._select_cache(_cache_id, _draft);
    try {
        _target._run->text_streamer.begin_request(std::move(_stream));
    } catch (...) {
        if (selection.created) _target._release_cache(_cache_id);
        throw;
    }
    _request.metrics_model = &_target;
    _target._run->active = &_request;
    if (_draft) _draft->_run->active = &_request;
    _selection = selection;
}

void RequestScope::finish(GenerationPerformanceResult* performance) {
    if (!_selection) {
        _cancelled_at_finish = _request.cancelled();
        _completed = true;
        return;
    }
    auto info = _target._run->text_streamer._finish_request();
    _cancelled_at_finish = _request.cancelled();
    const bool retain_cache = !_cancelled_at_finish && !_target._cache->cached_token_ids.empty();
    const bool cache_created = retain_cache && _selection->created;
    const auto cached_prompt_tokens = _cancelled_at_finish ? 0 : _request.cached_prompt_tokens;
    if (info && _request.report_cache_metrics) {
        info("cached_prompt_tokens", cached_prompt_tokens);
        info("cache_created", cache_created ? 1.0 : 0.0);
    }
    if (performance) {
        performance->cache_created = cache_created;
        performance->cached_prompt_tokens = cached_prompt_tokens;
    }
    _retain_cache = retain_cache;
    _completed = true;
}

RequestScope::~RequestScope() {
    if (!_selection) return;
    if (!_completed) {
        MLAModelWithBuffer::discard_queue();
        // Preserve the original exception while releasing request callbacks.
        try { _target._run->text_streamer.finish(); } catch (...) {}
    }
    if (!_completed || _cancelled_at_finish) {
        _target.invalidate_prompt_reuse();
        if (_draft) _draft->invalidate_prompt_reuse();
    }
    if (!_retain_cache && _selection->created) {
        const auto released = _target._release_cache(_cache_id);
        if (released && _draft) _draft->_reset_cache_slot(*released);
    }
    _target._workspace->capture_state_checkpoints = false;
    _target._workspace->rolling_checkpoint_slot = 0;
    _target._workspace->writable_checkpoint_slots = 0;
    _target._run->active = nullptr;
    if (_draft) _draft->_run->active = nullptr;
}

} // namespace simaai::llima
