#include "language/RequestScope.hpp"

namespace simaai::llima
{

    RequestScope::RequestScope(LanguageModel& target, LanguageModel* draft, TextStreamer::RequestOptions stream, std::stop_token stop, std::optional<std::set<uint32_t>> stop_ids, std::optional<std::string> cache_id) :
        target_(target), draft_(draft),
        request_ { { stop_ids ? std::move(*stop_ids) : target.request_control_->defaults.stop_token_ids,
                     target.request_control_->defaults.max_num_tokens },
                   std::move(stop),
                   RequestState::Interrupt(target.request_control_->interrupts),
                   std::nullopt },
        cache_id_(std::move(cache_id)), stream_(std::move(stream))
    {
        if (target.request_control_->active || (draft && draft->request_control_->active))
        {
            throw std::logic_error("Language model already has an active request");
        }
        if (draft)
        {
            request_.draft_interrupt.emplace(draft->request_control_->interrupts);
        }
    }

    void RequestScope::start()
    {
        const auto selection = target_.select_cache(cache_id_, draft_);
        try
        {
            target_.request_control_->streamer.begin_request(std::move(stream_));
        }
        catch (...)
        {
            if (selection.assigned_new_id)
            {
                target_.remove_cache(cache_id_, draft_);
            }
            throw;
        }
        target_.request_control_->active = &request_;
        if (draft_)
        {
            draft_->request_control_->active = &request_;
        }
        selection_ = selection;
    }

    void RequestScope::start_token_request()
    {
        throw_if_cancelled();
        start();
        set_image_identity({});
    }

    void RequestScope::set_image_identity(std::string identity)
    {
        if (draft_)
        {
            draft_->set_image_identity(identity);
        }
        target_.set_image_identity(std::move(identity));
    }

    void RequestScope::invalidate_prompt_reuse()
    {
        target_.invalidate_prompt_reuse();
        if (draft_)
        {
            draft_->invalidate_prompt_reuse();
        }
    }

    void RequestScope::throw_if_cancelled() const
    {
        if (is_cancelled())
        {
            throw RequestCancelledError("Request was interrupted");
        }
    }

    void RequestScope::finish(GenerationPerformanceResult* performance)
    {
        if (completed_)
        {
            return;
        }
        if (!selection_)
        {
            cancelled_at_finish_ = request_.is_cancelled();
            completed_           = true;
            return;
        }
        target_.request_control_->streamer.finish();
        const bool has_cache    = !target_.active_cache_->cached_token_ids.empty();
        cancelled_at_finish_    = request_.is_cancelled();
        const bool retain_cache = !cancelled_at_finish_ && has_cache;
        if (performance)
        {
            performance->cache_created = retain_cache && selection_->assigned_new_id;
            if (cancelled_at_finish_)
            {
                performance->cached_prompt_tokens = 0;
            }
        }
        close(retain_cache, cancelled_at_finish_);
        completed_ = true;
    }

    RequestScope::~RequestScope()
    {
        if (!selection_)
        {
            return;
        }
        MlaModelWithBuffer::discard_queue();
        // Preserve the original exception while releasing request callbacks.
        try
        {
            target_.request_control_->streamer.finish();
        }
        catch (...)
        {}
        close(false, true);
    }

    void RequestScope::close(bool retain_cache, bool invalidate_cache)
    {
        if (!retain_cache && selection_->assigned_new_id)
        {
            target_.remove_cache(cache_id_, draft_);
        }
        else if (invalidate_cache)
        {
            invalidate_prompt_reuse();
        }
        target_.workspace_->checkpoints  = {};
        target_.request_control_->active = nullptr;
        if (draft_)
        {
            draft_->request_control_->active = nullptr;
        }
        selection_.reset();
    }

} // namespace simaai::llima
