#include "language/RequestScope.hpp"

namespace simaai::llima
{

    RequestScope::RequestScope(LanguageModel& target, LanguageModel* draft, TextStreamer::RequestOptions stream, std::stop_token stop, std::optional<std::set<uint32_t>> stop_ids, std::optional<std::string> cache_id) :
        m_Target(target), m_Draft(draft),
        m_Request { { stop_ids ? std::move(*stop_ids) : target.m_RequestControl->Defaults.StopTokenIds,
                      target.m_RequestControl->Defaults.MaxNumTokens },
                    std::move(stop),
                    RequestState::Interrupt(target.m_RequestControl->Interrupts),
                    std::nullopt },
        m_CacheId(std::move(cache_id)), m_Stream(std::move(stream))
    {
        if (target.m_RequestControl->Active || (draft && draft->m_RequestControl->Active))
        {
            throw std::logic_error("Language model already has an active request");
        }
        if (draft)
        {
            m_Request.DraftInterrupt.emplace(draft->m_RequestControl->Interrupts);
        }
    }

    void RequestScope::Start()
    {
        const auto selection = m_Target.SelectCache(m_CacheId, m_Draft);
        try
        {
            m_Target.m_RequestControl->Streamer.BeginRequest(std::move(m_Stream));
        }
        catch (...)
        {
            if (selection.AssignedNewId)
            {
                m_Target.RemoveCache(m_CacheId, m_Draft);
            }
            throw;
        }
        m_Target.m_RequestControl->Active = &m_Request;
        if (m_Draft)
        {
            m_Draft->m_RequestControl->Active = &m_Request;
        }
        m_Selection = selection;
    }

    void RequestScope::StartTokenRequest()
    {
        ThrowIfCancelled();
        Start();
        SetImageIdentity({});
    }

    void RequestScope::SetImageIdentity(std::string identity)
    {
        if (m_Draft)
        {
            m_Draft->SetImageIdentity(identity);
        }
        m_Target.SetImageIdentity(std::move(identity));
    }

    void RequestScope::InvalidatePromptReuse()
    {
        m_Target.InvalidatePromptReuse();
        if (m_Draft)
        {
            m_Draft->InvalidatePromptReuse();
        }
    }

    void RequestScope::ThrowIfCancelled() const
    {
        if (IsCancelled())
        {
            throw RequestCancelledError("Request was interrupted");
        }
    }

    void RequestScope::Finish(GenerationPerformanceResult* performance)
    {
        if (m_Completed)
        {
            return;
        }
        if (!m_Selection)
        {
            m_CancelledAtFinish = m_Request.IsCancelled();
            m_Completed         = true;
            return;
        }
        m_Target.m_RequestControl->Streamer.Finish();
        const bool has_cache    = !m_Target.m_ActiveCache->CachedTokenIds.empty();
        m_CancelledAtFinish     = m_Request.IsCancelled();
        const bool retain_cache = !m_CancelledAtFinish && has_cache;
        if (performance)
        {
            performance->CacheCreated = retain_cache && m_Selection->AssignedNewId;
            if (m_CancelledAtFinish)
            {
                performance->CachedPromptTokens = 0;
            }
        }
        Close(retain_cache, m_CancelledAtFinish);
        m_Completed = true;
    }

    RequestScope::~RequestScope()
    {
        if (!m_Selection)
        {
            return;
        }
        MlaModelWithBuffer::DiscardQueue();
        // Preserve the original exception while releasing request callbacks.
        try
        {
            m_Target.m_RequestControl->Streamer.Finish();
        }
        catch (...)
        {}
        Close(false, true);
    }

    void RequestScope::Close(bool retain_cache, bool invalidate_cache)
    {
        if (!retain_cache && m_Selection->AssignedNewId)
        {
            m_Target.RemoveCache(m_CacheId, m_Draft);
        }
        else if (invalidate_cache)
        {
            InvalidatePromptReuse();
        }
        m_Target.m_Workspace->Checkpoints = {};
        m_Target.m_RequestControl->Active = nullptr;
        if (m_Draft)
        {
            m_Draft->m_RequestControl->Active = nullptr;
        }
        m_Selection.reset();
    }

} // namespace simaai::llima
