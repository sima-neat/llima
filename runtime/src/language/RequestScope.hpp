#pragma once

#include "language/LanguageModelState.hpp"

namespace simaai::llima
{

    // Owns cancellation, streaming, and cleanup for one language operation.
    // The caller must keep the target and optional draft alive and prevent concurrent use.
    class RequestScope
    {
    public:

        explicit RequestScope(LanguageModel& target, LanguageModel* draft = nullptr, TextStreamer::RequestOptions stream = {}, std::stop_token stop = {}, std::optional<std::set<uint32_t>> stop_ids = std::nullopt, std::optional<std::string> cache_id = std::nullopt);
        ~RequestScope();
        RequestScope(const RequestScope&)            = delete;
        RequestScope& operator=(const RequestScope&) = delete;

        // Select the cache and start execution after validating inputs.
        void Start();
        void StartTokenRequest();
        void SetImageIdentity(std::string identity);
        void InvalidatePromptReuse();
        // Wait for callbacks before recording the final cancellation state.
        void                         Finish(GenerationPerformanceResult* performance = nullptr);
        void                         ThrowIfCancelled() const;
        [[nodiscard]] bool           IsCancelled() const { return m_Completed ? m_CancelledAtFinish : m_Request.IsCancelled(); }
        [[nodiscard]] bool           IsLengthLimitReached() const { return m_Request.LengthLimitReached; }
        [[nodiscard]] LanguageModel* GetDraft() const { return m_Draft; }

    private:

        void Close(bool retain_cache, bool invalidate_cache);

        LanguageModel&                       m_Target;
        LanguageModel*                       m_Draft;
        RequestState                         m_Request;
        std::optional<std::string>           m_CacheId;
        TextStreamer::RequestOptions         m_Stream;
        std::optional<CacheSlots::Selection> m_Selection;
        bool                                 m_Completed         = false;
        bool                                 m_CancelledAtFinish = false;
    };

} // namespace simaai::llima
