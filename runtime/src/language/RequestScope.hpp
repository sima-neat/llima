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
        void start();
        void start_token_request();
        void set_image_identity(std::string identity);
        void invalidate_prompt_reuse();
        // Wait for callbacks before recording the final cancellation state.
        void                         finish(GenerationPerformanceResult* performance = nullptr);
        void                         throw_if_cancelled() const;
        [[nodiscard]] bool           is_cancelled() const { return completed_ ? cancelled_at_finish_ : request_.is_cancelled(); }
        [[nodiscard]] bool           is_length_limit_reached() const { return request_.length_limit_reached; }
        [[nodiscard]] LanguageModel* get_draft() const { return draft_; }

    private:

        void close(bool retain_cache, bool invalidate_cache);

        LanguageModel&                       target_;
        LanguageModel*                       draft_;
        RequestState                         request_;
        std::optional<std::string>           cache_id_;
        TextStreamer::RequestOptions         stream_;
        std::optional<CacheSlots::Selection> selection_;
        bool                                 completed_           = false;
        bool                                 cancelled_at_finish_ = false;
    };

} // namespace simaai::llima
