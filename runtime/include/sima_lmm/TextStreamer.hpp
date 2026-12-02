#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "GenerationTypes.hpp"
#include "Tokenizer.hpp"


namespace simaai::llima
{

    // Implement the simplified c++ version of the TextStreamer from Huggingface.
    // https://github.com/huggingface/transformers/blob/main/src/transformers/generation/streamers.py
    // It also implement extra features to accept TTFT, TPS information.


    enum class DecodeCallbackType : uint32_t
    {
        Ttft      = 1,
        Tps       = 2,
        CacheFull = 3,
        Stop      = 4
    };


    // Queued token or status event consumed by the streaming worker.
    struct DecodeCallbackData
    {
        DecodeCallbackType Type;
        uint32_t           TokenId;
        double             Duration;
        bool               FromDraft = false;
    };


    // Decodes queued tokens and delivers text and status callbacks on a worker thread.
    // Keeps request settings separate from defaults and waits for callbacks when finishing.
    class TextStreamer
    {
    public:

        // Per-request overrides for callbacks, preserved markers, reporting and streaming.
        struct RequestOptions
        {
            StreamCallbacks                Callbacks;
            std::optional<PreservedTokens> PreservedMarkers;
            std::optional<bool>            PerformanceSummary;
            bool                           Streaming = true;
        };

        // Defaults to writing text to stdout and printing a performance summary.
        explicit TextStreamer(
            Tokenizer*                         tokenizer_ptr,
            const std::optional<InfoCallback>& info_callback = std::nullopt,
            const std::optional<TextCallback>& text_callback = std::nullopt);
        ~TextStreamer();

        void Begin();
        void Begin(StreamCallbacks callbacks);
        void BeginRequest(RequestOptions options);
        void Finish();
        void Push(DecodeCallbackData data);
        void Push(DecodeCallbackType type, uint32_t token_id, double duration)
        {
            Push({ type, token_id, duration, false });
        }
        void Push(
            DecodeCallbackType type,
            uint32_t           token_id,
            double             duration,
            bool               from_draft)
        {
            Push({ type, token_id, duration, from_draft });
        }

        std::pair<InfoCallback, TextCallback> GetCallbacks()
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            return { m_Defaults.Info, m_Defaults.Text };
        }

        void SetInfoCallback(InfoCallback callback)
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            m_Defaults.Info = std::move(callback);
        }

        void SetTextCallback(TextCallback callback)
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            m_Defaults.Text = std::move(callback);
        }

        void SetPreservedTokenIds(
            std::vector<std::pair<uint32_t, std::string>> tokens);
        void SetPerformanceSummaryEnabled(bool enabled)
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            m_Defaults.PerformanceSummary = enabled;
        }

        void Put(uint32_t token_id, bool from_draft = false);
        void End();

        [[nodiscard]] bool IsEnabled() const { return m_IsEnabled; }
        void               Enable() { m_IsEnabled = true; }
        void               Disable() { m_IsEnabled = false; }
        void               WaitStreaming();

    private:

        void PopForever(const std::stop_token& thread_stop_token);
        // Resolved callbacks and output settings used as defaults or for the active request.
        struct Settings
        {
            InfoCallback                                  Info;
            TextCallback                                  Text;
            std::vector<std::pair<uint32_t, std::string>> PreservedMarkers;
            bool                                          PerformanceSummary = true;
        };
        // Tracks who owns completion, including explicit requests with streaming disabled.
        enum class RequestMode : uint8_t
        {
            Idle,
            Implicit,
            Explicit,
            Muted
        };
        void BeginLocked(RequestOptions options, RequestMode mode);
        void WaitForCompletion(bool owner);
        // Direct put/end callers are synchronous and use the current defaults.
        [[nodiscard]] const Settings& GetSettings() const { return m_IsStreaming ? m_Request : m_Defaults; }
        void                          OnFinalizedText(const std::string& text, bool stream_end = false);
        void                          FlushCachedText(bool stream_end = false);
        bool                          EndsWithChineseChar(const std::string& text);

        Tokenizer*            m_TokenizerPtr;
        std::vector<uint32_t> m_CachedTokenIds;
        uint32_t              m_PrintLen { 0 };
        std::atomic<bool>     m_IsEnabled; // Gate for starting streams and accepting events.
        // from_draft flag for the tokens currently buffered in
        // _cached_token_ids. Set when the buffer transitions from empty to
        // non-empty; used to color the next emit. put() force-flushes the
        // buffer when an incoming token's from_draft differs, so a single
        // emitted chunk is always all-draft or all-target.
        bool m_ChunkFromDraft = false;
        // Gate for ANSI green wrap on draft-accepted text. Read once at
        // construction from SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT; default off.
        bool m_HighlightDraftTokens = false;
        // Count of tokens accepted from the draft model this generation;
        // reported in end()'s stats and reset there.
        uint32_t m_DraftTokenCount = 0;

        double              m_TimeToFirstToken { -1 };
        std::vector<double> m_TimeToNextTokenVec;

        std::queue<DecodeCallbackData> m_Queue;
        bool                           m_CompletionQueued = true; // finish() queues an end event only when this is false.
        std::exception_ptr             m_CallbackError;
        std::mutex                     m_Mutex;
        std::condition_variable_any    m_Cv;

        Settings m_Defaults;
        Settings m_Request;
        // begin_request() selects Explicit or Muted. finish() returns the mode to Idle.
        // The worker clears _is_streaming after the end callback, independently of the mode.
        RequestMode       m_Mode        = RequestMode::Idle;
        std::atomic<bool> m_IsStreaming = false;
        std::jthread      m_PopThread;

        std::shared_ptr<spdlog::logger> m_Logger;
    };


} // namespace simaai::llima
