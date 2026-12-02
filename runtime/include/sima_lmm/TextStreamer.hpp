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
        DecodeCallbackType type;
        uint32_t           token_id;
        double             duration;
        bool               from_draft = false;
    };


    // Decodes queued tokens and delivers text and status callbacks on a worker thread.
    // Keeps request settings separate from defaults and waits for callbacks when finishing.
    class TextStreamer
    {
    public:

        // Per-request overrides for callbacks, preserved markers, reporting and streaming.
        struct RequestOptions
        {
            StreamCallbacks                callbacks;
            std::optional<PreservedTokens> preserved_markers;
            std::optional<bool>            performance_summary;
            bool                           streaming = true;
        };

        // Defaults to writing text to stdout and printing a performance summary.
        explicit TextStreamer(
            Tokenizer*                         tokenizer_ptr,
            const std::optional<InfoCallback>& info_callback = std::nullopt,
            const std::optional<TextCallback>& text_callback = std::nullopt);
        ~TextStreamer();

        void begin();
        void begin(StreamCallbacks callbacks);
        void begin_request(RequestOptions options);
        void finish();
        void push(DecodeCallbackData data);
        void push(DecodeCallbackType type, uint32_t token_id, double duration)
        {
            push({ type, token_id, duration, false });
        }
        void push(
            DecodeCallbackType type,
            uint32_t           token_id,
            double             duration,
            bool               from_draft)
        {
            push({ type, token_id, duration, from_draft });
        }

        std::pair<InfoCallback, TextCallback> get_callbacks()
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return { defaults_.info, defaults_.text };
        }

        void set_info_callback(InfoCallback callback)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            defaults_.info = std::move(callback);
        }

        void set_text_callback(TextCallback callback)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            defaults_.text = std::move(callback);
        }

        void set_preserved_token_ids(
            std::vector<std::pair<uint32_t, std::string>> tokens);
        void set_performance_summary_enabled(bool enabled)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            defaults_.performance_summary = enabled;
        }

        void put(uint32_t token_id, bool from_draft = false);
        void end();

        [[nodiscard]] bool is_enabled() const { return is_enabled_; }
        void               enable() { is_enabled_ = true; }
        void               disable() { is_enabled_ = false; }
        void               wait_streaming();

    private:

        void pop_forever(const std::stop_token& thread_stop_token);
        // Resolved callbacks and output settings used as defaults or for the active request.
        struct Settings
        {
            InfoCallback                                  info;
            TextCallback                                  text;
            std::vector<std::pair<uint32_t, std::string>> preserved_markers;
            bool                                          performance_summary = true;
        };
        // Tracks who owns completion, including explicit requests with streaming disabled.
        enum class RequestMode : uint8_t
        {
            Idle,
            Implicit,
            Explicit,
            Muted
        };
        void begin_locked(RequestOptions options, RequestMode mode);
        void wait_for_completion(bool owner);
        // Direct put/end callers are synchronous and use the current defaults.
        [[nodiscard]] const Settings& get_settings() const { return is_streaming_ ? request_ : defaults_; }
        void                          on_finalized_text(const std::string& text, bool stream_end = false);
        void                          flush_cached_text(bool stream_end = false);
        bool                          ends_with_chinese_char(const std::string& text);

        Tokenizer*            tokenizer_ptr_;
        std::vector<uint32_t> cached_token_ids_;
        uint32_t              print_len_ { 0 };
        std::atomic<bool>     is_enabled_; // Gate for starting streams and accepting events.
        // from_draft flag for the tokens currently buffered in
        // cached_token_ids_. Set when the buffer transitions from empty to
        // non-empty; used to color the next emit. Put() force-flushes the
        // buffer when an incoming token's from_draft differs, so a single
        // emitted chunk is always all-draft or all-target.
        bool chunk_from_draft_ = false;
        // Gate for ANSI green wrap on draft-accepted text. Read once at
        // construction from SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT; default off.
        bool highlight_draft_tokens_ = false;
        // Count of tokens accepted from the draft model this generation;
        // reported in End()'s stats and reset there.
        uint32_t draft_token_count_ = 0;

        double              time_to_first_token_ { -1 };
        std::vector<double> time_to_next_token_vec_;

        std::queue<DecodeCallbackData> queue_;
        bool                           completion_queued_ = true; // Finish() queues an end event only when this is false.
        std::exception_ptr             callback_error_;
        std::mutex                     mutex_;
        std::condition_variable_any    cv_;

        Settings defaults_;
        Settings request_;
        // BeginRequest() selects Explicit or Muted. Finish() returns the mode to Idle.
        // The worker clears is_streaming_ after the end callback, independently of the mode.
        RequestMode       mode_         = RequestMode::Idle;
        std::atomic<bool> is_streaming_ = false;
        std::jthread      pop_thread_;

        std::shared_ptr<spdlog::logger> logger_;
    };


} // namespace simaai::llima
