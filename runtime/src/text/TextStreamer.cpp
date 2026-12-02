#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <string_view>

#include <fmt/std.h>
#include <nlohmann/json.hpp>
#include <utility>

#include "TextStreamer.hpp"
#include "Utils.hpp"


namespace simaai::llima
{


    TextStreamer::TextStreamer(
        Tokenizer*                         tokenizer_ptr,
        const std::optional<InfoCallback>& info_callback,
        const std::optional<TextCallback>& text_callback) :
        m_TokenizerPtr(tokenizer_ptr),

        m_IsEnabled(true),

        m_Defaults {
            // Default info callback: do nothing.
            info_callback.value_or([](const std::string&, double) {}),
            // Default text callback: print to console. ANSI green wrap for
            // draft-accepted chunks when the highlight env var is set.
            text_callback.value_or(
                [this](const std::string& text, bool stream_end, bool from_draft) {
                    if (from_draft && m_HighlightDraftTokens && !text.empty())
                    {
                        std::cout << "\033[32m" << text << "\033[0m";
                    }
                    else
                    {
                        std::cout << text;
                    }
                    if (stream_end)
                    {
                        std::cout << '\n';
                    }
                    std::cout << std::flush;
                })
        },
        m_PopThread([this](const std::stop_token& token) { PopForever(token); })
    {
        auto llima_logger = spdlog::get("llima");
        m_Logger          = llima_logger ? llima_logger->clone("STREAM") : spdlog::default_logger();
        // Read the env var once per process — initialized on the first
        // TextStreamer construction, reused across subsequent instances (target
        // and draft) so the value isn't logged twice.
        static const bool Highlight = GetEnvFlag("SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT", false);
        m_HighlightDraftTokens      = Highlight;
    }


    TextStreamer::~TextStreamer()
    {
        m_PopThread.request_stop();
        m_Cv.notify_all();
        if (m_PopThread.joinable())
        {
            m_PopThread.join();
        }
    }

    void TextStreamer::BeginLocked(RequestOptions options, RequestMode mode)
    {
        auto& cb  = options.Callbacks;
        m_Request = {
            cb.Info ? std::move(*cb.Info) : m_Defaults.Info,
            cb.Text ? std::move(*cb.Text) : m_Defaults.Text,
            options.PreservedMarkers ? std::move(*options.PreservedMarkers) : m_Defaults.PreservedMarkers,
            options.PerformanceSummary.value_or(m_Defaults.PerformanceSummary)
        };
        const bool streaming = options.Streaming && m_IsEnabled;
        m_Mode               = streaming ? mode : RequestMode::Muted;
        m_CompletionQueued   = !streaming;
        m_IsStreaming.store(streaming);
    }

    void TextStreamer::Begin()
    {
        BeginRequest({});
    }

    void TextStreamer::Begin(StreamCallbacks callbacks)
    {
        BeginRequest({ std::move(callbacks) });
    }

    void TextStreamer::BeginRequest(RequestOptions options)
    {
        std::lock_guard lock(m_Mutex);
        if (m_Mode == RequestMode::Explicit || m_Mode == RequestMode::Muted || m_IsStreaming)
        {
            throw std::logic_error("Text streaming is already active");
        }
        if (m_CallbackError)
        {
            std::rethrow_exception(std::exchange(m_CallbackError, {}));
        }
        BeginLocked(std::move(options), RequestMode::Explicit);
    }

    void TextStreamer::Finish()
    {
        {
            std::lock_guard lock(m_Mutex);
            if (!m_CompletionQueued)
            {
                m_Queue.push({ DecodeCallbackType::Stop, 0, 0 });
                m_CompletionQueued = true;
                m_Cv.notify_one();
            }
        }
        WaitForCompletion(true);
    }

    void TextStreamer::WaitStreaming()
    {
        WaitForCompletion(false);
    }

    void TextStreamer::WaitForCompletion(bool owner)
    {
        m_IsStreaming.wait(true);
        Settings           completed;
        std::exception_ptr error;
        {
            std::lock_guard lock(m_Mutex);
            // An observer must not take the owning request's callback exception.
            const bool explicit_request = m_Mode == RequestMode::Explicit || m_Mode == RequestMode::Muted;
            if (m_IsStreaming || (explicit_request && !owner))
            {
                return;
            }
            completed = std::move(m_Request);
            error     = std::exchange(m_CallbackError, {});
            m_Mode    = RequestMode::Idle;
        }
        if (error)
        {
            std::rethrow_exception(error);
        }
    }

    void TextStreamer::Push(DecodeCallbackData data)
    {
        if (!m_IsEnabled)
        {
            return;
        }
        std::lock_guard lock(m_Mutex);
        if (m_Mode == RequestMode::Muted)
        {
            return;
        }
        if (m_CallbackError)
        {
            std::rethrow_exception(std::exchange(m_CallbackError, {}));
        }
        if (!m_IsStreaming)
        {
            if (m_Mode == RequestMode::Explicit)
            {
                return;
            }
            // Legacy standalone callers can push without beginning a request.
            BeginLocked({}, RequestMode::Implicit);
        }
        if (data.Type == DecodeCallbackType::Stop || data.Type == DecodeCallbackType::CacheFull)
        {
            m_CompletionQueued = true;
        }
        else if (data.Type == DecodeCallbackType::Ttft)
        {
            m_CompletionQueued = false;
        }
        m_Queue.push(data);
        m_Cv.notify_one();
    }


    void TextStreamer::PopForever(const std::stop_token& thread_stop_token)
    {
        while (!thread_stop_token.stop_requested())
        {
            std::unique_lock<std::mutex> lock(m_Mutex);
            auto                         success = m_Cv.wait(lock, thread_stop_token, [this] { return !m_Queue.empty(); });

            if (thread_stop_token.stop_requested() || !success)
            {
                return;
            }

            DecodeCallbackData data = m_Queue.front();
            m_Queue.pop();
            lock.unlock();

            std::exception_ptr error;
            const bool         completed = data.Type == DecodeCallbackType::Stop
                                   || data.Type == DecodeCallbackType::CacheFull;
            try
            {
                switch (data.Type)
                {
                    case DecodeCallbackType::Ttft:
                        Put(data.TokenId, data.FromDraft);
                        m_TimeToFirstToken = data.Duration;
                        m_Request.Info("ttft", data.Duration);
                        break;
                    case DecodeCallbackType::Tps:
                        Put(data.TokenId, data.FromDraft);
                        m_TimeToNextTokenVec.emplace_back(data.Duration);
                        m_Request.Info("tps", 1.0 / data.Duration);
                        break;
                    case DecodeCallbackType::CacheFull:
                        End();
                        m_Request.Info("FULL", 0.0);
                        m_Logger->info("Cache full. Please clear history.");
                        break;
                    case DecodeCallbackType::Stop:
                        End();
                        m_Request.Info("END", 0.0);
                        break;
                    default:
                        throw std::runtime_error(
                            fmt::format("Unsupported callback type: {}", static_cast<uint32_t>(data.Type)));
                }
            }
            catch (...)
            {
                error = std::current_exception();
                m_CachedTokenIds.clear();
                m_PrintLen         = 0;
                m_ChunkFromDraft   = false;
                m_DraftTokenCount  = 0;
                m_TimeToFirstToken = -1;
                m_TimeToNextTokenVec.clear();
            }
            if (completed || error)
            {
                lock.lock();
                if (error)
                {
                    m_CallbackError    = error;
                    m_Queue            = {};
                    m_CompletionQueued = true;
                }
                m_IsStreaming.store(false);
                m_IsStreaming.notify_all();
            }
        }
    }


    void TextStreamer::Put(uint32_t token_id, bool from_draft)
    {
        const auto& settings = GetSettings();
        // Preserve structural markers only while the current request needs them.
        if (!settings.PreservedMarkers.empty())
        {
            const auto preserved = std::find_if(
                settings.PreservedMarkers.begin(),
                settings.PreservedMarkers.end(),
                [token_id](const auto& token) { return token.first == token_id; });
            if (preserved != settings.PreservedMarkers.end())
            {
                FlushCachedText();
                if (from_draft)
                {
                    ++m_DraftTokenCount;
                }
                m_ChunkFromDraft = from_draft;
                OnFinalizedText(preserved->second);
                return;
            }
        }

        // If from_draft flips mid-cache, flush only at a complete UTF-8 boundary.
        // Byte-fallback tokenizers can represent one character with several token
        // IDs and decode an incomplete prefix as U+FFFD. Flushing that prefix
        // permanently corrupts the streamed text. A deferred mixed-origin chunk
        // is conservatively treated as target-originated.
        if (!m_CachedTokenIds.empty() && from_draft != m_ChunkFromDraft)
        {
            const auto                 cached_text           = m_TokenizerPtr->Decode(m_CachedTokenIds, true);
            constexpr std::string_view replacement_character = "\xEF\xBF\xBD";
            if (!cached_text.empty() && !cached_text.ends_with(replacement_character))
            {
                FlushCachedText();
            }
            else
            {
                m_ChunkFromDraft = false;
            }
        }
        if (m_CachedTokenIds.empty())
        {
            m_ChunkFromDraft = from_draft;
        }
        if (from_draft)
        {
            ++m_DraftTokenCount;
        }
        // Add the new token to the cache and decodes all token ids.
        m_CachedTokenIds.emplace_back(token_id);
        auto text = m_TokenizerPtr->Decode(m_CachedTokenIds, true);

        std::string printable_text;
        if (text.empty())
        {
            // No text. Nothing to be done.
            return;
        }
        else if (text.back() == '\n')
        {
            // New line. Flush the cache.
            printable_text = text.substr(m_PrintLen);
            m_CachedTokenIds.clear();
            m_PrintLen = 0;
        }
        else if (EndsWithChineseChar(text))
        {
            // CJK charactor or other emoji charactors. Print now.
            printable_text = text.substr(m_PrintLen);
            m_PrintLen += printable_text.length();
        }
        else
        {
            // Print until the last space.
            auto last_space_pos = text.rfind(' ');
            if (last_space_pos != std::string::npos && last_space_pos >= m_PrintLen)
            {
                printable_text = text.substr(m_PrintLen, last_space_pos - m_PrintLen + 1);
                m_PrintLen += printable_text.length();
            }
        }
        OnFinalizedText(printable_text);
    }


    void TextStreamer::End()
    {
        FlushCachedText(true);

        // Print generation stats.
        std::vector<std::string> messages;
        messages.emplace_back("");
        if (m_TimeToFirstToken < 0)
        {
            messages.emplace_back("Number of generated tokens: 0");
        }
        else if (!m_TimeToNextTokenVec.empty())
        {
            // Find min/max.
            auto [min_time_it, max_time_it] = std::ranges::minmax_element(m_TimeToNextTokenVec);
            auto max_tps                    = static_cast<double>(1) / *min_time_it;
            auto min_tps                    = static_cast<double>(1) / *max_time_it;

            // Calculate average.
            auto accum_time = std::accumulate(
                m_TimeToNextTokenVec.begin(),
                m_TimeToNextTokenVec.end(),
                0.0);
            auto avg_tps = static_cast<double>(m_TimeToNextTokenVec.size()) / accum_time;

            // Find median. Note that the vector is partially sorted after the nth_element.
            size_t mid_pos = m_TimeToNextTokenVec.size() / 2;
            std::nth_element(
                m_TimeToNextTokenVec.begin(),
                m_TimeToNextTokenVec.begin() + mid_pos,
                m_TimeToNextTokenVec.end());
            auto mid_tps        = static_cast<double>(1) / m_TimeToNextTokenVec[mid_pos];
            auto num_gen_tokens = m_TimeToNextTokenVec.size() + 1;
            messages.emplace_back(fmt::format("Number of generated tokens: {}", num_gen_tokens));
            if (m_DraftTokenCount > 0)
            {
                const double accept_rate = 100.0 * static_cast<double>(m_DraftTokenCount)
                                           / static_cast<double>(num_gen_tokens);
                messages.emplace_back(fmt::format(
                    "Number of tokens contributed by speculative decoding: {} ({:.2f}%)",
                    m_DraftTokenCount,
                    accept_rate));
            }
            messages.emplace_back(fmt::format("TTFT: {:.2f}s", m_TimeToFirstToken));
            messages.emplace_back(
                fmt::format(
                    "TPS: max={:.2f}, avg={:.2f}, mid={:.2f}, min={:.2f}",
                    max_tps,
                    avg_tps,
                    mid_tps,
                    min_tps));
        }
        else
        {
            messages.emplace_back("Number of generated tokens: 1");
            messages.emplace_back(fmt::format("TTFT: {:.2f}s", m_TimeToFirstToken));
        }

        for (const auto& message : messages)
        {
            m_Logger->info(message);
            if (GetSettings().PerformanceSummary)
            {
                std::cout << message << '\n';
            }
        }

        // Reset the stats.
        m_TimeToFirstToken = -1;
        m_TimeToNextTokenVec.clear();
        m_DraftTokenCount = 0;
    }

    void TextStreamer::SetPreservedTokenIds(
        std::vector<std::pair<uint32_t, std::string>> tokens)
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        m_Defaults.PreservedMarkers = std::move(tokens);
    }

    void TextStreamer::OnFinalizedText(const std::string& text, bool stream_end)
    {
        m_Logger->info("Finalized text: '{}'", text);
        // Pass the chunk-from-draft flag through; sinks decide how to render
        // (ANSI in the CLI default, HTML/metadata in web, ignored elsewhere).
        GetSettings().Text(text, stream_end, m_ChunkFromDraft);
    }

    void TextStreamer::FlushCachedText(bool stream_end)
    {
        std::string printable_text;
        if (!m_CachedTokenIds.empty())
        {
            auto text      = m_TokenizerPtr->Decode(m_CachedTokenIds, true);
            printable_text = text.substr(m_PrintLen);
            m_CachedTokenIds.clear();
            m_PrintLen = 0;
        }
        if (!printable_text.empty() || stream_end)
        {
            OnFinalizedText(printable_text, stream_end);
        }
    }


    bool TextStreamer::EndsWithChineseChar(const std::string& text)
    {
        // Empty string is not expected.
        assert(!text.empty());

        // Find the start of the last code point.
        int    start_pos = text.size() - 1;
        size_t num_bytes = 1;
        for (start_pos = text.size() - 1; start_pos >= 0; --start_pos, ++num_bytes)
        {
            if (static_cast<unsigned char>(text[start_pos] & 0xC0) != 0x80)
            {
                break;
            }
        }
        assert(num_bytes <= 4);

        // Construct the code point.
        const unsigned char* data = reinterpret_cast<const unsigned char*>(&text[start_pos]);
        uint32_t             cp;
        switch (num_bytes)
        {
            case 2:
                cp = ((data[0] & 0x1F) << 6) | (data[1] & 0x3F);
                break;
            case 3:
                cp = ((data[0] & 0x0F) << 12) | ((data[1] & 0x3F) << 6) | (data[2] & 0x3F);
                break;
            case 4:
                cp = (((data[0] & 0x07) << 18)
                      | ((data[1] & 0x3F) << 12)
                      | ((data[2] & 0x3F) << 6)
                      | (data[3] & 0x3F));
                break;
            default:
                return false;
        }

        return (
            (cp >= 0x4E00 && cp <= 0x9FFF)
            || (cp >= 0x3400 && cp <= 0x4DBF)
            || (cp >= 0x20000 && cp <= 0x2A6DF)
            || (cp >= 0x2A700 && cp <= 0x2B73F)
            || (cp >= 0x2B740 && cp <= 0x2B81F)
            || (cp >= 0x2B820 && cp <= 0x2CEAF)
            || (cp >= 0xF900 && cp <= 0xFAFF)
            || (cp >= 0x2F800 && cp <= 0x2FA1F));
    }
} // namespace simaai::llima
