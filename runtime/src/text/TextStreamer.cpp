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
        tokenizer_ptr_(tokenizer_ptr),

        is_enabled_(true),

        defaults_ {
            // Default info callback: do nothing.
            info_callback.value_or([](const std::string&, double) {}),
            // Default text callback: print to console. ANSI green wrap for
            // draft-accepted chunks when the highlight env var is set.
            text_callback.value_or(
                [this](const std::string& text, bool stream_end, bool from_draft) {
                    if (from_draft && highlight_draft_tokens_ && !text.empty())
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
        pop_thread_([this](const std::stop_token& token) { pop_forever(token); })
    {
        logger_ = make_component_logger("STREAM");
        // Read the env var once per process — initialized on the first
        // TextStreamer construction, reused across subsequent instances (target
        // and draft) so the value isn't logged twice.
        static const bool Highlight = get_env_flag("SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT", false);
        highlight_draft_tokens_     = Highlight;
    }


    TextStreamer::~TextStreamer()
    {
        pop_thread_.request_stop();
        cv_.notify_all();
        if (pop_thread_.joinable())
        {
            pop_thread_.join();
        }
    }

    void TextStreamer::begin_locked(RequestOptions options, RequestMode mode)
    {
        auto& cb = options.callbacks;
        request_ = {
            cb.info ? std::move(*cb.info) : defaults_.info,
            cb.text ? std::move(*cb.text) : defaults_.text,
            options.preserved_markers ? std::move(*options.preserved_markers) : defaults_.preserved_markers,
            options.performance_summary.value_or(defaults_.performance_summary)
        };
        const bool streaming = options.streaming && is_enabled_;
        mode_                = streaming ? mode : RequestMode::Muted;
        completion_queued_   = !streaming;
        is_streaming_.store(streaming);
    }

    void TextStreamer::begin()
    {
        begin_request({});
    }

    void TextStreamer::begin(StreamCallbacks callbacks)
    {
        begin_request({ std::move(callbacks) });
    }

    void TextStreamer::begin_request(RequestOptions options)
    {
        std::lock_guard lock(mutex_);
        if (mode_ == RequestMode::Explicit || mode_ == RequestMode::Muted || is_streaming_)
        {
            throw std::logic_error("Text streaming is already active");
        }
        if (callback_error_)
        {
            std::rethrow_exception(std::exchange(callback_error_, {}));
        }
        begin_locked(std::move(options), RequestMode::Explicit);
    }

    void TextStreamer::finish()
    {
        {
            std::lock_guard lock(mutex_);
            if (!completion_queued_)
            {
                queue_.push({ DecodeCallbackType::Stop, 0, 0 });
                completion_queued_ = true;
                cv_.notify_one();
            }
        }
        wait_for_completion(true);
    }

    void TextStreamer::wait_streaming()
    {
        wait_for_completion(false);
    }

    void TextStreamer::wait_for_completion(bool owner)
    {
        is_streaming_.wait(true);
        Settings           completed;
        std::exception_ptr error;
        {
            std::lock_guard lock(mutex_);
            // An observer must not take the owning request's callback exception.
            const bool explicit_request = mode_ == RequestMode::Explicit || mode_ == RequestMode::Muted;
            if (is_streaming_ || (explicit_request && !owner))
            {
                return;
            }
            completed = std::move(request_);
            error     = std::exchange(callback_error_, {});
            mode_     = RequestMode::Idle;
        }
        if (error)
        {
            std::rethrow_exception(error);
        }
    }

    void TextStreamer::push(DecodeCallbackData data)
    {
        if (!is_enabled_)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        if (mode_ == RequestMode::Muted)
        {
            return;
        }
        if (callback_error_)
        {
            std::rethrow_exception(std::exchange(callback_error_, {}));
        }
        if (!is_streaming_)
        {
            if (mode_ == RequestMode::Explicit)
            {
                return;
            }
            // Legacy standalone callers can push without beginning a request.
            begin_locked({}, RequestMode::Implicit);
        }
        if (data.type == DecodeCallbackType::Stop || data.type == DecodeCallbackType::CacheFull)
        {
            completion_queued_ = true;
        }
        else if (data.type == DecodeCallbackType::Ttft)
        {
            completion_queued_ = false;
        }
        queue_.push(data);
        cv_.notify_one();
    }


    void TextStreamer::pop_forever(const std::stop_token& thread_stop_token)
    {
        while (!thread_stop_token.stop_requested())
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto                         success = cv_.wait(lock, thread_stop_token, [this] { return !queue_.empty(); });

            if (thread_stop_token.stop_requested() || !success)
            {
                return;
            }

            DecodeCallbackData data = queue_.front();
            queue_.pop();
            lock.unlock();

            std::exception_ptr error;
            const bool         completed = data.type == DecodeCallbackType::Stop
                                   || data.type == DecodeCallbackType::CacheFull;
            try
            {
                switch (data.type)
                {
                    case DecodeCallbackType::Ttft:
                        put(data.token_id, data.from_draft);
                        time_to_first_token_ = data.duration;
                        request_.info("ttft", data.duration);
                        break;
                    case DecodeCallbackType::Tps:
                        put(data.token_id, data.from_draft);
                        time_to_next_token_vec_.emplace_back(data.duration);
                        request_.info("tps", 1.0 / data.duration);
                        break;
                    case DecodeCallbackType::CacheFull:
                        end();
                        request_.info("FULL", 0.0);
                        logger_->info("Cache full. Please clear history.");
                        break;
                    case DecodeCallbackType::Stop:
                        end();
                        request_.info("END", 0.0);
                        break;
                    default:
                        throw std::runtime_error(
                            fmt::format("Unsupported callback type: {}", static_cast<uint32_t>(data.type)));
                }
            }
            catch (...)
            {
                error = std::current_exception();
                cached_token_ids_.clear();
                print_len_           = 0;
                chunk_from_draft_    = false;
                draft_token_count_   = 0;
                time_to_first_token_ = -1;
                time_to_next_token_vec_.clear();
            }
            if (completed || error)
            {
                lock.lock();
                if (error)
                {
                    callback_error_    = error;
                    queue_             = {};
                    completion_queued_ = true;
                }
                is_streaming_.store(false);
                is_streaming_.notify_all();
            }
        }
    }


    void TextStreamer::put(uint32_t token_id, bool from_draft)
    {
        const auto& settings = get_settings();
        // Preserve structural markers only while the current request needs them.
        if (!settings.preserved_markers.empty())
        {
            const auto preserved = std::find_if(
                settings.preserved_markers.begin(),
                settings.preserved_markers.end(),
                [token_id](const auto& token) { return token.first == token_id; });
            if (preserved != settings.preserved_markers.end())
            {
                flush_cached_text();
                if (from_draft)
                {
                    ++draft_token_count_;
                }
                chunk_from_draft_ = from_draft;
                on_finalized_text(preserved->second);
                return;
            }
        }

        // If from_draft flips mid-cache, flush only at a complete UTF-8 boundary.
        // Byte-fallback tokenizers can represent one character with several token
        // IDs and decode an incomplete prefix as U+FFFD. Flushing that prefix
        // permanently corrupts the streamed text. A deferred mixed-origin chunk
        // is conservatively treated as target-originated.
        if (!cached_token_ids_.empty() && from_draft != chunk_from_draft_)
        {
            const auto                 cached_text           = tokenizer_ptr_->decode(cached_token_ids_, true);
            constexpr std::string_view replacement_character = "\xEF\xBF\xBD";
            if (!cached_text.empty() && !cached_text.ends_with(replacement_character))
            {
                flush_cached_text();
            }
            else
            {
                chunk_from_draft_ = false;
            }
        }
        if (cached_token_ids_.empty())
        {
            chunk_from_draft_ = from_draft;
        }
        if (from_draft)
        {
            ++draft_token_count_;
        }
        // Add the new token to the cache and decodes all token ids.
        cached_token_ids_.emplace_back(token_id);
        auto text = tokenizer_ptr_->decode(cached_token_ids_, true);

        std::string printable_text;
        if (text.empty())
        {
            // No text. Nothing to be done.
            return;
        }
        else if (text.back() == '\n')
        {
            // New line. Flush the cache.
            printable_text = text.substr(print_len_);
            cached_token_ids_.clear();
            print_len_ = 0;
        }
        else if (ends_with_chinese_char(text))
        {
            // CJK charactor or other emoji charactors. Print now.
            printable_text = text.substr(print_len_);
            print_len_ += printable_text.length();
        }
        else
        {
            // Print until the last space.
            auto last_space_pos = text.rfind(' ');
            if (last_space_pos != std::string::npos && last_space_pos >= print_len_)
            {
                printable_text = text.substr(print_len_, last_space_pos - print_len_ + 1);
                print_len_ += printable_text.length();
            }
        }
        on_finalized_text(printable_text);
    }


    void TextStreamer::end()
    {
        flush_cached_text(true);

        // Print generation stats.
        std::vector<std::string> messages;
        messages.emplace_back("");
        if (time_to_first_token_ < 0)
        {
            messages.emplace_back("Number of generated tokens: 0");
        }
        else if (!time_to_next_token_vec_.empty())
        {
            // Find min/max.
            auto [min_time_it, max_time_it] = std::ranges::minmax_element(time_to_next_token_vec_);
            auto max_tps                    = static_cast<double>(1) / *min_time_it;
            auto min_tps                    = static_cast<double>(1) / *max_time_it;

            // Calculate average.
            auto accum_time = std::accumulate(
                time_to_next_token_vec_.begin(),
                time_to_next_token_vec_.end(),
                0.0);
            auto avg_tps = static_cast<double>(time_to_next_token_vec_.size()) / accum_time;

            // Find median. Note that the vector is partially sorted after the nth_element.
            size_t mid_pos = time_to_next_token_vec_.size() / 2;
            std::nth_element(
                time_to_next_token_vec_.begin(),
                time_to_next_token_vec_.begin() + mid_pos,
                time_to_next_token_vec_.end());
            auto mid_tps        = static_cast<double>(1) / time_to_next_token_vec_[mid_pos];
            auto num_gen_tokens = time_to_next_token_vec_.size() + 1;
            messages.emplace_back(fmt::format("Number of generated tokens: {}", num_gen_tokens));
            if (draft_token_count_ > 0)
            {
                const double accept_rate = 100.0 * static_cast<double>(draft_token_count_)
                                           / static_cast<double>(num_gen_tokens);
                messages.emplace_back(fmt::format(
                    "Number of tokens contributed by speculative decoding: {} ({:.2f}%)",
                    draft_token_count_,
                    accept_rate));
            }
            messages.emplace_back(fmt::format("TTFT: {:.2f}s", time_to_first_token_));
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
            messages.emplace_back(fmt::format("TTFT: {:.2f}s", time_to_first_token_));
        }

        for (const auto& message : messages)
        {
            logger_->info(message);
            if (get_settings().performance_summary)
            {
                std::cout << message << '\n';
            }
        }

        // Reset the stats.
        time_to_first_token_ = -1;
        time_to_next_token_vec_.clear();
        draft_token_count_ = 0;
    }

    void TextStreamer::set_preserved_token_ids(
        std::vector<std::pair<uint32_t, std::string>> tokens)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        defaults_.preserved_markers = std::move(tokens);
    }

    void TextStreamer::on_finalized_text(const std::string& text, bool stream_end)
    {
        logger_->info("Finalized text: '{}'", text);
        // Pass the chunk-from-draft flag through; sinks decide how to render
        // (ANSI in the CLI default, HTML/metadata in web, ignored elsewhere).
        get_settings().text(text, stream_end, chunk_from_draft_);
    }

    void TextStreamer::flush_cached_text(bool stream_end)
    {
        std::string printable_text;
        if (!cached_token_ids_.empty())
        {
            auto text      = tokenizer_ptr_->decode(cached_token_ids_, true);
            printable_text = text.substr(print_len_);
            cached_token_ids_.clear();
            print_len_ = 0;
        }
        if (!printable_text.empty() || stream_end)
        {
            on_finalized_text(printable_text, stream_end);
        }
    }


    bool TextStreamer::ends_with_chinese_char(const std::string& text)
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
