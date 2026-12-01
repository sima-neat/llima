#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <string_view>

#include <fmt/std.h>
#include <nlohmann/json.hpp>

#include "text_streamer.hpp"
#include "utils.hpp"

namespace simaai {
namespace llima {


TextStreamer::TextStreamer(
    Tokenizer* tokenizer_ptr,
    std::optional<InfoCallback> info_callback,
    std::optional<TextCallback> text_callback
) : _tokenizer_ptr(tokenizer_ptr),
    _print_len(0),
    _is_enabled(true),
    _time_to_first_token(-1),
    _defaults{
    // Default info callback: do nothing.
    info_callback.value_or([](const std::string&, double) {}),
    // Default text callback: print to console. ANSI green wrap for
    // draft-accepted chunks when the highlight env var is set.
    text_callback.value_or(
        [this](const std::string& text, bool stream_end, bool from_draft) {
            if (from_draft && _highlight_draft_tokens && !text.empty()) {
                std::cout << "\033[32m" << text << "\033[0m";
            } else {
                std::cout << text;
            }
            if (stream_end) {
                std::cout << std::endl;
            }
            std::cout << std::flush;
        }
    )},
    _pop_thread([this](std::stop_token token) { pop_forever(token); })
{
    auto llima_logger = spdlog::get("llima");
    _logger = llima_logger? llima_logger->clone("STREAM") : spdlog::default_logger();
    // Read the env var once per process — initialized on the first
    // TextStreamer construction, reused across subsequent instances (target
    // and draft) so the value isn't logged twice.
    static const bool highlight = get_env_var("SIMA_LLIMA_ENABLE_DRAFT_HIGHLIGHT", false);
    _highlight_draft_tokens = highlight;
}


TextStreamer::~TextStreamer() {
    _pop_thread.request_stop();
    _cv.notify_all();
    if (_pop_thread.joinable()) _pop_thread.join();
}

void TextStreamer::_begin_locked(RequestOptions options, RequestMode mode) {
    auto& cb = options.callbacks;
    _request = {
        cb.info ? std::move(*cb.info) : _defaults.info,
        cb.text ? std::move(*cb.text) : _defaults.text,
        options.preserved_tokens ? std::move(*options.preserved_tokens) : _defaults.preserved_tokens,
        options.performance_summary.value_or(_defaults.performance_summary)
    };
    const bool streaming = options.streaming && _is_enabled;
    _mode = streaming ? mode : RequestMode::Muted;
    _completion_queued = !streaming;
    _is_streaming.store(streaming);
}

void TextStreamer::begin() { begin_request({}); }

void TextStreamer::begin(StreamCallbacks callbacks) {
    begin_request({std::move(callbacks)});
}

void TextStreamer::begin_request(RequestOptions options) {
    std::lock_guard lock(_mutex);
    if (_mode == RequestMode::Explicit || _mode == RequestMode::Muted || _is_streaming)
        throw std::logic_error("Text streaming is already active");
    if (_callback_error)
        std::rethrow_exception(std::exchange(_callback_error, {}));
    _begin_locked(std::move(options), RequestMode::Explicit);
}

void TextStreamer::finish() { _finish_request(); }

InfoCallback TextStreamer::_finish_request() {
    {
        std::lock_guard lock(_mutex);
        if (!_completion_queued) {
            _queue.push({DecodeCallbackType::STOP, 0, 0});
            _completion_queued = true;
            _cv.notify_one();
        }
    }
    return _wait_for_completion(true);
}

void TextStreamer::wait_streaming() { _wait_for_completion(false); }

InfoCallback TextStreamer::_wait_for_completion(bool owner) {
    _is_streaming.wait(true);
    Settings completed;
    std::exception_ptr error;
    bool deliver_info = false;
    {
        std::lock_guard lock(_mutex);
        // An observer must not take the owning request's callback exception.
        const bool explicit_request = _mode == RequestMode::Explicit || _mode == RequestMode::Muted;
        if (_is_streaming || (explicit_request && !owner)) return {};
        completed = std::move(_request);
        error = std::exchange(_callback_error, {});
        deliver_info = owner && _mode != RequestMode::Muted;
        _mode = RequestMode::Idle;
    }
    if (error) std::rethrow_exception(error);
    return deliver_info ? std::move(completed.info) : InfoCallback{};
}

void TextStreamer::push(DecodeCallbackData data) {
    if (!_is_enabled) return;
    std::lock_guard lock(_mutex);
    if (_mode == RequestMode::Muted) return;
    if (_callback_error) std::rethrow_exception(std::exchange(_callback_error, {}));
    if (!_is_streaming) {
        if (_mode == RequestMode::Explicit) return;
        // Legacy standalone callers can push without beginning a request.
        _begin_locked({}, RequestMode::Implicit);
    }
    if (data.type == DecodeCallbackType::STOP || data.type == DecodeCallbackType::CACHE_FULL) {
        _completion_queued = true;
    } else if (data.type == DecodeCallbackType::TTFT) {
        _completion_queued = false;
    }
    _queue.push(std::move(data));
    _cv.notify_one();
}


void TextStreamer::pop_forever(std::stop_token thread_stop_token) {
    while (!thread_stop_token.stop_requested()) {
        std::unique_lock<std::mutex> lock(_mutex);
        auto success = _cv.wait(lock, thread_stop_token, [this] { return !_queue.empty(); });

        if (thread_stop_token.stop_requested() || !success)
            return;

        DecodeCallbackData data = std::move(_queue.front());
        _queue.pop();
        lock.unlock();

        std::exception_ptr error;
        const bool completed = data.type == DecodeCallbackType::STOP
                            || data.type == DecodeCallbackType::CACHE_FULL;
        try {
            switch (data.type) {
                case DecodeCallbackType::TTFT:
                    put(data.token_id, data.from_draft);
                    _time_to_first_token = data.duration;
                    _request.info("ttft", data.duration);
                    break;
                case DecodeCallbackType::TPS:
                    put(data.token_id, data.from_draft);
                    _time_to_next_token_vec.emplace_back(data.duration);
                    _request.info("tps", 1.0 / data.duration);
                    break;
                case DecodeCallbackType::CACHE_FULL:
                    end();
                    _request.info("FULL", 0.0);
                    _logger->info("Cache full. Please clear history.");
                    break;
                case DecodeCallbackType::STOP:
                    end();
                    _request.info("END", 0.0);
                    break;
                default:
                    throw std::runtime_error(
                        fmt::format("Unsupported callback type: {}", static_cast<uint32_t>(data.type))
                    );
            }
        } catch (...) {
            error = std::current_exception();
            _cached_token_ids.clear();
            _print_len = 0;
            _chunk_from_draft = false;
            _draft_token_count = 0;
            _time_to_first_token = -1;
            _time_to_next_token_vec.clear();
        }
        if (completed || error) {
            lock.lock();
            if (error) {
                _callback_error = error;
                _queue = {};
                _completion_queued = true;
            }
            _is_streaming.store(false);
            _is_streaming.notify_all();
        }
    }
}


void TextStreamer::put(uint32_t token_id, bool from_draft) {
    const auto& settings = _settings();
    // Preserve structural markers only while the current request needs them.
    if (!settings.preserved_tokens.empty()) {
        const auto preserved = std::find_if(
            settings.preserved_tokens.begin(), settings.preserved_tokens.end(),
            [token_id](const auto& token) { return token.first == token_id; }
        );
        if (preserved != settings.preserved_tokens.end()) {
            _flush_cached_text();
            if (from_draft) {
                ++_draft_token_count;
            }
            _chunk_from_draft = from_draft;
            _on_finalized_text(preserved->second);
            return;
        }
    }

    // If from_draft flips mid-cache, flush only at a complete UTF-8 boundary.
    // Byte-fallback tokenizers can represent one character with several token
    // IDs and decode an incomplete prefix as U+FFFD. Flushing that prefix
    // permanently corrupts the streamed text. A deferred mixed-origin chunk
    // is conservatively treated as target-originated.
    if (!_cached_token_ids.empty() && from_draft != _chunk_from_draft) {
        const auto cached_text = _tokenizer_ptr->decode(_cached_token_ids, true);
        constexpr std::string_view replacement_character = "\xEF\xBF\xBD";
        if (!cached_text.empty() && !cached_text.ends_with(replacement_character)) {
            _flush_cached_text();
        } else {
            _chunk_from_draft = false;
        }
    }
    if (_cached_token_ids.empty()) {
        _chunk_from_draft = from_draft;
    }
    if (from_draft) {
        ++_draft_token_count;
    }
    // Add the new token to the cache and decodes all token ids.
    _cached_token_ids.emplace_back(token_id);
    auto text = _tokenizer_ptr->decode(_cached_token_ids, true);

    std::string printable_text;
    if (text.empty()) {
        // No text. Nothing to be done.
        return;
    } else if (text.back() == '\n') {
        // New line. Flush the cache.
        printable_text = text.substr(_print_len);
        _cached_token_ids.clear();
        _print_len = 0;
    } else if (_ends_with_chinese_char(text)) {
        // CJK charactor or other emoji charactors. Print now.
        printable_text = text.substr(_print_len);
        _print_len += printable_text.length();
    } else {
        // Print until the last space.
        auto last_space_pos = text.rfind(' ');
        if (last_space_pos != std::string::npos && last_space_pos >= _print_len) {
            printable_text = text.substr(_print_len, last_space_pos - _print_len + 1);
            _print_len += printable_text.length();
        }
    }
    _on_finalized_text(printable_text);
}


void TextStreamer::end() {
    _flush_cached_text(true);

    // Print generation stats.
    std::vector<std::string> messages;
    messages.emplace_back("");
    if (_time_to_first_token < 0) {
        messages.emplace_back("Number of generated tokens: 0");
    } else if (_time_to_next_token_vec.size()) {
        // Find min/max.
        auto [min_time_it, max_time_it] = std::ranges::minmax_element(_time_to_next_token_vec);
        auto max_tps = static_cast<double>(1) / *min_time_it;
        auto min_tps = static_cast<double>(1) / *max_time_it;

        // Calculate average.
        auto accum_time = std::accumulate(
            _time_to_next_token_vec.begin(), _time_to_next_token_vec.end(), 0.0
        );
        auto avg_tps = static_cast<double>(_time_to_next_token_vec.size()) / accum_time;

        // Find median. Note that the vector is partially sorted after the nth_element.
        size_t mid_pos = _time_to_next_token_vec.size() / 2;
        std::nth_element(
            _time_to_next_token_vec.begin(),
            _time_to_next_token_vec.begin() + mid_pos,
            _time_to_next_token_vec.end()
        );
        auto mid_tps = static_cast<double>(1) / _time_to_next_token_vec[mid_pos];
        auto num_gen_tokens = _time_to_next_token_vec.size() + 1;
        messages.emplace_back(fmt::format("Number of generated tokens: {}", num_gen_tokens));
        if (_draft_token_count > 0) {
            const double accept_rate = 100.0 * static_cast<double>(_draft_token_count)
                                     / static_cast<double>(num_gen_tokens);
            messages.emplace_back(fmt::format(
                "Number of tokens contributed by speculative decoding: {} ({:.2f}%)",
                _draft_token_count, accept_rate
            ));
        }
        messages.emplace_back(fmt::format("TTFT: {:.2f}s", _time_to_first_token));
        messages.emplace_back(
            fmt::format(
                "TPS: max={:.2f}, avg={:.2f}, mid={:.2f}, min={:.2f}", max_tps, avg_tps, mid_tps,
                min_tps
            )
        );
    } else {
        messages.emplace_back("Number of generated tokens: 1");
        messages.emplace_back(fmt::format("TTFT: {:.2f}s", _time_to_first_token));
    }

    for (const auto& message: messages) {
        _logger->info(message);
        if (_settings().performance_summary) {
            std::cout << message << std::endl;
        }
    }

    // Reset the stats.
    _time_to_first_token = -1;
    _time_to_next_token_vec.clear();
    _draft_token_count = 0;
}

void TextStreamer::set_preserved_token_ids(
    std::vector<std::pair<uint32_t, std::string>> tokens
) {
    std::lock_guard<std::mutex> lock(_mutex);
    _defaults.preserved_tokens = std::move(tokens);
}

void TextStreamer::_on_finalized_text(const std::string& text, bool stream_end) {
    _logger->info("Finalized text: '{}'", text);
    // Pass the chunk-from-draft flag through; sinks decide how to render
    // (ANSI in the CLI default, HTML/metadata in web, ignored elsewhere).
    _settings().text(text, stream_end, _chunk_from_draft);
}

void TextStreamer::_flush_cached_text(bool stream_end) {
    std::string printable_text;
    if (!_cached_token_ids.empty()) {
        auto text = _tokenizer_ptr->decode(_cached_token_ids, true);
        printable_text = text.substr(_print_len);
        _cached_token_ids.clear();
        _print_len = 0;
    }
    if (!printable_text.empty() || stream_end) {
        _on_finalized_text(printable_text, stream_end);
    }
}


bool TextStreamer::_ends_with_chinese_char(const std::string& text) {
    // Empty string is not expected.
    assert(!text.empty());

    // Find the start of the last code point.
    int start_pos = text.size() - 1;
    size_t num_bytes = 1;
    for (start_pos = text.size() - 1; start_pos >= 0; --start_pos, ++num_bytes) {
        if (static_cast<unsigned char>(text[start_pos] & 0xC0) != 0x80)
            break;
    }
    assert(num_bytes <= 4);

    // Construct the code point.
    const unsigned char* data = reinterpret_cast<const unsigned char*>(&text[start_pos]);
    uint32_t cp;
    switch (num_bytes) {
        case 2:
            cp = ((data[0] & 0x1F) << 6) | (data[1] & 0x3F);
            break;
        case 3:
            cp = ((data[0] & 0x0F) << 12) | ((data[1] & 0x3F) << 6) | (data[2] & 0x3F);
            break;
        case 4:
            cp = (
                ((data[0] & 0x07) << 18)
                | ((data[1] & 0x3F) << 12)
                | ((data[2] & 0x3F) << 6)
                | (data[3] & 0x3F)
            );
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
        || (cp >= 0x2F800 && cp <= 0x2FA1F)
    );
}
}
}
