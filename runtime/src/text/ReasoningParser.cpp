#include "ReasoningParser.hpp"

#include <algorithm>


namespace simaai::llima
{

    namespace
    {

        constexpr std::string_view ThinkOpen           = "<think>";
        constexpr std::string_view ThinkClose          = "</think>";
        constexpr std::string_view GemmaReasoningOpen  = "<|channel>thought\n";
        constexpr std::string_view GemmaReasoningClose = "<channel|>";
        constexpr std::string_view GptossStart         = "<|start|>";
        constexpr std::string_view GptossChannel       = "<|channel|>";
        constexpr std::string_view GptossMessage       = "<|message|>";

        // The generation prompt already supplies "assistant"; later messages have a start marker.
        // Hold the whole header so a recipient preceding the channel is not emitted as reasoning.
        bool is_gptoss_header_prefix(std::string_view text)
        {
            for (const auto prefix : { GptossStart, GptossChannel, std::string_view("assistant"), std::string_view("to=") })
            {
                if (prefix.starts_with(text) || text.starts_with(prefix))
                {
                    return true;
                }
            }
            return false;
        }

        bool is_gptoss_channel_visible(std::string_view header)
        {
            const auto pos = header.find(GptossChannel);
            if (pos == std::string_view::npos)
            {
                return false;
            }
            auto channel = header.substr(pos + GptossChannel.size());
            channel      = channel.substr(0, channel.find_first_of(" \t\r\n"));
            return channel == "final" || (channel == "commentary" && (header.find("to=") != std::string_view::npos || header.find("json") != std::string_view::npos));
        }

        // Compatibility with decoded streams that omit the message start token.
        size_t get_gptoss_role_suffix_size(std::string_view text)
        {
            constexpr std::string_view role = "assistant";
            return text.ends_with(role) ? role.size() : 0;
        }

    } // namespace

    ReasoningFormat get_reasoning_format_for_model(std::string_view model_type)
    {
        if (model_type.starts_with("llm-qwen3") || model_type.starts_with("vlm-qwen3"))
        {
            return ReasoningFormat::Qwen;
        }
        if (model_type == "vlm-gemma4")
        {
            return ReasoningFormat::Gemma4;
        }
        if (model_type == "llm-lfm2")
        {
            return ReasoningFormat::Lfm2;
        }
        if (model_type == "llm-gpt_oss")
        {
            return ReasoningFormat::GptOss;
        }
        return ReasoningFormat::None;
    }

    std::array<std::string_view, 2> get_reasoning_special_tokens(ReasoningFormat format)
    {
        switch (format)
        {
            case ReasoningFormat::Qwen:
            case ReasoningFormat::Lfm2:
                return { ThinkOpen, ThinkClose };
            case ReasoningFormat::Gemma4:
                return { "<|channel>", GemmaReasoningClose };
            case ReasoningFormat::GptOss:
                return { "<|channel|>", "<|message|>" };
            case ReasoningFormat::None:
                return { "", "" };
        }
        return { "", "" };
    }

    ReasoningStreamParser::ReasoningStreamParser(
        ReasoningFormat format,
        bool            enabled,
        bool            prompt_opens_reasoning)
    {
        if (format == ReasoningFormat::Lfm2)
        {
            // LFM2 Thinking always reasons; disabling only hides its reasoning output.
            start_marker_ = ThinkOpen;
            end_marker_   = ThinkClose;
            mode_         = enabled ? Mode::AwaitingStart : Mode::AwaitingHiddenStart;
        }
        else if (format == ReasoningFormat::GptOss)
        {
            // Harmony always emits channels; analysis = reasoning, final = answer.
            // Parse even when thinking is off so only the final channel shows.
            start_marker_    = GptossChannel;
            end_marker_      = GptossChannel;
            channel_headers_ = true;
            mode_            = enabled ? Mode::AwaitingStart : Mode::AwaitingHiddenStart;
        }
        else if (!enabled || format == ReasoningFormat::None)
        {
            mode_ = Mode::Content;
        }
        else if (format == ReasoningFormat::Qwen)
        {
            start_marker_   = ThinkOpen;
            end_marker_     = ThinkClose;
            mode_           = Mode::Reasoning;
            optional_start_ = true;
        }
        else
        {
            start_marker_ = GemmaReasoningOpen;
            end_marker_   = GemmaReasoningClose;
            mode_         = prompt_opens_reasoning ? Mode::Reasoning : Mode::AwaitingStart;
        }
    }

    std::vector<ReasoningStreamParser::Event> ReasoningStreamParser::add(
        std::string_view text,
        bool             done,
        bool             from_draft)
    {
        std::vector<Event> events;
        if (mode_ == Mode::Done)
        {
            return events;
        }

        if (pending_.empty())
        {
            pending_from_draft_ = from_draft;
        }
        pending_.append(text);

        while (mode_ != Mode::Done)
        {
            if (mode_ == Mode::AwaitingStart || mode_ == Mode::AwaitingHiddenStart || (mode_ == Mode::Reasoning && optional_start_))
            {
                const auto first_non_whitespace = pending_.find_first_not_of(" \t\r\n");
                pending_.erase(0, first_non_whitespace);
            }

            if (mode_ == Mode::Content)
            {
                emit(events, std::move(pending_), false, pending_from_draft_);
                pending_.clear();
                if (done)
                {
                    mode_ = Mode::Done;
                }
                break;
            }

            if (mode_ == Mode::AwaitingStart || mode_ == Mode::AwaitingHiddenStart)
            {
                const bool hide_reasoning = mode_ == Mode::AwaitingHiddenStart;
                if (channel_headers_ && is_gptoss_header_prefix(pending_))
                {
                    const auto message_pos = pending_.find(GptossMessage);
                    if (message_pos == std::string::npos)
                    {
                        if (done)
                        {
                            pending_.clear();
                            mode_ = Mode::Done;
                        }
                        break;
                    }
                    const std::string_view header(pending_.data(), message_pos);
                    mode_ = is_gptoss_channel_visible(header) ? Mode::Content : hide_reasoning ? Mode::HiddenReasoning :
                                                                                                 Mode::Reasoning;
                    if (mode_ == Mode::Content && header.find("to=") != std::string_view::npos)
                    {
                        // The tool parser needs the recipient as well as the JSON arguments.
                        emit(events, pending_.substr(0, message_pos + GptossMessage.size()), false, pending_from_draft_);
                    }
                    pending_.erase(0, message_pos + GptossMessage.size());
                    pending_from_draft_ = from_draft;
                    continue;
                }
                if (pending_.starts_with(start_marker_))
                {
                    pending_.erase(0, start_marker_.size());
                    pending_from_draft_ = from_draft;
                    mode_               = hide_reasoning ? Mode::HiddenReasoning : Mode::Reasoning;
                    continue;
                }
                if (start_marker_.starts_with(pending_))
                {
                    if (done)
                    {
                        pending_.clear();
                        mode_ = Mode::Done;
                    }
                    break;
                }
                mode_ = Mode::Content;
                continue;
            }

            if (mode_ == Mode::Reasoning && optional_start_)
            {
                if (pending_.starts_with(start_marker_))
                {
                    pending_.erase(0, start_marker_.size());
                    pending_from_draft_ = from_draft;
                    optional_start_     = false;
                }
                else if (start_marker_.starts_with(pending_))
                {
                    if (done)
                    {
                        pending_.clear();
                        mode_ = Mode::Done;
                    }
                    break;
                }
                else
                {
                    optional_start_ = false;
                }
            }

            auto close_pos = pending_.find(end_marker_);
            if (channel_headers_)
            {
                close_pos = std::min(close_pos, pending_.find(GptossStart));
            }
            if (close_pos != std::string::npos && channel_headers_)
            {
                const std::string_view before(pending_.data(), close_pos);
                const size_t           body_size = close_pos - (pending_.compare(close_pos, GptossStart.size(), GptossStart) == 0 ? 0 : get_gptoss_role_suffix_size(before));
                if (mode_ == Mode::Reasoning)
                {
                    emit(events, pending_.substr(0, body_size), true, pending_from_draft_);
                }
                pending_.erase(0, body_size);
                mode_ = mode_ == Mode::HiddenReasoning ? Mode::AwaitingHiddenStart : Mode::AwaitingStart;
                continue;
            }
            if (close_pos != std::string::npos)
            {
                if (mode_ == Mode::Reasoning)
                {
                    emit(events, pending_.substr(0, close_pos), true, pending_from_draft_);
                }
                pending_.erase(0, close_pos + end_marker_.size());
                pending_from_draft_ = from_draft;
                mode_               = Mode::Content;
                continue;
            }

            size_t retained = get_partial_marker_size(end_marker_);
            if (channel_headers_)
            {
                // The role name reaches us before the header it belongs to, so hold it
                // back until the next chunk shows whether a header follows.
                retained = std::max({ retained, get_partial_marker_size(GptossStart), get_gptoss_role_suffix_size(pending_) });
            }
            if (mode_ == Mode::Reasoning)
            {
                emit(
                    events,
                    pending_.substr(0, pending_.size() - retained),
                    true,
                    pending_from_draft_);
            }
            pending_.erase(0, pending_.size() - retained);
            if (!pending_.empty())
            {
                pending_from_draft_ = from_draft;
            }
            if (done)
            {
                pending_.clear();
                mode_ = Mode::Done;
            }
            break;
        }

        return events;
    }

    void ReasoningStreamParser::emit(
        std::vector<Event>& events,
        std::string         text,
        bool                reasoning,
        bool                from_draft)
    {
        if (text.empty())
        {
            return;
        }
        events.push_back({ std::move(text), reasoning, from_draft });
    }

    size_t ReasoningStreamParser::get_partial_marker_size(std::string_view marker) const
    {
        const size_t max_size = std::min(
            pending_.size(),
            marker.empty() ? size_t { 0 } : marker.size() - 1);
        for (size_t size = max_size; size > 0; --size)
        {
            if (pending_.compare(pending_.size() - size, size, marker, 0, size) == 0)
            {
                return size;
            }
        }
        return 0;
    }

} // namespace simaai::llima
