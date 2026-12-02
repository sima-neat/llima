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
        bool IsGptossHeaderPrefix(std::string_view text)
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

        bool IsGptossChannelVisible(std::string_view header)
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
        size_t GetGptossRoleSuffixSize(std::string_view text)
        {
            constexpr std::string_view role = "assistant";
            return text.ends_with(role) ? role.size() : 0;
        }

    } // namespace

    ReasoningFormat GetReasoningFormatForModel(std::string_view model_type)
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

    std::array<std::string_view, 2> GetReasoningSpecialTokens(ReasoningFormat format)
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
            m_StartMarker = ThinkOpen;
            m_EndMarker   = ThinkClose;
            m_Mode        = enabled ? Mode::AwaitingStart : Mode::AwaitingHiddenStart;
        }
        else if (format == ReasoningFormat::GptOss)
        {
            // Harmony always emits channels; analysis = reasoning, final = answer.
            // Parse even when thinking is off so only the final channel shows.
            m_StartMarker    = GptossChannel;
            m_EndMarker      = GptossChannel;
            m_ChannelHeaders = true;
            m_Mode           = enabled ? Mode::AwaitingStart : Mode::AwaitingHiddenStart;
        }
        else if (!enabled || format == ReasoningFormat::None)
        {
            m_Mode = Mode::Content;
        }
        else if (format == ReasoningFormat::Qwen)
        {
            m_StartMarker   = ThinkOpen;
            m_EndMarker     = ThinkClose;
            m_Mode          = Mode::Reasoning;
            m_OptionalStart = true;
        }
        else
        {
            m_StartMarker = GemmaReasoningOpen;
            m_EndMarker   = GemmaReasoningClose;
            m_Mode        = prompt_opens_reasoning ? Mode::Reasoning : Mode::AwaitingStart;
        }
    }

    std::vector<ReasoningStreamParser::Event> ReasoningStreamParser::Add(
        std::string_view text,
        bool             done,
        bool             from_draft)
    {
        std::vector<Event> events;
        if (m_Mode == Mode::Done)
        {
            return events;
        }

        if (m_Pending.empty())
        {
            m_PendingFromDraft = from_draft;
        }
        m_Pending.append(text);

        while (m_Mode != Mode::Done)
        {
            if (m_Mode == Mode::AwaitingStart || m_Mode == Mode::AwaitingHiddenStart || (m_Mode == Mode::Reasoning && m_OptionalStart))
            {
                const auto first_non_whitespace = m_Pending.find_first_not_of(" \t\r\n");
                m_Pending.erase(0, first_non_whitespace);
            }

            if (m_Mode == Mode::Content)
            {
                Emit(events, std::move(m_Pending), false, m_PendingFromDraft);
                m_Pending.clear();
                if (done)
                {
                    m_Mode = Mode::Done;
                }
                break;
            }

            if (m_Mode == Mode::AwaitingStart || m_Mode == Mode::AwaitingHiddenStart)
            {
                const bool hide_reasoning = m_Mode == Mode::AwaitingHiddenStart;
                if (m_ChannelHeaders && IsGptossHeaderPrefix(m_Pending))
                {
                    const auto message_pos = m_Pending.find(GptossMessage);
                    if (message_pos == std::string::npos)
                    {
                        if (done)
                        {
                            m_Pending.clear();
                            m_Mode = Mode::Done;
                        }
                        break;
                    }
                    const std::string_view header(m_Pending.data(), message_pos);
                    m_Mode = IsGptossChannelVisible(header) ? Mode::Content : hide_reasoning ? Mode::HiddenReasoning :
                                                                                               Mode::Reasoning;
                    if (m_Mode == Mode::Content && header.find("to=") != std::string_view::npos)
                    {
                        // The tool parser needs the recipient as well as the JSON arguments.
                        Emit(events, m_Pending.substr(0, message_pos + GptossMessage.size()), false, m_PendingFromDraft);
                    }
                    m_Pending.erase(0, message_pos + GptossMessage.size());
                    m_PendingFromDraft = from_draft;
                    continue;
                }
                if (m_Pending.starts_with(m_StartMarker))
                {
                    m_Pending.erase(0, m_StartMarker.size());
                    m_PendingFromDraft = from_draft;
                    m_Mode             = hide_reasoning ? Mode::HiddenReasoning : Mode::Reasoning;
                    continue;
                }
                if (m_StartMarker.starts_with(m_Pending))
                {
                    if (done)
                    {
                        m_Pending.clear();
                        m_Mode = Mode::Done;
                    }
                    break;
                }
                m_Mode = Mode::Content;
                continue;
            }

            if (m_Mode == Mode::Reasoning && m_OptionalStart)
            {
                if (m_Pending.starts_with(m_StartMarker))
                {
                    m_Pending.erase(0, m_StartMarker.size());
                    m_PendingFromDraft = from_draft;
                    m_OptionalStart    = false;
                }
                else if (m_StartMarker.starts_with(m_Pending))
                {
                    if (done)
                    {
                        m_Pending.clear();
                        m_Mode = Mode::Done;
                    }
                    break;
                }
                else
                {
                    m_OptionalStart = false;
                }
            }

            auto close_pos = m_Pending.find(m_EndMarker);
            if (m_ChannelHeaders)
            {
                close_pos = std::min(close_pos, m_Pending.find(GptossStart));
            }
            if (close_pos != std::string::npos && m_ChannelHeaders)
            {
                const std::string_view before(m_Pending.data(), close_pos);
                const size_t           body_size = close_pos - (m_Pending.compare(close_pos, GptossStart.size(), GptossStart) == 0 ? 0 : GetGptossRoleSuffixSize(before));
                if (m_Mode == Mode::Reasoning)
                {
                    Emit(events, m_Pending.substr(0, body_size), true, m_PendingFromDraft);
                }
                m_Pending.erase(0, body_size);
                m_Mode = m_Mode == Mode::HiddenReasoning ? Mode::AwaitingHiddenStart : Mode::AwaitingStart;
                continue;
            }
            if (close_pos != std::string::npos)
            {
                if (m_Mode == Mode::Reasoning)
                {
                    Emit(events, m_Pending.substr(0, close_pos), true, m_PendingFromDraft);
                }
                m_Pending.erase(0, close_pos + m_EndMarker.size());
                m_PendingFromDraft = from_draft;
                m_Mode             = Mode::Content;
                continue;
            }

            size_t retained = GetPartialMarkerSize(m_EndMarker);
            if (m_ChannelHeaders)
            {
                // The role name reaches us before the header it belongs to, so hold it
                // back until the next chunk shows whether a header follows.
                retained = std::max({ retained, GetPartialMarkerSize(GptossStart), GetGptossRoleSuffixSize(m_Pending) });
            }
            if (m_Mode == Mode::Reasoning)
            {
                Emit(
                    events,
                    m_Pending.substr(0, m_Pending.size() - retained),
                    true,
                    m_PendingFromDraft);
            }
            m_Pending.erase(0, m_Pending.size() - retained);
            if (!m_Pending.empty())
            {
                m_PendingFromDraft = from_draft;
            }
            if (done)
            {
                m_Pending.clear();
                m_Mode = Mode::Done;
            }
            break;
        }

        return events;
    }

    void ReasoningStreamParser::Emit(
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

    size_t ReasoningStreamParser::GetPartialMarkerSize(std::string_view marker) const
    {
        const size_t max_size = std::min(
            m_Pending.size(),
            marker.empty() ? size_t { 0 } : marker.size() - 1);
        for (size_t size = max_size; size > 0; --size)
        {
            if (m_Pending.compare(m_Pending.size() - size, size, marker, 0, size) == 0)
            {
                return size;
            }
        }
        return 0;
    }

} // namespace simaai::llima
