#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>


namespace simaai::llima
{

    enum class ReasoningFormat
    {
        None,
        Qwen,
        Gemma4,
        Lfm2,
        GptOss,
    };

    ReasoningFormat                 GetReasoningFormatForModel(std::string_view model_type);
    std::array<std::string_view, 2> GetReasoningSpecialTokens(ReasoningFormat format);

    // Tracks model-specific reasoning markers across streamed chunks.
    // Separates reasoning from answer text and records whether each chunk came from the draft model.
    class ReasoningStreamParser
    {
    public:

        // One parsed text chunk, labeled as reasoning or answer and as target or draft output.
        struct Event
        {
            std::string Text;
            bool        Reasoning = false;
            bool        FromDraft = false;
        };

        ReasoningStreamParser(
            ReasoningFormat format,
            bool            enabled,
            bool            prompt_opens_reasoning = false);

        std::vector<Event> Add(
            std::string_view text,
            bool             done       = false,
            bool             from_draft = false);

    private:

        enum class Mode
        {
            AwaitingStart,
            AwaitingHiddenStart,
            Reasoning,
            HiddenReasoning,
            Content,
            Done,
        };

        void Emit(
            std::vector<Event>& events,
            std::string         text,
            bool                reasoning,
            bool                from_draft);
        [[nodiscard]] size_t GetPartialMarkerSize(std::string_view marker) const;

        std::string_view m_StartMarker;
        std::string_view m_EndMarker;
        Mode             m_Mode          = Mode::Content;
        bool             m_OptionalStart = false;
        // gpt-oss ends a message at any channel header, not one fixed marker.
        bool        m_ChannelHeaders = false;
        std::string m_Pending;
        bool        m_PendingFromDraft = false;
    };

} // namespace simaai::llima
