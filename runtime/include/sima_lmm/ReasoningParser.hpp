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

    ReasoningFormat                 get_reasoning_format_for_model(std::string_view model_type);
    std::array<std::string_view, 2> get_reasoning_special_tokens(ReasoningFormat format);

    // Tracks model-specific reasoning markers across streamed chunks.
    // Separates reasoning from answer text and records whether each chunk came from the draft model.
    class ReasoningStreamParser
    {
    public:

        // One parsed text chunk, labeled as reasoning or answer and as target or draft output.
        struct Event
        {
            std::string text;
            bool        reasoning  = false;
            bool        from_draft = false;
        };

        ReasoningStreamParser(
            ReasoningFormat format,
            bool            enabled,
            bool            prompt_opens_reasoning = false);

        std::vector<Event> add(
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

        void emit(
            std::vector<Event>& events,
            std::string         text,
            bool                reasoning,
            bool                from_draft);
        [[nodiscard]] size_t get_partial_marker_size(std::string_view marker) const;

        std::string_view start_marker_;
        std::string_view end_marker_;
        Mode             mode_           = Mode::Content;
        bool             optional_start_ = false;
        // gpt-oss ends a message at any channel header, not one fixed marker.
        bool        channel_headers_ = false;
        std::string pending_;
        bool        pending_from_draft_ = false;
    };

} // namespace simaai::llima
