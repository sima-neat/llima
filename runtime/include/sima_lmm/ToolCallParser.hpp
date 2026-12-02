#pragma once

#include "GenerationTypes.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>


namespace simaai::llima
{

    class Tokenizer;

    enum class ToolCallFormat
    {
        GenericJson,
        Lfm,
        Gemma,
        Mistral,
        Qwen,
        Llama,
        Qwen35,
        GptOss,
    };

    ToolCallFormat           GetToolCallFormatForModel(std::string_view model_type);
    std::vector<std::string> GetToolCallSpecialTokens(ToolCallFormat format);
    PreservedTokens          ResolveToolCallSpecialTokens(
                 ToolCallFormat   format,
                 const Tokenizer& tokenizer);
    std::string DecodeToolCallOutput(
        const Tokenizer&             tokenizer,
        const std::vector<uint32_t>& token_ids,
        const PreservedTokens&       preserved_tokens);

    // Parses a model-specific tool-call representation into OpenAI-style calls.
    nlohmann::json TryParseToolCalls(
        ToolCallFormat                  format,
        std::string_view                text,
        const std::vector<std::string>& allowed_tool_names);

    // Buffers streamed output until it can separate ordinary text from model-specific
    // tool calls, then emits text chunks or parsed call lists.
    class ToolCallStreamParser
    {
    public:

        // Ordinary text with a flag indicating whether it came from the draft model.
        struct Content
        {
            std::string Text;
            bool        FromDraft = false;
        };
        // Parsed OpenAI-style tool calls emitted as one stream event.
        struct ToolCalls
        {
            nlohmann::json Calls;
        };
        using Event = std::variant<Content, ToolCalls>;

        explicit ToolCallStreamParser(ToolCallFormat format = ToolCallFormat::GenericJson);
        ToolCallStreamParser(
            ToolCallFormat           format,
            std::vector<std::string> allowed_tool_names);

        std::vector<Event> Add(
            std::string_view text,
            bool             done       = false,
            bool             from_draft = false);

    private:

        enum class Mode
        {
            Undecided,
            Content,
            ToolCall,
            Done,
        };

        [[nodiscard]] Mode Decide(bool done) const;
        void               BufferContent(std::string_view text, bool from_draft);
        std::vector<Event> TakeBufferedContent();

        Mode                                    m_Mode   = Mode::Undecided;
        ToolCallFormat                          m_Format = ToolCallFormat::GenericJson;
        std::string                             m_Buffer;
        std::vector<Content>                    m_ContentBuffer;
        std::optional<std::vector<std::string>> m_AllowedToolNames;
    };

} // namespace simaai::llima
