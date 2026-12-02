#include <iostream>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ReasoningParser.hpp"
#include "TestSupport.hpp"
#include "ToolCallParser.hpp"

namespace
{

    using simaai::llima::get_tool_call_format_for_model;
    using simaai::llima::ToolCallFormat;
    using simaai::llima::ToolCallStreamParser;
    using simaai::llima::try_parse_tool_calls;

    using simaai::llima::test::expect;

    nlohmann::json extract_arguments(const nlohmann::json& calls, size_t index = 0)
    {
        return nlohmann::json::parse(
            calls.at(index).at("function").at("arguments").get<std::string>());
    }

    void test_parses_qwen35_xml_tool_calls()
    {
        expect(
            get_tool_call_format_for_model("vlm-qwen3_5") == ToolCallFormat::Qwen35,
            "Qwen3.5 models must select the XML tool-call parser");

        const auto calls = try_parse_tool_calls(
            ToolCallFormat::Qwen35,
            R"(I'll make those changes and check for you.
<tool_call>
<function=set_ac>
<parameter=enabled>
True
</parameter>
</function>
</tool_call>
<tool_call>
<function=set_ac_temperature>
<parameter=temperature_celsius>
25
</parameter>
</function>
</tool_call>
<tool_call>
<function=not_supported_delegate>
<parameter=user_command>
what is the temperature outside?
</parameter>
</function>
</tool_call>)",
            { "set_ac", "set_ac_temperature", "not_supported_delegate" });
        expect(!calls.is_null(), "Qwen3.5 XML calls with leading prose must parse");
        if (calls.is_null())
        {
            return;
        }

        expect(calls.size() == 3, "all Qwen3.5 XML calls must be preserved");
        expect(
            calls.at(0).at("function").at("name") == "set_ac" && extract_arguments(calls).at("enabled") == true,
            "Qwen3.5 boolean arguments must be decoded");
        expect(
            calls.at(1).at("function").at("name") == "set_ac_temperature" && extract_arguments(calls, 1).at("temperature_celsius") == 25,
            "Qwen3.5 numeric arguments must be decoded");
        expect(
            calls.at(2).at("function").at("name") == "not_supported_delegate" && extract_arguments(calls, 2).at("user_command") == "what is the temperature outside?",
            "Qwen3.5 unquoted text arguments must remain strings");
    }

    void test_rejects_invalid_qwen35_xml_tool_calls()
    {
        const auto unknown_tool = try_parse_tool_calls(
            ToolCallFormat::Qwen35,
            R"(<tool_call><function=delete_everything></function></tool_call>)",
            { "set_ac" });
        expect(unknown_tool.is_null(), "Qwen3.5 XML must enforce the tool allowlist");

        const auto duplicate_parameter = try_parse_tool_calls(
            ToolCallFormat::Qwen35,
            R"(<tool_call><function=set_ac><parameter=enabled>True</parameter><parameter=enabled>False</parameter></function></tool_call>)",
            { "set_ac" });
        expect(
            duplicate_parameter.is_null(),
            "Qwen3.5 XML must reject duplicate parameters");
    }

    void test_preserves_argument_order()
    {
        struct TestCase
        {
            ToolCallFormat format;
            std::string    text;
            std::string    label;
        };
        const std::vector<TestCase> test_cases = {
            { ToolCallFormat::Lfm,
              R"(<|tool_call_start|>[plan_route(origin='Berlin', destination='Paris')]<|tool_call_end|>)",
              "LFM" },
            { ToolCallFormat::Gemma,
              R"(<|tool_call>call:plan_route{origin:<|"|>Berlin<|"|>,destination:<|"|>Paris<|"|>}<tool_call|>)",
              "Gemma" },
            { ToolCallFormat::Mistral,
              R"([TOOL_CALLS][{"name":"plan_route","arguments":{"origin":"Berlin","destination":"Paris"}}])",
              "Mistral" },
            { ToolCallFormat::Qwen,
              R"(<tool_call>{"name":"plan_route","arguments":{"origin":"Berlin","destination":"Paris"}}</tool_call>)",
              "Qwen" },
            { ToolCallFormat::Qwen35,
              R"(<tool_call><function=plan_route><parameter=origin>Berlin</parameter><parameter=destination>Paris</parameter></function></tool_call>)",
              "Qwen3.5" },
            { ToolCallFormat::Llama,
              R"({"name":"plan_route","arguments":{"origin":"Berlin","destination":"Paris"}})",
              "Llama" },
            { ToolCallFormat::GenericJson,
              R"({"name":"plan_route","arguments":{"origin":"Berlin","destination":"Paris"}})",
              "generic JSON" }
        };

        for (const auto& test_case : test_cases)
        {
            const auto calls = try_parse_tool_calls(
                test_case.format,
                test_case.text,
                { "plan_route" });
            expect(!calls.is_null(), test_case.label + " call with multiple arguments must parse");
            if (calls.is_null())
            {
                continue;
            }

            expect(
                calls.at(0).at("function").at("arguments") == R"({"origin":"Berlin","destination":"Paris"})",
                test_case.label + " argument serialization must preserve generated order");
        }
    }

    void test_streams_qwen35_xml_tool_calls()
    {
        ToolCallStreamParser parser(ToolCallFormat::Qwen35, { "set_ac" });
        expect(
            parser.add("I'll turn it on.\n<tool_", false).empty(),
            "Qwen3.5 output must remain buffered while its mode is undecided");
        const auto events = parser.add(
            "call><function=set_ac><parameter=enabled>True</parameter></function></tool_call>",
            true);
        expect(events.size() == 1, "streamed Qwen3.5 XML must emit one event");
        if (events.size() == 1)
        {
            const auto* calls = std::get_if<ToolCallStreamParser::ToolCalls>(events.data());
            expect(
                calls != nullptr && calls->calls.size() == 1 && extract_arguments(calls->calls).at("enabled") == true,
                "streamed Qwen3.5 XML must emit structured calls");
        }

        ToolCallStreamParser content_parser(ToolCallFormat::Qwen35, { "set_ac" });
        expect(content_parser.add("ordinary ", false).empty(),
               "Qwen3.5 content remains buffered until completion");
        const auto content_events = content_parser.add("response", true);
        expect(content_events.size() == 1, "ordinary Qwen3.5 content must be released");
        if (content_events.size() == 1)
        {
            const auto* content = std::get_if<ToolCallStreamParser::Content>(content_events.data());
            expect(
                content != nullptr && content->text == "ordinary response",
                "ordinary Qwen3.5 content must remain unchanged");
        }
    }

    void test_rejects_premature_lfm_string_close()
    {
        const std::vector<std::string> allowed_tools = { "send" };
        const auto                     malformed     = try_parse_tool_calls(
            ToolCallFormat::Lfm,
            "<|tool_call_start|>[send(message='a' + 'b')]<|tool_call_end|>",
            allowed_tools);
        expect(
            malformed.is_null(),
            "LFM values with an unescaped closing quote must fail closed");

        const auto escaped = try_parse_tool_calls(
            ToolCallFormat::Lfm,
            R"(<|tool_call_start|>[send(message='a\'b')]<|tool_call_end|>)",
            allowed_tools);
        expect(!escaped.is_null(), "escaped LFM quotes must remain valid");
        if (!escaped.is_null())
        {
            expect(
                extract_arguments(escaped).at("message") == "a'b",
                "escaped LFM quotes must be decoded");
        }
    }

    void test_quotes_complete_gemma_keys()
    {
        const auto calls = try_parse_tool_calls(
            ToolCallFormat::Gemma,
            R"(<|tool_call>call:configure{user-id:<|"|>123<|"|>,endpoint-url:<|"|>https://example.com/a:b<|"|>,options:{retry-count:7}}<tool_call|>)",
            { "configure" });
        expect(!calls.is_null(), "Gemma keys containing hyphens must parse");
        if (calls.is_null())
        {
            return;
        }

        const auto arguments = extract_arguments(calls);
        expect(arguments.at("user-id") == "123", "the complete Gemma key must be preserved");
        expect(
            arguments.at("endpoint-url") == "https://example.com/a:b",
            "Gemma marker strings and complete keys must both be preserved");
        expect(
            arguments.at("options").at("retry-count") == 7,
            "nested Gemma keys containing hyphens must be preserved");
    }


    void test_parses_gemma_json_tool_call_envelope()
    {
        const auto calls = try_parse_tool_calls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"set_fan_speed","arguments":{"level":3}},{"name":"set_ac","arguments":{"enabled":false}}],"content":""})",
            { "set_fan_speed", "set_ac" });
        expect(!calls.is_null(), "Gemma JSON tool-call envelopes must parse");
        if (calls.is_null())
        {
            return;
        }

        expect(calls.size() == 2, "all Gemma JSON envelope calls must be preserved");
        expect(
            calls.at(0).at("function").at("name") == "set_fan_speed" && extract_arguments(calls).at("level") == 3,
            "the first Gemma JSON envelope call must preserve its arguments");
        expect(
            calls.at(1).at("function").at("name") == "set_ac" && nlohmann::json::parse(calls.at(1).at("function").at("arguments").get<std::string>()).at("enabled") == false,
            "the second Gemma JSON envelope call must preserve its arguments");

        const auto wrapped_calls = try_parse_tool_calls(
            ToolCallFormat::Gemma,
            R"(<|tool_call>{"tool_calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":""}<tool_call|>)",
            { "set_ac" });
        expect(
            !wrapped_calls.is_null() && wrapped_calls.size() == 1 && wrapped_calls.at(0).at("function").at("name") == "set_ac",
            "wrapped Gemma JSON tool-call envelopes must parse");
    }

    void test_rejects_unsafe_gemma_json_tool_call_envelopes()
    {
        const auto mixed_content = try_parse_tool_calls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":"I also answered in prose"})",
            { "set_ac" });
        expect(mixed_content.is_null(), "Gemma JSON envelopes with prose must fail closed");

        const auto unknown_tool = try_parse_tool_calls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"delete_everything","arguments":{}}],"content":""})",
            { "set_ac" });
        expect(unknown_tool.is_null(), "Gemma JSON envelopes must enforce the tool allowlist");
    }

    void test_streams_gemma_json_tool_call_envelope()
    {
        ToolCallStreamParser parser(ToolCallFormat::Gemma, { "set_ac" });
        expect(
            parser.add(R"({"tool_)", false).empty(),
            "a partial Gemma JSON envelope must remain buffered");
        const auto events = parser.add(
            R"(calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":""})",
            true);
        expect(events.size() == 1, "a complete Gemma JSON envelope must emit one event");
        if (events.size() != 1)
        {
            return;
        }
        const auto* calls = std::get_if<ToolCallStreamParser::ToolCalls>(events.data());
        expect(calls != nullptr, "the Gemma JSON envelope event must be structured tool calls");
        if (calls != nullptr)
        {
            expect(calls->calls.size() == 1, "the streamed Gemma envelope call must be preserved");
        }

        for (const auto content_value :
             { std::string_view(R"("")"), std::string_view("null") })
        {
            ToolCallStreamParser content_first_parser(ToolCallFormat::Gemma, { "set_ac" });
            const std::string    prefix =
                std::string(R"({"content":)") + std::string(content_value) + R"(,"tool_)";
            expect(
                content_first_parser.add(prefix, false).empty(),
                "a content-first Gemma envelope prefix must remain buffered");
            const auto content_first_events = content_first_parser.add(
                R"(calls":[{"name":"set_ac","arguments":{"enabled":false}}]})",
                true);
            expect(
                content_first_events.size() == 1,
                "a content-first Gemma envelope must emit one event");
            if (content_first_events.size() == 1)
            {
                const auto* content_first_calls =
                    std::get_if<ToolCallStreamParser::ToolCalls>(content_first_events.data());
                expect(
                    content_first_calls != nullptr && content_first_calls->calls.size() == 1,
                    "empty and null content-first envelopes must emit structured tool calls");
            }
        }

        ToolCallStreamParser wrapped_parser(ToolCallFormat::Gemma, { "set_ac" });
        expect(
            wrapped_parser.add(R"(<|tool_call>{"tool_calls":)", false).empty(),
            "a partial wrapped Gemma JSON envelope must remain buffered");
        const auto wrapped_events = wrapped_parser.add(
            R"([{"name":"set_ac","arguments":{"enabled":false}}],"content":""}<tool_call|>)",
            true);
        expect(
            wrapped_events.size() == 1,
            "a complete wrapped Gemma JSON envelope must emit one event");
        if (wrapped_events.size() != 1)
        {
            return;
        }
        const auto* wrapped_calls =
            std::get_if<ToolCallStreamParser::ToolCalls>(wrapped_events.data());
        expect(
            wrapped_calls != nullptr && wrapped_calls->calls.size() == 1,
            "the streamed wrapped Gemma envelope must be structured tool calls");
    }

    void test_streams_non_tool_gemma_json_without_waiting_for_end()
    {
        ToolCallStreamParser parser(ToolCallFormat::Gemma, { "set_ac" });
        expect(
            parser.add("{", false).empty(),
            "an opening JSON brace must remain undecided");

        const auto events = parser.add(R"("answer":42})", false);
        expect(
            events.size() == 1,
            "a non-tool Gemma JSON key must release buffered content before the stream ends");
        if (events.size() == 1)
        {
            const auto* content = std::get_if<ToolCallStreamParser::Content>(events.data());
            expect(
                content != nullptr && content->text == R"({"answer":42})",
                "the released Gemma JSON content must preserve all buffered bytes");
        }

        ToolCallStreamParser content_parser(ToolCallFormat::Gemma, { "set_ac" });
        expect(
            content_parser.add(R"({"content":")", false).empty(),
            "a content value that may still be empty must remain undecided");
        const auto content_events = content_parser.add(R"(hello"})", false);
        expect(
            content_events.size() == 1,
            "non-empty content must be released before the stream ends");
        if (content_events.size() == 1)
        {
            const auto* content =
                std::get_if<ToolCallStreamParser::Content>(content_events.data());
            expect(
                content != nullptr && content->text == R"({"content":"hello"})",
                "non-empty content-first JSON must preserve all buffered bytes");
        }
    }

    // Exercise the same reasoning -> tool parser boundary as CLI HTTP and Neat Core.
    void test_gptoss_harmony_pipeline()
    {
        using simaai::llima::ReasoningFormat;
        using simaai::llima::ReasoningStreamParser;
        const auto format = get_tool_call_format_for_model("llm-gpt_oss");
        expect(format == ToolCallFormat::GptOss, "GPT-OSS must select Harmony tool parsing");
        const std::string              arguments = R"({"a":1,"nested":{"text":"quoted \" braces {}"}})";
        const std::vector<std::string> messages {
            "to=functions.get<|channel|>commentary json<|message|>" + arguments,
            "<|channel|>commentary to=functions.get json<|message|>" + arguments,
            "<|channel|>analysis<|message|>Choose a tool."
            "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>"
                + arguments,
            "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>"
                + arguments + "<|call|>",
        };
        for (bool enabled : { false, true })
        {
            for (const auto& message : messages)
            {
                // Every two-chunk split plus one-byte chunks across the whole message.
                for (size_t split = 0; split <= message.size() + 1; ++split)
                {
                    ReasoningStreamParser reasoning(ReasoningFormat::GptOss, enabled);
                    ToolCallStreamParser  tools(format, { "get" });
                    std::string           content, analysis;
                    auto                  feed = [&](std::string_view chunk, bool done) {
                        for (const auto& event : reasoning.add(chunk, done))
                        {
                            if (event.reasoning)
                            {
                                analysis += event.text;
                            }
                            else
                            {
                                content += event.text;
                                expect(tools.add(event.text).empty(),
                                       "Harmony calls must stay buffered until completion");
                            }
                        }
                    };
                    if (split <= message.size())
                    {
                        feed(std::string_view(message).substr(0, split), false);
                        feed(std::string_view(message).substr(split), true);
                    }
                    else
                    {
                        for (char c : message)
                        {
                            feed(std::string_view(&c, 1), false);
                        }
                        feed("", true);
                    }
                    const auto calls    = try_parse_tool_calls(format, content, { "get" });
                    const auto streamed = tools.add("", true);
                    expect(!calls.is_null(), "Harmony recipient must reach non-streaming tool parsing");
                    const auto* event = streamed.size() == 1 ? std::get_if<ToolCallStreamParser::ToolCalls>(streamed.data()) : nullptr;
                    expect(event != nullptr, "Harmony recipient must reach streaming tool parsing");
                    if (!calls.is_null() && event)
                    {
                        expect(calls[0]["function"]["name"] == "get" && extract_arguments(calls) == nlohmann::json::parse(arguments),
                               "Harmony names and nested arguments must be preserved");
                        expect(event->calls[0]["function"] == calls[0]["function"],
                               "streaming and non-streaming Harmony calls must agree");
                    }
                    expect(analysis == (enabled && message.starts_with("<|channel|>analysis") ? "Choose a tool." : ""),
                           "Harmony headers must not leak into reasoning");
                }
            }
        }

        expect(try_parse_tool_calls(format, messages[0], { "other" }).is_null(),
               "Harmony must retain the existing allowed-tool validation");
        expect(try_parse_tool_calls(format,
                                    "to=functions.get<|channel|>commentary json<|message|>{",
                                    { "get" })
                   .is_null(),
               "truncated Harmony arguments must not create a tool call");
        expect(!try_parse_tool_calls(format,
                                     R"({"name":"get","arguments":{"a":1}})",
                                     { "get" })
                    .is_null(),
               "GPT-OSS must retain generic JSON tool-call compatibility");

        for (bool enabled : { false, true })
        {
            ReasoningStreamParser reasoning(ReasoningFormat::GptOss, enabled);
            ToolCallStreamParser  tools(format, { "get" });
            std::string           content;
            const std::string     message = "<|channel|>analysis<|message|>Think."
                                            "<|start|>assistant<|channel|>final<|message|>An ordinary answer.";
            for (char c : message)
            {
                for (const auto& event : reasoning.add(std::string_view(&c, 1)))
                {
                    if (!event.reasoning)
                    {
                        content += event.text;
                    }
                }
            }
            for (const auto& event : reasoning.add("", true))
            {
                if (!event.reasoning)
                {
                    content += event.text;
                }
            }
            expect(content == "An ordinary answer.", "ordinary Harmony answers must remain intact");
            const auto events = tools.add(content, true);
            expect(events.size() == 1 && std::holds_alternative<ToolCallStreamParser::Content>(events[0]),
                   "ordinary Harmony answers must stay content");
        }
    }

    void test_preserves_stream_content_provenance()
    {
        ToolCallStreamParser parser(ToolCallFormat::Lfm, { "send" });

        const auto undecided = parser.add("<", false, true);
        expect(undecided.empty(), "a partial LFM marker must remain buffered");

        const auto content = parser.add("ordinary", false, false);
        expect(content.size() == 2, "buffered draft and target chunks must remain separate");
        if (content.size() == 2)
        {
            const auto* draft  = std::get_if<ToolCallStreamParser::Content>(content.data());
            const auto* target = std::get_if<ToolCallStreamParser::Content>(&content[1]);
            expect(
                draft != nullptr && draft->text == "<" && draft->from_draft,
                "the buffered draft chunk must retain its provenance");
            expect(
                target != nullptr && target->text == "ordinary" && !target->from_draft,
                "the target chunk must retain its provenance");
        }

        const auto later_draft = parser.add(" draft", false, true);
        expect(later_draft.size() == 1, "content mode must emit subsequent chunks");
        if (later_draft.size() == 1)
        {
            const auto* event = std::get_if<ToolCallStreamParser::Content>(later_draft.data());
            expect(
                event != nullptr && event->text == " draft" && event->from_draft,
                "content mode must propagate draft provenance");
        }
    }

} // namespace

int main()
{
    test_parses_qwen35_xml_tool_calls();
    test_rejects_invalid_qwen35_xml_tool_calls();
    test_preserves_argument_order();
    test_streams_qwen35_xml_tool_calls();
    test_rejects_premature_lfm_string_close();
    test_quotes_complete_gemma_keys();
    test_parses_gemma_json_tool_call_envelope();
    test_rejects_unsafe_gemma_json_tool_call_envelopes();
    test_streams_gemma_json_tool_call_envelope();
    test_streams_non_tool_gemma_json_without_waiting_for_end();
    test_preserves_stream_content_provenance();
    test_gptoss_harmony_pipeline();

    return simaai::llima::test::finish_expectations("Tool-call parser tests");
}
