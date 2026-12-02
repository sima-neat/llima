#include <iostream>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "ReasoningParser.hpp"
#include "ToolCallParser.hpp"

namespace
{

    using simaai::llima::GetToolCallFormatForModel;
    using simaai::llima::ToolCallFormat;
    using simaai::llima::ToolCallStreamParser;
    using simaai::llima::TryParseToolCalls;

    int s_Failures = 0;

    void Expect(bool condition, const std::string& message)
    {
        if (condition)
        {
            return;
        }
        std::cerr << "FAIL: " << message << '\n';
        ++s_Failures;
    }

    nlohmann::json ExtractArguments(const nlohmann::json& calls, size_t index = 0)
    {
        return nlohmann::json::parse(
            calls.at(index).at("function").at("arguments").get<std::string>());
    }

    void TestParsesQwen35XmlToolCalls()
    {
        Expect(
            GetToolCallFormatForModel("vlm-qwen3_5") == ToolCallFormat::Qwen35,
            "Qwen3.5 models must select the XML tool-call parser");

        const auto calls = TryParseToolCalls(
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
        Expect(!calls.is_null(), "Qwen3.5 XML calls with leading prose must parse");
        if (calls.is_null())
        {
            return;
        }

        Expect(calls.size() == 3, "all Qwen3.5 XML calls must be preserved");
        Expect(
            calls.at(0).at("function").at("name") == "set_ac" && ExtractArguments(calls).at("enabled") == true,
            "Qwen3.5 boolean arguments must be decoded");
        Expect(
            calls.at(1).at("function").at("name") == "set_ac_temperature" && ExtractArguments(calls, 1).at("temperature_celsius") == 25,
            "Qwen3.5 numeric arguments must be decoded");
        Expect(
            calls.at(2).at("function").at("name") == "not_supported_delegate" && ExtractArguments(calls, 2).at("user_command") == "what is the temperature outside?",
            "Qwen3.5 unquoted text arguments must remain strings");
    }

    void TestRejectsInvalidQwen35XmlToolCalls()
    {
        const auto unknown_tool = TryParseToolCalls(
            ToolCallFormat::Qwen35,
            R"(<tool_call><function=delete_everything></function></tool_call>)",
            { "set_ac" });
        Expect(unknown_tool.is_null(), "Qwen3.5 XML must enforce the tool allowlist");

        const auto duplicate_parameter = TryParseToolCalls(
            ToolCallFormat::Qwen35,
            R"(<tool_call><function=set_ac><parameter=enabled>True</parameter><parameter=enabled>False</parameter></function></tool_call>)",
            { "set_ac" });
        Expect(
            duplicate_parameter.is_null(),
            "Qwen3.5 XML must reject duplicate parameters");
    }

    void TestPreservesArgumentOrder()
    {
        struct TestCase
        {
            ToolCallFormat Format;
            std::string    Text;
            std::string    Label;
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
            const auto calls = TryParseToolCalls(
                test_case.Format,
                test_case.Text,
                { "plan_route" });
            Expect(!calls.is_null(), test_case.Label + " call with multiple arguments must parse");
            if (calls.is_null())
            {
                continue;
            }

            Expect(
                calls.at(0).at("function").at("arguments") == R"({"origin":"Berlin","destination":"Paris"})",
                test_case.Label + " argument serialization must preserve generated order");
        }
    }

    void TestStreamsQwen35XmlToolCalls()
    {
        ToolCallStreamParser parser(ToolCallFormat::Qwen35, { "set_ac" });
        Expect(
            parser.Add("I'll turn it on.\n<tool_", false).empty(),
            "Qwen3.5 output must remain buffered while its mode is undecided");
        const auto events = parser.Add(
            "call><function=set_ac><parameter=enabled>True</parameter></function></tool_call>",
            true);
        Expect(events.size() == 1, "streamed Qwen3.5 XML must emit one event");
        if (events.size() == 1)
        {
            const auto* calls = std::get_if<ToolCallStreamParser::ToolCalls>(events.data());
            Expect(
                calls != nullptr && calls->Calls.size() == 1 && ExtractArguments(calls->Calls).at("enabled") == true,
                "streamed Qwen3.5 XML must emit structured calls");
        }

        ToolCallStreamParser content_parser(ToolCallFormat::Qwen35, { "set_ac" });
        Expect(content_parser.Add("ordinary ", false).empty(),
               "Qwen3.5 content remains buffered until completion");
        const auto content_events = content_parser.Add("response", true);
        Expect(content_events.size() == 1, "ordinary Qwen3.5 content must be released");
        if (content_events.size() == 1)
        {
            const auto* content = std::get_if<ToolCallStreamParser::Content>(content_events.data());
            Expect(
                content != nullptr && content->Text == "ordinary response",
                "ordinary Qwen3.5 content must remain unchanged");
        }
    }

    void TestRejectsPrematureLfmStringClose()
    {
        const std::vector<std::string> allowed_tools = { "send" };
        const auto                     malformed     = TryParseToolCalls(
            ToolCallFormat::Lfm,
            "<|tool_call_start|>[send(message='a' + 'b')]<|tool_call_end|>",
            allowed_tools);
        Expect(
            malformed.is_null(),
            "LFM values with an unescaped closing quote must fail closed");

        const auto escaped = TryParseToolCalls(
            ToolCallFormat::Lfm,
            R"(<|tool_call_start|>[send(message='a\'b')]<|tool_call_end|>)",
            allowed_tools);
        Expect(!escaped.is_null(), "escaped LFM quotes must remain valid");
        if (!escaped.is_null())
        {
            Expect(
                ExtractArguments(escaped).at("message") == "a'b",
                "escaped LFM quotes must be decoded");
        }
    }

    void TestQuotesCompleteGemmaKeys()
    {
        const auto calls = TryParseToolCalls(
            ToolCallFormat::Gemma,
            R"(<|tool_call>call:configure{user-id:<|"|>123<|"|>,endpoint-url:<|"|>https://example.com/a:b<|"|>,options:{retry-count:7}}<tool_call|>)",
            { "configure" });
        Expect(!calls.is_null(), "Gemma keys containing hyphens must parse");
        if (calls.is_null())
        {
            return;
        }

        const auto arguments = ExtractArguments(calls);
        Expect(arguments.at("user-id") == "123", "the complete Gemma key must be preserved");
        Expect(
            arguments.at("endpoint-url") == "https://example.com/a:b",
            "Gemma marker strings and complete keys must both be preserved");
        Expect(
            arguments.at("options").at("retry-count") == 7,
            "nested Gemma keys containing hyphens must be preserved");
    }


    void TestParsesGemmaJsonToolCallEnvelope()
    {
        const auto calls = TryParseToolCalls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"set_fan_speed","arguments":{"level":3}},{"name":"set_ac","arguments":{"enabled":false}}],"content":""})",
            { "set_fan_speed", "set_ac" });
        Expect(!calls.is_null(), "Gemma JSON tool-call envelopes must parse");
        if (calls.is_null())
        {
            return;
        }

        Expect(calls.size() == 2, "all Gemma JSON envelope calls must be preserved");
        Expect(
            calls.at(0).at("function").at("name") == "set_fan_speed" && ExtractArguments(calls).at("level") == 3,
            "the first Gemma JSON envelope call must preserve its arguments");
        Expect(
            calls.at(1).at("function").at("name") == "set_ac" && nlohmann::json::parse(calls.at(1).at("function").at("arguments").get<std::string>()).at("enabled") == false,
            "the second Gemma JSON envelope call must preserve its arguments");

        const auto wrapped_calls = TryParseToolCalls(
            ToolCallFormat::Gemma,
            R"(<|tool_call>{"tool_calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":""}<tool_call|>)",
            { "set_ac" });
        Expect(
            !wrapped_calls.is_null() && wrapped_calls.size() == 1 && wrapped_calls.at(0).at("function").at("name") == "set_ac",
            "wrapped Gemma JSON tool-call envelopes must parse");
    }

    void TestRejectsUnsafeGemmaJsonToolCallEnvelopes()
    {
        const auto mixed_content = TryParseToolCalls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":"I also answered in prose"})",
            { "set_ac" });
        Expect(mixed_content.is_null(), "Gemma JSON envelopes with prose must fail closed");

        const auto unknown_tool = TryParseToolCalls(
            ToolCallFormat::Gemma,
            R"({"tool_calls":[{"name":"delete_everything","arguments":{}}],"content":""})",
            { "set_ac" });
        Expect(unknown_tool.is_null(), "Gemma JSON envelopes must enforce the tool allowlist");
    }

    void TestStreamsGemmaJsonToolCallEnvelope()
    {
        ToolCallStreamParser parser(ToolCallFormat::Gemma, { "set_ac" });
        Expect(
            parser.Add(R"({"tool_)", false).empty(),
            "a partial Gemma JSON envelope must remain buffered");
        const auto events = parser.Add(
            R"(calls":[{"name":"set_ac","arguments":{"enabled":false}}],"content":""})",
            true);
        Expect(events.size() == 1, "a complete Gemma JSON envelope must emit one event");
        if (events.size() != 1)
        {
            return;
        }
        const auto* calls = std::get_if<ToolCallStreamParser::ToolCalls>(events.data());
        Expect(calls != nullptr, "the Gemma JSON envelope event must be structured tool calls");
        if (calls != nullptr)
        {
            Expect(calls->Calls.size() == 1, "the streamed Gemma envelope call must be preserved");
        }

        for (const auto content_value :
             { std::string_view(R"("")"), std::string_view("null") })
        {
            ToolCallStreamParser content_first_parser(ToolCallFormat::Gemma, { "set_ac" });
            const std::string    prefix =
                std::string(R"({"content":)") + std::string(content_value) + R"(,"tool_)";
            Expect(
                content_first_parser.Add(prefix, false).empty(),
                "a content-first Gemma envelope prefix must remain buffered");
            const auto content_first_events = content_first_parser.Add(
                R"(calls":[{"name":"set_ac","arguments":{"enabled":false}}]})",
                true);
            Expect(
                content_first_events.size() == 1,
                "a content-first Gemma envelope must emit one event");
            if (content_first_events.size() == 1)
            {
                const auto* content_first_calls =
                    std::get_if<ToolCallStreamParser::ToolCalls>(content_first_events.data());
                Expect(
                    content_first_calls != nullptr && content_first_calls->Calls.size() == 1,
                    "empty and null content-first envelopes must emit structured tool calls");
            }
        }

        ToolCallStreamParser wrapped_parser(ToolCallFormat::Gemma, { "set_ac" });
        Expect(
            wrapped_parser.Add(R"(<|tool_call>{"tool_calls":)", false).empty(),
            "a partial wrapped Gemma JSON envelope must remain buffered");
        const auto wrapped_events = wrapped_parser.Add(
            R"([{"name":"set_ac","arguments":{"enabled":false}}],"content":""}<tool_call|>)",
            true);
        Expect(
            wrapped_events.size() == 1,
            "a complete wrapped Gemma JSON envelope must emit one event");
        if (wrapped_events.size() != 1)
        {
            return;
        }
        const auto* wrapped_calls =
            std::get_if<ToolCallStreamParser::ToolCalls>(wrapped_events.data());
        Expect(
            wrapped_calls != nullptr && wrapped_calls->Calls.size() == 1,
            "the streamed wrapped Gemma envelope must be structured tool calls");
    }

    void TestStreamsNonToolGemmaJsonWithoutWaitingForEnd()
    {
        ToolCallStreamParser parser(ToolCallFormat::Gemma, { "set_ac" });
        Expect(
            parser.Add("{", false).empty(),
            "an opening JSON brace must remain undecided");

        const auto events = parser.Add(R"("answer":42})", false);
        Expect(
            events.size() == 1,
            "a non-tool Gemma JSON key must release buffered content before the stream ends");
        if (events.size() == 1)
        {
            const auto* content = std::get_if<ToolCallStreamParser::Content>(events.data());
            Expect(
                content != nullptr && content->Text == R"({"answer":42})",
                "the released Gemma JSON content must preserve all buffered bytes");
        }

        ToolCallStreamParser content_parser(ToolCallFormat::Gemma, { "set_ac" });
        Expect(
            content_parser.Add(R"({"content":")", false).empty(),
            "a content value that may still be empty must remain undecided");
        const auto content_events = content_parser.Add(R"(hello"})", false);
        Expect(
            content_events.size() == 1,
            "non-empty content must be released before the stream ends");
        if (content_events.size() == 1)
        {
            const auto* content =
                std::get_if<ToolCallStreamParser::Content>(content_events.data());
            Expect(
                content != nullptr && content->Text == R"({"content":"hello"})",
                "non-empty content-first JSON must preserve all buffered bytes");
        }
    }

    // Exercise the same reasoning -> tool parser boundary as CLI HTTP and Neat Core.
    void TestGptossHarmonyPipeline()
    {
        using simaai::llima::ReasoningFormat;
        using simaai::llima::ReasoningStreamParser;
        const auto format = GetToolCallFormatForModel("llm-gpt_oss");
        Expect(format == ToolCallFormat::GptOss, "GPT-OSS must select Harmony tool parsing");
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
                        for (const auto& event : reasoning.Add(chunk, done))
                        {
                            if (event.Reasoning)
                            {
                                analysis += event.Text;
                            }
                            else
                            {
                                content += event.Text;
                                Expect(tools.Add(event.Text).empty(),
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
                    const auto calls    = TryParseToolCalls(format, content, { "get" });
                    const auto streamed = tools.Add("", true);
                    Expect(!calls.is_null(), "Harmony recipient must reach non-streaming tool parsing");
                    const auto* event = streamed.size() == 1 ? std::get_if<ToolCallStreamParser::ToolCalls>(streamed.data()) : nullptr;
                    Expect(event != nullptr, "Harmony recipient must reach streaming tool parsing");
                    if (!calls.is_null() && event)
                    {
                        Expect(calls[0]["function"]["name"] == "get" && ExtractArguments(calls) == nlohmann::json::parse(arguments),
                               "Harmony names and nested arguments must be preserved");
                        Expect(event->Calls[0]["function"] == calls[0]["function"],
                               "streaming and non-streaming Harmony calls must agree");
                    }
                    Expect(analysis == (enabled && message.starts_with("<|channel|>analysis") ? "Choose a tool." : ""),
                           "Harmony headers must not leak into reasoning");
                }
            }
        }

        Expect(TryParseToolCalls(format, messages[0], { "other" }).is_null(),
               "Harmony must retain the existing allowed-tool validation");
        Expect(TryParseToolCalls(format,
                                 "to=functions.get<|channel|>commentary json<|message|>{",
                                 { "get" })
                   .is_null(),
               "truncated Harmony arguments must not create a tool call");
        Expect(!TryParseToolCalls(format,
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
                for (const auto& event : reasoning.Add(std::string_view(&c, 1)))
                {
                    if (!event.Reasoning)
                    {
                        content += event.Text;
                    }
                }
            }
            for (const auto& event : reasoning.Add("", true))
            {
                if (!event.Reasoning)
                {
                    content += event.Text;
                }
            }
            Expect(content == "An ordinary answer.", "ordinary Harmony answers must remain intact");
            const auto events = tools.Add(content, true);
            Expect(events.size() == 1 && std::holds_alternative<ToolCallStreamParser::Content>(events[0]),
                   "ordinary Harmony answers must stay content");
        }
    }

    void TestPreservesStreamContentProvenance()
    {
        ToolCallStreamParser parser(ToolCallFormat::Lfm, { "send" });

        const auto undecided = parser.Add("<", false, true);
        Expect(undecided.empty(), "a partial LFM marker must remain buffered");

        const auto content = parser.Add("ordinary", false, false);
        Expect(content.size() == 2, "buffered draft and target chunks must remain separate");
        if (content.size() == 2)
        {
            const auto* draft  = std::get_if<ToolCallStreamParser::Content>(content.data());
            const auto* target = std::get_if<ToolCallStreamParser::Content>(&content[1]);
            Expect(
                draft != nullptr && draft->Text == "<" && draft->FromDraft,
                "the buffered draft chunk must retain its provenance");
            Expect(
                target != nullptr && target->Text == "ordinary" && !target->FromDraft,
                "the target chunk must retain its provenance");
        }

        const auto later_draft = parser.Add(" draft", false, true);
        Expect(later_draft.size() == 1, "content mode must emit subsequent chunks");
        if (later_draft.size() == 1)
        {
            const auto* event = std::get_if<ToolCallStreamParser::Content>(later_draft.data());
            Expect(
                event != nullptr && event->Text == " draft" && event->FromDraft,
                "content mode must propagate draft provenance");
        }
    }

} // namespace

int main()
{
    TestParsesQwen35XmlToolCalls();
    TestRejectsInvalidQwen35XmlToolCalls();
    TestPreservesArgumentOrder();
    TestStreamsQwen35XmlToolCalls();
    TestRejectsPrematureLfmStringClose();
    TestQuotesCompleteGemmaKeys();
    TestParsesGemmaJsonToolCallEnvelope();
    TestRejectsUnsafeGemmaJsonToolCallEnvelopes();
    TestStreamsGemmaJsonToolCallEnvelope();
    TestStreamsNonToolGemmaJsonWithoutWaitingForEnd();
    TestPreservesStreamContentProvenance();
    TestGptossHarmonyPipeline();

    if (s_Failures != 0)
    {
        std::cerr << s_Failures << " tool-call parser assertion(s) failed\n";
        return 1;
    }
    std::cout << "Tool-call parser tests passed\n";
    return 0;
}
