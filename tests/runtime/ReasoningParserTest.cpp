#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include "ReasoningParser.hpp"

using simaai::llima::get_reasoning_format_for_model;
using simaai::llima::ReasoningFormat;
using simaai::llima::ReasoningStreamParser;

namespace
{

    struct ParsedText
    {
        std::string       reasoning;
        std::string       content;
        std::vector<bool> reasoning_provenance;
        std::vector<bool> content_provenance;
    };

    void append_events(
        ParsedText&                                      parsed,
        const std::vector<ReasoningStreamParser::Event>& events)
    {
        for (auto& event : events)
        {
            if (event.reasoning)
            {
                parsed.reasoning += event.text;
                parsed.reasoning_provenance.push_back(event.from_draft);
            }
            else
            {
                parsed.content += event.text;
                parsed.content_provenance.push_back(event.from_draft);
            }
        }
    }

    void assert_no_markers(const ParsedText& parsed)
    {
        const auto combined = parsed.reasoning + parsed.content;
        assert(combined.find("<think>") == std::string::npos);
        assert(combined.find("</think>") == std::string::npos);
        assert(combined.find("<|channel>") == std::string::npos);
        assert(combined.find("<channel|>") == std::string::npos);
        assert(combined.find("<|channel|>") == std::string::npos);
        assert(combined.find("<|message|>") == std::string::npos);
    }

    void test_model_mapping()
    {
        assert(get_reasoning_format_for_model("llm-qwen3") == ReasoningFormat::Qwen);
        assert(get_reasoning_format_for_model("vlm-qwen3_vl") == ReasoningFormat::Qwen);
        assert(get_reasoning_format_for_model("llm-qwen3_5") == ReasoningFormat::Qwen);
        assert(get_reasoning_format_for_model("vlm-qwen3_5_vl") == ReasoningFormat::Qwen);
        assert(get_reasoning_format_for_model("vlm-gemma4") == ReasoningFormat::Gemma4);
        assert(get_reasoning_format_for_model("llm-qwen2") == ReasoningFormat::None);
    }

    void test_qwen_generated_open_and_split_close()
    {
        ReasoningStreamParser parser(ReasoningFormat::Qwen, true);
        ParsedText            parsed;
        append_events(parsed, parser.add("\n<thi"));
        append_events(parsed, parser.add("nk>reasoning </thi", false, true));
        append_events(parsed, parser.add("nk>final", true));

        assert(parsed.reasoning == "reasoning ");
        assert(parsed.content == "final");
        assert(parsed.reasoning_provenance == std::vector<bool>({ true }));
        assert(parsed.content_provenance == std::vector<bool>({ false }));
        assert_no_markers(parsed);
    }

    void test_qwen_prompt_opened_and_truncated()
    {
        ReasoningStreamParser complete(ReasoningFormat::Qwen, true);
        ParsedText            parsed;
        append_events(parsed, complete.add("reasoning", false, true));
        append_events(parsed, complete.add("</think>answer", true, false));
        assert(parsed.reasoning == "reasoning");
        assert(parsed.content == "answer");
        assert(parsed.reasoning_provenance == std::vector<bool>({ true }));
        assert(parsed.content_provenance == std::vector<bool>({ false }));

        ReasoningStreamParser truncated(ReasoningFormat::Qwen, true);
        ParsedText            truncated_text;
        append_events(truncated_text, truncated.add("unfinished</thi", true));
        assert(truncated_text.reasoning == "unfinished");
        assert(truncated_text.content.empty());
        assert_no_markers(truncated_text);
    }

    void test_gemma_generated_and_prompt_opened_boundaries()
    {
        ReasoningStreamParser generated(ReasoningFormat::Gemma4, true);
        ParsedText            parsed;
        append_events(parsed, generated.add("\n<|channel>tho"));
        append_events(parsed, generated.add("ught\nreason", false, true));
        append_events(parsed, generated.add("ing<channel"));
        append_events(parsed, generated.add("|>answer", true));
        assert(parsed.reasoning == "reasoning");
        assert(parsed.content == "answer");
        assert(parsed.reasoning_provenance == std::vector<bool>({ true, false }));
        assert_no_markers(parsed);

        ReasoningStreamParser prompt_opened(ReasoningFormat::Gemma4, true, true);
        ParsedText            continued;
        append_events(continued, prompt_opened.add("tool result reasoning<channel|>done", true));
        assert(continued.reasoning == "tool result reasoning");
        assert(continued.content == "done");
        assert_no_markers(continued);
    }

    // gpt-oss tags every message with a channel header. Reasoning ends at any header,
    // and the role name that precedes it must not reach the output.
    void test_gptoss_analysis_to_final()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        append_events(parsed, parser.add("<|channel|>analysis<|message|>Need answer."));
        // The role arrives before the header it belongs to, in its own chunk.
        append_events(parsed, parser.add("assistant"));
        append_events(parsed, parser.add("<|channel|>final<|message|>Paris is the capital of France.", true));

        assert(parsed.reasoning == "Need answer.");
        assert(parsed.content == "Paris is the capital of France.");
        assert_no_markers(parsed);
    }

    void test_gptoss_commentary_is_hidden_but_final_survives()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        append_events(parsed, parser.add("<|channel|>analysis<|message|>thinking."));
        append_events(parsed, parser.add("<|channel|>commentary<|message|>aside."));
        append_events(parsed, parser.add("<|channel|>final<|message|>answer.", true));

        // A plain commentary message is the model talking to itself.
        assert(parsed.reasoning == "thinking.aside.");
        assert(parsed.content == "answer.");
        assert_no_markers(parsed);
    }

    void test_gptoss_tool_call_commentary_is_shown()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        append_events(parsed, parser.add("<|channel|>analysis<|message|>pick a tool."));
        append_events(
            parsed,
            parser.add("<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}", true));

        assert(parsed.reasoning == "pick a tool.");
        assert(parsed.content == "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}");
    }

    void test_gptoss_hidden_reasoning_still_yields_final()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, false);
        ParsedText            parsed;
        append_events(parsed, parser.add("<|channel|>analysis<|message|>thinking."));
        append_events(parsed, parser.add("<|channel|>commentary<|message|>aside."));
        append_events(parsed, parser.add("<|cha"));
        append_events(parsed, parser.add("nnel|>final<|mess"));
        append_events(parsed, parser.add("age|>The final answer must remain visible.", true));

        assert(parsed.reasoning.empty());
        assert(parsed.content == "The final answer must remain visible.");
        assert_no_markers(parsed);
    }

    // A response that ends on commentary never reaches a final channel, so the answer
    // has to come out of the commentary message or it is lost.
    void test_gptoss_tool_call_commentary_without_final()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, false);
        ParsedText            parsed;
        append_events(parsed, parser.add("<|channel|>analysis<|message|>pick a tool."));
        append_events(
            parsed,
            parser.add("<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}", true));

        assert(parsed.reasoning.empty());
        assert(parsed.content == "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}");
    }

    void test_disabled_and_unsupported_pass_through()
    {
        for (auto parser : {
                 ReasoningStreamParser(ReasoningFormat::Qwen, false),
                 ReasoningStreamParser(ReasoningFormat::None, true),
             })
        {
            ParsedText parsed;
            append_events(parsed, parser.add("ordinary answer", true, true));
            assert(parsed.reasoning.empty());
            assert(parsed.content == "ordinary answer");
            assert(parsed.content_provenance == std::vector<bool>({ true }));
        }
    }

} // namespace

int main()
{
    test_model_mapping();
    test_qwen_generated_open_and_split_close();
    test_qwen_prompt_opened_and_truncated();
    test_gemma_generated_and_prompt_opened_boundaries();
    test_gptoss_analysis_to_final();
    test_gptoss_commentary_is_hidden_but_final_survives();
    test_gptoss_tool_call_commentary_is_shown();
    test_gptoss_hidden_reasoning_still_yields_final();
    test_gptoss_tool_call_commentary_without_final();
    test_disabled_and_unsupported_pass_through();
    std::cout << "reasoning parser tests passed\n";
    return 0;
}
