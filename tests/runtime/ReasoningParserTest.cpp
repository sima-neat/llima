#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include "ReasoningParser.hpp"

using simaai::llima::GetReasoningFormatForModel;
using simaai::llima::ReasoningFormat;
using simaai::llima::ReasoningStreamParser;

namespace
{

    struct ParsedText
    {
        std::string       Reasoning;
        std::string       Content;
        std::vector<bool> ReasoningProvenance;
        std::vector<bool> ContentProvenance;
    };

    void AppendEvents(
        ParsedText&                                      parsed,
        const std::vector<ReasoningStreamParser::Event>& events)
    {
        for (auto& event : events)
        {
            if (event.Reasoning)
            {
                parsed.Reasoning += event.Text;
                parsed.ReasoningProvenance.push_back(event.FromDraft);
            }
            else
            {
                parsed.Content += event.Text;
                parsed.ContentProvenance.push_back(event.FromDraft);
            }
        }
    }

    void AssertNoMarkers(const ParsedText& parsed)
    {
        const auto combined = parsed.Reasoning + parsed.Content;
        assert(combined.find("<think>") == std::string::npos);
        assert(combined.find("</think>") == std::string::npos);
        assert(combined.find("<|channel>") == std::string::npos);
        assert(combined.find("<channel|>") == std::string::npos);
        assert(combined.find("<|channel|>") == std::string::npos);
        assert(combined.find("<|message|>") == std::string::npos);
    }

    void TestModelMapping()
    {
        assert(GetReasoningFormatForModel("llm-qwen3") == ReasoningFormat::Qwen);
        assert(GetReasoningFormatForModel("vlm-qwen3_vl") == ReasoningFormat::Qwen);
        assert(GetReasoningFormatForModel("llm-qwen3_5") == ReasoningFormat::Qwen);
        assert(GetReasoningFormatForModel("vlm-qwen3_5_vl") == ReasoningFormat::Qwen);
        assert(GetReasoningFormatForModel("vlm-gemma4") == ReasoningFormat::Gemma4);
        assert(GetReasoningFormatForModel("llm-qwen2") == ReasoningFormat::None);
    }

    void TestQwenGeneratedOpenAndSplitClose()
    {
        ReasoningStreamParser parser(ReasoningFormat::Qwen, true);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("\n<thi"));
        AppendEvents(parsed, parser.Add("nk>reasoning </thi", false, true));
        AppendEvents(parsed, parser.Add("nk>final", true));

        assert(parsed.Reasoning == "reasoning ");
        assert(parsed.Content == "final");
        assert(parsed.ReasoningProvenance == std::vector<bool>({ true }));
        assert(parsed.ContentProvenance == std::vector<bool>({ false }));
        AssertNoMarkers(parsed);
    }

    void TestQwenPromptOpenedAndTruncated()
    {
        ReasoningStreamParser complete(ReasoningFormat::Qwen, true);
        ParsedText            parsed;
        AppendEvents(parsed, complete.Add("reasoning", false, true));
        AppendEvents(parsed, complete.Add("</think>answer", true, false));
        assert(parsed.Reasoning == "reasoning");
        assert(parsed.Content == "answer");
        assert(parsed.ReasoningProvenance == std::vector<bool>({ true }));
        assert(parsed.ContentProvenance == std::vector<bool>({ false }));

        ReasoningStreamParser truncated(ReasoningFormat::Qwen, true);
        ParsedText            truncated_text;
        AppendEvents(truncated_text, truncated.Add("unfinished</thi", true));
        assert(truncated_text.Reasoning == "unfinished");
        assert(truncated_text.Content.empty());
        AssertNoMarkers(truncated_text);
    }

    void TestGemmaGeneratedAndPromptOpenedBoundaries()
    {
        ReasoningStreamParser generated(ReasoningFormat::Gemma4, true);
        ParsedText            parsed;
        AppendEvents(parsed, generated.Add("\n<|channel>tho"));
        AppendEvents(parsed, generated.Add("ught\nreason", false, true));
        AppendEvents(parsed, generated.Add("ing<channel"));
        AppendEvents(parsed, generated.Add("|>answer", true));
        assert(parsed.Reasoning == "reasoning");
        assert(parsed.Content == "answer");
        assert(parsed.ReasoningProvenance == std::vector<bool>({ true, false }));
        AssertNoMarkers(parsed);

        ReasoningStreamParser prompt_opened(ReasoningFormat::Gemma4, true, true);
        ParsedText            continued;
        AppendEvents(continued, prompt_opened.Add("tool result reasoning<channel|>done", true));
        assert(continued.Reasoning == "tool result reasoning");
        assert(continued.Content == "done");
        AssertNoMarkers(continued);
    }

    // gpt-oss tags every message with a channel header. Reasoning ends at any header,
    // and the role name that precedes it must not reach the output.
    void TestGptossAnalysisToFinal()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("<|channel|>analysis<|message|>Need answer."));
        // The role arrives before the header it belongs to, in its own chunk.
        AppendEvents(parsed, parser.Add("assistant"));
        AppendEvents(parsed, parser.Add("<|channel|>final<|message|>Paris is the capital of France.", true));

        assert(parsed.Reasoning == "Need answer.");
        assert(parsed.Content == "Paris is the capital of France.");
        AssertNoMarkers(parsed);
    }

    void TestGptossCommentaryIsHiddenButFinalSurvives()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("<|channel|>analysis<|message|>thinking."));
        AppendEvents(parsed, parser.Add("<|channel|>commentary<|message|>aside."));
        AppendEvents(parsed, parser.Add("<|channel|>final<|message|>answer.", true));

        // A plain commentary message is the model talking to itself.
        assert(parsed.Reasoning == "thinking.aside.");
        assert(parsed.Content == "answer.");
        AssertNoMarkers(parsed);
    }

    void TestGptossToolCallCommentaryIsShown()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, true);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("<|channel|>analysis<|message|>pick a tool."));
        AppendEvents(
            parsed,
            parser.Add("<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}", true));

        assert(parsed.Reasoning == "pick a tool.");
        assert(parsed.Content == "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}");
    }

    void TestGptossHiddenReasoningStillYieldsFinal()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, false);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("<|channel|>analysis<|message|>thinking."));
        AppendEvents(parsed, parser.Add("<|channel|>commentary<|message|>aside."));
        AppendEvents(parsed, parser.Add("<|cha"));
        AppendEvents(parsed, parser.Add("nnel|>final<|mess"));
        AppendEvents(parsed, parser.Add("age|>The final answer must remain visible.", true));

        assert(parsed.Reasoning.empty());
        assert(parsed.Content == "The final answer must remain visible.");
        AssertNoMarkers(parsed);
    }

    // A response that ends on commentary never reaches a final channel, so the answer
    // has to come out of the commentary message or it is lost.
    void TestGptossToolCallCommentaryWithoutFinal()
    {
        ReasoningStreamParser parser(ReasoningFormat::GptOss, false);
        ParsedText            parsed;
        AppendEvents(parsed, parser.Add("<|channel|>analysis<|message|>pick a tool."));
        AppendEvents(
            parsed,
            parser.Add("<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}", true));

        assert(parsed.Reasoning.empty());
        assert(parsed.Content == "<|start|>assistant to=functions.get<|channel|>commentary json<|message|>{\"a\":1}");
    }

    void TestDisabledAndUnsupportedPassThrough()
    {
        for (auto parser : {
                 ReasoningStreamParser(ReasoningFormat::Qwen, false),
                 ReasoningStreamParser(ReasoningFormat::None, true),
             })
        {
            ParsedText parsed;
            AppendEvents(parsed, parser.Add("ordinary answer", true, true));
            assert(parsed.Reasoning.empty());
            assert(parsed.Content == "ordinary answer");
            assert(parsed.ContentProvenance == std::vector<bool>({ true }));
        }
    }

} // namespace

int main()
{
    TestModelMapping();
    TestQwenGeneratedOpenAndSplitClose();
    TestQwenPromptOpenedAndTruncated();
    TestGemmaGeneratedAndPromptOpenedBoundaries();
    TestGptossAnalysisToFinal();
    TestGptossCommentaryIsHiddenButFinalSurvives();
    TestGptossToolCallCommentaryIsShown();
    TestGptossHiddenReasoningStillYieldsFinal();
    TestGptossToolCallCommentaryWithoutFinal();
    TestDisabledAndUnsupportedPassThrough();
    std::cout << "reasoning parser tests passed\n";
    return 0;
}
