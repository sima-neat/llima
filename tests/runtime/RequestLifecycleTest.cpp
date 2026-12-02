#include "language/LanguageModelState.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

using namespace simaai::llima;

namespace
{
    void Require(bool value, const char* message)
    {
        if (!value)
        {
            throw std::runtime_error(message);
        }
    }

    void CheckCancellation()
    {
        InterruptCounter target { 0 }, draft { 0 };
        auto             request = [&](std::stop_token token) {
            return RequestState { { {}, 32 }, std::move(token), RequestState::Interrupt(target), RequestState::Interrupt(draft) };
        };
        std::stop_source first, second;
        auto             a = request(first.get_token());
        auto             b = request(second.get_token());
        first.request_stop();
        Require(a.IsCancelled() && !b.IsCancelled(), "A late stop reached the next request");
        Require(request(first.get_token()).IsCancelled(), "A stop issued before admission was lost");
        ++draft;
        Require(b.IsCancelled(), "Stopping the draft did not interrupt its request");
        auto next = request({});
        Require(!next.IsCancelled(), "A legacy interrupt carried over to a new request");
        ++target;
        Require(next.IsCancelled(), "Stopping the target did not interrupt its request");

        TextStreamer   stream(nullptr);
        RequestControl control({}, 32, stream);
        auto           without_request = [&](auto&& operation) {
            bool rejected = false;
            try
            {
                operation();
            }
            catch (const std::logic_error&)
            {
                rejected = true;
            }
            Require(rejected, "Execution without a request was accepted");
        };
        without_request([&] { control.GetLimits(); });
        without_request([&] { static_cast<void>(control.IsCancelled()); });
        control.Active = &next;
        Require(&control.GetLimits() == &next.Limits && control.IsCancelled(),
                "Execution did not use its active request");
    }

    void CheckStreamer()
    {
        // The only input token is a preserved marker. It never needs a tokenizer or model.
        TextStreamer stream(nullptr);
        stream.SetPerformanceSummaryEnabled(false);
        std::string                  text;
        bool                         ended = false;
        TextStreamer::RequestOptions options;
        options.PreservedMarkers = PreservedTokens { { 42, "<tool>" } };
        options.Callbacks.Text   = [&](const std::string& chunk, bool end, bool) {
            text += chunk;
            ended = end;
        };
        stream.BeginRequest(std::move(options));
        stream.SetTextCallback([](const std::string&, bool, bool) { throw std::runtime_error("last callback"); });
        stream.Push(DecodeCallbackType::Ttft, 42, 0.1);
        stream.Finish();
        Require(ended && text == "<tool>", "A default override changed a running stream");

        stream.Begin();
        stream.Push(DecodeCallbackType::Stop, 0, 0);
        stream.WaitStreaming();
        bool reported = false;
        try
        {
            stream.Finish();
        }
        catch (const std::runtime_error& error)
        {
            reported = std::string_view(error.what()) == "last callback";
        }
        Require(reported, "The owning request lost its final callback error");
        stream.WaitStreaming();
        stream.Finish();

        int completions = 0;
        stream.SetTextCallback([&](const std::string&, bool end, bool) { if (end) { ++completions; 
} });
        TextStreamer::RequestOptions muted;
        muted.Streaming = false;
        stream.BeginRequest(std::move(muted));
        stream.Push(DecodeCallbackType::Stop, 0, 0);
        stream.Finish();
        Require(completions == 0, "A muted request emitted callbacks");
        stream.Begin();
        stream.Finish();
        Require(completions == 1, "A callback error or a mute leaked into the next request");
    }
} // namespace

int main()
{
    try
    {
        CheckCancellation();
        CheckStreamer();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Request cancellation and callback lifecycle passed\n";
}
