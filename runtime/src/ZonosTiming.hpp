#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace simaai::llima::ZonosTiming
{
    using Clock       = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::nanoseconds;

    struct Event
    {
        int parent;
        std::string phase;
        int step;
        std::string label, detail;
        int64_t start, duration;
    };

    struct Request;
    inline thread_local Request* active = nullptr;
    inline bool enabled()
    {
        return active != nullptr;
    }

    // Buffer the trace on the synthesis thread. File I/O happens after synthesis.
    struct Request
    {
        Request* previous = active;
        std::ofstream output;
        std::vector<Event> events;
        Clock::time_point origin;
        std::string_view phase = "setup";
        int step = -1, parent = -1;

        Request()
        {
            const char* dir = std::getenv("SIMA_LLIMA_ZONOS_TIMING_DIR");
            if (!dir || !*dir) { return; }
            static std::atomic<unsigned> sequence { 0 };
            const std::string name = "zonos-" + std::to_string(getpid()) + "-" + std::to_string(++sequence) + ".tsv";
            output.open(std::filesystem::path(dir) / name);
            if (!output)
            {
                std::fprintf(stderr, "Cannot write ZONOS timing trace in %s\n", dir);
                return;
            }
            events.reserve(32768);
            origin = Clock::now();
            active = this;
        }

        ~Request()
        {
            if (active != this) { return; }
            active = previous;
            output << "id\tparent\tphase\tstep\tlabel\tdetail\tstart_ns\tduration_ns\n";
            for (size_t i = 0; i < events.size(); ++i)
            {
                const auto& e = events[i];
                output << i << '\t' << e.parent << '\t' << e.phase << '\t' << e.step << '\t' << e.label << '\t'
                       << e.detail << '\t' << e.start << '\t' << e.duration << '\n';
            }
        }

        int64_t now() const { return std::chrono::duration_cast<Nanoseconds>(Clock::now() - origin).count(); }
    };

    class Span
    {
        Request* r_ = active;
        int index_  = -1;

    public:

        explicit Span(std::string_view label, std::string_view detail = {})
        {
            if (!r_) { return; }
            index_ = static_cast<int>(r_->events.size());
            r_->events.push_back({ r_->parent, std::string(r_->phase), r_->step, std::string(label),
                                   std::string(detail), r_->now(), 0 });
            r_->parent = index_;
        }
        ~Span()
        {
            if (!r_) { return; }
            auto& event    = r_->events[index_];
            event.duration = r_->now() - event.start;
            r_->parent     = event.parent;
        }
        Span(const Span&)            = delete;
        Span& operator=(const Span&) = delete;
    };

    template <class F>
    decltype(auto) measure(std::string_view label, F&& fn)
    {
        Span span(label);
        return fn();
    }

    class Step
    {
        // Set the phase before constructing the span. Restore it after the span closes.
        struct Context
        {
            Request* r = active;
            std::string_view old_phase;
            int old_step = -1;
            Context(std::string_view phase, int step)
            {
                if (!r) { return; }
                old_phase = r->phase;
                old_step  = r->step;
                r->phase  = phase;
                r->step   = step;
            }
            ~Context()
            {
                if (r)
                {
                    r->phase = old_phase;
                    r->step  = old_step;
                }
            }
        } context_;
        Span span_;

    public:

        Step(std::string_view phase, int step) : context_(phase, step), span_(phase) {}
    };

    // Runner metrics have no host start timestamp and do not contribute to host self time.
    inline void add_us(std::string_view label, std::string_view detail, uint64_t us)
    {
        if (!active) { return; }
        active->events.push_back({ active->parent, std::string(active->phase), active->step, std::string(label),
                                   std::string(detail), -1, static_cast<int64_t>(us * 1000) });
    }
} // namespace simaai::llima::ZonosTiming
