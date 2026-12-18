#include <dlfcn.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#include <simaai/gst-api.h>
#include <spdlog/common.h>

#include "RuntimeTestUtils.hpp"
#include "TestSupport.hpp"
#include "VisionLanguageModel.hpp"

using namespace simaai::llima;

namespace
{
    using simaai::llima::test::require;

    // Jobs a thread has submitted to MLA-RT and not yet reaped, and the most any thread had.
    thread_local std::size_t s_outstanding_jobs     = 0;
    std::atomic<std::size_t> s_max_outstanding_jobs = 0;

    template <typename T_Function>
    T_Function* get_next_symbol(const char* name)
    {
        auto* function = reinterpret_cast<T_Function*>(::dlsym(RTLD_NEXT, name));
        if (!function) { std::abort(); }
        return function;
    }

    void generate(const std::filesystem::path& path)
    {
        VisionLanguageModel model(path);
        auto chat = model.create_chat();
        chat.add_query("Name one primary colour.");
        s_max_outstanding_jobs = 0;
        const auto result      = model.generate(chat, { .max_new_tokens = 8, .performance_summary = false });
        require(result.finish != FinishReason::Cancelled && !result.token_ids.empty(), "LLiMa generated no tokens");
        // The documented limit, not RuntimeContext::MaxOutstandingJobs: changing that constant must fail here.
        constexpr std::size_t limit = 4;
        require(s_max_outstanding_jobs == limit, "LLiMa kept up to " + std::to_string(s_max_outstanding_jobs)
                                                     + " MLA jobs outstanding, not " + std::to_string(limit));
    }
} // namespace

// Wrap MLA-RT's submit and reap to count each thread's outstanding jobs.
extern "C" int mla_submit_async(mla_model_p model,
                                int input_count,
                                const mla_tensor inputs[],
                                int output_count,
                                const mla_tensor outputs[],
                                mla_job_h* job)
{
    static auto* const Submit = get_next_symbol<decltype(mla_submit_async)>("mla_submit_async");
    const int result          = Submit(model, input_count, inputs, output_count, outputs, job);
    if (result == 0)
    {
        ++s_outstanding_jobs;
        std::size_t seen = s_max_outstanding_jobs;
        while (seen < s_outstanding_jobs && !s_max_outstanding_jobs.compare_exchange_weak(seen, s_outstanding_jobs)) {}
    }
    return result;
}

extern "C" int mla_wait_for(mla_job_h job, std::uint32_t timeout_ms, std::uint64_t* latency_us, std::uint64_t* total_us)
{
    static auto* const WaitFor = get_next_symbol<decltype(mla_wait_for)>("mla_wait_for");
    const int result           = WaitFor(job, timeout_ms, latency_us, total_us);
    if (result != -ETIMEDOUT) { --s_outstanding_jobs; }
    return result;
}

extern "C" int mla_wait(mla_job_h job, std::uint64_t* latency_us, std::uint64_t* total_us)
{
    static auto* const Wait = get_next_symbol<decltype(mla_wait)>("mla_wait");
    const int result        = Wait(job, latency_us, total_us);
    --s_outstanding_jobs;
    return result;
}

int main()
{
    try
    {
        const auto path = test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL", test::DefaultTextModelName, "text",
                                                  "devkit/vlm_config.json");
        test::Connection connection("/tmp/sima_lmm_outstanding_mla_jobs_test.log", spdlog::level::info);
        generate(path);
        connection.close();
        std::cout << "OUTSTANDING_MLA_JOBS result=PASS\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "OUTSTANDING_MLA_JOBS result=FAIL error=" << error.what() << '\n';
        return 1;
    }
}
