#include <dlfcn.h>
#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <simaai/gst-api.h>
#include <simaai/runtime/backends/mla.h>
#include <spdlog/common.h>

#include "MlaBuffer.hpp"
#include "RuntimeTestUtils.hpp"
#include "VisionLanguageModel.hpp"
#include "mla/RuntimeContext.hpp"

namespace
{

    namespace direct = simaai::neat::processmla;
    using Error      = simaai::neat::internal::dmabuf::Error;
    using Bytes      = std::vector<std::vector<std::uint8_t>>;

    constexpr const char* VisionElfEnv = "SIMA_TEST_VISION_MLA_ELF";
    constexpr const char* Scenarios[]  = { "vision_first", "llima_first", "vision_released", "llima_disconnected",
                                           "concurrent" };
    constexpr int LlimaPriority        = 10;
    constexpr std::uint8_t Sentinel    = 0xa5;

    void require(bool value, const std::string& message, const Error& error = {})
    {
        if (!value) { throw std::runtime_error(error.code ? message + ": " + error.message() : message); }
    }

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

    // The documented rule: the process context runs at its first opener's request,
    // or at the inherited nice value without one, and MLA_CTX_PRIORITY overrides both.
    int get_expected_priority(std::optional<int> first_request)
    {
        if (const char* forced = std::getenv("MLA_CTX_PRIORITY")) { return std::stoi(forced); }
        if (first_request) { return *first_request; }
        errno          = 0;
        const int nice = ::getpriority(PRIO_PROCESS, 0);
        require(errno == 0, "getpriority failed");
        return nice;
    }

    int get_applied_priority()
    {
        Error error;
        const auto lease = direct::DirectMlaContext::acquire(std::nullopt, &error);
        require(lease != nullptr, "Shared MLA context lease failed", error);
        return lease->appliedGroupPriority();
    }

    // Drives one compiled vision program through Runner's public MLA API, as a
    // vision Runner user in the same process does. It opens the context without a priority request.
    class VisionProgram
    {
    public:

        explicit VisionProgram(const std::string& path)
        {
            Error error;
            lease_ = direct::DirectMlaContext::acquire(std::nullopt, &error);
            require(lease_ != nullptr, "Vision context lease failed", error);
            model_ = direct::DirectMlaModel::load(path, &error);
            require(model_ != nullptr, "Vision program load failed", error);
            for (const int length : model_->ifmLengths()) { inputs_.push_back(allocate(length, inputs_.size())); }
            for (const int length : model_->ofmLengths()) { outputs_.push_back(allocate(length, outputs_.size())); }
            for (auto& input : inputs_)
            {
                std::vector<std::uint8_t> pattern(input->get_num_elems());
                for (std::size_t i = 0; i < pattern.size(); ++i) { pattern[i] = static_cast<std::uint8_t>(i * 31 + 7); }
                input->upload(pattern.data());
            }
            input_extents_  = import_extents(inputs_, input_imports_);
            output_extents_ = import_extents(outputs_, output_imports_);
            require(job_.prepareMemoryAccessV1(inputs_.size() + outputs_.size(), &error), "Vision job setup failed",
                    error);
        }

        int get_priority() const { return lease_->appliedGroupPriority(); }

        Bytes run()
        {
            Error error;
            const std::vector<std::uint8_t> sentinel(max_output_, Sentinel);
            for (auto& output : outputs_) { output->upload(sentinel.data()); }
            require(model_->prepareExtents(input_extents_, output_extents_, &binding_, &error), "Vision prepare failed",
                    error);
            require(model_->submit(binding_, &job_, std::numeric_limits<std::uint32_t>::max(), &error),
                    "Vision submit failed", error);
            if (!job_.wait(&error))
            {
                // The device may still own the buffers; leave them to process teardown.
                std::cerr << "Vision wait failed: " << error.message() << '\n';
                std::_Exit(1);
            }
            Bytes result;
            for (const auto& output : outputs_)
            {
                auto& bytes = result.emplace_back(output->get_num_elems());
                output->download(bytes.data());
                require(std::ranges::any_of(bytes, [](auto byte) { return byte != Sentinel; }),
                        "Vision program left an output untouched");
            }
            return result;
        }

    private:

        std::unique_ptr<simaai::llima::MlaBuffer> allocate(int length, std::size_t index)
        {
            auto buffer = std::make_unique<simaai::llima::MlaBuffer>(
                "vision_" + std::to_string(index), std::vector<size_t> { static_cast<size_t>(length) }, "int8", false);
            buffer->allocate();
            max_output_ = std::max(max_output_, static_cast<std::size_t>(length));
            return buffer;
        }

        static std::vector<direct::DirectMlaExtent>
        import_extents(const std::vector<std::unique_ptr<simaai::llima::MlaBuffer>>& buffers,
                       std::vector<direct::DirectMlaImport>& imports)
        {
            std::vector<direct::DirectMlaExtent> result;
            imports.reserve(buffers.size());
            for (const auto& buffer : buffers)
            {
                Error error;
                auto import = direct::DirectMlaImport::create(buffer->get_dmabuf_fd(), &error);
                require(import.has_value(), "Vision buffer import failed", error);
                imports.push_back(std::move(*import));
                result.push_back({ &imports.back(), 0 });
            }
            return result;
        }

        std::unique_ptr<direct::DirectMlaContext> lease_;
        std::unique_ptr<direct::DirectMlaModel> model_;
        std::vector<std::unique_ptr<simaai::llima::MlaBuffer>> inputs_, outputs_;
        std::size_t max_output_ = 0;
        std::vector<direct::DirectMlaImport> input_imports_, output_imports_;
        std::vector<direct::DirectMlaExtent> input_extents_, output_extents_;
        direct::DirectMlaPreparedBinding binding_;
        direct::DirectMlaJob job_ { direct::DirectMlaCollection::Caller };
    };

    std::vector<uint32_t> generate(simaai::llima::VisionLanguageModel& model)
    {
        auto chat = model.create_chat();
        chat.add_query("Name one primary colour.");
        s_max_outstanding_jobs = 0;
        const auto result      = model.generate(chat, { .max_new_tokens = 8, .performance_summary = false });
        require(result.finish != simaai::llima::FinishReason::Cancelled && !result.token_ids.empty(),
                "LLiMa generated no tokens");
        constexpr auto limit = simaai::llima::RuntimeContext::MaxOutstandingJobs;
        require(s_max_outstanding_jobs == limit, "LLiMa kept up to " + std::to_string(s_max_outstanding_jobs)
                                                     + " MLA jobs outstanding, not " + std::to_string(limit));
        return result.token_ids;
    }

    // Runs vision frames on one thread while LLiMa generates on another. LLiMa
    // generates at least twice, and until a vision frame was submitted during a generation.
    void run_concurrently(VisionProgram& vision,
                          const Bytes& vision_solo,
                          simaai::llima::VisionLanguageModel& language,
                          const std::vector<uint32_t>& tokens_solo)
    {
        constexpr int max_generations = 10;
        std::atomic<bool> generating = true, in_generation = false;
        std::atomic<std::size_t> overlapped = 0;
        std::exception_ptr vision_failure, language_failure;
        std::size_t frames = 0;
        std::thread frames_thread([&] {
            try
            {
                while (generating || frames < 2)
                {
                    const bool during_generation = in_generation;
                    require(vision.run() == vision_solo, "Concurrent vision output differs from its solo output");
                    ++frames;
                    if (during_generation) { ++overlapped; }
                }
            }
            catch (...)
            {
                vision_failure = std::current_exception();
            }
        });
        try
        {
            for (int i = 0; i < max_generations && (i < 2 || overlapped == 0); ++i)
            {
                in_generation     = true;
                const auto tokens = generate(language);
                in_generation     = false;
                require(tokens == tokens_solo, "Concurrent LLiMa tokens differ from its solo tokens");
            }
        }
        catch (...)
        {
            language_failure = std::current_exception();
        }
        in_generation = false;
        generating    = false;
        frames_thread.join();
        if (vision_failure) { std::rethrow_exception(vision_failure); }
        if (language_failure) { std::rethrow_exception(language_failure); }
        require(overlapped > 0, "No vision frame was submitted while LLiMa was generating");
        std::cout << "SHARED_MLA concurrent vision frames=" << frames << " during_generation=" << overlapped << '\n';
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

int main(int argc, char** argv)
{
    const std::string scenario = argc == 2 ? argv[1] : "";
    if (std::ranges::find(Scenarios, scenario) == std::end(Scenarios))
    {
        std::cerr << "Usage: " << argv[0]
                  << " vision_first|llima_first|vision_released|llima_disconnected|concurrent\n";
        return 2;
    }
    try
    {
        const std::string elf = simaai::llima::test::get_env_value(VisionElfEnv);
        require(!elf.empty(), std::string(VisionElfEnv) + " must name a compiled vision MLA program");
        require(std::filesystem::is_regular_file(elf), std::string(VisionElfEnv) + " is not a file: " + elf);
        const auto model_dir = simaai::llima::test::resolve_model_dir("SIMA_TEST_LLIMA_TEXT_MODEL",
                                                                      simaai::llima::test::DefaultTextModelName,
                                                                      "LLiMa text", "devkit/vlm_config.json");
        std::optional<simaai::llima::test::Connection> connection;
        std::optional<VisionProgram> vision;
        Bytes vision_solo;
        std::optional<simaai::llima::VisionLanguageModel> language;
        std::vector<uint32_t> tokens_solo;
        const auto start_language = [&] {
            connection.emplace("/tmp/sima_lmm_shared_mla_process_test.log", spdlog::level::info);
            language.emplace(model_dir);
            tokens_solo = generate(*language);
        };
        const auto start_vision = [&] {
            vision.emplace(elf);
            vision_solo = vision->run();
        };
        const bool vision_opens = scenario != "llima_first" && scenario != "llima_disconnected";
        if (vision_opens)
        {
            start_vision();
            start_language();
        }
        else
        {
            start_language();
            start_vision();
        }
        const int expected = get_expected_priority(vision_opens ? std::nullopt : std::optional<int>(LlimaPriority));
        require(vision->get_priority() == expected && get_applied_priority() == expected,
                "Applied group priority " + std::to_string(get_applied_priority()) + " is not the first opener's "
                    + std::to_string(expected));
        std::cout << "SHARED_MLA applied_group_priority=" << expected << '\n';

        if (scenario == "concurrent") { run_concurrently(*vision, vision_solo, *language, tokens_solo); }
        else
        {
            require(vision->run() == vision_solo, "Vision output changed after LLiMa ran");
            require(generate(*language) == tokens_solo, "LLiMa tokens changed after vision ran");
        }
        if (scenario == "vision_released")
        {
            vision.reset();
            require(generate(*language) == tokens_solo, "LLiMa tokens changed after vision was released");
        }
        if (scenario == "llima_disconnected")
        {
            language.reset();
            connection->close();
            connection.reset();
            require(vision->run() == vision_solo, "Vision output changed after LLiMa disconnected");
        }
        language.reset();
        if (connection) { connection->close(); }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Shared MLA process test failed (" << scenario << "): " << error.what() << '\n';
        return 1;
    }
    std::cout << "Shared MLA process test passed: " << scenario << '\n';
    return 0;
}
