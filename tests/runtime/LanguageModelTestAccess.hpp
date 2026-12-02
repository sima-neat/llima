#pragma once

#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

#include "language/LanguageModel.hpp"
#include "language/LanguageModelState.hpp"
#include <spdlog/sinks/base_sink.h>

namespace simaai::llima
{

    struct LanguageModelTestAccess
    {
        static uint16_t get_kv_cache_len(const LanguageModel& model) { return model.active_cache_->kv_cache_len; }
        static void     reset_cache(LanguageModel& model) { model.invalidate_prompt_reuse(); }
        static void     truncate_kv(LanguageModel& model, uint16_t length) { model.set_kv_cache_len(length); }
    };

    // Observe prefill positions and request cancellation from the generation thread.
    class GenerationTrace : public spdlog::sinks::base_sink<std::mutex>
    {
    public:

        static std::shared_ptr<GenerationTrace> install(spdlog::level::level_enum level = spdlog::level::info)
        {
            auto trace    = std::make_shared<GenerationTrace>();
            auto previous = spdlog::get("llima");
            auto logger   = std::make_shared<spdlog::logger>(
                "llima",
                previous->sinks().begin(),
                previous->sinks().end());
            logger->sinks().push_back(trace);
            logger->set_level(level);
            spdlog::drop("llima");
            spdlog::register_logger(logger);
            spdlog::set_default_logger(logger);
            return trace;
        }

        void reset()
        {
            std::lock_guard<std::mutex> lock(mutex_);
            positions_.clear();
            stop_.reset();
        }

        void cancel_at(std::string_view prefix, const std::stop_source& stop)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cancel_prefix_     = prefix;
            generation_thread_ = std::this_thread::get_id();
            stop_              = stop;
        }

        std::vector<size_t> get_positions()
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return positions_;
        }

    private:

        void sink_it_(const spdlog::details::log_msg& message) override
        {
            const std::string_view     text(message.payload.data(), message.payload.size());
            constexpr std::string_view prefix = "Processing token no. ";
            if (text.starts_with(prefix))
            {
                positions_.push_back(std::stoul(std::string(text.substr(prefix.size()))));
            }
            if (stop_ && std::this_thread::get_id() == generation_thread_ && text.starts_with(cancel_prefix_))
            {
                stop_->request_stop();
                stop_.reset();
            }
        }

        void flush_() override {}

        std::vector<size_t>             positions_;
        std::string                     cancel_prefix_;
        std::thread::id                 generation_thread_;
        std::optional<std::stop_source> stop_;
    };

} // namespace simaai::llima
