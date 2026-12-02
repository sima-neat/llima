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
        static uint16_t GetKvCacheLen(const LanguageModel& model) { return model.m_ActiveCache->KvCacheLen; }
        static void     ResetCache(LanguageModel& model) { model.InvalidatePromptReuse(); }
        static void     TruncateKv(LanguageModel& model, uint16_t length) { model.SetKvCacheLen(length); }
    };

    // Observe prefill positions and request cancellation from the generation thread.
    class GenerationTrace : public spdlog::sinks::base_sink<std::mutex>
    {
    public:

        static std::shared_ptr<GenerationTrace> Install(spdlog::level::level_enum level = spdlog::level::info)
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

        void Reset()
        {
            std::lock_guard<std::mutex> lock(mutex_);
            m_Positions.clear();
            m_Stop.reset();
        }

        void CancelAt(std::string_view prefix, const std::stop_source& stop)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            m_CancelPrefix     = prefix;
            m_GenerationThread = std::this_thread::get_id();
            m_Stop             = stop;
        }

        std::vector<size_t> GetPositions()
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return m_Positions;
        }

    private:

        void sink_it_(const spdlog::details::log_msg& message) override
        {
            const std::string_view     text(message.payload.data(), message.payload.size());
            constexpr std::string_view prefix = "Processing token no. ";
            if (text.starts_with(prefix))
            {
                m_Positions.push_back(std::stoul(std::string(text.substr(prefix.size()))));
            }
            if (m_Stop && std::this_thread::get_id() == m_GenerationThread && text.starts_with(m_CancelPrefix))
            {
                m_Stop->request_stop();
                m_Stop.reset();
            }
        }

        void flush_() override {}

        std::vector<size_t>             m_Positions;
        std::string                     m_CancelPrefix;
        std::thread::id                 m_GenerationThread;
        std::optional<std::stop_source> m_Stop;
    };

} // namespace simaai::llima
