#pragma once

#include <atomic>
#include <csignal>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <msgpack.hpp>
#include <spdlog/spdlog.h>
#include <zmq_addon.hpp>

#include "Utils.hpp"
#include "VisionLanguageModel.hpp"

#include "Export.hpp"


namespace simaai::llima
{


    // MessagePack request header describing the payload, operation and token budget.
    struct ZmqRequestMetadata
    {
        std::string                          type;                     // NOLINT(readability-identifier-naming): MessagePack key
        std::string                          tensor_dtype;             // NOLINT(readability-identifier-naming): MessagePack key
        std::vector<size_t>                  tensor_shape;             // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint16_t>              max_num_tokens;           // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::set<uint32_t>>    stop_token_ids;           // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<size_t>                continuation_start;       // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::vector<uint32_t>> continuation_token_ids;   // NOLINT(readability-identifier-naming): MessagePack key
        bool                                 use_group_prefill = true; // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint16_t>              max_new_tokens;           // NOLINT(readability-identifier-naming): MessagePack key
        bool                                 enable_thinking = false;  // NOLINT(readability-identifier-naming): MessagePack key

        MSGPACK_DEFINE_MAP(
            type,
            tensor_dtype,
            tensor_shape,
            max_num_tokens,
            stop_token_ids,
            continuation_start,
            continuation_token_ids,
            use_group_prefill,
            max_new_tokens,
            enable_thinking);
    };


    // MessagePack response header describing the output payload, metrics or error.
    struct ZmqResponseMetadata
    {
        std::string                tensor_dtype;          // NOLINT(readability-identifier-naming): MessagePack key
        std::vector<size_t>        tensor_shape;          // NOLINT(readability-identifier-naming): MessagePack key
        size_t                     infer_time_ns = 0;     // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> result_type;           // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t>    generated_tokens;      // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t>    accepted_draft_tokens; // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> error;                 // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t>    input_tokens;          // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> finish_reason;         // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> prompt_sha256;         // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> raw_answer;            // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> error_type;            // NOLINT(readability-identifier-naming): MessagePack key

        MSGPACK_DEFINE_MAP(
            tensor_dtype,
            tensor_shape,
            infer_time_ns,
            result_type,
            generated_tokens,
            accepted_draft_tokens,
            error,
            input_tokens,
            finish_reason,
            prompt_sha256,
            raw_answer,
            error_type);
    };


    // Owns the ZMQ socket and loaded models for token, scoring and benchmark requests.
    class SIMA_LLIMA_EXPORT ZmqServer
    {
    public:

        ZmqServer(
            const std::filesystem::path&         model_path,
            uint32_t                             port,
            std::optional<std::filesystem::path> draft_model_path = std::nullopt);
        ~ZmqServer();

        void Run();
        void Stop();

    private:

        std::string FormatMultimodalInfo();
        std::string GenerateMultimodal(
            const ZmqRequestMetadata& metadata,
            const std::string&        payload,
            ZmqResponseMetadata&      response,
            bool                      for_performance = false);
        std::filesystem::path      m_ModelPath;
        std::optional<std::string> m_MultimodalIdentity;
        uint32_t                   m_Port;
        zmq::context_t             m_ZmqCtx;
        zmq::socket_t              m_ZmqSocket;

        std::unique_ptr<VisionLanguageModel> m_VisionLanguageModelPtr;
        std::unique_ptr<VisionLanguageModel> m_VisionLanguageDraftModelPtr;

        std::shared_ptr<spdlog::logger> m_Logger;
        std::atomic<bool>               m_IsRunning;

        inline static ZmqServer*       s_SingletonPtr    = nullptr;
        inline static struct sigaction s_OldSigintAction = {};
    };

} // namespace simaai::llima
