#pragma once

#include <atomic>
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
#include "frontends/FrontendSupport.hpp"

#include "Export.hpp"


namespace simaai::llima
{


    // MessagePack request header describing the payload, operation and token budget.
    struct ZmqRequestMetadata
    {
        std::string type;                                 // NOLINT(readability-identifier-naming): MessagePack key
        std::string tensor_dtype;                         // NOLINT(readability-identifier-naming): MessagePack key
        std::vector<size_t> tensor_shape;                 // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint16_t> max_num_tokens;           // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::set<uint32_t>> stop_token_ids; // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<size_t> continuation_start;         // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::vector<uint32_t>>
            continuation_token_ids;             // NOLINT(readability-identifier-naming): MessagePack key
        bool use_group_prefill = true;          // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint16_t> max_new_tokens; // NOLINT(readability-identifier-naming): MessagePack key
        bool enable_thinking = false;           // NOLINT(readability-identifier-naming): MessagePack key

        MSGPACK_DEFINE_MAP(type,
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
        std::string tensor_dtype;                      // NOLINT(readability-identifier-naming): MessagePack key
        std::vector<size_t> tensor_shape;              // NOLINT(readability-identifier-naming): MessagePack key
        size_t infer_time_ns = 0;                      // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> result_type;        // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t> generated_tokens;      // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t> accepted_draft_tokens; // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> error;              // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<uint32_t> input_tokens;          // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> finish_reason;      // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> prompt_sha256;      // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> raw_answer;         // NOLINT(readability-identifier-naming): MessagePack key
        std::optional<std::string> error_type;         // NOLINT(readability-identifier-naming): MessagePack key

        MSGPACK_DEFINE_MAP(tensor_dtype,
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

        ZmqServer(const std::filesystem::path& model_path,
                  uint32_t port,
                  std::optional<std::filesystem::path> draft_model_path = std::nullopt);
        ~ZmqServer();

        void run();
        void stop();

    private:

        std::string format_multimodal_info();
        std::string generate_multimodal(const ZmqRequestMetadata& metadata,
                                        const std::string& payload,
                                        ZmqResponseMetadata& response,
                                        bool for_performance = false);
        SingleInstance<ZmqServer> instance_; // First: claimed before any model loads.
        std::filesystem::path model_path_;
        std::optional<std::string> multimodal_identity_;
        uint32_t port_;
        zmq::context_t zmq_ctx_;
        zmq::socket_t zmq_socket_;

        FrontendModels models_;

        std::shared_ptr<spdlog::logger> logger_;
        std::atomic<bool> is_running_;

        SigintStop<ZmqServer> sigint_; // Last: see SigintStop.
    };

} // namespace simaai::llima
