#ifndef _SIMA_LLIMA_ZMQ_SERVER_
#define _SIMA_LLIMA_ZMQ_SERVER_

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

#include "utils.hpp"
#include "vision_language_model.hpp"

#include "export.hpp"

namespace simaai {
namespace llima {


// MessagePack request header describing the payload, operation and token budget.
struct ZMQRequestMetadata {
    std::string type; // NOLINT(readability-identifier-naming): MessagePack key
    std::string tensor_dtype; // NOLINT(readability-identifier-naming): MessagePack key
    std::vector<size_t> tensor_shape; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<uint16_t> max_num_tokens; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::set<uint32_t>> stop_token_ids; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<size_t> continuation_start; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::vector<uint32_t>> continuation_token_ids; // NOLINT(readability-identifier-naming): MessagePack key
    bool use_group_prefill = true; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<uint16_t> max_new_tokens; // NOLINT(readability-identifier-naming): MessagePack key
    bool enable_thinking = false; // NOLINT(readability-identifier-naming): MessagePack key

    MSGPACK_DEFINE_MAP(
        type, tensor_dtype, tensor_shape, max_num_tokens, stop_token_ids, continuation_start,
        continuation_token_ids, use_group_prefill, max_new_tokens, enable_thinking
    );
};


// MessagePack response header describing the output payload, metrics or error.
struct ZMQResponseMetadata {
    std::string tensor_dtype; // NOLINT(readability-identifier-naming): MessagePack key
    std::vector<size_t> tensor_shape; // NOLINT(readability-identifier-naming): MessagePack key
    size_t infer_time_ns = 0; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> result_type; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<uint32_t> generated_tokens; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<uint32_t> accepted_draft_tokens; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> error; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<uint32_t> input_tokens; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> finish_reason; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> prompt_sha256; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> raw_answer; // NOLINT(readability-identifier-naming): MessagePack key
    std::optional<std::string> error_type; // NOLINT(readability-identifier-naming): MessagePack key

    MSGPACK_DEFINE_MAP(
        tensor_dtype, tensor_shape, infer_time_ns, result_type, generated_tokens,
        accepted_draft_tokens, error, input_tokens, finish_reason, prompt_sha256, raw_answer, error_type
    );
};


// Owns the ZMQ socket and loaded models for token, scoring and benchmark requests.
class SIMA_LLIMA_EXPORT ZMQServer {
    public:
        ZMQServer(
            const std::filesystem::path& model_path,
            uint32_t port,
            std::optional<std::filesystem::path> draft_model_path = std::nullopt
        );
        ~ZMQServer();

        void run();
        void stop();

    private:
        std::string _multimodal_info();
        std::string _generate_multimodal(
            const ZMQRequestMetadata& metadata, const std::string& payload,
            ZMQResponseMetadata& response, bool for_performance = false
        );
        std::filesystem::path _model_path;
        std::optional<std::string> _multimodal_identity;
        uint32_t _port;
        zmq::context_t _zmq_ctx;
        zmq::socket_t _zmq_socket;

        std::unique_ptr<VisionLanguageModel> _vision_language_model_ptr;
        std::unique_ptr<VisionLanguageModel> _vision_language_draft_model_ptr;

        std::shared_ptr<spdlog::logger> _logger;
        std::atomic<bool> _is_running;

        inline static ZMQServer* _singleton_ptr = nullptr;
        inline static struct sigaction _old_sigint_action = {};
};

}
}


#endif
