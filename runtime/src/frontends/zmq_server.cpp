#include <algorithm>
#include <array>
#include <fstream>
#include <openssl/evp.h>

#include <fmt/ranges.h>

#include "frontends/zmq_server.hpp"
#include "reasoning_parser.hpp"
#include "vlm_config.hpp"

namespace simaai {
namespace llima {

namespace {
std::string sha256(const std::string& text) {
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest;
    unsigned int size = 0;
    if (EVP_Digest(text.data(), text.size(), digest.data(), &size, EVP_sha256(), nullptr) != 1)
        throw std::runtime_error("Cannot hash formatted prompt");
    std::string result;
    for (size_t i = 0; i < size; ++i)
        result += fmt::format("{:02x}", digest[i]);
    return result;
}

TimingOptions token_generation_options(const ZMQRequestMetadata& metadata, size_t prompt_size) {
    TimingOptions options;
    // MoLE sends the total context budget, including the prompt.
    if (const auto total = metadata.max_num_tokens)
        options.max_new_tokens = *total - std::min<size_t>(*total, prompt_size);
    options.stop_token_ids = metadata.stop_token_ids;
    return options;
}

}  // namespace


std::string ZMQServer::_multimodal_info() {
    if (_multimodal_identity.has_value())
        return _multimodal_identity.value();
    auto& model = *_vision_language_model_ptr;
    if (!model.support_image())
        throw std::invalid_argument("Image benchmarking requires a VLM");
    const auto& config = model.config();
    nlohmann::ordered_json info = {
        {"protocol_version", 1}, {"model_type", config.model_type},
        {"model_name", config.model_name}, {"model_path", _model_path.string()},
        {"runtime_version", SIMA_LMM_PACKAGE_VERSION},
        {"max_num_tokens", config.pipeline_cfg.max_num_tokens},
        {"decoding", "greedy"}, {"image_transport", "lossless-png"},
        {"multi_image", true},
        {"speculative_decoding", _vision_language_draft_model_ptr != nullptr},
        {"speculative_method", config.lm_cfg.speculative_decoding_cfg
            ? nlohmann::ordered_json(config.lm_cfg.speculative_decoding_cfg->method)
            : nlohmann::ordered_json(nullptr)}
    };
    if (_vision_language_draft_model_ptr != nullptr)
        info["draft_model_name"] = _vision_language_draft_model_ptr->config().model_name;
    for (const auto& name : {"vlm_config.json", "preprocessor_config.json", "processor_config.json",
                             "tokenizer_config.json"}) {
        const auto file = _model_path / "devkit" / name;
        if (std::filesystem::is_regular_file(file)) {
            std::ifstream input(file);
            info[name] = nlohmann::ordered_json::parse(input);
        }
    }
    _multimodal_identity = info.dump();
    return _multimodal_identity.value();
}


std::string ZMQServer::_generate_multimodal(
    const ZMQRequestMetadata& metadata, const std::string& payload,
    ZMQResponseMetadata& response, bool for_performance
) {
    _multimodal_info();  // Validate capabilities before handling any images.
    const bool speculative = _vision_language_draft_model_ptr != nullptr;
    if (speculative && !for_performance)
        throw std::invalid_argument("Image accuracy requires a non-speculative VLM");
    if (!metadata.max_num_tokens || !metadata.max_new_tokens
        || metadata.max_new_tokens.value() == 0 || metadata.stop_token_ids)
        throw std::invalid_argument("Image benchmarking requires context/output limits and native stop tokens");
    const auto request = nlohmann::ordered_json::parse(payload);
    if (!request.is_object() || request.size() != 1 || !request.contains("messages"))
        throw std::invalid_argument("Expected a messages object");
    const auto& messages = request.at("messages");
    if (!messages.is_array() || messages.empty())
        throw std::invalid_argument("Expected nonempty ordered messages");
    size_t image_count = 0;
    for (const auto& message : messages) {
        if (!message.is_object() || message.size() != 2 || !message.contains("content")
            || !message.contains("role") || !message["role"].is_string())
            throw std::invalid_argument("Messages require role and content");
        const auto role = message.at("role").get<std::string>();
        if (role != "user" && role != "assistant" && role != "system")
            throw std::invalid_argument("Unsupported message role");
        const auto& content = message.at("content");
        if (content.is_string())
            continue;
        if (!content.is_array())
            throw std::invalid_argument("Expected text or ordered image/text content");
        for (const auto& item : content) {
            const auto type = item.at("type").get<std::string>();
            if (type == "image") {
                const auto& data = item.at("image").get_ref<const std::string&>();
                if (item.size() != 2 || (!data.starts_with("data:image/png;base64,")
                    && !data.starts_with("data:image/jpeg;base64,")))
                    throw std::invalid_argument("Images must be inline PNG/JPEG data, not server paths");
                ++image_count;
            } else if (type != "text" || item.size() != 2 || !item.at("text").is_string()) {
                throw std::invalid_argument("Only image and text content are supported");
            }
        }
    }
    if (!image_count)
        throw std::invalid_argument("Image benchmarking requires at least one image");
    auto& model = *_vision_language_model_ptr;
    auto chat = model.create_chat();
    auto effective_messages = messages;
    const auto& defaults = chat.get_messages();
    if (messages.front().at("role") != "system" && defaults.is_array() && !defaults.empty()
        && defaults.front().at("role") == "system") {
        effective_messages.insert(effective_messages.begin(), defaults.front());
    }
    chat.set_messages(std::move(effective_messages));
    chat.set_enable_thinking(metadata.enable_thinking);
    ReasoningStreamParser parser(reasoning_format_for_model(model.model_type()), metadata.enable_thinking);
    std::string raw;
    std::string answer;
    std::vector<double> timings;
    GenerationOptions options;
    options.max_new_tokens = metadata.max_new_tokens;
    // ZMQ measures native token events, including EOS and end-to-end TTFT.
    options.callbacks.info = [&timings](const std::string& event, double value) {
        if (event == "ttft") timings.push_back(value);
        else if (event == "tps") timings.push_back(1.0 / value);
    };
    options.callbacks.text = [&, for_performance](const std::string& text, bool end, bool from_draft) {
        if (for_performance)
            return;
        raw += text;
        for (const auto& event : parser.add(text, end, from_draft)) {
            if (!event.reasoning)
                answer += event.text;
        }
    };
    VisionLanguageModel::ChatBenchmark benchmark{metadata.max_num_tokens.value()};
    const auto result = model.generate_chat(chat, options, &benchmark);
    if (result.finish == ChatResult::Finish::Cancelled)
        throw RequestCancelledError("Image generation was interrupted");
    if (timings.empty()) throw std::runtime_error("Image generation produced no samples");
    if (timings.size() > *metadata.max_new_tokens)
        throw std::runtime_error("Image generation exceeded its output budget");
    response.input_tokens = benchmark.input_tokens;
    response.generated_tokens = timings.size();
    response.finish_reason = result.finish == ChatResult::Finish::Length ? "length" : "stop";
    response.raw_answer = std::move(raw);
    response.prompt_sha256 = sha256(benchmark.formatted_prompt);
    if (for_performance) {
        response.accepted_draft_tokens = result.performance.accepted_draft_tokens;
        return nlohmann::ordered_json{
            {"token_durations", timings},
            {"input_tokens", benchmark.input_tokens},
            {"generated_tokens", timings.size()},
            {"accepted_draft_tokens", response.accepted_draft_tokens
                ? nlohmann::ordered_json(*response.accepted_draft_tokens)
                : nlohmann::ordered_json(nullptr)}
        }.dump();
    }
    return answer;
}


ZMQServer::ZMQServer(
    const std::filesystem::path& model_path,
    uint32_t port,
    std::optional<std::filesystem::path> draft_model_path
) : _model_path(model_path), _port(port), _zmq_ctx(1),
    _zmq_socket(_zmq_ctx, zmq::socket_type::rep), _is_running(false) {
    if (_singleton_ptr)
        throw std::runtime_error("Only one ZMQServer instance can be created");
    _singleton_ptr = this;

    // Create local logger.
    auto llima_logger = spdlog::get("llima");
    _logger = llima_logger? llima_logger->clone("ZMQ") : spdlog::default_logger();

    // Create the vlm model.
    _vision_language_model_ptr = std::make_unique<VisionLanguageModel>(model_path);
    if (draft_model_path.has_value()) {
        _vision_language_draft_model_ptr = std::make_unique<VisionLanguageModel>(
            draft_model_path.value()
        );
        _vision_language_model_ptr->set_draft_vlm(
            _vision_language_draft_model_ptr.get()
        );
    }

    // Override the signal handler for ctrl-c.
    struct sigaction new_sigint_action;
    new_sigint_action.sa_handler = [](int sig) {
        assert(sig == SIGINT);
        if (_singleton_ptr) {
            _singleton_ptr->stop();
        }
    };
    sigemptyset(&new_sigint_action.sa_mask);
    new_sigint_action.sa_flags = 0;
    sigaction(SIGINT, &new_sigint_action, &_old_sigint_action);

    // Start the zmq server.
    _zmq_socket.set(zmq::sockopt::curve_secretkey, "+ZyM3eTG#JY(P)U75QLd<jK&f>ZL0/4XSO.M(+]8");
    _zmq_socket.set(zmq::sockopt::curve_server, 1);
}


ZMQServer::~ZMQServer() {
    _zmq_socket.close();
    _zmq_ctx.close();
    sigaction(SIGINT, &_old_sigint_action, nullptr);
    _logger->info("ZMQ server desctructed");
}


void ZMQServer::run() {
    auto uri = fmt::format("tcp://*:{}", _port);
    _zmq_socket.bind(uri);
    _logger->info("ZMQ server listening on port {} to receive requests", uri);
    _is_running = true;
    try {
        while (_is_running) {
            // Receive the request messages.
            std::vector<zmq::message_t> request_messages;
            const auto ret = zmq::recv_multipart(_zmq_socket, std::back_inserter(request_messages));
            if (!ret.has_value()) {
                // The server is terminated.
                break;
            } else if (ret.value() == 1 && request_messages[0].to_string() == "stop") {
                // Client requests to stop the server.
                _logger->info("ZMQ client requested stop");
                break;
            }
            _logger->info("Received a request");

            ZMQResponseMetadata response_metadata;
            std::array<zmq::message_t, 2> response_messages;
            ChronoTimer inference_timer(true);
            try {
                if (request_messages.size() != 2)
                    throw std::invalid_argument("Expected exactly two benchmark request frames");
                // Unpack the metadata and check the values.
                msgpack::object_handle handle = msgpack::unpack(
                    reinterpret_cast<char*>(request_messages[0].data()), request_messages[0].size()
                );
                auto request_metadata = handle.get().as<ZMQRequestMetadata>();
                if (request_metadata.type == "multimodal_info"
                    || request_metadata.type == "generate_multimodal"
                    || request_metadata.type == "generate_multimodal_for_perf") {
                    auto result = request_metadata.type == "multimodal_info"
                        ? _multimodal_info()
                        : _generate_multimodal(
                            request_metadata, request_messages[1].to_string(), response_metadata,
                            request_metadata.type == "generate_multimodal_for_perf"
                        );
                    response_metadata.tensor_dtype = "utf8";
                    response_metadata.tensor_shape = {result.size()};
                    response_metadata.result_type = request_metadata.type;
                    response_messages[1] = zmq::message_t(result.data(), result.size());
                } else {
                    if (
                        request_metadata.tensor_shape.size() != 2
                        || request_metadata.tensor_shape[0] != 1
                        || request_metadata.tensor_shape[1] <= 0
                    )
                        throw std::runtime_error(
                            fmt::format("Invalid shape: {}", request_metadata.tensor_shape)
                        );
                    if (request_metadata.tensor_dtype != "uint32")
                        throw std::runtime_error(
                            fmt::format("Invalid dtype: {}", request_metadata.tensor_dtype)
                        );
                    if (request_messages[1].size() % sizeof(uint32_t) != 0
                        || request_metadata.tensor_shape[1] != request_messages[1].size() / sizeof(uint32_t))
                        throw std::invalid_argument("Token frame size does not match tensor shape");
                    _logger->info(
                        "type: {}, dtype: {}, shape: {}, max_num_tokens: {}, stop_token_ids: {}, "
                        "continuation_start: {}, continuation_tokens: {}, use_group_prefill: {}",
                        request_metadata.type,
                        request_metadata.tensor_dtype,
                        request_metadata.tensor_shape,
                        request_metadata.max_num_tokens.value_or(0),
                        request_metadata.stop_token_ids.value_or(std::set<uint32_t>()),
                        request_metadata.continuation_start.value_or(0),
                        request_metadata.continuation_token_ids.value_or(std::vector<uint32_t>()),
                        request_metadata.use_group_prefill
                    );

                    if (
                        _vision_language_draft_model_ptr != nullptr
                        && (
                            request_metadata.type == "generate"
                            || request_metadata.type == "model_call"
                        )
                    ) {
                        throw std::runtime_error(
                            "Accuracy benchmarking is not supported for "
                            "speculative-decoding models"
                        );
                    }

                    // Construct input token ids.
                    std::span<const uint32_t> input_token_ids(
                        reinterpret_cast<const uint32_t*>(request_messages[1].data()),
                        request_metadata.tensor_shape[1]
                    );

                    // Service the request and populate the response messages.
                    if (request_metadata.type == "generate") {
                        // Given a list of input token ids, return the list of generated token ids.
                        auto limits = token_generation_options(request_metadata, input_token_ids.size());
                        auto result = _vision_language_model_ptr->run_model(input_token_ids, {
                            .max_new_tokens = limits.max_new_tokens,
                            .stop_token_ids = std::move(limits.stop_token_ids)
                        });
                        response_metadata.tensor_dtype = "uint32";
                        response_metadata.tensor_shape = {1, result.size()};
                        response_messages[1] = {result.data(), result.size() * sizeof(uint32_t)};
                    } else if (request_metadata.type == "model_call") {
                        if (request_metadata.continuation_token_ids.has_value()) {
                            const auto& continuation_token_ids = (
                                request_metadata.continuation_token_ids.value()
                            );
                            if (
                                !request_metadata.continuation_start.has_value()
                                && continuation_token_ids.size() > input_token_ids.size()
                            ) {
                                throw std::runtime_error(
                                    fmt::format(
                                        "Continuation length {} exceeds input length {}",
                                        continuation_token_ids.size(),
                                        input_token_ids.size()
                                    )
                                );
                            }
                            const auto continuation_start = request_metadata.continuation_start.value_or(
                                input_token_ids.size() - continuation_token_ids.size()
                            );
                            auto result = _vision_language_model_ptr->run_model_for_loglikelihood(
                                input_token_ids, continuation_start, continuation_token_ids,
                                {.use_group_prefill = request_metadata.use_group_prefill}
                            );
                            std::array<double, 2> response_data{
                                result.logprob, result.is_greedy? 1.0 : 0.0
                            };
                            response_metadata.tensor_dtype = "float64";
                            response_metadata.tensor_shape = {1, response_data.size()};
                            response_metadata.result_type = "loglikelihood";
                            response_messages[1] = {
                                response_data.data(), response_data.size() * sizeof(double)
                            };
                        } else {
                            // Given a list of input token ids, return the list of computed logits.
                            auto result = _vision_language_model_ptr->run_model_for_logits(
                                input_token_ids
                            );
                            response_metadata.tensor_dtype = "bfloat16";
                            response_metadata.tensor_shape = {
                                1, input_token_ids.size(), result.size() / input_token_ids.size()
                            };
                            response_messages[1] = {
                                result.data(), result.size() * sizeof(Eigen::bfloat16)
                            };
                        }
                    } else if (request_metadata.type == "generate_for_perf") {
                        // The first duration is TTFT. Its token counts toward max_num_tokens.
                        auto result = _vision_language_model_ptr->run_model_for_ttnt(
                            input_token_ids, token_generation_options(request_metadata, input_token_ids.size())
                        );
                        response_metadata.result_type = "token_durations";
                        response_metadata.tensor_dtype = "float64";
                        response_metadata.tensor_shape = {1, result.token_durations.size()};
                        response_metadata.generated_tokens = result.generated_tokens;
                        response_metadata.accepted_draft_tokens = result.accepted_draft_tokens;
                        response_messages[1] = {
                            result.token_durations.data(),
                            result.token_durations.size() * sizeof(double)
                        };
                    } else {
                        throw std::runtime_error(
                            fmt::format("Unknown request type: {}", request_metadata.type)
                        );
                    }
                }
            } catch (const std::exception& e) {
                response_metadata.tensor_dtype = "";
                response_metadata.tensor_shape = {};
                response_metadata.error = e.what();
                response_metadata.error_type = dynamic_cast<const RequestCancelledError*>(&e)
                    ? "interrupted" : dynamic_cast<const std::invalid_argument*>(&e)
                    ? "unsupported" : "runtime";
                response_messages[1] = zmq::message_t();
                _logger->error("Request failed: {}", e.what());
            }
            response_metadata.infer_time_ns = inference_timer.stop<std::nano>();

            // Pack the metadata and send the response messages.
            msgpack::sbuffer response_metadata_sbuffer;
            msgpack::pack(response_metadata_sbuffer, response_metadata);
            response_messages[0] = {
                response_metadata_sbuffer.data(), response_metadata_sbuffer.size()
            };
            zmq::send_multipart(_zmq_socket, std::move(response_messages));
            _logger->info("Sent response");
        }
    } catch (const zmq::error_t& e) {
        // When zmq recv or send function is in action and ctrl-c is triggered, cppzmq throws an
        // zmq::error exception. Nothing to be done.
    }
    _is_running = false;
    _logger->info("ZMQ server stopped");
}


void ZMQServer::stop() {
    if (_is_running.exchange(false)) {
        _logger->info("ZMQ server shutdown requested");
        _zmq_ctx.shutdown();
    }
}


}
}
