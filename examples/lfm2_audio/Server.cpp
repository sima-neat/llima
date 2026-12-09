// Experimental single-session audio server. Compiler Python is not required.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <httplib.h>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sima_lmm/AudioModel.hpp>
#include <thread>

using namespace simaai::llima;
using Json = nlohmann::json;

namespace
{
    volatile std::sig_atomic_t s_interrupted = 0;
    void interrupt(int)
    {
        s_interrupted = 1;
    }

    std::string pcm_base64(std::span<const float> samples)
    {
        static constexpr char Alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::vector<uint8_t> bytes;
        bytes.reserve(samples.size() * 2);
        for (float sample : samples)
        {
            if (!std::isfinite(sample)) { throw std::runtime_error("Decoder produced nonfinite PCM"); }
            const auto value =
                static_cast<uint16_t>(static_cast<int16_t>(std::lrint(std::clamp(sample, -1.f, 1.f) * 32767.f)));
            bytes.push_back(value & 255);
            bytes.push_back(value >> 8);
        }
        std::string output;
        output.reserve((bytes.size() + 2) / 3 * 4);
        for (size_t i = 0; i < bytes.size(); i += 3)
        {
            const uint32_t bits = (uint32_t(bytes[i]) << 16) | (i + 1 < bytes.size() ? uint32_t(bytes[i + 1]) << 8 : 0)
                                  | (i + 2 < bytes.size() ? bytes[i + 2] : 0);
            output += Alphabet[(bits >> 18) & 63];
            output += Alphabet[(bits >> 12) & 63];
            output += i + 1 < bytes.size() ? Alphabet[(bits >> 6) & 63] : '=';
            output += i + 2 < bytes.size() ? Alphabet[bits & 63] : '=';
        }
        return output;
    }

    struct Request
    {
        std::string id, task = "interleaved", text;
        uint32_t max_steps = 320;
        std::vector<float> pcm;
        std::stop_source cancellation;
        void stop() { cancellation.request_stop(); }
    };

    void error(httplib::Response& response, int status, const std::string& message)
    {
        response.status = status;
        response.set_content(Json { { "error", message } }.dump(), "application/json");
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc < 3 || argc > 5)
        {
            throw std::invalid_argument(
                "Usage: sima_lmm_lfm2_audio_server BUNDLE WEB_DIRECTORY [PORT=8096] [HOST=127.0.0.1]");
        }
        const auto root = std::filesystem::path(argv[1]);
        const int port  = argc >= 4 ? std::stoi(argv[3]) : 8096;
        if (port < 1 || port > 65535) { throw std::invalid_argument("Invalid TCP port"); }
        const std::string host = argc >= 5 ? argv[4] : "127.0.0.1";
        AudioModel model(root);
        const auto& info         = model.get_info();
        const size_t max_samples = info.max_input_samples;
        httplib::Server server;
        server.new_task_queue = [] {
            return new httplib::ThreadPool(4);
        };
        server.set_payload_max_length(std::max(size_t(65536), max_samples * sizeof(float)));
        server.set_read_timeout(10, 0);
        server.set_write_timeout(5, 0);
        server.set_tcp_nodelay(true);
        if (!server.set_mount_point("/", argv[2])) { throw std::invalid_argument("Web directory does not exist"); }
        std::mutex state_mutex;
        std::shared_ptr<Request> active;
        server.Get("/api/health", [&](const auto&, auto& response) {
            std::lock_guard lock(state_mutex);
            response.set_header("Cache-Control", "no-store");
            response.set_content(Json { { "model", info.name },
                                        { "experimental", true },
                                        { "busy", bool(active) },
                                        { "input_sample_rate", info.input_sample_rate },
                                        { "output_sample_rate", info.output_sample_rate },
                                        { "max_input_samples", max_samples },
                                        { "max_input_seconds", double(max_samples) / info.input_sample_rate },
                                        { "session", "independent requests; one generation at a time" } }
                                     .dump(),
                                 "application/json");
        });
        auto same_origin = [](const httplib::Request& req, httplib::Response& response) {
            if (req.has_header("Origin") && req.get_header_value("Origin") != "http://" + req.get_header_value("Host"))
            {
                error(response, 403, "Cross-origin requests are disabled");
                return false;
            }
            return true;
        };
        server.Post("/api/stop", [&](const auto& req, auto& response) {
            if (!same_origin(req, response)) { return; }
            std::lock_guard lock(state_mutex);
            const bool matched = active && active->id == req.get_param_value("id");
            if (matched) { active->stop(); }
            response.set_content(Json { { "stopping", matched } }.dump(), "application/json");
        });
        auto generate = [&](const httplib::Request& req, httplib::Response& response) {
            if (!same_origin(req, response)) { return; }
            auto job = std::make_shared<Request>();
            try
            {
                job->id = req.get_param_value("id");
                if (job->id.empty() || job->id.size() > 64)
                {
                    throw std::invalid_argument("Supply a request id of 1 to 64 characters");
                }
                if (req.path == "/api/speech")
                {
                    if (req.get_header_value("Content-Type") != "application/octet-stream")
                    {
                        error(response, 415,
                              "Expected application/octet-stream: mono little-endian float32 PCM at 16 kHz");
                        return;
                    }
                    if (req.body.empty() || req.body.size() % sizeof(float)
                        || req.body.size() / sizeof(float) > max_samples)
                    {
                        throw std::invalid_argument("Input exceeds the compiled duration or is not mono float32 PCM");
                    }
                    job->pcm.resize(req.body.size() / sizeof(float));
                    std::memcpy(job->pcm.data(), req.body.data(), req.body.size());
                    if (std::any_of(job->pcm.begin(), job->pcm.end(),
                                    [](float x) { return !std::isfinite(x) || std::abs(x) > 1.f; }))
                    {
                        throw std::invalid_argument("PCM samples must be finite and between -1 and 1");
                    }
                    if (req.has_param("task")) { job->task = req.get_param_value("task"); }
                    if (job->task != "interleaved" && job->task != "asr")
                    {
                        throw std::invalid_argument("Speech task must be interleaved or asr");
                    }
                }
                else
                {
                    if (req.get_header_value("Content-Type") != "application/json")
                    {
                        error(response, 415, "Expected application/json");
                        return;
                    }
                    const auto body = Json::parse(req.body);
                    job->text       = body.at("text").get<std::string>();
                    job->task       = body.value("task", std::string("interleaved"));
                    if (body.contains("max_steps") && !body.at("max_steps").is_number_integer())
                    {
                        throw std::invalid_argument("max_steps must be an integer");
                    }
                    job->max_steps = body.value("max_steps", 320u);
                    if (job->text.empty() || job->text.size() > 2048)
                    {
                        throw std::invalid_argument("Text must contain 1 to 2048 bytes");
                    }
                    if (job->task != "interleaved" && job->task != "tts")
                    {
                        throw std::invalid_argument("Text task must be interleaved or tts");
                    }
                    if (!job->max_steps || job->max_steps > 512)
                    {
                        throw std::invalid_argument("max_steps must be between 1 and 512");
                    }
                }
            }
            catch (const std::exception& exception)
            {
                error(response, 400, exception.what());
                return;
            }
            {
                std::lock_guard lock(state_mutex);
                if (active)
                {
                    error(response, 409, "Model is busy; stop or wait for the active request");
                    return;
                }
                active = job;
            }
            response.set_header("Cache-Control", "no-store");
            response.set_header("X-Accel-Buffering", "no");
            response.set_chunked_content_provider(
                "application/x-ndjson",
                [&, job](size_t, httplib::DataSink& sink) {
                    auto send = [&](const Json& event) {
                        const auto line = event.dump(-1, ' ', false, Json::error_handler_t::replace) + '\n';
                        return sink.write(line.data(), line.size());
                    };
                    try
                    {
                        if (!send({ { "type", "start" }, { "id", job->id } })) { return false; }
                        AudioRequest request;
                        request.task           = job->task == "asr" ? AudioTask::Asr :
                                                 job->task == "tts" ? AudioTask::Tts :
                                                                      AudioTask::Interleaved;
                        request.text           = job->text;
                        request.pcm            = job->pcm;
                        request.max_new_tokens = job->max_steps;
                        request.stop           = job->cancellation.get_token();
                        bool connected         = true;
                        AudioCallbacks callbacks;
                        callbacks.should_continue = [&] {
                            return sink.is_writable();
                        };
                        callbacks.text = [&](const std::string& text) {
                            connected = send({ { "type", "text" }, { "text", text } });
                            return connected;
                        };
                        callbacks.pcm = [&](std::span<const float> pcm) {
                            connected = send({ { "type", "audio" },
                                               { "sample_rate", info.output_sample_rate },
                                               { "pcm_s16le", pcm_base64(pcm) } });
                            return connected;
                        };
                        const auto result = model.generate(request, callbacks);
                        Json trace        = Json::array();
                        for (const auto& step : result.backend_profile.first_steps)
                        {
                            trace.push_back({ { "stage", step.stage },
                                              { "tokens", step.tokens },
                                              { "duration_ms", step.duration_ms },
                                              { "finished_ms", step.finished_ms } });
                        }
                        Json metrics { { "type", "done" },
                                       { "id", job->id },
                                       { "cancelled", result.stop_reason == AudioStopReason::Cancelled },
                                       { "stop_reason", get_audio_stop_reason_name(result.stop_reason) },
                                       { "request_ms", result.request_ms },
                                       { "audio_frames", result.audio_frames },
                                       { "samples", result.samples },
                                       { "output_audio_seconds", double(result.samples) / info.output_sample_rate },
                                       { "text", result.text },
                                       { "input_audio_seconds", double(job->pcm.size()) / info.input_sample_rate },
                                       { "waveform_delivery", "streamed" } };
                        metrics["audio_encode_ms"]   = result.audio_encode_ms;
                        metrics["prompt_prepare_ms"] = result.prompt_prepare_ms;
                        metrics["backend_profile"]   = { { "forward_ms", result.backend_profile.forward_ms },
                                                         { "text_head_ms", result.backend_profile.text_head_ms },
                                                         { "depth_ms", result.backend_profile.depth_ms },
                                                         { "reset_ms", result.backend_profile.reset_ms },
                                                         { "first_steps", trace } };
                        metrics["ttft_visible_ms"] =
                            result.ttft_visible_ms ? Json(*result.ttft_visible_ms) : Json(nullptr);
                        metrics["first_audio_codes_ms"] =
                            result.first_audio_codes_ms ? Json(*result.first_audio_codes_ms) : Json(nullptr);
                        metrics["first_pcm_ms"] = result.first_pcm_ms ? Json(*result.first_pcm_ms) : Json(nullptr);
                        metrics["decoder_network_ms"]         = result.decoder_network_ms;
                        metrics["inverse_fft_overlap_cpu_ms"] = result.inverse_fft_overlap_cpu_ms;
                        std::cout << "metrics_json=" << metrics.dump() << std::endl;
                        if (!connected || !send(metrics)) { return false; }
                    }
                    catch (const std::exception& exception)
                    {
                        if (!send({ { "type", "error" }, { "error", exception.what() } })) { return false; }
                    }
                    sink.done();
                    return true;
                },
                [&, job](bool) {
                    std::lock_guard lock(state_mutex);
                    if (active == job) { active.reset(); }
                });
        };
        server.Post("/api/speech", generate);
        server.Post("/api/text", generate);
        std::signal(SIGINT, interrupt);
        std::signal(SIGTERM, interrupt);
        std::signal(SIGHUP, interrupt);
        std::jthread monitor([&](std::stop_token stop) {
            while (!stop.stop_requested())
            {
                if (s_interrupted)
                {
                    {
                        std::lock_guard lock(state_mutex);
                        if (active) { active->stop(); }
                    }
                    server.stop();
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
        std::cout << "LFM2 audio server http://" << host << ':' << port << " (single session)" << std::endl;
        const bool listened = server.listen(host, port);
        monitor.request_stop();
        return listened ? 0 : 1;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Audio server: " << exception.what() << '\n';
        return 1;
    }
}
