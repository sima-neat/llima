#include "frontends/Web.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <thread>
#include <utility>

extern "C"
{
#include <libswresample/swresample.h>
}

namespace simaai::llima
{
    namespace
    {
        struct SpeechRequest
        {
            std::string text, voice, language, format;
            uint32_t seed;
            ZonosConditioning conditioning;
        };

        SpeechRequest parse_speech(const std::string& body)
        {
            using Json      = nlohmann::json;
            const auto json = Json::parse(body);
            if (json.at("model").get<std::string>() != "zonos3-mini")
            {
                throw std::invalid_argument("Expected model zonos3-mini");
            }
            SpeechRequest request { json.at("input").get<std::string>(),
                                    json.at("voice").get<std::string>(),
                                    json.value("language", "en_us"),
                                    json.value("response_format", "wav"),
                                    0,
                                    {} };
            if (request.text.find_first_not_of(" \t\r\n") == std::string::npos || request.voice.empty())
            {
                throw std::invalid_argument("input and voice must be nonempty");
            }
            if (request.format != "wav" && request.format != "pcm")
            {
                throw std::invalid_argument("Supported response formats are wav and pcm");
            }
            if (json.contains("seed"))
            {
                const auto& seed = json.at("seed");
                if (!seed.is_number_unsigned() || seed.get<uint64_t>() > UINT32_MAX)
                {
                    throw std::invalid_argument("seed must be an unsigned 32-bit integer");
                }
                request.seed = seed.get<uint32_t>();
            }
            if (json.contains("zonos"))
            {
                const auto& options = json.at("zonos");
                if (!options.is_object()) { throw std::invalid_argument("zonos must be an object"); }
                for (const auto& [name, value] : options.items())
                {
                    if (!value.is_number())
                    {
                        throw std::invalid_argument("Expected a numeric ZONOS control: " + name);
                    }
                    request.conditioning.values.emplace(name, value.get<double>());
                }
            }
            for (const auto& [key, value] : json.items())
            {
                if (key != "model" && key != "input" && key != "voice" && key != "language" && key != "seed"
                    && key != "response_format" && key != "zonos")
                {
                    throw std::invalid_argument("Unsupported speech field: " + key);
                }
            }
            return request;
        }

        void append_le(std::string& bytes, uint32_t value, unsigned count)
        {
            for (unsigned i = 0; i < count; ++i) { bytes.push_back(static_cast<char>((value >> (8 * i)) & 0xff)); }
        }

        std::string wav_header(uint32_t size)
        {
            std::string header = "RIFF";
            append_le(header, size + 36, 4);
            header += "WAVEfmt ";
            append_le(header, 16, 4);
            append_le(header, 1, 2); // PCM
            append_le(header, 1, 2); // mono
            append_le(header, 44100, 4);
            append_le(header, 88200, 4);
            append_le(header, 2, 2);
            append_le(header, 16, 2);
            header += "data";
            append_le(header, size, 4);
            return header;
        }

        // The OpenAI pcm format is mono, little-endian signed 16-bit at 24 kHz.
        // One resampler per utterance preserves filter state across codec callbacks.
        class Pcm24k
        {
            SwrContext* ctx_ = nullptr;

        public:

            Pcm24k()
            {
                AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
                if (swr_alloc_set_opts2(&ctx_, &mono, AV_SAMPLE_FMT_S16, 24000, &mono, AV_SAMPLE_FMT_FLT, 44100, 0,
                                        nullptr)
                        < 0
                    || swr_init(ctx_) < 0)
                {
                    swr_free(&ctx_);
                    throw std::runtime_error("Cannot initialize speech resampler");
                }
            }
            ~Pcm24k() { swr_free(&ctx_); }
            Pcm24k(const Pcm24k&) = delete;

            std::string convert(std::span<const float> samples)
            {
                int capacity = swr_get_out_samples(ctx_, static_cast<int>(samples.size()));
                if (capacity < 0) { throw std::runtime_error("Cannot size speech resampler output"); }
                std::string result(2 * capacity, '\0');
                auto* out = reinterpret_cast<uint8_t*>(result.data());
                auto* in  = reinterpret_cast<const uint8_t*>(samples.data());
                int n     = swr_convert(ctx_, &out, capacity, samples.empty() ? nullptr : &in, samples.size());
                if (n < 0) { throw std::runtime_error("Cannot resample speech"); }
                result.resize(2 * n);
                return result;
            }
        };

        // httplib commits the status before calling its content provider. Wait for
        // the first audio (or a synthesis error) before returning from the handler.
        class SpeechStream
        {
            std::mutex mutex_;
            std::condition_variable ready_;
            std::string pending_;
            bool finished_ = false;
            std::exception_ptr error_;
            std::jthread worker_; // Join before destroying the state used by the producer.

        public:

            template <class T_Render>
            explicit SpeechStream(T_Render render) :
                worker_([this, run = std::move(render)](std::stop_token stop) {
                    std::exception_ptr error;
                    try
                    {
                        Pcm24k resampler;
                        auto publish = [&](std::string bytes) {
                            if (bytes.empty()) { return; }
                            std::lock_guard lock(mutex_);
                            pending_.append(bytes);
                            ready_.notify_one();
                        };
                        run([&](std::span<const float> chunk) { publish(resampler.convert(chunk)); },
                            [&] { return !stop.stop_requested(); });
                        publish(resampler.convert({}));
                    }
                    catch (...)
                    {
                        error = std::current_exception();
                    }
                    std::lock_guard lock(mutex_);
                    error_    = error;
                    finished_ = true;
                    ready_.notify_one();
                })
            {}

            std::string read()
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return finished_ || !pending_.empty(); });
                if (error_) { std::rethrow_exception(error_); }
                return std::exchange(pending_, {});
            }
        };
    } // namespace

    void Web::handle_speech(const httplib::Request& req, httplib::Response& res)
    {
        set_cors_headers(res);
        auto fail = [&](int status, const std::string& message) {
            res.status = status;
            res.set_content(nlohmann::json({ { "error", { { "message", message } } } }).dump(), "application/json");
        };
        if (!speech_) { return fail(503, "Speech model not loaded"); }
        try
        {
            auto request     = parse_speech(req.body);
            auto interrupted = [this, epoch = speech_interrupts_.load()] {
                return speech_interrupts_.load() != epoch;
            };
            auto render = [this, request, interrupted](const auto& emit, const auto& connected) {
                auto mode = request.format == "pcm" ? ZonosWaveformMode::Pipelined : ZonosWaveformMode::Synchronous;
                speech_->synthesize_with_mode(
                    mode, request.text, request.voice, request.language, request.seed, ZonosModel::FullContext, emit,
                    [&] { return !interrupted() && connected(); }, request.conditioning);
            };
            if (request.format == "wav")
            {
                std::string wav(44, '\0');
                render(
                    [&](std::span<const float> chunk) {
                        for (auto sample : chunk)
                        {
                            append_le(wav,
                                      static_cast<uint16_t>(static_cast<int16_t>(
                                          std::clamp(std::nearbyint(sample * 32768.f), -32768.f, 32767.f))),
                                      2);
                        }
                    },
                    [&] { return !req.is_connection_closed(); });
                if (interrupted()) { return fail(409, "Speech request interrupted"); }
                wav.replace(0, 44, wav_header(wav.size() - 44));
                res.set_content(std::move(wav), "audio/wav");
                return;
            }

            auto stream = std::make_shared<SpeechStream>(std::move(render));
            auto first  = stream->read();
            if (interrupted()) { return fail(409, "Speech request interrupted"); }
            res.set_chunked_content_provider("application/octet-stream",
                                             [stream, first = std::move(first), interrupted,
                                              logger = logger_](size_t offset, httplib::DataSink& sink) {
                                                 try
                                                 {
                                                     if (interrupted()) { return false; }
                                                     auto chunk = offset == 0 ? first : stream->read();
                                                     if (!chunk.empty())
                                                     {
                                                         return sink.write(chunk.data(), chunk.size());
                                                     }
                                                     sink.done();
                                                     return true;
                                                 }
                                                 catch (const std::exception& e)
                                                 {
                                                     logger->error("Speech stream failed: {}", e.what());
                                                     return false;
                                                 }
                                             });
        }
        catch (const nlohmann::json::exception& e)
        {
            fail(400, e.what());
        }
        catch (const std::invalid_argument& e)
        {
            fail(400, e.what());
        }
        catch (const std::exception& e)
        {
            logger_->error("Speech synthesis failed: {}", e.what());
            fail(500, "Speech synthesis failed");
        }
    }
} // namespace simaai::llima
