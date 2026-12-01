#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iterator>
#include <iostream>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <utility>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswresample/swresample.h>
}

#include <cnpy.h>
#include <fmt/ranges.h>
#include <fmt/std.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "utils.hpp"
#include "whisper_model.hpp"
#include "package/model_resources.hpp"
#include "mla/runtime_context.hpp"


namespace simaai {
namespace llima {

// Per-model preprocessing, decoder buffers, tokenizer, streamer and program bindings.
// Its mutex allows only one transcription request at a time.
struct WhisperWorkspace {
    WhisperWorkspace(std::shared_ptr<FileProvider> files, const std::filesystem::path& identity)
        : preprocessor(std::move(files), identity), is_running(false) {}
    std::map<std::string, MLABuffer> buffers;
    std::mutex mutex;
    WhisperPreprocessor preprocessor;
    std::unique_ptr<Tokenizer> tokenizer_ptr;
    std::unique_ptr<TextStreamer> text_streamer;
    std::atomic<bool> is_running;
    std::map<uint8_t, MLAModelWithBuffer> encoder_layer_model_map;
    std::unique_ptr<MLAModelWithBuffer> decoder_language_detect_model_ptr;
    std::map<uint8_t, MLAModelWithBuffer> decoder_init_model_map;
    WhisperDecoderModelMap decoder_pre_model_map;
    WhisperDecoderModelMap decoder_cache_model_map;
    WhisperDecoderModelMap decoder_post_model_map;
    std::vector<uint32_t> input_token_ids;
    uint32_t stop_token_id;
};

namespace {
std::mutex& fftw_planner_mutex() { static std::mutex mutex; return mutex; }
}

// Shared mel filters and window coefficients used by Whisper preprocessors.
struct WhisperPreprocessResources {
    explicit WhisperPreprocessResources(std::unique_ptr<std::istream> config,
                                        std::shared_ptr<FileProvider> provider = nullptr)
        : files(std::move(provider)) {
        const auto filters = nlohmann::json::parse(*config).at("mel_filters");
        mel_filters.resize(filters.size(), filters[0].size());
        for (uint32_t i = 0; i < filters.size(); ++i) {
            mel_filters.row(i) = Eigen::Map<Eigen::RowVectorXd>(
                filters[i].get<std::vector<double>>().data(), filters[i].size());
        }
        hanning_window.resize(WhisperPreprocessor::N_FFT);
        for (uint32_t i = 0; i < WhisperPreprocessor::N_FFT; ++i)
            hanning_window[i] = 0.5 - 0.5 * std::cos(
                2.0 * std::numbers::pi * i / WhisperPreprocessor::N_FFT);
    }
    WhisperPreprocessResources(const std::filesystem::path&,
                               std::shared_ptr<FileProvider> provider)
        : WhisperPreprocessResources(
              provider->open_stream("devkit/preprocessor_config.json"), provider) {}
    std::shared_ptr<FileProvider> files;
    ArrayXXd mel_filters;
    ArrayXd hanning_window;
};

WhisperPreprocessor::WhisperPreprocessor(const std::filesystem::path& devkit_dir)
    : WhisperPreprocessor(DiskFileProvider(devkit_dir).open_stream("preprocessor_config.json")) {}

WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<FileProvider> files)
    : WhisperPreprocessor(std::make_shared<WhisperPreprocessResources>(
          files->open_stream("devkit/preprocessor_config.json"), files)) {}

WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<FileProvider> files,
                                       std::filesystem::path identity)
    : WhisperPreprocessor(acquire_package_resource<WhisperPreprocessResources>(
          identity, std::move(files))) {}

WhisperPreprocessor::WhisperPreprocessor(std::unique_ptr<std::istream> config)
    : WhisperPreprocessor(std::make_shared<WhisperPreprocessResources>(std::move(config))) {}

WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<const WhisperPreprocessResources> resources)
    : _resources(std::move(resources)) {
    _padded_audio_tensor.resize(N_SAMPLES + N_FFT);

    // FFT.
    _fft_in = fftw_alloc_real(N_FFT);
    if (!_fft_in) throw std::bad_alloc();
    _fft_out = fftw_alloc_complex(N_FRAMES * (N_FFT / 2 + 1));
    if (!_fft_out) { fftw_free(_fft_in); throw std::bad_alloc(); }
    std::lock_guard planner_lock(fftw_planner_mutex());
    _fft_plan = fftw_plan_dft_r2c_1d(N_FFT, _fft_in, _fft_out, FFTW_PATIENT);
    if (!_fft_plan) {
        fftw_free(_fft_in);
        fftw_free(_fft_out);
        throw std::runtime_error("FFTW plan creation failed");
    }
}


WhisperPreprocessor::~WhisperPreprocessor() {
    std::lock_guard planner_lock(fftw_planner_mutex());
    fftw_free(_fft_in);
    fftw_free(_fft_out);
    fftw_destroy_plan(_fft_plan);
}


ArrayXXbf WhisperPreprocessor::preprocess(
    const std::filesystem::path& audio_file_name
) {
    auto audio_tensor = _load_audio_ffmpeg(audio_file_name);
    auto log_spec = _log_mel_spectrogram(audio_tensor);
    return log_spec;
}


ArrayXXbf WhisperPreprocessor::preprocess_pcm(
    std::span<const float> pcm,
    uint32_t sample_rate
) {
    if (sample_rate != SAMPLE_RATE) {
        throw std::runtime_error("WhisperPreprocessor::preprocess_pcm requires 16 kHz PCM");
    }
    ArrayXf audio_tensor = ArrayXf::Zero(N_SAMPLES);
    const auto copy_len = std::min<size_t>(pcm.size(), N_SAMPLES);
    std::copy_n(pcm.data(), copy_len, audio_tensor.data());
    return _log_mel_spectrogram(audio_tensor);
}


namespace {
// Releases FFmpeg audio objects when their owning smart pointers are destroyed.
struct FFmpegDeleter {
    void operator()(AVFormatContext* p) { avformat_close_input(&p); }
    void operator()(AVCodecContext* p) { avcodec_free_context(&p); }
    void operator()(SwrContext* p) { swr_free(&p); }
    void operator()(AVPacket* p) { av_packet_free(&p); }
    void operator()(AVFrame* p) { av_frame_free(&p); }
};
template<typename T> using ScopedPtr = std::unique_ptr<T, FFmpegDeleter>;
} 

ArrayXf WhisperPreprocessor::_load_audio_ffmpeg(
    const std::filesystem::path& audio_file_name
) {
    av_log_set_level(AV_LOG_ERROR);

    // 1. Open Input
    AVFormatContext* ctx_raw = nullptr;
    if (avformat_open_input(&ctx_raw, audio_file_name.string().c_str(), nullptr, nullptr) < 0) {
        throw std::runtime_error(fmt::format("LibAv: Open failed: {}", audio_file_name.string()));
    }
    ScopedPtr<AVFormatContext> fmt_ctx(ctx_raw);

    if (avformat_find_stream_info(fmt_ctx.get(), nullptr) < 0)
        throw std::runtime_error("LibAv: No stream info");

    // 2. Find Stream & Codec
    int stream_idx = av_find_best_stream(fmt_ctx.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (stream_idx < 0) throw std::runtime_error("LibAv: No audio stream");

    AVCodecParameters* params = fmt_ctx->streams[stream_idx]->codecpar;
    const AVCodec* codec = avcodec_find_decoder(params->codec_id);
    if (!codec) throw std::runtime_error("LibAv: Decoder not found");

    // 3. Setup Codec
    ScopedPtr<AVCodecContext> codec_ctx(avcodec_alloc_context3(codec));
    if (!codec_ctx) throw std::runtime_error("LibAv: Codec alloc failed");

    if (avcodec_parameters_to_context(codec_ctx.get(), params) < 0)
        throw std::runtime_error("LibAv: Params copy failed");
    if (avcodec_open2(codec_ctx.get(), codec, nullptr) < 0) 
        throw std::runtime_error("LibAv: Codec open failed");

    // 4. Setup Resampler
    AVChannelLayout out_layout = AV_CHANNEL_LAYOUT_MONO;
    SwrContext* swr_raw = nullptr;
    int ret = swr_alloc_set_opts2(&swr_raw, &out_layout, AV_SAMPLE_FMT_S16, 16000,
                                  &codec_ctx->ch_layout, codec_ctx->sample_fmt, codec_ctx->sample_rate, 
                                  0, nullptr);
    if (ret < 0 || !swr_raw || swr_init(swr_raw) < 0) throw std::runtime_error("LibAv: Swr setup failed");
    ScopedPtr<SwrContext> swr_ctx(swr_raw);

    // 5. Decoding Loop
    ScopedPtr<AVPacket> packet(av_packet_alloc());
    ScopedPtr<AVFrame> frame(av_frame_alloc());
    if (!packet || !frame) throw std::runtime_error("LibAv: Allocation failed");

    std::vector<int16_t> samples(N_SAMPLES, 0);
    size_t total = 0;
    std::vector<int16_t> pcm_buf;

    auto process_data = [&](const uint8_t** in_data, int in_count) {
        if (total >= N_SAMPLES) return;
        int delay = swr_get_delay(swr_ctx.get(), codec_ctx->sample_rate);
        int out_count = av_rescale_rnd(delay + in_count, 16000, codec_ctx->sample_rate, AV_ROUND_UP);
        
        if (out_count > 0) {
            if (pcm_buf.size() < static_cast<size_t>(out_count)) {
                pcm_buf.resize(out_count);
            }
            uint8_t* out_ptrs[1] = { reinterpret_cast<uint8_t*>(pcm_buf.data()) };
            
            int ret = swr_convert(swr_ctx.get(), out_ptrs, out_count, in_data, in_count);
            if (ret > 0) {
                size_t copy_len = std::min((size_t)ret, N_SAMPLES - total);
                std::memcpy(samples.data() + total, pcm_buf.data(), copy_len * sizeof(int16_t));
                total += copy_len;
            }
        }
    };

    while (av_read_frame(fmt_ctx.get(), packet.get()) >= 0) {
        if (packet->stream_index == stream_idx) {
            if (avcodec_send_packet(codec_ctx.get(), packet.get()) >= 0) {
                while (avcodec_receive_frame(codec_ctx.get(), frame.get()) >= 0) {
                    process_data((const uint8_t**)frame->data, frame->nb_samples);
                }
            }
        }
        av_packet_unref(packet.get());
        if (total >= N_SAMPLES) break;
    }

    // Flush resampler
    if (total < N_SAMPLES) process_data(nullptr, 0);

    // 6. Return
    Eigen::Map<ArrayXi16> map(samples.data(), N_SAMPLES);
    return map.cast<float>() * (1.0f / 32768.0f);
}


ArrayXXbf WhisperPreprocessor::_log_mel_spectrogram(ArrayXf& audio_tensor) {
    // Reflect pad the signal.
    _padded_audio_tensor.segment(N_FFT / 2, N_SAMPLES) = audio_tensor;
    _padded_audio_tensor.head(N_FFT / 2) = audio_tensor.segment(1, N_FFT / 2).reverse();
    _padded_audio_tensor.tail(N_FFT / 2) = (
        audio_tensor.segment(N_SAMPLES - 1 - N_FFT / 2, N_FFT / 2).reverse()
    );

    // Compute stft.
    Eigen::Map<Eigen::ArrayXd> fft_in_map(_fft_in, N_FFT);
    for (uint32_t i = 0; i < N_FRAMES; ++i) {
        fft_in_map = (
            _padded_audio_tensor.segment(i * HOP_LENGTH, N_FFT).cast<double>() * _resources->hanning_window
        );
        fftw_execute_dft_r2c(_fft_plan, _fft_in, _fft_out + i * (N_FFT / 2 + 1));
    }
    Eigen::Map<ArrayXXcd> stft_result(
        reinterpret_cast<std::complex<double>*>(_fft_out), N_FRAMES, N_FFT / 2 + 1
    );

    // Post process.
    ArrayXXd tmp = (
        (stft_result.abs2().matrix() * _resources->mel_filters.matrix().transpose())
        .array().cwiseMax(1e-10).log10()
    );
    return ((tmp.cwiseMax(tmp.maxCoeff() - 8.0) + 4.0) / 4.0).cast<Eigen::bfloat16>();
}


const std::map<std::string, std::string> WhisperModel::_TO_LANGUAGE_CODE = {
    {"english", "en"}, {"chinese", "zh"}, {"german", "de"}, {"spanish", "es"}, {"russian", "ru"},
    {"korean", "ko"}, {"french", "fr"}, {"japanese", "ja"}, {"portuguese", "pt"}, {"turkish", "tr"},
    {"polish", "pl"}, {"catalan", "ca"}, {"dutch", "nl"}, {"arabic", "ar"}, {"swedish", "sv"},
    {"italian", "it"}, {"indonesian", "id"}, {"hindi", "hi"}, {"finnish", "fi"},
    {"vietnamese", "vi"}, {"hebrew", "he"}, {"ukrainian", "uk"}, {"greek", "el"}, {"malay", "ms"},
    {"czech", "cs"}, {"romanian", "ro"}, {"danish", "da"}, {"hungarian", "hu"}, {"tamil", "ta"},
    {"norwegian", "no"}, {"thai", "th"}, {"urdu", "ur"}, {"croatian", "hr"}, {"bulgarian", "bg"},
    {"lithuanian", "lt"}, {"latin", "la"}, {"maori", "mi"}, {"malayalam", "ml"}, {"welsh", "cy"},
    {"slovak", "sk"}, {"telugu", "te"}, {"persian", "fa"}, {"latvian", "lv"}, {"bengali", "bn"},
    {"serbian", "sr"}, {"azerbaijani", "az"}, {"slovenian", "sl"}, {"kannada", "kn"},
    {"estonian", "et"}, {"macedonian", "mk"}, {"breton", "br"}, {"basque", "eu"},
    {"icelandic", "is"}, {"armenian", "hy"}, {"nepali", "ne"}, {"mongolian", "mn"},
    {"bosnian", "bs"}, {"kazakh", "kk"}, {"albanian", "sq"}, {"swahili", "sw"}, {"galician", "gl"},
    {"marathi", "mr"}, {"punjabi", "pa"}, {"sinhala", "si"}, {"khmer", "km"}, {"shona", "sn"},
    {"yoruba", "yo"}, {"somali", "so"}, {"afrikaans", "af"}, {"occitan", "oc"}, {"georgian", "ka"},
    {"belarusian", "be"}, {"tajik", "tg"}, {"sindhi", "sd"}, {"gujarati", "gu"}, {"amharic", "am"},
    {"yiddish", "yi"}, {"lao", "lo"}, {"uzbek", "uz"}, {"faroese", "fo"}, {"haitian creole", "ht"},
    {"pashto", "ps"}, {"turkmen", "tk"}, {"nynorsk", "nn"}, {"maltese", "mt"}, {"sanskrit", "sa"},
    {"luxembourgish", "lb"}, {"myanmar", "my"}, {"tibetan", "bo"}, {"tagalog", "tl"},
    {"malagasy", "mg"}, {"assamese", "as"}, {"tatar", "tt"}, {"hawaiian", "haw"}, {"lingala", "ln"},
    {"hausa", "ha"}, {"bashkir", "ba"}, {"javanese", "jw"}, {"sundanese", "su"},
    {"cantonese", "yue"}, {"burmese", "my"}, {"valencian", "ca"}, {"flemish", "nl"},
    {"haitian", "ht"}, {"letzeburgesch", "lb"}, {"pushto", "ps"}, {"panjabi", "pa"},
    {"moldavian", "ro"}, {"moldovan", "ro"}, {"sinhalese", "si"}, {"castilian", "es"},
    {"mandarin", "zh"}
};


WhisperModel::~WhisperModel() = default;

void WhisperModel::define_buffer(const std::string& name, const std::vector<size_t>& shape,
                                const std::string& dtype, bool align_last_dim) {
    _workspace->buffers.try_emplace(name, name, shape, dtype, align_last_dim);
}
void WhisperModel::_define_resource_buffer(const std::string& name, const std::vector<size_t>& shape) {
    _resources->buffers.try_emplace(name, name, shape, "bfloat16", true);
}
MLABuffer& WhisperModel::get_buffer(const std::string& name) {
    if (auto it = _workspace->buffers.find(name); it != _workspace->buffers.end()) return it->second;
    return _resources->buffers.at(name);
}

void WhisperModel::set_info_callback(InfoCallback callback) {
    std::unique_lock lock(_workspace->mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::logic_error("ASR defaults cannot change during a request");
    _workspace->text_streamer->set_info_callback(callback);
}

void WhisperModel::set_text_callback(TextCallback callback) {
    std::unique_lock lock(_workspace->mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::logic_error("ASR defaults cannot change during a request");
    _workspace->text_streamer->set_text_callback(callback);
}

void WhisperModel::set_performance_summary_enabled(bool enabled) {
    std::unique_lock lock(_workspace->mutex, std::try_to_lock);
    if (!lock.owns_lock()) throw std::logic_error("ASR defaults cannot change during a request");
    _workspace->text_streamer->set_performance_summary_enabled(enabled);
}

void WhisperModel::wait_for_streamer_completion() {
    _workspace->text_streamer->wait_streaming();
}

WhisperModel::WhisperModel(std::filesystem::path model_path)
    : WhisperModel(std::move(model_path), nullptr) {}

WhisperModel::WhisperModel(std::filesystem::path model_path, std::shared_ptr<FileProvider> files)
    : _resources(ModelResources<WhisperConfig>::acquire(model_path, std::move(files))),
    _cfg(_resources->cfg),
    _elf_dir(_resources->elf_dir),
    _devkit_dir(_resources->devkit_dir),
    _files(_resources->files),
    _logger(_resources->logger),
    _workspace(std::make_unique<WhisperWorkspace>(_files, model_path))
{
    _workspace->tokenizer_ptr = Tokenizer::from_hf_json(_files->get_path("devkit/tokenizer.json"));
    _files->release("devkit/tokenizer.json");
    _workspace->text_streamer = std::make_unique<TextStreamer>(
        _workspace->tokenizer_ptr.get(),
        [](const std::string&, double) {},
        [](const std::string&, bool, bool) {}
    );
    _workspace->text_streamer->set_performance_summary_enabled(false);
    _initialize();

    // Run one dummy query to cache the system prompt and warm up other libraries.
    _workspace->text_streamer->disable();
    run_model(sample_audio_file_name.value(), "en");
    _workspace->text_streamer->enable();
}


// Generated token IDs and transcription metadata before final text decoding.
struct WhisperDecodeResult {
    std::vector<uint32_t> tokens;
    std::string language;
    std::string task;
    float no_speech_prob;
    std::optional<float> avg_logprob;
};

namespace {
// Locks the transcription workspace and starts callbacks for one request.
// Waits for callbacks before decoding the result and cleans up queued work on failure.
class WhisperRequest {
public:
    WhisperRequest(WhisperWorkspace& workspace, const TranscriptionOptions& options)
        : _workspace(workspace), _workspace_lock(workspace.mutex),
          _stop(options.stop), _exceptions(std::uncaught_exceptions()) {
        _workspace.is_running.store(true, std::memory_order_relaxed);
        try {
            _workspace.text_streamer->begin(options.callbacks);
        } catch (...) {
            _workspace.is_running.store(false, std::memory_order_relaxed);
            throw;
        }
    }
    WhisperModel::TranscriptionResult complete(WhisperDecodeResult result) {
        // The worker and final transcript share the tokenizer's mutable decode buffer.
        _workspace.text_streamer->finish();
        auto text = result.tokens.empty() ? std::string{} : _workspace.tokenizer_ptr->decode(result.tokens, true);
        const bool cancelled = _stop.stop_requested() ||
            !_workspace.is_running.load(std::memory_order_relaxed);
        return {std::move(text), std::move(result.language), std::move(result.task),
                result.no_speech_prob, result.avg_logprob,
                cancelled ? FinishReason::Cancelled : FinishReason::Stop};
    }
    ~WhisperRequest() {
        if (std::uncaught_exceptions() > _exceptions) {
            MLAModelWithBuffer::discard_queue();
            try { _workspace.text_streamer->finish(); } catch (...) {}
        }
        _workspace.is_running.store(false, std::memory_order_relaxed);
    }
private:
    WhisperWorkspace& _workspace;
    std::unique_lock<std::mutex> _workspace_lock;
    std::stop_token _stop;
    int _exceptions;
};
}

WhisperModel::TranscriptionResult WhisperModel::run_model(
    const std::filesystem::path& audio_file, const std::string& language, const std::string& task
) {
    return transcribe(audio_file, TranscriptionOptions{language, task});
}

WhisperModel::TranscriptionResult WhisperModel::run_model_from_pcm(
    std::span<const float> pcm, uint32_t sample_rate,
    const std::string& language, const std::string& task
) {
    return transcribe_from_pcm(pcm, sample_rate, TranscriptionOptions{language, task});
}

WhisperModel::TranscriptionResult WhisperModel::transcribe(
    const std::filesystem::path& audio_file, const TranscriptionOptions& options
) {
    if (options.stop.stop_requested())
        return {{}, options.language, options.task, 0.0f, std::nullopt, FinishReason::Cancelled};
    WhisperRequest request(*_workspace, options);
    if (options.stop.stop_requested())
        return request.complete({{}, options.language, options.task, 0.0f, std::nullopt});
    _logger->info("Audio file: {}", audio_file);
    auto mel = _workspace->preprocessor.preprocess(audio_file);
    return request.complete(_run_model(mel, options.language, options.task, options.stop));
}

WhisperModel::TranscriptionResult WhisperModel::transcribe_from_pcm(
    std::span<const float> pcm, uint32_t sample_rate, const TranscriptionOptions& options
) {
    if (options.stop.stop_requested())
        return {{}, options.language, options.task, 0.0f, std::nullopt, FinishReason::Cancelled};
    WhisperRequest request(*_workspace, options);
    if (options.stop.stop_requested())
        return request.complete({{}, options.language, options.task, 0.0f, std::nullopt});
    auto mel = _workspace->preprocessor.preprocess_pcm(pcm, sample_rate);
    return request.complete(_run_model(mel, options.language, options.task, options.stop));
}


WhisperDecodeResult WhisperModel::_run_model(
    const ArrayXXbf& mel,
    const std::string& language,
    const std::string& task,
    std::stop_token stop
) {
    const auto cancelled = [&] {
        return stop.stop_requested() || !_workspace->is_running.load(std::memory_order_relaxed);
    };
    // Keep CPU preprocessing and callback completion outside the MLA transaction.
    std::lock_guard execution_lock(RuntimeContext::instance().execution_mutex);
    if (cancelled())
        return {{}, language, task, 0.0f, std::nullopt};

    ChronoTimer timer_ttft(true);
    _logger->info("Language: {}", language);

    // Upload audio_tensor and run the encoder model.
    get_buffer("encoder_ifm").upload(mel.data());
    _run_encoder();
    if (cancelled())
        return {{}, language, task, 0.0f, std::nullopt};

    auto language_detect_result = _run_language_detect();
    if (cancelled())
        return {{}, language, task, 0.0f, std::nullopt};

    // Update language token id.
    std::string resolved_language;
    if (_is_auto_language(language)) {
        auto detected_language_index = language_detect_result.language_index;
        auto detected_language_token = _language_token_from_index(detected_language_index);
        _set_language_token(detected_language_token);
        resolved_language = _language_code_from_token(detected_language_token);
        _logger->info(
            "Detected language: {} token={} index={}",
            resolved_language,
            detected_language_token,
            detected_language_index
        );
    } else {
        resolved_language = _update_language(language);
    }
    auto resolved_task = _update_task(task);

    // Upload the decoder input embeds.
    const uint8_t* token_embeddings_ptr = reinterpret_cast<const uint8_t*>(
        get_buffer("token_embeddings").get_virtual_addr()
    );
    auto token_embed_size = _cfg.d_model * 2;
    auto& decoder_init_buf = get_buffer("decoder_init");
    for (uint32_t i = 0; i < _workspace->input_token_ids.size(); ++i) {
        decoder_init_buf.upload_raw(
            token_embeddings_ptr + _workspace->input_token_ids[i] * token_embed_size,
            i * token_embed_size,
            token_embed_size
        );
    }

    auto& new_token_buf = get_buffer("new_token");
    uint32_t* new_token_ptr = reinterpret_cast<uint32_t*>(new_token_buf.get_virtual_addr());
    std::vector<uint32_t> new_tokens;
    float logprob_sum = 0.0f;
    uint32_t logprob_count = 0;

    // Run decoder init model to generate the first token.
    for (uint8_t layer_idx = 0; layer_idx < _cfg.decoder_layers; ++layer_idx) {
        _workspace->decoder_init_model_map.at(layer_idx).add_to_queue();
    }
    MLAModelWithBuffer::run_queue();
    if (cancelled())
        return {{}, std::move(resolved_language), std::move(resolved_task),
                language_detect_result.no_speech_prob, std::nullopt};
    new_token_buf.invalidate_cache();
    new_tokens.emplace_back(new_token_ptr[0]);
    if (_cfg.log_probe_enabled) {
        auto& logits_buf = get_buffer("decoder_logits");
        logits_buf.invalidate_cache();
        logprob_sum += _compute_token_logprob(logits_buf, new_tokens.back());
        ++logprob_count;
    }
    const double ttft = timer_ttft.stop();
    _logger->info("Time to the first token: {:d} in {:.5f}s", new_tokens.back(), ttft);
    _workspace->text_streamer->push(DecodeCallbackType::TTFT, new_tokens.back(), ttft);
    // Run decoder pre/cache/post models to generate other tokens.
    ChronoTimer timer_tps(true);
    for (
        uint32_t token_idx = _workspace->input_token_ids.size();
        new_tokens.back() != _workspace->stop_token_id && token_idx < _cfg.max_target_positions;
        ++token_idx
    ) {
        if (cancelled())
            break;

        for (uint8_t layer_idx = 0; layer_idx < _cfg.decoder_layers; ++layer_idx) {
            WhisperDecoderModelMapKey model_key{layer_idx, token_idx};

            std::map<uint8_t, MLABufferSlice> ifm_map;
            if (layer_idx == 0) {
                ifm_map.emplace(
                    std::piecewise_construct,
                    std::forward_as_tuple(0),
                    std::forward_as_tuple(
                        &get_buffer("token_embeddings"),
                        std::vector<uint32_t>{new_tokens.back(), 0},
                        std::vector<uint32_t>{1, _cfg.d_model}
                    )
                );
            }
            _workspace->decoder_pre_model_map.at(model_key).add_to_queue(&ifm_map);
            _workspace->decoder_cache_model_map.at(model_key).add_to_queue();
            _workspace->decoder_post_model_map.at(model_key).add_to_queue();
        }

        MLAModelWithBuffer::run_queue();
        if (cancelled())
            break;
        new_token_buf.invalidate_cache();
        new_tokens.emplace_back(new_token_ptr[0]);
        if (_cfg.log_probe_enabled) {
            auto& logits_buf = get_buffer("decoder_logits");
            logits_buf.invalidate_cache();
            logprob_sum +=
                _compute_token_logprob(logits_buf, new_tokens.back());
            ++logprob_count;
        }
        const double ttnt = timer_tps.stop(true);
        _logger->info("Got token {:d} in {:.5f}s", new_tokens.back(), ttnt);

        if (new_tokens.back() == _workspace->stop_token_id)
            break;

        _workspace->text_streamer->push(DecodeCallbackType::TPS, new_tokens.back(), ttnt);
    }
    std::optional<float> avg_logprob = std::nullopt;
    if (_cfg.log_probe_enabled)
        avg_logprob = logprob_count > 0 ? logprob_sum / logprob_count : 0.0f;
    return {
        std::move(new_tokens),
        std::move(resolved_language),
        std::move(resolved_task),
        language_detect_result.no_speech_prob,
        avg_logprob
    };
}


void WhisperModel::stop_model() {
    _workspace->is_running.store(false, std::memory_order_relaxed);
}


void WhisperModel::_initialize() {
    _logger->info("Whisper model initialize starting ...");
    // Find the input token ids. This is a constant because we are only using this model to perform
    // transcription. Default to transcribe to English.
    _workspace->input_token_ids = {
        _workspace->tokenizer_ptr->token_to_id("<|startoftranscript|>"),
        _workspace->tokenizer_ptr->token_to_id("<|en|>"),
        _workspace->tokenizer_ptr->token_to_id("<|transcribe|>"),
        _workspace->tokenizer_ptr->token_to_id("<|notimestamps|>")
    };
    _workspace->stop_token_id = _workspace->tokenizer_ptr->token_to_id("<|endoftext|>");

    std::lock_guard execution_lock(RuntimeContext::instance().execution_mutex);
    _define_buffers();
    for (auto* buffers : {&_resources->buffers, &_workspace->buffers}) {
        for (auto& [name, buffer] : *buffers) buffer.try_allocate();
    }

    // Define and load the models in parallel.
    _define_models();
    MLAModelWithBuffer::load_all_models(_elf_dir, _files.get());

    if (!_resources->ready) {
        // Upload token and position embeddings.
        auto token_embeddings_file_name = (
            "devkit/" + fmt::format("{}_token_embeddings.npy", _cfg.model_name)
        );
        auto token_embeddings_tensor = cnpy::npy_load(_files->get_path(token_embeddings_file_name));
        _files->release(token_embeddings_file_name);
        get_buffer("token_embeddings").upload(token_embeddings_tensor.data<void>());

        auto position_embeddings_file_name = (
            "devkit/" + fmt::format("{}_position_embeddings.npy", _cfg.model_name)
        );
        auto position_embeddings_tensor = cnpy::npy_load(_files->get_path(position_embeddings_file_name));
        _files->release(position_embeddings_file_name);
        get_buffer("position_embeddings").upload(position_embeddings_tensor.data<void>());

        _resources->ready = true;
    }

    // Populate the future token mask.
    std::vector<Eigen::bfloat16> decoder_future_token_mask(
        _cfg.max_target_positions, std::numeric_limits<Eigen::bfloat16>::lowest()
    );
    auto& future_token_mask_buf = get_buffer("decoder_future_token_mask");
    future_token_mask_buf.clear();
    future_token_mask_buf.upload_raw(
        decoder_future_token_mask.data(),
        _cfg.max_target_positions * 2,
        decoder_future_token_mask.size() * 2
    );

    // Clear the KV caches.
    for (uint8_t layer_idx = 0; layer_idx < _cfg.decoder_layers; ++layer_idx) {
        get_buffer(fmt::format("decoder_cache_key{}", layer_idx)).clear();
        get_buffer(fmt::format("decoder_cache_val{}", layer_idx)).clear();
    }
    _logger->info("Whisper model initialize completed");
}


void WhisperModel::_define_buffers() {
    // Encoder.
    define_buffer("encoder_ifm", {2 * _cfg.max_source_positions, _cfg.num_mel_bins});
    define_buffer("encoder_ofm", {_cfg.max_source_positions, _cfg.d_model});

    // Embedding tables.
    _define_resource_buffer("token_embeddings", {_cfg.vocab_size, _cfg.d_model});
    _define_resource_buffer("position_embeddings", {_cfg.max_target_positions, _cfg.d_model});

    // Cache.
    for (uint32_t i = 0; i < _cfg.decoder_layers; ++i) {
        define_buffer(
            fmt::format("encoder_cache_key{}", i),
            {_cfg.decoder_attention_heads, _cfg.max_source_positions, _cfg.get_decoder_head_dim()}
        );
        define_buffer(
            fmt::format("encoder_cache_val{}", i),
            {_cfg.decoder_attention_heads, _cfg.max_source_positions, _cfg.get_decoder_head_dim()}
        );
        define_buffer(
            fmt::format("decoder_cache_key{}", i), {_cfg.max_target_positions, _cfg.d_model}
        );
        define_buffer(
            fmt::format("decoder_cache_val{}", i), {_cfg.max_target_positions, _cfg.d_model}
        );
    }

    // Other buffers.
    define_buffer("decoder_future_token_mask", {2 * _cfg.max_target_positions});
    define_buffer("decoder_init", {_workspace->input_token_ids.size(), _cfg.d_model});

    // Layer 0 positioned residual, pre input for later layers, and post input/output.
    define_buffer("decoder_n1_buffer1", {1, _cfg.d_model});
    // Pre output and cache input.
    define_buffer(
        "decoder_n1_buffer2", {_cfg.decoder_attention_heads, 1, _cfg.get_decoder_head_dim()}
    );
    // Cache output and post input.
    define_buffer("decoder_n1_buffer3", {1, _cfg.d_model});
    // Post output for last layer.
    define_buffer("new_token", {1}, "int32");
    define_buffer("language_detect_logits", {1, _cfg.vocab_size});
    define_buffer("decoder_logits", {1, _cfg.vocab_size});
}


void WhisperModel::_define_model(
    const std::string& model_type,
    std::variant<std::monostate, uint8_t, WhisperDecoderModelMapKey> key,
    const std::filesystem::path& model_path,
    const std::vector<MLABufferSlice>& ifms,
    const std::vector<MLABufferSlice>& ofms
) {
    if (model_type == "encoder_layer") {
        _workspace->encoder_layer_model_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(std::get<uint8_t>(key)),
            std::forward_as_tuple(model_path, ifms, ofms)
        );
    } else if (model_type == "decoder_language_detect") {
        _workspace->decoder_language_detect_model_ptr = std::make_unique<MLAModelWithBuffer>(
            model_path, ifms, ofms
        );
    } else if (model_type == "decoder_init") {
        _workspace->decoder_init_model_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(std::get<uint8_t>(key)),
            std::forward_as_tuple(model_path, ifms, ofms)
        );
    } else if (model_type == "decoder_pre") {
        _workspace->decoder_pre_model_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
            std::forward_as_tuple(model_path, ifms, ofms)
        );
    } else if (model_type == "decoder_cache") {
        _workspace->decoder_cache_model_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
            std::forward_as_tuple(model_path, ifms, ofms)
        );
    } else if (model_type == "decoder_post") {
        _workspace->decoder_post_model_map.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
            std::forward_as_tuple(model_path, ifms, ofms)
        );
    } else {
        throw std::runtime_error(fmt::format("Invalid model type: {}", model_type));
    }
}


void WhisperModel::_define_models() {
    constexpr size_t positioned_residual_output_idx = 3;

    std::vector<uint32_t> missing_encoder_layers;
    for (uint8_t layer_idx = 0; layer_idx < _cfg.encoder_layers; ++layer_idx) {
        // Deferred providers validate each ELF at serial load time, without
        // fetching all encoder weights merely to check their presence.
        if (!_files->pulls_files() &&
            !std::filesystem::is_regular_file(_get_elf_path_encoder_layer(layer_idx)))
            missing_encoder_layers.emplace_back(layer_idx);
    }
    if (!missing_encoder_layers.empty()) {
        const auto legacy_encoder_path = _elf_dir / fmt::format(
            "{}_encoder_stage1_mla.elf", _cfg.model_name
        );
        if (
            missing_encoder_layers.size() == _cfg.encoder_layers
            && std::filesystem::is_regular_file(legacy_encoder_path)
        ) {
            throw std::runtime_error(fmt::format(
                "Unsupported legacy Whisper model at '{}': found monolithic encoder '{}'. "
                "This LLiMa version requires {} layered encoder ELF files named "
                "'{}_encoder_layer<N>_stage1_mla.elf'. Download a layered model or "
                "recompile this model with the current LLiMa version.",
                _devkit_dir.parent_path().string(),
                legacy_encoder_path.filename().string(),
                _cfg.encoder_layers,
                _cfg.model_name
            ));
        }
        const auto encoder_layer_elf_count =
            _cfg.encoder_layers - missing_encoder_layers.size();
        throw std::runtime_error(fmt::format(
            "Incomplete layered Whisper encoder at '{}': found {} of {} expected ELF "
            "files; missing layer indices [{}]. Expected files named "
            "'{}_encoder_layer<N>_stage1_mla.elf'.",
            _elf_dir.string(),
            encoder_layer_elf_count,
            _cfg.encoder_layers,
            fmt::join(missing_encoder_layers, ", "),
            _cfg.model_name
        ));
    }

    _logger->info("Using layered Whisper encoder ({} ELF files)", _cfg.encoder_layers);
    for (uint8_t layer_idx = 0; layer_idx < _cfg.encoder_layers; ++layer_idx) {
        auto& ifm = get_buffer(layer_idx == 0 ? "encoder_ifm" : "encoder_ofm");
        _define_model(
            "encoder_layer",
            layer_idx,
            _get_elf_path_encoder_layer(layer_idx),
            std::vector<MLABufferSlice>{{&ifm}},
            std::vector<MLABufferSlice>{{&get_buffer("encoder_ofm")}}
        );
    }

    _define_model(
        "decoder_language_detect",
        {},
        _get_elf_path_decoder_language_detect(),
        std::vector<MLABufferSlice>{{&get_buffer("encoder_ofm")}},
        std::vector<MLABufferSlice>{
            {&get_buffer("new_token")},
            {&get_buffer("language_detect_logits")}
        }
    );

    // Decoder init model.
    uint32_t num_input_tokens = _workspace->input_token_ids.size();
    for (uint8_t layer_idx = 0; layer_idx < _cfg.decoder_layers; ++layer_idx) {
        std::vector<MLABufferSlice> ifms = {&get_buffer("decoder_init")};
        ifms.emplace_back(&get_buffer("encoder_ofm"));

        std::vector<MLABufferSlice> ofms;
        if (layer_idx < _cfg.decoder_layers - 1)
            ofms.emplace_back(&get_buffer("decoder_init"));
        else {
            ofms.emplace_back(&get_buffer("new_token"));
            if (_cfg.log_probe_enabled)
                ofms.emplace_back(&get_buffer("decoder_logits"));
        }
        ofms.emplace_back(
            &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
            std::vector<uint32_t>{0, 0},
            std::vector<uint32_t>{num_input_tokens, _cfg.d_model}
        );
        ofms.emplace_back(
            &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
            std::vector<uint32_t>{0, 0},
            std::vector<uint32_t>{num_input_tokens, _cfg.d_model}
        );
        ofms.emplace_back(
            &get_buffer(fmt::format("encoder_cache_key{}", layer_idx)),
            std::vector<uint32_t>{0, 0, 0},
            std::vector<uint32_t>{
                _cfg.decoder_attention_heads,
                _cfg.max_source_positions,
                _cfg.get_decoder_head_dim()
            }
        );
        ofms.emplace_back(
            &get_buffer(fmt::format("encoder_cache_val{}", layer_idx)),
            std::vector<uint32_t>{0, 0, 0},
            std::vector<uint32_t>{
                _cfg.decoder_attention_heads,
                _cfg.max_source_positions,
                _cfg.get_decoder_head_dim()
            }
        );
        _define_model("decoder_init", layer_idx, _get_elf_path_decoder_init(layer_idx), ifms, ofms);
    }

    // Decoder pre/cache/post.
    for (
        uint32_t token_idx = num_input_tokens;
        token_idx < _cfg.max_target_positions;
        ++token_idx
    ) {
        for (uint8_t layer_idx = 0; layer_idx < _cfg.decoder_layers; ++layer_idx) {
            WhisperDecoderModelMapKey model_key{layer_idx, token_idx};
            std::vector<MLABufferSlice> pre_ifms;
            std::vector<MLABufferSlice> pre_ofms;
            if (layer_idx == 0) {
                pre_ifms.emplace_back(&get_buffer("token_embeddings"));
                pre_ifms.emplace_back(
                    &get_buffer("position_embeddings"),
                    std::vector<uint32_t>{token_idx, 0},
                    std::vector<uint32_t>{1, _cfg.d_model}
                );
            } else {
                pre_ifms.emplace_back(&get_buffer("decoder_n1_buffer1"));
            }
            pre_ofms.emplace_back(&get_buffer("decoder_n1_buffer2"));
            pre_ofms.emplace_back(
                &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                std::vector<uint32_t>{token_idx, 0},
                std::vector<uint32_t>{1, _cfg.d_model}
            );
            pre_ofms.emplace_back(
                &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                std::vector<uint32_t>{token_idx, 0},
                std::vector<uint32_t>{1, _cfg.d_model}
            );
            if (layer_idx == 0)
                pre_ofms.emplace_back(&get_buffer("decoder_n1_buffer1"));
            _define_model(
                "decoder_pre", model_key, _get_elf_path_decoder_pre(layer_idx), pre_ifms, pre_ofms
            );

            std::vector<MLABufferSlice> cache_ofms{&get_buffer("decoder_n1_buffer3")};
            if (_cfg.decoder_use_future_token_mask) {
                std::vector<MLABufferSlice> cache_ifms{
                    pre_ofms[0],
                    {
                        &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                        {0, 0},
                        {_cfg.max_target_positions, _cfg.d_model}
                    },
                    {
                        &get_buffer("decoder_future_token_mask"),
                        {_cfg.max_target_positions - token_idx - 1},
                        {_cfg.max_target_positions}
                    },
                    {
                        &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                        {0, 0},
                        {_cfg.max_target_positions, _cfg.d_model}
                    }
                };
                _define_model(
                    "decoder_cache",
                    model_key,
                    _get_elf_path_decoder_cache(_cfg.max_target_positions - 1),
                    cache_ifms,
                    cache_ofms
                );
            } else {
                std::vector<MLABufferSlice> cache_ifms{
                    pre_ofms[0],
                    {
                        &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                        {0, 0},
                        {token_idx + 1, _cfg.d_model}
                    },
                    {
                        &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                        {0, 0},
                        {token_idx + 1, _cfg.d_model}
                    }
                };
                _define_model(
                    "decoder_cache",
                    model_key,
                    _get_elf_path_decoder_cache(token_idx),
                    cache_ifms,
                    cache_ofms
                );
            }

            std::vector<MLABufferSlice> post_ifms{
                layer_idx == 0
                    ? pre_ofms.at(positioned_residual_output_idx)
                    : pre_ifms[0],
                cache_ofms[0],
                {&get_buffer(fmt::format("encoder_cache_key{}", layer_idx))},
                {&get_buffer(fmt::format("encoder_cache_val{}", layer_idx))},
            };
            std::vector<MLABufferSlice> post_ofms;
            if (layer_idx < _cfg.decoder_layers - 1) {
                post_ofms.emplace_back(&get_buffer("decoder_n1_buffer1"));
            } else {
                post_ofms.emplace_back(&get_buffer("new_token"));
                if (_cfg.log_probe_enabled)
                    post_ofms.emplace_back(&get_buffer("decoder_logits"));
            }
            _define_model(
                "decoder_post",
                model_key,
                _get_elf_path_decoder_post(layer_idx),
                post_ifms,
                post_ofms
            );
        }
    }
}


std::filesystem::path WhisperModel::_get_elf_path_encoder_layer(uint8_t layer_idx) const {
    return _elf_dir / fmt::format(
        "{}_encoder_layer{}_stage1_mla.elf", _cfg.model_name, layer_idx
    );
}


std::filesystem::path WhisperModel::_get_elf_path_decoder_init(uint8_t layer_idx) const {
    auto elf_file_name = fmt::format(
        "{}_decoder_init_layer{}_stage1_mla.elf", _cfg.model_name, layer_idx
    );
    return _elf_dir / elf_file_name;
}


std::filesystem::path WhisperModel::_get_elf_path_decoder_pre(uint8_t layer_idx) const {
    auto elf_file_name = fmt::format(
        "{}_decoder_n1_pre_layer{}_stage1_mla.elf", _cfg.model_name, layer_idx
    );
    return _elf_dir / elf_file_name;
}


std::filesystem::path WhisperModel::_get_elf_path_decoder_cache(uint16_t token_idx) const {
    auto elf_file_name = fmt::format(
        "{}_decoder_n1_cache_token{}_stage1_mla.elf", _cfg.model_name, token_idx
    );
    return _elf_dir / elf_file_name;
}


std::filesystem::path WhisperModel::_get_elf_path_decoder_post(uint8_t layer_idx) const {
    auto elf_file_name = fmt::format(
        "{}_decoder_n1_post_layer{}_stage1_mla.elf", _cfg.model_name, layer_idx
    );
    return _elf_dir / elf_file_name;
}


std::filesystem::path WhisperModel::_get_elf_path_decoder_language_detect() const {
    return _elf_dir / fmt::format(
        "{}_decoder_language_detect_stage1_mla.elf", _cfg.model_name
    );
}


bool WhisperModel::_is_auto_language(const std::string& language) const {
    return language.empty() || language == "auto";
}


void WhisperModel::_run_encoder() {
    for (auto& [layer_idx, encoder_layer_model] : _workspace->encoder_layer_model_map) {
        _logger->debug("Queueing Whisper encoder layer {}", layer_idx);
        encoder_layer_model.add_to_queue();
    }
    MLAModelWithBuffer::run_queue();
}


WhisperModel::LanguageDetectResult WhisperModel::_run_language_detect() {
    _workspace->decoder_language_detect_model_ptr->run();
    auto& new_token_buf = get_buffer("new_token");
    new_token_buf.invalidate_cache();
    auto* token_ptr = reinterpret_cast<uint32_t*>(new_token_buf.get_virtual_addr());
    // HF tokenizers name this token <|nocaptions|>; Whisper generation treats it as
    // the no-speech token at the id immediately before <|notimestamps|>.
    auto no_speech_token_id = _workspace->tokenizer_ptr->token_to_id("<|notimestamps|>") - 1;
    auto& logits_buf = get_buffer("language_detect_logits");
    logits_buf.invalidate_cache();
    return {
        token_ptr[0],
        _compute_token_prob(logits_buf, no_speech_token_id)
    };
}


float WhisperModel::_compute_token_logprob(MLABuffer& logits_buf, uint32_t token_id) {
    if (token_id >= _cfg.vocab_size)
        throw std::runtime_error(fmt::format("Invalid token id for logprob: {}", token_id));

    auto* logits_ptr = reinterpret_cast<Eigen::bfloat16*>(logits_buf.get_virtual_addr());

    float max_logit = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < _cfg.vocab_size; ++i) {
        max_logit = std::max(max_logit, static_cast<float>(logits_ptr[i]));
    }

    float exp_sum = 0.0f;
    for (uint32_t i = 0; i < _cfg.vocab_size; ++i) {
        exp_sum += expf(static_cast<float>(logits_ptr[i]) - max_logit);
    }
    return static_cast<float>(logits_ptr[token_id]) - (max_logit + logf(exp_sum));
}


float WhisperModel::_compute_token_prob(MLABuffer& logits_buf, uint32_t token_id) {
    return expf(_compute_token_logprob(logits_buf, token_id));
}


uint32_t WhisperModel::_language_token_from_index(uint32_t language_idx) const {
    if (language_idx >= _cfg.language_token_ids.size()) {
        throw std::runtime_error(
            fmt::format("Invalid detected language index: {}", language_idx)
        );
    }
    return _cfg.language_token_ids[language_idx];
}


void WhisperModel::_set_language_token(uint32_t token_id) {
    _workspace->input_token_ids[1] = token_id;
}


std::string WhisperModel::_language_code_from_token(uint32_t token_id) const {
    auto it = std::find(
        _cfg.language_token_ids.begin(), _cfg.language_token_ids.end(), token_id
    );
    if (it == _cfg.language_token_ids.end())
        return "unknown";

    auto idx = static_cast<size_t>(std::distance(_cfg.language_token_ids.begin(), it));
    return _cfg.language_codes[idx];
}


std::string WhisperModel::_update_language(const std::string& language) {
    std::string language_code;
    if (auto it = _TO_LANGUAGE_CODE.find(language); it != _TO_LANGUAGE_CODE.end())
        language_code = it->second;
    else
        language_code = language;
    if (
        auto it = std::find(_cfg.language_codes.begin(), _cfg.language_codes.end(), language_code);
        it != _cfg.language_codes.end()
    ) {
        auto idx = static_cast<size_t>(std::distance(_cfg.language_codes.begin(), it));
        _set_language_token(_cfg.language_token_ids[idx]);
        return language_code;
    } else {
        throw std::runtime_error("Invalid language: " + language);
    }
}


std::string WhisperModel::_update_task(const std::string& task) {
    if (task == "transcribe") {
        _workspace->input_token_ids[2] = _workspace->tokenizer_ptr->token_to_id("<|transcribe|>");
        return task;
    }
    if (task == "translate") {
        _workspace->input_token_ids[2] = _workspace->tokenizer_ptr->token_to_id("<|translate|>");
        return task;
    }
    throw std::runtime_error("Invalid Whisper task: " + task);
}


}
}
