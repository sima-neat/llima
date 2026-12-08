#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <utility>

extern "C"
{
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

#include "RuntimeUtils.hpp"
#include "Utils.hpp"
#include "WhisperModel.hpp"
#include "mla/RuntimeContext.hpp"
#include "package/ModelResources.hpp"
#include "package/PackageFiles.hpp"


namespace simaai::llima
{

    // Per-model preprocessing, decoder buffers, tokenizer, streamer and program bindings.
    // Its mutex allows only one transcription request at a time.
    struct WhisperWorkspace
    {
        WhisperWorkspace(std::shared_ptr<FileProvider> files, const std::filesystem::path& identity) :
            preprocessor(std::move(files), identity), is_running(false)
        {}
        std::map<std::string, MlaBuffer> buffers;
        std::mutex mutex;
        WhisperPreprocessor preprocessor;
        std::unique_ptr<Tokenizer> tokenizer_ptr;
        std::unique_ptr<TextStreamer> streamer;
        std::atomic<bool> is_running;
        std::map<uint8_t, MlaModelWithBuffer> encoder_layer_model_map;
        std::unique_ptr<MlaModelWithBuffer> decoder_language_detect_model_ptr;
        std::map<uint8_t, MlaModelWithBuffer> decoder_init_model_map;
        WhisperDecoderModelMap decoder_pre_model_map;
        WhisperDecoderModelMap decoder_cache_model_map;
        WhisperDecoderModelMap decoder_post_model_map;
        std::vector<uint32_t> input_token_ids;
        uint32_t stop_token_id;
    };

    namespace
    {
        std::mutex& get_fftw_planner_mutex()
        {
            static std::mutex s_mutex;
            return s_mutex;
        }
    } // namespace

    // Shared mel filters and window coefficients used by Whisper preprocessors.
    struct WhisperPreprocessResources
    {
        explicit WhisperPreprocessResources(std::unique_ptr<std::istream> config,
                                            std::shared_ptr<FileProvider> provider = nullptr) :
            files(std::move(provider))
        {
            const auto filters = nlohmann::json::parse(*config).at("mel_filters");
            mel_filters.resize(filters.size(), filters[0].size());
            for (uint32_t i = 0; i < filters.size(); ++i)
            {
                mel_filters.row(i) =
                    Eigen::Map<Eigen::RowVectorXd>(filters[i].get<std::vector<double>>().data(), filters[i].size());
            }
            hanning_window.resize(WhisperPreprocessor::NFft);
            for (uint32_t i = 0; i < WhisperPreprocessor::NFft; ++i)
            {
                hanning_window[i] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / WhisperPreprocessor::NFft);
            }
        }
        WhisperPreprocessResources(const std::filesystem::path&, const std::shared_ptr<FileProvider>& provider) :
            WhisperPreprocessResources(provider->open_stream("devkit/preprocessor_config.json"), provider)
        {}
        std::shared_ptr<FileProvider> files;
        ArrayXXd mel_filters;
        ArrayXd hanning_window;
    };

    WhisperPreprocessor::WhisperPreprocessor(const std::filesystem::path& devkit_dir) :
        WhisperPreprocessor(DiskFileProvider(devkit_dir).open_stream("preprocessor_config.json"))
    {}

    WhisperPreprocessor::WhisperPreprocessor(const std::shared_ptr<FileProvider>& files) :
        WhisperPreprocessor(
            std::make_shared<WhisperPreprocessResources>(files->open_stream("devkit/preprocessor_config.json"), files))
    {}

    WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<FileProvider> files,
                                             const std::filesystem::path& identity) :
        WhisperPreprocessor(acquire_package_resource<WhisperPreprocessResources>(identity, std::move(files)))
    {}

    WhisperPreprocessor::WhisperPreprocessor(std::unique_ptr<std::istream> config) :
        WhisperPreprocessor(std::make_shared<WhisperPreprocessResources>(std::move(config)))
    {}

    WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<const WhisperPreprocessResources> resources) :
        resources_(std::move(resources))
    {
        padded_audio_tensor_.resize(NSamples + NFft);

        // FFT.
        fft_in_ = fftw_alloc_real(NFft);
        if (!fft_in_) { throw std::bad_alloc(); }
        fft_out_ = fftw_alloc_complex(NFrames * (NFft / 2 + 1));
        if (!fft_out_)
        {
            fftw_free(fft_in_);
            throw std::bad_alloc();
        }
        std::lock_guard planner_lock(get_fftw_planner_mutex());
        fft_plan_ = fftw_plan_dft_r2c_1d(NFft, fft_in_, fft_out_, FFTW_PATIENT);
        if (!fft_plan_)
        {
            fftw_free(fft_in_);
            fftw_free(fft_out_);
            throw std::runtime_error("FFTW plan creation failed");
        }
    }


    WhisperPreprocessor::~WhisperPreprocessor()
    {
        std::lock_guard planner_lock(get_fftw_planner_mutex());
        fftw_free(fft_in_);
        fftw_free(fft_out_);
        fftw_destroy_plan(fft_plan_);
    }


    ArrayXXbf WhisperPreprocessor::preprocess(const std::filesystem::path& audio_file_name)
    {
        auto audio = load_audio_ffmpeg(audio_file_name);
        return preprocess_pcm({ audio.data(), static_cast<size_t>(audio.size()) }, SampleRate);
    }

    ArrayXf WhisperPreprocessor::load_audio(const std::filesystem::path& audio_file_name)
    {
        return load_audio_ffmpeg(audio_file_name);
    }


    ArrayXXbf WhisperPreprocessor::preprocess_pcm(std::span<const float> pcm, uint32_t sample_rate)
    {
        if (sample_rate != SampleRate)
        {
            throw std::runtime_error("WhisperPreprocessor::preprocess_pcm requires 16 kHz PCM");
        }
        ArrayXf audio_tensor = ArrayXf::Zero(NSamples);
        const auto copy_len  = std::min<size_t>(pcm.size(), NSamples);
        std::copy_n(pcm.data(), copy_len, audio_tensor.data());
        return log_mel_spectrogram(audio_tensor);
    }


    namespace
    {
        // Releases FFmpeg audio objects when their owning smart pointers are destroyed.
        struct FFmpegDeleter
        {
            void operator()(AVFormatContext* p) { avformat_close_input(&p); }
            void operator()(AVCodecContext* p) { avcodec_free_context(&p); }
            void operator()(SwrContext* p) { swr_free(&p); }
            void operator()(AVPacket* p) { av_packet_free(&p); }
            void operator()(AVFrame* p) { av_frame_free(&p); }
        };
        template <typename T_Type>
        using ScopedPtr = std::unique_ptr<T_Type, FFmpegDeleter>;
    } // namespace

    ArrayXf WhisperPreprocessor::load_audio_ffmpeg(const std::filesystem::path& audio_file_name)
    {
        av_log_set_level(AV_LOG_ERROR);

        // 1. Open Input
        AVFormatContext* ctx_raw = nullptr;
        if (avformat_open_input(&ctx_raw, audio_file_name.string().c_str(), nullptr, nullptr) < 0)
        {
            throw std::runtime_error(fmt::format("LibAv: Open failed: {}", audio_file_name.string()));
        }
        ScopedPtr<AVFormatContext> fmt_ctx(ctx_raw);

        if (avformat_find_stream_info(fmt_ctx.get(), nullptr) < 0)
        {
            throw std::runtime_error("LibAv: No stream info");
        }

        // 2. Find Stream & Codec
        int stream_idx = av_find_best_stream(fmt_ctx.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
        if (stream_idx < 0) { throw std::runtime_error("LibAv: No audio stream"); }

        AVCodecParameters* params = fmt_ctx->streams[stream_idx]->codecpar;
        const AVCodec* codec      = avcodec_find_decoder(params->codec_id);
        if (!codec) { throw std::runtime_error("LibAv: Decoder not found"); }

        // 3. Setup Codec
        ScopedPtr<AVCodecContext> codec_ctx(avcodec_alloc_context3(codec));
        if (!codec_ctx) { throw std::runtime_error("LibAv: Codec alloc failed"); }

        if (avcodec_parameters_to_context(codec_ctx.get(), params) < 0)
        {
            throw std::runtime_error("LibAv: Params copy failed");
        }
        if (avcodec_open2(codec_ctx.get(), codec, nullptr) < 0)
        {
            throw std::runtime_error("LibAv: Codec open failed");
        }

        // 4. Setup Resampler
        AVChannelLayout out_layout = AV_CHANNEL_LAYOUT_MONO;
        SwrContext* swr_raw        = nullptr;
        int ret = swr_alloc_set_opts2(&swr_raw, &out_layout, AV_SAMPLE_FMT_S16, 16000, &codec_ctx->ch_layout,
                                      codec_ctx->sample_fmt, codec_ctx->sample_rate, 0, nullptr);
        if (ret < 0 || !swr_raw || swr_init(swr_raw) < 0) { throw std::runtime_error("LibAv: Swr setup failed"); }
        ScopedPtr<SwrContext> swr_ctx(swr_raw);

        // 5. Decoding Loop
        ScopedPtr<AVPacket> packet(av_packet_alloc());
        ScopedPtr<AVFrame> frame(av_frame_alloc());
        if (!packet || !frame) { throw std::runtime_error("LibAv: Allocation failed"); }

        std::vector<int16_t> samples;
        std::vector<int16_t> pcm_buf;

        auto process_data = [&](const uint8_t** in_data, int in_count) {
            int delay     = swr_get_delay(swr_ctx.get(), codec_ctx->sample_rate);
            int out_count = av_rescale_rnd(delay + in_count, 16000, codec_ctx->sample_rate, AV_ROUND_UP);

            if (out_count > 0)
            {
                if (pcm_buf.size() < static_cast<size_t>(out_count)) { pcm_buf.resize(out_count); }
                uint8_t* out_ptrs[1] = { reinterpret_cast<uint8_t*>(pcm_buf.data()) };

                int ret = swr_convert(swr_ctx.get(), out_ptrs, out_count, in_data, in_count);
                if (ret > 0)
                {
                    if (samples.size() + ret > MaxAudioSamples)
                    {
                        throw std::invalid_argument(
                            fmt::format("Audio longer than {} s is not supported", MaxAudioSeconds));
                    }
                    samples.insert(samples.end(), pcm_buf.begin(), pcm_buf.begin() + ret);
                }
            }
        };

        while (av_read_frame(fmt_ctx.get(), packet.get()) >= 0)
        {
            if (packet->stream_index == stream_idx)
            {
                if (avcodec_send_packet(codec_ctx.get(), packet.get()) >= 0)
                {
                    while (avcodec_receive_frame(codec_ctx.get(), frame.get()) >= 0)
                    {
                        process_data(const_cast<const uint8_t**>(frame->data), frame->nb_samples);
                    }
                }
            }
            av_packet_unref(packet.get());
        }

        // Flush resampler
        process_data(nullptr, 0);

        // 6. Return
        Eigen::Map<ArrayXi16> map(samples.data(), samples.size());
        return map.cast<float>() * (1.0f / 32768.0f);
    }


    ArrayXXbf WhisperPreprocessor::log_mel_spectrogram(ArrayXf& audio_tensor)
    {
        // Reflect pad the signal.
        padded_audio_tensor_.segment(NFft / 2, NSamples) = audio_tensor;
        padded_audio_tensor_.head(NFft / 2)              = audio_tensor.segment(1, NFft / 2).reverse();
        padded_audio_tensor_.tail(NFft / 2) = (audio_tensor.segment(NSamples - 1 - NFft / 2, NFft / 2).reverse());

        // Compute stft.
        Eigen::Map<Eigen::ArrayXd> fft_in_map(fft_in_, NFft);
        for (uint32_t i = 0; i < NFrames; ++i)
        {
            fft_in_map =
                (padded_audio_tensor_.segment(i * HopLength, NFft).cast<double>() * resources_->hanning_window);
            fftw_execute_dft_r2c(fft_plan_, fft_in_, fft_out_ + i * (NFft / 2 + 1));
        }
        Eigen::Map<ArrayXXcd> stft_result(reinterpret_cast<std::complex<double>*>(fft_out_), NFrames, NFft / 2 + 1);

        // Post process.
        ArrayXXd tmp = ((stft_result.abs2().matrix() * resources_->mel_filters.matrix().transpose())
                            .array()
                            .cwiseMax(1e-10)
                            .log10());
        return ((tmp.cwiseMax(tmp.maxCoeff() - 8.0) + 4.0) / 4.0).cast<Eigen::bfloat16>();
    }


    const std::map<std::string, std::string> WhisperModel::ToLanguageCode = {
        { "english", "en" },        { "chinese", "zh" },     { "german", "de" },        { "spanish", "es" },
        { "russian", "ru" },        { "korean", "ko" },      { "french", "fr" },        { "japanese", "ja" },
        { "portuguese", "pt" },     { "turkish", "tr" },     { "polish", "pl" },        { "catalan", "ca" },
        { "dutch", "nl" },          { "arabic", "ar" },      { "swedish", "sv" },       { "italian", "it" },
        { "indonesian", "id" },     { "hindi", "hi" },       { "finnish", "fi" },       { "vietnamese", "vi" },
        { "hebrew", "he" },         { "ukrainian", "uk" },   { "greek", "el" },         { "malay", "ms" },
        { "czech", "cs" },          { "romanian", "ro" },    { "danish", "da" },        { "hungarian", "hu" },
        { "tamil", "ta" },          { "norwegian", "no" },   { "thai", "th" },          { "urdu", "ur" },
        { "croatian", "hr" },       { "bulgarian", "bg" },   { "lithuanian", "lt" },    { "latin", "la" },
        { "maori", "mi" },          { "malayalam", "ml" },   { "welsh", "cy" },         { "slovak", "sk" },
        { "telugu", "te" },         { "persian", "fa" },     { "latvian", "lv" },       { "bengali", "bn" },
        { "serbian", "sr" },        { "azerbaijani", "az" }, { "slovenian", "sl" },     { "kannada", "kn" },
        { "estonian", "et" },       { "macedonian", "mk" },  { "breton", "br" },        { "basque", "eu" },
        { "icelandic", "is" },      { "armenian", "hy" },    { "nepali", "ne" },        { "mongolian", "mn" },
        { "bosnian", "bs" },        { "kazakh", "kk" },      { "albanian", "sq" },      { "swahili", "sw" },
        { "galician", "gl" },       { "marathi", "mr" },     { "punjabi", "pa" },       { "sinhala", "si" },
        { "khmer", "km" },          { "shona", "sn" },       { "yoruba", "yo" },        { "somali", "so" },
        { "afrikaans", "af" },      { "occitan", "oc" },     { "georgian", "ka" },      { "belarusian", "be" },
        { "tajik", "tg" },          { "sindhi", "sd" },      { "gujarati", "gu" },      { "amharic", "am" },
        { "yiddish", "yi" },        { "lao", "lo" },         { "uzbek", "uz" },         { "faroese", "fo" },
        { "haitian creole", "ht" }, { "pashto", "ps" },      { "turkmen", "tk" },       { "nynorsk", "nn" },
        { "maltese", "mt" },        { "sanskrit", "sa" },    { "luxembourgish", "lb" }, { "myanmar", "my" },
        { "tibetan", "bo" },        { "tagalog", "tl" },     { "malagasy", "mg" },      { "assamese", "as" },
        { "tatar", "tt" },          { "hawaiian", "haw" },   { "lingala", "ln" },       { "hausa", "ha" },
        { "bashkir", "ba" },        { "javanese", "jw" },    { "sundanese", "su" },     { "cantonese", "yue" },
        { "burmese", "my" },        { "valencian", "ca" },   { "flemish", "nl" },       { "haitian", "ht" },
        { "letzeburgesch", "lb" },  { "pushto", "ps" },      { "panjabi", "pa" },       { "moldavian", "ro" },
        { "moldovan", "ro" },       { "sinhalese", "si" },   { "castilian", "es" },     { "mandarin", "zh" }
    };


    WhisperModel::~WhisperModel() = default;

    void WhisperModel::define_buffer(const std::string& name,
                                     const std::vector<size_t>& shape,
                                     const std::string& dtype,
                                     bool align_last_dim)
    {
        workspace_->buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }
    void WhisperModel::define_resource_buffer(const std::string& name, const std::vector<size_t>& shape)
    {
        resources_->buffers.try_emplace(name, name, shape, "bfloat16", true);
    }
    MlaBuffer& WhisperModel::get_buffer(const std::string& name)
    {
        if (auto it = workspace_->buffers.find(name); it != workspace_->buffers.end()) { return it->second; }
        return resources_->buffers.at(name);
    }

    void WhisperModel::set_info_callback(InfoCallback callback)
    {
        auto lock = acquire_idle_lock(workspace_->mutex, "ASR defaults");
        workspace_->streamer->set_info_callback(std::move(callback));
    }

    void WhisperModel::set_text_callback(TextCallback callback)
    {
        auto lock = acquire_idle_lock(workspace_->mutex, "ASR defaults");
        workspace_->streamer->set_text_callback(std::move(callback));
    }

    void WhisperModel::set_performance_summary_enabled(bool enabled)
    {
        auto lock = acquire_idle_lock(workspace_->mutex, "ASR defaults");
        workspace_->streamer->set_performance_summary_enabled(enabled);
    }

    void WhisperModel::wait_for_streamer_completion()
    {
        workspace_->streamer->wait_streaming();
    }

    WhisperModel::WhisperModel(const std::filesystem::path& model_path) : WhisperModel(model_path, nullptr) {}

    WhisperModel::WhisperModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> files) :
        resources_(ModelResources<WhisperConfig>::acquire(model_path, std::move(files))), cfg_(resources_->cfg),
        elf_dir_(resources_->elf_dir), devkit_dir_(resources_->devkit_dir), files_(resources_->files),
        logger_(resources_->logger), workspace_(std::make_unique<WhisperWorkspace>(files_, model_path))
    {
        workspace_->tokenizer_ptr = Tokenizer::from_hf_json(files_->get_path("devkit/tokenizer.json"));
        files_->release("devkit/tokenizer.json");
        workspace_->streamer = std::make_unique<TextStreamer>(
            workspace_->tokenizer_ptr.get(), [](const std::string&, double) {}, [](const std::string&, bool, bool) {});
        workspace_->streamer->set_performance_summary_enabled(false);
        initialize();

        // Run one dummy query to cache the system prompt and warm up other libraries.
        workspace_->streamer->disable();
        run_model(s_sample_audio_file_name.value(), "en");
        workspace_->streamer->enable();
    }


    // Generated token IDs and transcription metadata before final text decoding.
    struct WhisperDecodeResult
    {
        std::vector<uint32_t> tokens;
        std::string language;
        std::string task;
        float no_speech_prob;
        std::optional<float> avg_logprob;
    };

    // Text tokens and metadata from one 30-second window.
    struct WhisperWindowResult
    {
        std::vector<uint32_t> tokens;
        bool finished = false; // False when the window stopped at the token limit or was cancelled.
        std::string language;
        std::string task;
        float no_speech_prob   = 0.0f;
        float logprob_sum      = 0.0f;
        uint32_t logprob_count = 0;
    };

    namespace
    {
        // Locks the transcription workspace and starts callbacks for one request.
        // Waits for callbacks before decoding the result and cleans up queued work on failure.
        class WhisperRequest
        {
        public:

            WhisperRequest(WhisperWorkspace& workspace, const TranscriptionOptions& options) :
                workspace_(workspace), workspace_lock_(workspace.mutex), stop_(options.stop),
                exceptions_(std::uncaught_exceptions())
            {
                workspace_.is_running.store(true, std::memory_order_relaxed);
                try
                {
                    workspace_.streamer->begin(options.callbacks);
                }
                catch (...)
                {
                    workspace_.is_running.store(false, std::memory_order_relaxed);
                    throw;
                }
            }
            WhisperModel::TranscriptionResult complete(WhisperDecodeResult result)
            {
                // The worker and final transcript share the tokenizer's mutable decode buffer.
                workspace_.streamer->finish();
                auto text =
                    result.tokens.empty() ? std::string {} : workspace_.tokenizer_ptr->decode(result.tokens, true);
                const bool cancelled = stop_.stop_requested() || !workspace_.is_running.load(std::memory_order_relaxed);
                return { std::move(text),        std::move(result.language),
                         std::move(result.task), result.no_speech_prob,
                         result.avg_logprob,     cancelled ? FinishReason::Cancelled : FinishReason::Stop };
            }
            ~WhisperRequest()
            {
                if (std::uncaught_exceptions() > exceptions_)
                {
                    MlaModelWithBuffer::discard_queue();
                    try
                    {
                        workspace_.streamer->finish();
                    }
                    catch (...)
                    {}
                }
                workspace_.is_running.store(false, std::memory_order_relaxed);
            }

        private:

            WhisperWorkspace& workspace_;
            std::unique_lock<std::mutex> workspace_lock_;
            std::stop_token stop_;
            int exceptions_;
        };
    } // namespace

    WhisperModel::TranscriptionResult WhisperModel::run_model(const std::filesystem::path& audio_file,
                                                              const std::string& language,
                                                              const std::string& task)
    {
        return transcribe(audio_file, TranscriptionOptions { language, task });
    }

    WhisperModel::TranscriptionResult WhisperModel::run_model_from_pcm(std::span<const float> pcm,
                                                                       uint32_t sample_rate,
                                                                       const std::string& language,
                                                                       const std::string& task)
    {
        return transcribe_from_pcm(pcm, sample_rate, TranscriptionOptions { language, task });
    }

    template <class T_LoadPcm>
    WhisperModel::TranscriptionResult
    WhisperModel::transcribe_with(const TranscriptionOptions& options, uint32_t sample_rate, const T_LoadPcm& load_pcm)
    {
        if (options.stop.stop_requested())
        {
            return { {}, options.language, options.task, 0.0f, std::nullopt, FinishReason::Cancelled };
        }
        WhisperRequest request(*workspace_, options);
        if (options.stop.stop_requested())
        {
            return request.complete({ {}, options.language, options.task, 0.0f, std::nullopt });
        }
        const auto prompt_ids = encode_prompt(options.prompt);
        const auto& audio     = load_pcm();
        return request.complete(
            transcribe_pcm({ audio.data(), static_cast<size_t>(audio.size()) }, sample_rate, options, prompt_ids));
    }

    WhisperModel::TranscriptionResult WhisperModel::transcribe(const std::filesystem::path& audio_file,
                                                               const TranscriptionOptions& options)
    {
        return transcribe_with(options, WhisperPreprocessor::SampleRate, [&] {
            logger_->info("Audio file: {}", audio_file);
            return workspace_->preprocessor.load_audio(audio_file);
        });
    }

    WhisperModel::TranscriptionResult WhisperModel::transcribe_from_pcm(std::span<const float> pcm,
                                                                        uint32_t sample_rate,
                                                                        const TranscriptionOptions& options)
    {
        return transcribe_with(options, sample_rate, [&] { return pcm; });
    }


    WhisperDecodeResult WhisperModel::transcribe_pcm(std::span<const float> pcm,
                                                     uint32_t sample_rate,
                                                     const TranscriptionOptions& options,
                                                     const std::vector<uint32_t>& prompt_ids)
    {
        if (sample_rate != WhisperPreprocessor::SampleRate)
        {
            throw std::runtime_error("WhisperPreprocessor::preprocess_pcm requires 16 kHz PCM");
        }
        if (pcm.size() > WhisperPreprocessor::MaxAudioSamples)
        {
            throw std::invalid_argument(
                fmt::format("Audio longer than {} s is not supported", WhisperPreprocessor::MaxAudioSeconds));
        }
        const auto cancelled = [&] {
            return options.stop.stop_requested() || !workspace_->is_running.load(std::memory_order_relaxed);
        };

        // Audio longer than one encoder input runs as consecutive fixed windows. A trailing remainder
        // under 100 ms, such as resampler rounding, cannot hold speech and is skipped.
        constexpr size_t window_samples     = WhisperPreprocessor::NSamples;
        constexpr size_t min_window_samples = WhisperPreprocessor::SampleRate / 10;
        size_t num_windows                  = pcm.size() / window_samples;
        if (num_windows == 0 || pcm.size() % window_samples >= min_window_samples) { ++num_windows; }
        if (num_windows > 1) { logger_->info("Whisper long-form audio: {} windows", num_windows); }

        const size_t max_context_tokens = cfg_.max_target_positions / 2 - 1;
        // Text before context_begin is not carried into later windows.
        size_t context_begin = 0;
        std::string language = options.language;
        WhisperDecodeResult result { {}, options.language, options.task, 1.0f, std::nullopt };
        float logprob_sum      = 0.0f;
        uint32_t logprob_count = 0;
        for (size_t window_idx = 0; window_idx < num_windows; ++window_idx)
        {
            if (window_idx > 0 && cancelled()) { break; }

            // The prompt applies to every window, and preceding text fills the remaining context.
            std::vector<uint32_t> context_ids = prompt_ids;
            if (options.condition_on_previous_text)
            {
                const size_t budget = max_context_tokens - prompt_ids.size();
                const size_t begin =
                    std::max(context_begin, result.tokens.size() - std::min(budget, result.tokens.size()));
                context_ids.insert(context_ids.end(), result.tokens.begin() + begin, result.tokens.end());
            }

            const size_t offset = window_idx * window_samples;
            const auto window   = pcm.subspan(offset, std::min(window_samples, pcm.size() - offset));
            auto window_result  = transcribe_window(workspace_->preprocessor.preprocess_pcm(window, sample_rate),
                                                    language, options.task, context_ids, window_idx == 0, options.stop);
            if (window_idx == 0)
            {
                // Later windows keep the language detected in the first one.
                language        = window_result.language;
                result.language = std::move(window_result.language);
                result.task     = std::move(window_result.task);
            }
            result.no_speech_prob = std::min(result.no_speech_prob, window_result.no_speech_prob);
            logprob_sum += window_result.logprob_sum;
            logprob_count += window_result.logprob_count;
            result.tokens.insert(result.tokens.end(), window_result.tokens.begin(), window_result.tokens.end());
            // A window cut off at the token limit is often a repetition loop; don't carry it on.
            if (!window_result.finished) { context_begin = result.tokens.size(); }
        }
        if (cfg_.log_probe_enabled) { result.avg_logprob = logprob_count > 0 ? logprob_sum / logprob_count : 0.0f; }
        return result;
    }


    WhisperWindowResult WhisperModel::transcribe_window(const ArrayXXbf& mel,
                                                        const std::string& language,
                                                        const std::string& task,
                                                        const std::vector<uint32_t>& context_ids,
                                                        bool first_window,
                                                        std::stop_token stop)
    {
        const auto cancelled = [&] {
            return stop.stop_requested() || !workspace_->is_running.load(std::memory_order_relaxed);
        };
        // Keep CPU preprocessing and callback completion outside the MLA transaction.
        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        WhisperWindowResult result { .language = language, .task = task };
        if (cancelled()) { return result; }

        ChronoTimer timer_ttft(true);
        logger_->info("Language: {}", language);

        // Upload audio_tensor and run the encoder model.
        get_buffer("encoder_ifm").upload(mel.data());
        run_encoder();
        if (cancelled()) { return result; }

        auto language_detect_result = run_language_detect();
        result.no_speech_prob       = language_detect_result.no_speech_prob;
        if (cancelled()) { return result; }

        // Update language token id.
        if (is_auto_language(language))
        {
            auto detected_language_index = language_detect_result.language_index;
            auto detected_language_token = get_language_token(detected_language_index);
            set_language_token(detected_language_token);
            result.language = get_language_code(detected_language_token);
            logger_->info("Detected language: {} token={} index={}", result.language, detected_language_token,
                          detected_language_index);
        }
        else { result.language = update_language(language); }
        result.task = update_task(task);

        // Context precedes the start sequence after <|startofprev|>, as in OpenAI Whisper.
        const auto& input_token_ids = workspace_->input_token_ids;
        std::vector<uint32_t> decoder_input_ids;
        if (!context_ids.empty())
        {
            decoder_input_ids.reserve(1 + context_ids.size() + input_token_ids.size());
            logger_->info("Whisper context tokens: {}", context_ids.size());
            decoder_input_ids.emplace_back(workspace_->tokenizer_ptr->token_to_id("<|startofprev|>"));
            decoder_input_ids.insert(decoder_input_ids.end(), context_ids.begin(), context_ids.end());
        }
        decoder_input_ids.insert(decoder_input_ids.end(), input_token_ids.begin(), input_token_ids.end());

        // Upload the decoder input embeds.
        const uint8_t* token_embeddings_ptr =
            reinterpret_cast<const uint8_t*>(get_buffer("token_embeddings").get_virtual_addr());
        auto token_embed_size  = cfg_.d_model * 2;
        auto& decoder_init_buf = get_buffer("decoder_init");
        for (uint32_t i = 0; i < input_token_ids.size(); ++i)
        {
            decoder_init_buf.upload_raw(token_embeddings_ptr + decoder_input_ids[i] * token_embed_size,
                                        i * token_embed_size, token_embed_size);
        }

        auto& new_token_buf          = get_buffer("new_token");
        uint32_t* new_token_ptr      = reinterpret_cast<uint32_t*>(new_token_buf.get_virtual_addr());
        const uint32_t stop_token_id = workspace_->stop_token_id;
        // Reads the token the last decoder run wrote and accumulates its log-probability.
        const auto read_token = [&] {
            new_token_buf.invalidate_cache();
            const uint32_t token = new_token_ptr[0];
            if (cfg_.log_probe_enabled)
            {
                auto& logits_buf = get_buffer("decoder_logits");
                logits_buf.invalidate_cache();
                result.logprob_sum += compute_token_logprob(logits_buf, token);
                ++result.logprob_count;
            }
            return token;
        };

        // The init model consumes the first input tokens and single-token steps consume the rest
        // of a prompted input. Only the prediction after the last one is kept. Prompt tokens run in
        // bounded chunks so that a stop request takes effect between them.
        constexpr uint32_t prefix_chunk_tokens = 32;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.decoder_layers; ++layer_idx)
        {
            workspace_->decoder_init_model_map.at(layer_idx).add_to_queue();
        }
        for (uint32_t token_idx = input_token_ids.size();;)
        {
            const uint32_t chunk_end = std::min<uint32_t>(token_idx + prefix_chunk_tokens, decoder_input_ids.size());
            for (; token_idx < chunk_end; ++token_idx) { queue_decoder_step(token_idx, decoder_input_ids[token_idx]); }
            MlaModelWithBuffer::run_queue();
            if (cancelled()) { return result; }
            if (token_idx == decoder_input_ids.size()) { break; }
        }
        uint32_t token    = read_token();
        const double ttft = timer_ttft.stop();
        if (first_window)
        {
            logger_->info("Time to the first token: {:d} in {:.5f}s", token, ttft);
            workspace_->streamer->push(DecodeCallbackType::Ttft, token, ttft);
        }
        else
        {
            logger_->info("Got window token {:d} in {:.5f}s", token, ttft);
            if (token != stop_token_id) { workspace_->streamer->push(DecodeCallbackType::Tps, token, ttft); }
        }

        // Run decoder pre/cache/post models to generate other tokens.
        ChronoTimer timer_tps(true);
        for (uint32_t token_idx = decoder_input_ids.size(); token != stop_token_id; ++token_idx)
        {
            if (token < stop_token_id) { result.tokens.emplace_back(token); }
            if (token_idx >= cfg_.max_target_positions || cancelled()) { return result; }

            queue_decoder_step(token_idx, token);
            MlaModelWithBuffer::run_queue();
            if (cancelled()) { return result; }
            token             = read_token();
            const double ttnt = timer_tps.stop(true);
            logger_->info("Got token {:d} in {:.5f}s", token, ttnt);

            if (token != stop_token_id) { workspace_->streamer->push(DecodeCallbackType::Tps, token, ttnt); }
        }
        result.finished = true;
        return result;
    }


    void WhisperModel::stop_model()
    {
        workspace_->is_running.store(false, std::memory_order_relaxed);
    }


    void WhisperModel::initialize()
    {
        logger_->info("Whisper model initialize starting ...");
        // Find the input token ids. This is a constant because we are only using this model to perform
        // transcription. Default to transcribe to English.
        workspace_->input_token_ids = { workspace_->tokenizer_ptr->token_to_id("<|startoftranscript|>"),
                                        workspace_->tokenizer_ptr->token_to_id("<|en|>"),
                                        workspace_->tokenizer_ptr->token_to_id("<|transcribe|>"),
                                        workspace_->tokenizer_ptr->token_to_id("<|notimestamps|>") };
        workspace_->stop_token_id   = workspace_->tokenizer_ptr->token_to_id("<|endoftext|>");

        std::lock_guard execution_lock(RuntimeContext::get_instance().execution_mutex);
        define_buffers();
        for (auto* buffers : { &resources_->buffers, &workspace_->buffers })
        {
            for (auto& [name, buffer] : *buffers) { buffer.try_allocate(); }
        }

        // Define and load the models in parallel.
        define_models();
        MlaModelWithBuffer::load_all_models(elf_dir_, files_.get());

        if (!resources_->ready)
        {
            // Upload token and position embeddings.
            const auto token_embeddings_tensor =
                load_npy(*files_, fmt::format("devkit/{}_token_embeddings.npy", cfg_.model_name));
            get_buffer("token_embeddings").upload(token_embeddings_tensor.data<void>());

            const auto position_embeddings_tensor =
                load_npy(*files_, fmt::format("devkit/{}_position_embeddings.npy", cfg_.model_name));
            get_buffer("position_embeddings").upload(position_embeddings_tensor.data<void>());

            resources_->ready = true;
        }

        // Populate the future token mask.
        std::vector<Eigen::bfloat16> decoder_future_token_mask(cfg_.max_target_positions,
                                                               std::numeric_limits<Eigen::bfloat16>::lowest());
        auto& future_token_mask_buf = get_buffer("decoder_future_token_mask");
        future_token_mask_buf.clear();
        future_token_mask_buf.upload_raw(decoder_future_token_mask.data(), cfg_.max_target_positions * 2,
                                         decoder_future_token_mask.size() * 2);

        // Clear the KV caches.
        for (uint8_t layer_idx = 0; layer_idx < cfg_.decoder_layers; ++layer_idx)
        {
            get_buffer(fmt::format("decoder_cache_key{}", layer_idx)).clear();
            get_buffer(fmt::format("decoder_cache_val{}", layer_idx)).clear();
        }
        logger_->info("Whisper model initialize completed");
    }


    void WhisperModel::define_buffers()
    {
        // Encoder.
        define_buffer("encoder_ifm", { 2 * cfg_.max_source_positions, cfg_.num_mel_bins });
        define_buffer("encoder_ofm", { cfg_.max_source_positions, cfg_.d_model });

        // Embedding tables.
        define_resource_buffer("token_embeddings", { cfg_.vocab_size, cfg_.d_model });
        define_resource_buffer("position_embeddings", { cfg_.max_target_positions, cfg_.d_model });

        // Cache.
        for (uint32_t i = 0; i < cfg_.decoder_layers; ++i)
        {
            define_buffer(fmt::format("encoder_cache_key{}", i),
                          { cfg_.decoder_attention_heads, cfg_.max_source_positions, cfg_.get_decoder_head_dim() });
            define_buffer(fmt::format("encoder_cache_val{}", i),
                          { cfg_.decoder_attention_heads, cfg_.max_source_positions, cfg_.get_decoder_head_dim() });
            define_buffer(fmt::format("decoder_cache_key{}", i), { cfg_.max_target_positions, cfg_.d_model });
            define_buffer(fmt::format("decoder_cache_val{}", i), { cfg_.max_target_positions, cfg_.d_model });
        }

        // Other buffers.
        define_buffer("decoder_future_token_mask", { 2 * cfg_.max_target_positions });
        define_buffer("decoder_init", { workspace_->input_token_ids.size(), cfg_.d_model });

        // Layer 0 positioned residual, pre input for later layers, and post input/output.
        define_buffer("decoder_n1_buffer1", { 1, cfg_.d_model });
        // Pre output and cache input.
        define_buffer("decoder_n1_buffer2", { cfg_.decoder_attention_heads, 1, cfg_.get_decoder_head_dim() });
        // Cache output and post input.
        define_buffer("decoder_n1_buffer3", { 1, cfg_.d_model });
        // Post output for last layer.
        define_buffer("new_token", { 1 }, "int32");
        define_buffer("language_detect_logits", { 1, cfg_.vocab_size });
        define_buffer("decoder_logits", { 1, cfg_.vocab_size });
    }


    void WhisperModel::define_models()
    {
        constexpr size_t positioned_residual_output_idx = 3;

        std::vector<uint32_t> missing_encoder_layers;
        for (uint8_t layer_idx = 0; layer_idx < cfg_.encoder_layers; ++layer_idx)
        {
            // Deferred providers validate each ELF at serial load time, without
            // fetching all encoder weights merely to check their presence.
            if (!files_->pulls_files()
                && !std::filesystem::is_regular_file(get_elf_path(fmt::format("encoder_layer{}", layer_idx))))
            {
                missing_encoder_layers.emplace_back(layer_idx);
            }
        }
        if (!missing_encoder_layers.empty())
        {
            const auto legacy_encoder_path = get_elf_path("encoder");
            if (missing_encoder_layers.size() == cfg_.encoder_layers
                && std::filesystem::is_regular_file(legacy_encoder_path))
            {
                throw std::runtime_error(
                    fmt::format("Unsupported legacy Whisper model at '{}': found monolithic encoder '{}'. "
                                "This LLiMa version requires {} layered encoder ELF files named "
                                "'{}_encoder_layer<N>_stage1_mla.elf'. Download a layered model or "
                                "recompile this model with the current LLiMa version.",
                                devkit_dir_.parent_path().string(), legacy_encoder_path.filename().string(),
                                cfg_.encoder_layers, cfg_.model_name));
            }
            const auto encoder_layer_elf_count = cfg_.encoder_layers - missing_encoder_layers.size();
            throw std::runtime_error(
                fmt::format("Incomplete layered Whisper encoder at '{}': found {} of {} expected ELF "
                            "files; missing layer indices [{}]. Expected files named "
                            "'{}_encoder_layer<N>_stage1_mla.elf'.",
                            elf_dir_.string(), encoder_layer_elf_count, cfg_.encoder_layers,
                            fmt::join(missing_encoder_layers, ", "), cfg_.model_name));
        }

        logger_->info("Using layered Whisper encoder ({} ELF files)", cfg_.encoder_layers);
        for (uint8_t layer_idx = 0; layer_idx < cfg_.encoder_layers; ++layer_idx)
        {
            auto& ifm = get_buffer(layer_idx == 0 ? "encoder_ifm" : "encoder_ofm");
            workspace_->encoder_layer_model_map.try_emplace(
                layer_idx, get_elf_path(fmt::format("encoder_layer{}", layer_idx)),
                std::vector<MlaBufferSlice> { { &ifm } },
                std::vector<MlaBufferSlice> { { &get_buffer("encoder_ofm") } });
        }

        workspace_->decoder_language_detect_model_ptr = std::make_unique<MlaModelWithBuffer>(
            get_elf_path("decoder_language_detect"), std::vector<MlaBufferSlice> { { &get_buffer("encoder_ofm") } },
            std::vector<MlaBufferSlice> { { &get_buffer("new_token") }, { &get_buffer("language_detect_logits") } });

        // Decoder init model.
        uint32_t num_input_tokens = workspace_->input_token_ids.size();
        for (uint8_t layer_idx = 0; layer_idx < cfg_.decoder_layers; ++layer_idx)
        {
            std::vector<MlaBufferSlice> ifms = { &get_buffer("decoder_init") };
            ifms.emplace_back(&get_buffer("encoder_ofm"));

            std::vector<MlaBufferSlice> ofms;
            if (layer_idx < cfg_.decoder_layers - 1) { ofms.emplace_back(&get_buffer("decoder_init")); }
            else
            {
                ofms.emplace_back(&get_buffer("new_token"));
                if (cfg_.log_probe_enabled) { ofms.emplace_back(&get_buffer("decoder_logits")); }
            }
            ofms.emplace_back(&get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                              std::vector<uint32_t> { 0, 0 }, std::vector<uint32_t> { num_input_tokens, cfg_.d_model });
            ofms.emplace_back(&get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                              std::vector<uint32_t> { 0, 0 }, std::vector<uint32_t> { num_input_tokens, cfg_.d_model });
            ofms.emplace_back(&get_buffer(fmt::format("encoder_cache_key{}", layer_idx)),
                              std::vector<uint32_t> { 0, 0, 0 },
                              std::vector<uint32_t> { cfg_.decoder_attention_heads, cfg_.max_source_positions,
                                                      cfg_.get_decoder_head_dim() });
            ofms.emplace_back(&get_buffer(fmt::format("encoder_cache_val{}", layer_idx)),
                              std::vector<uint32_t> { 0, 0, 0 },
                              std::vector<uint32_t> { cfg_.decoder_attention_heads, cfg_.max_source_positions,
                                                      cfg_.get_decoder_head_dim() });
            workspace_->decoder_init_model_map.try_emplace(
                layer_idx, get_elf_path(fmt::format("decoder_init_layer{}", layer_idx)), ifms, ofms);
        }

        // Decoder pre/cache/post.
        for (uint32_t token_idx = num_input_tokens; token_idx < cfg_.max_target_positions; ++token_idx)
        {
            for (uint8_t layer_idx = 0; layer_idx < cfg_.decoder_layers; ++layer_idx)
            {
                WhisperDecoderModelMapKey model_key { layer_idx, token_idx };
                std::vector<MlaBufferSlice> pre_ifms;
                std::vector<MlaBufferSlice> pre_ofms;
                if (layer_idx == 0)
                {
                    pre_ifms.emplace_back(&get_buffer("token_embeddings"));
                    pre_ifms.emplace_back(&get_buffer("position_embeddings"), std::vector<uint32_t> { token_idx, 0 },
                                          std::vector<uint32_t> { 1, cfg_.d_model });
                }
                else { pre_ifms.emplace_back(&get_buffer("decoder_n1_buffer1")); }
                pre_ofms.emplace_back(&get_buffer("decoder_n1_buffer2"));
                pre_ofms.emplace_back(&get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                                      std::vector<uint32_t> { token_idx, 0 },
                                      std::vector<uint32_t> { 1, cfg_.d_model });
                pre_ofms.emplace_back(&get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                                      std::vector<uint32_t> { token_idx, 0 },
                                      std::vector<uint32_t> { 1, cfg_.d_model });
                if (layer_idx == 0) { pre_ofms.emplace_back(&get_buffer("decoder_n1_buffer1")); }
                workspace_->decoder_pre_model_map.try_emplace(
                    model_key, get_elf_path(fmt::format("decoder_n1_pre_layer{}", layer_idx)), pre_ifms, pre_ofms);

                std::vector<MlaBufferSlice> cache_ofms { &get_buffer("decoder_n1_buffer3") };
                if (cfg_.decoder_use_future_token_mask)
                {
                    std::vector<MlaBufferSlice> cache_ifms {
                        pre_ofms[0],
                        { &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                          { 0, 0 },
                          { cfg_.max_target_positions, cfg_.d_model } },
                        { &get_buffer("decoder_future_token_mask"),
                          { cfg_.max_target_positions - token_idx - 1 },
                          { cfg_.max_target_positions } },
                        { &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                          { 0, 0 },
                          { cfg_.max_target_positions, cfg_.d_model } }
                    };
                    workspace_->decoder_cache_model_map.try_emplace(
                        model_key, get_elf_path(fmt::format("decoder_n1_cache_token{}", cfg_.max_target_positions - 1)),
                        cache_ifms, cache_ofms);
                }
                else
                {
                    std::vector<MlaBufferSlice> cache_ifms {
                        pre_ofms[0],
                        { &get_buffer(fmt::format("decoder_cache_key{}", layer_idx)),
                          { 0, 0 },
                          { token_idx + 1, cfg_.d_model } },
                        { &get_buffer(fmt::format("decoder_cache_val{}", layer_idx)),
                          { 0, 0 },
                          { token_idx + 1, cfg_.d_model } }
                    };
                    workspace_->decoder_cache_model_map.try_emplace(
                        model_key, get_elf_path(fmt::format("decoder_n1_cache_token{}", token_idx)), cache_ifms,
                        cache_ofms);
                }

                std::vector<MlaBufferSlice> post_ifms {
                    layer_idx == 0 ? pre_ofms.at(positioned_residual_output_idx) : pre_ifms[0],
                    cache_ofms[0],
                    { &get_buffer(fmt::format("encoder_cache_key{}", layer_idx)) },
                    { &get_buffer(fmt::format("encoder_cache_val{}", layer_idx)) },
                };
                std::vector<MlaBufferSlice> post_ofms;
                if (layer_idx < cfg_.decoder_layers - 1) { post_ofms.emplace_back(&get_buffer("decoder_n1_buffer1")); }
                else
                {
                    post_ofms.emplace_back(&get_buffer("new_token"));
                    if (cfg_.log_probe_enabled) { post_ofms.emplace_back(&get_buffer("decoder_logits")); }
                }
                workspace_->decoder_post_model_map.try_emplace(
                    model_key, get_elf_path(fmt::format("decoder_n1_post_layer{}", layer_idx)), post_ifms, post_ofms);
            }
        }
    }


    std::filesystem::path WhisperModel::get_elf_path(std::string_view stage) const
    {
        return elf_dir_ / fmt::format("{}_{}_stage1_mla.elf", cfg_.model_name, stage);
    }


    bool WhisperModel::is_auto_language(const std::string& language) const
    {
        return language.empty() || language == "auto";
    }


    void WhisperModel::run_encoder()
    {
        for (auto& [layer_idx, encoder_layer_model] : workspace_->encoder_layer_model_map)
        {
            logger_->debug("Queueing Whisper encoder layer {}", layer_idx);
            encoder_layer_model.add_to_queue();
        }
        MlaModelWithBuffer::run_queue();
    }


    void WhisperModel::validate_prompt(const std::string& prompt) const
    {
        (void) encode_prompt(prompt);
    }


    std::vector<uint32_t> WhisperModel::encode_prompt(const std::string& prompt) const
    {
        constexpr const char* whitespace = " \t\n\v\f\r";
        const auto begin                 = prompt.find_first_not_of(whitespace);
        if (begin == std::string::npos) { return {}; }
        const auto end = prompt.find_last_not_of(whitespace);

        // Match OpenAI Whisper: encode the stripped text after a space and keep the most recent
        // tokens that fit in half of the decoder context together with <|startofprev|>.
        auto prompt_ids = workspace_->tokenizer_ptr->encode(" " + prompt.substr(begin, end - begin + 1), false);
        // Whisper vocabularies place all special and timestamp tokens from <|endoftext|> onward.
        const auto stop_token_id = workspace_->stop_token_id;
        if (std::ranges::any_of(prompt_ids, [stop_token_id](uint32_t id) { return id >= stop_token_id; }))
        {
            throw std::invalid_argument("Whisper prompt must not contain special tokens");
        }
        const size_t max_prompt_tokens = cfg_.max_target_positions / 2 - 1;
        if (prompt_ids.size() > max_prompt_tokens)
        {
            prompt_ids.erase(prompt_ids.begin(), prompt_ids.end() - max_prompt_tokens);
        }
        return prompt_ids;
    }


    void WhisperModel::queue_decoder_step(uint32_t token_idx, uint32_t token_id)
    {
        for (uint8_t layer_idx = 0; layer_idx < cfg_.decoder_layers; ++layer_idx)
        {
            WhisperDecoderModelMapKey model_key { layer_idx, token_idx };

            std::map<uint8_t, MlaBufferSlice> ifm_map;
            if (layer_idx == 0)
            {
                ifm_map.emplace(std::piecewise_construct, std::forward_as_tuple(0),
                                std::forward_as_tuple(&get_buffer("token_embeddings"),
                                                      std::vector<uint32_t> { token_id, 0 },
                                                      std::vector<uint32_t> { 1, cfg_.d_model }));
            }
            workspace_->decoder_pre_model_map.at(model_key).add_to_queue(&ifm_map);
            workspace_->decoder_cache_model_map.at(model_key).add_to_queue();
            workspace_->decoder_post_model_map.at(model_key).add_to_queue();
        }
    }


    WhisperModel::LanguageDetectResult WhisperModel::run_language_detect()
    {
        workspace_->decoder_language_detect_model_ptr->run();
        auto& new_token_buf = get_buffer("new_token");
        new_token_buf.invalidate_cache();
        auto* token_ptr = reinterpret_cast<uint32_t*>(new_token_buf.get_virtual_addr());
        // HF tokenizers name this token <|nocaptions|>; Whisper generation treats it as
        // the no-speech token at the id immediately before <|notimestamps|>.
        auto no_speech_token_id = workspace_->tokenizer_ptr->token_to_id("<|notimestamps|>") - 1;
        auto& logits_buf        = get_buffer("language_detect_logits");
        logits_buf.invalidate_cache();
        return { token_ptr[0], compute_token_prob(logits_buf, no_speech_token_id) };
    }


    float WhisperModel::compute_token_logprob(MlaBuffer& logits_buf, uint32_t token_id)
    {
        if (token_id >= cfg_.vocab_size)
        {
            throw std::runtime_error(fmt::format("Invalid token id for logprob: {}", token_id));
        }

        auto* logits_ptr = reinterpret_cast<Eigen::bfloat16*>(logits_buf.get_virtual_addr());

        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < cfg_.vocab_size; ++i)
        {
            max_logit = std::max(max_logit, static_cast<float>(logits_ptr[i]));
        }

        float exp_sum = 0.0f;
        for (uint32_t i = 0; i < cfg_.vocab_size; ++i)
        {
            exp_sum += expf(static_cast<float>(logits_ptr[i]) - max_logit);
        }
        return static_cast<float>(logits_ptr[token_id]) - (max_logit + logf(exp_sum));
    }


    float WhisperModel::compute_token_prob(MlaBuffer& logits_buf, uint32_t token_id)
    {
        return expf(compute_token_logprob(logits_buf, token_id));
    }


    uint32_t WhisperModel::get_language_token(uint32_t language_idx) const
    {
        if (language_idx >= cfg_.language_token_ids.size())
        {
            throw std::runtime_error(fmt::format("Invalid detected language index: {}", language_idx));
        }
        return cfg_.language_token_ids[language_idx];
    }


    void WhisperModel::set_language_token(uint32_t token_id)
    {
        workspace_->input_token_ids[1] = token_id;
    }


    std::string WhisperModel::get_language_code(uint32_t token_id) const
    {
        auto it = std::find(cfg_.language_token_ids.begin(), cfg_.language_token_ids.end(), token_id);
        if (it == cfg_.language_token_ids.end()) { return "unknown"; }

        auto idx = static_cast<size_t>(std::distance(cfg_.language_token_ids.begin(), it));
        return cfg_.language_codes[idx];
    }


    std::string WhisperModel::update_language(const std::string& language)
    {
        std::string language_code;
        if (auto it = ToLanguageCode.find(language); it != ToLanguageCode.end()) { language_code = it->second; }
        else { language_code = language; }
        if (auto it = std::find(cfg_.language_codes.begin(), cfg_.language_codes.end(), language_code);
            it != cfg_.language_codes.end())
        {
            auto idx = static_cast<size_t>(std::distance(cfg_.language_codes.begin(), it));
            set_language_token(cfg_.language_token_ids[idx]);
            return language_code;
        }
        else { throw std::runtime_error("Invalid language: " + language); }
    }


    std::string WhisperModel::update_task(const std::string& task)
    {
        if (task == "transcribe")
        {
            workspace_->input_token_ids[2] = workspace_->tokenizer_ptr->token_to_id("<|transcribe|>");
            return task;
        }
        if (task == "translate")
        {
            workspace_->input_token_ids[2] = workspace_->tokenizer_ptr->token_to_id("<|translate|>");
            return task;
        }
        throw std::runtime_error("Invalid Whisper task: " + task);
    }


} // namespace simaai::llima
