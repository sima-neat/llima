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

#include "Utils.hpp"
#include "WhisperModel.hpp"
#include "mla/RuntimeContext.hpp"
#include "package/ModelResources.hpp"


namespace simaai::llima
{

    // Per-model preprocessing, decoder buffers, tokenizer, streamer and program bindings.
    // Its mutex allows only one transcription request at a time.
    struct WhisperWorkspace
    {
        WhisperWorkspace(std::shared_ptr<FileProvider> files, const std::filesystem::path& identity) :
            Preprocessor(std::move(files), identity), IsRunning(false) {}
        std::map<std::string, MlaBuffer>      Buffers;
        std::mutex                            Mutex;
        WhisperPreprocessor                   Preprocessor;
        std::unique_ptr<Tokenizer>            TokenizerPtr;
        std::unique_ptr<TextStreamer>         Streamer;
        std::atomic<bool>                     IsRunning;
        std::map<uint8_t, MlaModelWithBuffer> EncoderLayerModelMap;
        std::unique_ptr<MlaModelWithBuffer>   DecoderLanguageDetectModelPtr;
        std::map<uint8_t, MlaModelWithBuffer> DecoderInitModelMap;
        WhisperDecoderModelMap                DecoderPreModelMap;
        WhisperDecoderModelMap                DecoderCacheModelMap;
        WhisperDecoderModelMap                DecoderPostModelMap;
        std::vector<uint32_t>                 InputTokenIds;
        uint32_t                              StopTokenId;
    };

    namespace
    {
        std::mutex& GetFftwPlannerMutex()
        {
            static std::mutex s_Mutex;
            return s_Mutex;
        }
    } // namespace

    // Shared mel filters and window coefficients used by Whisper preprocessors.
    struct WhisperPreprocessResources
    {
        explicit WhisperPreprocessResources(std::unique_ptr<std::istream> config,
                                            std::shared_ptr<FileProvider> provider = nullptr) :
            Files(std::move(provider))
        {
            const auto filters = nlohmann::json::parse(*config).at("mel_filters");
            MelFilters.resize(filters.size(), filters[0].size());
            for (uint32_t i = 0; i < filters.size(); ++i)
            {
                MelFilters.row(i) = Eigen::Map<Eigen::RowVectorXd>(
                    filters[i].get<std::vector<double>>().data(),
                    filters[i].size());
            }
            HanningWindow.resize(WhisperPreprocessor::NFft);
            for (uint32_t i = 0; i < WhisperPreprocessor::NFft; ++i)
            {
                HanningWindow[i] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / WhisperPreprocessor::NFft);
            }
        }
        WhisperPreprocessResources(const std::filesystem::path&,
                                   const std::shared_ptr<FileProvider>& provider) :
            WhisperPreprocessResources(
                provider->OpenStream("devkit/preprocessor_config.json"),
                provider) {}
        std::shared_ptr<FileProvider> Files;
        ArrayXXd                      MelFilters;
        ArrayXd                       HanningWindow;
    };

    WhisperPreprocessor::WhisperPreprocessor(const std::filesystem::path& devkit_dir) :
        WhisperPreprocessor(DiskFileProvider(devkit_dir).OpenStream("preprocessor_config.json")) {}

    WhisperPreprocessor::WhisperPreprocessor(const std::shared_ptr<FileProvider>& files) :
        WhisperPreprocessor(std::make_shared<WhisperPreprocessResources>(
            files->OpenStream("devkit/preprocessor_config.json"),
            files)) {}

    WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<FileProvider> files,
                                             const std::filesystem::path&  identity) :
        WhisperPreprocessor(AcquirePackageResource<WhisperPreprocessResources>(
            identity,
            std::move(files))) {}

    WhisperPreprocessor::WhisperPreprocessor(std::unique_ptr<std::istream> config) :
        WhisperPreprocessor(std::make_shared<WhisperPreprocessResources>(std::move(config))) {}

    WhisperPreprocessor::WhisperPreprocessor(std::shared_ptr<const WhisperPreprocessResources> resources) :
        m_Resources(std::move(resources))
    {
        m_PaddedAudioTensor.resize(NSamples + NFft);

        // FFT.
        m_FftIn = fftw_alloc_real(NFft);
        if (!m_FftIn)
        {
            throw std::bad_alloc();
        }
        m_FftOut = fftw_alloc_complex(NFrames * (NFft / 2 + 1));
        if (!m_FftOut)
        {
            fftw_free(m_FftIn);
            throw std::bad_alloc();
        }
        std::lock_guard planner_lock(GetFftwPlannerMutex());
        m_FftPlan = fftw_plan_dft_r2c_1d(NFft, m_FftIn, m_FftOut, FFTW_PATIENT);
        if (!m_FftPlan)
        {
            fftw_free(m_FftIn);
            fftw_free(m_FftOut);
            throw std::runtime_error("FFTW plan creation failed");
        }
    }


    WhisperPreprocessor::~WhisperPreprocessor()
    {
        std::lock_guard planner_lock(GetFftwPlannerMutex());
        fftw_free(m_FftIn);
        fftw_free(m_FftOut);
        fftw_destroy_plan(m_FftPlan);
    }


    ArrayXXbf WhisperPreprocessor::Preprocess(
        const std::filesystem::path& audio_file_name)
    {
        auto audio_tensor = LoadAudioFfmpeg(audio_file_name);
        auto log_spec     = LogMelSpectrogram(audio_tensor);
        return log_spec;
    }


    ArrayXXbf WhisperPreprocessor::PreprocessPcm(
        std::span<const float> pcm,
        uint32_t               sample_rate)
    {
        if (sample_rate != SampleRate)
        {
            throw std::runtime_error("WhisperPreprocessor::preprocess_pcm requires 16 kHz PCM");
        }
        ArrayXf    audio_tensor = ArrayXf::Zero(NSamples);
        const auto copy_len     = std::min<size_t>(pcm.size(), NSamples);
        std::copy_n(pcm.data(), copy_len, audio_tensor.data());
        return LogMelSpectrogram(audio_tensor);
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

    ArrayXf WhisperPreprocessor::LoadAudioFfmpeg(
        const std::filesystem::path& audio_file_name)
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
        if (stream_idx < 0)
        {
            throw std::runtime_error("LibAv: No audio stream");
        }

        AVCodecParameters* params = fmt_ctx->streams[stream_idx]->codecpar;
        const AVCodec*     codec  = avcodec_find_decoder(params->codec_id);
        if (!codec)
        {
            throw std::runtime_error("LibAv: Decoder not found");
        }

        // 3. Setup Codec
        ScopedPtr<AVCodecContext> codec_ctx(avcodec_alloc_context3(codec));
        if (!codec_ctx)
        {
            throw std::runtime_error("LibAv: Codec alloc failed");
        }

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
        SwrContext*     swr_raw    = nullptr;
        int             ret        = swr_alloc_set_opts2(&swr_raw, &out_layout, AV_SAMPLE_FMT_S16, 16000, &codec_ctx->ch_layout, codec_ctx->sample_fmt, codec_ctx->sample_rate, 0, nullptr);
        if (ret < 0 || !swr_raw || swr_init(swr_raw) < 0)
        {
            throw std::runtime_error("LibAv: Swr setup failed");
        }
        ScopedPtr<SwrContext> swr_ctx(swr_raw);

        // 5. Decoding Loop
        ScopedPtr<AVPacket> packet(av_packet_alloc());
        ScopedPtr<AVFrame>  frame(av_frame_alloc());
        if (!packet || !frame)
        {
            throw std::runtime_error("LibAv: Allocation failed");
        }

        std::vector<int16_t> samples(NSamples, 0);
        size_t               total = 0;
        std::vector<int16_t> pcm_buf;

        auto process_data = [&](const uint8_t** in_data, int in_count) {
            if (total >= NSamples)
            {
                return;
            }
            int delay     = swr_get_delay(swr_ctx.get(), codec_ctx->sample_rate);
            int out_count = av_rescale_rnd(delay + in_count, 16000, codec_ctx->sample_rate, AV_ROUND_UP);

            if (out_count > 0)
            {
                if (pcm_buf.size() < static_cast<size_t>(out_count))
                {
                    pcm_buf.resize(out_count);
                }
                uint8_t* out_ptrs[1] = { reinterpret_cast<uint8_t*>(pcm_buf.data()) };

                int ret = swr_convert(swr_ctx.get(), out_ptrs, out_count, in_data, in_count);
                if (ret > 0)
                {
                    size_t copy_len = std::min(static_cast<size_t>(ret), NSamples - total);
                    std::memcpy(samples.data() + total, pcm_buf.data(), copy_len * sizeof(int16_t));
                    total += copy_len;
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
            if (total >= NSamples)
            {
                break;
            }
        }

        // Flush resampler
        if (total < NSamples)
        {
            process_data(nullptr, 0);
        }

        // 6. Return
        Eigen::Map<ArrayXi16> map(samples.data(), NSamples);
        return map.cast<float>() * (1.0f / 32768.0f);
    }


    ArrayXXbf WhisperPreprocessor::LogMelSpectrogram(ArrayXf& audio_tensor)
    {
        // Reflect pad the signal.
        m_PaddedAudioTensor.segment(NFft / 2, NSamples) = audio_tensor;
        m_PaddedAudioTensor.head(NFft / 2)              = audio_tensor.segment(1, NFft / 2).reverse();
        m_PaddedAudioTensor.tail(NFft / 2)              = (audio_tensor.segment(NSamples - 1 - NFft / 2, NFft / 2).reverse());

        // Compute stft.
        Eigen::Map<Eigen::ArrayXd> fft_in_map(m_FftIn, NFft);
        for (uint32_t i = 0; i < NFrames; ++i)
        {
            fft_in_map = (m_PaddedAudioTensor.segment(i * HopLength, NFft).cast<double>() * m_Resources->HanningWindow);
            fftw_execute_dft_r2c(m_FftPlan, m_FftIn, m_FftOut + i * (NFft / 2 + 1));
        }
        Eigen::Map<ArrayXXcd> stft_result(
            reinterpret_cast<std::complex<double>*>(m_FftOut),
            NFrames,
            NFft / 2 + 1);

        // Post process.
        ArrayXXd tmp = ((stft_result.abs2().matrix() * m_Resources->MelFilters.matrix().transpose())
                            .array()
                            .cwiseMax(1e-10)
                            .log10());
        return ((tmp.cwiseMax(tmp.maxCoeff() - 8.0) + 4.0) / 4.0).cast<Eigen::bfloat16>();
    }


    const std::map<std::string, std::string> WhisperModel::ToLanguageCode = {
        { "english", "en" },
        { "chinese", "zh" },
        { "german", "de" },
        { "spanish", "es" },
        { "russian", "ru" },
        { "korean", "ko" },
        { "french", "fr" },
        { "japanese", "ja" },
        { "portuguese", "pt" },
        { "turkish", "tr" },
        { "polish", "pl" },
        { "catalan", "ca" },
        { "dutch", "nl" },
        { "arabic", "ar" },
        { "swedish", "sv" },
        { "italian", "it" },
        { "indonesian", "id" },
        { "hindi", "hi" },
        { "finnish", "fi" },
        { "vietnamese", "vi" },
        { "hebrew", "he" },
        { "ukrainian", "uk" },
        { "greek", "el" },
        { "malay", "ms" },
        { "czech", "cs" },
        { "romanian", "ro" },
        { "danish", "da" },
        { "hungarian", "hu" },
        { "tamil", "ta" },
        { "norwegian", "no" },
        { "thai", "th" },
        { "urdu", "ur" },
        { "croatian", "hr" },
        { "bulgarian", "bg" },
        { "lithuanian", "lt" },
        { "latin", "la" },
        { "maori", "mi" },
        { "malayalam", "ml" },
        { "welsh", "cy" },
        { "slovak", "sk" },
        { "telugu", "te" },
        { "persian", "fa" },
        { "latvian", "lv" },
        { "bengali", "bn" },
        { "serbian", "sr" },
        { "azerbaijani", "az" },
        { "slovenian", "sl" },
        { "kannada", "kn" },
        { "estonian", "et" },
        { "macedonian", "mk" },
        { "breton", "br" },
        { "basque", "eu" },
        { "icelandic", "is" },
        { "armenian", "hy" },
        { "nepali", "ne" },
        { "mongolian", "mn" },
        { "bosnian", "bs" },
        { "kazakh", "kk" },
        { "albanian", "sq" },
        { "swahili", "sw" },
        { "galician", "gl" },
        { "marathi", "mr" },
        { "punjabi", "pa" },
        { "sinhala", "si" },
        { "khmer", "km" },
        { "shona", "sn" },
        { "yoruba", "yo" },
        { "somali", "so" },
        { "afrikaans", "af" },
        { "occitan", "oc" },
        { "georgian", "ka" },
        { "belarusian", "be" },
        { "tajik", "tg" },
        { "sindhi", "sd" },
        { "gujarati", "gu" },
        { "amharic", "am" },
        { "yiddish", "yi" },
        { "lao", "lo" },
        { "uzbek", "uz" },
        { "faroese", "fo" },
        { "haitian creole", "ht" },
        { "pashto", "ps" },
        { "turkmen", "tk" },
        { "nynorsk", "nn" },
        { "maltese", "mt" },
        { "sanskrit", "sa" },
        { "luxembourgish", "lb" },
        { "myanmar", "my" },
        { "tibetan", "bo" },
        { "tagalog", "tl" },
        { "malagasy", "mg" },
        { "assamese", "as" },
        { "tatar", "tt" },
        { "hawaiian", "haw" },
        { "lingala", "ln" },
        { "hausa", "ha" },
        { "bashkir", "ba" },
        { "javanese", "jw" },
        { "sundanese", "su" },
        { "cantonese", "yue" },
        { "burmese", "my" },
        { "valencian", "ca" },
        { "flemish", "nl" },
        { "haitian", "ht" },
        { "letzeburgesch", "lb" },
        { "pushto", "ps" },
        { "panjabi", "pa" },
        { "moldavian", "ro" },
        { "moldovan", "ro" },
        { "sinhalese", "si" },
        { "castilian", "es" },
        { "mandarin", "zh" }
    };


    WhisperModel::~WhisperModel() = default;

    void WhisperModel::DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype, bool align_last_dim)
    {
        m_Workspace->Buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }
    void WhisperModel::DefineResourceBuffer(const std::string& name, const std::vector<size_t>& shape)
    {
        m_Resources->Buffers.try_emplace(name, name, shape, "bfloat16", true);
    }
    MlaBuffer& WhisperModel::GetBuffer(const std::string& name)
    {
        if (auto it = m_Workspace->Buffers.find(name); it != m_Workspace->Buffers.end())
        {
            return it->second;
        }
        return m_Resources->Buffers.at(name);
    }

    void WhisperModel::SetInfoCallback(InfoCallback callback)
    {
        std::unique_lock lock(m_Workspace->Mutex, std::try_to_lock);
        if (!lock.owns_lock())
        {
            throw std::logic_error("ASR defaults cannot change during a request");
        }
        m_Workspace->Streamer->SetInfoCallback(std::move(callback));
    }

    void WhisperModel::SetTextCallback(TextCallback callback)
    {
        std::unique_lock lock(m_Workspace->Mutex, std::try_to_lock);
        if (!lock.owns_lock())
        {
            throw std::logic_error("ASR defaults cannot change during a request");
        }
        m_Workspace->Streamer->SetTextCallback(std::move(callback));
    }

    void WhisperModel::SetPerformanceSummaryEnabled(bool enabled)
    {
        std::unique_lock lock(m_Workspace->Mutex, std::try_to_lock);
        if (!lock.owns_lock())
        {
            throw std::logic_error("ASR defaults cannot change during a request");
        }
        m_Workspace->Streamer->SetPerformanceSummaryEnabled(enabled);
    }

    void WhisperModel::WaitForStreamerCompletion()
    {
        m_Workspace->Streamer->WaitStreaming();
    }

    WhisperModel::WhisperModel(const std::filesystem::path& model_path) :
        WhisperModel(model_path, nullptr) {}

    WhisperModel::WhisperModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> files) :
        m_Resources(ModelResources<WhisperConfig>::Acquire(model_path, std::move(files))),
        m_Cfg(m_Resources->Cfg),
        m_ElfDir(m_Resources->ElfDir),
        m_DevkitDir(m_Resources->DevkitDir),
        m_Files(m_Resources->Files),
        m_Logger(m_Resources->Logger),
        m_Workspace(std::make_unique<WhisperWorkspace>(m_Files, model_path))
    {
        m_Workspace->TokenizerPtr = Tokenizer::FromHfJson(m_Files->GetPath("devkit/tokenizer.json"));
        m_Files->Release("devkit/tokenizer.json");
        m_Workspace->Streamer = std::make_unique<TextStreamer>(
            m_Workspace->TokenizerPtr.get(),
            [](const std::string&, double) {},
            [](const std::string&, bool, bool) {});
        m_Workspace->Streamer->SetPerformanceSummaryEnabled(false);
        Initialize();

        // Run one dummy query to cache the system prompt and warm up other libraries.
        m_Workspace->Streamer->Disable();
        RunModel(s_SampleAudioFileName.value(), "en");
        m_Workspace->Streamer->Enable();
    }


    // Generated token IDs and transcription metadata before final text decoding.
    struct WhisperDecodeResult
    {
        std::vector<uint32_t> Tokens;
        std::string           Language;
        std::string           Task;
        float                 NoSpeechProb;
        std::optional<float>  AvgLogprob;
    };

    namespace
    {
        // Locks the transcription workspace and starts callbacks for one request.
        // Waits for callbacks before decoding the result and cleans up queued work on failure.
        class WhisperRequest
        {
        public:

            WhisperRequest(WhisperWorkspace& workspace, const TranscriptionOptions& options) :
                m_Workspace(workspace), m_WorkspaceLock(workspace.Mutex),
                m_Stop(options.Stop), m_Exceptions(std::uncaught_exceptions())
            {
                m_Workspace.IsRunning.store(true, std::memory_order_relaxed);
                try
                {
                    m_Workspace.Streamer->Begin(options.Callbacks);
                }
                catch (...)
                {
                    m_Workspace.IsRunning.store(false, std::memory_order_relaxed);
                    throw;
                }
            }
            WhisperModel::TranscriptionResult Complete(WhisperDecodeResult result)
            {
                // The worker and final transcript share the tokenizer's mutable decode buffer.
                m_Workspace.Streamer->Finish();
                auto       text      = result.Tokens.empty() ? std::string {} : m_Workspace.TokenizerPtr->Decode(result.Tokens, true);
                const bool cancelled = m_Stop.stop_requested() || !m_Workspace.IsRunning.load(std::memory_order_relaxed);
                return { std::move(text), std::move(result.Language), std::move(result.Task), result.NoSpeechProb, result.AvgLogprob, cancelled ? FinishReason::Cancelled : FinishReason::Stop };
            }
            ~WhisperRequest()
            {
                if (std::uncaught_exceptions() > m_Exceptions)
                {
                    MlaModelWithBuffer::DiscardQueue();
                    try
                    {
                        m_Workspace.Streamer->Finish();
                    }
                    catch (...)
                    {}
                }
                m_Workspace.IsRunning.store(false, std::memory_order_relaxed);
            }

        private:

            WhisperWorkspace&            m_Workspace;
            std::unique_lock<std::mutex> m_WorkspaceLock;
            std::stop_token              m_Stop;
            int                          m_Exceptions;
        };
    } // namespace

    WhisperModel::TranscriptionResult WhisperModel::RunModel(
        const std::filesystem::path& audio_file,
        const std::string&           language,
        const std::string&           task)
    {
        return Transcribe(audio_file, TranscriptionOptions { language, task });
    }

    WhisperModel::TranscriptionResult WhisperModel::RunModelFromPcm(
        std::span<const float> pcm,
        uint32_t               sample_rate,
        const std::string&     language,
        const std::string&     task)
    {
        return TranscribeFromPcm(pcm, sample_rate, TranscriptionOptions { language, task });
    }

    WhisperModel::TranscriptionResult WhisperModel::Transcribe(
        const std::filesystem::path& audio_file,
        const TranscriptionOptions&  options)
    {
        if (options.Stop.stop_requested())
        {
            return { {}, options.Language, options.Task, 0.0f, std::nullopt, FinishReason::Cancelled };
        }
        WhisperRequest request(*m_Workspace, options);
        if (options.Stop.stop_requested())
        {
            return request.Complete({ {}, options.Language, options.Task, 0.0f, std::nullopt });
        }
        m_Logger->info("Audio file: {}", audio_file);
        auto mel = m_Workspace->Preprocessor.Preprocess(audio_file);
        return request.Complete(TranscribeMel(mel, options.Language, options.Task, options.Stop));
    }

    WhisperModel::TranscriptionResult WhisperModel::TranscribeFromPcm(
        std::span<const float>      pcm,
        uint32_t                    sample_rate,
        const TranscriptionOptions& options)
    {
        if (options.Stop.stop_requested())
        {
            return { {}, options.Language, options.Task, 0.0f, std::nullopt, FinishReason::Cancelled };
        }
        WhisperRequest request(*m_Workspace, options);
        if (options.Stop.stop_requested())
        {
            return request.Complete({ {}, options.Language, options.Task, 0.0f, std::nullopt });
        }
        auto mel = m_Workspace->Preprocessor.PreprocessPcm(pcm, sample_rate);
        return request.Complete(TranscribeMel(mel, options.Language, options.Task, options.Stop));
    }


    WhisperDecodeResult WhisperModel::TranscribeMel(
        const ArrayXXbf&   mel,
        const std::string& language,
        const std::string& task,
        std::stop_token    stop)
    {
        const auto cancelled = [&] {
            return stop.stop_requested() || !m_Workspace->IsRunning.load(std::memory_order_relaxed);
        };
        // Keep CPU preprocessing and callback completion outside the MLA transaction.
        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        if (cancelled())
        {
            return { {}, language, task, 0.0f, std::nullopt };
        }

        ChronoTimer timer_ttft(true);
        m_Logger->info("Language: {}", language);

        // Upload audio_tensor and run the encoder model.
        GetBuffer("encoder_ifm").Upload(mel.data());
        RunEncoder();
        if (cancelled())
        {
            return { {}, language, task, 0.0f, std::nullopt };
        }

        auto language_detect_result = RunLanguageDetect();
        if (cancelled())
        {
            return { {}, language, task, 0.0f, std::nullopt };
        }

        // Update language token id.
        std::string resolved_language;
        if (IsAutoLanguage(language))
        {
            auto detected_language_index = language_detect_result.LanguageIndex;
            auto detected_language_token = GetLanguageToken(detected_language_index);
            SetLanguageToken(detected_language_token);
            resolved_language = GetLanguageCode(detected_language_token);
            m_Logger->info(
                "Detected language: {} token={} index={}",
                resolved_language,
                detected_language_token,
                detected_language_index);
        }
        else
        {
            resolved_language = UpdateLanguage(language);
        }
        auto resolved_task = UpdateTask(task);

        // Upload the decoder input embeds.
        const uint8_t* token_embeddings_ptr = reinterpret_cast<const uint8_t*>(
            GetBuffer("token_embeddings").GetVirtualAddr());
        auto  token_embed_size = m_Cfg.d_model * 2;
        auto& decoder_init_buf = GetBuffer("decoder_init");
        for (uint32_t i = 0; i < m_Workspace->InputTokenIds.size(); ++i)
        {
            decoder_init_buf.UploadRaw(
                token_embeddings_ptr + m_Workspace->InputTokenIds[i] * token_embed_size,
                i * token_embed_size,
                token_embed_size);
        }

        auto&                 new_token_buf = GetBuffer("new_token");
        uint32_t*             new_token_ptr = reinterpret_cast<uint32_t*>(new_token_buf.GetVirtualAddr());
        std::vector<uint32_t> new_tokens;
        float                 logprob_sum   = 0.0f;
        uint32_t              logprob_count = 0;

        // Run decoder init model to generate the first token.
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.decoder_layers; ++layer_idx)
        {
            m_Workspace->DecoderInitModelMap.at(layer_idx).AddToQueue();
        }
        MlaModelWithBuffer::RunQueue();
        if (cancelled())
        {
            return { {}, std::move(resolved_language), std::move(resolved_task), language_detect_result.NoSpeechProb, std::nullopt };
        }
        new_token_buf.InvalidateCache();
        new_tokens.emplace_back(new_token_ptr[0]);
        if (m_Cfg.log_probe_enabled)
        {
            auto& logits_buf = GetBuffer("decoder_logits");
            logits_buf.InvalidateCache();
            logprob_sum += ComputeTokenLogprob(logits_buf, new_tokens.back());
            ++logprob_count;
        }
        const double ttft = timer_ttft.Stop();
        m_Logger->info("Time to the first token: {:d} in {:.5f}s", new_tokens.back(), ttft);
        m_Workspace->Streamer->Push(DecodeCallbackType::Ttft, new_tokens.back(), ttft);
        // Run decoder pre/cache/post models to generate other tokens.
        ChronoTimer timer_tps(true);
        for (uint32_t token_idx = m_Workspace->InputTokenIds.size();
             new_tokens.back() != m_Workspace->StopTokenId && token_idx < m_Cfg.max_target_positions;
             ++token_idx)
        {
            if (cancelled())
            {
                break;
            }

            for (uint8_t layer_idx = 0; layer_idx < m_Cfg.decoder_layers; ++layer_idx)
            {
                WhisperDecoderModelMapKey model_key { layer_idx, token_idx };

                std::map<uint8_t, MlaBufferSlice> ifm_map;
                if (layer_idx == 0)
                {
                    ifm_map.emplace(
                        std::piecewise_construct,
                        std::forward_as_tuple(0),
                        std::forward_as_tuple(
                            &GetBuffer("token_embeddings"),
                            std::vector<uint32_t> { new_tokens.back(), 0 },
                            std::vector<uint32_t> { 1, m_Cfg.d_model }));
                }
                m_Workspace->DecoderPreModelMap.at(model_key).AddToQueue(&ifm_map);
                m_Workspace->DecoderCacheModelMap.at(model_key).AddToQueue();
                m_Workspace->DecoderPostModelMap.at(model_key).AddToQueue();
            }

            MlaModelWithBuffer::RunQueue();
            if (cancelled())
            {
                break;
            }
            new_token_buf.InvalidateCache();
            new_tokens.emplace_back(new_token_ptr[0]);
            if (m_Cfg.log_probe_enabled)
            {
                auto& logits_buf = GetBuffer("decoder_logits");
                logits_buf.InvalidateCache();
                logprob_sum +=
                    ComputeTokenLogprob(logits_buf, new_tokens.back());
                ++logprob_count;
            }
            const double ttnt = timer_tps.Stop(true);
            m_Logger->info("Got token {:d} in {:.5f}s", new_tokens.back(), ttnt);

            if (new_tokens.back() == m_Workspace->StopTokenId)
            {
                break;
            }

            m_Workspace->Streamer->Push(DecodeCallbackType::Tps, new_tokens.back(), ttnt);
        }
        std::optional<float> avg_logprob = std::nullopt;
        if (m_Cfg.log_probe_enabled)
        {
            avg_logprob = logprob_count > 0 ? logprob_sum / logprob_count : 0.0f;
        }
        return {
            std::move(new_tokens),
            std::move(resolved_language),
            std::move(resolved_task),
            language_detect_result.NoSpeechProb,
            avg_logprob
        };
    }


    void WhisperModel::StopModel()
    {
        m_Workspace->IsRunning.store(false, std::memory_order_relaxed);
    }


    void WhisperModel::Initialize()
    {
        m_Logger->info("Whisper model initialize starting ...");
        // Find the input token ids. This is a constant because we are only using this model to perform
        // transcription. Default to transcribe to English.
        m_Workspace->InputTokenIds = {
            m_Workspace->TokenizerPtr->TokenToId("<|startoftranscript|>"),
            m_Workspace->TokenizerPtr->TokenToId("<|en|>"),
            m_Workspace->TokenizerPtr->TokenToId("<|transcribe|>"),
            m_Workspace->TokenizerPtr->TokenToId("<|notimestamps|>")
        };
        m_Workspace->StopTokenId = m_Workspace->TokenizerPtr->TokenToId("<|endoftext|>");

        std::lock_guard execution_lock(RuntimeContext::GetInstance().ExecutionMutex);
        DefineBuffers();
        for (auto* buffers : { &m_Resources->Buffers, &m_Workspace->Buffers })
        {
            for (auto& [name, buffer] : *buffers)
            {
                buffer.TryAllocate();
            }
        }

        // Define and load the models in parallel.
        DefineModels();
        MlaModelWithBuffer::LoadAllModels(m_ElfDir, m_Files.get());

        if (!m_Resources->Ready)
        {
            // Upload token and position embeddings.
            auto token_embeddings_file_name = ("devkit/" + fmt::format("{}_token_embeddings.npy", m_Cfg.model_name));
            auto token_embeddings_tensor    = cnpy::npy_load(m_Files->GetPath(token_embeddings_file_name));
            m_Files->Release(token_embeddings_file_name);
            GetBuffer("token_embeddings").Upload(token_embeddings_tensor.data<void>());

            auto position_embeddings_file_name = ("devkit/" + fmt::format("{}_position_embeddings.npy", m_Cfg.model_name));
            auto position_embeddings_tensor    = cnpy::npy_load(m_Files->GetPath(position_embeddings_file_name));
            m_Files->Release(position_embeddings_file_name);
            GetBuffer("position_embeddings").Upload(position_embeddings_tensor.data<void>());

            m_Resources->Ready = true;
        }

        // Populate the future token mask.
        std::vector<Eigen::bfloat16> decoder_future_token_mask(
            m_Cfg.max_target_positions,
            std::numeric_limits<Eigen::bfloat16>::lowest());
        auto& future_token_mask_buf = GetBuffer("decoder_future_token_mask");
        future_token_mask_buf.Clear();
        future_token_mask_buf.UploadRaw(
            decoder_future_token_mask.data(),
            m_Cfg.max_target_positions * 2,
            decoder_future_token_mask.size() * 2);

        // Clear the KV caches.
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.decoder_layers; ++layer_idx)
        {
            GetBuffer(fmt::format("decoder_cache_key{}", layer_idx)).Clear();
            GetBuffer(fmt::format("decoder_cache_val{}", layer_idx)).Clear();
        }
        m_Logger->info("Whisper model initialize completed");
    }


    void WhisperModel::DefineBuffers()
    {
        // Encoder.
        DefineBuffer("encoder_ifm", { 2 * m_Cfg.max_source_positions, m_Cfg.num_mel_bins });
        DefineBuffer("encoder_ofm", { m_Cfg.max_source_positions, m_Cfg.d_model });

        // Embedding tables.
        DefineResourceBuffer("token_embeddings", { m_Cfg.vocab_size, m_Cfg.d_model });
        DefineResourceBuffer("position_embeddings", { m_Cfg.max_target_positions, m_Cfg.d_model });

        // Cache.
        for (uint32_t i = 0; i < m_Cfg.decoder_layers; ++i)
        {
            DefineBuffer(
                fmt::format("encoder_cache_key{}", i),
                { m_Cfg.decoder_attention_heads, m_Cfg.max_source_positions, m_Cfg.GetDecoderHeadDim() });
            DefineBuffer(
                fmt::format("encoder_cache_val{}", i),
                { m_Cfg.decoder_attention_heads, m_Cfg.max_source_positions, m_Cfg.GetDecoderHeadDim() });
            DefineBuffer(
                fmt::format("decoder_cache_key{}", i),
                { m_Cfg.max_target_positions, m_Cfg.d_model });
            DefineBuffer(
                fmt::format("decoder_cache_val{}", i),
                { m_Cfg.max_target_positions, m_Cfg.d_model });
        }

        // Other buffers.
        DefineBuffer("decoder_future_token_mask", { 2 * m_Cfg.max_target_positions });
        DefineBuffer("decoder_init", { m_Workspace->InputTokenIds.size(), m_Cfg.d_model });

        // Layer 0 positioned residual, pre input for later layers, and post input/output.
        DefineBuffer("decoder_n1_buffer1", { 1, m_Cfg.d_model });
        // Pre output and cache input.
        DefineBuffer(
            "decoder_n1_buffer2",
            { m_Cfg.decoder_attention_heads, 1, m_Cfg.GetDecoderHeadDim() });
        // Cache output and post input.
        DefineBuffer("decoder_n1_buffer3", { 1, m_Cfg.d_model });
        // Post output for last layer.
        DefineBuffer("new_token", { 1 }, "int32");
        DefineBuffer("language_detect_logits", { 1, m_Cfg.vocab_size });
        DefineBuffer("decoder_logits", { 1, m_Cfg.vocab_size });
    }


    void WhisperModel::DefineModel(
        const std::string&                                               model_type,
        std::variant<std::monostate, uint8_t, WhisperDecoderModelMapKey> key,
        const std::filesystem::path&                                     model_path,
        const std::vector<MlaBufferSlice>&                               ifms,
        const std::vector<MlaBufferSlice>&                               ofms)
    {
        if (model_type == "encoder_layer")
        {
            m_Workspace->EncoderLayerModelMap.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(std::get<uint8_t>(key)),
                std::forward_as_tuple(model_path, ifms, ofms));
        }
        else if (model_type == "decoder_language_detect")
        {
            m_Workspace->DecoderLanguageDetectModelPtr = std::make_unique<MlaModelWithBuffer>(
                model_path,
                ifms,
                ofms);
        }
        else if (model_type == "decoder_init")
        {
            m_Workspace->DecoderInitModelMap.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(std::get<uint8_t>(key)),
                std::forward_as_tuple(model_path, ifms, ofms));
        }
        else if (model_type == "decoder_pre")
        {
            m_Workspace->DecoderPreModelMap.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
                std::forward_as_tuple(model_path, ifms, ofms));
        }
        else if (model_type == "decoder_cache")
        {
            m_Workspace->DecoderCacheModelMap.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
                std::forward_as_tuple(model_path, ifms, ofms));
        }
        else if (model_type == "decoder_post")
        {
            m_Workspace->DecoderPostModelMap.emplace(
                std::piecewise_construct,
                std::forward_as_tuple(std::get<WhisperDecoderModelMapKey>(key)),
                std::forward_as_tuple(model_path, ifms, ofms));
        }
        else
        {
            throw std::runtime_error(fmt::format("Invalid model type: {}", model_type));
        }
    }


    void WhisperModel::DefineModels()
    {
        constexpr size_t positioned_residual_output_idx = 3;

        std::vector<uint32_t> missing_encoder_layers;
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.encoder_layers; ++layer_idx)
        {
            // Deferred providers validate each ELF at serial load time, without
            // fetching all encoder weights merely to check their presence.
            if (!m_Files->PullsFiles() && !std::filesystem::is_regular_file(GetElfPathEncoderLayer(layer_idx)))
            {
                missing_encoder_layers.emplace_back(layer_idx);
            }
        }
        if (!missing_encoder_layers.empty())
        {
            const auto legacy_encoder_path = m_ElfDir / fmt::format("{}_encoder_stage1_mla.elf", m_Cfg.model_name);
            if (missing_encoder_layers.size() == m_Cfg.encoder_layers
                && std::filesystem::is_regular_file(legacy_encoder_path))
            {
                throw std::runtime_error(fmt::format(
                    "Unsupported legacy Whisper model at '{}': found monolithic encoder '{}'. "
                    "This LLiMa version requires {} layered encoder ELF files named "
                    "'{}_encoder_layer<N>_stage1_mla.elf'. Download a layered model or "
                    "recompile this model with the current LLiMa version.",
                    m_DevkitDir.parent_path().string(),
                    legacy_encoder_path.filename().string(),
                    m_Cfg.encoder_layers,
                    m_Cfg.model_name));
            }
            const auto encoder_layer_elf_count =
                m_Cfg.encoder_layers - missing_encoder_layers.size();
            throw std::runtime_error(fmt::format(
                "Incomplete layered Whisper encoder at '{}': found {} of {} expected ELF "
                "files; missing layer indices [{}]. Expected files named "
                "'{}_encoder_layer<N>_stage1_mla.elf'.",
                m_ElfDir.string(),
                encoder_layer_elf_count,
                m_Cfg.encoder_layers,
                fmt::join(missing_encoder_layers, ", "),
                m_Cfg.model_name));
        }

        m_Logger->info("Using layered Whisper encoder ({} ELF files)", m_Cfg.encoder_layers);
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.encoder_layers; ++layer_idx)
        {
            auto& ifm = GetBuffer(layer_idx == 0 ? "encoder_ifm" : "encoder_ofm");
            DefineModel(
                "encoder_layer",
                layer_idx,
                GetElfPathEncoderLayer(layer_idx),
                std::vector<MlaBufferSlice> { { &ifm } },
                std::vector<MlaBufferSlice> { { &GetBuffer("encoder_ofm") } });
        }

        DefineModel(
            "decoder_language_detect",
            {},
            GetElfPathDecoderLanguageDetect(),
            std::vector<MlaBufferSlice> { { &GetBuffer("encoder_ofm") } },
            std::vector<MlaBufferSlice> {
                { &GetBuffer("new_token") },
                { &GetBuffer("language_detect_logits") } });

        // Decoder init model.
        uint32_t num_input_tokens = m_Workspace->InputTokenIds.size();
        for (uint8_t layer_idx = 0; layer_idx < m_Cfg.decoder_layers; ++layer_idx)
        {
            std::vector<MlaBufferSlice> ifms = { &GetBuffer("decoder_init") };
            ifms.emplace_back(&GetBuffer("encoder_ofm"));

            std::vector<MlaBufferSlice> ofms;
            if (layer_idx < m_Cfg.decoder_layers - 1)
            {
                ofms.emplace_back(&GetBuffer("decoder_init"));
            }
            else
            {
                ofms.emplace_back(&GetBuffer("new_token"));
                if (m_Cfg.log_probe_enabled)
                {
                    ofms.emplace_back(&GetBuffer("decoder_logits"));
                }
            }
            ofms.emplace_back(
                &GetBuffer(fmt::format("decoder_cache_key{}", layer_idx)),
                std::vector<uint32_t> { 0, 0 },
                std::vector<uint32_t> { num_input_tokens, m_Cfg.d_model });
            ofms.emplace_back(
                &GetBuffer(fmt::format("decoder_cache_val{}", layer_idx)),
                std::vector<uint32_t> { 0, 0 },
                std::vector<uint32_t> { num_input_tokens, m_Cfg.d_model });
            ofms.emplace_back(
                &GetBuffer(fmt::format("encoder_cache_key{}", layer_idx)),
                std::vector<uint32_t> { 0, 0, 0 },
                std::vector<uint32_t> {
                    m_Cfg.decoder_attention_heads,
                    m_Cfg.max_source_positions,
                    m_Cfg.GetDecoderHeadDim() });
            ofms.emplace_back(
                &GetBuffer(fmt::format("encoder_cache_val{}", layer_idx)),
                std::vector<uint32_t> { 0, 0, 0 },
                std::vector<uint32_t> {
                    m_Cfg.decoder_attention_heads,
                    m_Cfg.max_source_positions,
                    m_Cfg.GetDecoderHeadDim() });
            DefineModel("decoder_init", layer_idx, GetElfPathDecoderInit(layer_idx), ifms, ofms);
        }

        // Decoder pre/cache/post.
        for (uint32_t token_idx = num_input_tokens;
             token_idx < m_Cfg.max_target_positions;
             ++token_idx)
        {
            for (uint8_t layer_idx = 0; layer_idx < m_Cfg.decoder_layers; ++layer_idx)
            {
                WhisperDecoderModelMapKey   model_key { layer_idx, token_idx };
                std::vector<MlaBufferSlice> pre_ifms;
                std::vector<MlaBufferSlice> pre_ofms;
                if (layer_idx == 0)
                {
                    pre_ifms.emplace_back(&GetBuffer("token_embeddings"));
                    pre_ifms.emplace_back(
                        &GetBuffer("position_embeddings"),
                        std::vector<uint32_t> { token_idx, 0 },
                        std::vector<uint32_t> { 1, m_Cfg.d_model });
                }
                else
                {
                    pre_ifms.emplace_back(&GetBuffer("decoder_n1_buffer1"));
                }
                pre_ofms.emplace_back(&GetBuffer("decoder_n1_buffer2"));
                pre_ofms.emplace_back(
                    &GetBuffer(fmt::format("decoder_cache_key{}", layer_idx)),
                    std::vector<uint32_t> { token_idx, 0 },
                    std::vector<uint32_t> { 1, m_Cfg.d_model });
                pre_ofms.emplace_back(
                    &GetBuffer(fmt::format("decoder_cache_val{}", layer_idx)),
                    std::vector<uint32_t> { token_idx, 0 },
                    std::vector<uint32_t> { 1, m_Cfg.d_model });
                if (layer_idx == 0)
                {
                    pre_ofms.emplace_back(&GetBuffer("decoder_n1_buffer1"));
                }
                DefineModel(
                    "decoder_pre",
                    model_key,
                    GetElfPathDecoderPre(layer_idx),
                    pre_ifms,
                    pre_ofms);

                std::vector<MlaBufferSlice> cache_ofms { &GetBuffer("decoder_n1_buffer3") };
                if (m_Cfg.decoder_use_future_token_mask)
                {
                    std::vector<MlaBufferSlice> cache_ifms {
                        pre_ofms[0],
                        { &GetBuffer(fmt::format("decoder_cache_key{}", layer_idx)),
                          { 0, 0 },
                          { m_Cfg.max_target_positions, m_Cfg.d_model } },
                        { &GetBuffer("decoder_future_token_mask"),
                          { m_Cfg.max_target_positions - token_idx - 1 },
                          { m_Cfg.max_target_positions } },
                        { &GetBuffer(fmt::format("decoder_cache_val{}", layer_idx)),
                          { 0, 0 },
                          { m_Cfg.max_target_positions, m_Cfg.d_model } }
                    };
                    DefineModel(
                        "decoder_cache",
                        model_key,
                        GetElfPathDecoderCache(m_Cfg.max_target_positions - 1),
                        cache_ifms,
                        cache_ofms);
                }
                else
                {
                    std::vector<MlaBufferSlice> cache_ifms {
                        pre_ofms[0],
                        { &GetBuffer(fmt::format("decoder_cache_key{}", layer_idx)),
                          { 0, 0 },
                          { token_idx + 1, m_Cfg.d_model } },
                        { &GetBuffer(fmt::format("decoder_cache_val{}", layer_idx)),
                          { 0, 0 },
                          { token_idx + 1, m_Cfg.d_model } }
                    };
                    DefineModel(
                        "decoder_cache",
                        model_key,
                        GetElfPathDecoderCache(token_idx),
                        cache_ifms,
                        cache_ofms);
                }

                std::vector<MlaBufferSlice> post_ifms {
                    layer_idx == 0 ? pre_ofms.at(positioned_residual_output_idx) : pre_ifms[0],
                    cache_ofms[0],
                    { &GetBuffer(fmt::format("encoder_cache_key{}", layer_idx)) },
                    { &GetBuffer(fmt::format("encoder_cache_val{}", layer_idx)) },
                };
                std::vector<MlaBufferSlice> post_ofms;
                if (layer_idx < m_Cfg.decoder_layers - 1)
                {
                    post_ofms.emplace_back(&GetBuffer("decoder_n1_buffer1"));
                }
                else
                {
                    post_ofms.emplace_back(&GetBuffer("new_token"));
                    if (m_Cfg.log_probe_enabled)
                    {
                        post_ofms.emplace_back(&GetBuffer("decoder_logits"));
                    }
                }
                DefineModel(
                    "decoder_post",
                    model_key,
                    GetElfPathDecoderPost(layer_idx),
                    post_ifms,
                    post_ofms);
            }
        }
    }


    std::filesystem::path WhisperModel::GetElfPathEncoderLayer(uint8_t layer_idx) const
    {
        return m_ElfDir / fmt::format("{}_encoder_layer{}_stage1_mla.elf", m_Cfg.model_name, layer_idx);
    }


    std::filesystem::path WhisperModel::GetElfPathDecoderInit(uint8_t layer_idx) const
    {
        auto elf_file_name = fmt::format(
            "{}_decoder_init_layer{}_stage1_mla.elf",
            m_Cfg.model_name,
            layer_idx);
        return m_ElfDir / elf_file_name;
    }


    std::filesystem::path WhisperModel::GetElfPathDecoderPre(uint8_t layer_idx) const
    {
        auto elf_file_name = fmt::format(
            "{}_decoder_n1_pre_layer{}_stage1_mla.elf",
            m_Cfg.model_name,
            layer_idx);
        return m_ElfDir / elf_file_name;
    }


    std::filesystem::path WhisperModel::GetElfPathDecoderCache(uint16_t token_idx) const
    {
        auto elf_file_name = fmt::format(
            "{}_decoder_n1_cache_token{}_stage1_mla.elf",
            m_Cfg.model_name,
            token_idx);
        return m_ElfDir / elf_file_name;
    }


    std::filesystem::path WhisperModel::GetElfPathDecoderPost(uint8_t layer_idx) const
    {
        auto elf_file_name = fmt::format(
            "{}_decoder_n1_post_layer{}_stage1_mla.elf",
            m_Cfg.model_name,
            layer_idx);
        return m_ElfDir / elf_file_name;
    }


    std::filesystem::path WhisperModel::GetElfPathDecoderLanguageDetect() const
    {
        return m_ElfDir / fmt::format("{}_decoder_language_detect_stage1_mla.elf", m_Cfg.model_name);
    }


    bool WhisperModel::IsAutoLanguage(const std::string& language) const
    {
        return language.empty() || language == "auto";
    }


    void WhisperModel::RunEncoder()
    {
        for (auto& [layer_idx, encoder_layer_model] : m_Workspace->EncoderLayerModelMap)
        {
            m_Logger->debug("Queueing Whisper encoder layer {}", layer_idx);
            encoder_layer_model.AddToQueue();
        }
        MlaModelWithBuffer::RunQueue();
    }


    WhisperModel::LanguageDetectResult WhisperModel::RunLanguageDetect()
    {
        m_Workspace->DecoderLanguageDetectModelPtr->Run();
        auto& new_token_buf = GetBuffer("new_token");
        new_token_buf.InvalidateCache();
        auto* token_ptr = reinterpret_cast<uint32_t*>(new_token_buf.GetVirtualAddr());
        // HF tokenizers name this token <|nocaptions|>; Whisper generation treats it as
        // the no-speech token at the id immediately before <|notimestamps|>.
        auto  no_speech_token_id = m_Workspace->TokenizerPtr->TokenToId("<|notimestamps|>") - 1;
        auto& logits_buf         = GetBuffer("language_detect_logits");
        logits_buf.InvalidateCache();
        return {
            token_ptr[0],
            ComputeTokenProb(logits_buf, no_speech_token_id)
        };
    }


    float WhisperModel::ComputeTokenLogprob(MlaBuffer& logits_buf, uint32_t token_id)
    {
        if (token_id >= m_Cfg.vocab_size)
        {
            throw std::runtime_error(fmt::format("Invalid token id for logprob: {}", token_id));
        }

        auto* logits_ptr = reinterpret_cast<Eigen::bfloat16*>(logits_buf.GetVirtualAddr());

        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < m_Cfg.vocab_size; ++i)
        {
            max_logit = std::max(max_logit, static_cast<float>(logits_ptr[i]));
        }

        float exp_sum = 0.0f;
        for (uint32_t i = 0; i < m_Cfg.vocab_size; ++i)
        {
            exp_sum += expf(static_cast<float>(logits_ptr[i]) - max_logit);
        }
        return static_cast<float>(logits_ptr[token_id]) - (max_logit + logf(exp_sum));
    }


    float WhisperModel::ComputeTokenProb(MlaBuffer& logits_buf, uint32_t token_id)
    {
        return expf(ComputeTokenLogprob(logits_buf, token_id));
    }


    uint32_t WhisperModel::GetLanguageToken(uint32_t language_idx) const
    {
        if (language_idx >= m_Cfg.language_token_ids.size())
        {
            throw std::runtime_error(
                fmt::format("Invalid detected language index: {}", language_idx));
        }
        return m_Cfg.language_token_ids[language_idx];
    }


    void WhisperModel::SetLanguageToken(uint32_t token_id)
    {
        m_Workspace->InputTokenIds[1] = token_id;
    }


    std::string WhisperModel::GetLanguageCode(uint32_t token_id) const
    {
        auto it = std::find(
            m_Cfg.language_token_ids.begin(),
            m_Cfg.language_token_ids.end(),
            token_id);
        if (it == m_Cfg.language_token_ids.end())
        {
            return "unknown";
        }

        auto idx = static_cast<size_t>(std::distance(m_Cfg.language_token_ids.begin(), it));
        return m_Cfg.language_codes[idx];
    }


    std::string WhisperModel::UpdateLanguage(const std::string& language)
    {
        std::string language_code;
        if (auto it = ToLanguageCode.find(language); it != ToLanguageCode.end())
        {
            language_code = it->second;
        }
        else
        {
            language_code = language;
        }
        if (auto it = std::find(m_Cfg.language_codes.begin(), m_Cfg.language_codes.end(), language_code);
            it != m_Cfg.language_codes.end())
        {
            auto idx = static_cast<size_t>(std::distance(m_Cfg.language_codes.begin(), it));
            SetLanguageToken(m_Cfg.language_token_ids[idx]);
            return language_code;
        }
        else
        {
            throw std::runtime_error("Invalid language: " + language);
        }
    }


    std::string WhisperModel::UpdateTask(const std::string& task)
    {
        if (task == "transcribe")
        {
            m_Workspace->InputTokenIds[2] = m_Workspace->TokenizerPtr->TokenToId("<|transcribe|>");
            return task;
        }
        if (task == "translate")
        {
            m_Workspace->InputTokenIds[2] = m_Workspace->TokenizerPtr->TokenToId("<|translate|>");
            return task;
        }
        throw std::runtime_error("Invalid Whisper task: " + task);
    }


} // namespace simaai::llima
