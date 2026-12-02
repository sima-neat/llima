#pragma once

#include <cstdint>
#include <filesystem>
#include <istream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <fftw3.h>
#include <spdlog/logger.h>


#include "EigenTypes.hpp"
#include "FileProvider.hpp"
#include "MlaBuffer.hpp"
#include "MlaModel.hpp"
#include "TextStreamer.hpp"
#include "Tokenizer.hpp"
#include "WhisperConfig.hpp"


namespace simaai::llima
{


    struct WhisperPreprocessResources;
    struct WhisperWorkspace;
    struct WhisperDecodeResult;

    // Converts audio files or PCM samples into Whisper log-mel inputs.
    // Shares filter/window data and owns its FFT plan and working buffers.
    class WhisperPreprocessor
    {
    public:

        explicit WhisperPreprocessor(const std::filesystem::path& devkit_dir);
        explicit WhisperPreprocessor(const std::shared_ptr<FileProvider>& files);
        ~WhisperPreprocessor();

        ArrayXXbf Preprocess(const std::filesystem::path& audio_file_name);
        ArrayXXbf PreprocessPcm(std::span<const float> pcm, uint32_t sample_rate);

        static constexpr uint32_t SampleRate  = 16000;
        static constexpr uint32_t NFft        = 400;
        static constexpr uint32_t HopLength   = 160;
        static constexpr uint32_t ChunkLength = 30;
        static constexpr uint32_t NSamples    = ChunkLength * SampleRate;
        static constexpr uint32_t NFrames     = NSamples / HopLength;

    private:

        friend struct WhisperWorkspace;
        WhisperPreprocessor(std::shared_ptr<FileProvider> files, const std::filesystem::path& identity);
        explicit WhisperPreprocessor(std::unique_ptr<std::istream> config);
        explicit WhisperPreprocessor(std::shared_ptr<const WhisperPreprocessResources> resources);
        ArrayXf   LoadAudioFfmpeg(const std::filesystem::path& audio_file_name);
        ArrayXXbf LogMelSpectrogram(ArrayXf& audio_tensor);

        std::shared_ptr<const WhisperPreprocessResources> m_Resources;
        ArrayXf                                           m_PaddedAudioTensor;
        double*                                           m_FftIn;
        fftw_complex*                                     m_FftOut;
        fftw_plan                                         m_FftPlan;
    };


    // Key to access the whisper decoder model map: (layer_idx, token_idx).
    using WhisperDecoderModelMapKey = std::tuple<uint8_t, uint16_t>;
    using WhisperDecoderModelMap    = std::map<WhisperDecoderModelMapKey, MlaModelWithBuffer>;

    template <class T_Config>
    struct ModelResources;

    // Language, task, callbacks and cancellation for one transcription request.
    struct TranscriptionOptions
    {
        std::string     Language = "en";
        std::string     Task     = "transcribe";
        StreamCallbacks Callbacks;
        std::stop_token Stop; // Cooperative cancellation of this transcription.
    };

    // Runs audio encoding and autoregressive transcription or translation.
    // Shares package assets and owns its working state. Runs one request at a time.
    class WhisperModel
    {
    public:

        // Decoded transcript with the selected language, task and speech-confidence values.
        struct TranscriptionResult
        {
            std::string          Text;
            std::string          Language;
            std::string          Task;
            float                NoSpeechProb;
            std::optional<float> AvgLogprob;
            FinishReason         Finish = FinishReason::Stop;
        };

        explicit WhisperModel(const std::filesystem::path& model_path);
        WhisperModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> files);
        virtual ~WhisperModel();

        TranscriptionResult RunModel(
            const std::filesystem::path& audio_file_name,
            const std::string&           language,
            const std::string&           task = "transcribe");
        TranscriptionResult RunModelFromPcm(
            std::span<const float> pcm,
            uint32_t               sample_rate,
            const std::string&     language,
            const std::string&     task = "transcribe");
        TranscriptionResult Transcribe(const std::filesystem::path& audio_file,
                                       const TranscriptionOptions&  options);
        TranscriptionResult TranscribeFromPcm(std::span<const float> pcm, uint32_t sample_rate, const TranscriptionOptions& options);
        void                SetInfoCallback(InfoCallback callback);
        void                SetTextCallback(TextCallback callback);
        void                SetPerformanceSummaryEnabled(bool enabled);
        void                WaitForStreamerCompletion();
        void                StopModel();

    private:

        std::shared_ptr<ModelResources<WhisperConfig>> m_Resources;
        const WhisperConfig&                           m_Cfg;
        const std::filesystem::path&                   m_ElfDir;
        const std::filesystem::path&                   m_DevkitDir;
        const std::shared_ptr<FileProvider>&           m_Files;
        std::shared_ptr<spdlog::logger>                m_Logger;
        std::unique_ptr<WhisperWorkspace>              m_Workspace;
        void                                           DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16", bool align_last_dim = true);
        void                                           DefineResourceBuffer(const std::string& name, const std::vector<size_t>& shape);
        MlaBuffer&                                     GetBuffer(const std::string& name);

        void                Initialize();
        WhisperDecodeResult TranscribeMel(
            const ArrayXXbf&   mel,
            const std::string& language,
            const std::string& task,
            std::stop_token    stop);

        void DefineBuffers();
        void DefineModel(
            const std::string&                                               model_type,
            std::variant<std::monostate, uint8_t, WhisperDecoderModelMapKey> key,
            const std::filesystem::path&                                     model_path,
            const std::vector<MlaBufferSlice>&                               ifms,
            const std::vector<MlaBufferSlice>&                               ofms);
        void DefineModels();

        [[nodiscard]] std::filesystem::path GetElfPathEncoderLayer(uint8_t layer_idx) const;
        [[nodiscard]] std::filesystem::path GetElfPathDecoderInit(uint8_t layer_idx) const;
        [[nodiscard]] std::filesystem::path GetElfPathDecoderPre(uint8_t layer_idx) const;
        [[nodiscard]] std::filesystem::path GetElfPathDecoderCache(uint16_t token_idx) const;
        [[nodiscard]] std::filesystem::path GetElfPathDecoderPost(uint8_t layer_idx) const;
        [[nodiscard]] std::filesystem::path GetElfPathDecoderLanguageDetect() const;
        void                                RunEncoder();
        [[nodiscard]] bool                  IsAutoLanguage(const std::string& language) const;
        // Language candidate index and no-speech probability from the detection graph.
        struct LanguageDetectResult
        {
            uint32_t LanguageIndex;
            float    NoSpeechProb;
        };
        LanguageDetectResult      RunLanguageDetect();
        float                     ComputeTokenLogprob(MlaBuffer& logits_buf, uint32_t token_id);
        float                     ComputeTokenProb(MlaBuffer& logits_buf, uint32_t token_id);
        [[nodiscard]] uint32_t    GetLanguageToken(uint32_t language_idx) const;
        void                      SetLanguageToken(uint32_t token_id);
        [[nodiscard]] std::string GetLanguageCode(uint32_t token_id) const;
        std::string               UpdateLanguage(const std::string& language);
        std::string               UpdateTask(const std::string& task);


        static const std::map<std::string, std::string> ToLanguageCode;
    };


} // namespace simaai::llima
