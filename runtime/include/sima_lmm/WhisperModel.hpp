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
#include <string_view>
#include <tuple>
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
    struct WhisperWindowResult;

    // Converts audio files or PCM samples into Whisper log-mel inputs.
    // Shares filter/window data and owns its FFT plan and working buffers.
    class WhisperPreprocessor
    {
    public:

        explicit WhisperPreprocessor(const std::filesystem::path& devkit_dir);
        explicit WhisperPreprocessor(const std::shared_ptr<FileProvider>& files);
        ~WhisperPreprocessor();

        ArrayXXbf preprocess(const std::filesystem::path& audio_file_name);
        // Decodes the whole file as 16 kHz mono PCM.
        ArrayXf load_audio(const std::filesystem::path& audio_file_name);
        ArrayXXbf preprocess_pcm(std::span<const float> pcm, uint32_t sample_rate);

        static constexpr uint32_t SampleRate  = 16000;
        static constexpr uint32_t NFft        = 400;
        static constexpr uint32_t HopLength   = 160;
        static constexpr uint32_t ChunkLength = 30;
        static constexpr uint32_t NSamples    = ChunkLength * SampleRate;
        static constexpr uint32_t NFrames     = NSamples / HopLength;
        // Longer audio is rejected with std::invalid_argument to bound memory and model time.
        static constexpr uint32_t MaxAudioSeconds = 2 * 60 * 60;
        static constexpr size_t MaxAudioSamples   = size_t { MaxAudioSeconds } * SampleRate;

    private:

        friend struct WhisperWorkspace;
        WhisperPreprocessor(std::shared_ptr<FileProvider> files, const std::filesystem::path& identity);
        explicit WhisperPreprocessor(std::unique_ptr<std::istream> config);
        explicit WhisperPreprocessor(std::shared_ptr<const WhisperPreprocessResources> resources);
        ArrayXf load_audio_ffmpeg(const std::filesystem::path& audio_file_name);
        ArrayXXbf log_mel_spectrogram(ArrayXf& audio_tensor);

        std::shared_ptr<const WhisperPreprocessResources> resources_;
        ArrayXf padded_audio_tensor_;
        double* fft_in_;
        fftw_complex* fft_out_;
        fftw_plan fft_plan_;
    };


    // Key to access the whisper decoder model map: (layer_idx, token_idx).
    using WhisperDecoderModelMapKey = std::tuple<uint8_t, uint16_t>;
    using WhisperDecoderModelMap    = std::map<WhisperDecoderModelMapKey, MlaModelWithBuffer>;

    template <class T_Config>
    struct ModelResources;

    // Language, task, callbacks, cancellation and context for one transcription request.
    struct TranscriptionOptions
    {
        std::string language = "en";
        std::string task     = "transcribe";
        StreamCallbacks callbacks;
        std::stop_token stop; // Cooperative cancellation of this transcription.
        std::string prompt;   // Preceding-context text, as OpenAI's `prompt`; empty disables it.
        // Audio longer than 30 s runs as consecutive windows. When set, each window also gets the
        // text of the preceding windows as context, as in OpenAI Whisper.
        bool condition_on_previous_text = true;
    };

    // Runs audio encoding and autoregressive transcription or translation.
    // Shares package assets and owns its working state. Runs one request at a time.
    class WhisperModel
    {
    public:

        // Decoded transcript with the selected language, task and speech-confidence values.
        struct TranscriptionResult
        {
            std::string text;
            std::string language;
            std::string task;
            float no_speech_prob;
            std::optional<float> avg_logprob;
            FinishReason finish = FinishReason::Stop;
        };

        explicit WhisperModel(const std::filesystem::path& model_path);
        WhisperModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> files);
        virtual ~WhisperModel();

        TranscriptionResult run_model(const std::filesystem::path& audio_file_name,
                                      const std::string& language,
                                      const std::string& task = "transcribe");
        TranscriptionResult run_model_from_pcm(std::span<const float> pcm,
                                               uint32_t sample_rate,
                                               const std::string& language,
                                               const std::string& task = "transcribe");
        TranscriptionResult transcribe(const std::filesystem::path& audio_file, const TranscriptionOptions& options);
        TranscriptionResult
        transcribe_from_pcm(std::span<const float> pcm, uint32_t sample_rate, const TranscriptionOptions& options);
        // Throws std::invalid_argument when the prompt cannot be used as decoder context.
        void validate_prompt(const std::string& prompt) const;
        void set_info_callback(InfoCallback callback);
        void set_text_callback(TextCallback callback);
        void set_performance_summary_enabled(bool enabled);
        void wait_for_streamer_completion();
        void stop_model();

    private:

        std::shared_ptr<ModelResources<WhisperConfig>> resources_;
        const WhisperConfig& cfg_;
        const std::filesystem::path& elf_dir_;
        const std::filesystem::path& devkit_dir_;
        const std::shared_ptr<FileProvider>& files_;
        std::shared_ptr<spdlog::logger> logger_;
        std::unique_ptr<WhisperWorkspace> workspace_;
        void define_buffer(const std::string& name,
                           const std::vector<size_t>& shape,
                           const std::string& dtype = "bfloat16",
                           bool align_last_dim      = true);
        void define_resource_buffer(const std::string& name, const std::vector<size_t>& shape);
        MlaBuffer& get_buffer(const std::string& name);

        void initialize();
        template <class T_LoadPcm>
        TranscriptionResult
        transcribe_with(const TranscriptionOptions& options, uint32_t sample_rate, const T_LoadPcm& load_pcm);
        WhisperDecodeResult transcribe_pcm(std::span<const float> pcm,
                                           uint32_t sample_rate,
                                           const TranscriptionOptions& options,
                                           const std::vector<uint32_t>& prompt_ids);
        WhisperWindowResult transcribe_window(const ArrayXXbf& mel,
                                              const std::string& language,
                                              const std::string& task,
                                              const std::vector<uint32_t>& context_ids,
                                              bool first_window,
                                              std::stop_token stop);

        void define_buffers();
        void define_models();

        // ELF of one compiled stage: <elf dir>/<model name>_<stage>_stage1_mla.elf.
        [[nodiscard]] std::filesystem::path get_elf_path(std::string_view stage) const;
        void run_encoder();
        [[nodiscard]] std::vector<uint32_t> encode_prompt(const std::string& prompt) const;
        void queue_decoder_step(uint32_t token_idx, uint32_t token_id);
        [[nodiscard]] bool is_auto_language(const std::string& language) const;
        // Language candidate index and no-speech probability from the detection graph.
        struct LanguageDetectResult
        {
            uint32_t language_index;
            float no_speech_prob;
        };
        LanguageDetectResult run_language_detect();
        float compute_token_logprob(MlaBuffer& logits_buf, uint32_t token_id);
        float compute_token_prob(MlaBuffer& logits_buf, uint32_t token_id);
        [[nodiscard]] uint32_t get_language_token(uint32_t language_idx) const;
        void set_language_token(uint32_t token_id);
        [[nodiscard]] std::string get_language_code(uint32_t token_id) const;
        std::string update_language(const std::string& language);
        std::string update_task(const std::string& task);


        static const std::map<std::string, std::string> ToLanguageCode;
    };


} // namespace simaai::llima
