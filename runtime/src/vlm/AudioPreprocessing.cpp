#include <algorithm>
#include <cmath>
#include <complex>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "RuntimeUtils.hpp"
#include "vlm/AudioPreprocessing.hpp"

namespace simaai::llima
{
    Gemma4AudioPreprocessor::Gemma4AudioPreprocessor(const AudioModelConfig& config, FileProvider& files) :
        cfg_(config), fft_plan_(nullptr)
    {
        const auto data = nlohmann::json::parse(*files.open_stream("devkit/audio_preprocessor_config.json"));
        if (data.value("feature_extractor_type", "Gemma4AudioFeatureExtractor") != "Gemma4AudioFeatureExtractor")
        {
            throw std::invalid_argument("Expected a Gemma4AudioFeatureExtractor frontend");
        }
        // Defaults keep the earlier coefficient-only frontend files readable.
        sampling_rate_    = data.value("sampling_rate", 16000U);
        num_mel_bins_     = data.value("num_mel_bins", 128U);
        frame_length_     = data.value("frame_length", 320U);
        hop_length_       = data.value("hop_length", 160U);
        fft_length_       = data.value("fft_length", 512U);
        const auto window = data.at("window").get<std::vector<float>>();
        if (sampling_rate_ != 16000 || !num_mel_bins_ || !frame_length_ || window.size() != frame_length_
            || fft_length_ < frame_length_ || !hop_length_ || !cfg_.max_tokens || !cfg_.attention_chunk_size)
        {
            throw std::invalid_argument("Invalid Gemma audio frontend dimensions");
        }
        fft_input_.resize(fft_length_);
        fft_output_.resize(fft_length_ / 2 + 1);
        window_             = Eigen::Map<const ArrayXf>(window.data(), window.size());
        const auto& filters = data.at("mel_filters");
        if (filters.size() != fft_output_.size()) { throw std::invalid_argument("Invalid audio mel filters"); }
        mel_filters_.resize(filters.size(), num_mel_bins_);
        for (size_t row = 0; row < filters.size(); ++row)
        {
            const auto values = filters[row].get<std::vector<double>>();
            if (values.size() != num_mel_bins_) { throw std::invalid_argument("Invalid audio mel filter width"); }
            mel_filters_.row(row) = Eigen::Map<const ArrayXd>(values.data(), values.size());
        }
        auto read_bins = [&](const char* key, double fallback) {
            const auto values = data.at(key).is_null() ? std::vector<double>(num_mel_bins_, fallback) :
                                                         data.at(key).get<std::vector<double>>();
            if (values.size() != num_mel_bins_) { throw std::invalid_argument("Invalid audio feature normalization"); }
            return ArrayXd(Eigen::Map<const ArrayXd>(values.data(), values.size()));
        };
        mean_      = read_bins("per_bin_mean", 0.0);
        stddev_    = read_bins("per_bin_stddev", 1.0);
        mel_floor_ = data.at("mel_floor").get<double>();
        if ((stddev_ <= 0).any() || mel_floor_ <= 0) { throw std::invalid_argument("Invalid audio feature scale"); }
        std::lock_guard planner_lock(get_fftw_planner_mutex());
        fft_plan_ = fftw_plan_dft_r2c_1d(fft_length_, fft_input_.data(),
                                         reinterpret_cast<fftw_complex*>(fft_output_.data()), FFTW_ESTIMATE);
        if (!fft_plan_) { throw std::runtime_error("Could not create Gemma audio FFT plan"); }
    }

    Gemma4AudioPreprocessor::~Gemma4AudioPreprocessor()
    {
        std::lock_guard planner_lock(get_fftw_planner_mutex());
        fftw_destroy_plan(fft_plan_);
    }

    AudioInput Gemma4AudioPreprocessor::preprocess(const ArrayXf& samples)
    {
        if (samples.size() == 0 || !samples.isFinite().all())
        {
            throw std::invalid_argument("Audio is empty or nonfinite");
        }
        if (samples.size() > max_samples()) { throw std::invalid_argument("Audio exceeds the compiled token budget"); }
        AudioInput result { {}, {}, 0 };
        result.features.resize(static_cast<size_t>(cfg_.num_frames()) * num_mel_bins_, Eigen::bfloat16 { 0.0f });
        result.mask.resize(cfg_.num_frames(), Eigen::bfloat16 { 0.0f });
        const int64_t left = frame_length_ / 2;
        ArrayXd magnitude(fft_output_.size());
        for (uint32_t frame = 0; frame < cfg_.num_frames(); ++frame)
        {
            const int64_t start = static_cast<int64_t>(frame) * hop_length_ - left;
            // The source mask checks the extra analysis-window sample as well.
            if (start + frame_length_ >= samples.size()) { break; }
            std::fill(fft_input_.begin(), fft_input_.end(), 0.0);
            for (uint32_t i = 0; i < frame_length_; ++i)
            {
                if (start + i >= 0) { fft_input_[i] = samples[start + i] * window_[i]; }
            }
            fftw_execute(fft_plan_);
            for (size_t i = 0; i < fft_output_.size(); ++i) { magnitude[i] = std::abs(fft_output_[i]); }
            ArrayXd mel = (magnitude.matrix() * mel_filters_.matrix()).array();
            mel         = ((mel + mel_floor_).log() - mean_) / stddev_;
            for (uint32_t i = 0; i < num_mel_bins_; ++i)
            {
                result.features[static_cast<size_t>(frame) * num_mel_bins_ + i] = Eigen::bfloat16(mel[i]);
            }
            result.mask[frame] = Eigen::bfloat16 { 1.0f };
            result.num_tokens += frame % 4 == 0;
        }
        if (!result.num_tokens) { throw std::invalid_argument("Audio is too short to produce a valid audio token"); }
        return result;
    }

} // namespace simaai::llima
