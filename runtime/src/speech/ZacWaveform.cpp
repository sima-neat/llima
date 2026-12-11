#include "speech/ZacWaveform.hpp"
#include "ZonosTiming.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fftw3.h>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace simaai::llima
{
    namespace
    {
        using Signal = std::vector<float>;
        std::mutex s_fftw_planner_mutex;
        struct SpectralTables
        {
            // The spectral head returns raw BF16 log magnitudes and phases. Evaluate each
            // possible input with the same FP32 operations as the scalar reconstruction.
            std::array<float, 65536> amplitude, cosine, sine;
            SpectralTables()
            {
                for (uint32_t bits = 0; bits < amplitude.size(); ++bits)
                {
                    const float value = std::bit_cast<float>(bits << 16);
                    amplitude[bits]   = std::exp(std::min(value, std::log(100.f)));
                    cosine[bits]      = std::cos(value);
                    sine[bits]        = std::sin(value);
                }
            }
        };

        class Istft
        {
            int size_, hop_, skip_;
            Signal window_, signal_, power_;
            std::vector<double> spectrum_, frame_;
            fftw_plan plan_;

        public:

            Istft(int size, int hop) :
                size_(size), hop_(hop), skip_(size / 2), window_(size), signal_(size), power_(size),
                spectrum_(size + 2), frame_(size)
            {
                if (size % 2 || hop <= 0 || size / 2 < hop) { throw std::invalid_argument("Invalid iSTFT size"); }
                for (int i = 0; i < size; ++i) { window_[i] = 0.5 * (1 - std::cos(2 * std::numbers::pi * i / size)); }
                std::lock_guard lock(s_fftw_planner_mutex);
                plan_ = fftw_plan_dft_c2r_1d(size, reinterpret_cast<fftw_complex*>(spectrum_.data()), frame_.data(),
                                             FFTW_ESTIMATE);
                if (!plan_) { throw std::runtime_error("Cannot allocate ZAC FFT plan"); }
            }
            ~Istft()
            {
                std::lock_guard lock(s_fftw_planner_mutex);
                fftw_destroy_plan(plan_);
            }
            Istft(const Istft&) = delete;
            Signal push(std::span<const uint16_t> data)
            {
                ZonosTiming::Span fft("waveform.istft");
                if (data.size() % (size_ + 2)) { throw std::invalid_argument("Invalid spectral projection"); }
                static const SpectralTables Tables;
                Signal finalized;
                int bins = size_ / 2 + 1;
                while (!data.empty())
                {
                    for (int k = 0; k < bins; ++k)
                    {
                        const float amp      = Tables.amplitude[data[k]];
                        const uint16_t phase = data[bins + k];
                        spectrum_[2 * k]     = amp * Tables.cosine[phase];
                        spectrum_[2 * k + 1] = amp * Tables.sine[phase];
                    }
                    fftw_execute(plan_);
                    for (int i = 0; i < size_; ++i)
                    {
                        signal_[i] += static_cast<float>(frame_[i] / size_) * window_[i];
                        power_[i] += window_[i] * window_[i];
                    }
                    for (int i = std::min(hop_, skip_); i < hop_; ++i) { finalized.push_back(signal_[i] / power_[i]); }
                    skip_ = std::max(0, skip_ - hop_);
                    for (auto* v : { &signal_, &power_ })
                    {
                        std::move(v->begin() + hop_, v->end(), v->begin());
                        std::fill(v->end() - hop_, v->end(), 0);
                    }
                    data = data.subspan(size_ + 2);
                }
                return finalized;
            }
            Signal finish() const
            {
                Signal y;
                for (int i = skip_; i < size_ / 2; ++i) { y.push_back(signal_[i] / power_[i]); }
                return y;
            }
        };
    } // namespace

    struct ZacWaveform::Impl
    {
        Istft first, second;
        std::array<Signal, 2> pending;
        Signal buffer, mixer, kernel;
        std::vector<std::pair<size_t, size_t>> phase_taps;
        int stride, phases, width, taps;
        size_t input_count = 0, output_count = 0;
        bool done = false;
        Impl(int a, int b, int hop, std::span<const float> mix, int s, int p, int w, std::span<const float> k) :
            first(a, hop), second(b, hop), buffer(w), mixer(mix.begin(), mix.end()), kernel(k.begin(), k.end()),
            stride(s), phases(p), width(w), taps(mix.size() / 2)
        {
            if (s <= 0 || p <= 0 || w < 0 || mix.size() != size_t(2 * taps) || taps % 2 != 1
                || k.size() != size_t(p) * (s + 2 * w))
            {
                throw std::invalid_argument("Invalid ZAC filters");
            }
            // Polyphase sinc kernels have long zero prefixes and suffixes.
            const size_t window = stride + 2 * width;
            for (int phase = 0; phase < phases; ++phase)
            {
                auto row     = k.subspan(phase * window, window);
                size_t begin = 0, end = window;
                while (begin < end && row[begin] == 0) { ++begin; }
                while (end > begin && row[end - 1] == 0) { --end; }
                phase_taps.emplace_back(begin, end);
            }
            for (auto& v : pending) { v.resize(taps / 2); }
        }
        // Vectorize across output samples so each sample keeps its original accumulation order.
        template <size_t T_SampleCount>
        void mix_samples(size_t first, float* output) const
        {
            std::array<float, T_SampleCount> mixed {};
            for (int j = 0; j < 2; ++j)
            {
                std::array<float, T_SampleCount> branch {};
                for (int k = 0; k < taps; ++k)
                {
                    const float* samples = pending[j].data() + first + k;
                    const float weight   = mixer[j * taps + k];
                    for (size_t i = 0; i < T_SampleCount; ++i) { branch[i] += samples[i] * weight; }
                }
                for (size_t i = 0; i < T_SampleCount; ++i) { mixed[i] += branch[i]; }
            }
            std::copy(mixed.begin(), mixed.end(), output);
        }
        Signal mix(Signal a, Signal b, bool final)
        {
            size_t n;
            {
                ZonosTiming::Span mix_time("waveform.mix");
                pending[0].insert(pending[0].end(), a.begin(), a.end());
                pending[1].insert(pending[1].end(), b.begin(), b.end());
                if (final)
                {
                    for (auto& v : pending) { v.resize(v.size() + taps / 2); }
                }
                n                         = std::min(pending[0].size(), pending[1].size());
                n                         = n >= size_t(taps) ? n - taps + 1 : 0;
                const size_t first_output = buffer.size();
                buffer.resize(first_output + n);
                size_t t = 0;
                for (; t + 8 <= n; t += 8) { mix_samples<8>(t, buffer.data() + first_output + t); }
                for (; t < n; ++t) { mix_samples<1>(t, buffer.data() + first_output + t); }
                for (auto& v : pending) { v.erase(v.begin(), v.begin() + n); }
            }
            ZonosTiming::Span resample_time("waveform.resample");
            input_count += n;
            size_t remaining = (input_count * phases + stride - 1) / stride - output_count;
            size_t window    = stride + 2 * width;
            if (final && remaining)
            {
                size_t blocks = (remaining + phases - 1) / phases;
                buffer.resize(std::max(buffer.size(), (blocks - 1) * stride + window));
            }
            Signal output;
            size_t start = 0;
            for (; start + window <= buffer.size(); start += stride)
            {
                const auto samples = std::span(buffer).subspan(start, window);
                // A zero coefficient still propagates NaN or infinity from the input.
                const bool finite =
                    std::all_of(samples.begin(), samples.end(), [](float v) { return std::isfinite(v); });
                for (int p = 0; p < phases; ++p)
                {
                    const auto row    = std::span(kernel).subspan(p * window, window);
                    auto [begin, end] = phase_taps[p];
                    if (!finite)
                    {
                        begin = 0;
                        end   = window;
                    }
                    float y = 0;
                    for (size_t j = begin; j < end; ++j) { y += samples[j] * row[j]; }
                    // A trailing zero product can change the sign of a zero result.
                    if (y == 0 && std::signbit(y))
                    {
                        for (size_t j = end; j < window; ++j) { y += samples[j] * row[j]; }
                    }
                    output.push_back(y);
                }
            }
            buffer.erase(buffer.begin(), buffer.begin() + start);
            if (final && output.size() > remaining) { output.resize(remaining); }
            output_count += output.size();
            return output;
        }
    };

    ZacWaveform::ZacWaveform(int a,
                             int b,
                             int h,
                             std::span<const float> m,
                             int s,
                             int p,
                             int w,
                             std::span<const float> k) : impl_(std::make_unique<Impl>(a, b, h, m, s, p, w, k))
    {}
    ZacWaveform::~ZacWaveform() = default;
    std::vector<float> ZacWaveform::push(std::span<const uint16_t> a, std::span<const uint16_t> b)
    {
        if (impl_->done) { throw std::logic_error("Codec stream already flushed"); }
        return impl_->mix(impl_->first.push(a), impl_->second.push(b), false);
    }
    std::vector<float> ZacWaveform::flush()
    {
        if (impl_->done) { return {}; }
        impl_->done = true;
        return impl_->mix(impl_->first.finish(), impl_->second.finish(), true);
    }
} // namespace simaai::llima
