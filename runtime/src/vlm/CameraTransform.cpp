#include "vlm/CameraTransform.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <opencv2/core.hpp>
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#endif

// The tables are defined by double operations that are each rounded on their own, and the area sums by
// separately rounded FP32 operations. CMake builds this file with -ffp-contract=off as the build's statement;
// this guard keeps the bytes right if the file is ever built another way (or optimized at link time).
#if defined(__clang__)
    #pragma clang fp contract(off)
#elif defined(__GNUC__)
    #pragma GCC optimize("fp-contract=off")
#endif

namespace simaai::llima
{

    namespace
    {
        cv::Mat resize_shortest_edge(const cv::Mat& image, int edge)
        {
            const auto size = shortest_edge_size(image.size(), edge);
            if (size == image.size()) { return image; }
            return resize_area(image, size);
        }

        double cubic(double x)
        {
            constexpr double a = -0.5;
            x                  = std::abs(x);
            if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
            if (x < 2.0) { return (((x - 5.0) * x + 8.0) * x - 4.0) * a; }
            return 0.0;
        }
    } // namespace


    BicubicPass bicubic_pass(int in, int out, ImageProcessor::BicubicRounding rounding)
    {
        // The steps and their order are the specification in CameraTransform.hpp.
        const double scale      = static_cast<double>(in) / out;
        const double stretch    = std::max(scale, 1.0);
        const double support    = 2.0 * stretch;
        const double reciprocal = 1.0 / stretch;
        BicubicPass pass;
        pass.taps = std::min(in, static_cast<int>(std::ceil(support)) * 2 + 1);
        std::vector<double> weights(static_cast<size_t>(out) * pass.taps, 0.0);
        double largest = 0.0;
        for (int i = 0; i < out; ++i)
        {
            const double center = (i + 0.5) * scale;
            const int first     = std::max(static_cast<int>(center - support + 0.5), 0);
            const int end       = std::min(static_cast<int>(center + support + 0.5), in);
            double* w           = weights.data() + static_cast<size_t>(i) * pass.taps;
            double total        = 0.0;
            for (int x = first; x < end; ++x)
            {
                w[x - first] = cubic((x - center + 0.5) * reciprocal);
                total += w[x - first];
            }
            for (int x = first; x < end && total != 0.0; ++x)
            {
                w[x - first] /= total;
                largest = std::max(largest, w[x - first]);
            }
            pass.first.push_back(first);
        }
        if (rounding == ImageProcessor::BicubicRounding::Pillow) { pass.precision = 22; }
        else
        {
            while (pass.precision < 22 && static_cast<int>(0.5 + largest * (1 << (pass.precision + 1))) < (1 << 15))
            {
                ++pass.precision;
            }
        }
        pass.weights.resize(weights.size());
        const double unit = 1 << pass.precision;
        for (size_t i = 0; i < weights.size(); ++i)
        {
            pass.weights[i] = static_cast<int32_t>(weights[i] * unit + (weights[i] < 0.0 ? -0.5 : 0.5));
        }
        return pass;
    }


    namespace
    {
        uint8_t clamp_shifted(int32_t sum, int precision)
        {
            return static_cast<uint8_t>(std::clamp(sum >> precision, 0, 255));
        }

        // One output pixel of the column pass (the specification's loop).
        void column_pixel(const uint8_t* src, uint8_t* dst, const BicubicPass& pass, int cols, int x, int32_t half)
        {
            const uint8_t* in = src + 3 * pass.first[x];
            const int32_t* w  = pass.weights.data() + static_cast<size_t>(x) * pass.taps;
            const int taps    = std::min(pass.taps, cols - pass.first[x]);
            int32_t r = half, g = half, b = half;
            for (int j = 0; j < taps; ++j)
            {
                r += in[3 * j] * w[j];
                g += in[3 * j + 1] * w[j];
                b += in[3 * j + 2] * w[j];
            }
            dst[3 * x]     = clamp_shifted(r, pass.precision);
            dst[3 * x + 1] = clamp_shifted(g, pass.precision);
            dst[3 * x + 2] = clamp_shifted(b, pass.precision);
        }

        // Rows [begin, end) of the column pass.
        void resample_columns(const cv::Mat& image, cv::Mat& out, const BicubicPlan& plan, int begin, int end)
        {
            const auto& pass   = plan.columns;
            const int32_t half = 1 << (pass.precision - 1);
            const int width    = out.cols;
#if defined(__ARM_NEON)
            const int padded = plan.column_taps_padded;
            if (padded > 0)
            {
                // Eight taps per step: vld3 splits eight RGB pixels into channels; int16 weights, int32 sums.
                for (int y = begin; y < end; ++y)
                {
                    const uint8_t* src = image.ptr<uint8_t>(y);
                    uint8_t* dst       = out.ptr<uint8_t>(y);
                    for (int x = 0; x < width; ++x)
                    {
                        if (pass.first[x] + padded > image.cols)
                        {
                            column_pixel(src, dst, pass, image.cols, x, half);
                            continue;
                        }
                        const uint8_t* in = src + 3 * pass.first[x];
                        const int16_t* w  = plan.column_weights.data() + static_cast<size_t>(x) * padded;
                        int32x4_t r = vdupq_n_s32(0), g = vdupq_n_s32(0), b = vdupq_n_s32(0);
                        for (int j = 0; j < padded; j += 8)
                        {
                            const uint8x8x3_t pixels = vld3_u8(in + 3 * j);
                            const int16x8_t weights  = vld1q_s16(w + j);
                            const auto widen         = [](uint8x8_t v) {
                                return vreinterpretq_s16_u16(vmovl_u8(v));
                            };
                            const int16x8_t pr = widen(pixels.val[0]), pg = widen(pixels.val[1]),
                                            pb = widen(pixels.val[2]);
                            r = vmlal_high_s16(vmlal_s16(r, vget_low_s16(pr), vget_low_s16(weights)), pr, weights);
                            g = vmlal_high_s16(vmlal_s16(g, vget_low_s16(pg), vget_low_s16(weights)), pg, weights);
                            b = vmlal_high_s16(vmlal_s16(b, vget_low_s16(pb), vget_low_s16(weights)), pb, weights);
                        }
                        dst[3 * x]     = clamp_shifted(half + vaddvq_s32(r), pass.precision);
                        dst[3 * x + 1] = clamp_shifted(half + vaddvq_s32(g), pass.precision);
                        dst[3 * x + 2] = clamp_shifted(half + vaddvq_s32(b), pass.precision);
                    }
                }
                return;
            }
#endif
            for (int y = begin; y < end; ++y)
            {
                const uint8_t* src = image.ptr<uint8_t>(y);
                uint8_t* dst       = out.ptr<uint8_t>(y);
                for (int x = 0; x < width; ++x) { column_pixel(src, dst, pass, image.cols, x, half); }
            }
        }

        // Output rows [begin, end) of the row pass.
        void resample_rows(const cv::Mat& image, cv::Mat& out, const BicubicPass& pass, int begin, int end)
        {
            const int32_t half = 1 << (pass.precision - 1);
            const int values   = image.cols * 3;
            std::vector<int32_t> sums(values);
            for (int y = begin; y < end; ++y)
            {
                std::fill(sums.begin(), sums.end(), half);
                const int32_t* w = pass.weights.data() + static_cast<size_t>(y) * pass.taps;
                const int taps   = std::min(pass.taps, image.rows - pass.first[y]);
                for (int j = 0; j < taps; ++j)
                {
                    const uint8_t* in = image.ptr<uint8_t>(pass.first[y] + j);
                    for (int i = 0; i < values; ++i) { sums[i] += in[i] * w[j]; }
                }
                uint8_t* dst = out.ptr<uint8_t>(y);
                for (int i = 0; i < values; ++i) { dst[i] = clamp_shifted(sums[i], pass.precision); }
            }
        }

        // body(begin, end) over [0, rows) in stripes on OpenCV's worker threads: at most one stripe per
        // thread and at least `grain` rows per stripe. Inside another parallel region OpenCV runs it serially.
        template <class T_Body>
        void for_row_stripes(int rows, int grain, const T_Body& body)
        {
            const int stripes = std::clamp(std::min(cv::getNumThreads(), rows / std::max(grain, 1)), 1, rows);
            if (stripes == 1)
            {
                body(0, rows);
                return;
            }
            cv::parallel_for_(
                cv::Range(0, stripes),
                [&](const cv::Range& range) {
                    for (int s = range.start; s < range.end; ++s)
                    {
                        body(static_cast<int>(static_cast<int64_t>(rows) * s / stripes),
                             static_cast<int>(static_cast<int64_t>(rows) * (s + 1) / stripes));
                    }
                },
                stripes);
        }
    } // namespace


    namespace
    {
        // OpenCV INTER_AREA, per axis in double: inverse = out / in, scale = 1 / inverse; the axis is an
        // integer ratio when |scale - round(scale)| < DBL_EPSILON. std::nearbyint rounds half to even in the
        // default floating-point rounding mode, which these functions assume, as OpenCV does.
        struct AreaScale
        {
            double inverse = 0.0, scale = 0.0;
            int integer = 0;
            bool exact  = false;
        };
        AreaScale area_scale(int in, int out)
        {
            AreaScale s;
            s.inverse = static_cast<double>(out) / in;
            s.scale   = 1.0 / s.inverse;
            s.integer = static_cast<int>(std::nearbyint(s.scale));
            s.exact   = std::abs(s.scale - s.integer) < DBL_EPSILON;
            return s;
        }

        // One axis of the fractional regime: output i reads sources first[i] .. first[i] + taps - 1 (clamped to
        // the last source) with FP32 weights, rows padded with +0 weights.
        struct FractionalAxis
        {
            int taps = 0;
            std::vector<int> first;
            std::vector<float> weights; // outputs x taps
        };
        FractionalAxis fractional_axis(int in, int out)
        {
            const double scale = area_scale(in, out).scale;
            std::vector<std::vector<float>> rows(out);
            FractionalAxis axis;
            for (int d = 0; d < out; ++d)
            {
                const double fs1  = d * scale;
                const double fs2  = fs1 + scale;
                const double cell = std::min(scale, in - fs1);
                int s1            = static_cast<int>(std::ceil(fs1));
                int s2            = std::min(static_cast<int>(std::floor(fs2)), in - 1);
                s1                = std::min(s1, s2);
                auto& row         = rows[d];
                int first         = s1;
                if (s1 - fs1 > 1e-3)
                {
                    first = s1 - 1;
                    row.push_back(static_cast<float>((s1 - fs1) / cell));
                }
                for (int s = s1; s < s2; ++s) { row.push_back(static_cast<float>(1.0 / cell)); }
                if (fs2 - s2 > 1e-3)
                {
                    row.push_back(static_cast<float>(std::min(std::min(fs2 - s2, 1.0), cell) / cell));
                }
                axis.first.push_back(first);
                axis.taps = std::max(axis.taps, static_cast<int>(row.size()));
            }
            axis.weights.assign(static_cast<size_t>(out) * axis.taps, 0.0f);
            for (int d = 0; d < out; ++d)
            {
                std::copy(rows[d].begin(), rows[d].end(), axis.weights.begin() + static_cast<size_t>(d) * axis.taps);
            }
            return axis;
        }

        // One axis of the linear regime (OpenCV's INTER_LINEAR with "area" coefficients, 11-bit fixed point):
        // output i reads first[i] and first[i] + 1 (clamped) with k0[i], k1[i]. OpenCV clamps the last source
        // position on the horizontal axis only.
        struct LinearAxis
        {
            std::vector<int> first, k0, k1;
        };
        LinearAxis linear_axis(int in, int out, bool horizontal)
        {
            const auto s = area_scale(in, out);
            LinearAxis axis;
            for (int d = 0; d < out; ++d)
            {
                int source = static_cast<int>(std::floor(d * s.scale));
                float f = static_cast<float>(static_cast<double>(d + 1) - static_cast<double>(source + 1) * s.inverse);
                f       = f <= 0.0f ? 0.0f : f - std::floor(f);
                if (horizontal && source >= in - 1)
                {
                    source = in - 1;
                    f      = 0.0f;
                }
                axis.first.push_back(source);
                axis.k0.push_back(static_cast<int>(std::nearbyint((1.0f - f) * 2048.0f)));
                axis.k1.push_back(static_cast<int>(std::nearbyint(f * 2048.0f)));
            }
            return axis;
        }

        uint8_t saturate(int value)
        {
            return static_cast<uint8_t>(std::clamp(value, 0, 255));
        }

        cv::Mat area_integer(const cv::Mat& image, cv::Size size, int kx, int ky)
        {
            const int cn = image.channels();
            cv::Mat out(size, image.type());
            const bool two    = kx == 2 && ky == 2;
            const float scale = 1.0f / static_cast<float>(kx * ky);
            std::vector<int> sums(static_cast<size_t>(size.width) * cn);
            for (int y = 0; y < size.height; ++y)
            {
                std::fill(sums.begin(), sums.end(), 0);
                for (int v = 0; v < ky; ++v)
                {
                    const uint8_t* src = image.ptr<uint8_t>(y * ky + v);
                    for (int x = 0; x < size.width; ++x)
                    {
                        for (int u = 0; u < kx; ++u)
                        {
                            for (int c = 0; c < cn; ++c) { sums[x * cn + c] += src[(x * kx + u) * cn + c]; }
                        }
                    }
                }
                uint8_t* dst = out.ptr<uint8_t>(y);
                if (two)
                {
                    for (size_t i = 0; i < sums.size(); ++i) { dst[i] = static_cast<uint8_t>((sums[i] + 2) >> 2); }
                }
                else
                {
                    for (size_t i = 0; i < sums.size(); ++i)
                    {
                        dst[i] = saturate(static_cast<int>(std::nearbyint(static_cast<float>(sums[i]) * scale)));
                    }
                }
            }
            return out;
        }

        // Calls `body` with the channel count as a compile-time constant, so the per-pixel loops have none.
        template <class T_Body>
        void with_channels(int channels, T_Body body)
        {
            switch (channels)
            {
                case 1: body(std::integral_constant<int, 1> {}); break;
                case 2: body(std::integral_constant<int, 2> {}); break;
                case 3: body(std::integral_constant<int, 3> {}); break;
                default: body(std::integral_constant<int, 4> {}); break;
            }
        }

        // Source rows are needed in increasing order and each by a few consecutive output rows: a ring of
        // `slots` rows computed once by `fill(row, out)`.
        template <class T_Value, class T_Fill>
        class RowRing
        {
        public:

            RowRing(int slots, size_t width, T_Fill fill) :
                values_(static_cast<size_t>(slots) * width), tags_(slots, -1), width_(width), fill_(fill)
            {}
            const T_Value* operator()(int row)
            {
                const size_t slot = static_cast<size_t>(row) % tags_.size();
                T_Value* out      = values_.data() + slot * width_;
                if (tags_[slot] != row)
                {
                    fill_(row, out);
                    tags_[slot] = row;
                }
                return out;
            }

        private:

            std::vector<T_Value> values_;
            std::vector<int> tags_;
            size_t width_;
            T_Fill fill_;
        };

        cv::Mat area_fractional(const cv::Mat& image, cv::Size size)
        {
            const int cn       = image.channels();
            const auto xs      = fractional_axis(image.cols, size.width);
            const auto ys      = fractional_axis(image.rows, size.height);
            const size_t width = static_cast<size_t>(size.width) * cn;
            const int taps     = xs.taps;
            // Source offsets of every tap, clamped to the last column (padding taps have weight +0).
            std::vector<int> offsets(static_cast<size_t>(size.width) * taps);
            for (int x = 0; x < size.width; ++x)
            {
                for (int j = 0; j < taps; ++j)
                {
                    offsets[static_cast<size_t>(x) * taps + j] = std::min(xs.first[x] + j, image.cols - 1) * cn;
                }
            }
            std::vector<float> source(static_cast<size_t>(image.cols) * cn);
            cv::Mat out(size, image.type());
            with_channels(cn, [&](auto channel_count) {
                constexpr int channels = decltype(channel_count)::value;
                // Per output: h = RN(s0 * w0), then h = RN(h + RN(sj * wj)), taps in source order.
                const auto horizontal = [&](int sy, float* h) {
                    const uint8_t* src = image.ptr<uint8_t>(sy);
                    for (size_t i = 0; i < source.size(); ++i) { source[i] = static_cast<float>(src[i]); }
                    const float* s = source.data();
                    for (int x = 0; x < size.width; ++x)
                    {
                        const int* o   = offsets.data() + static_cast<size_t>(x) * taps;
                        const float* w = xs.weights.data() + static_cast<size_t>(x) * taps;
                        float sum[channels];
                        for (int c = 0; c < channels; ++c) { sum[c] = s[o[0] + c] * w[0]; }
                        for (int j = 1; j < taps; ++j)
                        {
                            for (int c = 0; c < channels; ++c) { sum[c] = sum[c] + s[o[j] + c] * w[j]; }
                        }
                        for (int c = 0; c < channels; ++c) { h[x * channels + c] = sum[c]; }
                    }
                };
                RowRing<float, decltype(horizontal)> rows(ys.taps + 1, width, horizontal);
                std::vector<float> sum(width);
                for (int y = 0; y < size.height; ++y)
                {
                    // v = RN(b0 * h0), then v = RN(v + RN(bj * hj)); padding weights (+0, at the tail) are
                    // skipped, which leaves v unchanged.
                    const float* b = ys.weights.data() + static_cast<size_t>(y) * ys.taps;
                    const float* h = rows(std::min(ys.first[y], image.rows - 1));
                    const float b0 = b[0];
                    for (size_t i = 0; i < width; ++i) { sum[i] = b0 * h[i]; }
                    for (int j = 1; j < ys.taps && b[j] != 0.0f; ++j)
                    {
                        h              = rows(std::min(ys.first[y] + j, image.rows - 1));
                        const float bj = b[j];
                        for (size_t i = 0; i < width; ++i) { sum[i] = sum[i] + bj * h[i]; }
                    }
                    uint8_t* dst = out.ptr<uint8_t>(y);
                    for (size_t i = 0; i < width; ++i)
                    {
                        dst[i] = static_cast<uint8_t>(std::clamp(std::nearbyint(sum[i]), 0.0f, 255.0f));
                    }
                }
            });
            return out;
        }

        cv::Mat area_linear(const cv::Mat& image, cv::Size size)
        {
            const int cn       = image.channels();
            const auto xs      = linear_axis(image.cols, size.width, true);
            const auto ys      = linear_axis(image.rows, size.height, false);
            const size_t width = static_cast<size_t>(size.width) * cn;
            std::vector<int> near(size.width), far(size.width);
            for (int x = 0; x < size.width; ++x)
            {
                near[x] = xs.first[x] * cn;
                far[x]  = std::min(xs.first[x] + 1, image.cols - 1) * cn;
            }
            cv::Mat out(size, image.type());
            with_channels(cn, [&](auto channel_count) {
                constexpr int channels = decltype(channel_count)::value;
                // Per output: r = s0 * k0 + s1 * k1 in int32 (exact).
                const auto horizontal = [&](int sy, int32_t* r) {
                    const uint8_t* s = image.ptr<uint8_t>(sy);
                    for (int x = 0; x < size.width; ++x)
                    {
                        const int32_t k0 = xs.k0[x], k1 = xs.k1[x];
                        for (int c = 0; c < channels; ++c)
                        {
                            r[x * channels + c] = s[near[x] + c] * k0 + s[far[x] + c] * k1;
                        }
                    }
                };
                RowRing<int32_t, decltype(horizontal)> rows(3, width, horizontal);
                for (int y = 0; y < size.height; ++y)
                {
                    // Each tap is shifted on its own; the last row is read twice when first + 1 passes it.
                    const int32_t* r0 = rows(std::min(ys.first[y], image.rows - 1));
                    const int32_t* r1 = rows(std::min(ys.first[y] + 1, image.rows - 1));
                    const int32_t b0 = ys.k0[y], b1 = ys.k1[y];
                    uint8_t* dst = out.ptr<uint8_t>(y);
                    for (size_t i = 0; i < width; ++i)
                    {
                        const int32_t v = (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2;
                        dst[i]          = static_cast<uint8_t>(std::clamp(v, 0, 255));
                    }
                }
            });
            return out;
        }
    } // namespace


    cv::Mat resize_area(const cv::Mat& image, cv::Size size)
    {
        if (image.depth() != CV_8U || image.channels() < 1 || image.channels() > 4 || image.empty() || size.width <= 0
            || size.height <= 0)
        {
            throw std::invalid_argument(
                "resize_area needs a non-empty UInt8 image of 1 to 4 channels and a positive size");
        }
        if (size == image.size()) { return image.clone(); }
        const auto x = area_scale(image.cols, size.width);
        const auto y = area_scale(image.rows, size.height);
        if (x.scale >= 1 && y.scale >= 1)
        {
            if (x.exact && y.exact) { return area_integer(image, size, x.integer, y.integer); }
            return area_fractional(image, size);
        }
        return area_linear(image, size);
    }

    namespace
    {
        // One axis of PyTorch's bilinear: output d reads first[d] and second[d] with near[d], far[d].
        struct BilinearAxis
        {
            std::vector<int> first, second;
            std::vector<float> near, far;
        };
        BilinearAxis bilinear_axis(int in, int out)
        {
            const float scale = static_cast<float>(in) / static_cast<float>(out);
            BilinearAxis axis;
            for (int d = 0; d < out; ++d)
            {
                float source = scale * (static_cast<float>(d) + 0.5f) - 0.5f;
                if (source < 0.0f) { source = 0.0f; }
                const int first = std::min(static_cast<int>(std::floor(source)), in - 1);
                const float far = std::clamp(source - static_cast<float>(first), 0.0f, 1.0f);
                axis.first.push_back(first);
                axis.second.push_back(first + (first < in - 1 ? 1 : 0));
                axis.far.push_back(far);
                axis.near.push_back(1.0f - far);
            }
            return axis;
        }
    } // namespace


    cv::Mat resize_bilinear_fp32(const cv::Mat& image, cv::Size size, float divisor)
    {
        if (image.depth() != CV_8U || image.empty() || size.width <= 0 || size.height <= 0)
        {
            throw std::invalid_argument("resize_bilinear_fp32 needs a non-empty UInt8 image and a positive size");
        }
        const int cn       = image.channels();
        const auto xs      = bilinear_axis(image.cols, size.width);
        const auto ys      = bilinear_axis(image.rows, size.height);
        const size_t width = static_cast<size_t>(size.width) * cn;
        // The fused lerp is part of the arithmetic: std::fma is exact on every target, whatever the
        // contraction setting of this file. The 256 quotients float(u) / divisor are computed once.
        std::array<float, 256> quotient;
        for (int u = 0; u < 256; ++u) { quotient[u] = static_cast<float>(u) / divisor; }
        std::vector<float> source(static_cast<size_t>(image.cols) * cn);
        const auto horizontal = [&](int sy, float* h) {
            const uint8_t* src = image.ptr<uint8_t>(sy);
            for (size_t i = 0; i < source.size(); ++i) { source[i] = quotient[src[i]]; }
            for (int x = 0; x < size.width; ++x)
            {
                const float* a = source.data() + static_cast<size_t>(xs.first[x]) * cn;
                const float* b = source.data() + static_cast<size_t>(xs.second[x]) * cn;
                for (int c = 0; c < cn; ++c) { h[x * cn + c] = std::fma(a[c], xs.near[x], b[c] * xs.far[x]); }
            }
        };
        std::vector<std::vector<float>> cache(2, std::vector<float>(width));
        std::vector<int> cached(2, -1);
        const auto row = [&](int sy) -> const float* {
            const size_t slot = static_cast<size_t>(sy) % cache.size();
            if (cached[slot] != sy)
            {
                horizontal(sy, cache[slot].data());
                cached[slot] = sy;
            }
            return cache[slot].data();
        };
        cv::Mat out(size, CV_32FC(cn));
        for (int y = 0; y < size.height; ++y)
        {
            const float* top    = row(ys.first[y]);
            const float* bottom = row(ys.second[y]);
            const float near = ys.near[y], far = ys.far[y];
            float* dst = out.ptr<float>(y);
            for (size_t i = 0; i < width; ++i) { dst[i] = std::fma(top[i], near, bottom[i] * far); }
        }
        return out;
    }


    ByteTable
    normalized_bf16_table(const std::vector<double>& mean, const std::vector<double>& std, double rescale_factor)
    {
        ByteTable table {};
        const auto inverse_rescale = static_cast<float>(1.0 / rescale_factor);
        for (size_t c = 0; c < 3; ++c)
        {
            const float centre = static_cast<float>(mean[c]) * inverse_rescale;
            const float spread = static_cast<float>(std[c]) * inverse_rescale;
            for (int v = 0; v < 256; ++v)
            {
                const float value = (static_cast<float>(v) - centre) / spread;
                table[c][v]       = Eigen::bfloat16(value);
            }
        }
        return table;
    }


    void write_patches(const cv::Mat& image, const ByteTable& table, const PatchShape& shape, Eigen::bfloat16* out)
    {
        // Rows of patches (or of merge groups) are independent: split them over the worker threads, at least about
        // 64 K values written per stripe, so small images stay on one thread.
        const auto patch_row_grain = [](size_t row_values) {
            return static_cast<int>(std::max<size_t>(1, (size_t { 1 } << 16) / std::max<size_t>(row_values, 1)));
        };
        using Layout = ImageProcessor::PatchLayout;
        const int p = shape.patch, m = shape.layout == Layout::Qwen ? shape.merge : 1;
        const int t = shape.layout == Layout::Qwen ? shape.temporal : 1;
        if (shape.layout == Layout::Plain || image.type() != CV_8UC3 || p <= 0 || m <= 0 || t <= 0
            || image.rows % (p * m) != 0 || image.cols % (p * m) != 0)
        {
            throw std::invalid_argument("write_patches needs a patch layout and a UInt8 RGB image whose sides are "
                                        "multiples of patch * merge");
        }
        if (shape.layout == Layout::Lfm2Gemma4)
        {
            // One patch row of the image at a time; each patch's line is P * 3 contiguous values.
            const int columns   = image.cols / p;
            const size_t values = static_cast<size_t>(p) * p * 3;
            for_row_stripes(image.rows / p, patch_row_grain(values * columns), [&](int begin, int end) {
                for (int py_patch = begin; py_patch < end; ++py_patch)
                {
                    for (int column = 0; column < columns; ++column)
                    {
                        Eigen::bfloat16* dst = out + (static_cast<size_t>(py_patch) * columns + column) * values;
                        for (int py = 0; py < p; ++py)
                        {
                            const uint8_t* src    = image.ptr<uint8_t>(py_patch * p + py) + column * p * 3;
                            Eigen::bfloat16* line = dst + static_cast<size_t>(py) * p * 3;
                            for (int i = 0; i < p * 3; i += 3)
                            {
                                line[i]     = table[0][src[i]];
                                line[i + 1] = table[1][src[i + 1]];
                                line[i + 2] = table[2][src[i + 2]];
                            }
                        }
                    }
                }
            });
            return;
        }
        const int groups_x = image.cols / (p * m);
        const size_t row   = static_cast<size_t>(3) * t * p * p;
        for_row_stripes(image.rows / (p * m), patch_row_grain(row * m * m * groups_x), [&](int begin, int end) {
            for (int gy = begin; gy < end; ++gy)
            {
                for (int gx = 0; gx < groups_x; ++gx)
                {
                    for (int my = 0; my < m; ++my)
                    {
                        for (int mx = 0; mx < m; ++mx)
                        {
                            Eigen::bfloat16* dst =
                                out + ((static_cast<size_t>(gy) * groups_x + gx) * m * m + my * m + mx) * row;
                            const int y0 = (gy * m + my) * p, x0 = (gx * m + mx) * p;
                            for (int c = 0; c < 3; ++c)
                            {
                                const auto& values     = table[c];
                                Eigen::bfloat16* plane = dst + static_cast<size_t>(c) * t * p * p;
                                for (int py = 0; py < p; ++py)
                                {
                                    const uint8_t* src    = image.ptr<uint8_t>(y0 + py) + x0 * 3 + c;
                                    Eigen::bfloat16* line = plane + py * p;
                                    for (int px = 0; px < p; ++px) { line[px] = values[src[px * 3]]; }
                                }
                                // The frame repeated over the temporal steps.
                                for (int step = 1; step < t; ++step)
                                {
                                    std::copy(plane, plane + p * p, plane + static_cast<size_t>(step) * p * p);
                                }
                            }
                        }
                    }
                }
            }
        });
    }


    int round_half_even(double value)
    {
        const double floor = std::floor(value);
        const double rest  = value - floor;
        const bool up      = rest > 0.5 || (rest == 0.5 && std::fmod(floor, 2.0) != 0.0);
        return static_cast<int>(up ? floor + 1.0 : floor);
    }


    cv::Size shortest_edge_size(cv::Size size, int edge)
    {
        const int shortest = std::min(size.width, size.height);
        if (shortest == edge) { return size; }
        const double scale = static_cast<double>(edge) / shortest;
        return { std::max(1, round_half_even(size.width * scale)), std::max(1, round_half_even(size.height * scale)) };
    }


    cv::Size crop_size(cv::Size size, const std::optional<double>& fraction)
    {
        if (!fraction || *fraction >= 1.0) { return size; }
        return { std::max(1, static_cast<int>(size.width * *fraction)),
                 std::max(1, static_cast<int>(size.height * *fraction)) };
    }


    cv::Rect resize_with_pad_placement(cv::Size source, cv::Size target, bool left_top)
    {
        const double ratio = std::max(static_cast<double>(source.width) / target.width,
                                      static_cast<double>(source.height) / target.height);
        const int height   = static_cast<int>(source.height / ratio);
        const int width    = static_cast<int>(source.width / ratio);
        const int top      = left_top ? target.height - height : (target.height - height) / 2;
        const int left     = left_top ? target.width - width : (target.width - width) / 2;
        return { left, top, width, height };
    }


    cv::Size shortest_edge_crop_size(cv::Size source, const ImageProcessor::ShortestEdgeCrop& transform)
    {
        const int edge = static_cast<int>(transform.shortest_edge);
        if (transform.letter_box)
        {
            source = cv::Size(std::max(source.width, source.height), std::max(source.width, source.height));
        }
        return shortest_edge_size(crop_size(shortest_edge_size(source, edge), transform.crop_fraction), edge);
    }


    cv::Mat shortest_edge_crop(const cv::Mat& image, const ImageProcessor::ShortestEdgeCrop& transform)
    {
        if (image.type() != CV_8UC3) { throw std::invalid_argument("shortest_edge_crop needs a CV_8UC3 image"); }
        cv::Mat source = image;
        if (transform.letter_box && image.rows != image.cols)
        {
            const int side = std::max(image.rows, image.cols);
            source         = cv::Mat(side, side, CV_8UC3, cv::Scalar::all(0));
            image.copyTo(source(cv::Rect((side - image.cols) / 2, (side - image.rows) / 2, image.cols, image.rows)));
        }
        const int edge      = static_cast<int>(transform.shortest_edge);
        const cv::Mat first = resize_shortest_edge(source, edge);
        const auto crop     = crop_size(first.size(), transform.crop_fraction);
        const cv::Rect window((first.cols - crop.width) / 2, (first.rows - crop.height) / 2, crop.width, crop.height);
        return resize_shortest_edge(first(window), edge);
    }


    BicubicPlan bicubic_plan(cv::Size source, cv::Size target, ImageProcessor::BicubicRounding rounding)
    {
        if (source.width <= 0 || source.height <= 0 || target.width <= 0 || target.height <= 0)
        {
            throw std::invalid_argument("bicubic_plan needs positive sizes");
        }
        BicubicPlan plan;
        plan.source = source;
        plan.target = target;
        if (target.width != source.width)
        {
            plan.columns      = bicubic_pass(source.width, target.width, rounding);
            const bool narrow = std::all_of(plan.columns.weights.begin(), plan.columns.weights.end(), [](int32_t w) {
                return w >= std::numeric_limits<int16_t>::min() && w <= std::numeric_limits<int16_t>::max();
            });
            if (narrow)
            {
                const int taps          = plan.columns.taps;
                plan.column_taps_padded = (taps + 7) / 8 * 8;
                plan.column_weights.assign(static_cast<size_t>(target.width) * plan.column_taps_padded, 0);
                for (int x = 0; x < target.width; ++x)
                {
                    // Weights past the pass's own `end` are already 0; past the image the scalar kernel runs.
                    for (int j = 0; j < taps; ++j)
                    {
                        plan.column_weights[static_cast<size_t>(x) * plan.column_taps_padded + j] =
                            static_cast<int16_t>(plan.columns.weights[static_cast<size_t>(x) * taps + j]);
                    }
                }
            }
        }
        if (target.height != source.height) { plan.rows = bicubic_pass(source.height, target.height, rounding); }
        return plan;
    }


    cv::Mat resize_bicubic(const cv::Mat& image, const BicubicPlan& plan)
    {
        if (image.type() != CV_8UC3) { throw std::invalid_argument("resize_bicubic needs a CV_8UC3 image"); }
        if (image.size() != plan.source)
        {
            throw std::invalid_argument("resize_bicubic: the image is not the plan's size");
        }
        // About 64 K multiply-adds per stripe at least, so small images stay on one thread.
        constexpr int64_t grain_work = 1 << 16;
        cv::Mat out                  = image;
        if (plan.target.width != out.cols)
        {
            cv::Mat columns(out.rows, plan.target.width, CV_8UC3);
            const int64_t row_work = static_cast<int64_t>(plan.target.width) * plan.columns.taps * 3;
            for_row_stripes(out.rows,
                            static_cast<int>(std::max<int64_t>(1, grain_work / std::max<int64_t>(row_work, 1))),
                            [&](int begin, int end) { resample_columns(out, columns, plan, begin, end); });
            out = columns;
        }
        if (plan.target.height != out.rows)
        {
            cv::Mat rows(plan.target.height, out.cols, CV_8UC3);
            const int64_t row_work = static_cast<int64_t>(out.cols) * 3 * plan.rows.taps;
            for_row_stripes(plan.target.height,
                            static_cast<int>(std::max<int64_t>(1, grain_work / std::max<int64_t>(row_work, 1))),
                            [&](int begin, int end) { resample_rows(out, rows, plan.rows, begin, end); });
            out = rows;
        }
        return out;
    }


    cv::Mat resize_bicubic(const cv::Mat& image, cv::Size size, ImageProcessor::BicubicRounding rounding)
    {
        if (image.type() != CV_8UC3) { throw std::invalid_argument("resize_bicubic needs a CV_8UC3 image"); }
        return resize_bicubic(image, bicubic_plan(image.size(), size, rounding));
    }

} // namespace simaai::llima
