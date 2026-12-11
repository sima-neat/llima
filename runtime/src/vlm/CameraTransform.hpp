#pragma once

// Camera transforms of uint8 RGB images, computed as the Python reference computes them (OpenCV area resize,
// torchvision and Pillow antialiased bicubic), so that the engine's encoder input matches it byte for byte.
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "ImageProcessor.hpp"

namespace simaai::llima
{

    // Python's round(): halves go to the even neighbour.
    int round_half_even(double value);
    // The shortest edge scaled to `edge`, the aspect ratio kept, each side round_half_even (at least 1).
    cv::Size shortest_edge_size(cv::Size size, int edge);
    // Each side times `fraction`, truncated (at least 1); absent or >= 1 keeps the size.
    cv::Size crop_size(cv::Size size, const std::optional<double>& fraction);
    // Where resize_with_pad puts a `source`-sized image on a `target` canvas: ratio = max(W / w, H / h) in
    // double, each side truncated after the division; the padding is split evenly (the larger half after
    // the image) or placed on the left and top.
    cv::Rect resize_with_pad_placement(cv::Size source, cv::Size target, bool left_top);

    // The size of a `source`-sized image after `transform`.
    cv::Size shortest_edge_crop_size(cv::Size source, const ImageProcessor::ShortestEdgeCrop& transform);

    // `transform` applied to a CV_8UC3 image; the result has shortest_edge_crop_size(image.size()).
    cv::Mat shortest_edge_crop(const cv::Mat& image, const ImageProcessor::ShortestEdgeCrop& transform);

    // OpenCV's cv::resize(INTER_AREA) on UInt8 images of 1 to 4 channels, as OpenCV computes it on x86-64 with
    // its default settings, on every architecture. Per axis, in double: inverse = out / in, scale = 1 / inverse,
    // integer = round(scale) (half to even), exact = |scale - integer| < DBL_EPSILON (so 98 -> 1 is not exact).
    //   Copy: the same size.
    //   Integer blocks (scale >= 1 and exact on both axes, kx x ky): 2 x 2 gives (sum + 2) >> 2; any other
    //     block one FP32 product, round_half_even(float(sum) * (1.f / (kx * ky))).
    //   Fractional (scale >= 1 on both axes, otherwise): per axis and output d, in double,
    //     fs1 = d * scale, fs2 = fs1 + scale, cell = min(scale, in - fs1), s1 = ceil(fs1),
    //     s2 = min(floor(fs2), in - 1), s1 = min(s1, s2); taps in order: s1 - 1 with float((s1 - fs1) / cell)
    //     if s1 - fs1 > 1e-3; s1 .. s2 - 1 with float(1 / cell); s2 with float(min(fs2 - s2, 1, cell) / cell)
    //     if fs2 - s2 > 1e-3. Per source row h = RN(s0 * w0), then h = RN(h + RN(sj * wj)); per output row
    //     v = RN(b0 * h0), then v = RN(v + RN(bj * hj)); the byte is saturate(round_half_even(v)). FP32 with
    //     separate multiply and add: a fused multiply-add changes about 0.005% of the values.
    //   Linear (scale < 1 on any axis): per axis and output d, s = floor(d * scale),
    //     f = float((d + 1) - (s + 1) * inverse) (double), f = f <= 0 ? 0 : f - floor(f); on the x axis only,
    //     s >= in - 1 gives s = in - 1, f = 0; k0 = round_half_even((1 - f) * 2048), k1 = round_half_even(f * 2048).
    //     Rows r = src[s] * k0 + src[min(s + 1, in - 1)] * k1 (int32); output
    //     saturate((((k0 * (r0 >> 4)) >> 16) + ((k1 * (r1 >> 4)) >> 16) + 2) >> 2), the second row clamped to the
    //     last row, arithmetic shifts.
    // Sensitive to contraction: the linear f, the fractional fs2 and cell, and the FP32 sums.
    cv::Mat resize_area(const cv::Mat& image, cv::Size size);

    // UInt8 pixels divided by `divisor` (a true FP32 division, as u / 255.0 in PyTorch) and resized as PyTorch's
    // CPU interpolate(mode="bilinear", align_corners=False) computes it on x86-64 with AVX2 (its separable
    // kernel): per axis and output d, with S source and D output samples, in separately rounded FP32,
    //   scale = S / D, source = scale * (d + 0.5) - 0.5, clamped to >= 0, first = min(floor(source), S - 1),
    //   far = clamp(source - first, 0, 1), near = 1 - far, second = first + (first < S - 1).
    // A lerp of samples a (first) and b (second) is fma(a, near, b * far): the right product rounded, the left
    // fused. Rows are reduced horizontally first; the vertical lerp combines two FP32 row results. Returns
    // CV_32FC(channels) values in [0, 1] for divisor 255.
    cv::Mat resize_bilinear_fp32(const cv::Mat& image, cv::Size size, float divisor);

    // The BF16 value of each byte value v of each channel after Hugging Face's fused rescale and normalize:
    // (float(v) - mean'[c]) / std'[c] in FP32 with mean' = float(mean[c]) * float(1 / rescale_factor) and
    // std' = float(std[c]) * float(1 / rescale_factor), then nearest-even. A UInt8 image has only these 256
    // values per channel, so the table is the whole pointwise step.
    using ByteTable = std::array<std::array<Eigen::bfloat16, 256>, 3>;
    ByteTable
    normalized_bf16_table(const std::vector<double>& mean, const std::vector<double>& std, double rescale_factor);

    // The encoders' patch orders (ImageProcessor::PatchLayout), for an H x W x 3 image with patch side P:
    //   Qwen: rows (gy, gx, my, mx) over merge x merge groups, columns (c, t, py, px), the frame repeated over
    //     `temporal` steps; pixel (y, x) = ((gy * merge + my) * P + py, (gx * merge + mx) * P + px).
    //   Lfm2Gemma4: rows (patch row, patch column), columns (py, px, c).
    struct PatchShape
    {
        ImageProcessor::PatchLayout layout = ImageProcessor::PatchLayout::Qwen;
        int patch = 0, merge = 1, temporal = 1;
    };
    // `image` (CV_8UC3, sides multiples of patch * merge) through `table`, written in `shape`'s order to
    // `out` (H * W * 3 * temporal values). Throws for another image type, side or the plain layout.
    void write_patches(const cv::Mat& image, const ByteTable& table, const PatchShape& shape, Eigen::bfloat16* out);

    // Antialiased bicubic resize of uint8 pixels, as torchvision's uint8 path (interpolate(mode="bicubic",
    // antialias=True)) and Pillow's Image.resize(BICUBIC) compute it. Specification:
    //
    // One pass resamples one axis from `in` to `out` samples. Coefficients, in double, evaluated in this
    // order without fused multiply-add:
    //   scale = in / out, stretch = max(scale, 1), support = 2 * stretch, reciprocal = 1 / stretch
    //   (one division; the libraries multiply the argument by it, which is not the same as dividing).
    //   For output i: center = (i + 0.5) * scale,
    //     first = max(trunc(center - support + 0.5), 0), end = min(trunc(center + support + 0.5), in),
    //     w[x] = cubic((x - center + 0.5) * reciprocal) for first <= x < end, where with a = -0.5 and t = |t|:
    //       cubic(t) = ((a + 2) * t - (a + 3)) * t * t + 1 for t < 1,
    //                  (((t - 5) * t + 8) * t - 4) * a for 1 <= t < 2, and 0 beyond;
    //     then w[x] /= sum (summed in x order; skipped if the sum is 0).
    // Fixed point: precision P = 22 for Pillow. For torch, with max_w the largest normalized weight of the
    //   whole pass: P = 0; while (P < 22 && trunc(0.5 + max_w * 2^(P + 1)) < 2^15) ++P.
    //   Integer weight k = trunc(w * 2^P + (w < 0 ? -0.5 : 0.5)) (rounded half away from zero).
    // Output, per channel, in int32: clamp((2^(P - 1) + sum over x of in[x] * k[x]) >> P, 0, 255), the
    //   shift arithmetic (rounds toward minus infinity).
    // An image is resampled columns first, then rows, with uint8 pixels between the passes. A pass to the same
    // size is the identity (weights 1 and 0) and is skipped.
    //
    // Example, 4 -> 5 samples (scale 0.8): torch P = 14, weights per output (first; k):
    //   (0; 17093, -709) (0; 4598, 12953, -1167) (0; -1024, 9216, 9216, -1024) (1; -1167, 12953, 4598)
    //   (2; -709, 17093); inputs 0, 100, 200, 50 give 0, 65, 166, 165, 44. More in ImageProcessorTest.cpp.
    struct BicubicPass
    {
        int precision = 0;            // P.
        int taps      = 0;            // Weights stored per output; those past `end` are 0.
        std::vector<int> first;       // Per output.
        std::vector<int32_t> weights; // out x taps.
    };
    BicubicPass bicubic_pass(int in, int out, ImageProcessor::BicubicRounding rounding);

    // A CV_8UC3 image resized as above; same output on every architecture.
    cv::Mat resize_bicubic(const cv::Mat& image, cv::Size size, ImageProcessor::BicubicRounding rounding);

    // Both passes of one resize geometry, built once: the integer weights, and (when every weight fits int16, as
    // the torch rounding guarantees) the same weights padded with zeros to a multiple of 8 taps for the vector
    // kernel. The result of resize_bicubic(image, plan) is the one above, byte for byte: the sums are int32
    // without overflow, so their order does not change them.
    struct BicubicPlan
    {
        cv::Size source, target;
        BicubicPass columns, rows;           // A pass whose sizes are equal is skipped (taps 0).
        int column_taps_padded = 0;          // 0: the columns run the scalar kernel.
        std::vector<int16_t> column_weights; // target.width x column_taps_padded.
    };
    BicubicPlan bicubic_plan(cv::Size source, cv::Size target, ImageProcessor::BicubicRounding rounding);

    // The plans of the frame geometries a processor has seen, most recent first, at most MaxEntries.
    struct BicubicPlans
    {
        static constexpr size_t MaxEntries = 4;
        std::vector<std::shared_ptr<const BicubicPlan>> entries;
    };
    // `image` must have plan.source's size. Rows of each pass are split over OpenCV's worker threads
    // (cv::parallel_for_: serial inside another parallel region, so concurrent cameras do not oversubscribe).
    cv::Mat resize_bicubic(const cv::Mat& image, const BicubicPlan& plan);

} // namespace simaai::llima
