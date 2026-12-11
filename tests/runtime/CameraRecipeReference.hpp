#pragma once

// A host reference that executes a camera recipe (CameraRecipe.hpp) from its values alone, with the camera
// transform's primitives (vlm/CameraTransform.hpp). A test compares its output with the engine's own transform:
// equal bytes prove that the recipe's numbers (geometry, samplers, normalization, patch order) state that
// transform. It does not prove an accelerator's samplers; those are tested against the same references.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>

#include "CameraRecipe.hpp"
#include "vlm/CameraTransform.hpp"

namespace simaai::llima::test
{

    namespace recipe_detail
    {
        // `rect` of `image`; pixels outside it read `padding`.
        inline cv::Mat read_source(const cv::Mat& image, const ImageRect& rect, const std::array<uint8_t, 3>& padding)
        {
            cv::Mat out(rect.height, rect.width, CV_8UC3, cv::Scalar(padding[0], padding[1], padding[2]));
            const cv::Rect inside =
                cv::Rect(rect.x, rect.y, rect.width, rect.height) & cv::Rect(0, 0, image.cols, image.rows);
            if (inside.area() > 0)
            {
                image(inside).copyTo(out(cv::Rect(inside.x - rect.x, inside.y - rect.y, inside.width, inside.height)));
            }
            return out;
        }

        inline uint16_t bf16_bits(float value)
        {
            return Eigen::numext::bit_cast<uint16_t>(Eigen::bfloat16(value));
        }
    } // namespace recipe_detail

    // Runs `steps` on a UInt8 RGB frame; returns the last step's BF16 output in its order.
    inline std::vector<Eigen::bfloat16> run_camera_recipe(const cv::Mat& frame, const std::vector<CameraStep>& steps)
    {
        using Sampler   = CameraStep::Sampler;
        cv::Mat current = frame;
        for (size_t index = 0; index < steps.size(); ++index)
        {
            const auto& step     = steps[index];
            const cv::Mat source = recipe_detail::read_source(current, step.source, step.padding);
            const cv::Size size(step.destination.width, step.destination.height);
            // Values of the resized rectangle: UInt8 (CV_8UC3) or FP32 after the rescale (CV_32FC3).
            cv::Mat resized;
            switch (step.sampler)
            {
                case Sampler::Identity:
                    if (source.size() != size) { throw std::invalid_argument("Identity step changes the size"); }
                    resized = source;
                    if (step.rescale_divisor)
                    {
                        source.convertTo(resized, CV_32FC3);
                        resized.forEach<cv::Vec3f>([&](cv::Vec3f& v, const int*) {
                            for (int c = 0; c < 3; ++c) { v[c] = v[c] / *step.rescale_divisor; }
                        });
                    }
                    break;
                case Sampler::BilinearFp32:
                    if (!step.rescale_divisor) { throw std::invalid_argument("BilinearFp32 needs rescale_divisor"); }
                    resized = resize_bilinear_fp32(source, size, *step.rescale_divisor);
                    break;
                case Sampler::AreaOpenCv: resized = resize_area(source, size); break;
                case Sampler::BicubicAntialiasedQ15:
                    resized = resize_bicubic(source, size, ImageProcessor::BicubicRounding::Torch);
                    break;
                case Sampler::BicubicAntialiasedQ22:
                    resized = resize_bicubic(source, size, ImageProcessor::BicubicRounding::Pillow);
                    break;
            }
            if (step.output == CameraStep::Output::UInt8)
            {
                if (resized.type() != CV_8UC3 || step.mean)
                {
                    throw std::invalid_argument("UInt8 step with FP32 values");
                }
                cv::Mat canvas(static_cast<int>(step.height), static_cast<int>(step.width), CV_8UC3,
                               cv::Scalar(step.padding[0], step.padding[1], step.padding[2]));
                resized.copyTo(canvas(cv::Rect(step.destination.x, step.destination.y, size.width, size.height)));
                current = canvas;
                continue;
            }
            if (index + 1 != steps.size()) { throw std::invalid_argument("Only the last step writes BF16"); }
            // FP32 values of the canvas, then (v - mean) / divisor, then BF16 nearest-even.
            cv::Mat values(static_cast<int>(step.height), static_cast<int>(step.width), CV_32FC3);
            for (int c = 0; c < 3; ++c)
            {
                float pad = static_cast<float>(step.padding[c]);
                if (step.rescale_divisor) { pad = pad / *step.rescale_divisor; }
                for (int y = 0; y < values.rows; ++y)
                {
                    for (int x = 0; x < values.cols; ++x) { values.ptr<float>(y)[3 * x + c] = pad; }
                }
            }
            cv::Mat placed;
            if (resized.type() == CV_8UC3) { resized.convertTo(placed, CV_32FC3); }
            else { placed = resized; }
            placed.copyTo(values(cv::Rect(step.destination.x, step.destination.y, size.width, size.height)));
            std::vector<uint16_t> pixels(values.total() * 3);
            for (int y = 0; y < values.rows; ++y)
            {
                for (int x = 0; x < values.cols * 3; ++x)
                {
                    const int c = x % 3;
                    float v     = values.ptr<float>(y)[x];
                    if (step.mean) { v = (v - (*step.mean)[c]) / (*step.divisor)[c]; }
                    pixels[static_cast<size_t>(y) * values.cols * 3 + x] = recipe_detail::bf16_bits(v);
                }
            }
            // HWC, or patch rows over merge x merge groups in raster order.
            std::vector<Eigen::bfloat16> out;
            const auto at = [&](int y, int x, int c) {
                return Eigen::numext::bit_cast<Eigen::bfloat16>(
                    pixels[(static_cast<size_t>(y) * values.cols + x) * 3 + c]);
            };
            if (!step.patches)
            {
                for (const auto bits : pixels) { out.push_back(Eigen::numext::bit_cast<Eigen::bfloat16>(bits)); }
                return out;
            }
            const int p = static_cast<int>(step.patches->size), m = static_cast<int>(step.patches->merge);
            const int t = static_cast<int>(step.patches->temporal);
            if (step.patches->order == CameraStep::PatchOrder::PixelMajor && t != 1)
            {
                throw std::invalid_argument("PixelMajor patches have one frame (temporal 1)");
            }
            for (int gy = 0; gy < values.rows / (p * m); ++gy)
            {
                for (int gx = 0; gx < values.cols / (p * m); ++gx)
                {
                    for (int my = 0; my < m; ++my)
                    {
                        for (int mx = 0; mx < m; ++mx)
                        {
                            const int y0 = (gy * m + my) * p, x0 = (gx * m + mx) * p;
                            if (step.patches->order == CameraStep::PatchOrder::ChannelMajor)
                            {
                                for (int c = 0; c < 3; ++c)
                                {
                                    for (int ti = 0; ti < t; ++ti)
                                    {
                                        for (int py = 0; py < p; ++py)
                                        {
                                            for (int px = 0; px < p; ++px) { out.push_back(at(y0 + py, x0 + px, c)); }
                                        }
                                    }
                                }
                            }
                            else
                            {
                                for (int py = 0; py < p; ++py)
                                {
                                    for (int px = 0; px < p; ++px)
                                    {
                                        for (int c = 0; c < 3; ++c) { out.push_back(at(y0 + py, x0 + px, c)); }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return out;
        }
        throw std::invalid_argument("A recipe ends with a BF16 step");
    }

} // namespace simaai::llima::test
