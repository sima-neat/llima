// Pins ImageProcessor's BF16 output for the plain layout: padding placement checked against values
// computed from the rule (LeRobot resize_with_pad), BF16 rounding ties, and checksums of resize cases.
// A compiler or flag change that alters one byte (for example a fused multiply-add) fails here.
// Checks the camera transforms (vlm/CameraTransform.hpp) against sizes and pixels of the Python reference.
#include "ImageProcessor.hpp"
#include "vlm/CameraTransform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using simaai::llima::ImageProcessor;
    using simaai::llima::VisionModelConfig;
    using simaai::llima::VlmConfig;

    void require(bool condition, const std::string& message)
    {
        if (!condition) { throw std::runtime_error(message); }
    }

    VlmConfig config(int height, int width)
    {
        VlmConfig cfg;
        cfg.model_type          = "vlm-paligemma";
        cfg.vm_cfg              = VisionModelConfig {};
        cfg.vm_cfg->image_sizes = { static_cast<uint16_t>(height), static_cast<uint16_t>(width) };
        return cfg;
    }

    // A patchified encoder: patch 16, merge 2, two temporal patches (the Qwen layout uses all three).
    VlmConfig patch_config(const char* model_type, int height, int width)
    {
        auto cfg                        = config(height, width);
        cfg.model_type                  = model_type;
        cfg.vm_cfg->spatial_patch_size  = 16;
        cfg.vm_cfg->spatial_merge_size  = 2;
        cfg.vm_cfg->temporal_patch_size = 2;
        cfg.vm_cfg->num_spatial_patches = { static_cast<uint16_t>(height / 16), static_cast<uint16_t>(width / 16) };
        return cfg;
    }

    cv::Mat random_image(int height, int width, unsigned seed)
    {
        std::mt19937 rng(seed);
        cv::Mat image(height, width, CV_8UC3);
        for (size_t i = 0; i < image.total() * 3; ++i) { image.data[i] = static_cast<uint8_t>(rng() & 0xff); }
        return image;
    }

    uint16_t bits(Eigen::bfloat16 value)
    {
        return std::bit_cast<uint16_t>(value);
    }

    // The plain path's value of one channel: (x - mean) / std, one FP32 subtraction and one FP32 division,
    // rounded to BF16 (LeRobot's normalization, and CameraStep's mean and divisor).
    uint16_t expected(float scaled, float mean, float std)
    {
        const float difference = scaled - mean;
        return bits(Eigen::bfloat16(difference / std));
    }

    // The same with the multiply-add form x * (1 / std) + (-mean / std), which the plain path used before.
    uint16_t expected_affine(float scaled, double mean, double std)
    {
        const float product = scaled * static_cast<float>(1.0 / std);
        return bits(Eigen::bfloat16(product + static_cast<float>(-mean / std)));
    }

    uint64_t fnv1a(const std::vector<Eigen::bfloat16>& values)
    {
        uint64_t hash = 1469598103934665603ULL;
        for (const auto value : values)
        {
            const auto b = bits(value);
            for (const uint8_t byte : { static_cast<uint8_t>(b & 0xff), static_cast<uint8_t>(b >> 8) })
            {
                hash = (hash ^ byte) * 1099511628211ULL;
            }
        }
        return hash;
    }

    // A frame that needs no resize, padded to 4 x 4: the image's rows and columns land at
    // (top, left) = (H - h, W - w) for LeftTop and ((H - h) / 2, (W - w) / 2) for Center.
    void check_padding(int height, int width, ImageProcessor::Padding padding, int top, int left, const char* name)
    {
        const auto cfg   = config(4, 4);
        const auto image = random_image(height, width, 3);
        ImageProcessor p(cfg, ImageProcessor::ResizeWithPad { padding }, cv::INTER_LINEAR, 1.0 / 255.0,
                         { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
        const auto out = p.preprocess(image);
        require(out.size() == 4 * 4 * 3, std::string(name) + ": output size");
        // LeRobot's u / 255.0: a true FP32 division, not a multiplication by 1 / 255.
        cv::Mat scaled(image.size(), CV_32FC3);
        for (size_t i = 0; i < image.total() * 3; ++i)
        {
            reinterpret_cast<float*>(scaled.data)[i] = static_cast<float>(image.data[i]) / 255.0f;
        }
        const uint16_t pad_value = expected(0.0f, 0.5f, 0.5f);
        for (int y = 0; y < 4; ++y)
        {
            for (int x = 0; x < 4; ++x)
            {
                const bool inside = y >= top && y < top + height && x >= left && x < left + width;
                for (int c = 0; c < 3; ++c)
                {
                    const auto got = bits(out[(static_cast<size_t>(y) * 4 + x) * 3 + c]);
                    const auto want =
                        inside ? expected(scaled.ptr<float>(y - top)[(x - left) * 3 + c], 0.5f, 0.5f) : pad_value;
                    require(got == want, std::string(name) + ": pixel " + std::to_string(y) + "," + std::to_string(x)
                                             + "," + std::to_string(c));
                }
            }
        }
    }

    void test_padding()
    {
        using Padding = ImageProcessor::Padding;
        check_padding(2, 4, Padding::LeftTop, 2, 0, "left-top, wide"); // pad top = H - h
        check_padding(4, 2, Padding::LeftTop, 0, 2, "left-top, tall"); // pad left = W - w
        check_padding(2, 4, Padding::Center, 1, 0, "center, wide");
        check_padding(4, 2, Padding::Center, 0, 1, "center, tall");
        check_padding(4, 4, Padding::LeftTop, 0, 0, "no padding, no resize");
    }

    // ImageNet's statistics, where (x - mean) / std and the multiply-add form round apart: the plain path
    // computes the former, value by value, after the exact bilinear resize and on the padding.
    void test_normalization_form()
    {
        const std::vector<double> mean { 0.485, 0.456, 0.406 }, std { 0.229, 0.224, 0.225 };
        const auto cfg   = config(224, 224);
        const auto image = random_image(150, 210, 11);
        ImageProcessor p(cfg, ImageProcessor::ResizeWithPad { ImageProcessor::Padding::Center }, cv::INTER_LINEAR,
                         1.0 / 255.0, mean, std);
        const auto out        = p.preprocess(image);
        const cv::Rect placed = simaai::llima::resize_with_pad_placement(image.size(), cv::Size(224, 224), false);
        const cv::Mat resized = simaai::llima::resize_bilinear_fp32(image, placed.size(), 255.0f);
        size_t forms_differ   = 0;
        for (int y = 0; y < 224; ++y)
        {
            for (int x = 0; x < 224; ++x)
            {
                const bool inside = placed.contains(cv::Point(x, y));
                for (int c = 0; c < 3; ++c)
                {
                    const float value = inside ? resized.ptr<float>(y - placed.y)[(x - placed.x) * 3 + c] : 0.0f;
                    const auto want   = expected(value, static_cast<float>(mean[c]), static_cast<float>(std[c]));
                    forms_differ += want != expected_affine(value, mean[c], std[c]);
                    require(bits(out[(static_cast<size_t>(y) * 224 + x) * 3 + c]) == want,
                            "ImageNet statistics: (x - mean) / std at " + std::to_string(y) + "," + std::to_string(x));
                }
            }
        }
        // The case must tell the two forms apart, or it would pin nothing.
        require(forms_differ > 0, "The two normalization forms agree on every value of this case");
        std::cout << "normalization: the multiply-add form would differ in " << forms_differ << " values\n";
    }

    void test_rounding_ties()
    {
        // One pixel of value 1, no resize, mean 0 and std 1: the output is the rescale factor itself.
        const auto cfg = config(1, 1);
        cv::Mat one(1, 1, CV_8UC3, cv::Scalar::all(1));
        const auto value = [&](double rescale) {
            ImageProcessor p(cfg, ImageProcessor::ResizeWithPad {}, cv::INTER_LINEAR, rescale, { 0.0, 0.0, 0.0 },
                             { 1.0, 1.0, 1.0 });
            return bits(p.preprocess(one)[0]);
        };
        // 1 + 2^-8 lies halfway between 1.0 (even) and 1.0078125: down. 1 + 3 * 2^-8 lies halfway between
        // 1.0078125 (odd) and 1.015625 (even): up.
        require(value(1.00390625) == 0x3f80, "A tie rounds to the even BF16 (down)");
        require(value(1.01171875) == 0x3f82, "A tie rounds to the even BF16 (up)");
    }

    void test_checksums()
    {
        struct Case
        {
            const char* name;
            uint64_t hash;
            std::vector<Eigen::bfloat16> out;
        };
        std::vector<Case> cases;
        {
            // Resize 3 x 6 -> 2 x 4 inside 4 x 4, left-top (clip after the resize, two padding rows).
            const auto cfg = config(4, 4);
            ImageProcessor p(cfg, ImageProcessor::ResizeWithPad { ImageProcessor::Padding::LeftTop }, cv::INTER_LINEAR,
                             1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
            cases.push_back({ "resize-with-pad left-top", 0, p.preprocess(random_image(3, 6, 5)) });
        }
        {
            // Bicubic (values past [0, 1] before the clip), 64 x 48 -> 32 x 32 centred, other statistics.
            const auto cfg = config(32, 32);
            ImageProcessor p(cfg, ImageProcessor::ResizeWithPad { ImageProcessor::Padding::Center }, cv::INTER_CUBIC,
                             1.0 / 255.0, { 0.485, 0.456, 0.406 }, { 0.229, 0.224, 0.225 });
            cases.push_back({ "resize-with-pad center bicubic", 0, p.preprocess(random_image(48, 64, 6)) });
        }
        {
            // The VLM path: resize and center crop, no padding.
            const auto cfg = config(16, 16);
            ImageProcessor p(cfg, false, true, cv::INTER_LINEAR, 1.0 / 255.0, { 0.5, 0.4, 0.3 }, { 0.2, 0.25, 0.3 });
            cases.push_back({ "resize and crop", 0, p.preprocess(random_image(37, 53, 7)) });
        }
        {
            // The Qwen VLM path: pad to square, bicubic, normalize, Qwen patches.
            const auto cfg = patch_config("vlm-qwen3", 32, 32);
            ImageProcessor p(cfg, true, false, cv::INTER_CUBIC, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
            cases.push_back({ "qwen vlm", 0, p.preprocess(random_image(20, 28, 8)) });
        }
        {
            // The LFM2-VL/Gemma 4 path: bicubic, normalize, plain patches.
            const auto cfg = patch_config("vlm-lfm2", 32, 32);
            ImageProcessor p(cfg, false, false, cv::INTER_CUBIC, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
            cases.push_back({ "lfm2 vlm", 0, p.preprocess(random_image(40, 24, 9)) });
        }
        // The bilinear case is PyTorch's (u / 255.0, interpolate(mode="bilinear") on x86-64 with AVX2, then
        // x * 2 - 1, BF16 nearest-even), the same on every architecture. The others were recorded from the
        // separate OpenCV/Eigen passes (byte-identical over 72 VLM cases on x86 and the A65).
        const uint64_t pinned[] = { 0x8013f3096dbde2dcULL, 0x8763aee107f5ceedULL, 0x34915d2e2b0c18aeULL,
                                    0x6370585118cc6f37ULL, 0x907356559fabd23bULL };
        bool failed             = false;
        for (size_t i = 0; i < cases.size(); ++i)
        {
            cases[i].hash = fnv1a(cases[i].out);
            if (cases[i].hash != pinned[i])
            {
                std::cerr << cases[i].name << ": checksum 0x" << std::hex << cases[i].hash << " differs from 0x"
                          << pinned[i] << std::dec << '\n';
                failed = true;
            }
        }
        require(!failed, "Pinned image output changed");
    }

    // ---- Camera transforms (vlm/CameraTransform.hpp)

    using Crop     = ImageProcessor::ShortestEdgeCrop;
    using Rounding = ImageProcessor::BicubicRounding;

    // A deterministic image that Python builds the same way: (37 x + 101 y + 59 c + (x y) % 13) & 255.
    cv::Mat pattern_image(int height, int width)
    {
        cv::Mat image(height, width, CV_8UC3);
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    image.ptr<uint8_t>(y)[3 * x + c] =
                        static_cast<uint8_t>((x * 37 + y * 101 + c * 59 + (x * y) % 13) & 255);
                }
            }
        }
        return image;
    }

    uint64_t fnv1a(const cv::Mat& image)
    {
        uint64_t hash = 1469598103934665603ULL;
        for (int y = 0; y < image.rows; ++y)
        {
            const uint8_t* row = image.ptr<uint8_t>(y);
            for (size_t i = 0; i < image.cols * image.elemSize(); ++i) { hash = (hash ^ row[i]) * 1099511628211ULL; }
        }
        return hash;
    }

    void test_shortest_edge_crop_sizes()
    {
        // Source (H, W), shortest edge, crop fraction, letterbox -> (H, W), from the Python reference
        // (host_engine.transformed_camera_image).
        struct Case
        {
            int height, width;
            uint32_t edge;
            std::optional<double> fraction;
            bool letter_box;
            int out_height, out_width;
        };
        const Case cases[] = {
            { 480, 640, 256, 0.95, false, 256, 340 }, // 256 x 341 -> crop 243 x 323 -> 256 x 340
            { 640, 480, 256, 0.95, false, 340, 256 }, // portrait
            { 240, 320, 256, 0.95, false, 256, 340 }, // upscaled first
            { 720, 1280, 256, 0.95, false, 256, 455 },
            { 1080, 1920, 256, 0.95, false, 256, 455 },
            { 256, 256, 256, 0.95, false, 256, 256 },
            { 300, 301, 256, std::nullopt, false, 256, 257 },
            { 480, 640, 256, 1.0, false, 256, 341 }, // a fraction of 1 crops nothing
            { 480, 640, 256, 0.95, true, 256, 256 }, // letterbox to 640 x 640 first
            { 480, 640, 224, std::nullopt, false, 224, 299 },
            { 97, 1000, 256, 0.9, false, 256, 2643 },
            { 1000, 97, 64, 0.5, false, 660, 64 },
            { 4, 6, 3, std::nullopt, false, 3, 4 }, // 6 * 0.75 = 4.5 rounds to the even 4
        };
        for (const auto& c : cases)
        {
            const Crop crop { c.edge, c.fraction, c.letter_box };
            const auto size = simaai::llima::shortest_edge_crop_size(cv::Size(c.width, c.height), crop);
            const auto name =
                std::to_string(c.height) + "x" + std::to_string(c.width) + " edge " + std::to_string(c.edge);
            require(size == cv::Size(c.out_width, c.out_height), name + ": transformed size");
            if (c.height * c.width <= 1080 * 1920)
            {
                const auto image = simaai::llima::shortest_edge_crop(pattern_image(c.height, c.width), crop);
                require(image.size() == size, name + ": image size");
            }
        }
    }

    void test_shortest_edge_crop_pixels()
    {
        {
            // A 2:1 area resize of 4 x 6 is the mean of each 2 x 2 block (integral here).
            cv::Mat image(4, 6, CV_8UC3);
            for (int y = 0; y < 4; ++y)
            {
                for (int x = 0; x < 6; ++x)
                {
                    image.at<cv::Vec3b>(y, x) =
                        cv::Vec3b::all(static_cast<uint8_t>(40 * (x / 2) + 8 * (y / 2) + 4 * (x % 2) + 2 * (y % 2)));
                }
            }
            const auto out = simaai::llima::shortest_edge_crop(image, Crop { 2, std::nullopt, false });
            require(out.size() == cv::Size(3, 2), "area: size");
            for (int y = 0; y < 2; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    require(out.at<cv::Vec3b>(y, x) == cv::Vec3b::all(static_cast<uint8_t>(40 * x + 8 * y + 3)),
                            "area: block mean " + std::to_string(y) + "," + std::to_string(x));
                }
            }
        }
        {
            // 5 x 9, fraction 0.5: the crop is 2 x 4 (floored) at row (5 - 2) / 2 = 1, column (9 - 4) / 2 = 2.
            // Only that window is 200, so any other window brings in zeros after the upscale to 5 x 10.
            cv::Mat image(5, 9, CV_8UC3, cv::Scalar::all(0));
            image(cv::Rect(2, 1, 4, 2)).setTo(cv::Scalar::all(200));
            const auto out = simaai::llima::shortest_edge_crop(image, Crop { 5, 0.5, false });
            require(out.size() == cv::Size(10, 5), "crop: size");
            require(cv::countNonZero(out.reshape(1) != 200) == 0, "crop: the window");
        }
        {
            // Letterbox 2 x 4 to 4 x 4: black rows 0 and 3, the image in rows 1 and 2; no resize at edge 4.
            const auto image = pattern_image(2, 4);
            const auto out   = simaai::llima::shortest_edge_crop(image, Crop { 4, std::nullopt, true });
            require(out.size() == cv::Size(4, 4), "letterbox: size");
            require(cv::countNonZero(out.rowRange(0, 1).reshape(1)) == 0
                        && cv::countNonZero(out.rowRange(3, 4).reshape(1)) == 0,
                    "letterbox: black rows");
            require(cv::norm(out.rowRange(1, 3), image, cv::NORM_INF) == 0, "letterbox: centred image");
        }
    }

    cv::Mat pattern_gray(int height, int width)
    {
        cv::Mat image(height, width, CV_8UC1);
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                image.ptr<uint8_t>(y)[x] = static_cast<uint8_t>((x * 37 + y * 101 + (x * y) % 13) & 255);
            }
        }
        return image;
    }

    cv::Mat gray_row(const std::vector<uint8_t>& values)
    {
        cv::Mat row(1, static_cast<int>(values.size()), CV_8UC1);
        std::copy(values.begin(), values.end(), row.ptr<uint8_t>(0));
        return row;
    }

    // resize_area against OpenCV's INTER_AREA as computed on x86-64 (values and checksums recorded with
    // OpenCV 4.6 and 5.1, which agree), one value per case on every architecture.
    void test_resize_area()
    {
        using simaai::llima::resize_area;
        const auto one = [](const cv::Mat& image, cv::Size size) {
            return resize_area(image, size).ptr<uint8_t>(0)[0];
        };
        // Fractional 5 -> 3: weights 0.6, 0.4 | 0.2, 0.6, 0.2 | 0.4, 0.6 (FP32).
        const auto fractional = resize_area(gray_row({ 10, 200, 30, 250, 90 }), cv::Size(3, 1));
        require(fractional.at<uint8_t>(0, 0) == 86 && fractional.at<uint8_t>(0, 1) == 108
                    && fractional.at<uint8_t>(0, 2) == 154,
                "area fractional 5 -> 3");
        // Linear 3 -> 5: coefficients (2048, 0), (1365, 683), (2048, 0), (683, 1365), (2048, 0).
        const auto linear             = resize_area(gray_row({ 10, 200, 30 }), cv::Size(5, 1));
        const uint8_t linear_values[] = { 10, 73, 200, 87, 30 };
        for (int x = 0; x < 5; ++x) { require(linear.at<uint8_t>(0, x) == linear_values[x], "area linear 3 -> 5"); }
        // 2 x 2 rounds ties up in integers; other integer blocks round the FP32 product half to even.
        const auto block = [&](int w, int h, std::vector<uint8_t> values) {
            cv::Mat image(h, w, CV_8UC1, values.data());
            return one(image, cv::Size(1, 1));
        };
        require(block(2, 2, { 0, 0, 1, 1 }) == 1 && block(2, 2, { 2, 2, 3, 3 }) == 3, "area 2 x 2 ties round up");
        require(block(3, 2, { 0, 0, 0, 1, 1, 1 }) == 0 && block(3, 2, { 1, 1, 1, 2, 2, 2 }) == 2
                    && block(3, 2, { 2, 2, 2, 3, 3, 3 }) == 2,
                "area 3 x 2 rounds half to even");
        // Regime choice is OpenCV's double test: 96 -> 1 is an integer ratio, 98 -> 1 is not
        // (1 / fl(1 / 98) is not 98). Both rows sum to a half (144 / 96, 147 / 98); the integer rule
        // gives 2, the fractional sums give 1.
        std::vector<uint8_t> ninety_six(96, 0), ninety_eight(98, 0);
        std::fill(ninety_six.begin(), ninety_six.begin() + 24, 6);
        std::fill(ninety_eight.begin(), ninety_eight.begin() + 21, 7);
        require(one(gray_row(ninety_six), cv::Size(1, 1)) == 2, "area 96 -> 1 takes the integer rule");
        require(one(gray_row(ninety_eight), cv::Size(1, 1)) == 1, "area 98 -> 1 takes the fractional sums");
        // Linear upscale 5 x 3 -> 12 x 7 (Gray): the last source row is read twice.
        const auto last_rows               = resize_area(pattern_gray(3, 5), cv::Size(12, 7));
        const uint8_t last_rows_values[84] = { 0,   0,   22,  37,  44,  74,  74,  104, 111, 126, 148, 148, 0,   0,
                                               22,  37,  44,  74,  74,  104, 111, 126, 148, 148, 67,  67,  90,  105,
                                               112, 142, 142, 173, 180, 195, 218, 218, 101, 101, 124, 139, 147, 177,
                                               177, 207, 215, 230, 253, 253, 135, 135, 158, 173, 163, 126, 126, 156,
                                               164, 179, 203, 203, 202, 202, 225, 241, 198, 24,  24,  55,  63,  79,
                                               102, 102, 202, 202, 225, 241, 198, 24,  24,  55,  63,  79,  102, 102 };
        require(std::equal(last_rows_values, last_rows_values + 84, last_rows.ptr<uint8_t>(0)),
                "area linear last rows");
        // Checksums of OpenCV's bytes, one per regime and shape.
        struct Case
        {
            int height, width, channels, out_height, out_width;
            uint64_t hash;
        };
        const Case cases[] = {
            { 48, 64, 3, 17, 23, 0x47694542336811f0ULL }, // fractional
            { 9, 31, 1, 4, 12, 0xb39912d2f0da40cbULL },   // fractional, Gray
            { 5, 7, 3, 9, 11, 0xff8183c1e2604addULL },    // linear
            { 5, 13, 3, 11, 6, 0x95527ca9f2ecffcbULL },   // linear, x down and y up
            { 10, 16, 3, 5, 8, 0x4e9c541ef2d6e6aeULL },   // 2 x 2
            { 10, 12, 3, 5, 4, 0x315a53c68cf82109ULL },   // integer 3 x 2
        };
        for (const auto& c : cases)
        {
            const auto image = c.channels == 1 ? pattern_gray(c.height, c.width) : pattern_image(c.height, c.width);
            require(fnv1a(resize_area(image, cv::Size(c.out_width, c.out_height))) == c.hash,
                    "area " + std::to_string(c.height) + "x" + std::to_string(c.width) + "x"
                        + std::to_string(c.channels) + " -> " + std::to_string(c.out_height) + "x"
                        + std::to_string(c.out_width));
        }
    }

    // Resize-with-pad, bilinear: PyTorch's bytes (u / 255.0, interpolate(mode="bilinear", align_corners=False)
    // on x86-64 with AVX2 and several threads, padding with 0, then x * 2 - 1, BF16 nearest-even), the same on
    // every architecture: centred (LeRobot pi0.5) and left-top (LeRobot SmolVLA), down and up.
    void test_resize_with_pad_bilinear()
    {
        struct Case
        {
            int height, width, size;
            ImageProcessor::Padding padding;
            uint64_t hash;
        };
        const Case cases[] = {
            { 256, 256, 224, ImageProcessor::Padding::Center, 0x599161e0b885e8d9ULL },
            { 48, 64, 96, ImageProcessor::Padding::LeftTop, 0xb824a2b35564c188ULL },
            { 120, 90, 64, ImageProcessor::Padding::Center, 0x47a1daf10eb3f01eULL },
        };
        for (const auto& c : cases)
        {
            const auto cfg = config(c.size, c.size);
            ImageProcessor p(cfg, ImageProcessor::ResizeWithPad { c.padding }, cv::INTER_LINEAR, 1.0 / 255.0,
                             { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
            const auto hash = fnv1a(p.preprocess(pattern_image(c.height, c.width)));
            if (hash != c.hash) { std::cerr << "bilinear checksum 0x" << std::hex << hash << std::dec << '\n'; }
            require(hash == c.hash, "resize-with-pad bilinear " + std::to_string(c.height) + "x"
                                        + std::to_string(c.width) + " -> " + std::to_string(c.size));
        }
    }

    // The byte table equals the FP32 arithmetic it replaces on all 256 values of each channel, and the patch
    // writer puts each pixel where the encoders' layouts expect it.
    void test_byte_table_and_patches()
    {
        const std::vector<double> mean { 0.48145466, 0.4578275, 0.40821073 },
            deviation { 0.26862954, 0.26130258, 0.27577711 };
        const auto table           = simaai::llima::normalized_bf16_table(mean, deviation, 1.0 / 255.0);
        const auto inverse_rescale = static_cast<float>(1.0 / (1.0 / 255.0));
        for (int c = 0; c < 3; ++c)
        {
            const float centre = static_cast<float>(mean[c]) * inverse_rescale;
            const float spread = static_cast<float>(deviation[c]) * inverse_rescale;
            for (int v = 0; v < 256; ++v)
            {
                require(bits(table[c][v]) == bits(Eigen::bfloat16((static_cast<float>(v) - centre) / spread)),
                        "byte table value " + std::to_string(c) + "," + std::to_string(v));
            }
        }
        // With mean 0 and std = rescale the table maps v to v, so each output names its pixel. Pixel values are
        // (3 * (x + 7 * y) + c) % 256 on a 64 x 32 image.
        const auto identity =
            simaai::llima::normalized_bf16_table({ 0, 0, 0 }, { 1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0 }, 1.0 / 255.0);
        cv::Mat image(64, 32, CV_8UC3);
        const auto pixel = [](int y, int x, int c) {
            return static_cast<uint8_t>((3 * (x + 7 * y) + c) % 256);
        };
        for (int y = 0; y < 64; ++y)
        {
            for (int x = 0; x < 32; ++x)
            {
                for (int c = 0; c < 3; ++c) { image.ptr<uint8_t>(y)[3 * x + c] = pixel(y, x, c); }
            }
        }
        const auto value = [](Eigen::bfloat16 b) {
            return static_cast<int>(static_cast<float>(b));
        };
        using Layout = ImageProcessor::PatchLayout;
        std::vector<Eigen::bfloat16> qwen(64 * 32 * 3 * 2), patches(64 * 32 * 3);
        simaai::llima::write_patches(image, identity, { Layout::Qwen, 8, 2, 2 }, qwen.data());
        simaai::llima::write_patches(image, identity, { Layout::Lfm2Gemma4, 8, 1, 1 }, patches.data());
        // Sides that are not multiples of patch * merge, and the plain layout, are refused.
        const auto refused = [&](const cv::Mat& input, simaai::llima::PatchShape shape) {
            try
            {
                simaai::llima::write_patches(input, identity, shape, qwen.data());
            }
            catch (const std::invalid_argument&)
            {
                return true;
            }
            return false;
        };
        require(refused(image(cv::Rect(0, 0, 24, 64)), { Layout::Qwen, 8, 2, 2 }), "patches refuse a partial group");
        require(refused(image, { Layout::Plain, 8, 1, 1 }), "patches refuse the plain layout");
        for (int y = 0; y < 64; ++y)
        {
            for (int x = 0; x < 32; ++x)
            {
                for (int c = 0; c < 3; ++c)
                {
                    const int gy = y / 16, my = y / 8 % 2, py = y % 8, gx = x / 16, mx = x / 8 % 2, px = x % 8;
                    const size_t row = ((static_cast<size_t>(gy) * 2 + gx) * 2 + my) * 2 + mx;
                    for (int t = 0; t < 2; ++t)
                    {
                        const size_t column = ((static_cast<size_t>(c) * 2 + t) * 8 + py) * 8 + px;
                        require(value(qwen[row * 384 + column]) == pixel(y, x, c), "Qwen patch order");
                    }
                    const size_t patch = static_cast<size_t>(y / 8) * 4 + x / 8;
                    require(value(patches[((patch * 8 + py) * 8 + px) * 3 + c]) == pixel(y, x, c), "patch order");
                }
            }
        }
    }

    void test_resize_bicubic()
    {
        // Test vectors of the specification in CameraTransform.hpp, from torch and Pillow: one row of inputs,
        // each output's first input and integer weights, the outputs (both libraries give the same outputs
        // here). 4 -> 5 enlarges (weights 1.043269, -0.043269 for output 0); 8 -> 3 shrinks (the kernel
        // stretched by 8 / 3, so up to 8 taps).
        struct Vector
        {
            Rounding rounding;
            std::vector<uint8_t> in;
            int precision;
            std::vector<int> first;
            std::vector<std::vector<int32_t>> weights;
            std::vector<uint8_t> out;
        };
        const Vector vectors[] = {
            { Rounding::Torch,
              { 0, 100, 200, 50 },
              14,
              { 0, 0, 0, 1, 2 },
              { { 17093, -709 },
                { 4598, 12953, -1167 },
                { -1024, 9216, 9216, -1024 },
                { -1167, 12953, 4598 },
                { -709, 17093 } },
              { 0, 65, 166, 165, 44 } },
            { Rounding::Pillow,
              { 0, 100, 200, 50 },
              22,
              { 0, 0, 0, 1, 2 },
              { { 4375788, -181484 },
                { 1177170, 3316001, -298867 },
                { -262144, 2359296, 2359296, -262144 },
                { -298867, 3316001, 1177170 },
                { -181484, 4375788 } },
              { 0, 65, 166, 165, 44 } },
            { Rounding::Torch,
              { 0, 255, 0, 255, 40, 80, 160, 250 },
              16,
              { 0, 0, 1 },
              { { 21219, 26220, 17128, 4081, -1638, -1425, -48 },
                { -1776, 930, 11444, 22169, 22169, 11444, 930, -1776 },
                { -48, -1425, -1638, 4081, 17128, 26220, 21219 } },
              { 115, 113, 162 } },
            { Rounding::Pillow,
              { 0, 255, 0, 255, 40, 80, 160, 250 },
              22,
              { 0, 0, 1 },
              { { 1357984, 1678094, 1096189, 261175, -104842, -91194, -3102 },
                { -113649, 59548, 732425, 1418827, 1418827, 732425, 59548, -113649 },
                { -3102, -91194, -104842, 261175, 1096189, 1678094, 1357984 } },
              { 115, 113, 162 } },
        };
        for (const auto& v : vectors)
        {
            const int in   = static_cast<int>(v.in.size());
            const int out  = static_cast<int>(v.out.size());
            const auto tag = std::string(v.rounding == Rounding::Torch ? "torch " : "pillow ") + std::to_string(in)
                             + " -> " + std::to_string(out) + ": ";
            const auto pass = simaai::llima::bicubic_pass(in, out, v.rounding);
            require(pass.precision == v.precision && pass.first == v.first, tag + "precision and first inputs");
            for (int i = 0; i < out; ++i)
            {
                const auto* w = pass.weights.data() + static_cast<size_t>(i) * pass.taps;
                for (int j = 0; j < pass.taps; ++j)
                {
                    const auto want = j < static_cast<int>(v.weights[i].size()) ? v.weights[i][j] : 0;
                    require(w[j] == want, tag + "weight " + std::to_string(i) + "," + std::to_string(j));
                }
            }
            cv::Mat row(1, in, CV_8UC3);
            for (int x = 0; x < in; ++x) { row.at<cv::Vec3b>(0, x) = cv::Vec3b::all(v.in[x]); }
            const auto wide = simaai::llima::resize_bicubic(row, cv::Size(out, 1), v.rounding);
            const auto tall = simaai::llima::resize_bicubic(row.reshape(3, in), cv::Size(1, out), v.rounding);
            for (int x = 0; x < out; ++x)
            {
                require(wide.at<cv::Vec3b>(0, x) == cv::Vec3b::all(v.out[x]), tag + "column " + std::to_string(x));
                require(tall.at<cv::Vec3b>(x, 0) == cv::Vec3b::all(v.out[x]), tag + "row " + std::to_string(x));
            }
        }
        {
            // A constant image stays constant, up and down; the same size returns the input.
            const cv::Mat flat(9, 7, CV_8UC3, cv::Scalar(17, 128, 250));
            for (const auto size : { cv::Size(13, 4), cv::Size(3, 20) })
            {
                const auto out = simaai::llima::resize_bicubic(flat, size, Rounding::Torch);
                require(out.size() == size
                            && cv::norm(out, cv::Mat(size, CV_8UC3, cv::Scalar(17, 128, 250)), cv::NORM_INF) == 0,
                        "bicubic: constant");
            }
            const auto image = pattern_image(9, 7);
            require(cv::norm(simaai::llima::resize_bicubic(image, image.size(), Rounding::Pillow), image, cv::NORM_INF)
                        == 0,
                    "bicubic: same size");
        }
        // Checksums of torch.nn.functional.interpolate(mode="bicubic", antialias=True) on uint8 and of
        // PIL.Image.resize(BICUBIC), on pattern_image: up, down, and one direction only (torch 2.8 and Pillow
        // 12.3 on x86-64 with AVX2).
        struct Case
        {
            Rounding rounding;
            int height, width, out_height, out_width;
            uint64_t hash;
        };
        const Case cases[] = {
            { Rounding::Torch, 17, 23, 40, 31, 0x528c8674b976ae1fULL },
            { Rounding::Torch, 60, 40, 37, 25, 0x00f8b86490efeda7ULL },
            { Rounding::Torch, 30, 50, 30, 53, 0x8575c2a74458dbb0ULL },
            { Rounding::Pillow, 60, 40, 37, 25, 0xc9d57b8d46980b9aULL },
            { Rounding::Pillow, 64, 64, 60, 60, 0xfe2793491708df05ULL },
            { Rounding::Pillow, 17, 23, 40, 31, 0xfdc7f793287ccd69ULL },
        };
        for (const auto& c : cases)
        {
            const auto out = simaai::llima::resize_bicubic(pattern_image(c.height, c.width),
                                                           cv::Size(c.out_width, c.out_height), c.rounding);
            require(fnv1a(out) == c.hash, std::string(c.rounding == Rounding::Torch ? "torch" : "pillow") + " bicubic "
                                              + std::to_string(c.height) + "x" + std::to_string(c.width) + " -> "
                                              + std::to_string(c.out_height) + "x" + std::to_string(c.out_width));
        }
    }

    // The patch order is the same on one thread and on several; one processor fed frames of alternating sizes
    // (more geometries than its plan cache keeps) gives what a fresh processor gives for each frame.
    void test_patch_threads_and_plan_cache()
    {
        using Layout = ImageProcessor::PatchLayout;
        const auto identity =
            simaai::llima::normalized_bf16_table({ 0, 0, 0 }, { 1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0 }, 1.0 / 255.0);
        const cv::Mat image = pattern_image(256, 256);
        const int threads   = cv::getNumThreads();
        for (const simaai::llima::PatchShape shape : { simaai::llima::PatchShape { Layout::Qwen, 16, 2, 2 },
                                                       simaai::llima::PatchShape { Layout::Lfm2Gemma4, 16, 1, 1 } })
        {
            std::vector<Eigen::bfloat16> one(256 * 256 * 3 * 2), many(one.size());
            cv::setNumThreads(1);
            simaai::llima::write_patches(image, identity, shape, one.data());
            cv::setNumThreads(4);
            simaai::llima::write_patches(image, identity, shape, many.data());
            cv::setNumThreads(threads);
            require(fnv1a(one) == fnv1a(many), "patch order differs between 1 and 4 threads");
        }

        const auto cfg = patch_config("vlm-qwen3", 64, 96);
        const ImageProcessor::ShortestEdgeCrop crop { 64, 0.95, false };
        const auto make = [&] {
            return ImageProcessor(cfg, crop, Rounding::Torch, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
        };
        const std::vector<cv::Size> sizes { { 160, 120 }, { 85, 64 },   { 160, 120 }, { 200, 150 }, { 120, 90 },
                                            { 100, 75 },  { 300, 225 }, { 85, 64 },   { 160, 120 } };
        auto shared = make();
        for (const auto& size : sizes)
        {
            const cv::Mat frame = pattern_image(size.height, size.width);
            auto fresh          = make();
            require(fnv1a(shared.preprocess(frame)) == fnv1a(fresh.preprocess(frame)),
                    "a processor that has seen other frame sizes gives another output");
        }
    }

    // Requests share one processor's plan cache without a lock: threads calling it at once with different frame
    // sizes (more geometries than the cache keeps, so plans are added and dropped while others read) each get
    // what a fresh processor gives for their frame.
    void test_plan_cache_threads()
    {
        const auto cfg = patch_config("vlm-qwen3", 64, 96);
        const ImageProcessor::ShortestEdgeCrop crop { 64, 0.95, false };
        const auto make = [&] {
            return ImageProcessor(cfg, crop, Rounding::Torch, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
        };
        const std::vector<cv::Size> sizes { { 160, 120 }, { 85, 64 },   { 200, 150 }, { 120, 90 },
                                            { 100, 75 },  { 300, 225 }, { 96, 72 },   { 180, 135 } };
        std::vector<cv::Mat> frames;
        std::vector<uint64_t> want;
        for (const auto& size : sizes)
        {
            frames.push_back(pattern_image(size.height, size.width));
            auto fresh = make();
            want.push_back(fnv1a(fresh.preprocess(frames.back())));
        }
        // OpenCV's own workers off: these threads are the only concurrency, so a thread sanitizer (which cannot
        // see the uninstrumented OpenCV pool's synchronization) checks the cache alone.
        const int opencv_threads = cv::getNumThreads();
        cv::setNumThreads(0);
        auto shared              = make();
        constexpr size_t Threads = 4;
        constexpr size_t Rounds  = 6;
        std::array<size_t, Threads> wrong {};
        std::atomic<size_t> ready { 0 };
        std::vector<std::thread> workers;
        for (size_t t = 0; t < Threads; ++t)
        {
            workers.emplace_back([&, t] {
                ready.fetch_add(1);
                while (ready.load() < Threads) { std::this_thread::yield(); }
                for (size_t round = 0; round < Rounds; ++round)
                {
                    // Each thread walks the sizes from its own start, so the threads ask for different geometries.
                    const size_t i = (t * 2 + round) % sizes.size();
                    if (fnv1a(shared.preprocess(frames[i])) != want[i]) { ++wrong[t]; }
                }
            });
        }
        for (auto& worker : workers) { worker.join(); }
        cv::setNumThreads(opencv_threads);
        for (size_t t = 0; t < Threads; ++t)
        {
            require(wrong[t] == 0, "thread " + std::to_string(t) + ": " + std::to_string(wrong[t])
                                       + " outputs differ from a fresh processor's");
        }
    }

    void test_shortest_edge_crop_processor()
    {
        // The encoder steps: a 64 x 85 image (shortest edge already 64, no crop, so the transform keeps it)
        // -> torch bicubic to 64 x 96 -> normalize -> Qwen patches. Checksums of the BF16 cast of Hugging Face's
        // Qwen2VLImageProcessor pixel_values (grid 1 x 4 x 6) for that image with two normalizations, made with
        // transformers 5.27 and torch 2.8 on x86-64 with AVX2. Integer arithmetic: the same on every
        // architecture.
        const auto cfg = patch_config("vlm-qwen3", 64, 96);
        struct Case
        {
            std::vector<double> mean, std;
            uint64_t hash;
        };
        const Case cases[] = {
            { { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 }, 0xa585133273145c7fULL },
            { { 0.48145466, 0.4578275, 0.40821073 }, { 0.26862954, 0.26130258, 0.27577711 }, 0x1b9912e275b6a4fbULL },
        };
        for (const auto& c : cases)
        {
            ImageProcessor p(cfg, { 64, std::nullopt, false }, Rounding::Torch, 1.0 / 255.0, c.mean, c.std);
            const auto out = p.preprocess(pattern_image(64, 85));
            require(out.size() == 24 * 1536, "shortest_edge_crop processor: output size");
            require(fnv1a(out) == c.hash, "shortest_edge_crop processor: Hugging Face's values");
        }

        // The whole path: 120 x 160 -> shortest_edge_crop(64, 0.95) -> 64 x 85 -> the same steps. The checksum
        // is Hugging Face's for the image Python's transform (OpenCV's area resize on x86-64) makes, on every
        // architecture.
        const uint64_t whole_path = 0x6e3ef5a79ec65877ULL;
        const ImageProcessor::ShortestEdgeCrop crop { 64, 0.95, false };
        ImageProcessor p(cfg, crop, Rounding::Torch, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
        const auto hash = fnv1a(p.preprocess(pattern_image(120, 160)));
        if (hash != whole_path)
        {
            std::cerr << "shortest_edge_crop whole path: checksum 0x" << std::hex << hash << std::dec << '\n';
        }
        require(hash == whole_path, "shortest_edge_crop processor: whole path");

        const auto refused = [&](const VlmConfig& config, const ImageProcessor::ShortestEdgeCrop& transform) {
            try
            {
                ImageProcessor p(config, transform, Rounding::Torch, 1.0 / 255.0, { 0.5, 0.5, 0.5 }, { 0.5, 0.5, 0.5 });
            }
            catch (const std::invalid_argument&)
            {
                return true;
            }
            return false;
        };
        require(refused(config(64, 96), crop), "shortest_edge_crop refuses the plain layout");
        require(refused(cfg, { 64, 1.5, false }), "shortest_edge_crop refuses a crop fraction above 1");
        require(refused(cfg, { 0, std::nullopt, false }), "shortest_edge_crop refuses a zero shortest edge");
    }

    // One predicate: the patch layout decides the vision graph's input shape, for every layout.
    void test_encoder_input_shape()
    {
        using Layout = ImageProcessor::PatchLayout;
        auto plain   = config(224, 224);
        require(ImageProcessor::patch_layout(plain) == Layout::Plain
                    && ImageProcessor::encoder_input_shape(plain) == std::vector<uint32_t> { 224, 224, 3 },
                "plain: [height, width, 3]");
        const auto qwen = patch_config("vlm-qwen3_vl", 256, 352);
        require(ImageProcessor::patch_layout(qwen) == Layout::Qwen
                    && ImageProcessor::encoder_input_shape(qwen) == std::vector<uint32_t> { 352, 1536 },
                "Qwen: [patches, 2 x 16 x 16 x 3]");
        for (const char* type : { "vlm-lfm2", "vlm-gemma4" })
        {
            const auto lfm2 = patch_config(type, 256, 256);
            require(ImageProcessor::patch_layout(lfm2) == Layout::Lfm2Gemma4
                        && ImageProcessor::encoder_input_shape(lfm2) == std::vector<uint32_t> { 256, 1536 },
                    "LFM2-VL / Gemma 4: [patches, 2 x 16 x 16 x 3]");
        }
        // Eagle's SigLIP2 (GR00T N1.6): 252 x 252 in raster patches of 14, no merge, no temporal copy.
        auto eagle                        = config(252, 252);
        eagle.model_type                  = "vlm-eagle";
        eagle.vm_cfg->spatial_patch_size  = 14;
        eagle.vm_cfg->spatial_merge_size  = 0;
        eagle.vm_cfg->temporal_patch_size = 1;
        eagle.vm_cfg->num_spatial_patches = { 18, 18 };
        require(ImageProcessor::patch_layout(eagle) == Layout::Lfm2Gemma4
                    && ImageProcessor::encoder_input_shape(eagle) == std::vector<uint32_t> { 324, 588 },
                "Eagle: [324, 14 x 14 x 3] raster patches");
        ImageProcessor p(eagle, { 256, 0.95, true }, Rounding::Pillow, 1.0 / 255.0, { 0.5, 0.5, 0.5 },
                         { 0.5, 0.5, 0.5 });
        require(p.preprocess(pattern_image(256, 256)).size() == 324u * 588u, "Eagle: one camera's patches");
    }

    // The specification's loops (CameraTransform.hpp), one pass at a time, as the reference for the planned resize.
    cv::Mat bicubic_reference(const cv::Mat& image, cv::Size size, Rounding rounding)
    {
        const auto clamp = [](int32_t sum, int precision) {
            return static_cast<uint8_t>(std::clamp(sum >> precision, 0, 255));
        };
        cv::Mat out = image.clone();
        if (size.width != out.cols)
        {
            const auto pass = simaai::llima::bicubic_pass(out.cols, size.width, rounding);
            cv::Mat next(out.rows, size.width, CV_8UC3);
            for (int y = 0; y < out.rows; ++y)
            {
                for (int x = 0; x < size.width; ++x)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        int32_t sum = 1 << (pass.precision - 1);
                        for (int j = 0; j < pass.taps && pass.first[x] + j < out.cols; ++j)
                        {
                            sum += out.at<cv::Vec3b>(y, pass.first[x] + j)[c] * pass.weights[x * pass.taps + j];
                        }
                        next.at<cv::Vec3b>(y, x)[c] = clamp(sum, pass.precision);
                    }
                }
            }
            out = next;
        }
        if (size.height != out.rows)
        {
            const auto pass = simaai::llima::bicubic_pass(out.rows, size.height, rounding);
            cv::Mat next(size.height, out.cols, CV_8UC3);
            for (int y = 0; y < size.height; ++y)
            {
                for (int x = 0; x < out.cols; ++x)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        int32_t sum = 1 << (pass.precision - 1);
                        for (int j = 0; j < pass.taps && pass.first[y] + j < out.rows; ++j)
                        {
                            sum += out.at<cv::Vec3b>(pass.first[y] + j, x)[c] * pass.weights[y * pass.taps + j];
                        }
                        next.at<cv::Vec3b>(y, x)[c] = clamp(sum, pass.precision);
                    }
                }
            }
            out = next;
        }
        return out;
    }

    // The planned resize (vector column kernel where the weights fit int16, rows split over threads) equals the
    // specification byte for byte: random frames, odd sizes, down and up, both roundings, one and four threads.
    void test_resize_bicubic_plan()
    {
        std::mt19937 random(7);
        const std::vector<std::pair<cv::Size, cv::Size>> cases = {
            { { 896, 896 }, { 256, 256 } }, { { 897, 601 }, { 255, 256 } }, { { 33, 17 }, { 64, 40 } },
            { { 500, 333 }, { 224, 224 } }, { { 1000, 17 }, { 7, 5 } },     { { 9, 300 }, { 9, 31 } },
            { { 640, 480 }, { 640, 211 } }, { { 23, 23 }, { 8, 8 } },
        };
        const int threads = cv::getNumThreads();
        for (const auto& [source, target] : cases)
        {
            cv::Mat image(source, CV_8UC3);
            for (int y = 0; y < image.rows; ++y)
            {
                for (int x = 0; x < image.cols * 3; ++x) { image.ptr<uint8_t>(y)[x] = static_cast<uint8_t>(random()); }
            }
            for (const auto rounding : { Rounding::Torch, Rounding::Pillow })
            {
                const auto want = bicubic_reference(image, target, rounding);
                const auto plan = simaai::llima::bicubic_plan(source, target, rounding);
                for (const int n : { 1, 4 })
                {
                    cv::setNumThreads(n);
                    const auto got = simaai::llima::resize_bicubic(image, plan);
                    require(got.size() == target && cv::norm(got, want, cv::NORM_INF) == 0,
                            "planned bicubic " + std::to_string(source.width) + "x" + std::to_string(source.height)
                                + " -> " + std::to_string(target.width) + "x" + std::to_string(target.height)
                                + (rounding == Rounding::Torch ? " torch" : " pillow") + " threads "
                                + std::to_string(n));
                }
                cv::setNumThreads(threads);
                require(cv::norm(simaai::llima::resize_bicubic(image, target, rounding), want, cv::NORM_INF) == 0,
                        "bicubic by size equals the plan");
            }
        }
        require(simaai::llima::bicubic_plan({ 896, 896 }, { 256, 256 }, Rounding::Torch).column_taps_padded == 16,
                "torch weights fit int16: 15 taps padded to 16");
        cv::Mat wrong(10, 10, CV_8UC3);
        bool refused = false;
        try
        {
            (void) simaai::llima::resize_bicubic(wrong,
                                                 simaai::llima::bicubic_plan({ 11, 10 }, { 5, 5 }, Rounding::Torch));
        }
        catch (const std::invalid_argument&)
        {
            refused = true;
        }
        require(refused, "an image of another size than the plan's is refused");
    }

} // namespace

int main()
{
    try
    {
        test_padding();
        test_rounding_ties();
        test_normalization_form();
        test_checksums();
        test_shortest_edge_crop_sizes();
        test_shortest_edge_crop_pixels();
        test_resize_area();
        test_resize_with_pad_bilinear();
        test_byte_table_and_patches();
        test_resize_bicubic();
        test_resize_bicubic_plan();
        test_shortest_edge_crop_processor();
        test_patch_threads_and_plan_cache();
        test_plan_cache_threads();
        test_encoder_input_shape();
    }
    catch (const std::exception& error)
    {
        std::cerr << "IMAGE_PROCESSOR result=FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "IMAGE_PROCESSOR result=PASS\n";
    return 0;
}
