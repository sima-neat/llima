#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>

#include "EigenTypes.hpp"
#include "ImageProcessor.hpp"
#include "vlm/CameraTransform.hpp"


namespace simaai::llima
{


    uint16_t convert_to_bfloat16(float data)
    {
        uint32_t u    = std::bit_cast<uint32_t>(data);
        uint32_t bias = 0x7FFF + ((u >> 16) & 1);
        u += bias;
        return static_cast<uint16_t>(u >> 16);
    }


    ImageProcessor::ImageProcessor(const VlmConfig& vlm_cfg,
                                   bool do_pad_to_square,
                                   bool do_center_crop,
                                   cv::InterpolationFlags interpolation,
                                   double rescale_factor,
                                   std::vector<double> image_mean,
                                   std::vector<double> image_std) :
        vlm_cfg_(vlm_cfg), target_height_(vlm_cfg_.vm_cfg.value().image_sizes[0]),
        target_width_(vlm_cfg_.vm_cfg.value().image_sizes[1]), do_pad_to_square_(do_pad_to_square),
        do_center_crop_(do_center_crop), interpolation_(interpolation), rescale_factor_(rescale_factor),
        image_mean_(std::move(image_mean)), image_std_(std::move(image_std))
    {
        if (do_pad_to_square_) { assert(target_height_ == target_width_); }
        if (do_center_crop_) { assert(target_height_ == target_width_); }
    }


    ImageProcessor::ImageProcessor(const VlmConfig& vlm_cfg,
                                   ResizeWithPad resize,
                                   cv::InterpolationFlags interpolation,
                                   double rescale_factor,
                                   std::vector<double> image_mean,
                                   std::vector<double> image_std) :
        ImageProcessor(vlm_cfg,
                       false,
                       false,
                       interpolation,
                       rescale_factor,
                       std::move(image_mean),
                       std::move(image_std))
    {
        resize_with_pad_ = resize;
    }


    ImageProcessor::ImageProcessor(const VlmConfig& vlm_cfg,
                                   ShortestEdgeCrop transform,
                                   BicubicRounding encoder_resize,
                                   double rescale_factor,
                                   std::vector<double> image_mean,
                                   std::vector<double> image_std) :
        ImageProcessor(vlm_cfg,
                       false,
                       false,
                       cv::INTER_AREA,
                       rescale_factor,
                       std::move(image_mean),
                       std::move(image_std))
    {
        if (patch_layout() == PatchLayout::Plain)
        {
            throw std::invalid_argument(
                fmt::format("ImageProcessor: shortest_edge_crop needs a patchified encoder; {} takes plain pixels",
                            vlm_cfg_.model_type));
        }
        if (transform.shortest_edge == 0
            || (transform.crop_fraction && !(*transform.crop_fraction > 0.0 && *transform.crop_fraction <= 1.0)))
        {
            throw std::invalid_argument("ImageProcessor: shortest_edge_crop needs shortest_edge > 0 and "
                                        "crop_fraction in (0, 1]");
        }
        if (image_mean_.size() != 3 || image_std_.size() != 3)
        {
            throw std::invalid_argument("ImageProcessor: shortest_edge_crop needs 3 means and 3 standard deviations");
        }
        shortest_edge_crop_ = transform;
        byte_table_         = normalized_bf16_table(image_mean_, image_std_, rescale_factor_);
        encoder_resize_     = encoder_resize;
    }


    std::vector<Eigen::bfloat16> ImageProcessor::preprocess(const std::filesystem::path& image_path)
    {
        if (image_path.extension() == ".bin")
        {
            // Image is already preprocessed. Implicit assumption from the .bin extension.
            auto file_size = std::filesystem::file_size(image_path);
            std::vector<Eigen::bfloat16> image(file_size / 2);
            std::ifstream ifs(image_path, std::ios::binary);
            ifs.read(reinterpret_cast<char*>(image.data()), file_size);
            ifs.close();
            return image;
        }
        else
        {
            // Read image from file.
            auto image = cv::imread(image_path, cv::IMREAD_COLOR);

            // Convert from BGR (default) to RGB.
            image = convert_to_rgb(std::move(image));

            // Preprocess.
            return preprocess_image(std::move(image));
        }
    }


    std::vector<Eigen::bfloat16> ImageProcessor::preprocess(const std::vector<uint8_t>& image_bytes)
    {
        // Decode the image from bytes.
        auto image = cv::imdecode(image_bytes, cv::IMREAD_COLOR);

        // Convert from BGR (default) to RGB.
        image = convert_to_rgb(std::move(image));

        // Preprocess.
        return preprocess_image(std::move(image));
    }


    std::vector<Eigen::bfloat16> ImageProcessor::preprocess(const cv::Mat& rgb_image)
    {
        if (rgb_image.type() != CV_8UC3)
        {
            throw std::runtime_error("ImageProcessor::preprocess requires CV_8UC3 RGB input");
        }

        // Every step writes a new Mat, so the caller's pixels are read without a copy.
        return preprocess_image(rgb_image);
    }


    std::vector<Eigen::bfloat16> ImageProcessor::preprocess_image(const cv::Mat& source)
    {
        std::vector<Eigen::bfloat16> cast_image;
        if (patch_layout() == PatchLayout::Plain)
        {
            cast_image =
                resize_with_pad_ ? resize_with_pad_and_cast(source) : normalize_and_cast(resize_and_scale(source));
        }
        else if (shortest_edge_crop_) { cast_image = shortest_edge_crop_patches(source); }
        else
        {
            // Both paths read `source` and return a new scaled float image at the encoder size.
            cv::Mat image = resize_with_pad_ ? resize_with_pad(source) : resize_and_scale(source);

            // Normalize.
            cv::Mat transform_mat =
                (cv::Mat_<float>(3, 4) << 1.0 / image_std_[0], 0, 0, -image_mean_[0] / image_std_[0], 0,
                 1.0 / image_std_[1], 0, -image_mean_[1] / image_std_[1], 0, 0, 1.0 / image_std_[2],
                 -image_mean_[2] / image_std_[2]);
            cv::transform(image, image, transform_mat);

            // Cast to bfloat16 and patchify.
            cast_image = cast_and_patchify(image);
        }

        // Save the preprocessed images.
        if (s_do_save_preprocessed_images)
        {
            std::filesystem::create_directories(s_save_image_dir);
            auto num_files = count_regular_files(s_save_image_dir);
            auto file_name = s_save_image_dir / fmt::format("image{}.bin", num_files);
            std::ofstream ofs(file_name, std::ios::binary);
            ofs.write(reinterpret_cast<char*>(cast_image.data()), cast_image.size() * 2);
            ofs.close();
        }
        return cast_image;
    }


    cv::Mat ImageProcessor::resize_and_scale(const cv::Mat& source)
    {
        const cv::Mat image = do_pad_to_square_ ? pad_to_square(source) : source;

        int resize_height, resize_width;
        if (do_center_crop_)
        {
            auto orig_height = image.rows;
            auto orig_width  = image.cols;
            if (orig_height < orig_width)
            {
                resize_height = target_height_;
                resize_width  = static_cast<int>(static_cast<double>(orig_width * target_height_) / orig_height);
            }
            else
            {
                resize_width  = target_width_;
                resize_height = static_cast<int>(static_cast<double>(orig_height * target_width_) / orig_width);
            }
        }
        else
        {
            resize_height = target_height_;
            resize_width  = target_width_;
        }

        // Note that the opencv resize is not using the same algorithm as PIL's resize used in the
        // transformers python library. It is expected that the outputs are not matching.
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(resize_width, resize_height), 0, 0, interpolation_);

        if (do_center_crop_)
        {
            int top  = (resized.rows - target_height_) / 2;
            int left = (resized.cols - target_width_) / 2;
            resized  = resized(cv::Rect(left, top, target_width_, target_height_));
        }

        cv::Mat scaled;
        resized.convertTo(scaled, CV_32FC3, rescale_factor_);
        return scaled;
    }


    std::vector<Eigen::bfloat16> ImageProcessor::shortest_edge_crop_patches(const cv::Mat& source) const
    {
        const cv::Mat transformed = shortest_edge_crop(source, *shortest_edge_crop_);
        const cv::Size target(static_cast<int>(target_width_), static_cast<int>(target_height_));
        std::shared_ptr<const BicubicPlan> plan;
        const auto plans = std::atomic_load(&encoder_plans_);
        if (plans)
        {
            for (const auto& entry : plans->entries)
            {
                if (entry->source == transformed.size()) { plan = entry; }
            }
        }
        if (!plan)
        {
            // A new geometry: its plan goes first; a request racing on the same geometry may build it twice,
            // the last store wins and both plans are equal.
            plan = std::make_shared<const BicubicPlan>(bicubic_plan(transformed.size(), target, encoder_resize_));
            auto extended = std::make_shared<BicubicPlans>();
            extended->entries.push_back(plan);
            for (size_t i = 0;
                 plans && i < plans->entries.size() && extended->entries.size() < BicubicPlans::MaxEntries; ++i)
            {
                extended->entries.push_back(plans->entries[i]);
            }
            std::atomic_store(&encoder_plans_, std::shared_ptr<const BicubicPlans>(std::move(extended)));
        }
        const cv::Mat resized = resize_bicubic(transformed, *plan);
        // Normalize and cast through the byte table, written straight in the encoder's patch order.
        const auto& vm_cfg = vlm_cfg_.vm_cfg.value();
        PatchShape shape;
        shape.layout   = patch_layout();
        shape.patch    = vm_cfg.spatial_patch_size;
        shape.merge    = vm_cfg.spatial_merge_size;
        shape.temporal = vm_cfg.temporal_patch_size;
        std::vector<Eigen::bfloat16> out(resized.total() * 3
                                         * (shape.layout == PatchLayout::Qwen ? shape.temporal : 1));
        write_patches(resized, byte_table_, shape, out.data());
        return out;
    }


    cv::Mat ImageProcessor::resize_with_pad(const cv::Mat& image) const
    {
        // Resize in float like torch.nn.functional.interpolate, not in uint8.
        cv::Mat scaled;
        image.convertTo(scaled, CV_32FC3, rescale_factor_);
        const auto height = static_cast<int>(target_height_);
        const auto width  = static_cast<int>(target_width_);
        const double ratio =
            std::max(static_cast<double>(image.cols) / width, static_cast<double>(image.rows) / height);
        const int resized_height = static_cast<int>(image.rows / ratio);
        const int resized_width  = static_cast<int>(image.cols / ratio);
        if (resized_height != image.rows || resized_width != image.cols)
        {
            cv::Mat resized;
            cv::resize(scaled, resized, cv::Size(resized_width, resized_height), 0, 0, interpolation_);
            scaled = cv::min(cv::max(resized, 0.0), 1.0);
        }
        if (resized_height == height && resized_width == width) { return scaled; }

        const bool left_top = resize_with_pad_->padding == Padding::LeftTop;
        const int top       = left_top ? height - resized_height : (height - resized_height) / 2;
        const int left      = left_top ? width - resized_width : (width - resized_width) / 2;
        cv::Mat padded(height, width, CV_32FC3, cv::Scalar::all(0.0));
        scaled.copyTo(padded(cv::Rect(left, top, resized_width, resized_height)));
        return padded;
    }


    namespace
    {
        // Per channel, what cv::transform does with a diagonal 3x4 float matrix: m[c][c] * x + m[c][3] in
        // float, multiply then add (no fused multiply-add), then Eigen's BF16 cast (round to nearest even).
        // Branch-free so the compiler vectorizes it: 3x faster on the A65 than OpenCV's and Eigen's
        // separate passes (5.7 against 17.7 ms for a 512 x 512 image).
        struct ChannelAffine
        {
            std::array<float, 3> scale;
            std::array<float, 3> offset;

            ChannelAffine(const std::vector<double>& mean, const std::vector<double>& std)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    scale[c]  = static_cast<float>(1.0 / std[c]);
                    offset[c] = static_cast<float>(-mean[c] / std[c]);
                }
            }
        };

        inline uint16_t round_to_bf16(float value)
        {
            // The inputs are finite: Eigen's NaN branch is not needed.
            const auto bits = std::bit_cast<uint32_t>(value);
            return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }

        // `pixels` RGB float pixels to BF16; with T_Clip, first cv::min(cv::max(x, 0), 1).
        // Exactness needs the multiply and the add rounded separately. GCC honours the attribute below;
        // another compiler may ignore it and fuse them into one FMA, which changes low bits:
        // ImageProcessorTest pins the output bytes and catches that.
        template <bool T_Clip>
        __attribute__((optimize("fp-contract=off"))) void
        affine_row(const float* __restrict src, uint16_t* __restrict dst, size_t pixels, const ChannelAffine& affine)
        {
            const float s0 = affine.scale[0], s1 = affine.scale[1], s2 = affine.scale[2];
            const float o0 = affine.offset[0], o1 = affine.offset[1], o2 = affine.offset[2];
            const auto clip = [](float x) {
                return T_Clip ? (x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f) : x;
            };
            for (size_t i = 0; i < pixels; ++i)
            {
                const float a  = clip(src[3 * i]) * s0;
                const float b  = clip(src[3 * i + 1]) * s1;
                const float c  = clip(src[3 * i + 2]) * s2;
                dst[3 * i]     = round_to_bf16(a + o0);
                dst[3 * i + 1] = round_to_bf16(b + o1);
                dst[3 * i + 2] = round_to_bf16(c + o2);
            }
        }

        // Per channel (x - mean) / std in FP32, one subtraction and one division, as LeRobot normalizes a
        // camera image and as a Preproc request states it (CameraStep::mean, divisor). When every std is a
        // power of two, 1 / std and -mean / std are exact, so x * (1 / std) + (-mean / std), rounded once after
        // the exact product, gives the same bits; that form is about twice as fast as a division on the A65.
        struct ChannelNormalize
        {
            std::array<float, 3> mean;
            std::array<float, 3> std;
            std::optional<ChannelAffine> exact_affine;

            ChannelNormalize(const std::vector<double>& mean_values, const std::vector<double>& std_values)
            {
                bool powers_of_two = true;
                for (size_t c = 0; c < 3; ++c)
                {
                    mean[c]       = static_cast<float>(mean_values[c]);
                    std[c]        = static_cast<float>(std_values[c]);
                    int exponent  = 0;
                    powers_of_two = powers_of_two && std::frexp(std[c], &exponent) == 0.5f
                                    && static_cast<double>(std[c]) == std_values[c]
                                    && static_cast<double>(mean[c]) == mean_values[c];
                }
                if (powers_of_two) { exact_affine.emplace(mean_values, std_values); }
            }
        };

        // `pixels` RGB float pixels to BF16 through ChannelNormalize; with T_Clip, first clamped to [0, 1].
        template <bool T_Clip>
        void
        normalize_row(const float* __restrict src, uint16_t* __restrict dst, size_t pixels, const ChannelNormalize& n)
        {
            if (n.exact_affine)
            {
                affine_row<T_Clip>(src, dst, pixels, *n.exact_affine);
                return;
            }
            const float m0 = n.mean[0], m1 = n.mean[1], m2 = n.mean[2];
            const float s0 = n.std[0], s1 = n.std[1], s2 = n.std[2];
            const auto clip = [](float x) {
                return T_Clip ? (x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f) : x;
            };
            for (size_t i = 0; i < pixels; ++i)
            {
                dst[3 * i]     = round_to_bf16((clip(src[3 * i]) - m0) / s0);
                dst[3 * i + 1] = round_to_bf16((clip(src[3 * i + 1]) - m1) / s1);
                dst[3 * i + 2] = round_to_bf16((clip(src[3 * i + 2]) - m2) / s2);
            }
        }
    } // namespace


    ImageProcessor::PatchLayout ImageProcessor::patch_layout(const VlmConfig& vlm_cfg)
    {
        if (vlm_cfg.model_type.starts_with("vlm-lfm2") || vlm_cfg.model_type.starts_with("vlm-gemma4")
            || vlm_cfg.model_type == "vlm-eagle")
        {
            return PatchLayout::Lfm2Gemma4;
        }

        if (vlm_cfg.model_type.starts_with("vlm-qwen")) { return PatchLayout::Qwen; }
        return PatchLayout::Plain;
    }


    std::vector<uint32_t> ImageProcessor::encoder_input_shape(const VlmConfig& vlm_cfg)
    {
        const auto& vm = vlm_cfg.vm_cfg.value();
        if (patch_layout(vlm_cfg) == PatchLayout::Plain) { return { vm.image_sizes[0], vm.image_sizes[1], 3 }; }
        // In Hugging Face the patchify step is the image preprocessor's, not the model's.
        const uint32_t features = 3u * vm.temporal_patch_size * vm.spatial_patch_size * vm.spatial_patch_size;
        const uint32_t patches =
            static_cast<uint32_t>(vm.num_spatial_patches[0]) * vm.num_spatial_patches[1] + (vm.cls_embed ? 1u : 0u);
        return { patches, features };
    }


    std::vector<Eigen::bfloat16> ImageProcessor::normalize_and_cast(const cv::Mat& image) const
    {
        const ChannelAffine affine(image_mean_, image_std_);
        std::vector<Eigen::bfloat16> out(image.total() * 3);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (int y = 0; y < image.rows; ++y)
        {
            affine_row<false>(image.ptr<float>(y), dst + static_cast<size_t>(y) * image.cols * 3, image.cols, affine);
        }
        return out;
    }


    std::vector<Eigen::bfloat16> ImageProcessor::resize_with_pad_and_cast(const cv::Mat& source) const
    {
        // resize_with_pad, then normalize and cast, with the clip, the padding and the cast in one pass.
        const auto height        = static_cast<int>(target_height_);
        const auto width         = static_cast<int>(target_width_);
        const cv::Rect placement = resize_with_pad_placement(source.size(), cv::Size(width, height),
                                                             resize_with_pad_->padding == Padding::LeftTop);
        const int resized_height = placement.height;
        const int resized_width  = placement.width;
        const bool resize        = resized_height != source.rows || resized_width != source.cols;
        cv::Mat resized;
        if (interpolation_ == cv::INTER_LINEAR)
        {
            // LeRobot's u / 255.0 and PyTorch's FP32 bilinear, exactly (CameraTransform.hpp). The factor is the
            // contract's double 1/255, so float(1.0 / factor) is exactly 255; a factor written with fewer than
            // eight significant digits would give another divisor.
            const auto divisor = static_cast<float>(1.0 / rescale_factor_);
            resized            = resize_bilinear_fp32(source, cv::Size(resized_width, resized_height), divisor);
        }
        else
        {
            cv::Mat scaled;
            source.convertTo(scaled, CV_32FC3, rescale_factor_);
            resized = scaled;
            if (resize) { cv::resize(scaled, resized, cv::Size(resized_width, resized_height), 0, 0, interpolation_); }
        }
        const int top  = placement.y;
        const int left = placement.x;

        const ChannelNormalize normalize(image_mean_, image_std_);
        std::array<uint16_t, 3> padding;
        for (size_t c = 0; c < 3; ++c) { padding[c] = round_to_bf16((0.0f - normalize.mean[c]) / normalize.std[c]); }
        std::vector<Eigen::bfloat16> out(static_cast<size_t>(height) * width * 3);
        auto* dst      = reinterpret_cast<uint16_t*>(out.data());
        const auto pad = [&](uint16_t* at, int pixels) {
            for (int x = 0; x < pixels; ++x) { std::copy(padding.begin(), padding.end(), at + 3 * x); }
        };
        for (int y = 0; y < height; ++y)
        {
            auto* row = dst + static_cast<size_t>(y) * width * 3;
            if (y < top || y >= top + resized_height)
            {
                pad(row, width);
                continue;
            }
            pad(row, left);
            const float* src = resized.ptr<float>(y - top);
            if (resize) { normalize_row<true>(src, row + 3 * left, resized_width, normalize); }
            else { normalize_row<false>(src, row + 3 * left, resized_width, normalize); }
            pad(row + 3 * (left + resized_width), width - left - resized_width);
        }
        return out;
    }


    cv::Mat ImageProcessor::convert_to_rgb(cv::Mat image)
    {
        if (image.empty()) { throw std::invalid_argument("Could not decode image attachment"); }
        if (image.channels() == 1) { cv::cvtColor(image, image, cv::COLOR_GRAY2RGB); }
        else if (image.channels() == 4) { cv::cvtColor(image, image, cv::COLOR_BGRA2RGB); }
        else
        {
            assert(image.channels() == 3);
            cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        }
        return image;
    }


    cv::Mat ImageProcessor::pad_to_square(const cv::Mat& image)
    {
        auto orig_height = image.rows;
        auto orig_width  = image.cols;

        if (orig_height == orig_width) { return image; }

        cv::Scalar background_color(static_cast<uint8_t>(image_mean_[0] * 255),
                                    static_cast<uint8_t>(image_mean_[1] * 255),
                                    static_cast<uint8_t>(image_mean_[2] * 255));
        auto max_dim = std::max(orig_height, orig_width);
        cv::Mat result(max_dim, max_dim, image.type(), background_color);
        if (orig_width > orig_height)
        {
            image.copyTo(result(cv::Rect(0, (max_dim - orig_height) / 2, orig_width, orig_height)));
        }
        else { image.copyTo(result(cv::Rect((max_dim - orig_width) / 2, 0, orig_width, orig_height))); }
        return result;
    }


    std::vector<Eigen::bfloat16> ImageProcessor::cast_and_patchify(const cv::Mat& image)
    {
        switch (patch_layout())
        {
            case PatchLayout::Lfm2Gemma4: return cast_and_patchify_lfm2_gemma4(image);
            case PatchLayout::Qwen: return cast_and_patchify_qwen(image);
            case PatchLayout::Plain: break;
        }
        throw std::logic_error("The plain layout is cast by normalize_and_cast");
    }


    std::vector<Eigen::bfloat16> ImageProcessor::cast_and_patchify_lfm2_gemma4(const cv::Mat& image)
    {
        // Prepare parameters.
        const auto& vm_cfg                    = vlm_cfg_.vm_cfg.value();
        const Eigen::Index channel            = 3;
        const Eigen::Index spatial_patch_size = vm_cfg.spatial_patch_size;
        const Eigen::Index num_patches_height = vm_cfg.num_spatial_patches[0];
        const Eigen::Index num_patches_width  = vm_cfg.num_spatial_patches[1];

        // Create the output tensor.
        std::vector<Eigen::bfloat16> patched_tensor(image.total() * image.channels());

        // Map the tensors to Eigen types.
        Eigen::TensorMap<Tensor3Df> image_tensor_map(reinterpret_cast<float*>(image.data), target_height_,
                                                     target_width_, channel);
        Eigen::TensorMap<Tensor5Dbf> patched_tensor_map(patched_tensor.data(), num_patches_height, num_patches_width,
                                                        spatial_patch_size, spatial_patch_size, channel);

        // Reshape dimensions.
        Eigen::array<Eigen::Index, 5> reshape_dims = { num_patches_height, spatial_patch_size, num_patches_width,
                                                       spatial_patch_size, channel };

        // Transpose axes.
        Eigen::array<Eigen::Index, 5> transpose_axes = { 0, 2, 1, 3, 4 };

        // Reshape and transpose.
        patched_tensor_map.device(get_eigen_device()) =
            (image_tensor_map.cast<Eigen::bfloat16>().reshape(reshape_dims).shuffle(transpose_axes));
        return patched_tensor;
    }


    std::vector<Eigen::bfloat16> ImageProcessor::cast_and_patchify_qwen(const cv::Mat& image)
    {
        // Prepare parameters.
        const auto& vm_cfg                     = vlm_cfg_.vm_cfg.value();
        const Eigen::Index channel             = 3;
        const Eigen::Index temporal_patch_size = vm_cfg.temporal_patch_size;
        const Eigen::Index spatial_patch_size  = vm_cfg.spatial_patch_size;
        const Eigen::Index spatial_merge_size  = vm_cfg.spatial_merge_size;
        const Eigen::Index num_grids_t         = 1;
        const Eigen::Index num_grids_h         = vm_cfg.num_spatial_patches[0] / vm_cfg.spatial_merge_size;
        const Eigen::Index num_grids_w         = vm_cfg.num_spatial_patches[1] / vm_cfg.spatial_merge_size;

        // Create the output tensor.
        std::vector<Eigen::bfloat16> patched_tensor(image.total() * image.channels() * temporal_patch_size);

        // Map the tensors to Eigen types.
        Eigen::TensorMap<Tensor3Df> image_tensor_map(reinterpret_cast<float*>(image.data), target_height_,
                                                     target_width_, channel);
        Eigen::TensorMap<Tensor9Dbf> patched_tensor_map(patched_tensor.data(), num_grids_t, num_grids_h, num_grids_w,
                                                        spatial_merge_size, spatial_merge_size, channel,
                                                        temporal_patch_size, spatial_patch_size, spatial_patch_size);

        // Reshape dimensions.
        Eigen::array<Eigen::Index, 9> reshape_dims = { 1,
                                                       1,
                                                       num_grids_h,
                                                       spatial_merge_size,
                                                       spatial_patch_size,
                                                       num_grids_w,
                                                       spatial_merge_size,
                                                       spatial_patch_size,
                                                       channel };

        // Transpose axes.
        Eigen::array<Eigen::Index, 9> transpose_axes = { 0, 2, 5, 3, 6, 8, 1, 4, 7 };

        // Broadcast dimensions.
        Eigen::array<Eigen::Index, 9> broadcast_dims = { 1, 1, 1, 1, 1, 1, temporal_patch_size, 1, 1 };

        // Reshape and transpose.
        patched_tensor_map.device(get_eigen_device()) = (image_tensor_map.cast<Eigen::bfloat16>()
                                                             .reshape(reshape_dims)
                                                             .shuffle(transpose_axes)
                                                             .eval()
                                                             .broadcast(broadcast_dims));
        return patched_tensor;
    }


} // namespace simaai::llima
