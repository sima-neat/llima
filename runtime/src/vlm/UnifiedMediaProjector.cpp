#include "vlm/UnifiedMediaProjector.hpp"
#include "ImageProcessor.hpp"
#include "vlm/AudioPreprocessing.hpp"

namespace simaai::llima
{
    UnifiedMediaProjector::UnifiedMediaProjector(const ModelResources<VlmConfig>& resources) : cfg_(resources.cfg)
    {
        const auto group = cfg_.pipeline_cfg.input_token_group_size;
        auto buffer      = [&](const std::string& name, size_t width, const std::string& dtype, bool align) {
            auto& result =
                buffers_.try_emplace(name, name, std::vector<size_t> { group, width }, dtype, align).first->second;
            result.allocate();
            return &result;
        };
        const bool quantized = cfg_.pipeline_cfg.quantize_embeddings;
        outputs_.push_back(buffer("media_embedding", cfg_.lm_cfg.hidden_size, quantized ? "int8" : "bfloat16", true));
        if (quantized) { outputs_.push_back(buffer("media_scale", 1, "bfloat16", true)); }

        auto load = [&](const std::vector<std::string>& names, std::vector<MlaBufferSlice> inputs) {
            if (names.size() != 1) { throw std::invalid_argument("Expected a single Unified media projector ELF"); }
            std::vector<MlaBufferSlice> outputs(outputs_.begin(), outputs_.end());
            auto model = std::make_unique<MlaModelWithBuffer>(resources.elf_dir / (names.front() + "_stage1_mla.elf"),
                                                              std::move(inputs), std::move(outputs));
            MlaModelWithBuffer::load_all_models(resources.elf_dir / names.front(), resources.files.get());
            return model;
        };
        if (cfg_.supports_image())
        {
            const auto& vision = cfg_.vm_cfg.value();
            const size_t side  = vision.spatial_patch_size * vision.spatial_merge_size;
            position_table_.resize(static_cast<size_t>(vision.num_position_embeddings) * 2 * vision.hidden_size);
            auto stream = resources.files->open_stream("devkit/vision_positions.bin");
            stream->read(reinterpret_cast<char*>(position_table_.data()),
                         position_table_.size() * sizeof(Eigen::bfloat16));
            if (!*stream) { throw std::runtime_error("Invalid Unified vision position table"); }
            image_model_ = load(cfg_.vision_model_name, { buffer("patches", side * side * 3, "bfloat16", false),
                                                          buffer("positions", vision.hidden_size, "bfloat16", true) });
        }
        if (cfg_.supports_audio())
        {
            audio_model_ =
                load(cfg_.audio_model_name, { buffer("pcm", cfg_.audio_cfg->samples_per_token, "bfloat16", false) });
        }
    }

    void UnifiedMediaProjector::project_image(const PreprocessedImage& image, const OutputMap& outputs)
    {
        project(MediaKind::Image, image.patches, image.positions, &outputs);
    }

    void UnifiedMediaProjector::project_audio(const AudioInput& audio, const OutputMap& outputs)
    {
        project(MediaKind::Audio, audio.features, {}, &outputs);
    }

    UnifiedMediaProjector::EncodedOutputs UnifiedMediaProjector::encode_image(const PreprocessedImage& image)
    {
        return project(MediaKind::Image, image.patches, image.positions, nullptr);
    }

    UnifiedMediaProjector::EncodedOutputs UnifiedMediaProjector::project(MediaKind kind,
                                                                         std::span<const Eigen::bfloat16> features,
                                                                         std::span<const uint16_t> positions,
                                                                         const OutputMap* destinations)
    {
        const bool image   = kind == MediaKind::Image;
        auto& input        = buffers_.at(image ? "patches" : "pcm");
        const auto width   = input.get_shape().back();
        const size_t group = cfg_.pipeline_cfg.input_token_group_size;
        const size_t rows  = destinations ? destinations->at(0).get_buf_shapes()->front() : positions.size() / 2;
        if (features.size() != rows * width || (image && positions.size() != 2 * rows))
        {
            throw std::invalid_argument("Unified media rows do not match the prompt");
        }

        EncodedOutputs encoded;
        if (!destinations) { encoded.resize(outputs_.size()); }
        for (size_t row = 0; row < rows; row += group)
        {
            const size_t valid = std::min(group, rows - row);
            // The projector operates independently on each row. The unused tail never enters the prompt.
            const auto chunk = features.subspan(row * width, valid * width);
            input.upload_raw(chunk.data(), 0, chunk.size_bytes());
            if (image)
            {
                auto& buffer      = buffers_.at("positions");
                const auto hidden = buffer.get_shape().back();
                std::vector<Eigen::bfloat16> embedding(group * hidden);
                for (size_t i = 0; i < valid; ++i)
                {
                    const size_t x = positions[2 * (row + i)], y = positions[2 * (row + i) + 1];
                    if (std::max(x, y) >= cfg_.vm_cfg->num_position_embeddings)
                    {
                        throw std::invalid_argument("Image position exceeds the Unified position table");
                    }
                    for (size_t c = 0; c < hidden; ++c)
                    {
                        const float horizontal    = static_cast<float>(position_table_[2 * x * hidden + c]);
                        const float vertical      = static_cast<float>(position_table_[(2 * y + 1) * hidden + c]);
                        embedding[i * hidden + c] = Eigen::bfloat16(horizontal + vertical);
                    }
                }
                buffer.upload(embedding.data());
            }
            (image ? image_model_ : audio_model_)->run();
            for (uint8_t port = 0; port < outputs_.size(); ++port)
            {
                auto& output        = *outputs_[port];
                const size_t stride = output.get_allocation_size() / group;
                const size_t bytes  = valid * stride;
                output.invalidate_cache(0, bytes);
                const auto* data = static_cast<const std::byte*>(output.get_virtual_addr());
                if (destinations)
                {
                    const auto& dst = destinations->at(port);
                    dst.get_buf_ptr()->upload_raw(data, dst.get_byte_offset() + row * stride, bytes);
                }
                else { encoded[port].insert(encoded[port].end(), data, data + bytes); }
            }
        }
        return encoded;
    }
} // namespace simaai::llima
