#include "vlm/UnifiedMediaProjector.hpp"
#include "vlm/VlmHelper.hpp"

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

    std::vector<std::vector<std::byte>> UnifiedMediaProjector::encode_image(const PreprocessedImage& image)
    {
        std::vector<std::vector<std::byte>> outputs(outputs_.size());
        project(MediaKind::Image, image.patches, image.positions, 0, image.positions.size() / 2,
                [&](size_t port, size_t, std::span<const std::byte> bytes) {
                    auto& output = outputs.at(port);
                    output.insert(output.end(), bytes.begin(), bytes.end());
                });
        return outputs;
    }

    void UnifiedMediaProjector::fill_rows(const PreprocessedChat& prompt,
                                          const MediaSpan& span,
                                          size_t first_row,
                                          const std::vector<std::vector<std::byte>>* cached_image,
                                          const MlaBufferSlice& embeddings,
                                          const MlaBufferSlice* scales)
    {
        const size_t rows = embeddings.get_buf_shapes()->front();
        const auto write  = [&](size_t port, size_t offset, std::span<const std::byte> bytes) {
            const auto& dst = port == 0 ? embeddings : *scales;
            dst.get_buf_ptr()->upload_raw(bytes.data(), dst.get_byte_offset() + offset, bytes.size());
        };
        if (cached_image)
        {
            for (size_t port = 0; port < cached_image->size(); ++port)
            {
                const auto bytes    = std::span(cached_image->at(port));
                const size_t stride = bytes.size() / (span.end - span.begin);
                write(port, 0, bytes.subspan(first_row * stride, rows * stride));
            }
        }
        else if (span.kind == MediaKind::Audio)
        {
            project(span.kind, prompt.audio_tensors.at(span.attachment_index).features, {}, first_row, rows, write);
        }
        else
        {
            const auto& image = prompt.image_tensors.at(span.attachment_index);
            project(span.kind, image.patches, image.positions, first_row, rows, write);
        }
    }

    void UnifiedMediaProjector::project(MediaKind kind,
                                        std::span<const Eigen::bfloat16> features,
                                        std::span<const uint16_t> positions,
                                        size_t first_row,
                                        size_t row_count,
                                        const WriteOutput& write)
    {
        const bool image   = kind == MediaKind::Image;
        auto& input        = buffers_.at(image ? "patches" : "pcm");
        const auto width   = input.get_shape().back();
        const size_t group = cfg_.pipeline_cfg.input_token_group_size;
        const auto end     = first_row + row_count;
        if (end > features.size() / width || (image && end > positions.size() / 2))
        {
            throw std::invalid_argument("Insufficient Unified media rows for the prompt");
        }
        for (size_t row = first_row; row < end; row += group)
        {
            const size_t valid = std::min(group, end - row);
            // The projector operates independently on each row. The unused tail never enters the prompt.
            const auto data = features.subspan(row * width, valid * width);
            input.upload_raw(data.data(), 0, data.size_bytes());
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
            for (size_t port = 0; port < outputs_.size(); ++port)
            {
                auto& output        = *outputs_[port];
                const size_t stride = output.get_allocation_size() / group;
                output.invalidate_cache(0, valid * stride);
                write(port, (row - first_row) * stride,
                      { static_cast<const std::byte*>(output.get_virtual_addr()), valid * stride });
            }
        }
    }
} // namespace simaai::llima
