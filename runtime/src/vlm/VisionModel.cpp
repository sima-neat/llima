#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "ImageProcessor.hpp"
#include "package/ModelResources.hpp"
#include "vlm/VisionModel.hpp"


namespace simaai::llima
{

    void VisionModel::define_buffer(const std::string& name,
                                    const std::vector<size_t>& shape,
                                    const std::string& dtype,
                                    bool align_last_dim)
    {
        buffers_.try_emplace(name, name, shape, dtype, align_last_dim);
    }
    MlaBuffer& VisionModel::get_buffer(const std::string& name)
    {
        return buffers_.at(name);
    }

    VisionModel::VisionModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> file_provider) :
        resources_(ModelResources<VlmConfig>::acquire(model_path, std::move(file_provider))), cfg_(resources_->cfg),
        elf_dir_(resources_->elf_dir), files_(resources_->files), logger_(resources_->logger),
        vm_cfg_(cfg_.vm_cfg.value()), mm_cfg_(cfg_.mm_cfg.value())
    {
        initialize();
    }


    void VisionModel::run_model(const std::vector<Eigen::bfloat16>& ifm_tensor,
                                std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        run_encoder(ifm_tensor, ofm_map_ptr);
        if (ofm_map_ptr)
        {
            // Image rows come from DMA. A later CPU write to an adjacent text or encoded-image
            // row must read the new edge cache line, especially for 16-byte embedding scales.
            for (const auto& [port, slice] : *ofm_map_ptr)
            {
                auto* buffer     = slice.get_buf_ptr();
                const auto begin = slice.get_byte_offset();
                const auto size  = buffer->get_buf_len(slice.get_buf_shapes());
                if (size)
                {
                    buffer->invalidate_cache(begin, 1);
                    buffer->invalidate_cache(begin + size - 1, 1);
                }
            }
        }
    }

    std::vector<std::vector<std::byte>> VisionModel::encode(const std::vector<Eigen::bfloat16>& tensor)
    {
        run_encoder(tensor, nullptr);

        // Preserve the MLA row padding. The language model uploads these bytes into equal-shaped slices.
        std::vector<std::vector<std::byte>> outputs;
        auto copy_output = [&](const std::string& name) {
            auto& buffer = get_buffer(name);
            buffer.invalidate_cache();
            const auto* bytes = static_cast<const std::byte*>(buffer.get_virtual_addr());
            outputs.emplace_back(bytes, bytes + buffer.get_allocation_size());
        };
        copy_output("vision_ofm");
        if (cfg_.pipeline_cfg.quantize_embeddings) { copy_output("vision_ofm_scale"); }
        for (size_t i = 0; i < vm_cfg_.deepstack_visual_indexes.size(); ++i)
        {
            copy_output(fmt::format("deepstack_feature_l{}", i));
        }
        return outputs;
    }

    void VisionModel::run_encoder(const std::vector<Eigen::bfloat16>& ifm_tensor,
                                  std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        // Upload the ifm.
        get_buffer("vision_ifm").upload(ifm_tensor.data());
        submit_layers(nullptr, ofm_map_ptr, false);
    }

    void VisionModel::define_input_slots(size_t count)
    {
        const auto& ifm = get_buffer("vision_ifm");
        for (size_t slot = 0; slot < count; ++slot)
        {
            const auto name = fmt::format("vision_ifm_{}", slot);
            if (buffers_.contains(name)) { continue; }
            define_buffer(name, ifm.get_shape(), ifm.get_dtype(), false);
            get_buffer(name).allocate();
        }
    }

    void VisionModel::queue_model(size_t slot,
                                  const std::vector<Eigen::bfloat16>& ifm_tensor,
                                  std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        auto& input = get_buffer(fmt::format("vision_ifm_{}", slot));
        input.upload(ifm_tensor.data());
        queue_model(MlaBufferSlice { &input }, ofm_map_ptr);
    }

    void VisionModel::queue_model(const MlaBufferSlice& input, std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        std::map<uint8_t, MlaBufferSlice> ifm_map { { 0, input } };
        submit_layers(&ifm_map, ofm_map_ptr, true);
    }

    uint64_t VisionModel::get_input_bytes() const
    {
        const auto bytes = models_.front()->get_port_bytes(false);
        return bytes.empty() ? 0 : bytes.front();
    }

    void VisionModel::submit_layers(std::map<uint8_t, MlaBufferSlice>* ifm_map_ptr,
                                    std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr,
                                    bool queued)
    {
        auto submit = [queued](MlaModelWithBuffer& model, std::map<uint8_t, MlaBufferSlice>* ifms,
                               std::map<uint8_t, MlaBufferSlice>* ofms) {
            if (queued) { model.add_to_queue(ifms, ofms); }
            else { model.run(ifms, ofms); }
        };
        if (models_.size() == 1)
        {
            submit(*models_.front(), ifm_map_ptr, ofm_map_ptr);
            return;
        }

        // Each layer is a separate MLA job so other MLA workloads can run
        // between dependent vision layers.
        const uint8_t final_ofm_count = cfg_.pipeline_cfg.quantize_embeddings ? 2 : 1;
        for (size_t layer_idx = 0; layer_idx < models_.size(); ++layer_idx)
        {
            const bool is_last = layer_idx + 1 == models_.size();
            std::map<uint8_t, MlaBufferSlice> layer_ofm_map;

            if (ofm_map_ptr != nullptr)
            {
                if (is_last)
                {
                    for (uint8_t ofm_idx = 0; ofm_idx < final_ofm_count; ++ofm_idx)
                    {
                        if (const auto it = ofm_map_ptr->find(ofm_idx); it != ofm_map_ptr->end())
                        {
                            layer_ofm_map.emplace(ofm_idx, it->second);
                        }
                    }
                }

                for (size_t deepstack_idx = 0; deepstack_idx < vm_cfg_.deepstack_visual_indexes.size(); ++deepstack_idx)
                {
                    if (vm_cfg_.deepstack_visual_indexes[deepstack_idx] == layer_idx)
                    {
                        const uint8_t layer_ofm_idx   = is_last ? final_ofm_count : 1;
                        const uint8_t request_ofm_idx = final_ofm_count + deepstack_idx;
                        if (const auto it = ofm_map_ptr->find(request_ofm_idx); it != ofm_map_ptr->end())
                        {
                            layer_ofm_map.emplace(layer_ofm_idx, it->second);
                        }
                        break;
                    }
                }
            }

            submit(*models_[layer_idx], layer_idx == 0 ? ifm_map_ptr : nullptr,
                   layer_ofm_map.empty() ? nullptr : &layer_ofm_map);
        }
    }


    void VisionModel::initialize()
    {
        logger_->info("Vision model initialize starting ...");
        validate_model_names();
        define_buffers();
        for (auto& [name, buffer] : buffers_) { buffer.allocate(); }
        define_models();
        for (const auto& model_name : cfg_.vision_model_name)
        {
            MlaModelWithBuffer::load_all_models(elf_dir_ / model_name, files_.get());
        }
        logger_->info("Vision model initialize completed");
    }


    void VisionModel::define_buffers()
    {
        const auto input_shape = ImageProcessor::encoder_input_shape(cfg_);
        define_buffer("vision_ifm", std::vector<size_t>(input_shape.begin(), input_shape.end()), "bfloat16", false);

        define_buffer("vision_ofm", { mm_cfg_.mm_tokens_per_image, cfg_.lm_cfg.hidden_size },
                      cfg_.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
        if (cfg_.pipeline_cfg.quantize_embeddings)
        {
            define_buffer("vision_ofm_scale", { mm_cfg_.mm_tokens_per_image, 1 });
        }
        if (cfg_.vision_model_name.size() > 1)
        {
            uint32_t seq_len = (vm_cfg_.num_spatial_patches[0] * vm_cfg_.num_spatial_patches[1] + vm_cfg_.cls_embed);
            // Split ELFs are not compiled for in-place execution, so alternate between two buffers.
            define_buffer("vision_hidden_0", { seq_len, vm_cfg_.hidden_size });
            define_buffer("vision_hidden_1", { seq_len, vm_cfg_.hidden_size });
        }
        for (size_t i = 0; i < vm_cfg_.deepstack_visual_indexes.size(); ++i)
        {
            define_buffer(fmt::format("deepstack_feature_l{}", i),
                          { mm_cfg_.mm_tokens_per_image, cfg_.lm_cfg.hidden_size });
        }
    }


    void VisionModel::define_models()
    {
        for (size_t i = 0; i < cfg_.vision_model_name.size(); ++i)
        {
            const bool is_first = i == 0;
            const bool is_last  = i + 1 == cfg_.vision_model_name.size();
            auto& ifm           = get_buffer(is_first ? "vision_ifm" : fmt::format("vision_hidden_{}", (i - 1) % 2));
            std::vector<MlaBufferSlice> ofms;
            if (is_last)
            {
                ofms.emplace_back(&get_buffer("vision_ofm"));
                if (cfg_.pipeline_cfg.quantize_embeddings) { ofms.emplace_back(&get_buffer("vision_ofm_scale")); }
            }
            else { ofms.emplace_back(&get_buffer(fmt::format("vision_hidden_{}", i % 2))); }
            for (size_t deepstack_idx = 0; deepstack_idx < vm_cfg_.deepstack_visual_indexes.size(); ++deepstack_idx)
            {
                if (cfg_.vision_model_name.size() == 1 || vm_cfg_.deepstack_visual_indexes[deepstack_idx] == i)
                {
                    ofms.emplace_back(&get_buffer(fmt::format("deepstack_feature_l{}", deepstack_idx)));
                    if (cfg_.vision_model_name.size() > 1) { break; }
                }
            }
            auto elf_file_name = fmt::format("{}_stage1_mla.elf", cfg_.vision_model_name[i]);
            models_.emplace_back(std::make_unique<MlaModelWithBuffer>(
                elf_dir_ / elf_file_name, std::vector<MlaBufferSlice> { &ifm }, std::move(ofms)));
        }
    }


    void VisionModel::validate_model_names() const
    {
        if (cfg_.vision_model_name.empty())
        {
            throw std::runtime_error("vision_model_name must contain at least one model");
        }

        const auto& config_name = resources_->config_name;
        const auto& config_json = resources_->config_document;
        if (!config_json.contains("vm_cfg") || !config_json["vm_cfg"].contains("num_hidden_layers"))
        {
            throw std::runtime_error(fmt::format("Cannot find vm_cfg.num_hidden_layers in {}", config_name));
        }
        size_t expected_layers = config_json["vm_cfg"]["num_hidden_layers"].get<size_t>();
        if (cfg_.model_type == "vlm-llava")
        {
            if (expected_layers == 0)
            {
                throw std::runtime_error("LLaVA vision model must contain at least one layer");
            }
            --expected_layers;
        }
        if (cfg_.vision_model_name.size() == 1)
        {
            // Preserve compatibility with existing monolithic vision repositories.
            return;
        }
        if (cfg_.vision_model_name.size() != expected_layers)
        {
            throw std::runtime_error(
                fmt::format("Layered vision model requires {} ordered artifacts, but vision_model_name "
                            "contains {}",
                            expected_layers, cfg_.vision_model_name.size()));
        }

        const std::string first_suffix = "_layer0";
        const auto& first_name         = cfg_.vision_model_name.front();
        if (!first_name.ends_with(first_suffix))
        {
            throw std::runtime_error(fmt::format(
                "Layered vision model must start with an artifact named '*{}', got '{}'", first_suffix, first_name));
        }
        const auto base_name = first_name.substr(0, first_name.size() - first_suffix.size());
        for (size_t layer_idx = 0; layer_idx < expected_layers; ++layer_idx)
        {
            const auto expected_name = fmt::format("{}_layer{}", base_name, layer_idx);
            if (cfg_.vision_model_name[layer_idx] != expected_name)
            {
                throw std::runtime_error(fmt::format("Layered vision artifact {} must be '{}', got '{}'", layer_idx,
                                                     expected_name, cfg_.vision_model_name[layer_idx]));
            }
        }
    }


} // namespace simaai::llima
