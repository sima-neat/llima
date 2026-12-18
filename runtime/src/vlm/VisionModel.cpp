#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "Utils.hpp"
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


    namespace
    {
        void invalidate_output_edges(const std::map<uint8_t, MlaBufferSlice>& outputs)
        {
            // Image rows come from DMA. A later CPU write to an adjacent text or encoded-image
            // row must read the new edge cache line, especially for 16-byte embedding scales.
            for (const auto& [port, slice] : outputs)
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
    } // namespace

    void VisionModel::run_model(const std::vector<Eigen::bfloat16>& ifm_tensor,
                                std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr)
    {
        run_encoder(ifm_tensor, ofm_map_ptr);
        if (ofm_map_ptr) { invalidate_output_edges(*ofm_map_ptr); }
    }

    bool VisionModel::supports_six_images() const
    {
        return models_.size() == 27 && buffers_.contains("vision_ifm_5");
    }

    // One ordered queue shares the hidden buffers. Each image keeps its own input
    // and writes its final projection to a distinct span of the prompt.
    void VisionModel::run_six(const std::vector<std::vector<Eigen::bfloat16>>& images,
                              std::vector<std::map<uint8_t, MlaBufferSlice>>& outputs)
    {
        if (!supports_six_images() || images.size() != 6 || outputs.size() != 6)
        {
            throw std::invalid_argument("Expected six Qwen3.5 128px inputs and BF16 outputs");
        }
        std::vector<std::map<uint8_t, MlaBufferSlice>> inputs(images.size());
        for (size_t i = 0; i < images.size(); ++i)
        {
            auto& buffer = get_buffer(i ? fmt::format("vision_ifm_{}", i) : "vision_ifm");
            if (images[i].size() != buffer.get_num_elems() || !outputs[i].contains(0))
            {
                throw std::invalid_argument("Invalid six-image buffer");
            }
            buffer.upload(images[i].data());
            inputs[i].emplace(0, MlaBufferSlice { &buffer });
        }
        try
        {
            for (size_t i = 0; i < images.size(); ++i)
            {
                for (size_t j = 0; j < models_.size(); ++j)
                {
                    models_[j]->add_to_queue(j == 0 ? &inputs[i] : nullptr,
                                             j + 1 == models_.size() ? &outputs[i] : nullptr);
                }
            }
            MlaModelWithBuffer::run_queue();
        }
        catch (...)
        {
            MlaModelWithBuffer::discard_queue();
            throw;
        }
        for (const auto& output : outputs) { invalidate_output_edges(output); }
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

        if (models_.size() == 1)
        {
            models_.front()->run(nullptr, ofm_map_ptr);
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

            models_[layer_idx]->run(nullptr, layer_ofm_map.empty() ? nullptr : &layer_ofm_map);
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
        if (cfg_.model_type.starts_with("vlm-lfm2") || cfg_.model_type.starts_with("vlm-qwen")
            || cfg_.model_type.starts_with("vlm-gemma4"))
        {
            // In Huggingface, the patchify step is implemented in the image preprocessor instead of the
            // model.
            size_t num_channels = 3;
            uint32_t patch_feature_size =
                (vm_cfg_.temporal_patch_size * vm_cfg_.spatial_patch_size * vm_cfg_.spatial_patch_size * num_channels);
            uint32_t seq_len = (vm_cfg_.num_spatial_patches[0] * vm_cfg_.num_spatial_patches[1] + vm_cfg_.cls_embed);
            define_buffer("vision_ifm", { seq_len, patch_feature_size }, "bfloat16", false);
            if (cfg_.model_type == "vlm-qwen3_5" && seq_len == 64 && mm_cfg_.mm_tokens_per_image == 16
                && cfg_.vision_model_name.size() == 27 && vm_cfg_.deepstack_visual_indexes.empty()
                && !cfg_.pipeline_cfg.quantize_embeddings && get_env_flag("SIMA_LLIMA_QWEN_FAST"))
            {
                for (size_t i = 1; i < 6; ++i)
                {
                    define_buffer(fmt::format("vision_ifm_{}", i), { seq_len, patch_feature_size }, "bfloat16", false);
                }
            }
        }
        else { define_buffer("vision_ifm", { vm_cfg_.image_sizes[0], vm_cfg_.image_sizes[1], 3 }, "bfloat16", false); }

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

        const char* config_name = "devkit/vlm_config.json";
        const auto config_json  = nlohmann::json::parse(*files_->open_stream(config_name));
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
