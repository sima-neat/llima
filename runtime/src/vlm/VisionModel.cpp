#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "package/ModelResources.hpp"
#include "vlm/VisionModel.hpp"


namespace simaai::llima
{

    void VisionModel::DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype, bool align_last_dim)
    {
        m_Buffers.try_emplace(name, name, shape, dtype, align_last_dim);
    }
    MlaBuffer& VisionModel::GetBuffer(const std::string& name)
    {
        return m_Buffers.at(name);
    }

    VisionModel::VisionModel(
        const std::filesystem::path&  model_path,
        std::shared_ptr<FileProvider> file_provider) :
        m_Resources(ModelResources<VlmConfig>::Acquire(model_path, std::move(file_provider))),
        m_Cfg(m_Resources->Cfg),
        m_ElfDir(m_Resources->ElfDir),
        m_Files(m_Resources->Files),
        m_Logger(m_Resources->Logger),
        m_VmCfg(m_Cfg.vm_cfg.value()),
        m_MmCfg(m_Cfg.mm_cfg.value())
    {
        Initialize();
    }


    void VisionModel::RunModel(
        const std::vector<Eigen::bfloat16>& ifm_tensor,
        std::map<uint8_t, MlaBufferSlice>*  ofm_map_ptr)
    {
        RunEncoder(ifm_tensor, ofm_map_ptr);
        if (ofm_map_ptr)
        {
            // Image rows come from DMA. A later CPU write to an adjacent text or encoded-image
            // row must read the new edge cache line, especially for 16-byte embedding scales.
            for (const auto& [port, slice] : *ofm_map_ptr)
            {
                auto*      buffer = slice.GetBufPtr();
                const auto begin  = slice.GetByteOffset();
                const auto size   = buffer->GetBufLen(slice.GetBufShapes());
                if (size)
                {
                    buffer->InvalidateCache(begin, 1);
                    buffer->InvalidateCache(begin + size - 1, 1);
                }
            }
        }
    }

    std::vector<std::vector<std::byte>> VisionModel::Encode(const std::vector<Eigen::bfloat16>& tensor)
    {
        RunEncoder(tensor, nullptr);

        // Preserve the MLA row padding. The language model uploads these bytes into equal-shaped slices.
        std::vector<std::vector<std::byte>> outputs;
        auto                                copy_output = [&](const std::string& name) {
            auto& buffer = GetBuffer(name);
            buffer.InvalidateCache();
            const auto* bytes = static_cast<const std::byte*>(buffer.GetVirtualAddr());
            outputs.emplace_back(bytes, bytes + buffer.GetAllocationSize());
        };
        copy_output("vision_ofm");
        if (m_Cfg.pipeline_cfg.quantize_embeddings)
        {
            copy_output("vision_ofm_scale");
        }
        for (size_t i = 0; i < m_VmCfg.deepstack_visual_indexes.size(); ++i)
        {
            copy_output(fmt::format("deepstack_feature_l{}", i));
        }
        return outputs;
    }

    void VisionModel::RunEncoder(
        const std::vector<Eigen::bfloat16>& ifm_tensor,
        std::map<uint8_t, MlaBufferSlice>*  ofm_map_ptr)
    {
        // Upload the ifm.
        GetBuffer("vision_ifm").Upload(ifm_tensor.data());

        if (m_Models.size() == 1)
        {
            m_Models.front()->Run(nullptr, ofm_map_ptr);
            return;
        }

        // Each layer is a separate MLA job so other MLA workloads can run
        // between dependent vision layers.
        const uint8_t final_ofm_count = m_Cfg.pipeline_cfg.quantize_embeddings ? 2 : 1;
        for (size_t layer_idx = 0; layer_idx < m_Models.size(); ++layer_idx)
        {
            const bool                        is_last = layer_idx + 1 == m_Models.size();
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

                for (size_t deepstack_idx = 0;
                     deepstack_idx < m_VmCfg.deepstack_visual_indexes.size();
                     ++deepstack_idx)
                {
                    if (m_VmCfg.deepstack_visual_indexes[deepstack_idx] == layer_idx)
                    {
                        const uint8_t layer_ofm_idx   = is_last ? final_ofm_count : 1;
                        const uint8_t request_ofm_idx = final_ofm_count + deepstack_idx;
                        if (const auto it = ofm_map_ptr->find(request_ofm_idx);
                            it != ofm_map_ptr->end())
                        {
                            layer_ofm_map.emplace(layer_ofm_idx, it->second);
                        }
                        break;
                    }
                }
            }

            m_Models[layer_idx]->Run(
                nullptr,
                layer_ofm_map.empty() ? nullptr : &layer_ofm_map);
        }
    }


    void VisionModel::Initialize()
    {
        m_Logger->info("Vision model initialize starting ...");
        ValidateModelNames();
        DefineBuffers();
        for (auto& [name, buffer] : m_Buffers)
        {
            buffer.Allocate();
        }
        DefineModels();
        for (const auto& model_name : m_Cfg.vision_model_name)
        {
            MlaModelWithBuffer::LoadAllModels(m_ElfDir / model_name, m_Files.get());
        }
        m_Logger->info("Vision model initialize completed");
    }


    void VisionModel::DefineBuffers()
    {
        if (m_Cfg.model_type.starts_with("vlm-lfm2")
            || m_Cfg.model_type.starts_with("vlm-qwen")
            || m_Cfg.model_type.starts_with("vlm-gemma4"))
        {
            // In Huggingface, the patchify step is implemented in the image preprocessor instead of the
            // model.
            size_t   num_channels       = 3;
            uint32_t patch_feature_size = (m_VmCfg.temporal_patch_size * m_VmCfg.spatial_patch_size * m_VmCfg.spatial_patch_size
                                           * num_channels);
            uint32_t seq_len            = (m_VmCfg.num_spatial_patches[0] * m_VmCfg.num_spatial_patches[1] + m_VmCfg.cls_embed);
            DefineBuffer(
                "vision_ifm",
                { seq_len, patch_feature_size },
                "bfloat16",
                false);
        }
        else
        {
            DefineBuffer(
                "vision_ifm",
                { m_VmCfg.image_sizes[0], m_VmCfg.image_sizes[1], 3 },
                "bfloat16",
                false);
        }

        DefineBuffer(
            "vision_ofm",
            { m_MmCfg.mm_tokens_per_image, m_Cfg.lm_cfg.hidden_size },
            m_Cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16");
        if (m_Cfg.pipeline_cfg.quantize_embeddings)
        {
            DefineBuffer("vision_ofm_scale", { m_MmCfg.mm_tokens_per_image, 1 });
        }
        if (m_Cfg.vision_model_name.size() > 1)
        {
            uint32_t seq_len = (m_VmCfg.num_spatial_patches[0] * m_VmCfg.num_spatial_patches[1] + m_VmCfg.cls_embed);
            // Split ELFs are not compiled for in-place execution, so alternate between two buffers.
            DefineBuffer("vision_hidden_0", { seq_len, m_VmCfg.hidden_size });
            DefineBuffer("vision_hidden_1", { seq_len, m_VmCfg.hidden_size });
        }
        for (size_t i = 0; i < m_VmCfg.deepstack_visual_indexes.size(); ++i)
        {
            DefineBuffer(
                fmt::format("deepstack_feature_l{}", i),
                { m_MmCfg.mm_tokens_per_image, m_Cfg.lm_cfg.hidden_size });
        }
    }


    void VisionModel::DefineModels()
    {
        for (size_t i = 0; i < m_Cfg.vision_model_name.size(); ++i)
        {
            const bool is_first = i == 0;
            const bool is_last  = i + 1 == m_Cfg.vision_model_name.size();
            auto&      ifm      = GetBuffer(
                is_first ? "vision_ifm" : fmt::format("vision_hidden_{}", (i - 1) % 2));
            std::vector<MlaBufferSlice> ofms;
            if (is_last)
            {
                ofms.emplace_back(&GetBuffer("vision_ofm"));
                if (m_Cfg.pipeline_cfg.quantize_embeddings)
                {
                    ofms.emplace_back(&GetBuffer("vision_ofm_scale"));
                }
            }
            else
            {
                ofms.emplace_back(&GetBuffer(fmt::format("vision_hidden_{}", i % 2)));
            }
            for (size_t deepstack_idx = 0;
                 deepstack_idx < m_VmCfg.deepstack_visual_indexes.size();
                 ++deepstack_idx)
            {
                if (m_Cfg.vision_model_name.size() == 1
                    || m_VmCfg.deepstack_visual_indexes[deepstack_idx] == i)
                {
                    ofms.emplace_back(
                        &GetBuffer(fmt::format("deepstack_feature_l{}", deepstack_idx)));
                    if (m_Cfg.vision_model_name.size() > 1)
                    {
                        break;
                    }
                }
            }
            auto elf_file_name = fmt::format("{}_stage1_mla.elf", m_Cfg.vision_model_name[i]);
            m_Models.emplace_back(std::make_unique<MlaModelWithBuffer>(
                m_ElfDir / elf_file_name,
                std::vector<MlaBufferSlice> { &ifm },
                std::move(ofms)));
        }
    }


    void VisionModel::ValidateModelNames() const
    {
        if (m_Cfg.vision_model_name.empty())
        {
            throw std::runtime_error("vision_model_name must contain at least one model");
        }

        const char* config_name = "devkit/vlm_config.json";
        const auto  config_json = nlohmann::json::parse(*m_Files->OpenStream(config_name));
        if (!config_json.contains("vm_cfg")
            || !config_json["vm_cfg"].contains("num_hidden_layers"))
        {
            throw std::runtime_error(fmt::format(
                "Cannot find vm_cfg.num_hidden_layers in {}",
                config_name));
        }
        size_t expected_layers = config_json["vm_cfg"]["num_hidden_layers"].get<size_t>();
        if (m_Cfg.model_type == "vlm-llava")
        {
            if (expected_layers == 0)
            {
                throw std::runtime_error("LLaVA vision model must contain at least one layer");
            }
            --expected_layers;
        }
        if (m_Cfg.vision_model_name.size() == 1)
        {
            // Preserve compatibility with existing monolithic vision repositories.
            return;
        }
        if (m_Cfg.vision_model_name.size() != expected_layers)
        {
            throw std::runtime_error(fmt::format(
                "Layered vision model requires {} ordered artifacts, but vision_model_name "
                "contains {}",
                expected_layers,
                m_Cfg.vision_model_name.size()));
        }

        const std::string first_suffix = "_layer0";
        const auto&       first_name   = m_Cfg.vision_model_name.front();
        if (!first_name.ends_with(first_suffix))
        {
            throw std::runtime_error(fmt::format(
                "Layered vision model must start with an artifact named '*{}', got '{}'",
                first_suffix,
                first_name));
        }
        const auto base_name = first_name.substr(0, first_name.size() - first_suffix.size());
        for (size_t layer_idx = 0; layer_idx < expected_layers; ++layer_idx)
        {
            const auto expected_name = fmt::format("{}_layer{}", base_name, layer_idx);
            if (m_Cfg.vision_model_name[layer_idx] != expected_name)
            {
                throw std::runtime_error(fmt::format(
                    "Layered vision artifact {} must be '{}', got '{}'",
                    layer_idx,
                    expected_name,
                    m_Cfg.vision_model_name[layer_idx]));
            }
        }
    }


} // namespace simaai::llima
