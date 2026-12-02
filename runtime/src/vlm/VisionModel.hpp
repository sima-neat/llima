#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "VlmConfig.hpp"
#include <Eigen/Dense>
#include <spdlog/logger.h>


namespace simaai::llima
{

    template <class T_Config>
    struct ModelResources;

    // Runs the compiled image encoder and projection into language-model inputs.
    // The facade serializes calls that use its encoder buffers.
    class VisionModel
    {
    public:

        // Reads the model files through file_provider (nullptr = from disk).
        VisionModel(
            const std::filesystem::path&  model_path,
            std::shared_ptr<FileProvider> file_provider);

        void RunModel(
            const std::vector<Eigen::bfloat16>& ifm_tensor,
            std::map<uint8_t, MlaBufferSlice>*  ofm_map_ptr);

    private:

        friend class VisionLanguageModel;
        std::shared_ptr<ModelResources<VlmConfig>> m_Resources;
        const VlmConfig&                           m_Cfg;
        const std::filesystem::path&               m_ElfDir;
        const std::shared_ptr<FileProvider>&       m_Files;
        std::shared_ptr<spdlog::logger>            m_Logger;
        // Programs borrow these buffers and are destroyed first.
        std::map<std::string, MlaBuffer>                 m_Buffers;
        std::vector<std::unique_ptr<MlaModelWithBuffer>> m_Models;
        std::vector<std::vector<std::byte>>              Encode(const std::vector<Eigen::bfloat16>& tensor);
        void                                             RunEncoder(const std::vector<Eigen::bfloat16>& tensor,
                                                                    std::map<uint8_t, MlaBufferSlice>*  outputs);
        void                                             DefineBuffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16", bool align_last_dim = true);
        MlaBuffer&                                       GetBuffer(const std::string& name);
        void                                             Initialize();

        void DefineBuffers();
        void DefineModels();
        void ValidateModelNames() const;

        const VisionModelConfig&  m_VmCfg;
        const MmConnectionConfig& m_MmCfg;
    };

} // namespace simaai::llima
