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

        void run_model(
            const std::vector<Eigen::bfloat16>& ifm_tensor,
            std::map<uint8_t, MlaBufferSlice>*  ofm_map_ptr);

    private:

        friend class VisionLanguageModel;
        std::shared_ptr<ModelResources<VlmConfig>> resources_;
        const VlmConfig&                           cfg_;
        const std::filesystem::path&               elf_dir_;
        const std::shared_ptr<FileProvider>&       files_;
        std::shared_ptr<spdlog::logger>            logger_;
        // Programs borrow these buffers and are destroyed first.
        std::map<std::string, MlaBuffer>                 buffers_;
        std::vector<std::unique_ptr<MlaModelWithBuffer>> models_;
        std::vector<std::vector<std::byte>>              encode(const std::vector<Eigen::bfloat16>& tensor);
        void                                             run_encoder(const std::vector<Eigen::bfloat16>& tensor,
                                                                     std::map<uint8_t, MlaBufferSlice>*  outputs);
        void                                             define_buffer(const std::string& name, const std::vector<size_t>& shape, const std::string& dtype = "bfloat16", bool align_last_dim = true);
        MlaBuffer&                                       get_buffer(const std::string& name);
        void                                             initialize();

        void define_buffers();
        void define_models();
        void validate_model_names() const;

        const VisionModelConfig&  vm_cfg_;
        const MmConnectionConfig& mm_cfg_;
    };

} // namespace simaai::llima
