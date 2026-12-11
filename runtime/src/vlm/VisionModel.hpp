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
        VisionModel(const std::filesystem::path& model_path, std::shared_ptr<FileProvider> file_provider);

        void run_model(const std::vector<Eigen::bfloat16>& ifm_tensor, std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr);

        // Allocates `count` input buffers so several images can be queued before one run_queue().
        void define_input_slots(size_t count);
        // Uploads into input slot `slot` and queues the encoder; the caller runs the MLA queue.
        void queue_model(size_t slot,
                         const std::vector<Eigen::bfloat16>& ifm_tensor,
                         std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr);
        // Queues the encoder on `input`, a buffer already holding the encoder input; the caller runs the queue.
        void queue_model(const MlaBufferSlice& input, std::map<uint8_t, MlaBufferSlice>* ofm_map_ptr);
        // The first vision program's input-0 size from its ELF descriptor (0 when the ELF names no ports).
        [[nodiscard]] uint64_t get_input_bytes() const;

    private:

        friend class VisionLanguageModel;
        std::shared_ptr<ModelResources<VlmConfig>> resources_;
        const VlmConfig& cfg_;
        const std::filesystem::path& elf_dir_;
        const std::shared_ptr<FileProvider>& files_;
        std::shared_ptr<spdlog::logger> logger_;
        // Programs borrow these buffers and are destroyed first.
        std::map<std::string, MlaBuffer> buffers_;
        std::vector<std::unique_ptr<MlaModelWithBuffer>> models_;
        std::vector<std::vector<std::byte>> encode(const std::vector<Eigen::bfloat16>& tensor);
        void run_encoder(const std::vector<Eigen::bfloat16>& tensor, std::map<uint8_t, MlaBufferSlice>* outputs);
        void submit_layers(std::map<uint8_t, MlaBufferSlice>* inputs,
                           std::map<uint8_t, MlaBufferSlice>* outputs,
                           bool queued);
        void define_buffer(const std::string& name,
                           const std::vector<size_t>& shape,
                           const std::string& dtype = "bfloat16",
                           bool align_last_dim      = true);
        MlaBuffer& get_buffer(const std::string& name);
        void initialize();

        void define_buffers();
        void define_models();
        void validate_model_names() const;

        const VisionModelConfig& vm_cfg_;
        const MmConnectionConfig& mm_cfg_;
    };

} // namespace simaai::llima
