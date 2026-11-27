#ifndef _SIMA_LLIMA_VISION_MODEL_
#define _SIMA_LLIMA_VISION_MODEL_

#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "base_model.hpp"
#include "file_provider.hpp"
#include "vlm_config.hpp"


namespace simaai {
namespace llima {

class VisionModel : public BaseModel<VlmConfig> {
    public:
        // Existing disk-loading overload; preserves source compatibility.
        VisionModel(std::filesystem::path model_path);
        // Reads the model files through file_provider (nullptr = from disk).
        VisionModel(
            std::filesystem::path model_path,
            std::shared_ptr<FileProvider> file_provider
        );
        virtual ~VisionModel() { _finalize(); };

        void run_model(
            const std::vector<Eigen::bfloat16>& ifm_tensor,
            std::map<uint8_t, MLABufferSlice>* ofm_map_ptr
        );
        // Runs the vision models compiled for one resolution (VisionModelConfig resolution index).
        void run_model(
            const std::vector<Eigen::bfloat16>& ifm_tensor,
            std::map<uint8_t, MLABufferSlice>* ofm_map_ptr,
            size_t resolution_idx
        );

    private:
        virtual void _initialize() override;
        virtual void _finalize() override;

        virtual void _define_buffers() override;
        void _define_models();
        void _validate_model_names() const;
        void _validate_layered_model_names(
            const VisionModelNames& names, size_t expected_layers
        ) const;
        void _define_resolution_buffers(size_t resolution_idx);
        std::vector<std::unique_ptr<MLAModelWithBuffer>> _define_resolution_models(
            size_t resolution_idx
        );

        const VisionModelConfig& _vm_cfg;
        const MMConnectionConfig& _mm_cfg;
        std::vector<std::unique_ptr<MLAModelWithBuffer>> _model_ptrs;
        // Models of the additional resolutions; _extra_model_ptrs[i] runs resolution i + 1.
        std::vector<std::vector<std::unique_ptr<MLAModelWithBuffer>>> _extra_model_ptrs;
};

}
}

#endif
