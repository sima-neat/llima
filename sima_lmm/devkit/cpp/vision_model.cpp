
#include <utility>

#include "vision_model.hpp"


namespace simaai {
namespace llima {

VisionModel::VisionModel(std::filesystem::path model_path)
    : VisionModel(std::move(model_path), nullptr) {}

VisionModel::VisionModel(
    std::filesystem::path model_path,
    std::shared_ptr<FileProvider> file_provider
) : BaseModel(model_path, std::move(file_provider)),
    _vm_cfg(_cfg.vm_cfg.value()),
    _mm_cfg(_cfg.mm_cfg.value())
{
    _initialize();
}


// Queue in image order. Layers share the two existing hidden buffers, while
// each image has its own input and a distinct output in the language buffer.
void VisionModel::run_six(
    const std::vector<std::vector<Eigen::bfloat16>>& images,
    std::vector<std::map<uint8_t, MLABufferSlice>>& outputs
) {
    if (_cfg.model_type != "vlm-qwen3_5" || _model_ptrs.size() != 27 ||
        _mm_cfg.mm_tokens_per_image != 16 || !_vm_cfg.deepstack_visual_indexes.empty() ||
        _cfg.pipeline_cfg.quantize_embeddings || images.size() != 6 || outputs.size() != 6) {
        throw std::invalid_argument("Expected six Qwen3.5 128px inputs and BF16 outputs");
    }
    std::vector<std::map<uint8_t, MLABufferSlice>> inputs(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        auto& buf = get_buffer(i ? fmt::format("vision_ifm_{}", i) : "vision_ifm");
        if (images[i].size() != buf.get_num_elems() || !outputs[i].contains(0)) {
            throw std::invalid_argument("Invalid six-image buffer");
        }
        buf.upload(images[i].data());
        inputs[i].emplace(0, MLABufferSlice{&buf});
    }
    for (size_t i = 0; i < images.size(); ++i) {
        for (size_t j = 0; j < _model_ptrs.size(); ++j) {
            _model_ptrs[j]->add_to_queue(
                j == 0 ? &inputs[i] : nullptr,
                j + 1 == _model_ptrs.size() ? &outputs[i] : nullptr
            );
        }
    }
    MLAModelWithBuffer::run_queue();
}


void VisionModel::run_model(
    const std::vector<Eigen::bfloat16>& ifm_tensor, std::map<uint8_t, MLABufferSlice>* ofm_map_ptr
) {
    // Upload the ifm.
    get_buffer("vision_ifm").upload(ifm_tensor.data());

    if (_model_ptrs.size() == 1) {
        _model_ptrs.front()->run(nullptr, ofm_map_ptr);
        return;
    }

    // Each layer is a separate MLA job so other MLA workloads can run
    // between dependent vision layers.
    const uint8_t final_ofm_count = _cfg.pipeline_cfg.quantize_embeddings ? 2 : 1;
    for (size_t layer_idx = 0; layer_idx < _model_ptrs.size(); ++layer_idx) {
        const bool is_last = layer_idx + 1 == _model_ptrs.size();
        std::map<uint8_t, MLABufferSlice> layer_ofm_map;

        if (ofm_map_ptr != nullptr) {
            if (is_last) {
                for (uint8_t ofm_idx = 0; ofm_idx < final_ofm_count; ++ofm_idx) {
                    if (const auto it = ofm_map_ptr->find(ofm_idx); it != ofm_map_ptr->end()) {
                        layer_ofm_map.emplace(ofm_idx, it->second);
                    }
                }
            }

            for (size_t deepstack_idx = 0;
                 deepstack_idx < _vm_cfg.deepstack_visual_indexes.size();
                 ++deepstack_idx) {
                if (_vm_cfg.deepstack_visual_indexes[deepstack_idx] == layer_idx) {
                    const uint8_t layer_ofm_idx = is_last ? final_ofm_count : 1;
                    const uint8_t request_ofm_idx = final_ofm_count + deepstack_idx;
                    if (const auto it = ofm_map_ptr->find(request_ofm_idx);
                        it != ofm_map_ptr->end()) {
                        layer_ofm_map.emplace(layer_ofm_idx, it->second);
                    }
                    break;
                }
            }
        }

        _model_ptrs[layer_idx]->run(
            nullptr, layer_ofm_map.empty() ? nullptr : &layer_ofm_map
        );
    }
}


void VisionModel::_initialize() {
    _logger->info("Vision model initialize starting ...");
    _validate_model_names();
    BaseModel::_initialize();
    _define_models();
    for (const auto& model_name: _cfg.vision_model_name) {
        MLAModelWithBuffer::load_all_models(_elf_dir / model_name, _files.get());
    }
    _logger->info("Vision model initialize completed");
}


void VisionModel::_finalize() {
    _logger->info("Vision model finalize starting ...");
    for (const auto& model_name: _cfg.vision_model_name) {
        MLAModelWithBuffer::free_all_models(_elf_dir / model_name);
    }
    BaseModel::_finalize();
    _logger->info("Vision model finalize completed");
}


void VisionModel::_define_buffers() {
    if (
        _cfg.model_type.starts_with("vlm-lfm2")
        || _cfg.model_type.starts_with("vlm-qwen")
        || _cfg.model_type.starts_with("vlm-gemma4")
    ) {
        // In Huggingface, the patchify step is implemented in the image preprocessor instead of the
        // model.
        size_t num_channels = 3;
        uint32_t patch_feature_size = (
            _vm_cfg.temporal_patch_size * _vm_cfg.spatial_patch_size * _vm_cfg.spatial_patch_size
            * num_channels
        );
        uint32_t seq_len = (
            _vm_cfg.num_spatial_patches[0] * _vm_cfg.num_spatial_patches[1] + _vm_cfg.cls_embed
        );
        define_buffer(
            "vision_ifm",
            {seq_len, patch_feature_size},
            "bfloat16",
            false
        );
        if (_cfg.model_type == "vlm-qwen3_5" && seq_len == 64) {
            for (size_t i = 1; i < 6; ++i) {
                define_buffer(fmt::format("vision_ifm_{}", i),
                              {seq_len, patch_feature_size}, "bfloat16", false);
            }
        }
    } else {
        define_buffer(
            "vision_ifm",
            {_vm_cfg.image_sizes[0], _vm_cfg.image_sizes[1], 3},
            "bfloat16",
            false
        );
    }

    define_buffer(
        "vision_ofm",
        {_mm_cfg.mm_tokens_per_image, _cfg.lm_cfg.hidden_size},
        _cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16"
    );
    if (_cfg.pipeline_cfg.quantize_embeddings) {
        define_buffer("vision_ofm_scale", {_mm_cfg.mm_tokens_per_image, 1});
    }
    if (_cfg.vision_model_name.size() > 1) {
        uint32_t seq_len = (
            _vm_cfg.num_spatial_patches[0] * _vm_cfg.num_spatial_patches[1] + _vm_cfg.cls_embed
        );
        // Split ELFs are not compiled for in-place execution, so alternate between two buffers.
        define_buffer("vision_hidden_0", {seq_len, _vm_cfg.hidden_size});
        define_buffer("vision_hidden_1", {seq_len, _vm_cfg.hidden_size});
    }
    for (size_t i = 0; i < _vm_cfg.deepstack_visual_indexes.size(); ++i) {
        define_buffer(
            fmt::format("deepstack_feature_l{}", i),
            {_mm_cfg.mm_tokens_per_image, _cfg.lm_cfg.hidden_size}
        );
    }
}


void VisionModel::_define_models() {
    for (size_t i = 0; i < _cfg.vision_model_name.size(); ++i) {
        const bool is_first = i == 0;
        const bool is_last = i + 1 == _cfg.vision_model_name.size();
        auto& ifm = get_buffer(
            is_first ? "vision_ifm" : fmt::format("vision_hidden_{}", (i - 1) % 2)
        );
        std::vector<MLABufferSlice> ofms;
        if (is_last) {
            ofms.emplace_back(&get_buffer("vision_ofm"));
            if (_cfg.pipeline_cfg.quantize_embeddings) {
                ofms.emplace_back(&get_buffer("vision_ofm_scale"));
            }
        } else {
            ofms.emplace_back(&get_buffer(fmt::format("vision_hidden_{}", i % 2)));
        }
        for (size_t deepstack_idx = 0;
             deepstack_idx < _vm_cfg.deepstack_visual_indexes.size();
             ++deepstack_idx) {
            if (_cfg.vision_model_name.size() == 1
                || _vm_cfg.deepstack_visual_indexes[deepstack_idx] == i) {
                ofms.emplace_back(
                    &get_buffer(fmt::format("deepstack_feature_l{}", deepstack_idx))
                );
                if (_cfg.vision_model_name.size() > 1) {
                    break;
                }
            }
        }
        auto elf_file_name = fmt::format("{}_stage1_mla.elf", _cfg.vision_model_name[i]);
        _model_ptrs.emplace_back(std::make_unique<MLAModelWithBuffer>(
            _elf_dir / elf_file_name,
            std::vector<MLABufferSlice>{&ifm},
            std::move(ofms)
        ));
    }
}


void VisionModel::_validate_model_names() const {
    if (_cfg.vision_model_name.empty()) {
        throw std::runtime_error("vision_model_name must contain at least one model");
    }

    const char* config_name = "devkit/vlm_config.json";
    const auto config_json = nlohmann::json::parse(*_files->open_stream(config_name));
    if (!config_json.contains("vm_cfg")
        || !config_json["vm_cfg"].contains("num_hidden_layers")) {
        throw std::runtime_error(fmt::format(
            "Cannot find vm_cfg.num_hidden_layers in {}", config_name
        ));
    }
    size_t expected_layers = config_json["vm_cfg"]["num_hidden_layers"].get<size_t>();
    if (_cfg.model_type == "vlm-llava") {
        if (expected_layers == 0) {
            throw std::runtime_error("LLaVA vision model must contain at least one layer");
        }
        --expected_layers;
    }
    if (_cfg.vision_model_name.size() == 1) {
        // Preserve compatibility with existing monolithic vision repositories.
        return;
    }
    if (_cfg.vision_model_name.size() != expected_layers) {
        throw std::runtime_error(fmt::format(
            "Layered vision model requires {} ordered artifacts, but vision_model_name "
            "contains {}",
            expected_layers,
            _cfg.vision_model_name.size()
        ));
    }

    const std::string first_suffix = "_layer0";
    const auto& first_name = _cfg.vision_model_name.front();
    if (!first_name.ends_with(first_suffix)) {
        throw std::runtime_error(fmt::format(
            "Layered vision model must start with an artifact named '*{}', got '{}'",
            first_suffix,
            first_name
        ));
    }
    const auto base_name = first_name.substr(0, first_name.size() - first_suffix.size());
    for (size_t layer_idx = 0; layer_idx < expected_layers; ++layer_idx) {
        const auto expected_name = fmt::format("{}_layer{}", base_name, layer_idx);
        if (_cfg.vision_model_name[layer_idx] != expected_name) {
            throw std::runtime_error(fmt::format(
                "Layered vision artifact {} must be '{}', got '{}'",
                layer_idx,
                expected_name,
                _cfg.vision_model_name[layer_idx]
            ));
        }
    }
}


}
}
