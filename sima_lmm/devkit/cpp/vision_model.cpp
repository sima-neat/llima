
#include <set>
#include <utility>

#include "vision_model.hpp"


namespace simaai {
namespace llima {

namespace {
// Buffers of the primary resolution keep their historical names; resolution i > 0 appends _r<i>.
std::string resolution_buffer_name(std::string_view base, size_t resolution_idx) {
    if (resolution_idx == 0)
        return std::string(base);
    return fmt::format("{}_r{}", base, resolution_idx);
}
}  // namespace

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


void VisionModel::run_model(
    const std::vector<Eigen::bfloat16>& ifm_tensor, std::map<uint8_t, MLABufferSlice>* ofm_map_ptr
) {
    run_model(ifm_tensor, ofm_map_ptr, 0);
}


void VisionModel::run_model(
    const std::vector<Eigen::bfloat16>& ifm_tensor,
    std::map<uint8_t, MLABufferSlice>* ofm_map_ptr,
    size_t resolution_idx
) {
    if (resolution_idx >= _vm_cfg.num_resolutions()) {
        throw std::out_of_range(fmt::format(
            "Vision resolution {} is not compiled; the model has {}",
            resolution_idx, _vm_cfg.num_resolutions()
        ));
    }
    auto& model_ptrs = resolution_idx == 0 ? _model_ptrs : _extra_model_ptrs[resolution_idx - 1];

    // Upload the ifm.
    auto& ifm_buffer = get_buffer(resolution_buffer_name("vision_ifm", resolution_idx));
    if (_vm_cfg.num_resolutions() > 1 && ifm_tensor.size() != ifm_buffer.get_num_elems()) {
        throw std::invalid_argument(fmt::format(
            "Image tensor has {} elements; vision resolution {} expects {}",
            ifm_tensor.size(), resolution_idx, ifm_buffer.get_num_elems()
        ));
    }
    ifm_buffer.upload(ifm_tensor.data());

    if (model_ptrs.size() == 1) {
        model_ptrs.front()->run(nullptr, ofm_map_ptr);
        return;
    }

    // Each layer is a separate MLA job so other MLA workloads can run
    // between dependent vision layers.
    const uint8_t final_ofm_count = _cfg.pipeline_cfg.quantize_embeddings ? 2 : 1;
    for (size_t layer_idx = 0; layer_idx < model_ptrs.size(); ++layer_idx) {
        const bool is_last = layer_idx + 1 == model_ptrs.size();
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

        model_ptrs[layer_idx]->run(
            nullptr, layer_ofm_map.empty() ? nullptr : &layer_ofm_map
        );
    }
}


void VisionModel::_initialize() {
    _logger->info("Vision model initialize starting ...");
    _validate_model_names();
    BaseModel::_initialize();
    _define_models();
    for (size_t resolution_idx = 0; resolution_idx < _vm_cfg.num_resolutions(); ++resolution_idx) {
        for (const auto& model_name: _cfg.vision_model_names(resolution_idx)) {
            MLAModelWithBuffer::load_all_models(_elf_dir / model_name, _files.get());
        }
    }
    _logger->info("Vision model initialize completed");
}


void VisionModel::_finalize() {
    _logger->info("Vision model finalize starting ...");
    for (size_t resolution_idx = 0; resolution_idx < _vm_cfg.num_resolutions(); ++resolution_idx) {
        if (resolution_idx > _cfg.extra_vision_model_names.size())
            break;  // Validation failed before these models were defined.
        for (const auto& model_name: _cfg.vision_model_names(resolution_idx)) {
            MLAModelWithBuffer::free_all_models(_elf_dir / model_name);
        }
    }
    BaseModel::_finalize();
    _logger->info("Vision model finalize completed");
}


void VisionModel::_define_buffers() {
    for (size_t resolution_idx = 0; resolution_idx < _vm_cfg.num_resolutions(); ++resolution_idx) {
        _define_resolution_buffers(resolution_idx);
    }
    for (size_t i = 0; i < _vm_cfg.deepstack_visual_indexes.size(); ++i) {
        define_buffer(
            fmt::format("deepstack_feature_l{}", i),
            {_mm_cfg.mm_tokens_per_image, _cfg.lm_cfg.hidden_size}
        );
    }
}


void VisionModel::_define_resolution_buffers(size_t resolution_idx) {
    const auto patches = _vm_cfg.num_patches(resolution_idx);
    const uint32_t seq_len = static_cast<uint32_t>(patches[0]) * patches[1] + _vm_cfg.cls_embed;
    const uint32_t mm_tokens = _cfg.mm_tokens_per_image(resolution_idx);
    if (
        _cfg.model_type.starts_with("vlm-lfm2")
        || _cfg.model_type.starts_with("vlm-qwen")
        || _cfg.model_type.starts_with("vlm-gemma4")
        || _cfg.model_type == "vlm-cosmos3_edge"
    ) {
        // In Huggingface, the patchify step is implemented in the image preprocessor instead of the
        // model.
        size_t num_channels = 3;
        uint32_t patch_feature_size = (
            _vm_cfg.temporal_patch_size * _vm_cfg.spatial_patch_size * _vm_cfg.spatial_patch_size
            * num_channels
        );
        define_buffer(
            resolution_buffer_name("vision_ifm", resolution_idx),
            {seq_len, patch_feature_size},
            "bfloat16",
            false
        );
    } else {
        const auto size = _vm_cfg.image_size(resolution_idx);
        define_buffer(
            resolution_buffer_name("vision_ifm", resolution_idx),
            {size[0], size[1], 3},
            "bfloat16",
            false
        );
    }

    define_buffer(
        resolution_buffer_name("vision_ofm", resolution_idx),
        {mm_tokens, _cfg.lm_cfg.hidden_size},
        _cfg.pipeline_cfg.quantize_embeddings ? "int8" : "bfloat16"
    );
    if (_cfg.pipeline_cfg.quantize_embeddings) {
        define_buffer(resolution_buffer_name("vision_ofm_scale", resolution_idx), {mm_tokens, 1});
    }
    if (_cfg.vision_model_names(resolution_idx).size() > 1) {
        // Split ELFs are not compiled for in-place execution, so alternate between two buffers.
        define_buffer(
            fmt::format("{}_0", resolution_buffer_name("vision_hidden", resolution_idx)),
            {seq_len, _vm_cfg.hidden_size}
        );
        define_buffer(
            fmt::format("{}_1", resolution_buffer_name("vision_hidden", resolution_idx)),
            {seq_len, _vm_cfg.hidden_size}
        );
    }
}


void VisionModel::_define_models() {
    _model_ptrs = _define_resolution_models(0);
    _extra_model_ptrs.clear();
    for (size_t resolution_idx = 1; resolution_idx < _vm_cfg.num_resolutions(); ++resolution_idx) {
        _extra_model_ptrs.push_back(_define_resolution_models(resolution_idx));
    }
}


std::vector<std::unique_ptr<MLAModelWithBuffer>> VisionModel::_define_resolution_models(
    size_t resolution_idx
) {
    const auto& model_names = _cfg.vision_model_names(resolution_idx);
    const auto hidden_name = resolution_buffer_name("vision_hidden", resolution_idx);
    std::vector<std::unique_ptr<MLAModelWithBuffer>> model_ptrs;
    for (size_t i = 0; i < model_names.size(); ++i) {
        const bool is_first = i == 0;
        const bool is_last = i + 1 == model_names.size();
        auto& ifm = get_buffer(
            is_first ? resolution_buffer_name("vision_ifm", resolution_idx)
                     : fmt::format("{}_{}", hidden_name, (i - 1) % 2)
        );
        std::vector<MLABufferSlice> ofms;
        if (is_last) {
            ofms.emplace_back(&get_buffer(resolution_buffer_name("vision_ofm", resolution_idx)));
            if (_cfg.pipeline_cfg.quantize_embeddings) {
                ofms.emplace_back(
                    &get_buffer(resolution_buffer_name("vision_ofm_scale", resolution_idx))
                );
            }
        } else {
            ofms.emplace_back(&get_buffer(fmt::format("{}_{}", hidden_name, i % 2)));
        }
        // Deepstack (Qwen3-VL) is only supported for single-resolution models.
        for (size_t deepstack_idx = 0;
             deepstack_idx < _vm_cfg.deepstack_visual_indexes.size();
             ++deepstack_idx) {
            if (model_names.size() == 1
                || _vm_cfg.deepstack_visual_indexes[deepstack_idx] == i) {
                ofms.emplace_back(
                    &get_buffer(fmt::format("deepstack_feature_l{}", deepstack_idx))
                );
                if (model_names.size() > 1) {
                    break;
                }
            }
        }
        auto elf_file_name = fmt::format("{}_stage1_mla.elf", model_names[i]);
        model_ptrs.emplace_back(std::make_unique<MLAModelWithBuffer>(
            _elf_dir / elf_file_name,
            std::vector<MLABufferSlice>{&ifm},
            std::move(ofms)
        ));
    }
    return model_ptrs;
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
    _validate_layered_model_names(_cfg.vision_model_name, expected_layers);

    if (_vm_cfg.extra_image_sizes.empty()) {
        if (!_cfg.extra_vision_model_names.empty())
            throw std::runtime_error("extra_vision_model_names requires vm_cfg.extra_image_sizes");
        return;
    }
    if (_cfg.extra_vision_model_names.size() != _vm_cfg.extra_image_sizes.size()) {
        throw std::runtime_error(fmt::format(
            "vm_cfg.extra_image_sizes lists {} resolutions, but extra_vision_model_names has {}",
            _vm_cfg.extra_image_sizes.size(),
            _cfg.extra_vision_model_names.size()
        ));
    }
    if (!_vm_cfg.deepstack_visual_indexes.empty())
        throw std::runtime_error("Deepstack vision models support only one resolution");
    std::set<uint32_t> token_counts;
    std::set<uint32_t> patch_counts;
    for (size_t resolution_idx = 0; resolution_idx < _vm_cfg.num_resolutions(); ++resolution_idx) {
        const auto& names = _cfg.vision_model_names(resolution_idx);
        if (resolution_idx > 0)
            _validate_layered_model_names(names, expected_layers);
        if (names.size() != _cfg.vision_model_name.size())
            throw std::runtime_error("Every vision resolution must use the same layer split");
        const auto patches = _vm_cfg.num_patches(resolution_idx);
        // The language model maps image-token spans, and preprocessed inputs map patch counts,
        // back to a resolution; both must be unambiguous.
        if (!token_counts.insert(_cfg.mm_tokens_per_image(resolution_idx)).second
            || !patch_counts.insert(static_cast<uint32_t>(patches[0]) * patches[1]).second) {
            throw std::runtime_error(
                "Compiled vision resolutions must differ in token and patch counts"
            );
        }
    }
}


void VisionModel::_validate_layered_model_names(
    const VisionModelNames& names, size_t expected_layers
) const {
    if (names.empty()) {
        throw std::runtime_error("vision_model_name must contain at least one model");
    }
    if (names.size() == 1) {
        // Preserve compatibility with existing monolithic vision repositories.
        return;
    }
    if (names.size() != expected_layers) {
        throw std::runtime_error(fmt::format(
            "Layered vision model requires {} ordered artifacts, but vision_model_name "
            "contains {}",
            expected_layers,
            names.size()
        ));
    }

    const std::string first_suffix = "_layer0";
    const auto& first_name = names.front();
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
        if (names[layer_idx] != expected_name) {
            throw std::runtime_error(fmt::format(
                "Layered vision artifact {} must be '{}', got '{}'",
                layer_idx,
                expected_name,
                names[layer_idx]
            ));
        }
    }
}


}
}
