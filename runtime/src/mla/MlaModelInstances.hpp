#pragma once

// Private MLA execution extensions used by MoE expert templates (language/ExpertTemplates): extra
// instances of one ELF, each with its own relocation bound in port order. Not part of the installed
// API.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "MlaModel.hpp"

namespace simaai::llima
{

    struct MlaModelInstanceAccess
    {
        // A binding of model_path; instance > 0 loads its own copy of the ELF, whose relocation is
        // independent of the other instances (MLA-RT shares identical sections between copies).
        static MlaModelWithBuffer create_instance(const std::filesystem::path& model_path,
                                                  std::vector<MlaBufferSlice> ifms,
                                                  std::vector<MlaBufferSlice> ofms,
                                                  uint32_t instance);
        // Binds every relocation port, named by its section (sections sort in port order), and applies
        // them now (off the submission path). No queued or running job may use the model.
        static void bind_relocation(MlaModelWithBuffer& model, std::map<std::string, MlaRelocBinding> sections);
        // The runtime program index of a binding: an instance's own, which LoRA adapters key their
        // sections by.
        [[nodiscard]] static size_t program_index(const MlaModelWithBuffer& model);
        // Allocates now the zeroed buffer that every relocation binding keeps as its neutral relocation,
        // sized for the largest relocation section of the loaded models, instead of at the first bind. The
        // buffer lives while the returned handle or any binding holds it.
        [[nodiscard]] static std::shared_ptr<const void> reserve_zero_relocation();
    };

} // namespace simaai::llima
