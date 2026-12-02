#include "frontends/FrontendSupport.hpp"


namespace simaai::llima
{

    FrontendModels::FrontendModels(
        const std::filesystem::path&                model_path,
        const std::optional<std::filesystem::path>& draft_model_path,
        const std::optional<std::filesystem::path>& whisper_model_path,
        const ModelOptions&                         options) :
        Target(std::make_unique<VisionLanguageModel>(model_path, options)),
        Whisper(whisper_model_path ? std::make_unique<WhisperModel>(*whisper_model_path) : nullptr),
        Draft(draft_model_path ? std::make_unique<VisionLanguageModel>(*draft_model_path, options) : nullptr)
    {
        if (Draft)
        {
            // With a draft, the target's generation calls dispatch to speculative decoding.
            Target->SetDraftVlm(Draft.get());
        }
    }

} // namespace simaai::llima
