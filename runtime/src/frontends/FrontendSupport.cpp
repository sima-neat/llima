#include "frontends/FrontendSupport.hpp"


namespace simaai::llima
{

    FrontendModels::FrontendModels(const std::filesystem::path& model_path,
                                   const std::optional<std::filesystem::path>& draft_model_path,
                                   const std::optional<std::filesystem::path>& whisper_model_path,
                                   const ModelOptions& options) :
        target(std::make_unique<VisionLanguageModel>(model_path, options)),
        whisper(whisper_model_path ? std::make_unique<WhisperModel>(*whisper_model_path) : nullptr),
        draft(draft_model_path ? std::make_unique<VisionLanguageModel>(*draft_model_path, options) : nullptr)
    {
        if (draft)
        {
            // With a draft, the target's generation calls dispatch to speculative decoding.
            target->set_draft_vlm(draft.get());
        }
    }

} // namespace simaai::llima
