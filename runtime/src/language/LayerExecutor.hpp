#pragma once

// Private layer binding and scheduling helpers shared by the decoding algorithms.
#include "language/LanguageModelState.hpp"
#include "mla/RuntimeContext.hpp"

namespace simaai::llima {

// Binds buffers and queues layer programs shared by the decoding algorithms.
class LayerExecutor {
  public:
    using Overrides = std::map<uint8_t, MlaBufferSlice>;
    // Points to the embedding buffer and optional quantization scales used as layer inputs.
    struct EmbeddingInput {
        MlaBuffer* Values;
        MlaBuffer* Scales;
    };
    // CacheOnly updates KV without computing logits. LogitsRow keeps one output row.
    enum class LayerOutput { AllRows, CacheOnly, LogitsRow };
    // Range of hidden-state rows the compiled post stage needs to produce a selected logits row.
    struct LogitsWindow {
        uint16_t First;
        uint16_t Width;
    };
    static LogitsWindow MakeLogitsWindow(const LanguageModelConfig& cfg, uint16_t width, uint16_t row);
    // References the pre, cache and post programs used for one attention layer.
    struct AttentionPrograms {
        MlaModelWithBuffer& Pre;
        MlaModelWithBuffer& Cache;
        MlaModelWithBuffer& Post;
    };
    // Optional input/output bindings for one layer call. Null pointers keep the existing bindings.
    struct LayerBindings {
        Overrides* Input = nullptr;
        Overrides* Cache = nullptr;
        Overrides* PostInput = nullptr;
        Overrides* Output = nullptr;
    };
    static EmbeddingInput StageTokens(LanguageModel& model, LanguageModel& source,
                                       std::span<const uint32_t> ids, uint16_t width,
                                       MlaBuffer* floating_input = nullptr);
    static Overrides MakePerLayerInputs(LanguageModel& model, MlaBuffer* values, MlaBuffer* scales,
                                      uint32_t row, uint16_t rows,
                                      std::optional<uint32_t> token = std::nullopt);
    static void BindAttentionInputs(LanguageModel& model, MlaModelWithBuffer& pre,
                                      MlaModelWithBuffer& post, uint8_t layer, MlaBuffer* scales,
                                      uint32_t scale_row, uint16_t rope_row);
    static void BindKvOutputs(LanguageModel& model, MlaModelWithBuffer& pre, uint8_t layer,
                                uint16_t position);
    static void QueueAttention(AttentionPrograms models,
                                LayerBindings bindings);
    static void QueueLayer(LanguageModel& model, uint16_t width, uint16_t position, uint8_t layer,
                            MlaBuffer* scales, uint32_t scale_row, LayerBindings bindings,
                            LayerOutput output = LayerOutput::AllRows, uint16_t logit_row = 0);

    static std::unique_lock<std::recursive_mutex> LockExecution();

  private:
    static Overrides MakePostRows(LanguageModel& model, uint16_t width, uint8_t layer,
                               uint16_t position, uint32_t first, uint16_t rows,
                               MlaBuffer* hidden = nullptr);
    static AttentionPrograms BindAttention(LanguageModel& model, uint16_t width, uint16_t position,
                                            uint8_t layer, MlaBuffer* scales, uint32_t scale_row);
};

} // namespace simaai::llima
