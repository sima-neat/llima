#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>


namespace simaai::llima
{

    // Compiled Whisper architecture, decoder options and language-token mapping.
    struct WhisperConfig
    {
        std::string model_type;           // NOLINT(readability-identifier-naming): JSON key
        uint32_t d_model;                 // NOLINT(readability-identifier-naming): JSON key
        uint32_t encoder_attention_heads; // NOLINT(readability-identifier-naming): JSON key
        uint32_t encoder_layers;          // NOLINT(readability-identifier-naming): JSON key
        uint32_t decoder_attention_heads; // NOLINT(readability-identifier-naming): JSON key
        uint32_t decoder_layers;          // NOLINT(readability-identifier-naming): JSON key
        uint32_t max_source_positions;    // NOLINT(readability-identifier-naming): JSON key
        uint32_t max_target_positions;    // NOLINT(readability-identifier-naming): JSON key
        uint32_t num_mel_bins;            // NOLINT(readability-identifier-naming): JSON key
        uint32_t vocab_size;              // NOLINT(readability-identifier-naming): JSON key

        // Fields added by sima-lmm during whisper_config.json file generation.
        std::string model_name;                   // NOLINT(readability-identifier-naming): JSON key
        bool decoder_use_future_token_mask;       // NOLINT(readability-identifier-naming): JSON key
        bool log_probe_enabled = false;           // NOLINT(readability-identifier-naming): JSON key
        std::vector<uint32_t> language_token_ids; // NOLINT(readability-identifier-naming): JSON key
        std::vector<std::string> language_codes;  // NOLINT(readability-identifier-naming): JSON key

        [[nodiscard]] uint32_t get_encoder_head_dim() const { return d_model / encoder_attention_heads; };
        [[nodiscard]] uint32_t get_decoder_head_dim() const { return d_model / decoder_attention_heads; };
    };

    NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(WhisperConfig,
                                       model_name,
                                       model_type,
                                       d_model,
                                       encoder_attention_heads,
                                       encoder_layers,
                                       decoder_attention_heads,
                                       decoder_layers,
                                       max_source_positions,
                                       max_target_positions,
                                       num_mel_bins,
                                       vocab_size,
                                       decoder_use_future_token_mask,
                                       log_probe_enabled,
                                       language_token_ids,
                                       language_codes)


} // namespace simaai::llima
