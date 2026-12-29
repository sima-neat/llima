#include "language/AudioModelSettings.hpp"
#include "AudioTestUtils.hpp"
#include <cassert>
#include <iostream>

using namespace simaai::llima;
using Json = nlohmann::json;

Json configuration()
{
    Json config = { { "model_type", "lfm2_audio" },
                    { "precision", "A_BF16_W_INT8" },
                    { "options", { { "audio_frames", 1501 }, { "context_length", 1024 } } },
                    { "source_config",
                      { { "codebooks", 8 },
                        { "interleaved_n_text", 2 },
                        { "interleaved_n_audio", 3 },
                        { "lfm", { { "hidden_size", 16 }, { "vocab_size", 1024 } } },
                        { "depthformer", { { "dim", 8 } } } } },
                    { "detokenizer_config", { { "hidden_size", 16 } } } };
    auto shape  = [&](const char* name, std::initializer_list<size_t> dimensions) {
        config["tables"][name]["shape"] = std::vector<size_t>(dimensions);
    };
    shape("text_embeddings", { 1024, 16 });
    shape("audio_embeddings", { 8 * 2049, 16 });
    shape("decoder_embeddings", { 8 * 2048, 16 });
    for (size_t index = 0; index < 8; ++index)
    {
        shape(("depth_embeddings_" + std::to_string(index)).c_str(), { 2049, 8 });
    }
    shape("window", { 1280 });
    shape("analysis_window", { 400 });
    shape("mel_filters", { 128, 257 });
    return config;
}

void lfm3_lookup_contract()
{
    auto config                                           = configuration();
    config["model_type"]                                  = "lfm3_audio";
    config["source_config"]["codebooks"]                  = 12;
    config["source_config"]["lfm"]["vocab_size"]          = 131072;
    config["source_config"]["depthformer"]["hidden_size"] = 8;
    config["generation_config"]                           = { { "audio_temperature", 1.0 },
                                                              { "audio_top_k", 128 },
                                                              { "audio_repetition_penalty", 1.1 },
                                                              { "audio_repetition_window", 4096 } };
    auto shape = [&](const std::string& name, std::initializer_list<size_t> dims) {
        config["tables"][name]["shape"] = std::vector<size_t>(dims);
    };
    shape("text_embeddings", { 131072, 16 });
    shape("audio_embeddings", { 12 * 2017, 16 });
    shape("mask_embedding", { 8 });
    shape("fsq_codes", { 2016, 4 });
    shape("mel_filters", { 128, 201 });
    for (size_t index = 0; index < 12; ++index) { shape("depth_embeddings_" + std::to_string(index), { 2017, 8 }); }
    auto settings = audio_model_settings(config);
    assert(settings.required_tokens.size() == 11);
    settings.validate_tokenizer([&](const auto& token) { return settings.required_tokens.at(token); },
                                "<|startoftext|>", "<|im_end|>");
    for (const auto& [changed, _id] : settings.required_tokens)
    {
        bool rejected = false;
        try
        {
            settings.validate_tokenizer(
                [&](const auto& token) { return settings.required_tokens.at(token) + (token == changed ? 1 : 0); },
                "<|startoftext|>", "<|im_end|>");
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        assert(rejected);
    }

    assert(settings.generation.codebooks == 12 && settings.info.max_input_samples == 240400);
    assert(settings.task(NativeAudioTask::Tts).mode == AudioGenerationEngine::Mode::Audio);
    assert(settings.task(NativeAudioTask::Tts).marker == 125012);
    assert(settings.task(NativeAudioTask::Interleaved).marker == 125015);
    validate_audio_lookup_shapes(config);
    for (const auto& [name, wrong] :
         std::map<std::string, std::vector<size_t>> { { "fsq_codes", { 1008, 8 } },
                                                      { "mask_embedding", { 4 } },
                                                      { "depth_embeddings_0", { 4034, 4 } } })
    {
        auto invalid                     = config;
        invalid["tables"][name]["shape"] = wrong;
        bool rejected                    = false;
        try
        {
            validate_audio_lookup_shapes(invalid);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        assert(rejected);
    }
}

int main()
{
    lfm3_lookup_contract();
    audio_test::check_tts_sentences("2 plus 4 equals 6. Have a nice day!");
    for (const char* incomplete : { "Two plus four equals six.", "Have a nice day.", "Unrelated speech" })
    {
        bool rejected = false;
        try
        {
            audio_test::check_tts_sentences(incomplete);
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        assert(rejected);
    }
    auto config         = configuration();
    const auto settings = audio_model_settings(config);
    assert(settings.info.name == "LFM2.5-Audio-1.5B" && settings.info.max_input_samples == 240159);
    assert(settings.generation.text_run == 2 && settings.generation.audio_run == 3 && settings.context_length == 1024);
    assert(settings.task(NativeAudioTask::Tts).sampling.top_k == 64);
    assert(settings.task(NativeAudioTask::Interleaved).mode == AudioGenerationEngine::Mode::Interleaved);
    for (const auto& [changed, _id] : settings.required_tokens)
    {
        bool rejected = false;
        try
        {
            settings.validate_tokenizer(
                [&](const auto& token) { return settings.required_tokens.at(token) + (token == changed ? 1 : 0); },
                "<|startoftext|>", "<|im_end|>");
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        assert(rejected);
    }
    validate_audio_lookup_shapes(config);
    for (const char* name : { "audio_embeddings", "depth_embeddings_0", "decoder_embeddings" })
    {
        auto invalid  = config;
        auto& shape   = invalid["tables"][name]["shape"];
        shape[0]      = shape[0].get<size_t>() * 2;
        shape[1]      = shape[1].get<size_t>() / 2;
        bool rejected = false;
        try
        {
            validate_audio_lookup_shapes(invalid);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        assert(rejected);
    }
    for (const char* name : { "interleaved_n_text", "interleaved_n_audio" })
    {
        config                        = configuration();
        config["source_config"][name] = 0;
        bool rejected                 = false;
        try
        {
            audio_model_settings(config);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        assert(rejected);
    }
    std::cout << "Audio metadata, task settings, saved schedule and consumer lookup shapes passed.\n";
}
