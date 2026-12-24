#include "vlm/AudioEncoderModel.hpp"
#include "language/RequestScope.hpp"
#include "package/ModelResources.hpp"

namespace simaai::llima
{
    AudioEncoderModel::AudioEncoderModel(const std::filesystem::path& path, std::shared_ptr<FileProvider> files)
    {
        const auto package = ModelResources<VlmConfig>::acquire(path, std::move(files));
        const auto& config = package->cfg;
        const auto& audio  = config.audio_cfg.value();
        if (audio.hidden_size == 0 || audio.attention_chunk_size == 0 || audio.max_tokens == 0
            || config.audio_model_name.size() != audio.num_hidden_layers || config.audio_model_name.empty())
        {
            throw std::invalid_argument("Incomplete Gemma audio encoder configuration");
        }

        frames_     = audio.num_frames();
        max_tokens_ = audio.max_tokens;
        const auto frontend =
            nlohmann::json::parse(*package->files->open_stream("devkit/audio_preprocessor_config.json"));
        const auto add_buffer = [&](std::string name, std::vector<size_t> shape) {
            buffers_.try_emplace(name, name, std::move(shape), "bfloat16", true).first->second.allocate();
        };
        add_buffer("audio_features", { frames_, frontend.value("num_mel_bins", 128U) });
        add_buffer("audio_mask", { frames_, 1 });
        add_buffer("audio_hidden_0", { audio.padded_tokens(), audio.hidden_size });
        add_buffer("audio_hidden_1", { audio.padded_tokens(), audio.hidden_size });

        for (size_t i = 0; i < config.audio_model_name.size(); ++i)
        {
            const auto& name = config.audio_model_name[i];
            const bool last  = i + 1 == config.audio_model_name.size();
            auto& input      = buffers_.at(i == 0 ? "audio_features" : fmt::format("audio_hidden_{}", (i - 1) % 2));
            std::vector<MlaBufferSlice> outputs(last && config.pipeline_cfg.quantize_embeddings ? 2 : 1);
            if (!last) { outputs[0] = MlaBufferSlice(&buffers_.at(fmt::format("audio_hidden_{}", i % 2))); }
            layers_.push_back(std::make_unique<MlaModelWithBuffer>(
                package->elf_dir / (name + "_stage1_mla.elf"),
                std::vector<MlaBufferSlice> { &input, &buffers_.at("audio_mask") }, std::move(outputs)));
            MlaModelWithBuffer::load_all_models(package->elf_dir / name, package->files.get());
        }
    }

    void AudioEncoderModel::run(const AudioInput& audio,
                                std::map<uint8_t, MlaBufferSlice>& destinations,
                                const RequestScope& request)
    {
        if (audio.features.size() != buffers_.at("audio_features").get_num_elems() || audio.mask.size() != frames_
            || audio.num_tokens == 0 || audio.num_tokens > max_tokens_)
        {
            throw std::invalid_argument("Audio features do not match the compiled encoder");
        }
        buffers_.at("audio_features").upload(audio.features.data());
        buffers_.at("audio_mask").upload(audio.mask.data());
        for (size_t i = 0; i < layers_.size(); ++i)
        {
            if (request.is_cancelled()) { return; }
            layers_[i]->run(nullptr, i + 1 == layers_.size() ? &destinations : nullptr);
        }
        for (const auto& [port, slice] : destinations)
        {
            auto* buffer = slice.get_buf_ptr();
            buffer->invalidate_cache(slice.get_byte_offset(), buffer->get_buf_len(slice.get_buf_shapes()));
        }
    }
} // namespace simaai::llima
