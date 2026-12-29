#include "language/LfmAudioModel.hpp"
#include "MlaBuffer.hpp"
#include "MlaModel.hpp"
#include "Tokenizer.hpp"
#include <minja/chat-template.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>

namespace simaai::llima
{
    namespace
    {
        using Json = nlohmann::json;

        struct View
        {
            MlaBuffer* buffer = nullptr;
            std::vector<uint32_t> begin;
            std::vector<uint32_t> shape;
            MlaBufferSlice slice() const
            {
                if (!buffer) { throw std::logic_error("Audio buffer is not bound"); }
                return MlaBufferSlice(buffer, begin, shape);
            }
        };

        void upload(MlaBuffer& buffer, std::span<const float> values)
        {
            if (values.size() != buffer.get_num_elems())
            {
                throw std::invalid_argument("Audio input size differs from its buffer");
            }
            std::vector<Eigen::bfloat16> packed(values.size());
            std::transform(values.begin(), values.end(), packed.begin(),
                           [](float value) { return Eigen::bfloat16(value); });
            buffer.upload(packed.data());
        }

        std::vector<float> read_rows(const View& view, size_t start, size_t count, size_t width)
        {
            std::vector<Eigen::bfloat16> packed(view.buffer->get_num_elems());
            view.buffer->download(packed.data());
            if ((start + count) * width > packed.size())
            {
                throw std::out_of_range("Audio output row is outside its buffer");
            }
            std::vector<float> values(count * width);
            std::transform(packed.begin() + start * width, packed.begin() + (start + count) * width, values.begin(),
                           [](auto value) { return static_cast<float>(value); });
            return values;
        }

        class Table
        {
        public:

            Table(const std::filesystem::path& directory, const Json& description)
            {
                auto shape = description.at("shape").get<std::vector<size_t>>();
                if (shape.empty() || shape.size() > 2)
                {
                    throw std::invalid_argument("Unsupported audio lookup shape");
                }
                rows_            = shape.size() == 2 ? shape[0] : 1;
                width_           = shape.back();
                const auto dtype = description.at("dtype").get<std::string>();
                bf16_            = dtype == "bfloat16";
                if (!bf16_ && dtype != "float32") { throw std::invalid_argument("Unsupported audio lookup dtype"); }
                if (!rows_ || !width_ || rows_ > std::numeric_limits<size_t>::max() / width_
                    || rows_ * width_ > std::numeric_limits<size_t>::max() / (bf16_ ? 2 : 4))
                {
                    throw std::invalid_argument("Audio lookup size overflows");
                }
                bytes_    = rows_ * width_ * (bf16_ ? 2 : 4);
                auto path = directory / description.at("path").get<std::string>();
                if (std::filesystem::file_size(path) != bytes_)
                {
                    throw std::invalid_argument("Audio lookup size mismatch");
                }
                const int descriptor = open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (descriptor < 0) { throw std::runtime_error("Cannot open audio lookup table"); }
                data_ = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, descriptor, 0);
                close(descriptor);
                if (data_ == MAP_FAILED)
                {
                    data_ = nullptr;
                    throw std::runtime_error("Cannot map audio lookup table");
                }
            }
            ~Table()
            {
                if (data_) { munmap(data_, bytes_); }
            }
            Table(const Table&)            = delete;
            Table& operator=(const Table&) = delete;
            size_t width() const { return width_; }
            std::vector<float> row(size_t index) const
            {
                if (index >= rows_) { throw std::out_of_range("Audio token is outside its lookup table"); }
                std::vector<float> result(width_);
                if (bf16_)
                {
                    const auto* values = static_cast<const Eigen::bfloat16*>(data_) + index * width_;
                    std::transform(values, values + width_, result.begin(),
                                   [](auto value) { return static_cast<float>(value); });
                }
                else
                {
                    const auto* values = static_cast<const float*>(data_) + index * width_;
                    std::copy(values, values + width_, result.begin());
                }
                return result;
            }

        private:

            void* data_   = nullptr;
            size_t bytes_ = 0;
            size_t rows_  = 0;
            size_t width_ = 0;
            bool bf16_    = false;
        };

        class Unit
        {
        public:

            Unit(const std::filesystem::path& directory, std::string name, const Json& description) :
                name_(std::move(name)), description_(description)
            {
                auto allocate = [&](const Json& specs, auto& buffers, auto& views) {
                    for (const auto& spec : specs)
                    {
                        if (spec.at("dtype").get<std::string>().find("bfloat16") == std::string::npos)
                        {
                            throw std::invalid_argument("Native audio interfaces must use BF16");
                        }
                        const bool aligned =
                            spec.at("dram_layout").get<std::string>().find("HWC16") != std::string::npos;
                        auto buffer = std::make_unique<MlaBuffer>(name_ + "/" + spec.at("name").get<std::string>(),
                                                                  spec.at("dram_shape").get<std::vector<size_t>>(),
                                                                  "bfloat16", aligned);
                        buffer->allocate();
                        buffer->clear();
                        views.push_back({ buffer.get(), std::vector<uint32_t>(4, 0),
                                          spec.at("shape").get<std::vector<uint32_t>>() });
                        buffers.push_back(std::move(buffer));
                    }
                };
                allocate(description.at("interfaces").at("mla_inputs"), inputs_, input_views_);
                allocate(description.at("interfaces").at("mla_outputs"), outputs_, output_views_);
                std::vector<MlaBufferSlice> inputs, outputs;
                for (const auto& view : input_views_) { inputs.push_back(view.slice()); }
                for (const auto& view : output_views_) { outputs.push_back(view.slice()); }
                model_ = std::make_unique<MlaModelWithBuffer>(directory / description.at("elf").get<std::string>(),
                                                              std::move(inputs), std::move(outputs));
            }
            ~Unit()
            {
                if (loaded_) { model_->free(); }
            }
            MlaBuffer& input(const std::string& name) { return *inputs_.at(input_index(name)); }
            View output(size_t index = 0) { return output_views_.at(index); }
            void run(const std::map<std::string, View>& inputs = {}, const std::map<uint8_t, View>& outputs = {})
            {
                if (!loaded_)
                {
                    model_->load();
                    loaded_ = true;
                }
                std::map<uint8_t, MlaBufferSlice> ifms, ofms;
                for (const auto& [name, view] : inputs) { ifms.emplace(input_index(name), view.slice()); }
                for (const auto& [index, view] : outputs) { ofms.emplace(index, view.slice()); }
                model_->run(&ifms, &ofms);
            }

        private:

            uint8_t input_index(const std::string& name) const
            {
                const auto& inputs = description_.at("interfaces").at("inputs");
                for (size_t index = 0; index < inputs.size(); ++index)
                {
                    if (inputs[index].at("name") == name) { return static_cast<uint8_t>(index); }
                }
                throw std::invalid_argument("Unknown audio model input: " + name);
            }
            std::string name_;
            Json description_;
            std::vector<std::unique_ptr<MlaBuffer>> inputs_, outputs_;
            std::vector<View> input_views_, output_views_;
            std::unique_ptr<MlaModelWithBuffer> model_;
            bool loaded_ = false;
        };

        struct Family
        {
            std::string name;
            std::vector<std::string> layers;
            size_t width = 0, heads = 0, kv_heads = 0, capacity = 0, cached = 0, position = 0, window = 0;
            size_t head_dim = 0, attention_window = 0;
            float theta       = 1000000.f;
            float local_theta = 1000000.f;
            size_t tail_rows = 2, rope_width = 0, local_rope_width = 0;
            bool proportional = false, gate = false, rope_full_width = false;
            std::vector<std::unique_ptr<MlaBuffer>> keys, values, tails;
        };
    } // namespace

    struct LfmAudioModel::Impl
    {
        std::filesystem::path directory;
        Json config;
        std::map<std::string, std::unique_ptr<Table>> tables;
        std::map<std::string, std::unique_ptr<Unit>> units;
        Family backbone, encoder, depth, decoder;
        AudioModelSettings settings;
        bool lfm3 = false;
        std::deque<AudioCodeFrame> audio_history;
        View last_hidden;
        std::unique_ptr<AudioWaveformSynthesizer> waveform;
        std::unique_ptr<AudioFeatureExtractor> features;
        std::unique_ptr<Tokenizer> tokenizer;
        std::unique_ptr<minja::chat_template> chat_template;
        std::vector<AudioCodeFrame> pending_codes;
        std::recursive_mutex mutex;
        bool waveform_closed = false;
        AudioDecodeTimings decode_profile;

        Impl(const std::filesystem::path& path) : directory(path)
        {
            std::ifstream file(directory / "audio_runtime.json");
            if (!file) { throw std::runtime_error("Missing audio_runtime.json"); }
            file >> config;
            settings = audio_model_settings(config);
            validate_audio_lookup_shapes(config);
            lfm3      = settings.generation.version == 3;
            tokenizer = Tokenizer::from_hf_json(directory / "tokenizer.json");
            Json tokenizer_config;
            std::ifstream(directory / "tokenizer_config.json") >> tokenizer_config;
            auto special_token = [&](const char* name) {
                const auto& value = tokenizer_config.at(name);
                return value.is_string() ? value.get<std::string>() : value.at("content").get<std::string>();
            };
            std::ifstream template_file(directory / "chat_template.jinja");
            if (!template_file) { throw std::runtime_error("Missing audio chat template"); }
            std::string template_text((std::istreambuf_iterator<char>(template_file)), {});
            chat_template = std::make_unique<minja::chat_template>(template_text, special_token("bos_token"),
                                                                   special_token("eos_token"));
            settings.validate_tokenizer([&](const auto& token) { return tokenizer->token_to_id(token); },
                                        special_token("bos_token"), special_token("eos_token"));
            for (auto it = config.at("tables").begin(); it != config.at("tables").end(); ++it)
            {
                tables.emplace(it.key(), std::make_unique<Table>(directory / "tables", it.value()));
            }
            waveform = std::make_unique<AudioWaveformSynthesizer>(tables.at("window")->row(0));
            std::vector<float> filters;
            for (size_t index = 0; index < 128; ++index)
            {
                auto row = tables.at("mel_filters")->row(index);
                filters.insert(filters.end(), row.begin(), row.end());
            }
            features = std::make_unique<AudioFeatureExtractor>(tables.at("analysis_window")->row(0), filters, lfm3);
            MlaModelWithBuffer::read_env_vars();
            connect_mla_rt({});
            const auto& source  = config.at("source_config");
            const auto& options = config.at("options");
            initialize_family(backbone, "backbone", options.at("context_length"));
            if (!lfm3) { initialize_family(depth, "depth", 8); }
            else
            {
                const size_t encoded = (options.at("audio_frames").get<size_t>() + 7) / 8;
                initialize_family(encoder, "encoder", encoded);
                encoder.window = source.at("encoder").at("sliding_window");
            }
            const auto& detok           = config.at("detokenizer_config");
            const size_t decoder_tokens = options.at("decoder_frames").get<size_t>() * 6;
            const size_t window = lfm3 ? detok.at("decoder_window").get<size_t>() : detok.value("sliding_window", 30);
            initialize_family(decoder, "detokenizer", std::max<size_t>(128, decoder_tokens + window - 1));
            decoder.window = window;
        }
        ~Impl()
        {
            // Free only this model's registered executables. The process-global MLA
            // context can also be in use by another model in this process.
            units.clear();
        }
        Unit& unit(const std::string& name)
        {
            auto found = units.find(name);
            if (found == units.end())
            {
                found = units.emplace(name, std::make_unique<Unit>(directory, name, config.at("units").at(name))).first;
            }
            return *found->second;
        }
        void initialize_family(Family& family, const std::string& name, size_t capacity)
        {
            const Json* settings = nullptr;
            for (auto it = config.at("units").begin(); it != config.at("units").end(); ++it)
            {
                if (it.key().starts_with(name + "_n") && it.value().at("role") == "conv")
                {
                    settings = &it.value().at("native_config").at("lm_cfg");
                    break;
                }
                if (it.key().starts_with(name + "_n") && it.value().at("role") == "pre")
                {
                    settings = &it.value().at("native_config").at("lm_cfg");
                }
            }
            if (!settings) { throw std::invalid_argument("Missing audio transformer configuration"); }
            const auto& source      = *settings;
            const auto& attention   = source.at("attn_cfg");
            const auto& rope        = source.at("rope_cfg");
            family.name             = name;
            family.width            = source.at("hidden_size");
            family.heads            = attention.at("num_attention_heads");
            family.kv_heads         = attention.at("num_key_value_heads");
            family.head_dim         = attention.at("head_dim");
            family.attention_window = attention.value("sliding_window", size_t { 0 });
            family.layers           = source.at("layer_types").get<std::vector<std::string>>();
            family.theta            = rope.at("rope_theta");
            family.local_theta      = rope.at("rope_local_base_freq");
            family.rope_width       = rope.at("rope_dimension_count");
            family.local_rope_width = rope.at("sliding_rope_dimension_count").is_null() ?
                                          family.rope_width :
                                          rope.at("sliding_rope_dimension_count").get<size_t>();
            family.proportional     = rope.at("rope_scaling").at("rope_type") == "proportional";
            family.rope_full_width  = rope.value("rope_full_width", false);
            family.tail_rows        = source.at("conv_L_cache").get<size_t>() - 1;
            family.gate             = attention.value("attn_output_gate", false);
            family.capacity         = capacity;
            for (size_t index = 0; index < family.layers.size(); ++index)
            {
                auto make = [&](const std::string& kind, std::vector<size_t> shape) {
                    auto buffer =
                        std::make_unique<MlaBuffer>(name + "/" + kind + std::to_string(index), shape, "bfloat16", true);
                    buffer->allocate();
                    buffer->clear();
                    return buffer;
                };
                const bool conv = family.layers[index] == "conv";
                family.keys.push_back(conv ? nullptr : make("keys", { 1, family.kv_heads, capacity, family.head_dim }));
                family.values.push_back(conv ? nullptr :
                                               make("values", { 1, family.kv_heads, capacity, family.head_dim }));
                family.tails.push_back(conv ? make("tail", { 1, 1, family.tail_rows, family.width }) : nullptr);
            }
        }
        void reset_family(Family& family)
        {
            for (auto* buffers : { &family.keys, &family.values, &family.tails })
            {
                for (auto& buffer : *buffers)
                {
                    if (buffer) { buffer->clear(); }
                }
            }
            family.cached = family.position = 0;
        }
        void shift_cache(MlaBuffer& buffer, size_t begin, size_t count, const Family& family)
        {
            const size_t dim = family.head_dim;
            buffer.invalidate_cache();
            auto* data = static_cast<Eigen::bfloat16*>(buffer.get_virtual_addr());
            for (size_t head = 0; head < family.kv_heads; ++head)
            {
                auto* base = data + head * family.capacity * dim;
                std::memmove(base, base + begin * dim, count * dim * sizeof(Eigen::bfloat16));
            }
            buffer.flush_cache();
        }
        View run_family(Family& family, std::span<const float> embeddings, size_t length, size_t valid)
        {
            if (valid > length || embeddings.size() != length * family.width
                || family.cached + length > family.capacity)
            {
                throw std::invalid_argument("Audio transformer input exceeds its compiled cache contract");
            }
            const size_t dim         = family.head_dim;
            const std::string prefix = family.name + "_n" + std::to_string(length);
            auto& cache              = unit(prefix + "_cache" + std::to_string(family.capacity));
            View current;
            std::map<size_t, std::vector<float>> masks;
            std::optional<size_t> uploaded_window;
            using Rotary = std::pair<std::vector<float>, std::vector<float>>;
            std::map<std::tuple<size_t, size_t, uint32_t, bool>, Rotary> rotary_tables;
            for (size_t index = 0; index < family.layers.size(); ++index)
            {
                const auto layer = prefix + "_layer" + std::to_string(index);
                if (family.layers[index] == "conv")
                {
                    auto& conv = unit(layer + "_conv");
                    if (!current.buffer) { upload(conv.input("input"), embeddings); }
                    std::map<std::string, View> inputs {
                        { "conv_cache",
                          { family.tails[index].get(),
                            { 0, 0, 0, 0 },
                            { 1, 1, static_cast<uint32_t>(family.tail_rows), static_cast<uint32_t>(family.width) } } }
                    };
                    if (current.buffer) { inputs.emplace("input", current); }
                    conv.run(inputs);
                    auto tail = conv.output(1);
                    tail.buffer->invalidate_cache();
                    const auto* raw = static_cast<const Eigen::bfloat16*>(tail.buffer->get_virtual_addr());
                    // Padded prefill must retain the last real convolution rows,
                    // rather than advancing convolution state through padding.
                    family.tails[index]->upload(raw + (valid - 1) * family.width);
                    current = conv.output();
                    if (index + 1 == family.layers.size())
                    {
                        auto& final = unit(layer + "_final");
                        final.run({ { "input", current } });
                        current = final.output();
                    }
                }
                else
                {
                    const bool sliding    = family.layers[index] == "sliding_attention";
                    const size_t window   = sliding ? family.attention_window : family.window;
                    auto [mask, new_mask] = masks.try_emplace(window);
                    if (new_mask)
                    {
                        mask->second.assign(length * family.capacity, -0x1.fep127f);
                        for (size_t row = 0; row < length; ++row)
                        {
                            for (size_t column = 0; column < family.cached + valid; ++column)
                            {
                                const int64_t distance =
                                    static_cast<int64_t>(family.cached + row) - static_cast<int64_t>(column);
                                if (distance >= 0 && (!window || distance < static_cast<int64_t>(window)))
                                {
                                    mask->second[row * family.capacity + column] = 0.f;
                                }
                            }
                        }
                    }
                    if (uploaded_window != window)
                    {
                        upload(cache.input("attn_mask"), mask->second);
                        uploaded_window = window;
                    }
                    const size_t count        = (sliding ? family.local_rope_width : family.rope_width) / 2;
                    const size_t denominator  = !sliding && family.proportional ? dim : count * 2;
                    const float theta         = sliding ? family.local_theta : family.theta;
                    const bool proportional   = !sliding && family.proportional;
                    auto [rotary, new_rotary] = rotary_tables.try_emplace(
                        std::make_tuple(count, denominator, std::bit_cast<uint32_t>(theta), proportional));
                    auto& [real, imaginary] = rotary->second;
                    if (new_rotary)
                    {
                        real.resize(length * count);
                        imaginary.resize(real.size());
                        for (size_t row = 0; row < length; ++row)
                        {
                            for (size_t pair = 0; pair < count; ++pair)
                            {
                                const float phase = static_cast<float>(family.position + row)
                                                    / std::pow(theta, static_cast<float>(2 * pair) / denominator);
                                real[row * count + pair]      = std::cos(phase);
                                imaginary[row * count + pair] = std::sin(phase);
                            }
                        }
                        if (family.rope_full_width)
                        {
                            expand_audio_rotary_tables(real, imaginary, length, dim, proportional);
                        }
                    }
                    auto& pre = unit(layer + "_pre");
                    if (!current.buffer) { upload(pre.input("input"), embeddings); }
                    upload(pre.input("freq_real"), real);
                    upload(pre.input("freq_imag"), imaginary);
                    auto key       = View { family.keys[index].get(),
                                            { 0, 0, 0, 0 },
                                            { 1, static_cast<uint32_t>(family.kv_heads),
                                              static_cast<uint32_t>(family.capacity), static_cast<uint32_t>(dim) } };
                    auto value     = key;
                    value.buffer   = family.values[index].get();
                    auto key_delta = key, value_delta = value;
                    key_delta.begin[2] = value_delta.begin[2] = family.cached;
                    key_delta.shape[2] = value_delta.shape[2] = length;
                    pre.run(current.buffer ? std::map<std::string, View> { { "input", current } } :
                                             std::map<std::string, View> {},
                            { { 1, key_delta }, { 2, value_delta } });
                    cache.run({ { "input", pre.output() }, { "cached_keys", key }, { "cached_values", value } });
                    auto& post = unit(layer + "_post");
                    std::map<std::string, View> post_inputs {
                        { "input", current.buffer ? current :
                                                    View { &pre.input("input"),
                                                           { 0, 0, 0, 0 },
                                                           { 1, 1, static_cast<uint32_t>(length),
                                                             static_cast<uint32_t>(family.width) } } },
                        { "self_attn", cache.output() }
                    };
                    if (family.gate) { post_inputs.emplace("gate", pre.output(3)); }
                    post.run(post_inputs);
                    current = post.output();
                }
            }
            family.position += valid;
            family.cached += valid;
            if (family.window)
            {
                const auto keep = std::min(family.cached, family.window - 1);
                for (size_t index = 0; index < family.layers.size(); ++index)
                {
                    if (family.keys[index])
                    {
                        shift_cache(*family.keys[index], family.cached - keep, keep, family);
                        shift_cache(*family.values[index], family.cached - keep, keep, family);
                    }
                }
                family.cached = keep;
            }
            return current;
        }
    };

    LfmAudioModel::LfmAudioModel(const std::filesystem::path& directory) : impl_(std::make_unique<Impl>(directory)) {}
    LfmAudioModel::~LfmAudioModel() = default;
    size_t LfmAudioModel::hidden_size() const
    {
        return impl_->backbone.width;
    }
    AudioGenerationConfig LfmAudioModel::generation_config() const
    {
        return impl_->settings.generation;
    }
    const AudioModelSettings& LfmAudioModel::settings() const
    {
        return impl_->settings;
    }
    std::unique_ptr<AudioGenerationEngine> LfmAudioModel::make_generation_engine(AudioGenerationBackend& backend) const
    {
        const auto& generation = settings().generation;
        return std::make_unique<AudioGenerationEngine>(backend, generation.text_run, generation.audio_run, 0,
                                                       generation);
    }
    AudioSamplingOptions LfmAudioModel::sampling_options(std::string_view task) const
    {
        if (task == "asr") { return settings().task(NativeAudioTask::Asr).sampling; }
        if (task == "tts") { return settings().task(NativeAudioTask::Tts).sampling; }
        if (task == "interleaved") { return settings().task(NativeAudioTask::Interleaved).sampling; }
        throw std::invalid_argument("Unknown audio task");
    }
    void LfmAudioModel::reset()
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        for (auto* family : { &self.backbone, &self.encoder, &self.depth, &self.decoder })
        {
            self.reset_family(*family);
        }
        self.audio_history.clear();
        self.last_hidden = {};
        self.pending_codes.clear();
        self.waveform->reset();
        self.waveform_closed = false;
        self.decode_profile  = {};
    }

    void LfmAudioModel::forward(std::span<const float> embeddings)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        const size_t width = hidden_size(), group = self.config.at("options").at("group_size");
        if (embeddings.empty() || embeddings.size() % width)
        {
            throw std::invalid_argument("Invalid audio backbone input");
        }
        size_t offset = 0, last_valid = 0;
        while (offset < embeddings.size())
        {
            const size_t remaining = (embeddings.size() - offset) / width;
            const size_t length =
                remaining >= group || (remaining > 1 && self.backbone.cached + group <= self.backbone.capacity) ?
                    group :
                    1;
            last_valid = std::min(remaining, length);
            auto input = embeddings.subspan(offset, last_valid * width);
            std::vector<float> padded;
            if (last_valid < length)
            {
                padded.resize(length * width, 0.f);
                std::copy(input.begin(), input.end(), padded.begin());
                input = padded;
            }
            self.last_hidden = self.run_family(self.backbone, input, length, last_valid);
            offset += last_valid * width;
        }
        self.last_hidden.begin[2] = last_valid - 1;
        self.last_hidden.shape[2] = 1;
    }

    std::vector<float> LfmAudioModel::read_hidden()
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        if (!self.last_hidden.buffer) { throw std::logic_error("No audio backbone hidden state"); }
        return read_rows(self.last_hidden, self.last_hidden.begin[2], 1, hidden_size());
    }

    std::vector<float> LfmAudioModel::text_logits()
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        if (!self.last_hidden.buffer) { throw std::invalid_argument("No audio backbone hidden state"); }
        std::vector<float> logits;
        for (size_t index = 0;; ++index)
        {
            const auto name = "backbone_text_head" + std::to_string(index);
            if (!self.config.at("units").contains(name)) { break; }
            auto& head = self.unit(name);
            head.run({ { "hidden", self.last_hidden } });
            const auto view = head.output();
            auto part       = read_rows(view, 0, 1, view.shape.back());
            logits.insert(logits.end(), part.begin(), part.end());
        }
        return logits;
    }

    AudioCodeFrame LfmAudioModel::audio_codes(const AudioSamplingOptions& options, std::mt19937_64& random)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        if (!self.last_hidden.buffer) { throw std::invalid_argument("No audio backbone hidden state"); }
        auto& projection = self.unit("depth_input");
        projection.run({ { "hidden", self.last_hidden } });
        if (self.lfm3)
        {
            const size_t books   = self.settings.generation.codebooks,
                         width   = self.config.at("source_config").at("depthformer").at("hidden_size");
            auto input           = read_rows(projection.output(), 0, 1, width * books);
            auto mask            = self.tables.at("mask_embedding")->row(0);
            auto& prediction     = self.unit("depth_prediction");
            const auto& settings = self.config.at("source_config").at("depthformer");
            const size_t dim     = settings.at("head_dim");
            const float theta    = settings.at("rope_parameters").at("full_attention").at("rope_theta");
            std::vector<float> real(books * dim / 2), imaginary(real.size());
            for (size_t slot = 0; slot < books; ++slot)
            {
                for (size_t pair = 0; pair < dim / 2; ++pair)
                {
                    const float phase = static_cast<float>(slot) / std::pow(theta, static_cast<float>(2 * pair) / dim);
                    real[slot * dim / 2 + pair]      = std::cos(phase);
                    imaginary[slot * dim / 2 + pair] = std::sin(phase);
                }
            }
            const auto& rope =
                self.config.at("units").at("depth_prediction").at("native_config").at("lm_cfg").at("rope_cfg");
            if (rope.value("rope_full_width", false))
            {
                expand_audio_rotary_tables(real, imaginary, books, dim, false);
            }
            upload(prediction.input("freq_real"), real);
            upload(prediction.input("freq_imag"), imaginary);
            AudioCodeFrame result(books, 0);
            std::vector<bool> revealed(books, false);
            std::vector<size_t> order(books);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), random);
            const float penalty         = self.settings.repetition_penalty;
            const size_t history_window = self.settings.repetition_window;
            const size_t vocabulary     = self.settings.generation.audio_eos + 1;
            for (size_t pass = 0; pass < 3; ++pass)
            {
                std::vector<float> embedding(input);
                for (size_t slot = 0; slot < books; ++slot)
                {
                    auto previous = revealed[slot] ?
                                        self.tables.at("depth_embeddings_" + std::to_string(slot))->row(result[slot]) :
                                        mask;
                    for (size_t column = 0; column < width; ++column)
                    {
                        embedding[slot * width + column] += previous[column];
                    }
                }
                upload(prediction.input("hidden"), embedding);
                prediction.run();
                auto logits = read_rows(prediction.output(), 0, books, vocabulary);
                for (size_t pick = pass * 4; pick < (pass + 1) * 4; ++pick)
                {
                    const size_t slot = order[pick];
                    std::vector<float> scores(logits.begin() + slot * vocabulary,
                                              logits.begin() + (slot + 1) * vocabulary);
                    std::vector<bool> seen(vocabulary, false);
                    for (const auto& previous : self.audio_history) { seen[previous[slot]] = true; }
                    if (penalty != 1.f)
                    {
                        for (size_t token = 0; token < scores.size(); ++token)
                        {
                            if (seen[token])
                            {
                                scores[token] = scores[token] < 0 ? scores[token] * penalty : scores[token] / penalty;
                            }
                        }
                    }
                    result[slot]   = sample_audio_model_token(scores, options, random);
                    revealed[slot] = true;
                }
            }
            if (history_window && std::none_of(result.begin(), result.end(), [&](auto code) {
                    return code == self.settings.generation.audio_eos;
                }))
            {
                self.audio_history.push_back(result);
                while (self.audio_history.size() > history_window) { self.audio_history.pop_front(); }
            }
            return result;
        }
        self.reset_family(self.depth);
        auto input = read_rows(projection.output(), 0, 1, self.depth.width * 8);
        std::vector<float> previous(self.depth.width, 0.f);
        AudioCodeFrame result(8);
        for (size_t index = 0; index < result.size(); ++index)
        {
            std::vector<float> embedding(self.depth.width);
            for (size_t column = 0; column < embedding.size(); ++column)
            {
                embedding[column] = input[index * embedding.size() + column] + previous[column];
            }
            auto output = self.run_family(self.depth, embedding, 1, 1);
            auto& head  = self.unit("depth_head" + std::to_string(index));
            head.run({ { "hidden", output } });
            auto logits   = read_rows(head.output(), 0, 1, 2049);
            result[index] = sample_audio_model_token(logits, options, random);
            previous      = self.tables.at("depth_embeddings_" + std::to_string(index))->row(result[index]);
        }
        return result;
    }

    std::vector<float> LfmAudioModel::text_embedding(uint32_t token)
    {
        return impl_->tables.at("text_embeddings")->row(token);
    }
    std::vector<float> LfmAudioModel::audio_embedding(const AudioCodeFrame& codes)
    {
        const auto& contract = impl_->settings.generation;
        if (codes.size() != contract.codebooks) { throw std::invalid_argument("Invalid audio codebook count"); }
        std::vector<float> result(hidden_size(), 0.f);
        for (size_t index = 0; index < codes.size(); ++index)
        {
            if (codes[index] > contract.audio_eos) { throw std::out_of_range("Invalid audio generation code"); }
            auto row = impl_->tables.at("audio_embeddings")->row(index * (contract.audio_eos + 1) + codes[index]);
            for (size_t column = 0; column < result.size(); ++column) { result[column] += row[column]; }
        }
        for (auto& value : result) { value = static_cast<float>(Eigen::bfloat16(value)); }
        return result;
    }

    std::vector<float> LfmAudioModel::make_prompt(std::span<const AudioPromptMessage> messages,
                                                  std::optional<size_t> max_tokens,
                                                  std::optional<uint32_t> generation_marker)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        if (messages.empty()) { throw std::invalid_argument("Audio prompt needs at least one message"); }
        minja::chat_template_inputs inputs;
        inputs.messages = Json::array();
        std::vector<std::string> markers;
        for (size_t index = 0; index < messages.size(); ++index)
        {
            const auto& message = messages[index];
            if ((message.role != "system" && message.role != "user" && message.role != "assistant")
                || (message.role == "system" && index != 0) || message.audio_embeddings.size() % hidden_size())
            {
                throw std::invalid_argument("Invalid audio prompt role or dense embedding shape");
            }
            markers.push_back("\x1fLLIMA_AUDIO_CONTENT_" + std::to_string(index) + "\x1f");
            inputs.messages.push_back({ { "role", message.role }, { "content", markers.back() } });
        }
        auto rendered = self.chat_template->apply(inputs);
        std::vector<float> embeddings;
        const size_t capacity = self.config.at("options").at("context_length");
        const size_t budget   = std::min(max_tokens.value_or(capacity), capacity);
        auto check_budget     = [&](size_t tokens) {
            if (tokens > budget - embeddings.size() / hidden_size())
            {
                throw std::invalid_argument("Prompt and generation limit exceed the compiled context");
            }
        };
        auto append_text = [&](const std::string& text) {
            const auto tokens = self.tokenizer->encode(text, false);
            check_budget(tokens.size());
            for (auto token : tokens)
            {
                auto row = text_embedding(token);
                embeddings.insert(embeddings.end(), row.begin(), row.end());
            }
        };
        size_t offset = 0;
        for (size_t index = 0; index < messages.size(); ++index)
        {
            auto found = rendered.find(markers[index], offset);
            if (found == std::string::npos) { throw std::runtime_error("Audio chat template discarded a message"); }
            append_text(rendered.substr(offset, found - offset));
            append_text(messages[index].text);
            const auto& audio = messages[index].audio_embeddings;
            check_budget(audio.size() / hidden_size());
            embeddings.insert(embeddings.end(), audio.begin(), audio.end());
            offset = found + markers[index].size();
        }
        append_text(rendered.substr(offset));
        if (generation_marker)
        {
            check_budget(1);
            auto row = text_embedding(*generation_marker);
            embeddings.insert(embeddings.end(), row.begin(), row.end());
        }
        return embeddings;
    }

    std::string LfmAudioModel::decode_text(const std::vector<uint32_t>& tokens)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        return self.tokenizer->decode(tokens, true);
    }

    std::vector<float> LfmAudioModel::encode_mel(std::span<const float> features, size_t frames, size_t physical_frames)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        const size_t capacity = self.config.at("options").at("audio_frames");
        const size_t channels = self.config.at("source_config").at("encoder").at(self.lfm3 ? "dim_in" : "feat_in");
        if (!frames || frames > physical_frames || physical_frames > capacity || features.size() != channels * frames)
        {
            throw std::invalid_argument("Audio features exceed the compiled encoder shape");
        }
        std::vector<float> padded(capacity * channels, 0.f);
        for (size_t time = 0; time < frames; ++time)
        {
            for (size_t channel = 0; channel < channels; ++channel)
            {
                padded[time * channels + channel] = features[channel * frames + time];
            }
        }
        auto& stem = self.unit("encoder_subsampling_f" + std::to_string(capacity));
        upload(stem.input("features"), padded);
        for (size_t index = 0, divisor = 2; index < (self.lfm3 ? 2u : 3u); ++index, divisor *= 2)
        {
            std::vector<float> valid((capacity + divisor - 1) / divisor, 0.f);
            std::fill_n(valid.begin(), (physical_frames + divisor - 1) / divisor, 1.f);
            upload(stem.input("stage" + std::to_string(index + 1) + "_valid"), valid);
        }
        stem.run();
        auto current         = stem.output();
        const size_t encoded = (capacity + 7) / 8, valid = (frames + 7) / 8;
        if (self.lfm3)
        {
            self.reset_family(self.encoder);
            auto values   = read_rows(current, 0, encoded, self.encoder.width);
            current       = self.run_family(self.encoder, values, encoded, valid);
            auto& adapter = self.unit("encoder_n" + std::to_string(encoded) + "_adapter");
            adapter.run({ { "hidden", current } });
            return read_rows(adapter.output(), 0, valid, hidden_size());
        }
        std::vector<float> tokens(encoded, 0.f), attention(encoded * encoded, 0.f);
        std::fill_n(tokens.begin(), valid, 1.f);
        for (size_t row = 0; row < valid; ++row) { std::fill_n(attention.begin() + row * encoded, valid, 1.f); }
        const size_t layers = self.config.at("source_config").at("encoder").at("n_layers");
        for (size_t index = 0; index < layers; ++index)
        {
            auto& layer = self.unit("encoder_n" + std::to_string(encoded) + "_layer" + std::to_string(index));
            upload(layer.input("attention_valid"), attention);
            upload(layer.input("tokens_valid"), tokens);
            layer.run({ { "hidden", current } });
            current = layer.output();
        }
        auto& adapter = self.unit("encoder_n" + std::to_string(encoded) + "_adapter");
        adapter.run({ { "hidden", current } });
        return read_rows(adapter.output(), 0, valid, hidden_size());
    }

    std::vector<float> LfmAudioModel::encode_pcm(std::span<const float> pcm)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        auto mel = self.features->process(pcm);
        return encode_mel(mel.values, mel.frames, mel.frames);
    }

    std::vector<float> LfmAudioModel::decode_codes(std::span<const AudioCodeFrame> codes, bool finish)
    {
        auto& self = *impl_;
        std::lock_guard lock(self.mutex);
        if (self.waveform_closed) { throw std::logic_error("Audio output is finished; reset before another response"); }
        for (const auto& frame : codes)
        {
            if (frame.size() != self.settings.generation.codebooks)
            {
                throw std::invalid_argument("Invalid audio codebook count");
            }
            for (auto value : frame)
            {
                if (value >= self.settings.generation.audio_eos)
                {
                    throw std::out_of_range("End-of-audio codes cannot be decoded");
                }
            }
        }
        self.pending_codes.insert(self.pending_codes.end(), codes.begin(), codes.end());
        const size_t chunk = self.config.at("options").at("decoder_frames");
        std::vector<float> waveform;
        while (self.pending_codes.size() >= chunk || (finish && !self.pending_codes.empty()))
        {
            const size_t count = std::min(chunk, self.pending_codes.size()), width = self.decoder.width;
            const auto network_started = std::chrono::steady_clock::now();
            std::vector<float> input(chunk * 6 * width, 0.f);
            std::vector<float> codec_embeddings;
            if (self.lfm3)
            {
                std::vector<float> latents(chunk * 48, 0.f);
                for (size_t frame = 0; frame < count; ++frame)
                {
                    for (size_t book = 0; book < self.settings.generation.codebooks; ++book)
                    {
                        auto values = self.tables.at("fsq_codes")->row(self.pending_codes[frame][book]);
                        std::copy(values.begin(), values.end(), latents.begin() + frame * 48 + book * 4);
                    }
                }
                auto& projection = self.unit("detokenizer_input");
                upload(projection.input("codes"), latents);
                projection.run();
                codec_embeddings = read_rows(projection.output(), 0, count, width);
            }
            for (size_t frame = 0; frame < count; ++frame)
            {
                std::vector<float> mean(width, 0.f);
                if (self.lfm3) { std::copy_n(codec_embeddings.begin() + frame * width, width, mean.begin()); }
                else
                {
                    for (size_t codebook = 0; codebook < 8; ++codebook)
                    {
                        auto row = self.tables.at("decoder_embeddings")
                                       ->row(codebook * 2048 + self.pending_codes[frame][codebook]);
                        for (size_t column = 0; column < width; ++column) { mean[column] += row[column]; }
                    }
                    for (auto& value : mean) { value /= 8.f; }
                }
                for (size_t repeat = 0; repeat < 6; ++repeat)
                {
                    for (size_t column = 0; column < width; ++column)
                    {
                        input[(frame * 6 + repeat) * width + column] = mean[column];
                    }
                }
            }
            auto hidden    = self.run_family(self.decoder, input, chunk * 6, count * 6);
            auto& spectrum = self.unit("detokenizer_n" + std::to_string(chunk * 6) + "_spectrum");
            spectrum.run({ { "hidden", hidden } });
            auto spectral               = read_rows(spectrum.output(), 0, count * 6, 1282);
            const auto waveform_started = std::chrono::steady_clock::now();
            auto samples                = self.waveform->push(spectral);
            waveform.insert(waveform.end(), samples.begin(), samples.end());
            self.decode_profile.network_ms +=
                std::chrono::duration<double, std::milli>(waveform_started - network_started).count();
            self.decode_profile.waveform_cpu_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waveform_started).count();
            self.pending_codes.erase(self.pending_codes.begin(), self.pending_codes.begin() + count);
        }
        if (finish)
        {
            const auto waveform_started = std::chrono::steady_clock::now();
            auto tail                   = self.waveform->finish();
            waveform.insert(waveform.end(), tail.begin(), tail.end());
            self.decode_profile.waveform_cpu_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waveform_started).count();
            self.waveform_closed = true;
        }
        return waveform;
    }

    AudioDecodeTimings LfmAudioModel::decode_timings() const
    {
        std::lock_guard lock(impl_->mutex);
        return impl_->decode_profile;
    }

} // namespace simaai::llima
