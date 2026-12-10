#include "ZonosModel.hpp"
#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "Tokenizer.hpp"
#include "ZonosGraphExecutor.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <regex>

namespace simaai::llima
{
    namespace
    {
        using Json  = nlohmann::json;
        using Shape = std::vector<size_t>;
        using View  = std::span<const float>;
        size_t count(const Shape& shape)
        {
            size_t n = 1;
            for (auto dim : shape)
            {
                if (!dim || dim > std::numeric_limits<size_t>::max() / n)
                    throw std::runtime_error("Invalid tensor dimensions");
                n *= dim;
            }
            return n;
        }

        // Only the small CPU-side table subset is opened here. Projected MLA weights
        // come exclusively from the ELF selected by LLiMa.
        class SafeTables
        {
            std::unique_ptr<std::istream> file_;
            Json header_;
            uint64_t start_ = 0;
            std::map<std::string, ZonosTensor> cache_;

        public:

            explicit SafeTables(std::unique_ptr<std::istream> input) : file_(std::move(input))
            {
                uint64_t length = 0;
                if (!file_->read(reinterpret_cast<char*>(&length), sizeof(length)) || length > 64 * 1024 * 1024)
                    throw std::runtime_error("Invalid safetensors header length");
                std::string text(length, ' ');
                if (!file_->read(text.data(), length)) throw std::runtime_error("Truncated safetensors header");
                header_ = Json::parse(text);
                start_  = sizeof(length) + length;
            }
            View get(const std::string& name)
            {
                if (auto i = cache_.find(name); i != cache_.end()) return i->second;
                const auto& d = header_.at(name);
                auto offset   = d.at("data_offsets").get<std::array<uint64_t, 2>>();
                size_t n      = count(d.at("shape").get<Shape>());
                auto dtype    = d.at("dtype").get<std::string>();
                size_t bytes  = dtype == "BF16" ? 2 : dtype == "F32" ? 4 : 0;
                if (!bytes || n > std::numeric_limits<size_t>::max() / bytes || offset[1] < offset[0]
                    || offset[1] - offset[0] != n * bytes)
                    throw std::runtime_error("Invalid table " + name);
                file_->seekg(start_ + offset[0]);
                ZonosTensor result(n);
                if (bytes == 4) file_->read(reinterpret_cast<char*>(result.data()), n * 4);
                else
                {
                    std::vector<uint16_t> v(n);
                    file_->read(reinterpret_cast<char*>(v.data()), n * 2);
                    for (size_t i = 0; i < n; ++i) result[i] = std::bit_cast<float>(uint32_t(v[i]) << 16);
                }
                if (!*file_) throw std::runtime_error("Truncated table " + name);
                return cache_.emplace(name, std::move(result)).first->second;
            }
        };

        struct MlaPart
        {
            std::vector<MlaBuffer*> inputs, outputs;
            MlaBuffer* expert_latent = nullptr;
            MlaBuffer* router_latent = nullptr;
            MlaBuffer* cache_output  = nullptr;
            MlaBuffer* post_input    = nullptr;
            std::unique_ptr<MlaModelWithBuffer> model;
        };

        std::string lowercase(std::string s)
        {
            for (char& c : s) c = std::tolower(static_cast<unsigned char>(c));
            return s;
        }
    } // namespace

    struct ZonosModel::Impl
    {
        std::shared_ptr<FileProvider> files;
        Json cfg, meta, specs, voices;
        SafeTables tables, voice_tables;
        std::unique_ptr<Tokenizer> tokenizer;
        std::map<std::string, std::unique_ptr<MlaBuffer>> pool;
        std::map<std::string, MlaPart> loaded;
        // Prefill and decode share each layer's two BF16 delta matrices.
        std::map<std::string, unsigned> delta_read_slot;
        // Only the experts dispatched by the most recently completed router may
        // consume its output. resolve() binds both ends to the same DMA buffer.
        MlaBuffer* active_latent = nullptr;
        MlaBuffer* pending_cache = nullptr;
        std::vector<uint16_t> expert_readback;
        std::mutex mutex;

        explicit Impl(std::shared_ptr<FileProvider> f) :
            files(std::move(f)), cfg(Json::parse(*files->open_stream("devkit/config.json"))),
            meta(Json::parse(*files->open_stream("devkit/zonos_runtime.json"))),
            specs(Json::parse(*files->open_stream("devkit/zonos_parts.json"))),
            voices(Json::parse(*files->open_stream("devkit/voices.json"))),
            tables(files->open_stream("devkit/zonos_host.safetensors")),
            voice_tables(files->open_stream("devkit/voices.safetensors")),
            tokenizer(Tokenizer::from_hf_json(*files->open_stream("devkit/tokenizer.json")))
        {
            for (auto key : { "semantic_history", "head_history" }) cfg["codec"][key] = meta.at(key);
        }
        MlaBuffer* buffer(const std::string& slot, const Shape& shape)
        {
            std::string key = slot;
            for (auto dim : shape) key += "_" + std::to_string(dim);
            auto& entry = pool[key];
            if (!entry)
            {
                auto value = std::make_unique<MlaBuffer>(key, shape, "bfloat16", true);
                value->allocate();
                entry = std::move(value);
            }
            return entry.get();
        }
        Shape physical(const std::string& name, Shape shape) const
        {
            if (name == "cached_keys" || name == "cached_values")
                shape.at(2) = meta.at("pipeline").at("max_num_tokens").get<size_t>();
            return shape;
        }
        MlaPart& resolve(const std::string& key)
        {
            if (auto it = loaded.find(key); it != loaded.end()) return it->second;
            const auto& spec = specs.at(key);
            MlaPart part;
            std::vector<MlaBufferSlice> in, out;
            const auto expert = key.find("_expert");
            const bool router = key.find("_router_layer") != std::string::npos;
            std::string latent_slot;
            if (router || expert != std::string::npos)
            {
                const auto layer = key.rfind("_layer", expert);
                if (layer == std::string::npos) throw std::runtime_error("Missing MoE layer in " + key);
                latent_slot = "moe_latent" + key.substr(layer, expert - layer);
            }
            for (const auto& t : spec.at("inputs"))
            {
                auto shape        = physical(t.at("name"), t.at("shape").get<Shape>());
                const bool shared = expert != std::string::npos && t.at("name") == "latent";
                std::string slot  = "ifm" + std::to_string(in.size());
                if (shared) slot = latent_slot;
                else if (t.at("name") == "out")
                    slot = "attention_out";
                else if (t.at("name") == "gate")
                    slot = "attention_gate";
                auto* b = buffer(slot, shape);
                if (slot == "attention_out") part.post_input = b;
                if (shared) part.expert_latent = b;
                in.emplace_back(b);
                part.inputs.push_back(b);
            }
            for (const auto& dims : spec.at("outputs"))
            {
                const bool shared = router && out.size() == 1;
                const bool cache  = key.find("_cache_token") != std::string::npos && out.empty();
                const auto slot   = cache ? "attention_out" : shared ? latent_slot : "ofm" + std::to_string(out.size());
                auto* b           = buffer(slot, dims.get<Shape>());
                if (cache) part.cache_output = b;
                if (shared) part.router_latent = b;
                out.emplace_back(b);
                part.outputs.push_back(b);
            }
            if ((router && !part.router_latent) || (expert != std::string::npos && !part.expert_latent))
                throw std::runtime_error("Missing router-to-expert binding in " + key);
            auto name  = "elf_files/" + spec.at("elf").get<std::string>();
            auto path  = files->get_path(name);
            part.model = std::make_unique<MlaModelWithBuffer>(path, in, out);
            part.model->load();
            files->release(name);
            return loaded.emplace(key, std::move(part)).first->second;
        }
        static ZonosTensor download(MlaBuffer& buffer)
        {
            std::vector<uint16_t> packed(count(buffer.get_shape()));
            buffer.download(packed.data());
            ZonosTensor values(packed.size());
            for (size_t i = 0; i < values.size(); ++i) values[i] = std::bit_cast<float>(uint32_t(packed[i]) << 16);
            return values;
        }

        void experts(const std::string& prefix, std::span<const int> selected, const ZonosExpertResult& consume)
        {
            std::vector<MlaBuffer*> slots;
            slots.reserve(selected.size());
            for (int expert : selected)
            {
                auto& part = resolve(prefix + std::to_string(expert));
                if (!active_latent || part.expert_latent != active_latent)
                    throw std::logic_error("Expert group requires its completed router");
                auto* output = buffer("expert_result" + std::to_string(slots.size()), part.outputs.at(0)->get_shape());
                std::map<uint8_t, MlaBufferSlice> override { { 0, output } };
                part.model->add_to_queue(nullptr, &override);
                slots.push_back(output);
            }
            MlaModelWithBuffer::run_queue();
            active_latent = nullptr;
            for (size_t i = 0; i < slots.size(); ++i)
            {
                expert_readback.resize(count(slots[i]->get_shape()));
                slots[i]->download(expert_readback.data());
                consume(selected[i], expert_readback);
            }
        }

        ZonosOutputs run(const std::string& key, const ZonosInputs& data)
        {
            auto& part    = resolve(key);
            active_latent = nullptr;
            if (part.post_input != pending_cache) throw std::logic_error("Attention post requires its queued cache");
            auto& spec          = specs.at(key);
            size_t index        = 0;
            unsigned* read_slot = nullptr;
            std::map<uint8_t, MlaBufferSlice> input_overrides, output_overrides;
            if (data.size() != part.inputs.size()) throw std::runtime_error("Incorrect inputs for " + key);
            for (const auto& t : spec.at("inputs"))
            {
                std::string name = t.at("name");
                Shape dims = t.at("shape"), p = physical(name, dims);
                auto values       = data.at(name);
                MlaBuffer* target = part.inputs[index];
                if (target == part.post_input)
                {
                    if (!values.empty()) throw std::logic_error("Attention output already resides on MLA");
                    ++index;
                    continue;
                }
                if (name == "delta")
                {
                    constexpr int delta_output = 2;
                    if (spec.at("outputs").at(delta_output).get<Shape>() != dims)
                        throw std::runtime_error("GDN state shape changed in " + key);
                    const auto layer = key.substr(key.find('_') + 1);
                    read_slot        = &delta_read_slot[layer];
                    target           = buffer(layer + "_delta" + std::to_string(*read_slot), dims);
                    auto* next       = buffer(layer + "_delta" + std::to_string(1 - *read_slot), dims);
                    input_overrides.emplace(index, target);
                    output_overrides.emplace(delta_output, next);
                    // An empty view means the preceding graph owns this state.
                    // Each new request supplies a full zero matrix on first use.
                    if (values.empty())
                    {
                        ++index;
                        continue;
                    }
                }
                if (values.size() != count(dims)) throw std::runtime_error("Bad " + key + " input " + name);
                std::vector<uint16_t> encoded(count(p));
                for (size_t i = 0; i < values.size(); ++i)
                {
                    auto u     = std::bit_cast<uint32_t>(values[i]);
                    size_t dst = i;
                    if (p != dims)
                    {
                        size_t plane = dims[2] * dims[3];
                        dst          = (i / plane) * p[2] * p[3] + i % plane;
                    }
                    encoded[dst] = static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                }
                target->upload(encoded.data());
                ++index;
            }
            if (part.cache_output || part.post_input)
            {
                part.model->add_to_queue(&input_overrides, &output_overrides);
                if (part.cache_output)
                {
                    pending_cache = part.cache_output;
                    return { ZonosTensor {} };
                }
                MlaModelWithBuffer::run_queue();
                pending_cache = nullptr;
            }
            else
            {
                part.model->run(&input_overrides, &output_overrides);
            }
            if (part.router_latent) active_latent = part.router_latent;
            if (read_slot) *read_slot = 1 - *read_slot;
            ZonosOutputs result;
            for (size_t i = 0; i < part.outputs.size(); ++i)
            {
                if (output_overrides.contains(i) || part.outputs[i] == part.router_latent)
                {
                    result.emplace_back();
                    continue;
                }
                result.push_back(download(*part.outputs[i]));
            }
            return result;
        }
    };

    ZonosModel::ZonosModel(const std::filesystem::path& root) : ZonosModel(root, nullptr) {}
    ZonosModel::ZonosModel(const std::filesystem::path& root, std::shared_ptr<FileProvider> f) :
        impl_(std::make_unique<Impl>(f ? std::move(f) : std::make_shared<DiskFileProvider>(root)))
    {}
    ZonosModel::~ZonosModel() = default;

    void ZonosModel::synthesize(const std::string& text,
                                const std::string& voice,
                                const std::string& language,
                                uint32_t seed,
                                int max_rows,
                                const std::function<void(View)>& audio,
                                const std::function<bool()>& keep,
                                const ZonosConditioning& conditioning)
    {
        auto& b = *impl_;
        std::lock_guard lock(b.mutex);
        const auto& gen  = b.cfg.at("generation");
        std::string lang = lowercase(language);
        std::replace(lang.begin(), lang.end(), '-', '_');
        if (!gen.at("languages").contains(lang)) throw std::invalid_argument("Unsupported ZONOS language");
        auto speaker = conditioning.speaker_embedding;
        if (speaker.empty())
        {
            std::string preset;
            for (const auto& [name, unused] : b.voices.items())
                if (lowercase(name) == lowercase(voice))
                {
                    preset = name;
                    break;
                }
            if (preset.empty()) throw std::invalid_argument("Unknown ZONOS preset: " + voice);
            speaker = b.voice_tables.get(preset + ".embedding");
        }
        else if (!voice.empty()
                 || !std::all_of(speaker.begin(), speaker.end(), [](float x) { return std::isfinite(x); }))
        {
            throw std::invalid_argument("Provide one preset or one finite speaker vector");
        }
        auto buckets = zonos_condition_buckets(b.cfg.at("lm"), conditioning.values);
        auto ids     = b.tokenizer->encode(std::regex_replace(text, std::regex(R"(\s*[^\S ]\s*)"), " "), true);
        ZonosRow tokens(ids.begin(), ids.end());
        ZonosSampling s { gen.at("temperature"),         gen.at("top_p"), gen.at("min_p"),
                          gen.at("repetition_penalty"),  gen.at("topk"),  gen.at("repetition_window"),
                          gen.at("repetition_codebooks") };
        ZonosGraphExecutor engine(
            b.cfg, b.meta.at("pipeline"), [&](const std::string& name) { return b.tables.get(name); },
            [&](const std::string& name, const ZonosInputs& input) { return b.run(name, input); },
            [&](const std::string& prefix, std::span<const int> selected, const ZonosExpertResult& consume) {
                b.experts(prefix, selected, consume);
            });
        try
        {
            engine.speak(tokens, speaker, buckets, gen.at("silence_prefill_frames"), s, seed, max_rows, audio, keep);
        }
        catch (...)
        {
            MlaModelWithBuffer::discard_queue();
            b.pending_cache = nullptr;
            b.active_latent = nullptr;
            throw;
        }
    }
} // namespace simaai::llima
