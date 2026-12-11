#include "ZonosModel.hpp"
#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "Tokenizer.hpp"
#include "ZonosTiming.hpp"
#include "speech/ZonosGraphExecutor.hpp"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <regex>
#include <set>

namespace simaai::llima
{
    namespace
    {
        constexpr char FusedVocoderPart[] = "n4_zac_fused_layer0";

        using Json  = nlohmann::json;
        using Shape = std::vector<size_t>;
        using View  = std::span<const float>;
        size_t count(const Shape& shape)
        {
            size_t n = 1;
            for (auto dim : shape)
            {
                if (!dim || dim > std::numeric_limits<size_t>::max() / n)
                {
                    throw std::runtime_error("Invalid tensor dimensions");
                }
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
                {
                    throw std::runtime_error("Invalid safetensors header length");
                }
                std::string text(length, ' ');
                if (!file_->read(text.data(), length)) { throw std::runtime_error("Truncated safetensors header"); }
                header_ = Json::parse(text);
                start_  = sizeof(length) + length;
            }
            View get(const std::string& name)
            {
                if (auto i = cache_.find(name); i != cache_.end()) { return i->second; }
                const auto& d = header_.at(name);
                auto offset   = d.at("data_offsets").get<std::array<uint64_t, 2>>();
                size_t n      = count(d.at("shape").get<Shape>());
                auto dtype    = d.at("dtype").get<std::string>();
                size_t bytes  = dtype == "BF16" ? 2 : dtype == "F32" ? 4 : 0;
                if (!bytes || n > std::numeric_limits<size_t>::max() / bytes || offset[1] < offset[0]
                    || offset[1] - offset[0] != n * bytes)
                {
                    throw std::runtime_error("Invalid table " + name);
                }
                file_->seekg(start_ + offset[0]);
                ZonosTensor result(n);
                if (bytes == 4) { file_->read(reinterpret_cast<char*>(result.data()), n * 4); }
                else
                {
                    std::vector<uint16_t> v(n);
                    file_->read(reinterpret_cast<char*>(v.data()), n * 2);
                    std::transform(v.begin(), v.end(), result.begin(), zonos_unpack_bf16);
                }
                if (!*file_) { throw std::runtime_error("Truncated table " + name); }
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
            for (char& c : s) { c = std::tolower(static_cast<unsigned char>(c)); }
            return s;
        }
    } // namespace

    struct ZonosModel::Impl
    {
        std::shared_ptr<FileProvider> files;
        Json cfg, meta, specs, voices;
        SafeTables tables, voice_tables;
        std::unique_ptr<Tokenizer> tokenizer;
        std::array<float, 1u << 16> capped_logits;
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
        bool resident = false, pending_backbone = false;
        int block_rows = 0, block_valid = 0, block_position = 0, attention_layer = 0;
        std::vector<MlaBuffer*> bank, expert_outputs;
        std::map<int, MlaBufferSlice> histories;
        std::set<MlaBuffer*> cleared;

        explicit Impl(std::shared_ptr<FileProvider> f) :
            files(std::move(f)), cfg(Json::parse(*files->open_stream("devkit/config.json"))),
            meta(Json::parse(*files->open_stream("devkit/zonos_runtime.json"))),
            specs(Json::parse(*files->open_stream("devkit/zonos_parts.json"))),
            voices(Json::parse(*files->open_stream("devkit/voices.json"))),
            tables(files->open_stream("devkit/zonos_host.safetensors")),
            voice_tables(files->open_stream("devkit/voices.safetensors")),
            tokenizer(Tokenizer::from_hf_json(*files->open_stream("devkit/tokenizer.json")))
        {
            if (!specs.contains(FusedVocoderPart))
            {
                throw std::runtime_error(
                    "ZONOS requires a model package with the fused N4 vocoder (n4_zac_fused_layer0)");
            }
            const int abi = meta.value("backbone_abi", 1);
            if (abi != 1 && abi != 2) { throw std::runtime_error("Unknown ZONOS backbone ABI"); }
            resident        = abi == 2;
            const float cap = cfg.at("lm").at("loss_softcap");
            for (size_t bits = 0; bits < capped_logits.size(); ++bits)
            {
                capped_logits[bits] = zonos_softcap_logit(zonos_unpack_bf16(static_cast<uint16_t>(bits)), cap);
            }
            for (const auto& [key, spec] : specs.items())
            {
                const auto& ports = spec.at("inputs");
                auto has          = [&](const char* name) {
                    return std::any_of(ports.begin(), ports.end(), [&](const auto& p) { return p.at("name") == name; });
                };
                if ((has("bank") || has("bank_0")) && has("bank_0") != resident)
                {
                    throw std::runtime_error("Mismatched ZONOS bank ABI in " + key);
                }
                if (key.find("_moe_weightedsum_") != key.npos && has("weights") != resident)
                {
                    throw std::runtime_error("Mismatched ZONOS combine ABI in " + key);
                }
            }
            for (auto key : { "semantic_history", "head_history" }) { cfg["codec"][key] = meta.at(key); }
        }
        MlaBuffer* buffer(const std::string& slot, const Shape& shape)
        {
            std::string key = slot;
            for (auto dim : shape) { key += "_" + std::to_string(dim); }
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
            {
                shape.at(2) = meta.at("pipeline").at("max_num_tokens").get<size_t>();
            }
            return shape;
        }
        MlaPart& resolve(const std::string& key)
        {
            if (auto it = loaded.find(key); it != loaded.end()) { return it->second; }
            ZonosTiming::Span load_time("graph.load", key);
            const auto& spec = specs.at(key);
            MlaPart part;
            std::vector<MlaBufferSlice> in, out;
            const auto expert = key.find("_expert");
            const bool router = key.find("_router_layer") != std::string::npos;
            std::string latent_slot;
            if (router || expert != std::string::npos)
            {
                const auto layer = key.rfind("_layer", expert);
                if (layer == std::string::npos) { throw std::runtime_error("Missing MoE layer in " + key); }
                latent_slot = "moe_latent" + key.substr(layer, expert - layer);
            }
            for (const auto& t : spec.at("inputs"))
            {
                auto shape        = physical(t.at("name"), t.at("shape").get<Shape>());
                const bool shared = expert != std::string::npos && t.at("name") == "latent";
                std::string slot  = "ifm" + std::to_string(in.size());
                if (shared) { slot = latent_slot; }
                else if (t.at("name") == "out") { slot = "attention_out"; }
                else if (t.at("name") == "gate") { slot = "attention_gate"; }
                auto* b = buffer(slot, shape);
                if (slot == "attention_out") { part.post_input = b; }
                if (shared) { part.expert_latent = b; }
                in.emplace_back(b);
                part.inputs.push_back(b);
            }
            for (const auto& dims : spec.at("outputs"))
            {
                const bool shared = router && out.size() == 1;
                const bool cache  = key.find("_cache_token") != std::string::npos && out.empty();
                const auto slot   = cache ? "attention_out" : shared ? latent_slot : "ofm" + std::to_string(out.size());
                auto* b           = buffer(slot, dims.get<Shape>());
                if (cache) { part.cache_output = b; }
                if (shared) { part.router_latent = b; }
                out.emplace_back(b);
                part.outputs.push_back(b);
            }
            if ((router && !part.router_latent) || (expert != std::string::npos && !part.expert_latent))
            {
                throw std::runtime_error("Missing router-to-expert binding in " + key);
            }
            auto name  = "elf_files/" + spec.at("elf").get<std::string>();
            auto path  = files->get_path(name);
            part.model = std::make_unique<MlaModelWithBuffer>(path, in, out);
            part.model->load();
            files->release(name);
            return loaded.emplace(key, std::move(part)).first->second;
        }
        static ZonosTensor download(MlaBuffer& buffer, const std::string& key, View lookup = {})
        {
            ZonosTiming::Span readback("graph.download_unpack", key);
            std::vector<uint16_t> packed(count(buffer.get_shape()));
            {
                ZonosTiming::Span transfer("graph.download", key);
                buffer.download(packed.data());
            }
            ZonosTensor values(packed.size());
            if (lookup.empty()) { std::transform(packed.begin(), packed.end(), values.begin(), zonos_unpack_bf16); }
            else
            {
                std::transform(packed.begin(), packed.end(), values.begin(),
                               [&](uint16_t bits) { return lookup[bits]; });
            }
            return values;
        }

        using Bindings = std::map<uint8_t, MlaBufferSlice>;

        static void enqueue(const std::string& key, MlaPart& part, Bindings* inputs, Bindings* outputs)
        {
            ZonosTiming::Span timing("graph.enqueue", key);
            part.model->add_to_queue(inputs, outputs);
        }

        static void execute_queue(const std::string& boundary)
        {
            // A boundary charges the whole queued group, including preceding graphs.
            ZonosTiming::Span timing("graph.execute_queue", boundary);
            MlaModelWithBuffer::run_queue();
        }

        static MlaBufferSlice rows_at(MlaBuffer* b, size_t begin, const Shape& dims)
        {
            if (begin == 0 && dims == b->get_shape()) { return b; }
            if (begin + dims.at(2) > b->get_shape().at(2))
            {
                throw std::out_of_range("ZONOS row binding exceeds its allocation");
            }
            return { b, { 0, 0, static_cast<uint32_t>(begin), 0 }, std::vector<uint32_t>(dims.begin(), dims.end()) };
        }

        void begin_block(int rows, int valid, int position)
        {
            block_rows     = rows;
            block_valid    = valid;
            block_position = position;
            bank.clear();
            if (!position)
            {
                histories.clear();
                delta_read_slot.clear();
            }
        }

        void queue_experts(const std::string& prefix, std::span<const int> selected, const ZonosRoutes& routes)
        {
            const bool single  = prefix.starts_with("n1_");
            const size_t rows  = single ? 1 : block_rows;
            const size_t slots = single ? 2 : cfg.at("lm").at("n_experts").get<size_t>();
            const Shape weight_shape { 1, rows, 2, 3 * slots };
            std::vector<uint16_t> weights(count(weight_shape), 0);
            expert_outputs.assign(slots, nullptr);
            for (size_t i = 0; i < routes.ids.size(); ++i)
            {
                const size_t slot = single ? i : size_t(routes.ids[i]);
                float w           = routes.weights.at(i);
                for (size_t limb = 0; limb < 3; ++limb)
                {
                    auto bits                                 = std::bit_cast<uint32_t>(w) & 0xffff0000u;
                    weights.at((i * 3 + limb) * slots + slot) = bits >> 16;
                    w -= std::bit_cast<float>(bits);
                }
            }
            {
                ZonosTiming::Span transfer("graph.upload", prefix);
                buffer("route_weights", weight_shape)->upload(weights.data());
            }
            for (int e : selected)
            {
                const auto key = prefix + std::to_string(e);
                ZonosTiming::Span call("graph.call", key);
                auto& part = resolve(key);
                if (!active_latent || active_latent != part.expert_latent)
                {
                    throw std::logic_error("Missing resident router latent");
                }
                size_t slot             = single ? size_t(e != routes.ids.front()) : size_t(e);
                auto* output            = buffer("expert_result" + std::to_string(slot), part.outputs[0]->get_shape());
                expert_outputs.at(slot) = output;
                Bindings out { { 0, output } };
                enqueue(key, part, nullptr, &out);
            }
            active_latent = nullptr;
        }

        ZonosOutputs run_resident(const std::string& key, const ZonosInputs& data, View lookup)
        {
            auto& part            = resolve(key);
            const auto& spec      = specs.at(key);
            const auto split      = key.find('_');
            const auto rows       = std::stoul(key.substr(1, split - 1));
            const auto layer_tag  = key.rfind("_layer");
            const auto kind       = key.substr(split + 1, layer_tag == key.npos ? key.npos : layer_tag - split - 1);
            const int layer       = layer_tag == key.npos ? attention_layer : std::stoi(key.substr(layer_tag + 6));
            const auto state_name = "layer" + std::to_string(layer);
            const bool linear     = kind == "linear_fused";
            const bool pre        = kind == "pre";
            const bool cache      = kind.starts_with("cache_token");
            const bool router     = kind == "router";
            const bool head       = kind == "audio_head";
            if (pre) { attention_layer = layer; }
            auto& read = delta_read_slot[state_name];
            Bindings in, out;
            for (size_t i = 0; i < part.inputs.size(); ++i)
            {
                const auto& name = spec.at("inputs")[i].at("name").get_ref<const std::string&>();
                const auto& dims = part.inputs[i]->get_shape();
                if (name.starts_with("bank_"))
                {
                    auto* source = bank.at(std::stoul(name.substr(5)));
                    in.emplace(i, rows_at(source, source->get_shape()[2] == rows ? 0 : block_valid - 1, dims));
                }
                else if (name.starts_with("expert_"))
                {
                    auto* value = expert_outputs.at(std::stoul(name.substr(7)));
                    in.emplace(i, value ? value : zero(dims));
                }
                else if (name == "weights") { in.emplace(i, buffer("route_weights", dims)); }
                else if (name == "history")
                {
                    auto it = histories.find(layer);
                    in.emplace(i, it == histories.end() ? MlaBufferSlice(zero(dims)) : it->second);
                }
                else if (name == "delta")
                {
                    in.emplace(i,
                               !block_position ? zero(dims) : buffer(state_name + "_d" + std::to_string(read), dims));
                }
                else if (name == "cached_keys" || name == "cached_values")
                {
                    in.emplace(i, buffer(state_name + name, dims));
                }
                else if (name == "input" || name == "gate" || name == "out")
                {
                    in.emplace(i, buffer("gqa_" + name, dims));
                }
                else
                {
                    ZonosTiming::Span prepare("graph.pack_upload", key);
                    auto values = data.at(name);
                    if (values.size() != count(dims)) { throw std::runtime_error("Bad input " + key + "/" + name); }
                    std::vector<uint16_t> packed(values.size());
                    std::transform(values.begin(), values.end(), packed.begin(), zonos_pack_bf16);
                    auto* b = buffer(key + "_" + name, dims);
                    {
                        ZonosTiming::Span transfer("graph.upload", key);
                        b->upload(packed.data());
                    }
                    in.emplace(i, b);
                }
            }
            for (size_t i = 0; i < part.outputs.size(); ++i)
            {
                const auto& dims = part.outputs[i]->get_shape();
                if (linear && i == 1)
                {
                    auto* b = buffer(state_name + "_history" + std::to_string(1 - read), dims);
                    out.emplace(i, b);
                    Shape tail = dims;
                    tail[2]    = cfg.at("lm").at("gdn_kernel").get<size_t>() - 1;
                    histories.insert_or_assign(layer, rows_at(b, block_valid - 1, tail));
                }
                else if (linear && i == 2)
                {
                    out.emplace(i, buffer(state_name + "_d" + std::to_string(1 - read), dims));
                }
                else if (pre && (i == 1 || i == 2))
                {
                    std::string name = i == 1 ? "cached_keys" : "cached_values";
                    auto* b          = buffer(state_name + name, physical(name, dims));
                    if (!block_position) { b->clear(); }
                    out.emplace(i, rows_at(b, block_position, dims));
                }
                else if (pre || cache)
                {
                    out.emplace(i, buffer(cache ? "gqa_out" : i == 0 ? "gqa_input" : "gqa_gate", dims));
                }
                else if (!router && !head)
                {
                    auto* b = buffer("bank_" + std::to_string(bank.size()), dims);
                    bank.push_back(b);
                    out.emplace(i, b);
                }
            }
            enqueue(key, part, &in, &out);
            pending_backbone = true;
            if (linear) { read = 1 - read; }
            ZonosOutputs result(part.outputs.size());
            if (router || head)
            {
                execute_queue(key);
                pending_backbone = false;
                result.front()   = download(*part.outputs.front(), key, lookup);
                active_latent    = part.router_latent;
            }
            return result;
        }

        MlaBuffer* zero(const Shape& dims)
        {
            auto* b = buffer("zero", dims);
            if (!cleared.contains(b))
            {
                b->clear();
                cleared.insert(b);
            }
            return b;
        }

        void experts(const std::string& prefix, std::span<const int> selected, const ZonosExpertResult& consume)
        {
            std::vector<MlaBuffer*> slots;
            slots.reserve(selected.size());
            for (int expert : selected)
            {
                const auto key = prefix + std::to_string(expert);
                ZonosTiming::Span call("graph.call", key);
                auto& part = resolve(key);
                if (!active_latent || part.expert_latent != active_latent)
                {
                    throw std::logic_error("Expert group requires its completed router");
                }
                auto* output = buffer("expert_result" + std::to_string(slots.size()), part.outputs.at(0)->get_shape());
                std::map<uint8_t, MlaBufferSlice> override { { 0, output } };
                enqueue(key, part, nullptr, &override);
                slots.push_back(output);
            }
            execute_queue(prefix);
            active_latent = nullptr;
            for (size_t i = 0; i < slots.size(); ++i)
            {
                expert_readback.resize(count(slots[i]->get_shape()));
                {
                    ZonosTiming::Span transfer("graph.download", prefix);
                    slots[i]->download(expert_readback.data());
                }
                consume(selected[i], expert_readback);
            }
        }

        ZonosCodecOutputs run_codec(const std::string& key, const ZonosCodecInputs& data)
        {
            ZonosTiming::Span call("graph.call", key);
            auto& part        = resolve(key);
            const auto& ports = specs.at(key).at("inputs");
            if (data.size() != ports.size()) { throw std::runtime_error("Incorrect inputs for " + key); }
            for (size_t i = 0; i < ports.size(); ++i)
            {
                const auto& name = ports[i].at("name").get_ref<const std::string&>();
                auto values      = data.at(name);
                auto* input      = part.inputs[i];
                if (values.size() != input->get_num_elems())
                {
                    throw std::runtime_error("Bad " + key + " input " + name);
                }
                auto port     = std::string_view(name).substr(name.rfind('_') + 1);
                const bool kv = port.size() >= 2 && (port[0] == 'k' || port[0] == 'v')
                                && std::isdigit(static_cast<unsigned char>(port[1]));
                ZonosTiming::Span transfer(kv ? "graph.kv_upload" : "graph.upload", key);
                input->upload(values.data());
            }
            {
                ZonosTiming::Span execution("graph.execute_one", key);
                part.model->run();
            }
            ZonosCodecOutputs result;
            for (auto* output : part.outputs)
            {
                auto& packed = result.emplace_back(output->get_num_elems());
                ZonosTiming::Span transfer("graph.download", key);
                output->download(packed.data());
            }
            return result;
        }

        ZonosOutputs run(const std::string& key, const ZonosInputs& data, View lookup = {})
        {
            ZonosTiming::Span call("graph.call", key);
            if (resident) { return run_resident(key, data, lookup); }
            auto& part    = resolve(key);
            active_latent = nullptr;
            if (part.post_input != pending_cache)
            {
                throw std::logic_error("Attention post requires its queued cache");
            }
            auto& spec          = specs.at(key);
            size_t index        = 0;
            unsigned* read_slot = nullptr;
            std::map<uint8_t, MlaBufferSlice> input_overrides, output_overrides;
            if (data.size() != part.inputs.size()) { throw std::runtime_error("Incorrect inputs for " + key); }
            for (const auto& t : spec.at("inputs"))
            {
                std::string name = t.at("name");
                Shape dims = t.at("shape"), p = physical(name, dims);
                auto values       = data.at(name);
                MlaBuffer* target = part.inputs[index];
                if (target == part.post_input)
                {
                    if (!values.empty()) { throw std::logic_error("Attention output already resides on MLA"); }
                    ++index;
                    continue;
                }
                if (name == "delta")
                {
                    constexpr int delta_output = 2;
                    if (spec.at("outputs").at(delta_output).get<Shape>() != dims)
                    {
                        throw std::runtime_error("GDN state shape changed in " + key);
                    }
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
                if (values.size() != count(dims)) { throw std::runtime_error("Bad " + key + " input " + name); }
                ZonosTiming::Span prepare("graph.pack_upload", key);
                std::vector<uint16_t> encoded(count(p));
                if (p == dims) { std::transform(values.begin(), values.end(), encoded.begin(), zonos_pack_bf16); }
                else
                {
                    const size_t plane  = dims.at(2) * dims.at(3);
                    const size_t stride = p.at(2) * p.at(3);
                    for (size_t src = 0, dst = 0; src < values.size(); src += plane, dst += stride)
                    {
                        auto row = values.subspan(src, plane);
                        std::transform(row.begin(), row.end(), encoded.begin() + dst, zonos_pack_bf16);
                    }
                }
                {
                    ZonosTiming::Span transfer("graph.upload", key);
                    target->upload(encoded.data());
                }
                ++index;
            }
            if (part.cache_output || part.post_input)
            {
                enqueue(key, part, &input_overrides, &output_overrides);
                if (part.cache_output)
                {
                    pending_cache = part.cache_output;
                    return { ZonosTensor {} };
                }
                execute_queue(key);
                pending_cache = nullptr;
            }
            else
            {
                ZonosTiming::Span execution("graph.execute_one", key);
                part.model->run(&input_overrides, &output_overrides);
            }
            if (part.router_latent) { active_latent = part.router_latent; }
            if (read_slot) { *read_slot = 1 - *read_slot; }
            ZonosOutputs result;
            for (size_t i = 0; i < part.outputs.size(); ++i)
            {
                if (output_overrides.contains(i) || part.outputs[i] == part.router_latent)
                {
                    result.emplace_back();
                    continue;
                }
                result.push_back(download(*part.outputs[i], key, lookup));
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
        synthesize_with_mode(ZonosWaveformMode::Synchronous, text, voice, language, seed, max_rows, audio, keep,
                             conditioning);
    }

    void ZonosModel::synthesize_with_mode(ZonosWaveformMode mode,
                                          const std::string& text,
                                          const std::string& voice,
                                          const std::string& language,
                                          uint32_t seed,
                                          int max_rows,
                                          const std::function<void(View)>& audio,
                                          const std::function<bool()>& keep,
                                          const ZonosConditioning& conditioning)
    {
        ZonosTiming::Request trace;
        ZonosTiming::Span synthesis("synthesis");
        auto& b = *impl_;
        std::lock_guard lock(b.mutex);
        const auto& gen  = b.cfg.at("generation");
        std::string lang = lowercase(language);
        std::replace(lang.begin(), lang.end(), '-', '_');
        if (!gen.at("languages").contains(lang)) { throw std::invalid_argument("Unsupported ZONOS language"); }
        auto speaker = conditioning.speaker_embedding;
        if (speaker.empty())
        {
            std::string preset;
            for (const auto& [name, unused] : b.voices.items())
            {
                if (lowercase(name) == lowercase(voice))
                {
                    preset = name;
                    break;
                }
            }
            if (preset.empty()) { throw std::invalid_argument("Unknown ZONOS preset: " + voice); }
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
        ZonosResidentCalls resident;
        resident.capped_logits = [&](View bank) {
            return std::move(b.run("n1_audio_head_layer0", { { "bank", bank } }, b.capped_logits).at(0));
        };
        if (b.resident)
        {
            resident.begin = [&](int r, int v, int p) {
                b.begin_block(r, v, p);
            };
            resident.experts = [&](const std::string& key, std::span<const int> ids, const ZonosRoutes& routes) {
                b.queue_experts(key, ids, routes);
            };
        }
        ZonosGraphExecutor engine(
            b.cfg, b.meta.at("pipeline"), [&](const std::string& name) { return b.tables.get(name); },
            [&](const std::string& name, const ZonosInputs& input) { return b.run(name, input); },
            [&](const ZonosCodecInputs& input) { return b.run_codec(FusedVocoderPart, input); },
            [&](const std::string& prefix, std::span<const int> selected, const ZonosExpertResult& consume) {
                b.experts(prefix, selected, consume);
            },
            std::move(resident));
        try
        {
            engine.speak(tokens, speaker, buckets, gen.at("silence_prefill_frames"), s, seed, max_rows, audio, keep, {},
                         ZonosOutput::AudioOnly, mode);
            // Cancellation can return between prefill blocks with a mixer queued.
            if (b.pending_backbone) { MlaModelWithBuffer::discard_queue(); }
            b.pending_backbone = false;
        }
        catch (...)
        {
            MlaModelWithBuffer::discard_queue();
            b.pending_backbone = false;
            b.pending_cache    = nullptr;
            b.active_latent    = nullptr;
            throw;
        }
    }
} // namespace simaai::llima
