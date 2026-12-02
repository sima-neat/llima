#include "language/AttentionCache.hpp"
#include "language/speculative/Gemma4MtpHelpers.hpp"

#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

// The planner only passes buffer identities to its caller. This executable has no MLA dependency.
namespace simaai::llima
{
    class MlaBuffer
    {
    public:

        std::string Name;
    };
} // namespace simaai::llima

namespace
{
    using namespace simaai::llima;
    using enum LayerType;

    void Require(bool passed, const std::string& message)
    {
        if (!passed)
        {
            throw std::runtime_error(message);
        }
    }

    void TestLayerConfig()
    {
        const nlohmann::json names = { "full_attention", "sliding_attention", "linear_attention", "conv" };
        const auto           model = nlohmann::json { { "layer_types", names } }.get<LanguageModelConfig>();
        Require(model.layer_types == LayerTypes { FullAttention, SlidingAttention, LinearAttention, Conv },
                "parse all four layer types");
        Require(nlohmann::json(model).at("layer_types") == names, "preserve JSON layer names");
        for (const auto& json : { nlohmann::json::object(), nlohmann::json { { "layer_types", nullptr } }, nlohmann::json { { "layer_types", nlohmann::json::array() } } })
        {
            Require(json.get<LanguageModelConfig>().layer_types.empty(), "allow legacy layer type inference");
        }

        for (const nlohmann::json& invalid : { nlohmann::json("new_attention"), nlohmann::json(42) })
        {
            const nlohmann::json bad = { { "layer_types", { "conv", invalid } } };
            try
            {
                (void) bad.get<LanguageModelConfig>();
            }
            catch (const std::invalid_argument& error)
            {
                const std::string message = error.what();
                Require(message.find("layer_types[1]") != message.npos && message.find(invalid.dump()) != message.npos, "report layer index and offending value");
                continue;
            }
            throw std::runtime_error("accepted invalid layer type");
        }
    }

    VlmConfig MakeConfig(LayerTypes types)
    {
        VlmConfig cfg {};
        cfg.lm_cfg.layer_types                  = std::move(types);
        cfg.lm_cfg.num_hidden_layers            = cfg.lm_cfg.layer_types.size();
        cfg.lm_cfg.attn_cfg.num_attention_heads = 8;
        cfg.lm_cfg.attn_cfg.num_key_value_heads = 2;
        cfg.lm_cfg.attn_cfg.head_dim            = 32;
        cfg.lm_cfg.attn_cfg.sliding_head_dim    = 16;
        cfg.pipeline_cfg.max_num_tokens         = 1024;
        cfg.pipeline_cfg.use_strided_kv_cache   = false;
        return cfg;
    }

    struct NamedBuffers
    {
        std::map<std::string, MlaBuffer> Buffers;
        MlaBuffer*                       operator()(const std::string& name)
        {
            return &Buffers.try_emplace(name, MlaBuffer { name }).first->second;
        }
    };

    struct Slice
    {
        std::string           Buffer;
        std::vector<uint32_t> Begin, Shape;
        bool                  operator==(const Slice&) const = default;
    };

    using Slots = std::map<uint8_t, Slice>;

    void CheckBindings(const char* name, const CachePorts& ports, const CacheLayerBuffers& buffers, const VlmConfig& cfg, LayerType type, CacheWindow window, bool packed, const Slots& expected)
    {
        Slots actual;
        auto  record = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions shape) {
            Require(buffer != nullptr, fmt::format("{}: null buffer at port {}", name, port));
            Require(actual.emplace(port, Slice { buffer->Name, begin, shape }).second,
                    fmt::format("{}: port {} bound twice", name, port));
        };
        MlaBuffer mask { "mask" };
        ports.BindLayer(buffers, cfg, type, window, record);
        ports.BindMask(&mask, window, cfg.pipeline_cfg.max_num_tokens, packed, record);
        Require(ports.Query == 0 && ports.Count == expected.size() + 1, fmt::format("{}: query or port count", name));
        Require(actual.size() == expected.size(), fmt::format("{}: unexpected number of bound inputs", name));
        for (const auto& [port, slice] : expected)
        {
            Require(actual.contains(port) && actual.at(port) == slice,
                    fmt::format("{}: expected {} at port {} with the specified offset and shape", name, slice.Buffer, port));
        }
    }

    void TestOrdinaryCache()
    {
        NamedBuffers      names;
        auto              cfg = MakeConfig({ FullAttention, SlidingAttention });
        const CacheWindow single { 37, 64, 57, 1 };
        auto              check = [&](const char* name, uint8_t layer, CacheWindow window, uint16_t mask_size, const Slots& expected) {
            const auto       buffers = CacheLayerBuffers::MakeForLayer(cfg, layer, std::ref(names));
            const CachePorts ports(cfg, window.Queries, mask_size);
            CheckBindings(name, ports, buffers, cfg, cfg.lm_cfg.layer_types[layer], window, false, expected);
        };

        check("contiguous, no optional inputs", 0, single, 1, { { 1, { "cache_key_l0", { 37, 0 }, { 64, 64 } } }, { 2, { "cache_val_l0", { 37, 0 }, { 64, 64 } } } });
        cfg.lm_cfg.arch = "gpt_oss";
        check("sinks without mask or quantization", 1, single, 1, { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } }, { 2, { "sinks_l1", { 0, 0 }, { 1, 8 } } }, { 3, { "cache_val_l1", { 37, 0 }, { 64, 32 } } } });
        cfg.pipeline_cfg.quantize_kv_cache = true;
        check("quantized, single mask and sinks", 1, single, 64, { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } }, { 2, { "cache_key_scale_l1", { 0, 37, 0 }, { 2, 1024, 1 } } }, { 3, { "mask", { 967 }, { 64 } } }, { 4, { "sinks_l1", { 0, 0 }, { 1, 8 } } }, { 5, { "cache_val_l1", { 37, 0 }, { 64, 32 } } }, { 6, { "cache_val_scale_l1", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        cfg.lm_cfg.arch.clear();
        cfg.pipeline_cfg.use_strided_kv_cache = true;
        check("strided quantized, group mask", 0, { 37, 64, 57, 4 }, 64, { { 1, { "cache_key_l0", { 0, 37, 0 }, { 2, 1024, 32 } } }, { 2, { "cache_key_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } }, { 3, { "mask", { 0 }, { 256 } } }, { 4, { "cache_val_l0", { 0, 37, 0 }, { 2, 1024, 32 } } }, { 5, { "cache_val_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        check("group mask cutoff", 0, { 37, 64, 57, 4 }, 4, { { 1, { "cache_key_l0", { 0, 37, 0 }, { 2, 1024, 32 } } }, { 2, { "cache_key_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } }, { 3, { "cache_val_l0", { 0, 37, 0 }, { 2, 1024, 32 } } }, { 4, { "cache_val_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        cfg.pipeline_cfg.quantize_kv_cache    = false;
        cfg.pipeline_cfg.use_strided_kv_cache = false;
        cfg.lm_cfg.speculative_decoding_cfg   = SpeculativeDecodingConfig { .speculative_budget = 4 };
        const CachePorts spec_ports(cfg, 4, 64);
        Require(spec_ports.GetContextWidth(63, 4) == 64, "speculative verification uses the aligned context width");
        check("speculative mask with absolute KV columns", 1, { 37, 64, 57, 4 }, 64, { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } }, { 2, { "mask", { 0, 37 }, { 4, 64 } } }, { 3, { "cache_val_l1", { 37, 0 }, { 64, 32 } } } });
    }

    void TestMtpSharedCache()
    {
        NamedBuffers names;
        auto         target                      = MakeConfig({ FullAttention, SlidingAttention, SlidingAttention, FullAttention, SlidingAttention, FullAttention });
        target.lm_cfg.num_kv_shared_layers       = 2;
        target.pipeline_cfg.quantize_kv_cache    = true;
        target.pipeline_cfg.use_strided_kv_cache = true;
        auto assistant                           = target;
        assistant.lm_cfg.layer_types             = { FullAttention, SlidingAttention, FullAttention };
        assistant.lm_cfg.num_hidden_layers = assistant.lm_cfg.num_kv_shared_layers = 3;
        assistant.lm_cfg.speculative_decoding_cfg                                  = SpeculativeDecodingConfig { .method = "gemma4_mtp", .is_draft = true };

        std::vector<CacheLayerBuffers> target_layers;
        for (uint8_t layer = 0; layer < target.lm_cfg.num_hidden_layers; ++layer)
        {
            target_layers.push_back(CacheLayerBuffers::MakeForLayer(target, layer, std::ref(names)));
        }
        Require(target_layers[4].Key == names("cache_key_l2") && target_layers[5].Key == names("cache_key_l3"),
                "target layers sharing KV must resolve to the owning layer");
        // Expose an erroneous selection of a trailing shared layer even when it aliases the right owner.
        target_layers[4] = target_layers[5] = {};
        const auto sources                  = gemma4_mtp_helpers::ResolveTargetKvLayers(target, assistant);
        Require(sources == std::vector<uint8_t> { 3, 2, 3 }, "one target source layer per assistant layer");
        for (uint8_t layer = 0; layer < sources.size(); ++layer)
        {
            const auto placeholders = CacheLayerBuffers::MakeForLayer(assistant, layer, [](const auto&) -> MlaBuffer* {
                throw std::runtime_error("looked up a shared KV buffer on the assistant");
            });
            Require(!placeholders.Key && !placeholders.Value, "assistant cache program requires target overrides");
        }
        const CachePorts ports(assistant, 1, 64);
        const Slots      full {
                 { 1, { "cache_key_l3", { 0, 0, 0 }, { 2, 1024, 32 } } },
                 { 2, { "cache_key_scale_l3", { 0, 0, 0 }, { 2, 1024, 1 } } },
                 { 3, { "mask", { 0, 0 }, { 1, 128 } } },
                 { 4, { "cache_val_l3", { 0, 0, 0 }, { 2, 1024, 32 } } },
                 { 5, { "cache_val_scale_l3", { 0, 0, 0 }, { 2, 1024, 1 } } }
        };
        CheckBindings("assistant full", ports, target_layers[sources[0]], assistant, FullAttention, { 0, 128, 95, 1 }, true, full);
        CheckBindings("assistant sliding", ports, target_layers[sources[1]], assistant, SlidingAttention, { 37, 64, 58, 1 }, true, { { 1, { "cache_key_l2", { 0, 37, 0 }, { 2, 1024, 16 } } }, { 2, { "cache_key_scale_l2", { 0, 37, 0 }, { 2, 1024, 1 } } }, { 3, { "mask", { 0, 0 }, { 1, 64 } } }, { 4, { "cache_val_l2", { 0, 37, 0 }, { 2, 1024, 16 } } }, { 5, { "cache_val_scale_l2", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        CheckBindings("assistant full again", ports, target_layers[sources[2]], assistant, FullAttention, { 0, 128, 95, 1 }, true, full);
    }

} // namespace

int main()
{
    try
    {
        TestLayerConfig();
        TestOrdinaryCache();
        TestMtpSharedCache();
        std::cout << "Layer configuration and attention cache bindings passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
