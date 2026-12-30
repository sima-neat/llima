#include "language/AttentionCache.hpp"
#include "TestSupport.hpp"
#include "language/Gemma4UnifiedAttention.hpp"
#include "language/speculative/Gemma4MtpHelpers.hpp"

#include <algorithm>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

// The planner only passes buffer identities to its caller. This executable has no MLA dependency.
namespace simaai::llima
{
    class MlaBuffer
    {
    public:

        std::string name;
    };
} // namespace simaai::llima

namespace
{
    using namespace simaai::llima;
    using enum LayerType;

    using simaai::llima::test::require;

    void test_config_compatibility()
    {
        constexpr AttentionBlockConfig attention { 8, 2, 64, std::nullopt, true };
        static_assert(attention.swa_enable && !attention.sliding_num_key_value_heads);
        const VisionModelConfig vision { { 224, 224 }, false, 1, 16, 2, 512, { 2, 3 }, { 14, 14 } };
        require(vision.deepstack_visual_indexes == std::vector<uint8_t> { 2, 3 }, "preserve vision field order");

        VlmConfig cfg {};
        static_assert(std::is_convertible_v<std::vector<std::string>, decltype(cfg.audio_model_name)>);
        cfg.audio_model_name = std::vector<std::string> { "audio" };
        const auto legacy    = nlohmann::json { { "audio_model_name", "audio" } }.get<VlmConfig>();
        require(legacy.audio_model_name == cfg.audio_model_name, "read legacy audio projector name");
        require(nlohmann::json(legacy).at("audio_model_name") == nlohmann::json::array({ "audio" }),
                "write audio names as an array");
        const auto empty = nlohmann::json { { "audio_model_name", "" } }.get<VlmConfig>();
        require(empty.audio_model_name.empty(), "empty legacy audio name disables audio");
        cfg.audio_model_name = { "first", "last" };
        require(nlohmann::json(cfg).get<VlmConfig>().audio_model_name == cfg.audio_model_name,
                "round-trip audio names");
    }

    void test_layer_config()
    {
        const nlohmann::json names = { "full_attention", "sliding_attention", "linear_attention", "conv" };
        const auto model           = nlohmann::json { { "layer_types", names } }.get<LanguageModelConfig>();
        require(model.layer_types == LayerTypes { FullAttention, SlidingAttention, LinearAttention, Conv },
                "parse all four layer types");
        require(nlohmann::json(model).at("layer_types") == names, "preserve JSON layer names");
        for (const auto& json : { nlohmann::json::object(), nlohmann::json { { "layer_types", nullptr } },
                                  nlohmann::json { { "layer_types", nlohmann::json::array() } } })
        {
            require(json.get<LanguageModelConfig>().layer_types.empty(), "allow legacy layer type inference");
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
                require(message.find("layer_types[1]") != message.npos && message.find(invalid.dump()) != message.npos,
                        "report layer index and offending value");
                continue;
            }
            throw std::runtime_error("accepted invalid layer type");
        }
    }

    VlmConfig make_config(LayerTypes types)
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
        std::map<std::string, MlaBuffer> buffers;
        MlaBuffer* operator()(const std::string& name)
        {
            return &buffers.try_emplace(name, MlaBuffer { name }).first->second;
        }
    };

    struct Slice
    {
        std::string buffer;
        std::vector<uint32_t> begin, shape;
        bool operator==(const Slice&) const = default;
    };

    using Slots = std::map<uint8_t, Slice>;

    void check_bindings(const char* name,
                        const CachePorts& ports,
                        const CacheLayerBuffers& buffers,
                        const VlmConfig& cfg,
                        LayerType type,
                        CacheWindow window,
                        bool packed,
                        const Slots& expected)
    {
        Slots actual;
        auto record = [&](uint8_t port, MlaBuffer* buffer, CachePorts::Dimensions begin, CachePorts::Dimensions shape) {
            require(buffer != nullptr, fmt::format("{}: null buffer at port {}", name, port));
            require(actual.emplace(port, Slice { buffer->name, begin, shape }).second,
                    fmt::format("{}: port {} bound twice", name, port));
        };
        MlaBuffer mask { "mask" };
        ports.bind_layer(buffers, cfg, type, window, record);
        ports.bind_mask(&mask, window, cfg.pipeline_cfg.max_num_tokens, packed, record);
        require(CachePorts::Query == 0 && ports.count == expected.size() + 1,
                fmt::format("{}: query or port count", name));
        require(actual.size() == expected.size(), fmt::format("{}: unexpected number of bound inputs", name));
        for (const auto& [port, slice] : expected)
        {
            require(actual.contains(port) && actual.at(port) == slice,
                    fmt::format("{}: expected {} at port {} with the specified offset and shape", name, slice.buffer,
                                port));
        }
    }

    void test_legacy_gemma2_cache_programs()
    {
        auto cfg                      = make_config({ SlidingAttention, FullAttention });
        auto& attention               = cfg.lm_cfg.attn_cfg;
        attention.head_dim            = 256;
        attention.num_key_value_heads = 4;
        attention.sliding_head_dim.reset();
        attention.swa_enable     = true;
        attention.sliding_window = 4096;

        auto& pipeline                               = cfg.pipeline_cfg;
        pipeline.max_num_tokens                      = 8192;
        pipeline.input_token_group_size              = 128;
        pipeline.future_token_mask_size              = 192;
        pipeline.long_context_future_token_mask_size = 1024;

        // Decode programs emitted by develop for Gemma 2 with a 192-token mask.
        std::set<CacheProgramKey> programs { { 1, true, 4223 } };
        for (uint16_t index :
             { 191, 383, 575, 767, 959, 1151, 1343, 1535, 1727, 1919, 2111, 3071, 4095, 5119, 6143, 7167, 8191 })
        {
            programs.insert({ 1, false, index });
        }

        for (uint16_t pos = 0; pos < pipeline.max_num_tokens; ++pos)
        {
            const uint16_t begin = std::max(0, pos + 1 - static_cast<int>(*attention.sliding_window));
            const auto key       = select_cache_program(cfg, SlidingAttention, 1, pos, begin);
            require(programs.contains(key), "Gemma 2 requested a missing decode program");
            require(begin + key.aligned_position < pipeline.max_num_tokens, "Gemma 2 cache read exceeds KV storage");
        }
        require(select_cache_program(cfg, SlidingAttention, 1, 8191, 4096) == CacheProgramKey { 1, false, 4095 },
                "reuse the exact-width full cache at the end of the sliding window");
    }

    void test_ordinary_cache()
    {
        NamedBuffers names;
        auto cfg = make_config({ FullAttention, SlidingAttention });
        const CacheWindow single { 37, 64, 57, 1 };
        auto check = [&](const char* name, uint8_t layer, CacheWindow window, uint16_t mask_size,
                         const Slots& expected) {
            const auto buffers = CacheLayerBuffers::make_for_layer(cfg, layer, std::ref(names));
            const CachePorts ports(cfg, window.queries, mask_size);
            check_bindings(name, ports, buffers, cfg, cfg.lm_cfg.layer_types[layer], window, false, expected);
        };

        check("contiguous, no optional inputs", 0, single, 1,
              { { 1, { "cache_key_l0", { 37, 0 }, { 64, 64 } } }, { 2, { "cache_val_l0", { 37, 0 }, { 64, 64 } } } });
        cfg.lm_cfg.arch = "gpt_oss";
        check("sinks without mask or quantization", 1, single, 1,
              { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } },
                { 2, { "sinks_l1", { 0, 0 }, { 1, 8 } } },
                { 3, { "cache_val_l1", { 37, 0 }, { 64, 32 } } } });
        cfg.pipeline_cfg.quantize_kv_cache = true;
        check("quantized, single mask and sinks", 1, single, 64,
              { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } },
                { 2, { "cache_key_scale_l1", { 0, 37, 0 }, { 2, 1024, 1 } } },
                { 3, { "mask", { 967 }, { 64 } } },
                { 4, { "sinks_l1", { 0, 0 }, { 1, 8 } } },
                { 5, { "cache_val_l1", { 37, 0 }, { 64, 32 } } },
                { 6, { "cache_val_scale_l1", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        cfg.lm_cfg.arch.clear();
        cfg.pipeline_cfg.use_strided_kv_cache = true;
        check("strided quantized, group mask", 0, { 37, 64, 57, 4 }, 64,
              { { 1, { "cache_key_l0", { 0, 37, 0 }, { 2, 1024, 32 } } },
                { 2, { "cache_key_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } },
                { 3, { "mask", { 0 }, { 256 } } },
                { 4, { "cache_val_l0", { 0, 37, 0 }, { 2, 1024, 32 } } },
                { 5, { "cache_val_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        check("group mask cutoff", 0, { 37, 64, 57, 4 }, 4,
              { { 1, { "cache_key_l0", { 0, 37, 0 }, { 2, 1024, 32 } } },
                { 2, { "cache_key_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } },
                { 3, { "cache_val_l0", { 0, 37, 0 }, { 2, 1024, 32 } } },
                { 4, { "cache_val_scale_l0", { 0, 37, 0 }, { 2, 1024, 1 } } } });
        cfg.pipeline_cfg.quantize_kv_cache    = false;
        cfg.pipeline_cfg.use_strided_kv_cache = false;
        cfg.lm_cfg.speculative_decoding_cfg   = SpeculativeDecodingConfig { .speculative_budget = 4 };
        const CachePorts spec_ports(cfg, 4, 64);
        require(spec_ports.get_context_width(63, 4) == 64, "speculative verification uses the aligned context width");
        check("speculative mask with absolute KV columns", 1, { 37, 64, 57, 4 }, 64,
              { { 1, { "cache_key_l1", { 37, 0 }, { 64, 32 } } },
                { 2, { "mask", { 0, 37 }, { 4, 64 } } },
                { 3, { "cache_val_l1", { 37, 0 }, { 64, 32 } } } });
    }

    void test_unified_image_window()
    {
        // The two images share a prefill group, but neither can see the other's future rows.
        const std::vector<MediaSpan> spans { { MediaKind::Audio, 4, 7 },
                                             { MediaKind::Image, 11, 17 },
                                             { MediaKind::Image, 18, 22 } };
        require(gemma4_image_windows(spans, 4) == std::vector<ImageWindow> { { 8, 24 } },
                "overlapping image groups must run layer by layer");
        for (uint16_t group = 0; group < 24; group += 4)
        {
            const auto keys              = gemma4_cache_view(group, 4, 24, 8, spans);
            const auto mask              = gemma4_attention_mask(group, 4, keys, 23, spans, 8);
            const auto [begin, capacity] = keys;
            for (int row = 0; row < 4; ++row)
            {
                const int q = group + row;
                for (int k = 0; k < 24; ++k)
                {
                    const bool visible = begin <= k && k < begin + capacity
                                         && mask[row * capacity + k - begin] == Eigen::bfloat16 { 0.0f };
                    const bool same_image =
                        (q >= 11 && q < 17 && k >= 11 && k < 17) || (q >= 18 && q < 22 && k >= 18 && k < 22);
                    const bool expected = q == 23 ? k == begin : same_image || (q - 8 < k && k <= q);
                    require(visible == expected, "sliding image mask must match the unchunked mask");
                }
            }
        }
        const auto mask = gemma4_attention_mask(8, 4, { 0, 24 }, 23, spans, 0);
        require(mask[3 * 24 + 12] != Eigen::bfloat16 { 0.0f }, "global layers stay causal inside images");
    }

    void test_mtp_shared_cache()
    {
        NamedBuffers names;
        auto target = make_config(
            { FullAttention, SlidingAttention, SlidingAttention, FullAttention, SlidingAttention, FullAttention });
        target.lm_cfg.num_kv_shared_layers                 = 2;
        target.lm_cfg.attn_cfg.sliding_num_key_value_heads = 3;
        target.pipeline_cfg.quantize_kv_cache              = true;
        target.pipeline_cfg.use_strided_kv_cache           = true;
        auto assistant                                     = target;
        assistant.lm_cfg.layer_types                       = { FullAttention, SlidingAttention, FullAttention };
        assistant.lm_cfg.num_hidden_layers = assistant.lm_cfg.num_kv_shared_layers = 3;
        assistant.lm_cfg.speculative_decoding_cfg =
            SpeculativeDecodingConfig { .method = "gemma4_mtp", .is_draft = true };

        std::vector<CacheLayerBuffers> target_layers;
        for (uint8_t layer = 0; layer < target.lm_cfg.num_hidden_layers; ++layer)
        {
            target_layers.push_back(CacheLayerBuffers::make_for_layer(target, layer, std::ref(names)));
        }
        require(target_layers[4].key == names("cache_key_l2") && target_layers[5].key == names("cache_key_l3"),
                "target layers sharing KV must resolve to the owning layer");
        // Expose an erroneous selection of a trailing shared layer even when it aliases the right owner.
        target_layers[4] = target_layers[5] = {};
        const auto sources                  = gemma4_mtp_helpers::resolve_target_kv_layers(target, assistant);
        require(sources == std::vector<uint8_t> { 3, 2, 3 }, "one target source layer per assistant layer");
        for (uint8_t layer = 0; layer < sources.size(); ++layer)
        {
            const auto placeholders =
                CacheLayerBuffers::make_for_layer(assistant, layer, [](const auto&) -> MlaBuffer* {
                    throw std::runtime_error("looked up a shared KV buffer on the assistant");
                });
            require(!placeholders.key && !placeholders.value, "assistant cache program requires target overrides");
        }
        const CachePorts ports(assistant, 1, 64);
        const Slots full { { 1, { "cache_key_l3", { 0, 0, 0 }, { 2, 1024, 32 } } },
                           { 2, { "cache_key_scale_l3", { 0, 0, 0 }, { 2, 1024, 1 } } },
                           { 3, { "mask", { 0, 0 }, { 1, 128 } } },
                           { 4, { "cache_val_l3", { 0, 0, 0 }, { 2, 1024, 32 } } },
                           { 5, { "cache_val_scale_l3", { 0, 0, 0 }, { 2, 1024, 1 } } } };
        check_bindings("assistant full", ports, target_layers[sources[0]], assistant, FullAttention, { 0, 128, 95, 1 },
                       true, full);
        check_bindings("assistant sliding", ports, target_layers[sources[1]], assistant, SlidingAttention,
                       { 37, 64, 58, 1 }, true,
                       { { 1, { "cache_key_l2", { 0, 37, 0 }, { 3, 1024, 16 } } },
                         { 2, { "cache_key_scale_l2", { 0, 37, 0 }, { 3, 1024, 1 } } },
                         { 3, { "mask", { 0, 0 }, { 1, 64 } } },
                         { 4, { "cache_val_l2", { 0, 37, 0 }, { 3, 1024, 16 } } },
                         { 5, { "cache_val_scale_l2", { 0, 37, 0 }, { 3, 1024, 1 } } } });
        check_bindings("assistant full again", ports, target_layers[sources[2]], assistant, FullAttention,
                       { 0, 128, 95, 1 }, true, full);
    }

} // namespace

int main()
{
    try
    {
        test_config_compatibility();
        test_layer_config();
        test_legacy_gemma2_cache_programs();
        test_ordinary_cache();
        test_unified_image_window();
        test_mtp_shared_cache();
        std::cout << "Layer configuration and attention cache bindings passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
