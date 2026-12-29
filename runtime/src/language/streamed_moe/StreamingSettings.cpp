#include "language/streamed_moe/StreamingSettings.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace simaai::llima
{

    namespace
    {
        using Json = nlohmann::json;

        void reject_unknown(const Json& object, const std::set<std::string>& known, const std::string& where)
        {
            if (!object.is_object()) { throw std::runtime_error(fmt::format("{} must be a JSON object", where)); }
            for (const auto& [key, value] : object.items())
            {
                if (!known.contains(key))
                {
                    throw std::runtime_error(fmt::format("Unknown setting {}.{}", where, key));
                }
            }
        }

        template <class T_Value>
        void read(const Json& object, const char* key, T_Value& value)
        {
            if (object.contains(key) && !object.at(key).is_null()) { value = object.at(key).get<T_Value>(); }
        }
    } // namespace

    bool StreamedMoeUnits::runs_out_proj_in_router(uint16_t num_tokens, uint32_t layer) const
    {
        return streamed_experts && num_tokens == 1
               && std::find(linear_out_proj_in_router.begin(), linear_out_proj_in_router.end(), layer)
                      != linear_out_proj_in_router.end();
    }

    StreamedMoeConfig StreamedMoeConfig::parse(std::string_view vlm_config_json)
    {
        const Json doc = Json::parse(vlm_config_json);
        StreamedMoeConfig cfg;
        const auto& lm = doc.at("lm_cfg");
        if (lm.contains("moe_cfg") && lm.at("moe_cfg").is_object())
        {
            const auto& moe = lm.at("moe_cfg");
            auto& units     = cfg.units;
            read(moe, "num_experts", units.num_experts);
            read(moe, "num_experts_per_tok", units.num_experts_per_tok);
            read(moe, "streamed_experts", units.streamed_experts);
            read(moe, "norm_topk_prob", units.norm_topk_prob);
            read(moe, "expert_output_norm", units.expert_output_norm);
            read(moe, "shared_expert_intermediate_size", units.shared_expert_intermediate_size);
            read(moe, "dense_split", units.dense_split);
            read(moe, "linear_out_proj_in_router", units.linear_out_proj_in_router);
        }
        if (!doc.contains("expert_streaming") || doc.at("expert_streaming").is_null()) { return cfg; }
        const auto& es = doc.at("expert_streaming");
        reject_unknown(es,
                       { "cache_bytes", "prefill_slots", "prefetch_topk", "prefetch_far_topk", "fixed_order", "source", "qwen35_grouped",
                         "pcie", "nvme", "preload", "debug" },
                       "expert_streaming");
        auto& s = cfg.settings;
        read(es, "cache_bytes", s.cache_bytes);
        read(es, "prefill_slots", s.prefill_slots);
        read(es, "prefetch_topk", s.prefetch_topk);
        read(es, "prefetch_far_topk", s.prefetch_far_topk);
        read(es, "fixed_order", s.fixed_order);
        read(es, "qwen35_grouped", s.qwen35_grouped);
        if (s.qwen35_grouped != "off")
        {
            if (s.qwen35_grouped != "full" && s.qwen35_grouped != "4-2-4")
            {
                throw std::runtime_error("expert_streaming.qwen35_grouped must be off, full or 4-2-4");
            }
            if (!cfg.units.streamed_experts || cfg.units.expert_output_norm || cfg.units.num_experts != 256
                || cfg.units.num_experts_per_tok != 8 || lm.at("num_hidden_layers") != 40 || lm.at("hidden_size") != 2048
                || !lm.at("moe_cfg").value("split_expert_int4", false))
            {
                throw std::runtime_error("Grouped routing requires Qwen3.5-35B-A3B split INT4 templates");
            }
        }
        if (es.contains("source") && !es.at("source").is_null())
        {
            const auto source = es.at("source").get<std::string>();
            if (source == "pcie") { s.source = ExpertStreamingSettings::Source::Pcie; }
            else if (source == "nvme") { s.source = ExpertStreamingSettings::Source::Nvme; }
            else
            {
                throw std::runtime_error(
                    fmt::format("expert_streaming.source must be \"pcie\" or \"nvme\", not \"{}\"", source));
            }
        }
        if (es.contains("pcie"))
        {
            const auto& p = es.at("pcie");
            reject_unknown(p, { "queue" }, "expert_streaming.pcie");
            read(p, "queue", s.pcie.queue);
        }
        if (es.contains("nvme"))
        {
            const auto& n = es.at("nvme");
            reject_unknown(n, { "records_dir" }, "expert_streaming.nvme");
            read(n, "records_dir", s.nvme.records_dir);
        }
        if (es.contains("preload"))
        {
            const auto& p = es.at("preload");
            reject_unknown(p, { "keep_free" }, "expert_streaming.preload");
            read(p, "keep_free", s.preload.keep_free);
        }
        if (es.contains("debug"))
        {
            const auto& d = es.at("debug");
            reject_unknown(d, { "stats", "route_dump", "verify_crc", "usage_file" }, "expert_streaming.debug");
            read(d, "stats", s.debug.stats);
            read(d, "route_dump", s.debug.route_dump);
            read(d, "verify_crc", s.debug.verify_crc);
            read(d, "usage_file", s.debug.usage_file);
        }
        if (s.cache_bytes == 0) { throw std::runtime_error("expert_streaming.cache_bytes must be positive"); }
        if (s.source == ExpertStreamingSettings::Source::Nvme && s.nvme.records_dir.empty())
        {
            throw std::runtime_error("expert_streaming.source \"nvme\" needs expert_streaming.nvme.records_dir");
        }
        return cfg;
    }

    void StreamedMoeConfig::apply_debug_override(ExpertStreamingSettings::Debug& debug, std::string_view value)
    {
        size_t at = 0;
        while (at <= value.size())
        {
            const size_t comma = std::min(value.find(',', at), value.size());
            const auto item    = value.substr(at, comma - at);
            at                 = comma + 1;
            if (item.empty()) { continue; }
            const size_t eq     = item.find('=');
            const auto name     = item.substr(0, eq);
            const auto arg      = eq == std::string_view::npos ? std::string_view {} : item.substr(eq + 1);
            const auto need_arg = [&] {
                if (arg.empty())
                {
                    throw std::runtime_error(fmt::format("SIMA_LLIMA_EXPERT_DEBUG: {} needs a value", name));
                }
                return std::string(arg);
            };
            if (name == "stats") { debug.stats = true; }
            else if (name == "verify_crc") { debug.verify_crc = true; }
            else if (name == "route_dump") { debug.route_dump = need_arg(); }
            else if (name == "usage_file") { debug.usage_file = need_arg(); }
            else { throw std::runtime_error(fmt::format("SIMA_LLIMA_EXPERT_DEBUG: unknown option '{}'", name)); }
        }
    }

} // namespace simaai::llima
