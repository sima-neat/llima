#include "action/ActionConfig.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "package/PackageFiles.hpp"

namespace simaai::llima::action
{
    namespace
    {
        constexpr const char* VlaConfigName      = "devkit/vla_config.json";
        constexpr const char* UnitsName          = "devkit/units.json";
        constexpr const char* PolicyContractName = "devkit/policy_contract.json";

        [[noreturn]] void fail(std::string_view file, std::string_view message)
        {
            throw std::runtime_error(fmt::format("{}: {}", file, message));
        }

        nlohmann::ordered_json read_json(FileProvider& files, const std::string& name)
        {
            if (!files.exists(name)) { fail(name, "missing from the model package"); }
            return nlohmann::ordered_json::parse(*files.open_stream(name));
        }

        template <class T_Value>
        T_Value get(const nlohmann::ordered_json& json, std::string_view file, const std::string& key)
        {
            if (!json.contains(key)) { fail(file, fmt::format("missing \"{}\"", key)); }
            try
            {
                return json.at(key).get<T_Value>();
            }
            catch (const nlohmann::json::exception& e)
            {
                fail(file, fmt::format("invalid \"{}\": {}", key, e.what()));
            }
        }

        // An object or an array of objects with "key" and "size".
        std::vector<std::pair<std::string, uint32_t>>
        read_keys(const nlohmann::ordered_json& json, std::string_view file, std::string_view what)
        {
            std::vector<std::pair<std::string, uint32_t>> keys;
            const auto add = [&](const nlohmann::ordered_json& item) {
                keys.emplace_back(get<std::string>(item, file, "key"), get<uint32_t>(item, file, "size"));
            };
            if (json.is_array())
            {
                for (const auto& item : json) { add(item); }
            }
            else if (json.is_object()) { add(json); }
            else { fail(file, fmt::format("\"{}\" must be an object or an array", what)); }
            return keys;
        }

        // One float32 table of "flow_source": its declared shape must be `shape`.
        std::vector<float> read_source_table(FileProvider& files,
                                             const nlohmann::ordered_json& tables,
                                             const std::string& name,
                                             const std::vector<size_t>& shape)
        {
            const auto where = fmt::format("flow_source.tables.{}", name);
            if (!tables.contains(name)) { fail(VlaConfigName, fmt::format("missing \"{}\"", where)); }
            const auto& table = tables[name];
            if (table.value("dtype", std::string("float32")) != "float32")
            {
                fail(VlaConfigName, fmt::format("{} must be float32", where));
            }
            if (get<std::vector<size_t>>(table, VlaConfigName, "shape") != shape)
            {
                fail(VlaConfigName, fmt::format("{} must have the shape [{}]", where, fmt::join(shape, ", ")));
            }
            const auto array = load_npy(files, get<std::string>(table, VlaConfigName, "file"));
            size_t count     = 1;
            for (const auto dim : shape) { count *= dim; }
            if (array.word_size != sizeof(float) || array.num_vals != count || array.fortran_order)
            {
                fail(VlaConfigName, fmt::format("{}: the file must hold {} float32 values in C order", where, count));
            }
            const auto* values = array.data<float>();
            return { values, values + count };
        }

        FlowSource read_flow_source(FileProvider& files,
                                    const nlohmann::ordered_json& vla,
                                    uint32_t horizon,
                                    uint32_t action_lanes)
        {
            FlowSource source;
            if (!vla.contains("flow_source")) { return source; }
            const auto& json = vla["flow_source"];
            const auto type  = json.value("type", std::string("normal"));
            if (type == "normal") { return source; }
            if (type != "template_mixture")
            {
                fail(VlaConfigName, fmt::format("flow_source.type \"{}\" is not normal or template_mixture", type));
            }
            if (json.value("mean", std::string()) != "length_yaw")
            {
                fail(VlaConfigName, "flow_source.mean must be length_yaw");
            }
            source.type                  = FlowSource::Type::TemplateMixture;
            source.components            = get<uint32_t>(json, VlaConfigName, "components");
            source.lanes                 = get<uint32_t>(json, VlaConfigName, "lanes");
            source.noise_scale           = get<float>(json, VlaConfigName, "noise_scale");
            source.max_normalized_length = get<float>(json, VlaConfigName, "max_normalized_length");
            source.max_abs_yaw           = get<float>(json, VlaConfigName, "max_abs_yaw");
            if (source.components == 0) { fail(VlaConfigName, "flow_source.components must be positive"); }
            if (source.lanes != 3 || source.lanes > action_lanes)
            {
                fail(VlaConfigName, fmt::format("flow_source.lanes {} must be 3 (x, y, z) and at most the {} action "
                                                "lanes",
                                                source.lanes, action_lanes));
            }
            const size_t k           = source.components;
            const size_t h           = horizon;
            const size_t d           = h * source.lanes;
            const auto tables        = get<nlohmann::ordered_json>(json, VlaConfigName, "tables");
            source.logit_shift       = read_source_table(files, tables, "logit_shift", { k });
            source.length_scale      = read_source_table(files, tables, "length_scale", {}).front();
            source.action_min        = read_source_table(files, tables, "action_min", { source.lanes });
            source.action_max        = read_source_table(files, tables, "action_max", { source.lanes });
            source.template_distance = read_source_table(files, tables, "template_distance", { k, h });
            source.template_yaw      = read_source_table(files, tables, "template_yaw", { k, h });
            source.template_z        = read_source_table(files, tables, "template_z", { k, h });
            source.noise_cholesky    = read_source_table(files, tables, "noise_cholesky", { k, d, d });
            return source;
        }

        std::optional<StopRule> read_stop_rule(const nlohmann::ordered_json& actions, uint32_t action_dim)
        {
            if (!actions.is_object() || !actions.contains("stop")) { return std::nullopt; }
            const auto& json = actions["stop"];
            StopRule rule;
            rule.lane       = get<uint32_t>(json, PolicyContractName, "lane");
            rule.threshold  = get<float>(json, PolicyContractName, "threshold");
            rule.zero_lanes = get<std::vector<uint32_t>>(json, PolicyContractName, "zero_lanes");
            if (rule.lane >= action_dim)
            {
                fail(PolicyContractName, fmt::format("actions.stop.lane {} is not below {}", rule.lane, action_dim));
            }
            for (const auto lane : rule.zero_lanes)
            {
                if (lane >= action_dim || lane == rule.lane)
                {
                    fail(PolicyContractName, fmt::format("actions.stop.zero_lanes {} is not an action lane below {} "
                                                         "other than the stop lane",
                                                         lane, action_dim));
                }
            }
            return rule;
        }

        // Statistics: [size] values, or one [size] row per returned step ([rows, size], nested).
        Normalization
        read_normalization(const nlohmann::ordered_json& contract, const char* what, uint32_t size, uint32_t rows)
        {
            Normalization result;
            if (!contract.contains("normalization") || !contract["normalization"].contains(what)) { return result; }
            const auto& json = contract["normalization"][what];
            const auto mode  = get<std::string>(json, PolicyContractName, "mode");
            const char* low  = nullptr;
            const char* high = nullptr;
            // LeRobot's modes in lower case; the statistics sit next to the mode.
            if (mode == "identity") { return result; }
            if (mode == "mean_std") { result.mode = NormalizationMode::MeanStd, low = "mean", high = "std"; }
            else if (mode == "min_max") { result.mode = NormalizationMode::MinMax, low = "min", high = "max"; }
            else if (mode == "quantiles")
            {
                // As host_engine.range_bounds: q01/q99 when present, else q10/q90 (LeRobot QUANTILE10).
                result.mode    = NormalizationMode::Quantiles;
                const bool q01 = json.contains("q01");
                if (!q01 && !json.contains("q10"))
                {
                    fail(PolicyContractName,
                         fmt::format("normalization.{}: mode \"quantiles\" needs q01 and q99, or q10 and q90", what));
                }
                low  = q01 ? "q01" : "q10";
                high = q01 ? "q99" : "q90";
            }
            else { fail(PolicyContractName, fmt::format("unsupported {} normalization mode \"{}\"", what, mode)); }
            const auto statistics = [&](const char* name, uint32_t& statistic_rows) {
                const auto& values = get<nlohmann::ordered_json>(json, PolicyContractName, name);
                if (!values.is_array() || values.empty())
                {
                    fail(PolicyContractName, fmt::format("normalization.{}.{} must be an array", what, name));
                }
                const auto numbers = [](const nlohmann::ordered_json& array) {
                    return array.is_array()
                           && std::all_of(array.begin(), array.end(), [](const auto& v) { return v.is_number(); });
                };
                if (numbers(values))
                {
                    statistic_rows = 1;
                    return values.get<std::vector<float>>();
                }
                std::vector<float> flat;
                for (const auto& row : values)
                {
                    if (!numbers(row) || row.size() != size)
                    {
                        fail(PolicyContractName, fmt::format("normalization.{}.{} must be {} numbers or rows of {} "
                                                             "numbers",
                                                             what, name, size, size));
                    }
                    const auto parsed = row.get<std::vector<float>>();
                    flat.insert(flat.end(), parsed.begin(), parsed.end());
                }
                statistic_rows = static_cast<uint32_t>(values.size());
                return flat;
            };
            uint32_t first_rows  = 0;
            uint32_t second_rows = 0;
            auto first           = statistics(low, first_rows);
            auto second          = statistics(high, second_rows);
            result.epsilon       = json.value("eps", result.epsilon);
            if (first_rows != second_rows || (first_rows != 1 && first_rows != rows))
            {
                fail(PolicyContractName, fmt::format("normalization.{} statistics have {} and {} rows; one row or {} "
                                                     "(one per returned step)",
                                                     what, first_rows, second_rows, rows));
            }
            result.rows         = first_rows;
            const size_t values = static_cast<size_t>(result.rows) * size;
            if (first.size() != values || second.size() != values)
            {
                fail(PolicyContractName, fmt::format("normalization.{} statistics must have {} values", what, values));
            }
            if (result.mode == NormalizationMode::MeanStd)
            {
                result.mean = std::move(first);
                result.std  = std::move(second);
            }
            else
            {
                result.low  = std::move(first);
                result.high = std::move(second);
            }
            if (json.contains("no_range"))
            {
                if (result.mode == NormalizationMode::MeanStd)
                {
                    fail(PolicyContractName,
                         fmt::format("normalization.{}.no_range applies to min_max and quantiles", what));
                }
                // The shape of the bounds: [size] booleans, or as many rows of [size] as the bounds have.
                const auto& flags   = json["no_range"];
                const bool nested   = json[low].front().is_array();
                const auto booleans = [&](const nlohmann::ordered_json& array) {
                    return array.is_array() && array.size() == size
                           && std::all_of(array.begin(), array.end(), [](const auto& v) { return v.is_boolean(); });
                };
                const bool same_shape = nested ? flags.is_array() && flags.size() == result.rows
                                                     && std::all_of(flags.begin(), flags.end(), booleans) :
                                                 booleans(flags);
                if (!same_shape)
                {
                    fail(PolicyContractName,
                         fmt::format("normalization.{}.no_range must have the shape of {}: {} booleans{}", what, low,
                                     size, nested ? fmt::format(" in each of {} rows", result.rows) : ""));
                }
                for (const auto& row : nested ? flags : nlohmann::ordered_json::array({ flags }))
                {
                    for (const auto& flag : row) { result.no_range.push_back(flag.get<bool>() ? 1 : 0); }
                }
                // The mask is authoritative; a dimension it leaves in range must have one.
                for (size_t i = 0; i < result.no_range.size(); ++i)
                {
                    if (!result.no_range[i] && result.high[i] == result.low[i])
                    {
                        fail(PolicyContractName,
                             fmt::format("normalization.{}: dimension {}{} has {} == {} but no_range is false", what,
                                         i % size, nested ? fmt::format(" of row {}", i / size) : "", high, low));
                    }
                }
            }
            return result;
        }

        std::vector<CameraSpec> read_cameras(const nlohmann::ordered_json& contract)
        {
            std::vector<std::pair<int64_t, CameraSpec>> ordered;
            for (const auto& json : get<nlohmann::ordered_json>(contract, PolicyContractName, "cameras"))
            {
                CameraSpec camera;
                camera.key        = get<std::string>(json, PolicyContractName, "key");
                camera.height     = get<uint32_t>(json, PolicyContractName, "height");
                camera.width      = get<uint32_t>(json, PolicyContractName, "width");
                camera.optional   = json.value("optional", false);
                const auto resize = json.value("resize", std::string("resize_with_pad"));
                if (resize == "resize_with_pad") { camera.resize = CameraSpec::Resize::ResizeWithPad; }
                else if (resize == "resize") { camera.resize = CameraSpec::Resize::Resize; }
                else if (resize == "shortest_edge_crop") { camera.resize = CameraSpec::Resize::ShortestEdgeCrop; }
                else
                {
                    fail(PolicyContractName, fmt::format("camera {}: unsupported resize \"{}\"{}", camera.key, resize,
                                                         resize == "square_crop" ? " (resize square_crop is not "
                                                                                   "supported in this release)" :
                                                                                   ""));
                }
                camera.source_height = json.value("source_height", uint32_t { 0 });
                camera.source_width  = json.value("source_width", uint32_t { 0 });
                if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop)
                {
                    camera.shortest_edge = get<uint32_t>(json, PolicyContractName, "shortest_edge");
                    if (json.contains("crop_fraction") && !json["crop_fraction"].is_null())
                    {
                        camera.crop_fraction = get<double>(json, PolicyContractName, "crop_fraction");
                    }
                    camera.letter_box        = json.value("letter_box", false);
                    const auto interpolation = json.value("interpolation", std::string("area"));
                    if (interpolation != "area")
                    {
                        fail(PolicyContractName,
                             fmt::format("camera {}: shortest_edge_crop takes interpolation \"area\", not \"{}\"",
                                         camera.key, interpolation));
                    }
                    if (camera.shortest_edge == 0
                        || (camera.crop_fraction && !(*camera.crop_fraction > 0.0 && *camera.crop_fraction <= 1.0))
                        || camera.source_height == 0 || camera.source_width == 0)
                    {
                        fail(PolicyContractName,
                             fmt::format("camera {}: shortest_edge_crop needs shortest_edge, crop_fraction in (0, 1] "
                                         "and the source_height x source_width it was compiled for",
                                         camera.key));
                    }
                }
                else if (json.value("letter_box", false))
                {
                    fail(PolicyContractName,
                         fmt::format("camera {}: letter_box applies to shortest_edge_crop", camera.key));
                }
                const auto patchify = json.value("patchify", std::string("none"));
                if (patchify == "qwen") { camera.patchify = CameraSpec::Patchify::Qwen; }
                else if (patchify == "siglip2") { camera.patchify = CameraSpec::Patchify::Siglip2; }
                else if (patchify != "none")
                {
                    fail(PolicyContractName,
                         fmt::format("camera {}: unsupported patchify \"{}\"", camera.key, patchify));
                }
                if (json.contains("patch_size"))
                {
                    camera.patch_size = get<uint32_t>(json, PolicyContractName, "patch_size");
                    if (camera.patchify == CameraSpec::Patchify::None || camera.patch_size == 0)
                    {
                        fail(PolicyContractName, fmt::format("camera {}: patch_size {} needs patchify qwen or siglip2",
                                                             camera.key, camera.patch_size));
                    }
                }
                else if (camera.patchify == CameraSpec::Patchify::Siglip2)
                {
                    fail(PolicyContractName, fmt::format("camera {}: patchify siglip2 needs patch_size", camera.key));
                }
                if (json.contains("patchify"))
                {
                    const auto encoder_resize = get<std::string>(json, PolicyContractName, "encoder_resize");
                    if (encoder_resize == "torch_bicubic")
                    {
                        camera.encoder_resize = CameraSpec::EncoderResize::TorchBicubic;
                    }
                    else if (encoder_resize == "pillow_bicubic")
                    {
                        camera.encoder_resize = CameraSpec::EncoderResize::PillowBicubic;
                    }
                    else
                    {
                        fail(PolicyContractName,
                             fmt::format("camera {}: unsupported encoder_resize \"{}\" (torch_bicubic or "
                                         "pillow_bicubic)",
                                         camera.key, encoder_resize));
                    }
                }
                if (camera.resize == CameraSpec::Resize::ResizeWithPad)
                {
                    // Required: a default would put a left-top padded image in the wrong place.
                    const auto padding = get<std::string>(json, PolicyContractName, "padding");
                    if (padding != "center" && padding != "left_top")
                    {
                        fail(PolicyContractName, fmt::format("camera {}: unsupported padding \"{}\" (center or "
                                                             "left_top)",
                                                             camera.key, padding));
                    }
                    camera.pad_left_top = padding == "left_top";
                }
                const auto interpolation = json.value("interpolation", std::string("bilinear"));
                if (interpolation == "bilinear") { camera.interpolation = CameraSpec::Interpolation::Bilinear; }
                else if (interpolation == "bicubic") { camera.interpolation = CameraSpec::Interpolation::Bicubic; }
                else if (interpolation == "area") { camera.interpolation = CameraSpec::Interpolation::Area; }
                else
                {
                    fail(PolicyContractName,
                         fmt::format("camera {}: unsupported interpolation \"{}\"", camera.key, interpolation));
                }
                if (json.contains("mean") || json.contains("std"))
                {
                    camera.mean = get<std::vector<double>>(json, PolicyContractName, "mean");
                    camera.std  = get<std::vector<double>>(json, PolicyContractName, "std");
                    if (camera.mean.size() != 3 || camera.std.size() != 3)
                    {
                        fail(PolicyContractName, fmt::format("camera {}: mean and std need 3 values", camera.key));
                    }
                }
                else if (json.contains("range"))
                {
                    const auto range = get<std::vector<double>>(json, PolicyContractName, "range");
                    if (range.size() != 2) { fail(PolicyContractName, "camera range needs two values"); }
                    camera.range = std::pair { range[0], range[1] };
                }
                ordered.emplace_back(json.value("order", static_cast<int64_t>(ordered.size())), std::move(camera));
            }
            std::stable_sort(ordered.begin(), ordered.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<CameraSpec> cameras;
            for (auto& [order, camera] : ordered) { cameras.emplace_back(std::move(camera)); }
            return cameras;
        }

        PrefixSegment read_segment(const nlohmann::ordered_json& json)
        {
            PrefixSegment segment;
            const auto kind = get<std::string>(json, VlaConfigName, "kind");
            if (kind == "image") { segment.kind = PrefixSegment::Kind::Image; }
            else if (kind == "language") { segment.kind = PrefixSegment::Kind::Language; }
            else if (kind == "state") { segment.kind = PrefixSegment::Kind::State; }
            else if (kind == "constant") { segment.kind = PrefixSegment::Kind::Constant; }
            else if (kind == "embeds") { segment.kind = PrefixSegment::Kind::Embeds; }
            else { fail(VlaConfigName, fmt::format("unsupported prefix segment kind \"{}\"", kind)); }
            segment.rows          = get<uint32_t>(json, VlaConfigName, "rows");
            segment.att           = json.value("att", uint8_t { 0 });
            segment.always_masked = json.value("always_masked", false);
            segment.key           = json.value("key", std::string());
            if (json.contains("slot")) { segment.slot = get<uint32_t>(json, VlaConfigName, "slot"); }
            else if (segment.kind == PrefixSegment::Kind::Image && !segment.always_masked && segment.key.empty())
            {
                fail(VlaConfigName, "an image segment needs its camera \"key\" or \"slot\"");
            }
            if (segment.kind == PrefixSegment::Kind::Embeds && (segment.key.empty() || segment.always_masked))
            {
                fail(VlaConfigName, "an embeds segment needs the \"key\" of the part writing it and is never "
                                    "always_masked");
            }
            if (json.contains("tokens")) { segment.tokens = get<std::vector<uint32_t>>(json, VlaConfigName, "tokens"); }
            if ((segment.kind == PrefixSegment::Kind::Constant) != !segment.tokens.empty()
                || (!segment.tokens.empty() && segment.tokens.size() != segment.rows))
            {
                fail(VlaConfigName, "a constant segment needs one token ID per row, and only constant segments "
                                    "have tokens");
            }
            return segment;
        }

        std::pair<int, int> major_minor(const std::string& version)
        {
            int major = -1;
            int minor = -1;
            if (std::sscanf(version.c_str(), "%d.%d", &major, &minor) != 2) { return { -1, -1 }; }
            return { major, minor };
        }
    } // namespace


    void check_versions(const ActionConfig& config, std::string_view llima, std::string_view platform)
    {
        const auto check = [](const std::string& compiled, std::string_view running, const char* what) {
            if (compiled.empty())
            {
                throw std::runtime_error(fmt::format("vla_config.json: versions names no {} release", what));
            }
            if (major_minor(compiled) != major_minor(std::string(running)))
            {
                throw std::runtime_error(fmt::format("The model was compiled for {} {}; this runtime is {} {}. "
                                                     "Recompile the model for this release.",
                                                     what, compiled, what, running));
            }
        };
        check(config.llima_version, llima, "LLiMa");
        check(config.platform_version, platform, "platform");
    }


    ActionConfig load_action_config(FileProvider& files)
    {
        const auto vla = read_json(files, VlaConfigName);
        ActionConfig config;
        config.family     = get<std::string>(vla, VlaConfigName, "family");
        config.model_type = vla.value("model_type", std::string());
        if (vla.contains("versions"))
        {
            config.llima_version    = vla["versions"].value("llima", std::string());
            config.platform_version = vla["versions"].value("platform", std::string());
        }

        const auto prefix    = get<nlohmann::ordered_json>(vla, VlaConfigName, "prefix");
        config.prefix_tokens = get<uint16_t>(prefix, VlaConfigName, "tokens");
        for (const auto& segment : get<nlohmann::ordered_json>(prefix, VlaConfigName, "segments"))
        {
            config.segments.emplace_back(read_segment(segment));
        }
        config.prefix_rows = std::accumulate(config.segments.begin(), config.segments.end(), uint32_t { 0 },
                                             [](uint32_t sum, const PrefixSegment& s) { return sum + s.rows; });
        const auto rows    = prefix.value("rows", config.prefix_rows);
        if (rows != config.prefix_rows || rows > config.prefix_tokens)
        {
            fail(VlaConfigName, fmt::format("prefix segments cover {} rows; prefix.rows is {} and prefix.tokens {}",
                                            config.prefix_rows, rows, config.prefix_tokens));
        }

        const auto head           = get<nlohmann::ordered_json>(vla, VlaConfigName, "head");
        config.horizon            = get<uint32_t>(head, VlaConfigName, "horizon");
        config.action_lanes       = head.contains("action_lanes") ? get<uint32_t>(head, VlaConfigName, "action_lanes") :
                                                                    get<uint32_t>(head, VlaConfigName, "action_dim");
        config.state_lanes        = head.value("state_lanes", uint32_t { 0 });
        config.suffix_state_lanes = head.value("suffix_state_lanes", uint32_t { 0 });
        const auto suffix         = head.value("suffix_attention", std::string("bidirectional"));
        if (suffix != "bidirectional" && suffix != "causal")
        {
            fail(VlaConfigName, fmt::format("unsupported head.suffix_attention \"{}\"", suffix));
        }
        config.suffix_attention = suffix == "causal" ? SuffixAttention::Causal : SuffixAttention::Bidirectional;

        const auto integrator = get<nlohmann::ordered_json>(vla, VlaConfigName, "integrator");
        if (integrator.value("method", std::string("euler")) != "euler")
        {
            fail(VlaConfigName, "only the Euler integrator is supported");
        }
        config.integrator.num_steps = get<uint32_t>(integrator, VlaConfigName, "num_steps");
        config.integrator.t_start   = integrator.value("t_start", 0.0f);
        config.integrator.dt        = get<float>(integrator, VlaConfigName, "dt");
        if (config.integrator.num_steps == 0 || config.integrator.dt == 0.0f)
        {
            fail(VlaConfigName, "integrator.num_steps and integrator.dt must be non-zero");
        }
        if (vla.contains("step_tables"))
        {
            for (const auto& [name, table] : vla["step_tables"].items())
            {
                StepTable step_table { name, get<std::string>(table, VlaConfigName, "file"),
                                       get<std::vector<size_t>>(table, VlaConfigName, "shape") };
                if (table.value("dtype", std::string("float32")) != "float32")
                {
                    fail(VlaConfigName, fmt::format("step table {} must be float32", name));
                }
                if (step_table.shape.empty() || step_table.shape.front() != config.integrator.num_steps)
                {
                    fail(VlaConfigName, fmt::format("step table {} has {} rows; the model was compiled for {} steps",
                                                    name, step_table.shape.empty() ? 0 : step_table.shape.front(),
                                                    config.integrator.num_steps));
                }
                config.step_tables.emplace_back(std::move(step_table));
            }
        }

        const auto contract_name = vla.value("policy_contract", std::string(PolicyContractName));
        const auto contract      = read_json(files, contract_name);
        config.cameras           = read_cameras(contract);
        for (const auto& [key, size] :
             read_keys(get<nlohmann::ordered_json>(contract, PolicyContractName, "state"), PolicyContractName, "state"))
        {
            config.state_keys.emplace_back(key);
            config.state_dim += size;
        }
        const auto actions = get<nlohmann::ordered_json>(contract, PolicyContractName, "actions");
        for (const auto& [key, size] : read_keys(actions, PolicyContractName, "actions")) { config.action_dim += size; }
        config.output_horizon = actions.is_object() ? actions.value("horizon", config.horizon) : config.horizon;
        if (config.output_horizon == 0 || config.output_horizon > config.horizon)
        {
            fail(PolicyContractName, fmt::format("actions.horizon {} must be in [1, {}], the compiled head.horizon",
                                                 config.output_horizon, config.horizon));
        }
        if (config.action_dim == 0 || config.action_dim > config.action_lanes)
        {
            fail(PolicyContractName,
                 fmt::format("action size {} must be in [1, {}]", config.action_dim, config.action_lanes));
        }
        // Relative action dimensions add the raw state value at their index; -1 (or no field) is absolute.
        if (actions.is_object() && actions.contains("relative_state_index"))
        {
            config.relative_state_index =
                get<std::vector<int32_t>>(actions, PolicyContractName, "relative_state_index");
            if (config.relative_state_index.size() != config.action_dim)
            {
                fail(PolicyContractName,
                     fmt::format("actions.relative_state_index needs {} entries", config.action_dim));
            }
            for (const auto index : config.relative_state_index)
            {
                if (index < -1 || index >= static_cast<int32_t>(config.state_dim))
                {
                    fail(PolicyContractName, fmt::format("actions.relative_state_index {} is not -1 or a state index "
                                                         "below {}",
                                                         index, config.state_dim));
                }
            }
        }
        // The earlier per-dimension flags must not silently lose a relative dimension.
        if (actions.is_object() && actions.contains("relative"))
        {
            const auto& flags = actions["relative"];
            const bool any    = flags.is_boolean() ?
                                    flags.get<bool>() :
                                    std::ranges::any_of(flags.get<std::vector<bool>>(), [](bool flag) { return flag; });
            if (any) { fail(PolicyContractName, "actions.relative is replaced by actions.relative_state_index"); }
        }
        config.stop                 = read_stop_rule(actions, config.action_dim);
        config.flow_source          = read_flow_source(files, vla, config.horizon, config.action_lanes);
        config.state_normalization  = read_normalization(contract, "state", config.state_dim, 1);
        config.action_normalization = read_normalization(contract, "action", config.action_dim, config.output_horizon);
        if (contract.contains("normalization") && contract["normalization"].contains("clip"))
        {
            const auto clip = get<std::vector<float>>(contract["normalization"], PolicyContractName, "clip");
            if (clip.size() != 2 || !(clip[0] < clip[1]))
            {
                fail(PolicyContractName, "normalization.clip must be [low, high] with low < high");
            }
            config.clip = std::pair { clip[0], clip[1] };
        }

        if (contract.contains("memory"))
        {
            // The event mode says how executed actions become events; this engine implements the causal rule
            // only (nms_gap and the prompt belong to other modes and the prefix). The compile side always writes it.
            const auto& memory = contract["memory"];
            if (!memory.contains("mode") || !memory["mode"].is_string())
            {
                fail(PolicyContractName,
                     "the memory block has no mode (memory.mode); compile the policy again with this LLiMa");
            }
            if (const auto mode = memory["mode"].get<std::string>(); mode != "causal")
            {
                fail(PolicyContractName, fmt::format("memory.mode \"{}\": only the causal rule is supported", mode));
            }
            auto& rule            = config.memory.emplace();
            rule.window           = get<uint32_t>(memory, PolicyContractName, "window");
            rule.threshold        = get<float>(memory, PolicyContractName, "tau_action");
            rule.max_segment      = get<uint32_t>(memory, PolicyContractName, "max_segment");
            rule.min_gap          = get<uint32_t>(memory, PolicyContractName, "min_gap");
            rule.live_tail        = get<bool>(memory, PolicyContractName, "live_tail");
            rule.max_events       = get<uint32_t>(memory, PolicyContractName, "max_events");
            rule.tokens_per_event = get<uint32_t>(memory, PolicyContractName, "tokens_per_event");
            if (memory.contains("max_age")) { rule.max_age = get<uint32_t>(memory, PolicyContractName, "max_age"); }
            if (rule.window == 0 || rule.max_events == 0 || rule.tokens_per_event == 0)
            {
                fail(PolicyContractName, "memory.window, max_events and tokens_per_event must be positive");
            }
            if (config.action_normalization.rows > 1
                || std::ranges::any_of(config.relative_state_index, [](int32_t index) { return index >= 0; }))
            {
                fail(PolicyContractName,
                     "a policy with memory needs one row of action statistics and absolute actions");
            }
        }

        const auto instruction           = get<nlohmann::ordered_json>(contract, PolicyContractName, "instruction");
        config.instruction.tokenizer     = instruction.value("tokenizer", config.instruction.tokenizer);
        config.instruction.max_tokens    = get<uint32_t>(instruction, PolicyContractName, "max_tokens");
        config.instruction.template_text = instruction.value("template", std::string());
        config.instruction.state_bins    = instruction.value("state_bins", uint32_t { 0 });
        if (instruction.contains("state_range"))
        {
            const auto range = get<std::vector<float>>(instruction, PolicyContractName, "state_range");
            if (range.size() != 2 || !(range[0] < range[1]))
            {
                fail(PolicyContractName, "instruction.state_range must be [low, high]");
            }
            config.instruction.state_range = { range[0], range[1] };
        }
        if (instruction.contains("clean_text"))
        {
            const auto& clean        = instruction["clean_text"];
            config.instruction.strip = clean.value("strip", false);
            config.instruction.lower = clean.value("lower", false);
            const auto keep          = clean.value("keep", std::string("all"));
            if (keep != "all" && keep != "alnum_space_underscore")
            {
                fail(PolicyContractName, fmt::format("unsupported instruction.clean_text.keep \"{}\"", keep));
            }
            config.instruction.keep_alnum = keep == "alnum_space_underscore";
            for (const auto& pair : clean.value("replace", nlohmann::ordered_json::array()))
            {
                const auto values = pair.get<std::vector<std::string>>();
                if (values.size() != 2 || values[0].empty())
                {
                    fail(PolicyContractName, "instruction.clean_text.replace holds [from, to] pairs");
                }
                config.instruction.replacements.emplace_back(values[0], values[1]);
            }
        }
        config.instruction.default_text   = instruction.value("default", std::string());
        config.instruction.append_newline = instruction.value("append_newline", false);
        config.instruction.add_bos        = get<bool>(instruction, PolicyContractName, "add_bos");
        const auto truncation             = instruction.value("truncation", std::string("right"));
        if (truncation != "right" && truncation != "left" && truncation != "none")
        {
            fail(PolicyContractName, fmt::format("unsupported instruction truncation \"{}\"", truncation));
        }
        config.instruction.truncation = truncation == "left" ? InstructionSpec::Truncation::Left :
                                        truncation == "none" ? InstructionSpec::Truncation::None :
                                                               InstructionSpec::Truncation::Right;

        // Image segments name their camera by key; slots index the contract's camera order.
        for (auto& segment : config.segments)
        {
            if (segment.kind != PrefixSegment::Kind::Image || segment.always_masked || segment.key.empty())
            {
                continue;
            }
            const auto camera = std::find_if(config.cameras.begin(), config.cameras.end(),
                                             [&](const CameraSpec& c) { return c.key == segment.key; });
            if (camera == config.cameras.end())
            {
                fail(VlaConfigName, fmt::format("image segment {} has no camera in the contract", segment.key));
            }
            segment.slot = static_cast<uint32_t>(camera - config.cameras.begin());
        }

        // Cross-checks between the prefix layout and the contract.
        uint32_t language_rows = 0;
        for (const auto& segment : config.segments)
        {
            if (segment.kind == PrefixSegment::Kind::Language) { language_rows += segment.rows; }
            if (segment.kind == PrefixSegment::Kind::Image && !segment.always_masked
                && segment.slot >= config.cameras.size())
            {
                fail(VlaConfigName, fmt::format("image segment slot {} has no camera in the contract", segment.slot));
            }
        }
        if (std::count_if(config.segments.begin(), config.segments.end(),
                          [](const auto& s) { return s.kind == PrefixSegment::Kind::Language; })
            != 1)
        {
            fail(VlaConfigName, "the prefix needs exactly one language segment");
        }
        if (language_rows != config.instruction.max_tokens)
        {
            fail(VlaConfigName, fmt::format("the language segment has {} rows, instruction.max_tokens is {}",
                                            language_rows, config.instruction.max_tokens));
        }
        return config;
    }


    namespace
    {
        constexpr const char* PrefixValid        = "prefix_valid";
        constexpr const char* PrefixEnd          = "prefix_valid-";
        constexpr const char* PrefixNextPosition = "prefix_next_position";
        constexpr const char* VelocityBuffer     = "velocity";

        size_t count_elements(const std::vector<uint32_t>& shape)
        {
            return std::accumulate(shape.begin(), shape.end(), size_t { 1 }, std::multiplies<> {});
        }

        size_t element_size(const std::string& dtype)
        {
            if (dtype == "bfloat16") { return 2; }
            if (dtype == "int8") { return 1; }
            if (dtype == "int32") { return 4; }
            return 0;
        }

        // Dimensions without the leading unit dimensions a DRAM shape may carry.
        template <class T_Dim>
        std::vector<size_t> squeeze(const std::vector<T_Dim>& shape)
        {
            auto first = std::find_if(shape.begin(), shape.end(), [](T_Dim dim) { return dim != 1; });
            if (first == shape.end() && !shape.empty()) { first = shape.end() - 1; }
            return { first, shape.end() };
        }

        void parse_bind(UnitPort& port, bool output, std::string_view where)
        {
            const auto colon = port.bind.find(':');
            const auto kind  = port.bind.substr(0, colon);
            port.target      = colon == std::string::npos ? std::string() : port.bind.substr(colon + 1);
            const auto bad   = [&](std::string_view why) {
                fail(UnitsName, fmt::format("{}: bind \"{}\" {}", where, port.bind, why));
            };
            if (port.target.empty()) { bad("needs <kind>:<target>"); }
            if (kind == "backbone") { port.kind = BindKind::Backbone; }
            else if (kind == "buffer") { port.kind = BindKind::Buffer; }
            else if (kind == "table") { port.kind = BindKind::Table; }
            else if (kind == "input" && port.target == "state") { port.kind = BindKind::State; }
            else if (kind == "input" && port.target == "actions") { port.kind = BindKind::Actions; }
            else if (kind == "input") { port.kind = BindKind::Input; }
            else if (kind == "mask" && find_mask_kind(port.target)) { port.kind = BindKind::Mask; }
            else { bad("is not a supported binding"); }
            const bool host_fed = port.kind == BindKind::Table || port.kind == BindKind::State
                                  || port.kind == BindKind::Actions || port.kind == BindKind::Input
                                  || port.kind == BindKind::Mask;
            if (output && host_fed) { bad("is an input the host writes"); }
        }
    } // namespace


    size_t mla_port_bytes(const UnitPort& port)
    {
        const auto& shape = port.dram_shape.empty() ? port.shape : port.dram_shape;
        if (shape.empty()) { return 0; }
        const size_t row = static_cast<size_t>(shape.back()) * element_size(port.dtype);
        return count_elements(shape) / shape.back() * ((row + 15) / 16 * 16);
    }


    void check_camera_sizes(const ActionConfig& config,
                            uint32_t encoder_height,
                            uint32_t encoder_width,
                            uint32_t encoder_patch)
    {
        for (const auto& camera : config.cameras)
        {
            if (camera.patch_size != 0 && camera.patch_size != encoder_patch)
            {
                fail(PolicyContractName, fmt::format("camera {}: patch_size {} differs from the vision encoder's {}",
                                                     camera.key, camera.patch_size, encoder_patch));
            }
            if (camera.resize == CameraSpec::Resize::ShortestEdgeCrop
                && (camera.height != encoder_height || camera.width != encoder_width))
            {
                fail(PolicyContractName,
                     fmt::format("camera {}: {} x {} (height x width) differs from the vision "
                                 "graph's input {} x {}",
                                 camera.key, camera.height, camera.width, encoder_height, encoder_width));
            }
        }
    }


    std::optional<MaskKind> find_mask_kind(std::string_view name)
    {
        if (name == "joint") { return MaskKind::Joint; }
        if (name == "cross") { return MaskKind::Cross; }
        if (name == "valid") { return MaskKind::Valid; }
        if (name == "image") { return MaskKind::Image; }
        if (name == "text") { return MaskKind::Text; }
        return std::nullopt;
    }


    std::vector<Unit> load_units(FileProvider& files)
    {
        const auto json = read_json(files, UnitsName);
        std::vector<Unit> units;
        const auto read_ports = [](const nlohmann::ordered_json& unit, const std::string& unit_name, const char* key) {
            const bool output = std::string_view(key) == "outputs";
            std::vector<std::pair<int64_t, UnitPort>> ports;
            for (const auto& port_json : get<nlohmann::ordered_json>(unit, UnitsName, key))
            {
                UnitPort port;
                port.name                = port_json.value("name", std::string());
                port.dtype               = get<std::string>(port_json, UnitsName, "dtype");
                port.shape               = get<std::vector<uint32_t>>(port_json, UnitsName, "shape");
                port.explicit_dram_shape = port_json.contains("dram_shape") && !port_json["dram_shape"].is_null();
                port.dram_shape          = port.explicit_dram_shape ?
                                               get<std::vector<uint32_t>>(port_json, UnitsName, "dram_shape") :
                                               port.shape;
                port.bind                = get<std::string>(port_json, UnitsName, "bind");
                const auto where  = fmt::format("unit {} {} {}", unit_name, output ? "output" : "input", port.name);
                const auto layout = port_json.contains("dram_layout") && !port_json["dram_layout"].is_null() ?
                                        port_json["dram_layout"].get<std::string>() :
                                        std::string("HWC16");
                // LLiMa buffers pad each row to 16 bytes, which is the MLA's HWC16 layout.
                if (layout != "HWC16")
                {
                    fail(UnitsName, fmt::format("{}: unsupported dram_layout {}", where, layout));
                }
                if (port_json.contains("begin") && !port_json["begin"].is_null())
                {
                    const auto& begin = port_json["begin"];
                    port.begin_is_row = !begin.is_array();
                    for (const auto& value : begin.is_array() ? begin : nlohmann::ordered_json::array({ begin }))
                    {
                        port.begin.emplace_back(value.is_string() ? value.get<std::string>() :
                                                                    std::to_string(value.get<uint32_t>()));
                    }
                }
                parse_bind(port, output, where);
                ports.emplace_back(port_json.value("port", static_cast<int64_t>(ports.size())), std::move(port));
            }
            std::stable_sort(ports.begin(), ports.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<UnitPort> result;
            for (auto& [index, port] : ports) { result.emplace_back(std::move(port)); }
            return result;
        };
        const auto declared = get<nlohmann::ordered_json>(json, UnitsName, "units");
        for (const auto& [name, unit_json] : declared.items())
        {
            Unit unit;
            unit.name = name;
            unit.elf  = get<std::string>(unit_json, UnitsName, "elf");
            if (!unit.elf.starts_with("elf_files/")) { unit.elf = "elf_files/" + unit.elf; }
            const auto phase = unit_json.value("phase", std::string("step"));
            if (phase != "request" && phase != "step")
            {
                fail(UnitsName, fmt::format("unit {}: unsupported phase \"{}\"", name, phase));
            }
            unit.phase   = phase == "request" ? UnitPhase::Request : UnitPhase::Step;
            unit.inputs  = read_ports(unit_json, name, "inputs");
            unit.outputs = read_ports(unit_json, name, "outputs");
            // A unit runs before the prefix when it writes prefix input rows (an output bound to
            // backbone:input_embeds, the only backbone buffer a unit may write), never by its part name.
            unit.writes_prefix = std::any_of(unit.outputs.begin(), unit.outputs.end(),
                                             [](const UnitPort& p) { return p.kind == BindKind::Backbone; });
            if (unit.writes_prefix && unit.phase != UnitPhase::Request)
            {
                fail(UnitsName, fmt::format("step unit {} cannot write a backbone buffer", name));
            }
            units.emplace_back(std::move(unit));
        }
        if (units.empty()) { fail(UnitsName, "no units"); }
        return units;
    }


    PortOffsets resolve_begin(const UnitPort& port, size_t rank, std::string_view where)
    {
        PortOffsets offsets;
        std::vector<std::string> begin = port.begin;
        if (port.begin_is_row)
        {
            // One value offsets the row dimension.
            std::vector<std::string> full(rank, "0");
            full[rank >= 2 ? rank - 2 : 0] = begin.front();
            begin                          = std::move(full);
        }
        // A begin may carry the leading unit dimensions of a DRAM shape the buffer does not.
        while (begin.size() > rank && begin.front() == "0") { begin.erase(begin.begin()); }
        if (begin.empty()) { begin.assign(rank, "0"); }
        if (begin.size() != rank)
        {
            fail(UnitsName, fmt::format("{}: begin has {} dimensions, the buffer {}", where, begin.size(), rank));
        }
        for (size_t dim = 0; dim < rank; ++dim)
        {
            const std::string_view entry = begin[dim];
            const bool valid             = entry == PrefixValid;
            const bool next              = entry == PrefixNextPosition;
            const bool end               = entry.starts_with(PrefixEnd);
            if (valid || next || end)
            {
                if (offsets.prefix_valid_dim)
                {
                    fail(UnitsName, fmt::format("{}: more than one begin entry moves with the prefix", where));
                }
                offsets.prefix_valid_dim = dim;
                offsets.begin.push_back(0);
                offsets.origin = valid ? PrefixOrigin::Valid : next ? PrefixOrigin::NextPosition : PrefixOrigin::End;
                if (end)
                {
                    const auto digits = entry.substr(std::string_view(PrefixEnd).size());
                    uint32_t rows     = 0;
                    const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), rows);
                    if (digits.empty() || parsed.ec != std::errc {} || parsed.ptr != digits.data() + digits.size()
                        || rows == 0)
                    {
                        fail(UnitsName,
                             fmt::format("{}: invalid begin \"{}\" (prefix_valid-<n>, n > 0)", where, entry));
                    }
                    offsets.before_end = rows;
                }
                continue;
            }
            try
            {
                offsets.begin.push_back(static_cast<uint32_t>(std::stoul(begin[dim])));
            }
            catch (const std::exception&)
            {
                fail(UnitsName, fmt::format("{}: invalid begin \"{}\"", where, begin[dim]));
            }
        }
        return offsets;
    }


    void validate_units(const ActionConfig& config,
                        const std::vector<Unit>& units,
                        const BackboneShapeLookup& backbone,
                        std::span<const std::string_view> host_inputs)
    {
        const size_t action_values = static_cast<size_t>(config.horizon) * config.action_lanes;
        // Engine-owned buffers shared by several ports must agree on dtype and DRAM shape.
        std::map<std::string, std::pair<std::string, std::vector<size_t>>> owned;
        bool reads_actions = false;
        bool has_step      = false;
        auto check_port    = [&](const Unit& unit, const UnitPort& port, bool output) {
            const auto where  = fmt::format("unit {} {} {}", unit.name, output ? "output" : "input", port.name);
            const size_t elem = element_size(port.dtype);
            if (!elem) { fail(UnitsName, fmt::format("{}: unsupported dtype {}", where, port.dtype)); }
            if (port.kind == BindKind::Backbone)
            {
                if (output && port.target != "input_embeds")
                {
                    fail(UnitsName, fmt::format("{}: units write only backbone:input_embeds", where));
                }
                const auto shape = backbone(port.target);
                if (!shape)
                {
                    fail(UnitsName, fmt::format("{}: the prefix model has no buffer {}", where, port.target));
                }
                if (port.explicit_dram_shape && squeeze(port.dram_shape) != squeeze(*shape))
                {
                    fail(UnitsName, fmt::format("{}: dram_shape {} differs from {} {}", where, port.dram_shape,
                                                   port.target, *shape));
                }
                // A port binds whole rows of a backbone buffer. A RoPE table is rope_dimension_count / 2 or
                // head_dim wide (lm_cfg.rope_cfg.rope_full_width), and a unit compiled for the other width
                // would read part of each row.
                if (port.shape.empty() || shape->empty() || port.shape.back() != shape->back())
                {
                    fail(UnitsName, fmt::format("{}: binds rows of {} values, {} {} has rows of {}", where,
                                                port.shape.empty() ? 0 : port.shape.back(), port.target, *shape,
                                                shape->empty() ? 0 : shape->back()));
                }
                // The region a unit binds, at the largest prefix_valid (every prefix row valid), must lie
                // inside the buffer: a K/V cache has context rows, the units read the group's rows.
                const auto offsets = resolve_begin(port, shape->size(), where);
                const size_t rank  = shape->size();
                if (offsets.before_end > config.prefix_rows)
                {
                    fail(UnitsName, fmt::format("{}: binds {} rows before the end of a {}-row prefix", where,
                                                   offsets.before_end, config.prefix_rows));
                }
                // The largest value of the moving entry: every prefix row valid. A next position is not
                // larger than the number of valid rows (an image advances it by at most its rows).
                const size_t moving = config.prefix_rows - offsets.before_end;
                for (size_t dim = 0; dim < rank; ++dim)
                {
                    const size_t lead   = rank - dim;
                    const size_t extent = port.shape.size() >= lead ? port.shape[port.shape.size() - lead] : 1;
                    const size_t first  = offsets.begin[dim] + (offsets.prefix_valid_dim == dim ? moving : 0);
                    if (first + extent > (*shape)[dim])
                    {
                        fail(UnitsName, fmt::format("{}: binds {} {} from {}{}, past the {} of {} {}", where, extent,
                                                    dim + 2 == rank ? "rows" : "values", first,
                                                    offsets.prefix_valid_dim == dim ? " (all prefix rows valid)" : "",
                                                       (*shape)[dim], port.target, *shape));
                    }
                }
                return;
            }
            if (!port.begin.empty()) { fail(UnitsName, fmt::format("{}: begin applies to backbone buffers", where)); }
            if (count_elements(port.dram_shape) != count_elements(port.shape))
            {
                fail(UnitsName,
                        fmt::format("{}: dram_shape {} does not hold the shape {}", where, port.dram_shape, port.shape));
            }
            std::string owner = port.target;
            switch (port.kind)
            {
                case BindKind::Backbone: break;
                case BindKind::Buffer:
                    if (output && port.target == VelocityBuffer && count_elements(port.shape) != action_values)
                    {
                        fail(UnitsName, fmt::format("{}: the velocity must hold [{}, {}]", where, config.horizon,
                                                       config.action_lanes));
                    }
                    break;
                case BindKind::Table:
                {
                    const auto table = std::find_if(config.step_tables.begin(), config.step_tables.end(),
                                                       [&](const StepTable& t) { return t.name == port.target; });
                    if (table == config.step_tables.end())
                    {
                        fail(UnitsName, fmt::format("{}: no step table {} in vla_config.json", where, port.target));
                    }
                    const auto per_step = std::accumulate(table->shape.begin() + 1, table->shape.end(), size_t { 1 },
                                                             std::multiplies<> {});
                    if (port.dtype != "bfloat16" || per_step != count_elements(port.shape))
                    {
                        fail(UnitsName,
                                fmt::format("{}: step table {} rows hold {} values; the port takes {} {}", where,
                                            port.target, per_step, count_elements(port.shape), port.dtype));
                    }
                    owner = "table:" + port.target;
                    break;
                }
                case BindKind::State:
                    if (count_elements(port.shape) < config.state_dim)
                    {
                        fail(UnitsName, fmt::format("{}: narrower than the {} state values", where, config.state_dim));
                    }
                    owner = "input:state";
                    break;
                case BindKind::Actions:
                    if (count_elements(port.shape) != action_values)
                    {
                        fail(UnitsName,
                                fmt::format("{}: needs [{}, {}] actions", where, config.horizon, config.action_lanes));
                    }
                    reads_actions = true;
                    owner         = "input:actions";
                    break;
                case BindKind::Input:
                    if (std::find(host_inputs.begin(), host_inputs.end(), port.target) == host_inputs.end())
                    {
                        fail(UnitsName, fmt::format("{}: nothing in this policy fills input:{}", where, port.target));
                    }
                    owner = "input:" + port.target;
                    break;
                case BindKind::Mask:
                    if (port.dtype != "bfloat16" || port.shape.size() < 2
                        || (has_action_rows(*find_mask_kind(port.target))
                            && port.shape[port.shape.size() - 2] != config.suffix_rows()))
                    {
                        fail(UnitsName, fmt::format("{}: a mask is bfloat16; joint and cross masks have {} query rows",
                                                       where, config.suffix_rows()));
                    }
                    {
                        // Prefix keys are the compiled group (prefix.tokens), not the context.
                        const auto kind   = *find_mask_kind(port.target);
                        const size_t keys = port.shape.back();
                        const size_t prefix =
                            kind == MaskKind::Joint ? keys - std::min<size_t>(keys, config.suffix_rows()) : keys;
                        if (prefix != config.prefix_tokens)
                        {
                            fail(UnitsName,
                                    fmt::format("{}: a {} mask of {} columns has {} prefix keys; the prefix group has {}",
                                                where, port.target, keys, prefix, config.prefix_tokens));
                        }
                    }
                    owner = "mask:" + port.target;
                    break;
            }
            const std::pair<std::string, std::vector<size_t>> layout { port.dtype, squeeze(port.dram_shape) };
            const auto [it, inserted] = owned.try_emplace(owner, layout);
            if (!inserted && it->second != layout)
            {
                fail(UnitsName, fmt::format("{}: {} is bound with different shapes or dtypes", where, owner));
            }
        };

        // Every device buffer must be written earlier in the request than it is read.
        std::set<std::string> written;
        bool writes_velocity = false;
        auto visit           = [&](const Unit& unit) {
            for (const auto& port : unit.inputs)
            {
                check_port(unit, port, false);
                if (port.kind == BindKind::Buffer && !written.contains(port.target))
                {
                    fail(UnitsName,
                                   fmt::format("unit {} reads buffer:{} before any unit writes it", unit.name, port.target));
                }
            }
            for (const auto& port : unit.outputs)
            {
                check_port(unit, port, true);
                if (port.kind == BindKind::Buffer) { written.insert(port.target); }
                writes_velocity |=
                    unit.phase == UnitPhase::Step && port.kind == BindKind::Buffer && port.target == VelocityBuffer;
            }
        };
        for (const bool before_prefix : { true, false })
        {
            for (const auto& unit : units)
            {
                if (unit.phase == UnitPhase::Request && unit.writes_prefix == before_prefix) { visit(unit); }
            }
        }
        for (const auto& unit : units)
        {
            if (unit.phase != UnitPhase::Step) { continue; }
            visit(unit);
            has_step = true;
        }
        if (!has_step) { fail(UnitsName, "no step unit"); }
        if (!reads_actions) { fail(UnitsName, "no unit reads input:actions"); }
        if (!writes_velocity) { fail(UnitsName, "no step unit writes buffer:velocity"); }
        // Each state and embeds segment's rows are written by a request unit output bound to
        // backbone:input_embeds at the segment's first row.
        std::set<uint32_t> written_rows;
        for (const auto& unit : units)
        {
            for (const auto& port : unit.outputs)
            {
                if (port.kind == BindKind::Backbone && port.target == "input_embeds")
                {
                    written_rows.insert(resolve_begin(port, 2, unit.name).begin.front());
                }
            }
        }
        uint32_t row = 0;
        for (const auto& segment : config.segments)
        {
            const bool written_kind =
                segment.kind == PrefixSegment::Kind::State || segment.kind == PrefixSegment::Kind::Embeds;
            if (written_kind && !written_rows.contains(row))
            {
                fail(UnitsName, fmt::format("prefix {} segment {} at row {} needs a request unit output bound to "
                                            "backbone:input_embeds with begin {}",
                                            segment.kind == PrefixSegment::Kind::State ? "state" : "embeds",
                                            segment.key, row, row));
            }
            row += segment.rows;
        }
    }

} // namespace simaai::llima::action
