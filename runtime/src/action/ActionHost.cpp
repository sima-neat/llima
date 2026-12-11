#include "action/ActionHost.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>

#include <fmt/format.h>

#include "ActionModel.hpp"
#include "Utils.hpp"

namespace simaai::llima::action
{
    namespace
    {
        float spread(const Normalization& normalization, size_t index)
        {
            const float value = normalization.high[index] - normalization.low[index];
            return value == 0.0f ? normalization.epsilon : value;
        }

        bool without_range(const Normalization& normalization, size_t index)
        {
            return !normalization.no_range.empty() && normalization.no_range[index];
        }

        // Python's str.isspace() for ASCII characters.
        bool is_python_space(char c)
        {
            return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f');
        }

        void replace_all(std::string& text, std::string_view from, std::string_view to)
        {
            for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
            {
                text.replace(at, from.size(), to);
            }
        }
    } // namespace


    std::vector<float> normalize(std::span<const float> values, const Normalization& normalization)
    {
        std::vector<float> out(values.begin(), values.end());
        normalize_in_place(out, normalization);
        return out;
    }

    void normalize_in_place(std::span<float> out, const Normalization& normalization)
    {
        for (size_t i = 0; i < out.size(); ++i)
        {
            switch (normalization.mode)
            {
                case NormalizationMode::Identity: break;
                case NormalizationMode::MeanStd:
                    out[i] = (out[i] - normalization.mean[i]) / (normalization.std[i] + normalization.epsilon);
                    break;
                case NormalizationMode::MinMax:
                case NormalizationMode::Quantiles:
                    out[i] = without_range(normalization, i) ?
                                 0.0f :
                                 2.0f * (out[i] - normalization.low[i]) / spread(normalization, i) - 1.0f;
                    break;
            }
        }
    }

    void unnormalize(std::span<float> values, const Normalization& normalization, size_t row)
    {
        const size_t first = normalization.rows > 1 ? row * values.size() : 0;
        for (size_t i = 0; i < values.size(); ++i)
        {
            const size_t index = first + i;
            switch (normalization.mode)
            {
                case NormalizationMode::Identity: break;
                case NormalizationMode::MeanStd:
                    values[i] = values[i] * normalization.std[index] + normalization.mean[index];
                    break;
                case NormalizationMode::MinMax:
                case NormalizationMode::Quantiles:
                    values[i] = without_range(normalization, index) ?
                                    normalization.low[index] :
                                    (values[i] + 1.0f) / 2.0f * spread(normalization, index) + normalization.low[index];
                    break;
            }
        }
    }


    void clip(std::span<float> values, const std::optional<std::pair<float, float>>& bounds)
    {
        if (!bounds) { return; }
        for (auto& value : values) { value = std::clamp(value, bounds->first, bounds->second); }
    }


    bool fit_instruction_tokens(std::vector<uint32_t>& ids, const InstructionSpec& spec)
    {
        const size_t limit = spec.max_tokens;
        if (ids.size() <= limit) { return false; }
        if (spec.truncation == InstructionSpec::Truncation::None)
        {
            throw std::invalid_argument(fmt::format("The instruction has {} tokens; the model was compiled for at "
                                                    "most {} and does not truncate",
                                                    ids.size(), limit));
        }
        const size_t kept_prefix = spec.add_bos && !ids.empty() ? 1 : 0;
        if (limit < kept_prefix) { throw std::invalid_argument("instruction.max_tokens leaves no room for the BOS"); }
        if (spec.truncation == InstructionSpec::Truncation::Right) { ids.resize(limit); }
        else
        {
            ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(kept_prefix),
                      ids.end() - static_cast<std::ptrdiff_t>(limit - kept_prefix));
        }
        return true;
    }


    void check_tokenizer_vocabulary(size_t tokenizer_tokens, size_t embedding_rows)
    {
        // Checkpoints pad embedding tables to an alignment, far below this bound (a few hundred rows).
        constexpr size_t max_padding_rows = 1024;
        if (tokenizer_tokens > embedding_rows || tokenizer_tokens + max_padding_rows < embedding_rows)
        {
            throw std::runtime_error(fmt::format("The tokenizer has {} tokens for an embedding table of {} rows; "
                                                 "devkit/tokenizer.json does not belong to this model",
                                                 tokenizer_tokens, embedding_rows));
        }
    }


    std::string
    build_prompt(const InstructionSpec& spec, std::string_view instruction, std::span<const float> normalized_state)
    {
        std::string task(instruction.empty() ? std::string_view(spec.default_text) : instruction);
        if (spec.strip)
        {
            const auto first = std::find_if_not(task.begin(), task.end(), is_python_space);
            const auto last  = std::find_if_not(task.rbegin(), task.rend(), is_python_space).base();
            task             = first < last ? std::string(first, last) : std::string();
        }
        if (spec.lower || spec.keep_alnum)
        {
            const auto field = spec.lower ? "instruction.clean_text.lower" : "instruction.clean_text.keep";
            if (std::any_of(task.begin(), task.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x80; }))
            {
                throw std::invalid_argument(
                    fmt::format("{} supports ASCII instructions only; the instruction has other characters", field));
            }
        }
        if (spec.lower)
        {
            std::transform(task.begin(), task.end(), task.begin(),
                           [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
        }
        if (spec.keep_alnum)
        {
            std::erase_if(task, [](char c) {
                const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
                return !(alnum || c == '_' || is_python_space(c));
            });
        }
        for (const auto& [from, to] : spec.replacements) { replace_all(task, from, to); }
        if (spec.append_newline && !task.ends_with('\n')) { task += '\n'; }
        if (spec.template_text.empty()) { return task; }

        std::string state;
        if (spec.state_bins)
        {
            // np.digitize(state, np.linspace(low, high, bins + 1)[:-1]) - 1
            const auto [low, high] = spec.state_range;
            const double width     = (static_cast<double>(high) - low) / spec.state_bins;
            for (size_t i = 0; i < normalized_state.size(); ++i)
            {
                const double value = normalized_state[i];
                int bin            = -1;
                if (value >= low)
                {
                    bin = std::min<int>(static_cast<int>(spec.state_bins) - 1,
                                        static_cast<int>(std::floor((value - low) / width)));
                }
                if (i) { state += ' '; }
                state += std::to_string(bin);
            }
        }
        std::string text = spec.template_text;
        replace_all(text, "{task}", task);
        replace_all(text, "{state}", state);
        return text;
    }


    PrefixLayout make_prefix_layout(std::span<const PrefixSegment> segments,
                                    uint32_t width,
                                    std::span<const uint8_t> present,
                                    uint32_t language_valid,
                                    std::span<const uint32_t> embeds_valid)
    {
        PrefixLayout layout;
        layout.embeds_valid.assign(embeds_valid.begin(), embeds_valid.end());
        size_t embeds = 0;
        layout.valid.assign(width, 0);
        layout.cumulative.assign(width, 0);
        layout.image.assign(width, 0);
        uint32_t row        = 0;
        uint32_t cumulative = 0;
        for (const auto& segment : segments)
        {
            bool segment_valid = !segment.always_masked;
            if (segment.kind == PrefixSegment::Kind::Image && segment_valid)
            {
                segment_valid = present[segment.slot] != 0;
            }
            // An embeds segment's valid rows are its last ones.
            uint32_t first_valid = 0;
            if (segment.kind == PrefixSegment::Kind::Embeds)
            {
                const uint32_t count = embeds < embeds_valid.size() ? embeds_valid[embeds] : 0;
                if (count > segment.rows)
                {
                    throw std::invalid_argument(
                        fmt::format("An embeds segment of {} rows cannot have {} valid", segment.rows, count));
                }
                first_valid = segment.rows - count;
                ++embeds;
            }
            for (uint32_t i = 0; i < segment.rows; ++i, ++row)
            {
                if (row >= width) { throw std::runtime_error("Prefix segments exceed the compiled group width"); }
                cumulative += segment.att;
                layout.cumulative[row] = cumulative;
                layout.image[row]      = segment.kind == PrefixSegment::Kind::Image;
                const bool valid       = segment.kind == PrefixSegment::Kind::Language ? i < language_valid :
                                         segment.kind == PrefixSegment::Kind::Embeds   ? i >= first_valid :
                                                                                         segment_valid;
                layout.valid[row]      = valid;
                layout.valid_rows += valid;
            }
        }
        if (embeds_valid.size() > embeds)
        {
            throw std::invalid_argument(
                fmt::format("{} embeds counts for {} embeds segments", embeds_valid.size(), embeds));
        }
        for (; row < width; ++row) { layout.cumulative[row] = cumulative; }
        return layout;
    }

    void write_prefix_mask(const PrefixLayout& layout, std::span<std::byte> out, size_t row_bytes)
    {
        const size_t width = layout.valid.size();
        if (row_bytes < width * sizeof(Eigen::bfloat16) || out.size() < width * row_bytes)
        {
            throw std::logic_error("Prefix mask size mismatch");
        }
        std::vector<Eigen::bfloat16> row(width);
        for (size_t query = 0; query < width; ++query)
        {
            // The cumulative att never decreases along the rows, so equal rows are adjacent.
            if (query == 0 || layout.cumulative[query] != layout.cumulative[query - 1])
            {
                for (size_t key = 0; key < width; ++key)
                {
                    const bool visible = layout.valid[key] && layout.cumulative[key] <= layout.cumulative[query];
                    row[key]           = visible ? MaskVisible : MaskHidden;
                }
            }
            std::memcpy(out.data() + query * row_bytes, row.data(), width * sizeof(Eigen::bfloat16));
        }
    }

    void write_mask_rows(std::span<const Eigen::bfloat16> values,
                         uint32_t columns,
                         std::span<std::byte> out,
                         size_t row_bytes)
    {
        const size_t rows = columns ? values.size() / columns : 0;
        if (!columns || rows * columns != values.size() || row_bytes < columns * sizeof(Eigen::bfloat16)
            || out.size() < rows * row_bytes)
        {
            throw std::logic_error("Head mask size mismatch");
        }
        for (size_t row = 0; row < rows; ++row)
        {
            std::memcpy(out.data() + row * row_bytes, values.data() + row * columns, columns * sizeof(Eigen::bfloat16));
        }
    }

    uint32_t find_valid_end(const PrefixLayout& layout)
    {
        for (size_t row = layout.valid.size(); row > 0; --row)
        {
            if (layout.valid[row - 1]) { return static_cast<uint32_t>(row); }
        }
        return 0;
    }


    std::vector<Eigen::bfloat16> make_valid_flags(const PrefixLayout& layout, size_t rows)
    {
        std::vector<Eigen::bfloat16> flags(rows, Eigen::bfloat16 { 0.0f });
        for (size_t row = 0; row < std::min(rows, layout.valid.size()); ++row)
        {
            if (layout.valid[row]) { flags[row] = Eigen::bfloat16 { 1.0f }; }
        }
        return flags;
    }


    void check_language_last(const ActionConfig& config)
    {
        if (config.segments.empty() || config.segments.back().kind != PrefixSegment::Kind::Language)
        {
            throw std::runtime_error("vla_config.json: this prefix (linear-attention layers, a unit reading rows "
                                     "from the end of the valid rows, or an embeds segment) needs the language "
                                     "segment last");
        }
        for (size_t i = 0; i < config.segments.size(); ++i)
        {
            const auto& segment = config.segments[i];
            if (segment.always_masked || (segment.kind == PrefixSegment::Kind::Embeds && i > 0))
            {
                throw std::runtime_error(fmt::format("vla_config.json: prefix.segments[{}] ({}) would leave masked "
                                                     "rows between valid ones; this prefix takes an embeds segment "
                                                     "only first and no always_masked segment",
                                                     i, segment.always_masked ? "always_masked" : "embeds"));
            }
        }
        for (const auto& camera : config.cameras)
        {
            if (camera.optional)
            {
                throw std::runtime_error(fmt::format("policy_contract.json: camera {} is optional; this prefix "
                                                     "(linear-attention layers, a unit reading rows from the end "
                                                     "of the valid rows, or an embeds segment) takes no optional "
                                                     "camera",
                                                     camera.key));
            }
        }
    }


    float numpy_sum(std::span<const float> values)
    {
        const size_t n = values.size();
        if (n < 8)
        {
            float sum = 0.0f;
            for (const float value : values) { sum += value; }
            return sum;
        }
        // NumPy's pairwise_sum below its block size of 128 values: eight running sums, combined in pairs,
        // then the values past the last multiple of eight.
        if (n > 128) { throw std::invalid_argument("numpy_sum covers at most 128 values"); }
        std::array<float, 8> r {};
        for (size_t i = 0; i < 8; ++i) { r[i] = values[i]; }
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
        {
            for (size_t j = 0; j < 8; ++j) { r[j] += values[i + j]; }
        }
        float sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) { sum += values[i]; }
        return sum;
    }


    uint32_t flow_start(const FlowSource& source,
                        std::span<const float> logits,
                        std::span<const float> coefficients,
                        std::span<float> x,
                        uint32_t horizon,
                        uint32_t lanes)
    {
        const uint32_t k = source.components;
        const uint32_t d = source.lanes;
        if (logits.size() != k || coefficients.size() != static_cast<size_t>(k) * 2
            || x.size() != static_cast<size_t>(horizon) * lanes || lanes < d)
        {
            throw std::invalid_argument(fmt::format("Flow source: {} logits, {} coefficients and {} draws do not fit "
                                                    "{} templates over [{}, {}]",
                                                    logits.size(), coefficients.size(), x.size(), k, horizon, lanes));
        }
        // 1. The template: the first maximum of logits + logit_shift.
        uint32_t m = 0;
        float best = logits[0] + source.logit_shift[0];
        for (uint32_t i = 1; i < k; ++i)
        {
            const float score = logits[i] + source.logit_shift[i];
            if (score > best)
            {
                best = score;
                m    = i;
            }
        }
        // 2. Softplus (threshold 20) of the length coefficient; the yaw coefficient.
        const float c0 = coefficients[2 * m];
        const float a  = c0 > 20.0f ? c0 : std::log1p(std::exp(std::min(c0, 20.0f)));
        const float b  = coefficients[2 * m + 1];
        // 3. Length and total yaw.
        const float length = std::clamp(a, 0.0f, source.max_normalized_length) * source.length_scale;
        const float phi = std::clamp(b * static_cast<float>(std::numbers::pi), -source.max_abs_yaw, source.max_abs_yaw);
        // 4. Per-step yaw and distance.
        const std::span<const float> template_yaw(source.template_yaw.data() + static_cast<size_t>(m) * horizon,
                                                  horizon);
        const float spread = (phi - numpy_sum(template_yaw)) / static_cast<float>(horizon);
        const float limit  = static_cast<float>(std::numbers::pi / 2 - 1e-4);
        // 5-6. Physical step, then its normalized mean; 7. the Cholesky residual of the draws.
        std::vector<float> mean(static_cast<size_t>(horizon) * d);
        for (uint32_t h = 0; h < horizon; ++h)
        {
            const size_t at         = static_cast<size_t>(m) * horizon + h;
            const float yaw         = std::clamp(template_yaw[h] + spread, -limit, limit);
            const float distance    = source.template_distance[at] * length;
            const float physical[3] = { distance * std::cos(yaw), distance * std::sin(yaw),
                                        source.template_z[at] * length };
            for (uint32_t j = 0; j < d; ++j)
            {
                const float lo  = source.action_min[j];
                const float hi  = source.action_max[j];
                mean[h * d + j] = hi > lo ? (physical[j] - lo) / (hi - lo + 1e-8f) * 2.0f - 1.0f : -1.0f;
            }
        }
        const size_t n = static_cast<size_t>(horizon) * d;
        std::vector<float> draws(n);
        for (uint32_t h = 0; h < horizon; ++h)
        {
            for (uint32_t j = 0; j < d; ++j) { draws[h * d + j] = x[static_cast<size_t>(h) * lanes + j]; }
        }
        const float* factor = source.noise_cholesky.data() + static_cast<size_t>(m) * n * n;
        for (size_t row = 0; row < n; ++row)
        {
            float residual = 0.0f;
            for (size_t col = 0; col < n; ++col) { residual += factor[row * n + col] * draws[col]; }
            const uint32_t j         = static_cast<uint32_t>(row % d);
            const bool movable       = source.action_max[j] > source.action_min[j];
            x[(row / d) * lanes + j] = movable ? mean[row] + source.noise_scale * residual : mean[row];
        }
        // Lanes past the template's keep their draws.
        return m;
    }


    void apply_stop_rule(std::span<float> actions, uint32_t rows, uint32_t dim, const StopRule& rule)
    {
        for (uint32_t row = 0; row < rows; ++row)
        {
            auto* values = actions.data() + static_cast<size_t>(row) * dim;
            if (values[rule.lane] > rule.threshold)
            {
                for (const auto lane : rule.zero_lanes) { values[lane] = 0.0f; }
            }
        }
    }


    std::vector<Eigen::bfloat16> make_head_mask(const PrefixLayout& layout,
                                                MaskKind kind,
                                                SuffixAttention attention,
                                                uint32_t horizon,
                                                uint32_t rows,
                                                uint32_t columns)
    {
        const bool joint              = kind == MaskKind::Joint;
        const uint32_t prefix_columns = joint ? columns - horizon : columns;
        if (joint && columns < horizon)
        {
            throw std::runtime_error(
                fmt::format("Joint action mask of {} columns is narrower than the horizon {}", columns, horizon));
        }
        // The prefix keys every row sees.
        std::vector<Eigen::bfloat16> prefix(prefix_columns, MaskHidden);
        for (uint32_t key = 0; key < std::min<uint32_t>(prefix_columns, layout.valid.size()); ++key)
        {
            const bool visible = layout.valid[key]
                                 && (kind == MaskKind::Image ? layout.image[key] != 0 :
                                     kind == MaskKind::Text  ? layout.image[key] == 0 :
                                                               true);
            if (visible) { prefix[key] = MaskVisible; }
        }
        std::vector<Eigen::bfloat16> mask(static_cast<size_t>(rows) * columns, MaskHidden);
        for (uint32_t query = 0; query < rows; ++query)
        {
            auto* row = mask.data() + static_cast<size_t>(query) * columns;
            std::copy(prefix.begin(), prefix.end(), row);
            if (!joint) { continue; }
            for (uint32_t key = 0; key < horizon; ++key)
            {
                if (attention == SuffixAttention::Bidirectional || key <= query)
                {
                    row[prefix_columns + key] = MaskVisible;
                }
            }
        }
        return mask;
    }


    void encode_bf16(std::span<const float> values, std::span<Eigen::bfloat16> out, std::string_view what)
    {
        if (values.size() != out.size()) { throw std::logic_error("BF16 encode size mismatch"); }
        // Branch-free first (vectorized: GCC does not at -O2 without the pragma), then the checks only when a
        // value failed them.
        uint32_t failed = 0;
#pragma omp simd reduction(| : failed)
        for (size_t i = 0; i < values.size(); ++i)
        {
            const uint32_t bits = std::bit_cast<uint32_t>(values[i]);
            const auto encoded  = static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            failed |= static_cast<uint32_t>((bits & 0x7f800000u) == 0x7f800000u)
                      | static_cast<uint32_t>((encoded & 0x7f80u) == 0x7f80u);
            out[i] = Eigen::numext::bit_cast<Eigen::bfloat16>(encoded);
        }
        if (!failed) { return; }
        for (size_t i = 0; i < values.size(); ++i)
        {
            if (!std::isfinite(values[i]))
            {
                throw NonFiniteActionError(fmt::format("Non-finite {} value at index {}", what, i));
            }
            // Round to nearest even, as torch and the MLA expect.
            uint32_t bits = std::bit_cast<uint32_t>(values[i]);
            bits += 0x7fffu + ((bits >> 16) & 1u);
            const auto encoded = static_cast<uint16_t>(bits >> 16);
            // Rounding up near the float maximum overflows to infinity.
            if ((encoded & 0x7f80u) == 0x7f80u)
            {
                throw NonFiniteActionError(
                    fmt::format("{} value {} at index {} exceeds the BF16 range", what, values[i], i));
            }
            out[i] = Eigen::numext::bit_cast<Eigen::bfloat16>(encoded);
        }
    }

    void decode_bf16(std::span<const Eigen::bfloat16> values, std::span<float> out, std::string_view what)
    {
        if (values.size() != out.size()) { throw std::logic_error("BF16 decode size mismatch"); }
        for (size_t i = 0; i < values.size(); ++i)
        {
            const auto bits = Eigen::numext::bit_cast<uint16_t>(values[i]);
            // A BF16 value is non-finite exactly when its exponent bits are all set.
            if ((bits & 0x7f80u) == 0x7f80u)
            {
                throw NonFiniteActionError(fmt::format("The model produced a non-finite {} at index {}", what, i));
            }
            out[i] = std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
        }
    }

    void euler_step(std::span<float> x, std::span<const float> velocity, float dt)
    {
        for (size_t i = 0; i < x.size(); ++i) { x[i] += dt * velocity[i]; }
    }


    std::vector<float>
    make_model_state(std::span<const float> state, bool model_coordinates, const ActionConfig& config)
    {
        auto model_state = model_coordinates ? std::vector<float>(state.begin(), state.end()) :
                                               normalize(state, config.state_normalization);
        clip(model_state, config.clip);
        return model_state;
    }


    std::vector<float> postprocess_actions(std::span<const float> x,
                                           uint32_t horizon,
                                           uint32_t lanes,
                                           const ActionConfig& config,
                                           std::span<const float> raw_state,
                                           bool model_coordinates)
    {
        const uint32_t dim = config.action_dim;
        std::vector<float> actions(static_cast<size_t>(horizon) * dim);
        for (uint32_t step = 0; step < horizon; ++step)
        {
            std::span<float> row(actions.data() + static_cast<size_t>(step) * dim, dim);
            std::copy_n(x.data() + static_cast<size_t>(step) * lanes, dim, row.begin());
            clip(row, config.clip);
            if (model_coordinates) { continue; }
            unnormalize(row, config.action_normalization, step);
            for (uint32_t i = 0; i < config.relative_state_index.size(); ++i)
            {
                if (const auto index = config.relative_state_index[i]; index >= 0) { row[i] += raw_state[index]; }
            }
        }
        for (size_t i = 0; i < actions.size(); ++i)
        {
            if (!std::isfinite(actions[i]))
            {
                throw NonFiniteActionError(fmt::format("Non-finite action at step {}, dimension {}", i / dim, i % dim));
            }
        }
        // The stop rule is defined on robot units; model coordinates are returned as the model computed them.
        if (config.stop && !model_coordinates) { apply_stop_rule(actions, horizon, dim, *config.stop); }
        return actions;
    }


    CameraInput make_camera_input(const CameraSpec& camera, std::vector<uint32_t> shape, uint64_t bytes)
    {
        const bool fixed = camera.fixed_source_size();
        return { camera.key,
                 std::move(shape),
                 "bfloat16",
                 bytes,
                 fixed ? camera.source_height : 0,
                 fixed ? camera.source_width : 0 };
    }


    void check_history(std::span<const float> history, const ActionConfig& config)
    {
        if (history.empty()) { return; }
        if (!config.memory)
        {
            throw std::invalid_argument("This policy keeps no memory of the episode; its requests take no history");
        }
        if (history.size() % config.action_dim != 0)
        {
            throw std::invalid_argument(
                fmt::format("History: {} values are not rows of {}", history.size(), config.action_dim));
        }
        for (const float value : history)
        {
            if (!std::isfinite(value)) { throw std::invalid_argument("History actions must be finite"); }
        }
    }


    void check_request(const ActionRequest& request,
                       const ActionConfig& config,
                       std::span<const CameraInput> camera_inputs,
                       bool mrope)
    {
        // Per camera at most one of images[k] and prepared[k]; each span is empty or has one entry per camera.
        if ((request.images.size() != config.cameras.size() && !(request.images.empty() && !request.prepared.empty()))
            || (!request.prepared.empty() && request.prepared.size() != config.cameras.size()))
        {
            throw std::invalid_argument(
                fmt::format("The model takes {} camera images or prepared inputs, got {} and {}", config.cameras.size(),
                            request.images.size(), request.prepared.size()));
        }
        for (size_t i = 0; i < config.cameras.size(); ++i)
        {
            const cv::Mat none;
            const auto& image   = request.images.empty() ? none : request.images[i];
            const bool prepared = !request.prepared.empty() && request.prepared[i].dmabuf_fd >= 0;
            if (prepared)
            {
                const auto& input = request.prepared[i];
                if (!image.empty())
                {
                    throw std::invalid_argument(
                        fmt::format("Camera {} has both an image and a prepared input", config.cameras[i].key));
                }
                if (camera_inputs.size() != config.cameras.size())
                {
                    throw std::invalid_argument(
                        fmt::format("Camera {} has no vision input to prepare", config.cameras[i].key));
                }
                if (input.bytes != camera_inputs[i].bytes)
                {
                    throw std::invalid_argument(fmt::format("Camera {}: a prepared input of {} bytes; the encoder "
                                                            "input has {}",
                                                            config.cameras[i].key, input.bytes,
                                                            camera_inputs[i].bytes));
                }
                if (input.offset % MlaRowSize != 0)
                {
                    throw std::invalid_argument(fmt::format("Camera {}: prepared offset {} is not a multiple of {} "
                                                            "bytes, the MLA's DMA address alignment",
                                                            config.cameras[i].key, input.offset, MlaRowSize));
                }
                continue;
            }
            if (image.empty())
            {
                if (!config.cameras[i].optional)
                {
                    throw std::invalid_argument(fmt::format("Camera {} is required", config.cameras[i].key));
                }
                if (mrope)
                {
                    // M-RoPE positions of the rows after a missing image are not defined by the architecture.
                    throw std::invalid_argument(fmt::format(
                        "Camera {} is absent; an M-RoPE prefix needs every camera image", config.cameras[i].key));
                }
                continue;
            }
            if (image.type() != CV_8UC3)
            {
                throw std::invalid_argument(fmt::format("Camera {} must be RGB uint8 HWC", config.cameras[i].key));
            }
            const auto& camera = config.cameras[i];
            if (camera.fixed_source_size()
                && (static_cast<uint32_t>(image.rows) != camera.source_height
                    || static_cast<uint32_t>(image.cols) != camera.source_width))
            {
                throw std::invalid_argument(
                    fmt::format("Camera {} frames must be {} x {} (height x width), got {} x {}", camera.key,
                                camera.source_height, camera.source_width, image.rows, image.cols));
            }
        }
        check_history(request.history, config);
        if (request.state.size() != config.state_dim)
        {
            throw std::invalid_argument(
                fmt::format("The model takes {} state values, got {}", config.state_dim, request.state.size()));
        }
        for (const float value : request.state)
        {
            if (!std::isfinite(value)) { throw std::invalid_argument("State values must be finite"); }
        }
        if (!request.tokens.empty() && !request.model_coordinates)
        {
            throw std::invalid_argument("Token IDs are accepted only with model_coordinates");
        }
        if (request.tokens.size() > config.instruction.max_tokens)
        {
            throw std::invalid_argument(fmt::format("{} prompt tokens exceed the compiled {}", request.tokens.size(),
                                                    config.instruction.max_tokens));
        }
        const size_t noise_size = static_cast<size_t>(config.horizon) * config.action_lanes;
        if (!request.noise.empty() && request.noise.size() != noise_size)
        {
            throw std::invalid_argument(fmt::format("Noise must hold [{}, {}] values, got {}", config.horizon,
                                                    config.action_lanes, request.noise.size()));
        }
    }


} // namespace simaai::llima::action
