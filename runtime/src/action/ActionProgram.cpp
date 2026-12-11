#include "action/ActionProgram.hpp"

#include <algorithm>
#include <cstring>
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
        size_t count_elements(const std::vector<uint32_t>& shape)
        {
            return std::accumulate(shape.begin(), shape.end(), size_t { 1 }, std::multiplies<> {});
        }

        std::vector<size_t> to_sizes(const std::vector<uint32_t>& shape)
        {
            return { shape.begin(), shape.end() };
        }

        // The step result the host integrates (units.json output "bind": "buffer:velocity").
        constexpr const char* VelocityBuffer = "velocity";
    } // namespace


    // How one port is bound at queue time.
    struct ActionProgram::Binding
    {
        enum class Kind
        {
            Fixed,
            TableRow,     // begin[0] = step * rows_per_step
            PrefixOffset, // begin[offset_dim] += prefix_valid
            PrefixEnd,    // begin[offset_dim] += valid_end - before_end
            NextPosition  // begin[offset_dim] += next_position
        };
        Kind kind         = Kind::Fixed;
        MlaBuffer* buffer = nullptr;
        std::vector<uint32_t> begin;
        std::optional<std::vector<uint32_t>> shape;
        size_t offset_dim      = 0;
        uint32_t rows_per_step = 0;
        uint32_t before_end    = 0;

        [[nodiscard]] MlaBufferSlice make_slice(const std::vector<uint32_t>& at) const
        {
            if (shape) { return MlaBufferSlice { buffer, at, *shape }; }
            if (at.empty()) { return MlaBufferSlice { buffer }; }
            return MlaBufferSlice { buffer, at };
        }
    };

    struct ActionProgram::BoundUnit
    {
        std::string name;
        UnitPhase phase;
        bool writes_prefix = false;
        std::optional<size_t> embeds; // The embeds segment (in segment order) the unit writes.
        std::vector<Binding> inputs;
        std::vector<Binding> outputs;
        std::unique_ptr<MlaModelWithBuffer> program;
    };


    ActionProgram::ActionProgram(const ActionConfig& config,
                                 const std::vector<Unit>& units,
                                 FileProvider& files,
                                 const BackboneLookup& backbone,
                                 std::span<const std::string_view> host_inputs) : config_(config), backbone_(backbone)
    {
        validate_units(
            config, units,
            [&](const std::string& name) -> std::optional<std::vector<size_t>> {
                const auto* buffer = backbone_(name);
                if (!buffer) { return std::nullopt; }
                return buffer->get_shape();
            },
            host_inputs);
        // The first row of each embeds segment: its writer's output begins there.
        std::map<uint32_t, size_t> embeds_rows;
        {
            uint32_t row = 0;
            for (const auto& segment : config.segments)
            {
                if (segment.kind == PrefixSegment::Kind::Embeds) { embeds_rows.emplace(row, embeds_rows.size()); }
                row += segment.rows;
            }
        }
        for (const auto& unit : units)
        {
            auto bound           = std::make_unique<BoundUnit>();
            bound->name          = unit.name;
            bound->phase         = unit.phase;
            bound->writes_prefix = unit.writes_prefix;
            for (const auto& port : unit.outputs)
            {
                if (port.kind != BindKind::Backbone || port.target != "input_embeds") { continue; }
                const auto at = embeds_rows.find(resolve_begin(port, 2, unit.name).begin.front());
                if (at != embeds_rows.end()) { bound->embeds = at->second; }
            }
            std::vector<MlaBufferSlice> ifms;
            std::vector<MlaBufferSlice> ofms;
            for (const auto& port : unit.inputs)
            {
                bound->inputs.emplace_back(bind_port(unit, port, false, files));
                ifms.emplace_back(bound->inputs.back().make_slice(bound->inputs.back().begin));
            }
            for (const auto& port : unit.outputs)
            {
                bound->outputs.emplace_back(bind_port(unit, port, true, files));
                ofms.emplace_back(bound->outputs.back().make_slice(bound->outputs.back().begin));
            }
            bound->program =
                std::make_unique<MlaModelWithBuffer>(files.reserve(unit.elf), std::move(ifms), std::move(ofms));
            units_.emplace_back(std::move(bound));
        }
        // Host inputs convert through the staging buffer: sized once for the largest.
        size_t largest = 0;
        for (const auto& [name, input] : host_inputs_) { largest = std::max(largest, count_elements(input.shape)); }
        staging_.reserve(largest);
        MlaModelWithBuffer::load_all_models(files.reserve("elf_files"), &files);
        // Each port's size in units.json (dram_shape and dtype) against the program's ELF descriptors.
        for (size_t u = 0; u < units.size(); ++u)
        {
            for (const bool outputs : { false, true })
            {
                const auto& ports = outputs ? units[u].outputs : units[u].inputs;
                const auto bytes  = units_[u]->program->get_port_bytes(outputs);
                if (bytes.empty()) { continue; }
                if (bytes.size() != ports.size())
                {
                    throw std::runtime_error(fmt::format("units.json: unit {} has {} {}, its ELF {}", units[u].name,
                                                         ports.size(), outputs ? "outputs" : "inputs", bytes.size()));
                }
                for (size_t i = 0; i < ports.size(); ++i)
                {
                    if (mla_port_bytes(ports[i]) != bytes[i])
                    {
                        throw std::runtime_error(
                            fmt::format("units.json: unit {} {} {} needs {} bytes in MLA memory, its ELF port has {}",
                                        units[u].name, outputs ? "output" : "input", ports[i].name,
                                        mla_port_bytes(ports[i]), bytes[i]));
                    }
                }
            }
        }
    }

    ActionProgram::~ActionProgram() = default;


    MlaBuffer& ActionProgram::define_buffer(std::map<std::string, std::unique_ptr<MlaBuffer>>& owner,
                                            const std::string& name,
                                            const std::vector<uint32_t>& dram_shape,
                                            const std::string& dtype)
    {
        // validate_units checked that every port of one buffer agrees on its layout.
        auto [it, inserted] = owner.try_emplace(name);
        if (inserted)
        {
            it->second = std::make_unique<MlaBuffer>("action_" + name, to_sizes(dram_shape), dtype, true);
            it->second->allocate();
            it->second->clear();
        }
        return *it->second;
    }


    ActionProgram::Binding
    ActionProgram::bind_port(const Unit& unit, const UnitPort& port, bool output, FileProvider& files)
    {
        const auto where = fmt::format("units.json: unit {} {} {}", unit.name, output ? "output" : "input", port.name);
        Binding binding;
        switch (port.kind)
        {
            case BindKind::Backbone:
            {
                binding.buffer     = backbone_(port.target);
                const auto offsets = resolve_begin(port, binding.buffer->get_shape().size(), where);
                binding.begin      = offsets.begin;
                if (offsets.prefix_valid_dim)
                {
                    binding.offset_dim = *offsets.prefix_valid_dim;
                    switch (offsets.origin)
                    {
                        case PrefixOrigin::Valid: binding.kind = Binding::Kind::PrefixOffset; break;
                        case PrefixOrigin::End:
                            binding.kind       = Binding::Kind::PrefixEnd;
                            binding.before_end = offsets.before_end;
                            binds_prefix_end_  = true;
                            break;
                        case PrefixOrigin::NextPosition:
                            binding.kind         = Binding::Kind::NextPosition;
                            binds_next_position_ = true;
                            break;
                    }
                }
                break;
            }
            case BindKind::Buffer:
                binding.buffer = &define_buffer(buffers_, port.target, port.dram_shape, port.dtype);
                if (output && port.target == VelocityBuffer) { velocity_ = binding.buffer; }
                break;
            case BindKind::Table:
            {
                const auto& table = *std::find_if(config_.step_tables.begin(), config_.step_tables.end(),
                                                  [&](const StepTable& t) { return t.name == port.target; });
                // All steps' rows in one buffer; each step binds its own rows.
                auto rows = port.dram_shape;
                rows.front() *= config_.integrator.num_steps;
                const bool loaded = tables_.contains(port.target);
                binding.buffer    = &define_buffer(tables_, port.target, rows, port.dtype);
                if (!loaded)
                {
                    const auto array = load_npy(files, table.file);
                    if (array.word_size != sizeof(float) || array.num_vals != count_elements(rows))
                    {
                        throw std::runtime_error(fmt::format("{}: {} holds {} values, the step table needs {}", where,
                                                             table.file, array.num_vals, count_elements(rows)));
                    }
                    std::vector<Eigen::bfloat16> encoded(array.num_vals);
                    encode_bf16({ array.data<float>(), array.num_vals }, encoded, "step table");
                    binding.buffer->upload(encoded.data());
                }
                binding.kind          = Binding::Kind::TableRow;
                binding.rows_per_step = port.dram_shape.front();
                binding.begin.assign(port.dram_shape.size(), 0);
                binding.shape = port.dram_shape;
                break;
            }
            case BindKind::State:
                state_ = binding.buffer = &define_buffer(buffers_, "input_state", port.dram_shape, port.dtype);
                break;
            case BindKind::Actions:
                actions_ = binding.buffer = &define_buffer(buffers_, "input_actions", port.dram_shape, port.dtype);
                break;
            case BindKind::Input:
                binding.buffer = &define_buffer(buffers_, "input_" + port.target, port.dram_shape, port.dtype);
                host_inputs_.try_emplace(port.target, HostInput { binding.buffer, port.shape, port.dtype });
                break;
            case BindKind::Mask:
                binding.buffer = &define_buffer(buffers_, "mask_" + port.target, port.dram_shape, port.dtype);
                if (std::none_of(masks_.begin(), masks_.end(),
                                 [&](const Mask& m) { return m.buffer == binding.buffer; }))
                {
                    const auto kind     = find_mask_kind(port.target).value();
                    const uint32_t rows = has_action_rows(kind) ?
                                              config_.suffix_rows() :
                                              static_cast<uint32_t>(port.shape[port.shape.size() - 2]);
                    masks_.push_back({ kind, binding.buffer, rows, static_cast<uint32_t>(port.shape.back()) });
                }
                break;
        }
        return binding;
    }


    void ActionProgram::queue(BoundUnit& unit, uint32_t step, const PrefixLayout& prefix)
    {
        std::map<uint8_t, MlaBufferSlice> inputs;
        std::map<uint8_t, MlaBufferSlice> outputs;
        auto rebind = [&](const std::vector<Binding>& bindings, std::map<uint8_t, MlaBufferSlice>& overrides) {
            for (size_t port = 0; port < bindings.size(); ++port)
            {
                const auto& binding = bindings[port];
                switch (binding.kind)
                {
                    case Binding::Kind::Fixed: break;
                    case Binding::Kind::TableRow:
                    {
                        auto at    = binding.begin;
                        at.front() = step * binding.rows_per_step;
                        overrides.emplace(port, binding.make_slice(at));
                        break;
                    }
                    case Binding::Kind::PrefixOffset:
                    {
                        auto at = binding.begin;
                        at[binding.offset_dim] += prefix.valid_rows;
                        overrides.emplace(port, binding.make_slice(at));
                        break;
                    }
                    case Binding::Kind::PrefixEnd:
                    {
                        if (prefix.valid_end < binding.before_end)
                        {
                            throw std::runtime_error(fmt::format("Unit {}: the prefix ends at row {}, the unit reads "
                                                                 "{} rows before it",
                                                                 unit.name, prefix.valid_end, binding.before_end));
                        }
                        auto at = binding.begin;
                        at[binding.offset_dim] += prefix.valid_end - binding.before_end;
                        overrides.emplace(port, binding.make_slice(at));
                        break;
                    }
                    case Binding::Kind::NextPosition:
                    {
                        auto at = binding.begin;
                        at[binding.offset_dim] += prefix.next_position;
                        overrides.emplace(port, binding.make_slice(at));
                        break;
                    }
                }
            }
        };
        rebind(unit.inputs, inputs);
        rebind(unit.outputs, outputs);
        unit.program->add_to_queue(inputs.empty() ? nullptr : &inputs, outputs.empty() ? nullptr : &outputs);
    }

    void ActionProgram::queue_request(bool before_prefix, const PrefixLayout& prefix)
    {
        for (auto& unit : units_)
        {
            if (unit->phase == UnitPhase::Request && unit->writes_prefix == before_prefix
                && (!unit->embeds || embeds_written(prefix, *unit->embeds)))
            {
                queue(*unit, 0, prefix);
            }
        }
    }

    void ActionProgram::queue_step(uint32_t step, const PrefixLayout& prefix)
    {
        for (auto& unit : units_)
        {
            if (unit->phase == UnitPhase::Step) { queue(*unit, step, prefix); }
        }
    }


    void ActionProgram::upload_state(std::span<const float> normalized_state)
    {
        if (!state_) { return; }
        staging_.assign(state_->get_num_elems(), Eigen::bfloat16 { 0.0f });
        encode_bf16(normalized_state, std::span(staging_).first(normalized_state.size()), "state");
        if (staging_ == uploaded_state_) { return; }
        state_->upload(staging_.data());
        uploaded_state_ = staging_;
    }

    void ActionProgram::upload_masks(const PrefixLayout& layout)
    {
        // The caller uploads only when the prefix layout changed.
        for (const auto& mask : masks_)
        {
            const auto values = make_head_mask(layout, mask.kind, config_.suffix_attention, config_.suffix_rows(),
                                               mask.rows, mask.columns);
            if (values.size() != mask.buffer->get_num_elems())
            {
                throw std::runtime_error(
                    fmt::format("Action mask has {} values, its port {}", values.size(), mask.buffer->get_num_elems()));
            }
            // Rows start every padded MLA row (762 BF16 values = 1524 bytes in rows of 1536).
            std::vector<uint32_t> row(mask.buffer->get_shape().size(), 1);
            row.back() = mask.columns;
            write_mask_rows(
                values, mask.columns,
                { static_cast<std::byte*>(mask.buffer->get_virtual_addr()), mask.buffer->get_allocation_size() },
                mask.buffer->get_buf_len(row));
            mask.buffer->flush_cache();
        }
    }

    void ActionProgram::upload_actions(std::span<const float> x)
    {
        staging_.resize(x.size());
        encode_bf16(x, staging_, "action sample");
        actions_->upload(staging_.data());
    }

    void ActionProgram::download_velocity(std::span<float> velocity)
    {
        staging_.resize(velocity.size());
        velocity_->download(staging_.data());
        decode_bf16(staging_, velocity, "velocity");
    }

    size_t ActionProgram::get_output_size(const std::string& name) const
    {
        const auto it = buffers_.find(name);
        return it == buffers_.end() ? 0 : it->second->get_num_elems();
    }

    void ActionProgram::download_output(const std::string& name, std::span<float> values)
    {
        auto& buffer = *buffers_.at(name);
        if (values.size() != buffer.get_num_elems())
        {
            throw std::logic_error(
                fmt::format("Output {} holds {} values, not {}", name, buffer.get_num_elems(), values.size()));
        }
        if (buffer.get_dtype() == "float32")
        {
            buffer.download(values.data());
            return;
        }
        staging_.resize(values.size());
        buffer.download(staging_.data());
        decode_bf16(staging_, values, name);
    }

    void ActionProgram::forget_uploads()
    {
        uploaded_state_.clear();
    }


    std::optional<std::vector<uint32_t>> ActionProgram::get_input_shape(std::string_view name) const
    {
        const auto it = host_inputs_.find(name);
        if (it == host_inputs_.end()) { return std::nullopt; }
        return it->second.shape;
    }

    std::string ActionProgram::get_input_dtype(std::string_view name) const
    {
        const auto it = host_inputs_.find(name);
        return it == host_inputs_.end() ? std::string() : it->second.dtype;
    }

    namespace
    {
        // Bytes from one row of `columns` values to the next in an MLA buffer (rows padded to 16 bytes).
        size_t row_stride(const MlaBuffer& buffer, uint32_t columns)
        {
            std::vector<uint32_t> row(buffer.get_shape().size(), 1);
            row.back() = columns;
            return buffer.get_buf_len(row);
        }
    } // namespace

    const ActionProgram::HostInput& ActionProgram::host_input(std::string_view name) const
    {
        const auto it = host_inputs_.find(name);
        if (it == host_inputs_.end()) { throw std::logic_error(fmt::format("No unit reads input:{}", name)); }
        return it->second;
    }

    void
    ActionProgram::upload_input(std::string_view name, std::span<const float> values, std::span<const uint8_t> rows)
    {
        const auto& input    = host_input(name);
        const size_t count   = count_elements(input.shape);
        const uint32_t width = input.shape.back();
        const size_t height  = count / width;
        if (values.size() != count || (!rows.empty() && rows.size() != height))
        {
            throw std::logic_error(fmt::format("Input {} takes {} values in {} rows, not {} in {}", name, count, height,
                                               values.size(), rows.size()));
        }
        auto* buffer       = input.buffer;
        const size_t pitch = row_stride(*buffer, width);
        auto* out          = static_cast<std::byte*>(buffer->get_virtual_addr());
        const bool f32     = input.dtype == "float32";
        if (!f32) { staging_.resize(std::max<size_t>(staging_.size(), width)); }
        size_t first = height, last = 0;
        for (size_t row = 0; row < height; ++row)
        {
            if (!rows.empty() && !rows[row]) { continue; }
            first           = std::min(first, row);
            last            = row + 1;
            const auto from = values.subspan(row * width, width);
            if (f32) { std::memcpy(out + row * pitch, from.data(), width * sizeof(float)); }
            else
            {
                const auto encoded = std::span(staging_).first(width);
                encode_bf16(from, encoded, name);
                std::memcpy(out + row * pitch, encoded.data(), width * sizeof(Eigen::bfloat16));
            }
        }
        if (first < last) { buffer->flush_cache(first * pitch, (last - first) * pitch); }
    }


    void ActionProgram::upload_input(std::string_view name,
                                     std::span<const Eigen::bfloat16> values,
                                     std::span<const uint8_t> rows)
    {
        const auto& input    = host_input(name);
        const size_t count   = count_elements(input.shape);
        const uint32_t width = input.shape.back();
        const size_t height  = count / width;
        const bool f32       = input.dtype == "float32";
        if (values.size() != count || (!rows.empty() && rows.size() != height) || (!f32 && input.dtype != "bfloat16"))
        {
            throw std::logic_error(fmt::format("Input {} ({}) takes {} values in {} rows, not {} BF16 values in {}",
                                               name, input.dtype, count, height, values.size(), rows.size()));
        }
        auto* buffer       = input.buffer;
        const size_t pitch = row_stride(*buffer, width);
        auto* out          = static_cast<std::byte*>(buffer->get_virtual_addr());
        size_t first = height, last = 0;
        for (size_t row = 0; row < height; ++row)
        {
            if (!rows.empty() && !rows[row]) { continue; }
            first           = std::min(first, row);
            last            = row + 1;
            const auto from = values.subspan(row * width, width);
            if (!f32) { std::memcpy(out + row * pitch, from.data(), width * sizeof(Eigen::bfloat16)); }
            else
            {
                for (size_t i = 0; i < width; ++i)
                {
                    const auto value = static_cast<float>(from[i]);
                    std::memcpy(out + row * pitch + i * sizeof(float), &value, sizeof(float));
                }
            }
        }
        if (first < last) { buffer->flush_cache(first * pitch, (last - first) * pitch); }
    }


    void
    ActionProgram::upload_input_rows(std::string_view name, size_t first_row, std::span<const Eigen::bfloat16> values)
    {
        const auto& input    = host_input(name);
        const uint32_t width = input.shape.back();
        const size_t rows    = values.size() / width;
        if (input.dtype != "bfloat16" || values.size() % width != 0
            || first_row + rows > count_elements(input.shape) / width)
        {
            throw std::logic_error(
                fmt::format("Input {}: {} BF16 values from row {} do not fit", name, values.size(), first_row));
        }
        auto* buffer       = input.buffer;
        const size_t pitch = row_stride(*buffer, width);
        auto* out          = static_cast<std::byte*>(buffer->get_virtual_addr()) + first_row * pitch;
        write_mask_rows(values, width, { out, rows * pitch }, pitch);
        buffer->flush_cache(first_row * pitch, rows * pitch);
    }

} // namespace simaai::llima::action
