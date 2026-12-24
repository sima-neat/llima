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
            TableRow,    // begin[0] = step * rows_per_step
            PrefixOffset // begin[offset_dim] += prefix_valid
        };
        Kind kind         = Kind::Fixed;
        MlaBuffer* buffer = nullptr;
        std::vector<uint32_t> begin;
        std::optional<std::vector<uint32_t>> shape;
        size_t offset_dim      = 0;
        uint32_t rows_per_step = 0;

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
        std::vector<Binding> inputs;
        std::vector<Binding> outputs;
        std::unique_ptr<MlaModelWithBuffer> program;
    };


    ActionProgram::ActionProgram(const ActionConfig& config,
                                 const std::vector<Unit>& units,
                                 FileProvider& files,
                                 const BackboneLookup& backbone) : config_(config), backbone_(backbone)
    {
        validate_units(config, units, [&](const std::string& name) -> std::optional<std::vector<size_t>> {
            const auto* buffer = backbone_(name);
            if (!buffer) { return std::nullopt; }
            return buffer->get_shape();
        });
        for (const auto& unit : units)
        {
            auto bound           = std::make_unique<BoundUnit>();
            bound->name          = unit.name;
            bound->phase         = unit.phase;
            bound->writes_prefix = unit.writes_prefix;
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
                    binding.kind       = Binding::Kind::PrefixOffset;
                    binding.offset_dim = *offsets.prefix_valid_dim;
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
            case BindKind::Mask:
                binding.buffer = &define_buffer(buffers_, "mask_" + port.target, port.dram_shape, port.dtype);
                if (std::none_of(masks_.begin(), masks_.end(),
                                 [&](const Mask& m) { return m.buffer == binding.buffer; }))
                {
                    const auto kind     = find_mask_kind(port.target).value();
                    const uint32_t rows = has_action_rows(kind) ?
                                              config_.horizon :
                                              static_cast<uint32_t>(port.shape[port.shape.size() - 2]);
                    masks_.push_back({ kind, binding.buffer, rows, static_cast<uint32_t>(port.shape.back()) });
                }
                break;
        }
        return binding;
    }


    void ActionProgram::queue(BoundUnit& unit, uint32_t step, uint32_t prefix_valid)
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
                        at[binding.offset_dim] += prefix_valid;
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

    void ActionProgram::queue_request(bool before_prefix, uint32_t prefix_valid)
    {
        for (auto& unit : units_)
        {
            if (unit->phase == UnitPhase::Request && unit->writes_prefix == before_prefix)
            {
                queue(*unit, 0, prefix_valid);
            }
        }
    }

    void ActionProgram::queue_step(uint32_t step, uint32_t prefix_valid)
    {
        for (auto& unit : units_)
        {
            if (unit->phase == UnitPhase::Step) { queue(*unit, step, prefix_valid); }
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
            const auto values =
                make_head_mask(layout, mask.kind, config_.suffix_attention, config_.horizon, mask.rows, mask.columns);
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

    void ActionProgram::forget_uploads()
    {
        uploaded_state_.clear();
    }

} // namespace simaai::llima::action
