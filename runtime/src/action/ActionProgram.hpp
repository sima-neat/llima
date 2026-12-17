#pragma once

// Compiled head units (devkit/units.json) bound to device buffers, queued per phase.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Core>

#include "FileProvider.hpp"
#include "MlaModel.hpp"
#include "action/ActionConfig.hpp"
#include "action/ActionHost.hpp"

namespace simaai::llima::action
{

    // Binds validated units (see BindKind in ActionConfig.hpp) and queues them per phase.
    class ActionProgram
    {
    public:

        using BackboneLookup = std::function<MlaBuffer*(const std::string&)>;

        // `host_inputs`: the input:<name> ports the policy's host components fill.
        ActionProgram(const ActionConfig& config,
                      const std::vector<Unit>& units,
                      FileProvider& files,
                      const BackboneLookup& backbone,
                      std::span<const std::string_view> host_inputs = {});
        ~ActionProgram();
        ActionProgram(const ActionProgram&)            = delete;
        ActionProgram& operator=(const ActionProgram&) = delete;

        // Request units that write the prefix input run before the prefix; the others after it. A unit
        // writing an embeds segment runs only when the segment has valid rows.
        void queue_request(bool before_prefix, const PrefixLayout& prefix);
        void queue_step(uint32_t step, const PrefixLayout& prefix);
        // Whether a unit binds a row counted from the end of the valid rows, or the next RoPE position.
        [[nodiscard]] bool binds_prefix_end() const { return binds_prefix_end_; }
        [[nodiscard]] bool binds_next_position() const { return binds_next_position_; }

        // Host-fed inputs. Uploads are skipped when the bytes did not change since the last upload.
        [[nodiscard]] bool has_state_input() const { return state_ != nullptr; }
        void upload_state(std::span<const float> normalized_state);
        void upload_masks(const PrefixLayout& layout);
        // The host writes x before every step and reads the velocity after it.
        void upload_actions(std::span<const float> x);
        void download_velocity(std::span<float> velocity);
        // A unit output buffer (buffer:<name>) the host reads, in float; its value count (0: no such output).
        [[nodiscard]] size_t get_output_size(const std::string& name) const;
        void download_output(const std::string& name, std::span<float> values);
        void forget_uploads();

        // An input:<name> port's logical shape and dtype, or nothing when no unit reads it.
        [[nodiscard]] std::optional<std::vector<uint32_t>> get_input_shape(std::string_view name) const;
        [[nodiscard]] std::string get_input_dtype(std::string_view name) const;
        // Writes an input:<name> from float values (row-major in its logical shape; converted to its dtype);
        // with `rows` (one flag per row of its last dimension), only the flagged rows.
        void upload_input(std::string_view name, std::span<const float> values, std::span<const uint8_t> rows = {});
        // The same from BF16 values: copied to a BF16 input, widened for a float32 one.
        void upload_input(std::string_view name,
                          std::span<const Eigen::bfloat16> values,
                          std::span<const uint8_t> rows = {});
        // Writes rows [first_row, first_row + values / columns) of a BF16 input:<name>.
        void upload_input_rows(std::string_view name, size_t first_row, std::span<const Eigen::bfloat16> values);

        [[nodiscard]] size_t get_unit_count() const { return units_.size(); }

    private:

        struct Binding;
        struct BoundUnit;
        struct HostInput
        {
            MlaBuffer* buffer = nullptr;
            std::vector<uint32_t> shape;
            std::string dtype;
        };
        struct Mask
        {
            MaskKind kind;
            MlaBuffer* buffer;
            uint32_t rows;
            uint32_t columns;
        };

        const HostInput& host_input(std::string_view name) const;
        MlaBuffer& define_buffer(std::map<std::string, std::unique_ptr<MlaBuffer>>& owner,
                                 const std::string& name,
                                 const std::vector<uint32_t>& dram_shape,
                                 const std::string& dtype);
        Binding bind_port(const Unit& unit, const UnitPort& port, bool output, FileProvider& files);
        void queue(BoundUnit& unit, uint32_t step, const PrefixLayout& prefix);

        const ActionConfig& config_;
        BackboneLookup backbone_;
        std::map<std::string, std::unique_ptr<MlaBuffer>> buffers_;
        std::map<std::string, std::unique_ptr<MlaBuffer>> tables_;
        MlaBuffer* state_ = nullptr;
        std::vector<Eigen::bfloat16> uploaded_state_;
        MlaBuffer* actions_       = nullptr;
        MlaBuffer* velocity_      = nullptr;
        bool binds_prefix_end_    = false;
        bool binds_next_position_ = false;
        std::vector<Mask> masks_;
        std::map<std::string, HostInput, std::less<>> host_inputs_;
        std::vector<Eigen::bfloat16> staging_;
        // Programs borrow the buffers above and are declared last so they are destroyed first.
        std::vector<std::unique_ptr<BoundUnit>> units_;
    };

} // namespace simaai::llima::action
