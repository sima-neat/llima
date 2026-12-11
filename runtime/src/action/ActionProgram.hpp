#pragma once

// Compiled head units (devkit/units.json) bound to device buffers, queued per phase.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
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

        ActionProgram(const ActionConfig& config,
                      const std::vector<Unit>& units,
                      FileProvider& files,
                      const BackboneLookup& backbone);
        ~ActionProgram();
        ActionProgram(const ActionProgram&)            = delete;
        ActionProgram& operator=(const ActionProgram&) = delete;

        // Request units that write the prefix input run before the prefix; the others after it.
        void queue_request(bool before_prefix, uint32_t prefix_valid);
        void queue_step(uint32_t step, uint32_t prefix_valid);

        // Host-fed inputs. Uploads are skipped when the bytes did not change since the last upload.
        [[nodiscard]] bool has_state_input() const { return state_ != nullptr; }
        void upload_state(std::span<const float> normalized_state);
        void upload_masks(const PrefixLayout& layout);
        // The host writes x before every step and reads the velocity after it.
        void upload_actions(std::span<const float> x);
        void download_velocity(std::span<float> velocity);
        void forget_uploads();

        [[nodiscard]] size_t get_unit_count() const { return units_.size(); }

    private:

        struct Binding;
        struct BoundUnit;
        struct Mask
        {
            MaskKind kind;
            MlaBuffer* buffer;
            uint32_t rows;
            uint32_t columns;
        };

        MlaBuffer& define_buffer(std::map<std::string, std::unique_ptr<MlaBuffer>>& owner,
                                 const std::string& name,
                                 const std::vector<uint32_t>& dram_shape,
                                 const std::string& dtype);
        Binding bind_port(const Unit& unit, const UnitPort& port, bool output, FileProvider& files);
        void queue(BoundUnit& unit, uint32_t step, uint32_t prefix_valid);

        const ActionConfig& config_;
        BackboneLookup backbone_;
        std::map<std::string, std::unique_ptr<MlaBuffer>> buffers_;
        std::map<std::string, std::unique_ptr<MlaBuffer>> tables_;
        MlaBuffer* state_ = nullptr;
        std::vector<Eigen::bfloat16> uploaded_state_;
        MlaBuffer* actions_  = nullptr;
        MlaBuffer* velocity_ = nullptr;
        std::vector<Mask> masks_;
        std::vector<Eigen::bfloat16> staging_;
        // Programs borrow the buffers above and are declared last so they are destroyed first.
        std::vector<std::unique_ptr<BoundUnit>> units_;
    };

} // namespace simaai::llima::action
