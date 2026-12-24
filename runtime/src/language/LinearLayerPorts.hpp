#pragma once
// The ports of a linear-attention layer program, in the order the language model binds them, and the ports a
// prefix-only program may be compiled without.
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "mla/ElfPortOrder.hpp"

namespace simaai::llima
{

    enum class LinearInput : uint8_t
    {
        Rows,       // The layer's input rows.
        InputScale, // The first layer's input scale, when the embeddings are quantized.
        ConvState,  // The convolution's state: the previous rows' tail.
        ValidMask,  // Which of the rows are valid, when the program takes more than one row.
        DeltaState, // The recurrent state.
    };

    // The outputs are [rows, conv state, delta state] (and, for a DFlash verify program, its resolver outputs).
    inline constexpr uint8_t LinearConvStateOutput  = 1;
    inline constexpr uint8_t LinearDeltaStateOutput = 2;

    // The buffers a prefix-only program reads as its state: each prefix is a whole sequence, so they are zero;
    // the action model clears them once at load and nothing writes them.
    inline constexpr std::string_view LinearPrefixZeroConv  = "linear_prefix_zero_conv";
    inline constexpr std::string_view LinearPrefixZeroState = "linear_prefix_zero_state";

    // The inputs in binding order: [rows, (input scale), conv state, (valid mask), delta state].
    inline std::vector<LinearInput> linear_layer_inputs(bool input_scale, bool valid_mask)
    {
        std::vector<LinearInput> inputs { LinearInput::Rows };
        if (input_scale) { inputs.push_back(LinearInput::InputScale); }
        inputs.push_back(LinearInput::ConvState);
        if (valid_mask) { inputs.push_back(LinearInput::ValidMask); }
        inputs.push_back(LinearInput::DeltaState);
        return inputs;
    }

    // The zero buffer a prefix-only program binds at a state input; empty for the other inputs.
    inline std::string_view linear_prefix_zero_buffer(LinearInput input)
    {
        switch (input)
        {
            case LinearInput::ConvState: return LinearPrefixZeroConv;
            case LinearInput::DeltaState: return LinearPrefixZeroState;
            default: return {};
        }
    }

    // A prefix-only program may be compiled without its state ports: both state inputs and both state outputs,
    // the other ports keeping their order.
    inline OptionalPorts linear_prefix_state_ports(std::span<const LinearInput> inputs)
    {
        OptionalPorts ports { {}, { LinearConvStateOutput, LinearDeltaStateOutput } };
        for (size_t port = 0; port < inputs.size(); ++port)
        {
            if (!linear_prefix_zero_buffer(inputs[port]).empty()) { ports.ifms.push_back(static_cast<uint8_t>(port)); }
        }
        return ports;
    }

} // namespace simaai::llima
