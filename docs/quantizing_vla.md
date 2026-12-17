# Quantizing a VLA for LLiMa

LLiMa compiles a vision-language-action (VLA) policy with the same precisions as
its LLMs and VLMs. This page shows how to choose a precision for each graph and
how to bring a checkpoint that is already quantized.

## Precisions

Every graph has one precision. Activations are BF16 in all three; layers with
INT8 or INT4 weights quantize their BF16 input per token inside the layer.

| Precision | Weights | Notes |
| --- | --- | --- |
| `BF16` | BF16 | Reference quality. Every graph is BF16 when no layer configuration is given. |
| `A_BF16_W_INT8` | INT8, one scale per output channel | Recommended for VLA graphs. |
| `A_BF16_W_INT4` | INT4, one scale per output channel and group of 256 input channels | Half the weight traffic of INT8; held to the same bar as INT8. Recommended for GR00T's DiT blocks. |

LLiMa quantizes weights by rounding to the nearest code. It runs no calibration.

A build is checked against the floating-point model on the fixtures written with
`--data`; the bar for each kind of build is described under
[Supported policies](vla.md#supported-policies).

INT4 weights pay where a head's weights are large enough to be the bottleneck, as
GR00T's DiT blocks are (see the example below). On π0.5's action expert they measured
282 ms per request at 0.9962 / 0.0296, inside the bar by a hair, so INT8 stays the
supported choice there. On SmolVLA's small action expert, INT4 falls outside the bar
and is not faster.

## Choosing precisions with a configuration file

Pass a configuration file with `-c`. LLiMa calls
`get_layer_configuration(model_properties, layer)` once per graph:

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "CACHE":
        return {"precision": "BF16"}
    if layer["part"] == "ACTION_EXPERT":
        # layer["index"] is the first expert layer inside the graph.
        return {"precision": "A_BF16_W_INT8"}
    return {"precision": "A_BF16_W_INT8"}
```

For GR00T, INT4 weights on the DiT blocks, INT8 on the vision tower, the backbone layers,
the context graph and the K/V producers, and BF16 on the state encoder, action encoder and
action decoder:

``` python
INT8 = {"PRE", "POST", "VISION", "CONTEXT_LAYER", "KV_PRODUCER"}


def get_layer_configuration(model_properties, layer):
    if layer["part"] == "DIT_BLOCK":
        return {"precision": "A_BF16_W_INT4"}
    return {"precision": "A_BF16_W_INT8" if layer["part"] in INT8 else "BF16"}
```

On a Modalix DevKit, for one SO-101 checkpoint, INT4 DiT blocks held the bar and made the
action phase about 18% faster than INT8 DiT blocks (groups of 256 input channels).

- INT8 on the DiT blocks is one string away: return `A_BF16_W_INT8` for `DIT_BLOCK`.
- Groups of 512 input channels cannot be chosen in the layer configuration; they come from
  a compressed-tensors checkpoint whose codes were exported with them (see below).

For a VLA, `model_properties` holds:

- `"model_type"`: for example `"vla-pi05"`.
- `"num_hidden_layers"`: the backbone layers the prefix runs.
- `"layer_types"`: the attention type of each of those layers.
- `"part_layers"`: for each action-head part, the `[first, end)` layers of each graph,
  for example `{"ACTION_EXPERT": [[0, 18]]}`.

The `layer["part"]` values are:

- the backbone's `"VISION"`, `"PRE"`, `"CACHE"`, `"POST"` and, for Gated DeltaNet layers,
  `"LINEAR"` (prefix graphs, `is_group` is `True`);
- the action-head parts `"ACTION_EXPERT"`, `"CONTEXT_LAYER"`, `"KV_PRODUCER"`, `"STATE_ENCODER"`,
  `"MEMORY_ENCODER"`, `"SOURCE_PRIOR"`, `"ACTION_ENCODER"`, `"DIT_BLOCK"` and `"ACTION_DECODER"`.

A head part's `index` is the first layer or block inside the graph, so a configuration
keeps working when the number of layers per graph changes.

A layer can keep single weight projections at a higher precision than the rest of its graph
with `node_precision`, a role name to precision (only `"BF16"`). For example, INT8 weights in
the action expert except its MLP down projections:

``` python
def get_layer_configuration(model_properties, layer):
    if layer["part"] == "ACTION_EXPERT":
        return {"precision": "A_BF16_W_INT8", "node_precision": {"down_proj": "BF16"}}
    return {"precision": "A_BF16_W_INT8"}
```

A role the graph does not have stops the compile with the roles it has. A resumed compile must
use the same `node_precision`; see the
[configuration file reference](compilation_genai.md#configuration-file).

## Pre-quantized checkpoints

LLiMa also compiles a checkpoint whose linear layers were quantized by another
tool, as long as the checkpoint uses compressed-tensors:

- the `quantization_config` in the checkpoint's `config.json` has `quant_method` set to
  `compressed-tensors` and `format` set to `pack-quantized`;
- weights are symmetric 4-bit or 8-bit codes packed into INT32 (`weight_packed`,
  `weight_scale`, `weight_shape`, no `weight_zero_point`);
- scales are per output channel, or per group of 128 or 256 input channels;
- tensor names are the policy's own, the same names as in its float checkpoint.

Each graph takes the precision its stored weights have. A configuration file that
asks for a different precision for a graph is an error. The linear layers compiled
into one graph must be stored alike: all INT8, all INT4, or all floating point.

Pre-quantized action checkpoints are not yet validated on the DevKit.
LLiMa refuses what it cannot read correctly: packing that pads columns, a group size
that does not divide the input channels, and quantized linear layers that no compiled
graph uses (quantize only the layers listed below).

The linear layers LLiMa compiles into graphs are listed by
`ActionModel.compiled_linears()`. The other linear layers are not compiled: for
example, the time MLP and the adaptive-norm projections of π0.5 are folded into
per-step tables at compile time, in FP32, and dequantized first if they are stored
quantized.

SmolVLA's action embedding (`action_in_proj`) and the action half of its time MLP's
input layer (`action_time_mlp_in`) are refolded at compile time into one linear layer
of the expert's first graph and a per-step table. LLiMa computes that layer in FP32
from the dequantized checkpoint weights and quantizes it with the graph's precision,
so stored codes of these two layers are not kept.

``` python
from sima_lmm.model.action.action_model import ActionModel

model = ActionModel.from_checkpoint("pi05_checkpoint", "out/sima_files")
targets = model.compiled_linears()
```

### Making a compressed-tensors checkpoint with llm-compressor

GPTQ, AWQ and AutoRound run in [llm-compressor](https://github.com/vllm-project/llm-compressor)
on the policy's PyTorch module. Quantize only the listed linear layers, symmetrically,
and save with `save_compressed=True`. A minimal weight-only recipe:

``` python
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(
    targets=targets,            # from ActionModel.compiled_linears()
    scheme="W4A16",            # symmetric INT4, groups of 128
)
```

Copy the policy's `config.json`, processor files and statistics next to the saved
weights, and add the `quantization_config` that llm-compressor writes.

### Quantization-aware training

To train a policy for these precisions, use
[sima-neat/qat](https://github.com/sima-neat/qat). It simulates LLiMa's
`A_BF16_W_INT8` and `A_BF16_W_INT4` during fine-tuning and saves a compressed-tensors
checkpoint that `llima-compile` takes unchanged.
