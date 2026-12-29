"""Per-expert views of fused MoE expert tensors.

Some MoE checkpoints store all routed experts of a layer in a few 3-D tensors instead of one tensor per
expert and projection. llima's expert template and the expert record generator use the per-expert names
``<layer>.mlp.experts.<e>.{gate_proj,up_proj,down_proj}.{weight,bias}``; this module maps those names
onto the fused tensors and slices a single expert, so a request reads only that expert's rows from the
safetensors shard.

Two fused layouts:

- Chunked (Qwen3.5-MoE ``<layer>.mlp.experts.*``, Gemma 4 ``<layer>.experts.*``): ``gate_up_proj`` with
  shape (num_experts, 2 * intermediate, hidden), whose first ``intermediate`` rows are ``gate_proj`` and
  the rest ``up_proj``; ``down_proj`` with shape (num_experts, hidden, intermediate). No biases.
- Interleaved (gpt-oss ``<layer>.mlp.experts.*``): ``gate_up_proj`` with shape
  (num_experts, hidden, 2 * intermediate), whose even columns are ``gate_proj`` and odd columns
  ``up_proj``; ``down_proj`` with shape (num_experts, intermediate, hidden); biases ``gate_up_proj_bias``
  (num_experts, 2 * intermediate), interleaved the same way, and ``down_proj_bias`` (num_experts, hidden).

Gemma 4's router multiplies each selected expert's weight by ``<layer>.router.per_expert_scale``
after the top-k renormalization. The expert output is linear in ``down_proj``, so the scale is
folded into ``down_proj`` here and the router needs only the top-k softmax.
"""

import re
from collections.abc import Callable

import numpy as np

_EXPERT_NAME = re.compile(
    r"(?P<layer>.*)\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|bias)"
)
_FUSED_SOURCE = {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "down_proj": "down_proj"}
# Fused tensor prefixes after the layer name: Qwen3.5-MoE and gpt-oss, then Gemma 4.
_FUSED_PREFIXES = ("mlp.experts", "experts")


def fused_expert_source(
    name: str, exists: Callable[[str], bool] = lambda _: True
) -> tuple[str, int, str] | None:
    """Return (fused tensor name, expert index, projection) for a per-expert name, else None.

    Args:
        name: Per-expert parameter name, e.g. ``...mlp.experts.3.up_proj.weight``; a ``.bias`` name maps
            onto the fused bias tensor (``..._bias``).
        exists: Whether a fused tensor name is in the checkpoint. The first existing candidate
            (``<layer>.mlp.experts``, then ``<layer>.experts``) is returned; by default the first.
    """
    match = _EXPERT_NAME.fullmatch(name)
    if match is None:
        return None
    proj = match["proj"]
    suffix = "_bias" if match["kind"] == "bias" else ""
    for prefix in _FUSED_PREFIXES:
        fused_name = f"{match['layer']}.{prefix}.{_FUSED_SOURCE[proj]}{suffix}"
        if exists(fused_name):
            return fused_name, int(match["expert"]), proj
    return None


def per_expert_scale_name(fused_name: str) -> str | None:
    """Gemma 4 router per-expert scale of a fused ``<layer>.experts.*`` tensor, else None."""
    layer, sep, _ = fused_name.rpartition(".experts.")
    if not sep or layer.endswith(".mlp"):
        return None
    return f"{layer}.router.per_expert_scale"


def load_fused_expert_param(
    name: str,
    load_expert_slice: Callable[[str, int], np.ndarray],
    exists: Callable[[str], bool] = lambda _: True,
    load_param: Callable[[str], np.ndarray] | None = None,
    interleaved: bool = False,
) -> np.ndarray:
    """Load one expert's projection weight (out, in) or bias (out,) from its fused tensor.

    Args:
        name: Per-expert parameter name, e.g. ``...mlp.experts.3.up_proj.weight``.
        load_expert_slice: Returns ``fused[expert]`` for a fused tensor name and expert index.
        exists: Whether a tensor name is in the checkpoint (see fused_expert_source); also
            decides whether a Gemma 4 per-expert scale is folded into down_proj.
        load_param: Loads a whole tensor by name; needed to fold the per-expert scale.
        interleaved: The checkpoint uses the interleaved (gpt-oss) layout instead of the chunked one.

    Returns:
        The projection weight in the nn.Linear (out_features, in_features) layout, or its bias.
    """
    source = fused_expert_source(name, exists)
    assert source is not None, name
    fused_name, expert, proj = source
    value = load_expert_slice(fused_name, expert)
    is_bias = name.endswith(".bias")
    if interleaved and not is_bias:
        # Stored (in, out) per expert: transpose to (out, in).
        value = value.T
    if proj == "down_proj":
        scale_name = per_expert_scale_name(fused_name)
        if not is_bias and scale_name is not None and exists(scale_name):
            assert load_param is not None, f"{name}: folding {scale_name} needs load_param"
            scale = np.asarray(load_param(scale_name), np.float32)
            value = np.asarray(value, np.float32) * scale[expert]
        return np.ascontiguousarray(value)
    assert value.shape[0] % 2 == 0, (name, value.shape)
    if interleaved:
        rows = slice(0, None, 2) if proj == "gate_proj" else slice(1, None, 2)
    else:
        intermediate = value.shape[0] // 2
        rows = slice(0, intermediate) if proj == "gate_proj" else slice(intermediate, None)
    return np.ascontiguousarray(value[rows])
