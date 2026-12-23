"""Per-expert views of fused MoE expert tensors (Qwen3.5-MoE, Gemma 4 MoE).

Qwen3.5-MoE and Gemma 4 MoE checkpoints store all routed experts of a layer in two 3-D tensors,
as in transformers' ``Qwen3_5MoeExperts`` and ``Gemma4TextExperts``:

- ``gate_up_proj`` with shape (num_experts, 2 * intermediate, hidden); expert ``e`` computes
  ``gate, up = linear(x, gate_up_proj[e]).chunk(2, dim=-1)``, so the first ``intermediate``
  rows are ``gate_proj`` and the rest ``up_proj``.
- ``down_proj`` with shape (num_experts, hidden, intermediate).

Qwen3.5 names them ``<layer>.mlp.experts.{gate_up_proj,down_proj}``, Gemma 4
``<layer>.experts.{gate_up_proj,down_proj}``.

llima's expert graphs and the expert record generator use the per-expert names
``<layer>.mlp.experts.<e>.{gate_proj,up_proj,down_proj}.weight`` (the OLMoE layout).
This module maps those names onto the fused tensors and slices a single expert, so a request
reads only that expert's rows from the safetensors shard.

Gemma 4's router multiplies each selected expert's weight by ``<layer>.router.per_expert_scale``
after the top-k renormalization. The expert output is linear in ``down_proj``, so the scale is
folded into ``down_proj`` here and the router needs only the top-k softmax.
"""

import re
from collections.abc import Callable

import numpy as np

_EXPERT_NAME = re.compile(
    r"(?P<layer>.*)\.mlp\.experts\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight"
)
_FUSED_SOURCE = {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj", "down_proj": "down_proj"}
# Fused tensor prefixes after the layer name: Qwen3.5-MoE, then Gemma 4.
_FUSED_PREFIXES = ("mlp.experts", "experts")


def fused_expert_source(
    name: str, exists: Callable[[str], bool] = lambda _: True
) -> tuple[str, int, str] | None:
    """Return (fused tensor name, expert index, projection) for a per-expert name, else None.

    Args:
        name: Per-expert parameter name, e.g. ``...mlp.experts.3.up_proj.weight``.
        exists: Whether a fused tensor name is in the checkpoint. The first existing candidate
            (Qwen3.5 layout, then Gemma 4) is returned; by default the Qwen3.5 name.
    """
    match = _EXPERT_NAME.fullmatch(name)
    if match is None:
        return None
    proj = match["proj"]
    for prefix in _FUSED_PREFIXES:
        fused_name = f"{match['layer']}.{prefix}.{_FUSED_SOURCE[proj]}"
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
) -> np.ndarray:
    """Load one expert's projection weight (out, in) from its fused tensor.

    Args:
        name: Per-expert parameter name, e.g. ``...mlp.experts.3.up_proj.weight``.
        load_expert_slice: Returns ``fused[expert]`` for a fused tensor name and expert index.
        exists: Whether a tensor name is in the checkpoint (see fused_expert_source); also
            decides whether a Gemma 4 per-expert scale is folded into down_proj.
        load_param: Loads a whole tensor by name; needed to fold the per-expert scale.

    Returns:
        The projection weight in the nn.Linear (out_features, in_features) layout.
    """
    source = fused_expert_source(name, exists)
    assert source is not None, name
    fused_name, expert, proj = source
    weight = load_expert_slice(fused_name, expert)
    if proj == "down_proj":
        scale_name = per_expert_scale_name(fused_name)
        if scale_name is not None and exists(scale_name):
            assert load_param is not None, f"{name}: folding {scale_name} needs load_param"
            scale = np.asarray(load_param(scale_name), np.float32)
            weight = np.asarray(weight, np.float32) * scale[expert]
        return weight
    assert weight.shape[0] % 2 == 0, (name, weight.shape)
    intermediate = weight.shape[0] // 2
    rows = slice(0, intermediate) if proj == "gate_proj" else slice(intermediate, None)
    return np.ascontiguousarray(weight[rows])
