"""The prior graph of a template-mixture flow source.

One request-phase graph reads one row of the prefix's hidden state (a readout row counted
back from the end of the valid prefix tokens) and the state, and gives the logits over the
K templates and K pairs of raw coefficients. The host then forms the flow's start from them
and the request's draws (conditioning.flow_start).

    hidden row -> [final RMSNorm] -> LayerNorm ─┐
    state[:state_dim] -> (Linear, SiLU)* ───────┴─ concat -> (Linear, SiLU)* -> logits, coefficients
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.action.checkpoint import float_param
from sima_lmm.model.action.conditioning import LENGTH_YAW_COEFFICIENTS, SOURCE_COEFFICIENTS, SOURCE_LOGITS
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.action.vla_config import SOURCE_PRIOR_LAYER, Bind
from sima_lmm.model.base import LayerConfiguration, TensorTessellateParameters
from sima_lmm.model.model_graph import ModelGraph


@dataclass(frozen=True)
class SourcePriorSpec:
    """What a family tells the compiler about its prior graph (canonical module names).

    Attributes:
        readout: The hidden row read is this many rows before the end of the valid prefix.
        norm: LayerNorm on the hidden row (affine when the checkpoint holds its weight).
        state_dim: Leading state lanes the prior reads.
        state_linears: Linear + SiLU each, on the state.
        trunk: Linear + SiLU each, on [normed hidden row ; state features].
        logits: Linear giving the K template logits.
        coefficients: Linear giving the K x 2 raw coefficients (template-major).
        norm_epsilon: The LayerNorm's epsilon.
        final_norm: The backbone's final RMSNorm, applied before ``norm`` when the prior reads
            the normed hidden state; None when it reads the state before the final norm.
        trunk_constant: (first column, values) of trunk[0] input columns the prior always feeds
            the same values (a branch with constant input): the columns are dropped from the
            weight and their product with the values folded into the bias, in FP64.
    """
    readout: int
    norm: str
    state_dim: int
    state_linears: tuple[str, ...]
    trunk: tuple[str, ...]
    logits: str
    coefficients: str
    norm_epsilon: float = 1e-5
    final_norm: str | None = None
    trunk_constant: tuple[int, np.ndarray] | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.readout <= 0 or self.state_dim <= 0 or not self.trunk:
            raise ValueError("A source prior needs readout > 0, state_dim > 0 and a trunk")

    def linears(self) -> list[str]:
        return [*self.state_linears, *self.trunk, self.logits, self.coefficients]


@dataclass
class SourcePriorModel(ActionHeadPart):
    """hidden [1, 1, 1, width] (readout row), state [1, 1, 1, lanes] -> logits [1, 1, 1, K],
    coefficients [1, 1, 1, 2K].

    Attributes:
        spec: The family's SourcePriorSpec.
        width: Backbone hidden width.
        lanes: Padded state width the model takes.
        components: Number of templates K.
    """
    spec: SourcePriorSpec = field(kw_only=True)
    width: int = field(kw_only=True)
    lanes: int = field(kw_only=True)
    components: int = field(kw_only=True)

    PART: ClassVar[str] = SOURCE_PRIOR_LAYER
    PHASE: ClassVar[str] = "request"

    def __post_init__(self):
        if self.spec.state_dim > self.lanes:
            raise ValueError(f"The prior reads {self.spec.state_dim} state lanes; the model has {self.lanes}")

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, 0)

    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        return {"hidden": ((1, 1, 1, self.width), Bind.PREFIX_HIDDEN), "state": ((1, 1, 1, self.lanes), Bind.STATE)}

    def outputs(self) -> dict[str, str]:
        return {"logits": Bind.buffer(SOURCE_LOGITS), "coefficients": Bind.buffer(SOURCE_COEFFICIENTS)}

    def begins(self) -> dict[str, int | str]:
        return {"hidden": Bind.before_prefix_valid(self.spec.readout)}

    def output_shapes(self) -> list[tuple[int, ...]]:
        return [(1, 1, 1, self.components), (1, 1, 1, self.components * LENGTH_YAW_COEFFICIENTS)]

    def linears(self) -> list[str]:
        return self.spec.linears()

    def _first_trunk(self, graph: ModelGraph, data, name: str):
        """trunk[0], with the constant columns folded into the bias."""
        if self.spec.trunk_constant is None:
            return graph.linear(name, data)
        first, values = self.spec.trunk_constant
        values = np.asarray(values, np.float64).reshape(-1)
        weight = np.asarray(float_param(self.hf_model, f"{name}.weight"), np.float64)
        end = first + values.size
        if not 0 <= first < end <= weight.shape[1]:
            raise ValueError(f"{name}: constant columns {first}..{end} outside its {weight.shape[1]} inputs")
        bias = (np.asarray(float_param(self.hf_model, f"{name}.bias"), np.float64)
                if self.hf_model.param_exists(f"{name}.bias") else np.zeros(weight.shape[0]))
        derived = {
            f"{name}.weight": np.concatenate([weight[:, :first], weight[:, end:]], axis=1).astype(np.float32),
            f"{name}.bias": (bias + weight[:, first:end] @ values).astype(np.float32),
        }
        return graph.linear(name, data, get_param_func=derived.__getitem__, check_param_func=derived.__contains__)

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        spec = self.spec
        graph = ModelGraph(self, {port: shape for port, (shape, _) in self.inputs().items()}, quantizable)
        hidden = graph.inputs["hidden"]
        if spec.final_norm is not None:
            hidden = graph.rms_norm(spec.final_norm, hidden)
        hidden = graph.layer_norm(spec.norm, hidden, epsilon=spec.norm_epsilon,
                                  affine=self.hf_model.param_exists(f"{spec.norm}.weight"))
        state = graph.inputs["state"]
        if spec.state_dim < self.lanes:
            state = graph.slice(state, start=0, stop=spec.state_dim, axis=3)
        for name in spec.state_linears:
            state = graph.activation(graph.linear(name, state), "silu")
        x = graph.concat([hidden, state], axis=3)
        for i, name in enumerate(spec.trunk):
            x = self._first_trunk(graph, x, name) if i == 0 else graph.linear(name, x)
            x = graph.activation(x, "silu")
        graph.finish([graph.linear(spec.logits, x), graph.linear(spec.coefficients, x)])
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.finished_graph(quantizable).save()

    def get_mla_input_tessellate_params(self) -> dict[int, TensorTessellateParameters]:
        return {}


def source_prior_reference(
    params, spec: SourcePriorSpec, hidden: np.ndarray, state: np.ndarray, rms_epsilon: float = 1e-6,
    rms_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The prior in FP64 NumPy from canonical tensors (``params(name)``): (logits [K], coefficients [2K]).
    Used by tests and float references; the trunk's constant columns are fed their values."""
    def linear(name, x, act=False):
        y = x @ np.asarray(params(f"{name}.weight"), np.float64).T
        try:
            y = y + np.asarray(params(f"{name}.bias"), np.float64)
        except KeyError:
            pass
        return y / (1 + np.exp(-y)) if act else y

    h = np.asarray(hidden, np.float64).reshape(-1)
    if spec.final_norm is not None:
        h = h / np.sqrt(np.mean(h * h) + rms_epsilon) * (np.asarray(params(f"{spec.final_norm}.weight")) + rms_offset)
    h = (h - h.mean()) / np.sqrt(h.var() + spec.norm_epsilon)
    try:
        h = h * np.asarray(params(f"{spec.norm}.weight"), np.float64) + np.asarray(params(f"{spec.norm}.bias"))
    except KeyError:
        pass
    s = np.asarray(state, np.float64).reshape(-1)[: spec.state_dim]
    for name in spec.state_linears:
        s = linear(name, s, act=True)
    parts: Sequence[np.ndarray] = [h, s]
    if spec.trunk_constant is not None:
        first, values = spec.trunk_constant
        if first != h.size:
            raise ValueError("The reference places the constant columns right after the hidden row")
        parts = [h, np.asarray(values, np.float64).reshape(-1), s]
    x = np.concatenate(parts)
    for name in spec.trunk:
        x = linear(name, x, act=True)
    return linear(spec.logits, x), linear(spec.coefficients, x)
