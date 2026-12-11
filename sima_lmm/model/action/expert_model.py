"""Graph of an action expert: language-model layers attending to the prefix K/V.

One graph runs expert layers [first, end) for one Euler step over the horizon's action
tokens. The first graph embeds the noisy actions; the last applies the final norm and
``action_out_proj``, giving the velocity.

* Conditioning ``adarms``: the actions are embedded by ``action_in_proj``; every norm is
  an adaptive RMSNorm whose [1 + scale, shift, gate] come from the ``adarms`` step table.
* Conditioning ``concat_mlp`` or ``none``: norms are the checkpoint's RMSNorms. With
  ``concat_mlp`` the actions are embedded by ``action_in_proj`` folded into the time MLP's
  input layer (conditioning.concat_mlp_fold), plus row k of the ``time_bias`` table, then
  silu and ``action_time_mlp_out``.

A joint layer attends to [prefix K/V of its backbone layer ; its own K/V]; the prefix K/V
inputs use the backbone's strided cache layout so the engine binds the backbone's cache
buffers directly. A cross layer attends only to the prefix K/V projected by its own
k/v projections (kv_producer.KvProducerModel, once per request), with query positions
from zero. A suffix layer is a Gated DeltaNet layer over the suffix rows alone, from a
zero state; it runs over the suffix padded at its end to a row count the mixer takes
(causal, so the valid rows do not see the padding).

With ``suffix_state_lanes`` the suffix is [state_proj(state) ; action rows]: the first
graph places the state row first, the last drops it before ``action_out_proj``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from afe.apis.defines import TensorDRAMLayout

from sima_lmm.model.base import LayerConfiguration, TensorTessellateParameters
from sima_lmm.model.language_linear_model import GatedDeltaNetBuilder
from sima_lmm.model.language_part_base import LanguagePartBaseModel
from sima_lmm.model.model_graph import ModelGraph, Node
from sima_lmm.model.action.checkpoint import float_param
from sima_lmm.model.action.conditioning import Conditioning, concat_mlp_fold
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.action.kv_producer import KvProducerModel, KvProjection
from sima_lmm.model.action.prefix_layout import ExpertAttention
from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.action.vla_config import ACTION_EXPERT_LAYER, ExpertHeadConfig, Bind, VlaConfig

# Inputs that more than one layer of a graph reads.
SHARED_INPUTS = ("adarms", "freq_real", "freq_imag", "attn_mask", "freq_cross_real", "freq_cross_imag",
                 "attn_mask_cross")
# Canonical tensor names of the expert (see the families' weight renames).
EXPERT_LAYER = "action_expert.layers.{}"
EXPERT_NORM = "action_expert.norm"
ACTION_IN = "action_in_proj"
ACTION_OUT = "action_out_proj"
TIME_MLP_IN = "action_time_mlp_in"
TIME_MLP_OUT = "action_time_mlp_out"
STATE_PROJ = "state_proj"
LINEAR_ATTENTION = "linear_attention"
LINEAR_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")


def gated_delta_rows(rows: int) -> int:
    """The smallest row count a Gated DeltaNet group graph takes (1, 4, 8, 16, k x 32) >= rows."""
    for allowed in (1, 4, 8, 16):
        if rows <= allowed:
            return allowed
    return -(-rows // 32) * 32
# Step table of a concat_mlp head, read by its first graph.
TIME_BIAS = "time_bias"


def adarms_rows(first: int, end: int, num_layers: int) -> tuple[int, int]:
    """Rows [begin, end) of the ``adarms`` step table a graph over layers [first, end) reads:
    two norms per layer, plus the final norm in the last graph."""
    return 2 * first, 2 * end + (1 if end == num_layers else 0)


def concat_mlp_action_weight(load, vla: VlaConfig) -> np.ndarray:
    """The folded lanes -> width action linear of a concat_mlp head, FP32 [width, lanes]."""
    time = vla.head.time_embedding
    times = vla.integrator.times()
    weight, _ = concat_mlp_fold(
        load(f"{ACTION_IN}.weight"), load(f"{ACTION_IN}.bias"),
        load(f"{TIME_MLP_IN}.weight"), load(f"{TIME_MLP_IN}.bias"),
        times, time["min_period"], time["max_period"],
    )
    return weight


@dataclass
class ActionExpertModel(GatedDeltaNetBuilder, LanguagePartBaseModel, ActionHeadPart):
    """Expert layers [first, end) of an action model (cfg is the expert's VlmConfig).

    Attributes:
        vla: The action model's configuration.
        first: First expert layer of the graph.
        end: One past the last expert layer of the graph.
    """
    vla: VlaConfig = field(kw_only=True)
    first: int = field(kw_only=True)
    end: int = field(kw_only=True)

    PART: ClassVar[str] = ACTION_EXPERT_LAYER
    PHASE: ClassVar[str] = "step"
    layer_type = "full_attention"
    _is_proportional_rope_layer = False

    def __post_init__(self):
        head = self.vla.head
        if not 0 <= self.first < self.end <= head.num_layers:
            raise ValueError(f"Expert layers [{self.first}, {self.end}) outside 0..{head.num_layers}")
        if head.conditioning == Conditioning.CONCAT_MLP and not head.time_embedding:
            raise ValueError("A concat_mlp expert needs time_embedding settings")
        backbone = self.vla.backbone.lm_cfg.attn_cfg
        backbone_kv = (backbone.head_dim, backbone.num_key_value_heads)
        if self.joint_layers() and backbone_kv != (self._head_dim, self._kv_heads):
            raise ValueError("Joint expert layers need the backbone's K/V heads and head size")
        types = self.cfg.lm_cfg.layer_types
        for i in range(self.first, self.end):
            linear = i < len(types) and types[i] == LINEAR_ATTENTION
            if linear != (self._attention(i) == ExpertAttention.SUFFIX):
                raise ValueError(f"Expert layer {i} ({types[i] if i < len(types) else 'full_attention'}) cannot "
                                 f"attend as {self._attention(i)!r}: suffix layers are exactly the linear-attention "
                                 "layers")

    # ------------------------------------------------------------------- shape

    @property
    def is_first(self) -> bool:
        return self.first == 0

    @property
    def is_last(self) -> bool:
        return self.end == self.vla.head.num_layers

    @property
    def adaptive(self) -> bool:
        return self.vla.head.conditioning == Conditioning.ADARMS

    @property
    def _head_dim(self) -> int:
        return self.cfg.lm_cfg.attn_cfg.head_dim

    @property
    def _kv_heads(self) -> int:
        return self.cfg.lm_cfg.attn_cfg.num_key_value_heads

    @property
    def _q_size(self) -> int:
        return self.cfg.lm_cfg.attn_cfg.get_q_size(self.layer_type)

    @property
    def _kv_size(self) -> int:
        return self.cfg.lm_cfg.attn_cfg.get_kv_size(self.layer_type)

    @property
    def horizon(self) -> int:
        return self.vla.head.horizon

    @property
    def suffix_tokens(self) -> int:
        """Rows of the graph: the optional state row, then the action rows."""
        return self.vla.head.suffix_tokens

    @property
    def state_lanes(self) -> int:
        return self.vla.head.suffix_state_lanes

    @property
    def gated_delta_tokens(self) -> int:
        return gated_delta_rows(self.suffix_tokens)

    @property
    def prefix_tokens(self) -> int:
        return self.vla.prefix.tokens

    @property
    def table_name(self) -> str:
        return f"adarms_l{self.first}"

    def _attention(self, index: int) -> str:
        return self.vla.head.expert_layers[index]["attention"]

    def _kv_layer(self, index: int) -> int:
        return int(self.vla.head.expert_layers[index]["kv_layer"])

    def joint_layers(self) -> list[int]:
        return [i for i in range(self.first, self.end) if self._attention(i) == ExpertAttention.JOINT]

    def cross_layers(self) -> list[int]:
        return [i for i in range(self.first, self.end) if self._attention(i) == ExpertAttention.CROSS]

    def suffix_layers(self) -> list[int]:
        return [i for i in range(self.first, self.end) if self._attention(i) == ExpertAttention.SUFFIX]

    def kv_layers(self) -> list[int]:
        """Backbone layers whose cache the joint layers of this graph read."""
        return [self._kv_layer(i) for i in self.joint_layers()]

    def input_specs(self) -> dict[str, tuple[int, ...]]:
        """Inputs in compiled order."""
        width, lanes, horizon = self.cfg.lm_cfg.hidden_size, self.vla.head.action_lanes, self.suffix_tokens
        rope = self._head_dim  # head_dim-wide signed cos and sin, as the pre models take
        specs: dict[str, tuple[int, ...]] = {
            "actions" if self.is_first else "hidden": (1, 1, self.horizon if self.is_first else horizon,
                                                       lanes if self.is_first else width),
        }
        if self.is_first and self.state_lanes:
            specs["state"] = (1, 1, 1, self.state_lanes)
        if self.adaptive:
            begin, end = adarms_rows(self.first, self.end, self.vla.head.num_layers)
            specs["adarms"] = (1, 1, end - begin, 3 * width)
        elif self.vla.head.conditioning == Conditioning.CONCAT_MLP and self.is_first:
            specs[TIME_BIAS] = (1, 1, 1, width)
        if self.joint_layers():
            specs["freq_real"] = (1, 1, horizon, rope)
            specs["freq_imag"] = (1, 1, horizon, rope)
            specs["attn_mask"] = (1, 1, horizon, self.prefix_tokens + horizon)
        if self.cross_layers():
            specs["freq_cross_real"] = (1, 1, horizon, rope)
            specs["freq_cross_imag"] = (1, 1, horizon, rope)
            specs["attn_mask_cross"] = (1, 1, horizon, self.prefix_tokens)
        kv = (1, self._kv_heads, self.prefix_tokens, self._head_dim)
        for i in range(self.first, self.end):
            if self._attention(i) == ExpertAttention.JOINT:
                specs[f"cached_keys_l{self._kv_layer(i)}"] = kv
                specs[f"cached_values_l{self._kv_layer(i)}"] = kv
            elif self._attention(i) == ExpertAttention.CROSS:
                specs[f"cross_keys_l{i}"] = kv
                specs[f"cross_values_l{i}"] = kv
        return specs

    def output_names(self) -> list[str]:
        return list(self.outputs())

    def output_shapes(self) -> list[tuple[int, ...]]:
        """Shapes of outputs(), in order."""
        if self.is_last:
            return [(1, 1, self.horizon, self.vla.head.action_lanes)]
        return [(1, 1, self.suffix_tokens, self.cfg.lm_cfg.hidden_size)]

    # ------------------------------------------------- head part protocol (units.json)

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, self.first)

    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        """Input port -> (shape, bind), in graph input order."""
        binds = {
            "actions": Bind.ACTIONS,
            "state": Bind.STATE,
            "hidden": Bind.buffer(f"expert_hidden_l{self.first}"),
            "adarms": Bind.table(self.table_name),
            TIME_BIAS: Bind.table(TIME_BIAS),
            "freq_real": Bind.FREQ_REAL,
            "freq_imag": Bind.FREQ_IMAG,
            "attn_mask": Bind.mask(ExpertAttention.JOINT),
            "freq_cross_real": Bind.FREQ_REAL,
            "freq_cross_imag": Bind.FREQ_IMAG,
            "attn_mask_cross": Bind.mask(ExpertAttention.CROSS),
        }
        for i in self.kv_layers():
            binds[f"cached_keys_l{i}"] = Bind.cache_key(i)
            binds[f"cached_values_l{i}"] = Bind.cache_value(i)
        for i in self.cross_layers():
            binds[f"cross_keys_l{i}"] = Bind.cross_key(i)
            binds[f"cross_values_l{i}"] = Bind.cross_value(i)
        return {name: (shape, binds[name]) for name, shape in self.input_specs().items()}

    def outputs(self) -> dict[str, str]:
        """Output port -> bind, in graph output order."""
        if not self.is_last:
            return {f"hidden_l{self.end}": Bind.buffer(f"expert_hidden_l{self.end}")}
        return {"velocity": Bind.VELOCITY}

    def begins(self) -> dict[str, str]:
        """Input ports whose rows start at a request-dependent row: a joint layer's action
        tokens take the RoPE rows after the valid prefix tokens (cross layers' start at 0)."""
        if not self.joint_layers():
            return {}
        begin = Bind.BEGIN_PREFIX_NEXT_POSITION if self.vla.backbone.lm_cfg.rope_cfg.rope_scaling.mrope_section \
            else Bind.BEGIN_PREFIX_VALID
        return {"freq_real": begin, "freq_imag": begin}

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        return self.build_graph(quantizable)

    def linears(self) -> list[str]:
        """Canonical modules of the linears compiled into this graph as stored (the folded
        concat_mlp action linear is derived and not listed)."""
        names = []
        if self.is_first:
            names += [TIME_MLP_OUT] if self.vla.head.conditioning == Conditioning.CONCAT_MLP else [ACTION_IN]
            names += [STATE_PROJ] if self.state_lanes else []
        for layer in range(self.first, self.end):
            base = EXPERT_LAYER.format(layer)
            if self._attention(layer) == ExpertAttention.SUFFIX:
                names += [f"{base}.linear_attn.{p}" for p in LINEAR_PROJECTIONS]
                names += [f"{base}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
                continue
            projections = ("q_proj", "k_proj", "v_proj", "o_proj") \
                if self._attention(layer) == ExpertAttention.JOINT else ("q_proj", "o_proj")
            names += [f"{base}.self_attn.{p}" for p in projections]
            names += [f"{base}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")]
        return names + ([ACTION_OUT] if self.is_last else [])

    # ------------------------------------------------------------------- graph

    def _modulation(self, graph: ModelGraph, table: Node, row: int) -> tuple[Node, Node, Node]:
        """[1 + scale, shift, gate] of one adaptive RMSNorm, each [1, 1, 1, width]."""
        width = self.cfg.lm_cfg.hidden_size
        modulation = graph.slice(table, start=row, stop=row + 1, axis=2)
        return tuple(graph.slice(modulation, start=k * width, stop=(k + 1) * width, axis=3) for k in range(3))

    def _norm(self, graph: ModelGraph, x: Node, name: str, inputs: dict[str, Node], row: int):
        """(normalized x, gate or None): an adaptive RMSNorm from the adarms table row, or
        the checkpoint's RMSNorm ``name``."""
        if not self.adaptive:
            return graph.rms_norm(name, x), None
        scale, shift, gate = self._modulation(graph, inputs["adarms"], row)
        return graph.add(graph.mul(graph.rms_norm(None, x), scale), shift), gate

    @staticmethod
    def _gated(graph: ModelGraph, value: Node, gate: Node | None) -> Node:
        return value if gate is None else graph.mul(value, gate)

    def _embed_actions(self, graph: ModelGraph, actions: Node, inputs: dict[str, Node]) -> Node:
        if self.vla.head.conditioning != Conditioning.CONCAT_MLP:
            return graph.linear(ACTION_IN, actions)
        weight = concat_mlp_action_weight(lambda name: float_param(self.hf_model, name), self.vla)
        # A derived linear: the folded weight stands in for action_in_proj.weight, and the
        # fold has no bias of its own (its bias is in the time_bias step table).
        weight_name = f"{ACTION_IN}.weight"

        def derived(name: str) -> np.ndarray:
            if name != weight_name:
                raise KeyError(f"The folded action embedding has no tensor {name}")
            return weight

        folded = graph.linear(
            ACTION_IN, actions, get_param_func=derived, check_param_func=lambda name: name == weight_name,
        )
        hidden = graph.activation(graph.add(folded, inputs[TIME_BIAS]), "silu")
        return graph.linear(TIME_MLP_OUT, hidden)

    def _suffix_mixer(self, graph: ModelGraph, h: Node, base: str) -> Node:
        """A suffix layer's Gated DeltaNet mixer from a zero state, over the suffix padded at
        its end to gated_delta_tokens rows; the padding rows are dropped again."""
        rows, padded = self.suffix_tokens, self.gated_delta_tokens
        if padded > rows:
            zeros = np.zeros((1, 1, padded - rows, self.cfg.lm_cfg.hidden_size), np.float32)
            h = graph.concat([h, graph.constant(zeros)], 2)
        mixed = self.build_gated_delta_mixer(
            graph, f"{base}.linear_attn", h, conv_state=None, valid_mask=None, delta_state=None,
        )[0]
        return graph.slice(mixed, start=0, stop=rows, axis=2) if padded > rows else mixed

    def _layer(self, graph: ModelGraph, x: Node, index: int, row: int, inputs: dict[str, Node]) -> Node:
        base = EXPERT_LAYER.format(index)
        h, gate = self._norm(graph, x, f"{base}.input_layernorm", inputs, row)
        if self._attention(index) == ExpertAttention.SUFFIX:
            x = graph.add(x, self._gated(graph, self._suffix_mixer(graph, h, base), gate))
            h, gate = self._norm(graph, x, f"{base}.post_attention_layernorm", inputs, row + 1)
            return graph.add(x, self._gated(graph, self._build_mlp(graph, f"{base}.mlp", [h]), gate))
        output_gate = None
        if self._attention(index) == ExpertAttention.JOINT:
            real, imag = inputs["freq_real"], inputs["freq_imag"]
            q = self._build_attn_query(graph, f"{base}.self_attn", h, real, imag)
            k = self._build_attn_key(graph, f"{base}.self_attn", h, real, imag)
            v = self._build_attn_value(graph, f"{base}.self_attn", h)
            kv_layer = self._kv_layer(index)
            keys = graph.concat([inputs[f"cached_keys_l{kv_layer}"], k], axis=2)
            values = graph.concat([inputs[f"cached_values_l{kv_layer}"], v], axis=2)
            mask = inputs["attn_mask"]
        else:
            q = self._build_attn_query(
                graph, f"{base}.self_attn", h, inputs["freq_cross_real"], inputs["freq_cross_imag"]
            )
            keys, values = inputs[f"cross_keys_l{index}"], inputs[f"cross_values_l{index}"]
            mask = inputs["attn_mask_cross"]
        if isinstance(q, tuple):  # an attention output gate (attn_output_gate)
            q, output_gate = q
        scores = graph.add(graph.matmul(q, keys, transpose_b=True), mask)
        attention = graph.merge_heads(graph.matmul(graph.softmax(scores, 3), values))
        if output_gate is not None:
            attention = graph.mul(attention, graph.sigmoid(output_gate))
        x = graph.add(x, self._gated(graph, graph.linear(f"{base}.self_attn.o_proj", attention), gate))
        h, gate = self._norm(graph, x, f"{base}.post_attention_layernorm", inputs, row + 1)
        return graph.add(x, self._gated(graph, self._build_mlp(graph, f"{base}.mlp", [h]), gate))

    def build_graph(self, quantizable: bool) -> ModelGraph:
        """The finished graph (run it with ModelGraph.run, or save it)."""
        graph = ModelGraph(self, self.input_specs(), quantizable)
        # Tables every layer reads (RoPE rows, adaptive-norm rows, attention masks) are read once.
        inputs = {name: graph.read_once(node) if name in SHARED_INPUTS else node
                  for name, node in graph.inputs.items()}
        x = self._embed_actions(graph, inputs["actions"], inputs) if self.is_first else inputs["hidden"]
        if self.is_first and self.state_lanes:
            x = graph.concat([graph.linear(STATE_PROJ, inputs["state"]), x], 2)
        for offset, index in enumerate(range(self.first, self.end)):
            x = self._layer(graph, x, index, 2 * offset, inputs)
        if self.is_last:
            if self.state_lanes:
                x = graph.slice(x, start=1, stop=self.suffix_tokens, axis=2)
            h, _ = self._norm(graph, x, EXPERT_NORM, inputs, 2 * (self.end - self.first))
            x = graph.linear(ACTION_OUT, h)
        graph.finish([x])
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.build_graph(quantizable).save()

    def get_mla_input_tessellate_params(self) -> dict[int, TensorTessellateParameters]:
        """The prefix K/V inputs of joint layers read the backbone caches in their strided layout."""
        dram_shape = (1, self._kv_heads, self.vla.backbone.pipeline_cfg.max_num_tokens, self._head_dim)
        params = {}
        for index, name in enumerate(self.input_specs()):
            if name.startswith(("cached_keys_l", "cached_values_l")):
                params[index] = TensorTessellateParameters(
                    tile_shape=(0, 0, 0, 0), enable_mla=True, dram_layout=TensorDRAMLayout.HWC16,
                    dram_shape=dram_shape,
                )
        return params

    def describe(self) -> dict[str, Any]:
        described = {"first": self.first, "end": self.end, "kv_layers": self.kv_layers(),
                     "cross_layers": self.cross_layers()}
        if self.suffix_layers():
            described["suffix_layers"] = self.suffix_layers()
        return described


def expert_kv_producers(vla: VlaConfig, model_name: str, **model_kwargs) -> list[KvProducerModel]:
    """The request-phase graphs projecting the backbone K/V for the cross layers."""
    backbone, expert = vla.backbone.lm_cfg.attn_cfg, vla.expert.lm_cfg.attn_cfg
    source = (1, backbone.num_key_value_heads, vla.prefix.tokens, backbone.head_dim)
    strided = (1, backbone.num_key_value_heads, vla.backbone.pipeline_cfg.max_num_tokens, backbone.head_dim)
    parts = []
    for group in vla.head.kv_producer_groups():
        projections = []
        for index in group:
            kv_layer = int(vla.head.expert_layers[index]["kv_layer"])
            attention = f"{EXPERT_LAYER.format(index)}.self_attn"
            projections.append(KvProjection(
                key_source=Bind.cache_key(kv_layer), value_source=Bind.cache_value(kv_layer),
                key_linear=f"{attention}.k_proj", value_linear=f"{attention}.v_proj",
                key_output=Bind.cross_key(index), value_output=Bind.cross_value(index),
            ))
        parts.append(KvProducerModel(
            vla.expert, f"{model_name}_kv_producer_l{group[0]}", projections=projections, source_shape=source,
            num_heads=expert.num_key_value_heads, head_dim=expert.head_dim, merge_source_heads=True,
            source_dram_shape=strided, first=group[0], **model_kwargs,
        ))
    return parts


def expert_head_parts(vla: VlaConfig, model_name: str, **model_kwargs) -> list[KvProducerModel | ActionExpertModel]:
    """Every graph of an expert head in execution order (KV producers, then the step
    graphs); model_kwargs go to BaseModel."""
    return expert_kv_producers(vla, model_name, **model_kwargs) + [
        ActionExpertModel(vla.expert, f"{model_name}_action_expert_l{first}", vla=vla, first=first, end=end,
                          **model_kwargs)
        for first, end in vla.head.graph_layers()
    ]


def expert_step_tables(head: ExpertHeadConfig, tables: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The family's step tables as read by the head's graphs: the ``adarms`` table
    [steps, 2 * layers + 1, 3 * width] as one table per graph; ``time_bias`` [steps, width]
    as it is (the first graph reads it)."""
    expected = {Conditioning.ADARMS: Conditioning.ADARMS, Conditioning.CONCAT_MLP: TIME_BIAS}.get(head.conditioning)
    unknown = set(tables) - {expected}
    if unknown:
        raise ValueError(f"A {head.conditioning} expert head reads no step table named {sorted(unknown)}")
    split = {}
    if Conditioning.ADARMS in tables:
        for first, end in head.graph_layers():
            begin, stop = adarms_rows(first, end, head.num_layers)
            split[f"adarms_l{first}"] = np.ascontiguousarray(tables[Conditioning.ADARMS][:, begin:stop])
    if TIME_BIAS in tables:
        split[TIME_BIAS] = np.ascontiguousarray(tables[TIME_BIAS])
    return split
