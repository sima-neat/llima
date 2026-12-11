"""Configuration of a vision-language-action model (an action model).

An action model is a VLM backbone run once per request over a prefix (images,
instruction, optionally state), followed by an action head run once per Euler step.
This module holds what the compiler decides and the run-time engine reads from
``devkit/vla_config.json``: the backbone's VLM configuration, the prefix layout, the
head, the integrator and the per-step tables.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Protocol

import numpy as np

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import VlmConfig, group_cache_model_indices
from sima_lmm.model.action.conditioning import Conditioning, EulerSchedule, FlowSource
from sima_lmm.model.action.prefix_layout import (
    ExpertAttention, PrefixSegment, PrefixTokenMask, SegmentKind, SuffixAttention, check_contiguous, prefix_rows,
)

VLA_CONFIG_FILE_NAME = "vla_config.json"
POLICY_CONTRACT_FILE_NAME = "policy_contract.json"
UNITS_FILE_NAME = "units.json"
VLA_CONFIG_SCHEMA = 1
# Schema of a package that needs an engine with the flow source (and prefix writers beyond the
# state row); packages without them keep VLA_CONFIG_SCHEMA.
VLA_CONFIG_SCHEMA_FLOW_SOURCE = 2
UNITS_SCHEMA = 1

# Prefix widths and contexts are multiples of this many rows: a BF16 row of W values is then a
# whole number of 16-byte MLA rows, so the prefix mask and every [.., W] BF16 row are unpadded on
# both sides of the compile/run-time boundary. The compiler itself accepts any width.
# Wider alignments were measured on pi0.5 LIBERO (Model SDK 3.0.0.2, estimated MLA cycles per
# request, same weights): 712 rows / 768 context = 234.5 M; 720 / 784 (16) = +1.2 %; 736 / 800
# (32) = +1.3 %. The cheaper cache graph does not pay for the larger post-layer and expert
# graphs, so 8 stays.
PREFIX_WIDTH_ALIGNMENT = 8
# A prefix group through Gated DeltaNet layers: their group graphs take 1, 4, 8, 16 or a
# multiple of 32 rows.
LINEAR_PREFIX_WIDTH_ALIGNMENT = 32
LINEAR_ATTENTION = "linear_attention"


def align_prefix(rows: int, alignment: int = PREFIX_WIDTH_ALIGNMENT) -> int:
    return -(-rows // alignment) * alignment


def prefix_alignment(layer_types: list[str], num_layers: int) -> int:
    """Row alignment of a prefix over backbone layers [0, num_layers) of these types."""
    if LINEAR_ATTENTION in layer_types[:num_layers]:
        return LINEAR_PREFIX_WIDTH_ALIGNMENT
    return PREFIX_WIDTH_ALIGNMENT


# Prefix outputs the head reads: the per-layer K/V caches, or the hidden state after the
# last prefix layer (before the final norm).
PREFIX_OUTPUTS = ("kv", "hidden")


class Bind:
    """What a units.json port is bound to: ``input:``, ``backbone:``, ``buffer:``,
    ``table:`` and ``mask:`` names. Head graphs name their binds through this class only."""
    ACTIONS = "input:actions"
    STATE = "input:state"
    # LLiMa's RoPE tables; rows start at 0 unless the port declares a begin.
    FREQ_REAL = "backbone:global_freq_real"
    FREQ_IMAG = "backbone:global_freq_imag"
    # The step result the integrator consumes.
    VELOCITY = "buffer:velocity"
    # The prefix's input rows; a port bound here writes the rows from its begin on.
    INPUT_EMBEDS = "backbone:input_embeds"
    # The backbone's hidden state after the last prefix layer (prefix output "hidden").
    PREFIX_HIDDEN = "backbone:prefix_hidden"
    # Rows of a port bound here start at the first row after the valid prefix tokens.
    BEGIN_PREFIX_VALID = "prefix_valid"
    # Rows of a port bound here start at the position after the last valid prefix token's
    # (multimodal RoPE positions an image by its grid, so this is below the valid row count).
    BEGIN_PREFIX_NEXT_POSITION = "prefix_next_position"

    @staticmethod
    def before_prefix_valid(rows: int) -> str:
        """Begin symbol ``prefix_valid-<rows>`` of a port that reads prefix rows from the
        rows-th valid prefix row counted back from the last one (1 = the last valid row): a
        readout row inside the last segment, whose length varies per request."""
        if rows <= 0:
            raise ValueError(f"A row before the end of the valid prefix needs rows > 0, got {rows}")
        return f"{Bind.BEGIN_PREFIX_VALID}-{rows}"

    @staticmethod
    def begin_row(begin: int | str | None, pad) -> int:
        """The first row a port with ``begin`` (a row, a begin symbol or None) reads in a
        request whose prefix validity is ``pad`` (bool [P]): None = 0; ``prefix_valid`` =
        the number of valid rows (the next RoPE position); ``prefix_valid-<n>`` = the index
        of the n-th valid row counted back from the last one."""
        if begin is None:
            return 0
        if isinstance(begin, int):
            return begin
        if begin == Bind.BEGIN_PREFIX_VALID:
            return int(np.count_nonzero(pad))
        head, _, rows = begin.partition("-")
        if head != Bind.BEGIN_PREFIX_VALID or not rows.isdigit() or int(rows) <= 0:
            raise ValueError(f"Unknown begin symbol {begin!r}")
        valid = np.flatnonzero(pad)
        if int(rows) > valid.size:
            raise ValueError(f"Begin {begin!r} lies before the prefix ({valid.size} valid rows)")
        return int(valid[-int(rows)])

    @staticmethod
    def mask(name: str) -> str:
        """An attention mask, named by what it masks: an expert layer's attention
        (``mask:joint``, ``mask:cross``, as head.expert_layers[].attention) or the prefix
        tokens a cross-attention sees (``mask:valid``, ``mask:image``, ``mask:text``)."""
        if name not in ExpertAttention.PREFIX + PrefixTokenMask.ALL:
            raise ValueError(
                f"Unknown attention mask {name!r}; expected one of {ExpertAttention.PREFIX + PrefixTokenMask.ALL}"
            )
        return f"mask:{name}"

    @staticmethod
    def buffer(name: str) -> str:
        return f"buffer:{name}"

    @staticmethod
    def table(name: str) -> str:
        return f"table:{name}"

    @staticmethod
    def cache_key(layer: int) -> str:
        return f"backbone:cache_key_l{layer}"

    @staticmethod
    def cache_value(layer: int) -> str:
        return f"backbone:cache_val_l{layer}"

    @staticmethod
    def cross_key(layer: int) -> str:
        return f"buffer:cross_key_l{layer}"

    @staticmethod
    def cross_value(layer: int) -> str:
        return f"buffer:cross_val_l{layer}"


class ActionHeadType:
    """Kinds of action heads (keys of heads.HEAD_TYPES)."""
    # Language-model layers attending to the prefix K/V (pi0.5, SmolVLA).
    EXPERT = "expert"


class ActionPart:
    """Layer configuration part names of action-head graphs (hook ``layer["part"]``).

    One part is one compiled graph with one precision. Its hook ``index`` is the first
    layer or block inside the graph.
    """
    ACTION_EXPERT = "ACTION_EXPERT"
    CONTEXT_LAYER = "CONTEXT_LAYER"
    KV_PRODUCER = "KV_PRODUCER"
    STATE_ENCODER = "STATE_ENCODER"
    MEMORY_ENCODER = "MEMORY_ENCODER"
    SOURCE_PRIOR = "SOURCE_PRIOR"
    ACTION_ENCODER = "ACTION_ENCODER"
    DIT_BLOCK = "DIT_BLOCK"
    ACTION_DECODER = "ACTION_DECODER"


# LayerID part of each action-head graph kind -> its hook part name.
ACTION_HEAD_PARTS: dict[str, str] = {
    "action_expert": ActionPart.ACTION_EXPERT,
    "context_layer": ActionPart.CONTEXT_LAYER,
    "kv_producer": ActionPart.KV_PRODUCER,
    "state_encoder": ActionPart.STATE_ENCODER,
    "memory_encoder": ActionPart.MEMORY_ENCODER,
    "source_prior": ActionPart.SOURCE_PRIOR,
    "action_encoder": ActionPart.ACTION_ENCODER,
    "dit_block": ActionPart.DIT_BLOCK,
    "action_decoder": ActionPart.ACTION_DECODER,
}
ACTION_EXPERT_LAYER = "action_expert"
KV_PRODUCER_LAYER = "kv_producer"
STATE_ENCODER_LAYER = "state_encoder"
MEMORY_ENCODER_LAYER = "memory_encoder"
SOURCE_PRIOR_LAYER = "source_prior"


class ActionHead(Protocol):
    """What the generic compiler needs from an action head's configuration.

    Attributes:
        type: The head type (a key of heads.HEAD_TYPES).
        horizon: Action tokens per chunk.
        action_lanes: Action values per token inside the model (padded width).
        suffix_rows: Rows the head places after the prefix (their RoPE rows and K/V follow the
            prefix's): the horizon for joint attention, else 0.
    """

    type: str
    horizon: int
    action_lanes: int
    suffix_rows: int

    def prefix_kv_layers(self) -> list[int]:
        """Backbone layers whose K/V caches the head reads."""

    def layer_ids(self) -> list[LayerID]:
        """Every head graph, in execution order (part_idx = first layer or block)."""

    def part_layers(self) -> dict[str, list[list[int]]]:
        """Hook part name -> [first, end) of each of its graphs."""

    def to_json(self) -> dict[str, Any]:
        """The vla_config.json "head" document."""


@dataclass
class PrefixVlmConfig(VlmConfig):
    """A backbone compiled prefix-only: its multi-token attention takes the prefix mask
    (built from the action model's prefix segments) as an input.

    ``gated_delta_chunk_rows``: rows per delta-rule chunk of the Gated DeltaNet layers (None:
    one chunk). A compile setting of the graphs, not part of the configuration document."""

    gated_delta_chunk_rows: ClassVar[int | None] = None

    @property
    def attention_mask_input(self) -> bool:
        return True

    @property
    def linear_state_ports(self) -> bool:
        """The prefix runs every Gated DeltaNet layer from a zero state and nothing reads its final
        states, so those graphs take only their rows and the valid mask and return only their rows
        (the engine binds the ports each graph has)."""
        return False

    @property
    def lm_head_in_last_layer(self) -> bool:
        """The prefix's last layer gives its hidden state; the head never reads logits."""
        return False

    @property
    def linear_valid_mask_on_input(self) -> bool:
        """Masked prefix rows (padding, absent rows inside the prefix) enter a Gated DeltaNet
        layer as zero rows, as in the Transformers implementation the policies are trained with."""
        return True

    def set_prefix_width(self, tokens: int, context: int | None = None) -> None:
        """One prefix group of ``tokens`` rows and a context of ``context`` rows (default
        ``tokens``): no second group and no decode, so neither needs to be a multiple of the
        decode mask bucket. The context covers the RoPE tables and the strided K/V caches;
        it exceeds the group when a head reads positions after the prefix."""
        context = tokens if context is None else context
        if tokens <= 0 or not tokens <= context < 2 * tokens:
            raise ValueError(f"Prefix width {tokens} and context {context} must satisfy 0 < width <= "
                             "context < 2 x width (one group)")
        pipeline = self.pipeline_cfg
        pipeline.max_num_tokens = context
        pipeline.long_context_future_token_mask_size = None
        pipeline.set_group_size(tokens)


@dataclass
class PrefixConfig:
    """The prefix the backbone runs over, once per request.

    Attributes:
        num_layers: Backbone layers compiled for the prefix, [0, num_layers).
        tokens: Compiled prefix width (one backbone group); rows past the segments are
            masked padding.
        segments: The prefix layout; the single description of masks and positions.
        outputs: What the head reads from the prefix (PREFIX_OUTPUTS).
        kv_dtype: Element type of the prefix K/V caches.
    """
    num_layers: int
    tokens: int
    segments: list[PrefixSegment]
    outputs: list[str] = field(default_factory=lambda: ["kv"])
    kv_dtype: str = "bfloat16"

    def __post_init__(self):
        rows = prefix_rows(self.segments)
        if rows > self.tokens:
            raise ValueError(f"The prefix has {rows} rows but is compiled for {self.tokens} tokens")
        unknown = set(self.outputs) - set(PREFIX_OUTPUTS)
        if unknown or not self.outputs:
            raise ValueError(f"Prefix outputs must be a non-empty subset of {PREFIX_OUTPUTS}, got {self.outputs}")
        self.writers()

    @property
    def rows(self) -> int:
        return prefix_rows(self.segments)

    def first_row(self, kind: str) -> int:
        """The first prefix row of the first segment of a kind."""
        row = 0
        for segment in self.segments:
            if segment.kind == kind:
                return row
            row += segment.rows
        raise ValueError(f"The prefix has no {kind} segment")

    @property
    def has_state(self) -> bool:
        """The prefix holds a state row (computed by the state encoder graph)."""
        return any(segment.kind == SegmentKind.STATE for segment in self.segments)

    @property
    def has_embeds(self) -> bool:
        """The prefix holds rows a head part writes besides the state row."""
        return any(segment.kind == SegmentKind.EMBEDS for segment in self.segments)

    def writers(self) -> list[tuple[str, int]]:
        """(LayerID part, first row) of every graph that writes prefix rows (a prefix writer),
        in segment order: the state encoder for the state row, an embeds segment's key for it."""
        found, row = [], 0
        for segment in self.segments:
            if segment.kind == SegmentKind.STATE:
                found.append((STATE_ENCODER_LAYER, row))
            elif segment.kind == SegmentKind.EMBEDS:
                if segment.key not in ACTION_HEAD_PARTS:
                    raise ValueError(f"Embeds segment {segment.key!r} names no head part; expected one of "
                                     f"{sorted(ACTION_HEAD_PARTS)}")
                found.append((segment.key, row))
            row += segment.rows
        parts = [part for part, _ in found]
        if len(set(parts)) != len(parts):
            raise ValueError(f"Prefix writers must be distinct, got {parts}")
        return found

    def to_json(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "tokens": self.tokens,
            "rows": self.rows,
            "segments": [segment.to_json() for segment in self.segments],
            "outputs": list(self.outputs),
            "kv_dtype": self.kv_dtype,
        }


def prefix_context(tokens: int, head: ActionHead) -> int:
    """Context rows of a prefix of ``tokens`` rows: the prefix plus the head's suffix, aligned."""
    return align_prefix(tokens + head.suffix_rows)


@dataclass
class ExpertHeadConfig:
    """An expert head (language-model layers over the prefix K/V), run once per Euler step.

    Attributes:
        type: ActionHeadType.EXPERT.
        num_layers: Layers of the head's layer stack.
        layers_per_graph: Layers compiled into one graph.
        horizon: Action tokens per chunk.
        action_dim: Action values per token the policy returns.
        action_lanes: Action values per token inside the model (padded width).
        conditioning: One of Conditioning.
        expert_layers: Per layer: the backbone layer whose K/V it reads and how it attends.
        suffix_attention: One of SuffixAttention.
        time_embedding: Sinusoidal time-embedding settings (dim, min_period, max_period).
        suffix_state_lanes: Values of the state row placed before the action rows of the
            suffix (``state_proj``), 0 for no state row.
    """
    type: str
    num_layers: int
    layers_per_graph: int
    horizon: int
    action_dim: int
    action_lanes: int
    conditioning: str
    expert_layers: list[dict[str, Any]]
    suffix_attention: str = SuffixAttention.BIDIRECTIONAL
    time_embedding: dict[str, Any] | None = None
    suffix_state_lanes: int = 0

    def __post_init__(self):
        if self.type != ActionHeadType.EXPERT:
            raise ValueError(f"An expert head has type {ActionHeadType.EXPERT!r}, got {self.type!r}")
        if self.conditioning not in Conditioning.ALL:
            raise ValueError(f"Unknown conditioning {self.conditioning!r}; expected one of {Conditioning.ALL}")
        if self.suffix_attention not in SuffixAttention.ALL:
            raise ValueError(f"Unknown suffix attention {self.suffix_attention!r}")
        if not 0 < self.layers_per_graph <= self.num_layers:
            raise ValueError(
                f"layers_per_graph must be in 1..{self.num_layers}, got {self.layers_per_graph}"
            )
        if len(self.expert_layers) != self.num_layers:
            raise ValueError(f"expert_layers has {len(self.expert_layers)} entries for {self.num_layers} layers")
        for layer in self.expert_layers:
            if layer.get("attention") not in ExpertAttention.ALL:
                raise ValueError(f"Unknown expert layer attention in {layer}")
            if (layer["attention"] == ExpertAttention.SUFFIX) == ("kv_layer" in layer):
                raise ValueError(f"Only a {ExpertAttention.SUFFIX!r} expert layer reads no prefix K/V: {layer}")
        if self.suffix_state_lanes < 0:
            raise ValueError(f"suffix_state_lanes must be >= 0, got {self.suffix_state_lanes}")
        if not 0 < self.action_dim <= self.action_lanes:
            raise ValueError(f"action_dim {self.action_dim} must be in 1..action_lanes ({self.action_lanes})")

    @property
    def suffix_tokens(self) -> int:
        """Rows of the head's graphs: the optional state row, then the horizon's action rows."""
        return self.horizon + (1 if self.suffix_state_lanes else 0)

    @property
    def suffix_rows(self) -> int:
        joint = any(layer["attention"] == ExpertAttention.JOINT for layer in self.expert_layers)
        return self.suffix_tokens if joint else 0

    def prefix_kv_layers(self) -> list[int]:
        return [int(layer["kv_layer"]) for layer in self.expert_layers if "kv_layer" in layer]

    def graph_layers(self) -> list[tuple[int, int]]:
        """[first, end) layers of each head graph, in execution order."""
        return [
            (first, min(first + self.layers_per_graph, self.num_layers))
            for first in range(0, self.num_layers, self.layers_per_graph)
        ]

    def kv_producer_groups(self) -> list[list[int]]:
        """Cross layers of each head graph that has any: one KV producer graph each, run
        once per request before the Euler steps."""
        groups = []
        for first, end in self.graph_layers():
            cross = [i for i in range(first, end) if self.expert_layers[i]["attention"] == ExpertAttention.CROSS]
            if cross:
                groups.append(cross)
        return groups

    def layer_ids(self) -> list[LayerID]:
        producers = [LayerID(KV_PRODUCER_LAYER, group[0]) for group in self.kv_producer_groups()]
        return producers + [LayerID(ACTION_EXPERT_LAYER, first) for first, _ in self.graph_layers()]

    def part_layers(self) -> dict[str, list[list[int]]]:
        parts = {ActionPart.ACTION_EXPERT: [[first, end] for first, end in self.graph_layers()]}
        groups = self.kv_producer_groups()
        if groups:
            parts[ActionPart.KV_PRODUCER] = [[group[0], group[-1] + 1] for group in groups]
        return parts

    def to_json(self) -> dict[str, Any]:
        document = asdict(self)
        if not self.suffix_state_lanes:
            del document["suffix_state_lanes"]
        document["graphs"] = [[first, end] for first, end in self.graph_layers()]
        return document


@dataclass(frozen=True)
class StepTable:
    """A per-step table (row k = Euler step k), read by one head graph's input port.

    Attributes:
        file: Path under sima_files (npy_files/step_<name>.npy).
        shape: [num_steps, ...].
        unit: The head graph that reads it.
        port: Its input port.
    """
    file: str
    shape: tuple[int, ...]
    unit: str
    port: str
    dtype: str = "float32"
    row: str = "step"

    def to_json(self) -> dict[str, Any]:
        return {"file": self.file, "shape": list(self.shape), "dtype": self.dtype, "unit": self.unit,
                "port": self.port, "row": self.row}


@dataclass
class VlaConfig:
    """Configuration of an action model.

    Attributes:
        family: Action-model family (``pi05``, ...).
        backbone: VLM configuration of the backbone, compiled prefix-only.
        expert: Language-model configuration of an expert head's layer stack (None for
            heads that are not language-model layers).
        prefix: The prefix.
        head: The action head.
        integrator: The Euler schedule.
        step_tables: Per-step tables by name.
        source_type: LeRobot policy type whose processor files are shipped ("" if none).
        flow_source: Where the flow starts; None = the standard-normal draws.
    """
    family: str
    backbone: VlmConfig
    expert: VlmConfig | None
    prefix: PrefixConfig
    head: ActionHead
    integrator: EulerSchedule
    step_tables: dict[str, StepTable] = field(default_factory=dict)
    source_type: str = ""
    flow_source: FlowSource | None = None

    def __post_init__(self):
        backbone_layers = self.backbone.lm_cfg.num_hidden_layers
        if not 0 < self.prefix.num_layers <= backbone_layers:
            raise ValueError(f"Prefix layers {self.prefix.num_layers} outside 1..{backbone_layers}")
        layer_types = self.backbone.lm_cfg.layer_types
        for layer in self.head.prefix_kv_layers():
            if not 0 <= layer < self.prefix.num_layers:
                raise ValueError(f"The head reads K/V of backbone layer {layer}, which the prefix does not compile")
            if layer < len(layer_types) and layer_types[layer] == LINEAR_ATTENTION:
                raise ValueError(f"The head reads K/V of backbone layer {layer}, which has no attention K/V")
        alignment = prefix_alignment(layer_types, self.prefix.num_layers)
        if alignment != PREFIX_WIDTH_ALIGNMENT:
            if self.prefix.tokens % alignment:
                raise ValueError(f"The prefix width {self.prefix.tokens} must be a multiple of {alignment} rows")
            check_contiguous(self.prefix.segments)
        pipeline = self.backbone.pipeline_cfg
        if (pipeline.input_token_group_size, pipeline.input_token_group_offsets) != (self.prefix.tokens, [0]):
            raise ValueError("The backbone must be one prefix group of the compiled prefix width")
        if pipeline.max_num_tokens != self.prefix_context:
            raise ValueError(f"The backbone context must be {self.prefix_context} rows (prefix width plus the "
                             f"positions a joint head reads), got {pipeline.max_num_tokens}")
        if self.backbone.pipeline_cfg.quantize_kv_cache:
            raise ValueError("Action models need a BF16 K/V cache (quantize_kv_cache=False)")
        if self.flow_source is not None:
            if "hidden" not in self.prefix.outputs:
                raise ValueError("A flow source's prior reads the prefix hidden state; add \"hidden\" to the "
                                 "prefix outputs")
            if self.flow_source.horizon != self.head.horizon or self.flow_source.lanes > self.head.action_lanes:
                raise ValueError(f"The flow source shapes {self.flow_source.horizon} x {self.flow_source.lanes} "
                                 f"actions; the head has {self.head.horizon} x {self.head.action_lanes}")

    @property
    def model_type(self) -> str:
        return f"vla-{self.family}"

    @property
    def prefix_context(self) -> int:
        """Context rows (see prefix_context)."""
        return prefix_context(self.prefix.tokens, self.head)

    @property
    def num_steps(self) -> int:
        return self.integrator.num_steps

    def get_layer_ids(self) -> list[LayerID]:
        """Every graph of the model: vision, prefix-only backbone groups, head graphs."""
        pipeline = self.backbone.pipeline_cfg
        k = self.prefix.num_layers
        types = self.backbone.lm_cfg.layer_types
        linear = [i for i in range(k) if i < len(types) and types[i] == LINEAR_ATTENTION]
        attention = [i for i in range(k) if i not in linear]
        layers = [LayerID("group_pre", i) for i in attention]
        post = k if "hidden" in self.prefix.outputs else k - 1
        layers += [LayerID("group_post", i) for i in attention if i < post]
        layers += [LayerID("group_linear", i) for i in linear]
        layers.append(LayerID("group_cache", group_cache_model_indices(pipeline)[0]))
        if self.backbone.vm_cfg is not None and self.backbone.is_supported_multimodal:
            layers += [LayerID("vision", n) for n in range(self.backbone.num_vision_layers)]
        layers += [LayerID(part, 0) for part, _ in self.prefix.writers()]
        if self.flow_source is not None:
            layers.append(LayerID(SOURCE_PRIOR_LAYER, 0))
        return layers + self.head.layer_ids()

    def model_properties(self) -> dict[str, Any]:
        """What get_layer_configuration(model_properties, layer) receives."""
        return {
            "num_hidden_layers": self.prefix.num_layers,
            "is_draft_model": False,
            "model_type": self.model_type,
            "layer_types": list(self.backbone.lm_cfg.layer_types[: self.prefix.num_layers]),
            "part_layers": {
                **{ACTION_HEAD_PARTS[part]: [[0, 1]] for part, _ in self.prefix.writers()},
                **({ActionPart.SOURCE_PRIOR: [[0, 1]]} if self.flow_source is not None else {}),
                **self.head.part_layers(),
            },
        }

    @property
    def schema(self) -> int:
        """VLA_CONFIG_SCHEMA_FLOW_SOURCE for a package an older engine cannot run (a flow source
        or an embeds segment), else VLA_CONFIG_SCHEMA."""
        newer = self.flow_source is not None or self.prefix.has_embeds
        return VLA_CONFIG_SCHEMA_FLOW_SOURCE if newer else VLA_CONFIG_SCHEMA

    def flow_source_unit(self, model_name: str) -> str:
        """Model name of the prior graph a flow source reads."""
        return f"{model_name}_{SOURCE_PRIOR_LAYER}"

    def to_json(self, backbone_document: dict[str, Any], versions: dict[str, str]) -> dict[str, Any]:
        """The devkit/vla_config.json document.

        Args:
            backbone_document: The backbone's vlm_config.json document.
            versions: Producer versions (llima, model_sdk, ...).
        """
        head = self.head.to_json()
        if self.expert is not None:
            head["lm_cfg"] = asdict(self.expert.lm_cfg)
        document = {
            "schema": self.schema,
            "family": self.family,
            "model_type": self.model_type,
            "task": "vision_language_action",
            "versions": dict(versions),
            "source_type": self.source_type,
            "backbone": copy.deepcopy(backbone_document),
            "prefix": self.prefix.to_json(),
            "head": head,
            "integrator": self.integrator.to_json(),
            "step_tables": {name: table.to_json() for name, table in self.step_tables.items()},
            "policy_contract": f"devkit/{POLICY_CONTRACT_FILE_NAME}",
        }
        if self.flow_source is not None:
            document["flow_source"] = self.flow_source.to_json(self.flow_source_unit(self.backbone.model_name))
        return document
