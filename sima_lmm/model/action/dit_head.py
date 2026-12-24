"""DiT action head: AdaLN-modulated self- and cross-attention blocks over backbone features.

A DiT head denoises an action chunk with a stack of transformer blocks. Each block normalizes
its input, modulates it with a per-step (scale, shift) from the timestep embedding, attends
either to itself or to the backbone features (cross-attention), and adds a feed-forward
network. The head is compiled into these graphs, each one LayerID with one precision:

    context_layer   features -> optional LayerNorm + self-attention layers    once per request
    kv_producer     K and V of a group of cross-attention blocks (kv_producer.py) once per request
    state_encoder   robot state -> one state token                            once per request
    action_encoder  noisy actions + step bias -> [state token; action tokens] every step
    dit_block       blocks [first, first + count)                             every step
    action_decoder  final modulated norm + projections -> velocity            every step

Everything that depends only on the denoising step (timestep embedding, per-block AdaLN
modulation, the output modulation and the action encoder's time term) is folded on the host
in FP32 into step tables, one row per compiled step. Weights use the canonical `dit.*`
names; a family maps its checkpoint names onto them.
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, ClassVar

import numpy as np

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.action.conditioning import euler_times, sinusoidal_embedding
from sima_lmm.model.action.kv_producer import KvProducerModel, KvProjection
from sima_lmm.model.action.prefix_layout import PrefixTokenMask
from sima_lmm.model.action.vla_config import ACTION_HEAD_PARTS, KV_PRODUCER_LAYER, Bind, VlaConfig
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.base import LayerConfiguration
from sima_lmm.model.model_graph import ModelGraph, Node, tensor_type


# Canonical weight names of the DiT head type.
CONTEXT_NORM = "dit.context_norm"
BACKBONE_NORM = "dit.backbone_norm"
CONTEXT_LAYER = "dit.context.{}"
BLOCK = "dit.blocks.{}"
TIMESTEP = "dit.timestep"
OUTPUT = "dit.out"
STATE_ENCODER = "dit.state_encoder"
ACTION_ENCODER = "dit.action_encoder"
POSITION_EMBEDDING = "dit.position_embedding.weight"
ACTION_DECODER = "dit.action_decoder"

# Action-head type name (heads.HEAD_TYPES key and vla_config.json head "type").
DIT = "dit"

# Buffers between DiT graphs.
CONTEXT = Bind.buffer("context")
STATE_FEATURES = Bind.buffer("state_features")


def _hidden(block: int) -> str:
    """The DiT input of block ``block`` (the action encoder writes block 0's)."""
    return Bind.buffer(f"dit_{block:02d}")


def _key(block: int) -> str:
    return Bind.buffer(f"k_{block:02d}")


def _value(block: int) -> str:
    return Bind.buffer(f"v_{block:02d}")


@dataclass(frozen=True)
class DitHeadConfig:
    """Shape and graph split of a DiT action head.

    Attributes:
        width: Block width (heads x head dimension).
        num_heads: Attention heads of every block.
        block_sources: Per block, None for self-attention or the mask name its
            cross-attention reads (one of PrefixTokenMask.ALL).
        context_width: Backbone feature width (cross-attention K/V input).
        context_layers: Self-attention layers applied to the features before the DiT.
        context_heads: Attention heads of the context layers.
        context_norm: Whether a LayerNorm precedes the context layers.
        output_dim: Width after the final projection, the action decoder's input.
        hidden_size: Hidden width of the state encoder and the action decoder.
        state_dim: Padded state width of the state encoder input.
        action_dim: Padded action width of the action encoder input and decoder output.
        horizon: Actions per chunk.
        num_steps: Compiled denoising steps.
        embodiment: Row of the embodiment-specific encoder and decoder weights.
        embodiment_tag: The checkpoint's name of that embodiment (recorded, not computed with).
        timestep_buckets: Discretization of t in [0, 1) for the timestep embeddings.
        timestep_channels: Sinusoidal channels of the timestep embedding.
        norm_eps: Epsilon of block norms.
        out_norm_eps: Epsilon of the final norm.
        context_norm_eps: Epsilon of the context norms.
        ff_activation: Feed-forward activation (ModelGraph.activation name).
        position_embedding: Whether action tokens add a learned position embedding.
        blocks_per_graph: DiT blocks per dit_block graph.
        kv_blocks_per_graph: Cross-attention blocks per kv_producer graph.
        backbone_norm: Whether the context graph applies the backbone's final RMSNorm first
            (weight dit.backbone_norm), for a head that reads the prefix output after that norm.
        backbone_norm_eps: Its epsilon.
    """

    width: int
    num_heads: int
    block_sources: tuple[str | None, ...]
    context_width: int
    context_layers: int
    context_heads: int
    context_norm: bool
    output_dim: int
    hidden_size: int
    state_dim: int
    action_dim: int
    horizon: int
    num_steps: int
    embodiment: int
    embodiment_tag: str
    timestep_buckets: int = 1000
    timestep_channels: int = 256
    norm_eps: float = 1e-5
    out_norm_eps: float = 1e-6
    context_norm_eps: float = 1e-5
    ff_activation: str = "gelu_tanh"
    position_embedding: bool = True
    blocks_per_graph: int = 4
    kv_blocks_per_graph: int = 2
    backbone_norm: bool = False
    backbone_norm_eps: float = 1e-6

    def __post_init__(self):
        positive = (
            "width", "num_heads", "context_width", "output_dim", "hidden_size", "state_dim",
            "action_dim", "horizon", "num_steps", "timestep_buckets", "timestep_channels",
            "blocks_per_graph", "kv_blocks_per_graph",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"DiT head {name} must be positive; got {getattr(self, name)}")
        if self.width % self.num_heads:
            raise ValueError(f"DiT width {self.width} is not divisible by {self.num_heads} heads")
        if self.context_layers < 0 or (
            self.context_layers and self.context_width % self.context_heads
        ):
            raise ValueError(
                f"Invalid context layers: {self.context_layers} layers, width "
                f"{self.context_width}, {self.context_heads} heads"
            )
        if not self.block_sources:
            raise ValueError("A DiT head needs at least one block")
        unknown = {s for s in self.block_sources if s is not None} - set(PrefixTokenMask.ALL)
        if unknown:
            raise ValueError(
                f"Unknown cross-attention sources {sorted(unknown)}; expected {PrefixTokenMask.ALL}"
            )
        if self.embodiment < 0:
            raise ValueError(f"Embodiment row must be non-negative; got {self.embodiment}")

    @property
    def head_dim(self) -> int:
        return self.width // self.num_heads

    @property
    def num_blocks(self) -> int:
        return len(self.block_sources)

    @property
    def cross_blocks(self) -> list[int]:
        return [i for i, source in enumerate(self.block_sources) if source is not None]

    @property
    def tokens(self) -> int:
        """Block sequence: one state token followed by the action tokens."""
        return 1 + self.horizon

    @property
    def has_context(self) -> bool:
        return self.backbone_norm or self.context_norm or self.context_layers > 0

    def block_ranges(self) -> list[tuple[int, int]]:
        """(first, count) of each dit_block graph."""
        n, step = self.num_blocks, self.blocks_per_graph
        return [(first, min(step, n - first)) for first in range(0, n, step)]

    def kv_groups(self) -> list[list[int]]:
        """Cross-attention block indices of each kv_producer graph."""
        cross, step = self.cross_blocks, self.kv_blocks_per_graph
        return [cross[i:i + step] for i in range(0, len(cross), step)]

    # ------------------------------------------------ ActionHead (vla_config.ActionHead)

    type: ClassVar[str] = DIT
    # Nothing follows the prefix: the blocks attend to the prefix features, not its K/V.
    suffix_rows: ClassVar[int] = 0

    @property
    def action_lanes(self) -> int:
        return self.action_dim

    def prefix_kv_layers(self) -> list[int]:
        """The DiT reads the prefix hidden state, not the backbone's K/V caches."""
        return []

    def graphs(self) -> list[tuple[str, int, int]]:
        """(LayerID part, first layer or block, end) of every graph, in execution order.

        A kv_producer graph spans its first to its last cross-attention block."""
        graphs = [("context_layer", 0, self.context_layers)] if self.has_context else []
        graphs += [(KV_PRODUCER_LAYER, group[0], group[-1] + 1) for group in self.kv_groups()]
        graphs += [("state_encoder", 0, 1), ("action_encoder", 0, 1)]
        graphs += [("dit_block", first, first + count) for first, count in self.block_ranges()]
        return graphs + [("action_decoder", 0, 1)]

    def layer_ids(self) -> list[LayerID]:
        return [LayerID(part, first) for part, first, _ in self.graphs()]

    def part_layers(self) -> dict[str, list[list[int]]]:
        layers: dict[str, list[list[int]]] = {}
        for part, first, end in self.graphs():
            layers.setdefault(ACTION_HEAD_PARTS[part], []).append([first, end])
        return layers

    def to_json(self) -> dict[str, Any]:
        document = {"type": self.type, **asdict(self)}
        document["block_sources"] = list(self.block_sources)
        document["graphs"] = [[ACTION_HEAD_PARTS[part], first, end] for part, first, end in self.graphs()]
        return document

    @staticmethod
    def from_fields(fields: dict[str, Any]) -> "DitHeadConfig":
        """The head from a family's head fields ("type" is "dit")."""
        fields = dict(fields)
        if fields.pop("type", DIT) != DIT:
            raise ValueError(f"Not a DiT head: {fields}")
        fields["block_sources"] = tuple(fields["block_sources"])
        return DitHeadConfig(**fields)


def _float(value: np.ndarray | tuple) -> np.ndarray:
    """Return a source tensor in FP32, dequantizing (scales, weights[, group size])."""
    if not isinstance(value, tuple):
        return np.asarray(value, dtype=np.float32)
    scales, weights, *rest = value
    weights = np.asarray(weights).astype(np.float32)
    scales = np.asarray(scales, dtype=np.float32).reshape(weights.shape[0], -1)
    group = rest[0] if rest and rest[0] else weights.shape[1] // scales.shape[1]
    return weights * np.repeat(scales, group, axis=1)[:, :weights.shape[1]]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def integrator_times(cfg: DitHeadConfig) -> np.ndarray:
    """Euler schedule of a DiT head: noise at t = 0, t_k = k / N, dt = +1 / N (FP32 [N])."""
    return euler_times(cfg.num_steps, 0.0, 1.0 / cfg.num_steps)


def timestep_bucket(cfg: DitHeadConfig, step: int) -> int:
    """Discretized time of a denoising step, computed as the reference does: int(k / N * buckets).

    Deriving it from the FP32 schedule instead could move a boundary value to another bucket.
    """
    return int(step / float(cfg.num_steps) * cfg.timestep_buckets)


def step_tables(
    cfg: DitHeadConfig, parameter: Callable[[str], np.ndarray | tuple]
) -> dict[str, np.ndarray]:
    """Fold everything that depends only on the denoising step, in FP32 (row = step).

    Returns:
        "ada_{first:02d}" per dit_block graph: [steps, count x 2 x width] holding (1 + scale, shift)
            of each block's AdaLN; "out_modulation": [steps, 2 x width] holding (1 + scale, shift)
            of the final norm; "action_bias": [steps, width], the action encoder's time term.
    """
    p = lambda name: _float(parameter(name)).astype(np.float64)
    width, half = cfg.width, cfg.timestep_channels // 2
    w2 = p(f"{ACTION_ENCODER}.W2.W")[cfg.embodiment]
    if w2.shape != (2 * width, width):
        raise ValueError(f"{ACTION_ENCODER}.W2 has shape {w2.shape}; expected {(2 * width, width)}")
    t = np.array([timestep_bucket(cfg, step) for step in range(cfg.num_steps)], np.float64)
    # diffusers Timesteps(flip_sin_to_cos=True, downscale_freq_shift=1), then the timestep MLP;
    # every row below is one step, every weight is loaded once.
    sin, cos = np.split(sinusoidal_embedding(t, 2 * half, 2 * math.pi, 2e4 * math.pi), 2, axis=1)
    linear = lambda name, x: x @ p(f"{name}.weight").T + p(f"{name}.bias")
    hidden = linear(f"{TIMESTEP}.linear_1", np.concatenate([cos, sin], axis=1))
    conditioning = _silu(linear(f"{TIMESTEP}.linear_2", _silu(hidden)))  # [steps, width]
    ada = {}
    for first, count in cfg.block_ranges():
        rows = []
        for block in range(first, first + count):
            scale, shift = np.split(linear(f"{BLOCK.format(block)}.norm1.linear", conditioning), 2, axis=1)
            rows += [1.0 + scale, shift]
        ada[first] = np.concatenate(rows, axis=1)
    shift, scale = np.split(linear(f"{OUTPUT}.proj_out_1", conditioning), 2, axis=1)
    out_modulation = np.concatenate([1.0 + scale, shift], axis=1)
    # Action encoder W2 acts on [action embedding; sinusoid(t)]; the second half is a table.
    # Its sinusoid uses frequencies 10000^(-k / (width / 2)), k < width / 2.
    max_period = 2 * math.pi * 1e4 ** (1 - 2 / width)
    action_bias = sinusoidal_embedding(t, width, 2 * math.pi, max_period) @ w2[width:]
    tables = {f"ada_{first:02d}": rows for first, rows in ada.items()}
    tables["out_modulation"] = out_modulation
    tables["action_bias"] = action_bias
    return {name: value.astype(np.float32) for name, value in tables.items()}


def _category_linear(
    graph: ModelGraph, name: str, data: Node, embodiment: int, rows: slice = slice(None)
) -> Node:
    """Project with one embodiment's [in, out] weights of a category-specific linear."""
    return graph.linear(
        name, data, src_weight_name=f"{name}.W", src_bias_name=f"{name}.b", reshape_str=None,
        weight_process_func=lambda w: np.ascontiguousarray(w[embodiment, rows].T)[:, :, None, None],
        bias_process_func=lambda b: b[embodiment],
    )


def _norm(graph: ModelGraph, name: str, data: Node, epsilon: float) -> Node:
    """LayerNorm, affine when the source holds its weight."""
    affine = graph.model.check_hf_param(f"{name}.weight")
    return graph.layer_norm(name, data, epsilon=epsilon, affine=affine)


def transformer_block(
    graph: ModelGraph,
    name: str,
    data: Node,
    *,
    num_heads: int,
    epsilon: float,
    activation: str,
    modulation: tuple[Node, Node] | None = None,
    keys: Node | None = None,
    values: Node | None = None,
    mask: Node | None = None,
) -> Node:
    """One pre-norm block: [AdaLN-modulated] norm, self- or cross-attention, norm, MLP.

    Cross-attention takes headed [1, heads, keys, head_dim] keys and values.
    """
    head_dim = tensor_type(data).shape[-1] // num_heads
    hidden = _norm(graph, f"{name}.norm1", data, epsilon)
    if modulation is not None:
        hidden = graph.add(graph.mul(hidden, modulation[0]), modulation[1])
    attention = f"{name}.attn1"
    query = graph.split_heads(
        graph.linear(f"{attention}.to_q", hidden, scale=head_dim ** -0.5), num_heads
    )
    if keys is None:
        keys = graph.split_heads(graph.linear(f"{attention}.to_k", hidden), num_heads)
        values = graph.split_heads(graph.linear(f"{attention}.to_v", hidden), num_heads)
    context = graph.attention(query, keys, values, mask=mask)
    data = graph.add(data, graph.linear(f"{attention}.to_out.0", graph.merge_heads(context)))
    hidden = _norm(graph, f"{name}.norm3", data, epsilon)
    return graph.mlp(
        f"{name}.ff", hidden, activation, projections=("net.0.proj", "net.2"), residual=data
    )


def _block_linears(name: str, cross: bool) -> list[str]:
    """Linears of one transformer block (a cross-attention block's K/V are produced elsewhere)."""
    projections = ["to_q", "to_out.0"] if cross else ["to_q", "to_k", "to_v", "to_out.0"]
    return [f"{name}.attn1.{p}" for p in projections] + [f"{name}.ff.net.0.proj", f"{name}.ff.net.2"]


@dataclass
class DitPartModel(ActionHeadPart):
    """One compiled graph of a DiT head (cfg is the DitHeadConfig).

    Attributes:
        prefix_tokens: Padded backbone feature rows (cross-attention keys).
        first: First layer or block of this graph; the hook's index.
        count: Layers or blocks in this graph.
    """

    prefix_tokens: int
    first: int = 0
    count: int = 1

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, self.first)

    def linears(self) -> list[str]:
        """Canonical modules of the linears compiled into this graph. Embodiment-specific
        (category) projections are not listed: they are never pre-quantized."""
        return []

    def build(self, graph: ModelGraph) -> list[Node]:
        """Return the output nodes in outputs() order."""
        raise NotImplementedError

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        """Build and finish this part's graph; ports follow inputs() and outputs()."""
        specs = {port: shape for port, (shape, _) in self.inputs().items()}
        graph = ModelGraph(self, specs, quantizable)
        outputs = self.build(graph)
        if len(outputs) != len(self.outputs()):
            raise RuntimeError(
                f"{self.model_name}: built {len(outputs)} outputs for {list(self.outputs())}"
            )
        graph.finish(outputs)
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.finished_graph(quantizable).save()

    def _mask_shape(self) -> tuple[int, ...]:
        return (1, 1, 1, self.prefix_tokens)

    def _headed_shape(self) -> tuple[int, ...]:
        return (1, self.cfg.num_heads, self.prefix_tokens, self.cfg.head_dim)


@dataclass
class DitContextModel(DitPartModel):
    """Optional LayerNorm and self-attention layers over the backbone features."""

    PART: ClassVar[str] = "context_layer"
    PHASE: ClassVar[str] = "request"

    def inputs(self):
        features = (1, 1, self.prefix_tokens, self.cfg.context_width)
        ports = {"features": (features, Bind.PREFIX_HIDDEN)}
        if self.count:
            ports["mask_valid"] = (self._mask_shape(), Bind.mask(PrefixTokenMask.VALID))
        return ports

    def outputs(self):
        return {"context": CONTEXT}

    def output_shapes(self):
        return [(1, 1, self.prefix_tokens, self.cfg.context_width)]

    def linears(self):
        layers = range(self.first, self.first + self.count)
        return [name for i in layers for name in _block_linears(CONTEXT_LAYER.format(i), cross=False)]

    def build(self, graph):
        cfg, data = self.cfg, graph.inputs["features"]
        # Every context layer reads the mask: read the input once (ModelGraph.read_once).
        mask = graph.read_once(graph.inputs["mask_valid"]) if self.count else None
        if self.first == 0 and cfg.backbone_norm:
            data = graph.rms_norm(BACKBONE_NORM, data, epsilon=cfg.backbone_norm_eps)
        if self.first == 0 and cfg.context_norm:
            data = graph.layer_norm(CONTEXT_NORM, data, epsilon=cfg.context_norm_eps)
        for layer in range(self.first, self.first + self.count):
            data = transformer_block(
                graph, CONTEXT_LAYER.format(layer), data, num_heads=cfg.context_heads,
                epsilon=cfg.context_norm_eps, activation=cfg.ff_activation,
                mask=mask,
            )
        return [data]


@dataclass
class DitBlocksModel(DitPartModel):
    """DiT blocks [first, first + count) with per-step AdaLN modulation from a table."""

    PART: ClassVar[str] = "dit_block"
    PHASE: ClassVar[str] = "step"

    def _cross(self) -> list[int]:
        return [b for b in range(self.first, self.first + self.count) if self.cfg.block_sources[b]]

    def _masks(self) -> list[str]:
        return sorted({self.cfg.block_sources[b] for b in self._cross()})

    def inputs(self):
        cfg = self.cfg
        ports = {
            "hidden": ((1, 1, cfg.tokens, cfg.width), _hidden(self.first)),
            "ada": ((1, 1, 1, 2 * cfg.width * self.count), Bind.table(f"ada_{self.first:02d}")),
        }
        for b in self._cross():
            ports[f"k_{b:02d}"] = (self._headed_shape(), _key(b))
            ports[f"v_{b:02d}"] = (self._headed_shape(), _value(b))
        for source in self._masks():
            ports[f"mask_{source}"] = (self._mask_shape(), Bind.mask(source))
        return ports

    def outputs(self):
        return {"hidden": _hidden(self.first + self.count)}

    def output_shapes(self):
        return [(1, 1, self.cfg.tokens, self.cfg.width)]

    def linears(self):
        blocks = range(self.first, self.first + self.count)
        return [name for b in blocks
                for name in _block_linears(BLOCK.format(b), self.cfg.block_sources[b] is not None)]

    def build(self, graph):
        cfg, data = self.cfg, graph.inputs["hidden"]
        # Each block slices the modulation table twice and every cross block reads its source's
        # mask: read those inputs once (ModelGraph.read_once).
        ada = graph.read_once(graph.inputs["ada"])
        masks = {name: graph.read_once(graph.inputs[name]) for name in graph.inputs if name.startswith("mask_")}
        width = cfg.width
        for j, block in enumerate(range(self.first, self.first + self.count)):
            offset = 2 * width * j
            modulation = (
                graph.slice(ada, start=offset, stop=offset + width, axis=3),
                graph.slice(ada, start=offset + width, stop=offset + 2 * width, axis=3),
            )
            source = cfg.block_sources[block]
            cross = {}
            if source is not None:
                cross = {
                    "keys": graph.inputs[f"k_{block:02d}"],
                    "values": graph.inputs[f"v_{block:02d}"],
                    "mask": masks[f"mask_{source}"],
                }
            data = transformer_block(
                graph, BLOCK.format(block), data, num_heads=cfg.num_heads, epsilon=cfg.norm_eps,
                activation=cfg.ff_activation, modulation=modulation, **cross,
            )
        return [data]


@dataclass
class DitStateEncoderModel(DitPartModel):
    """Embodiment-specific MLP: padded state -> one state token."""

    PART: ClassVar[str] = "state_encoder"
    PHASE: ClassVar[str] = "request"

    def inputs(self):
        return {"state": ((1, 1, 1, self.cfg.state_dim), Bind.STATE)}

    def outputs(self):
        return {"state_features": STATE_FEATURES}

    def output_shapes(self):
        return [(1, 1, 1, self.cfg.width)]

    def build(self, graph):
        e = self.cfg.embodiment
        hidden = graph.relu(_category_linear(graph, f"{STATE_ENCODER}.layer1", graph.inputs["state"], e))
        return [_category_linear(graph, f"{STATE_ENCODER}.layer2", hidden, e)]


@dataclass
class DitActionEncoderModel(DitPartModel):
    """Noisy actions -> action tokens, joined after the state token."""

    PART: ClassVar[str] = "action_encoder"
    PHASE: ClassVar[str] = "step"

    def inputs(self):
        cfg = self.cfg
        return {
            "actions": ((1, 1, cfg.horizon, cfg.action_dim), Bind.ACTIONS),
            "action_bias": ((1, 1, 1, cfg.width), Bind.table("action_bias")),
            "state_features": ((1, 1, 1, cfg.width), STATE_FEATURES),
        }

    def outputs(self):
        return {"hidden": _hidden(0)}

    def output_shapes(self):
        return [(1, 1, self.cfg.tokens, self.cfg.width)]

    def build(self, graph):
        cfg, e = self.cfg, self.cfg.embodiment
        hidden = _category_linear(graph, f"{ACTION_ENCODER}.W1", graph.inputs["actions"], e)
        # The time half of W2 is folded into the action_bias table.
        hidden = _category_linear(graph, f"{ACTION_ENCODER}.W2", hidden, e, slice(0, cfg.width))
        hidden = graph.activation(graph.add(hidden, graph.inputs["action_bias"]), "silu")
        hidden = _category_linear(graph, f"{ACTION_ENCODER}.W3", hidden, e)
        if cfg.position_embedding:
            positions = _float(graph.parameter(POSITION_EMBEDDING))[:cfg.horizon]
            hidden = graph.add(hidden, graph.constant(positions.reshape(1, 1, cfg.horizon, cfg.width)))
        return [graph.concat([graph.inputs["state_features"], hidden], axis=2)]


@dataclass
class DitActionDecoderModel(DitPartModel):
    """Final modulated norm, output projection and embodiment MLP over the action tokens."""

    PART: ClassVar[str] = "action_decoder"
    PHASE: ClassVar[str] = "step"

    def inputs(self):
        cfg = self.cfg
        return {
            "hidden": ((1, 1, cfg.tokens, cfg.width), _hidden(cfg.num_blocks)),
            "out_modulation": ((1, 1, 1, 2 * cfg.width), Bind.table("out_modulation")),
        }

    def outputs(self):
        return {"velocity": Bind.VELOCITY}

    def output_shapes(self):
        return [(1, 1, self.cfg.horizon, self.cfg.action_dim)]

    def linears(self):
        return [f"{OUTPUT}.proj_out_2"]

    def build(self, graph):
        cfg, e = self.cfg, self.cfg.embodiment
        # Every operation below is per token, so the state token is dropped first.
        hidden = graph.slice(graph.inputs["hidden"], start=1, stop=cfg.tokens, axis=2)
        hidden = graph.layer_norm(None, hidden, epsilon=cfg.out_norm_eps, affine=False)
        modulation = graph.inputs["out_modulation"]
        hidden = graph.add(
            graph.mul(hidden, graph.slice(modulation, start=0, stop=cfg.width, axis=3)),
            graph.slice(modulation, start=cfg.width, stop=2 * cfg.width, axis=3),
        )
        hidden = graph.linear(f"{OUTPUT}.proj_out_2", hidden)
        hidden = graph.relu(_category_linear(graph, f"{ACTION_DECODER}.layer1", hidden, e))
        return [_category_linear(graph, f"{ACTION_DECODER}.layer2", hidden, e)]


_PART_MODELS: dict[str, type[DitPartModel]] = {
    cls.PART: cls for cls in (
        DitContextModel, DitStateEncoderModel, DitActionEncoderModel, DitBlocksModel,
        DitActionDecoderModel,
    )
}


def dit_kv_producer(
    cfg: DitHeadConfig, model_name: str, prefix_tokens: int, blocks: list[int], **model_kwargs
) -> KvProducerModel:
    """Keys and values of the cross-attention blocks ``blocks``, from the context features
    (the prefix hidden state without context layers)."""
    # Deferred design (K/V rows per source): every producer emits K/V for all prefix rows,
    # and a block's mask hides the other source's rows, so a text block attends the whole
    # prefix to see about 70 text rows and an image block to see 176 image rows. A producer
    # per source could take only its source's rows (one row range once the family lays out
    # each source contiguously), giving shorter K/V and cheaper cross-attention in every
    # step; each block's mask would then cover only its own source's padding rows.
    source = CONTEXT if cfg.has_context else Bind.PREFIX_HIDDEN
    projections = [
        KvProjection(
            key_source=source, value_source=source,
            key_linear=f"{BLOCK.format(b)}.attn1.to_k", value_linear=f"{BLOCK.format(b)}.attn1.to_v",
            key_output=_key(b), value_output=_value(b),
        )
        for b in blocks
    ]
    return KvProducerModel(
        cfg, f"{model_name}_{KV_PRODUCER_LAYER}{blocks[0]:02d}", projections=projections,
        source_shape=(1, 1, prefix_tokens, cfg.context_width), num_heads=cfg.num_heads,
        head_dim=cfg.head_dim, first=blocks[0], **model_kwargs,
    )


def dit_parts(
    cfg: DitHeadConfig, model_name: str, prefix_tokens: int, **model_kwargs
) -> list[DitPartModel | KvProducerModel]:
    """All graphs of a DiT head in execution order; model_kwargs go to BaseModel."""
    if prefix_tokens <= 0:
        raise ValueError(f"prefix_tokens must be positive; got {prefix_tokens}")
    groups = {group[0]: group for group in cfg.kv_groups()}
    parts: list[DitPartModel | KvProducerModel] = []
    for part, first, end in cfg.graphs():
        if part == KV_PRODUCER_LAYER:
            parts.append(dit_kv_producer(cfg, model_name, prefix_tokens, groups[first], **model_kwargs))
            continue
        suffix = f"{first:02d}" if part == "dit_block" else ""
        parts.append(_PART_MODELS[part](cfg, f"{model_name}_{part}{suffix}", prefix_tokens, first, end - first,
                                        **model_kwargs))
    return parts


def head_parts(vla: VlaConfig, model_name: str, **model_kwargs) -> list[DitPartModel | KvProducerModel]:
    """heads.HeadType.parts: the head's graphs over the compiled prefix width."""
    return dit_parts(vla.head, model_name, vla.prefix.tokens, **model_kwargs)


def head_tables(vla: VlaConfig, tables: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """heads.HeadType.tables: the family's tables already are one table per reading port."""
    expected = set(step_tables_names(vla.head))
    if set(tables) != expected:
        raise ValueError(f"DiT step tables {sorted(tables)}; expected {sorted(expected)}")
    return tables


def step_tables_names(cfg: DitHeadConfig) -> list[str]:
    """Names of the tables step_tables() returns."""
    return [f"ada_{first:02d}" for first, _ in cfg.block_ranges()] + ["out_modulation", "action_bias"]
