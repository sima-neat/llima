"""The memory encoder: rows of a prefix's embeds segment from the events of an episode so far.

A policy with event memory keeps the actions it executed and cuts them into events (segments
between the moments the motion changed; episode_events states the rule). Each event gives
``tokens`` prefix rows: a temporal convolution over its action segment, pooled over the segment,
becomes one query; learned offsets make ``tokens`` queries of it, which cross-attend to the vision
features of the frames at the segment's two ends. An age embedding (how many events ago) is added
last. In the prefix the block is the P rows of a lead text (the prompt) followed by the events'
rows. One request-phase graph writes the whole slot at its static place (a prefix writer):

    segments [1, E, L, A] -> conv(3) GELU conv(3) GELU ─ pool [E, E·L] ─ head ─ LayerNorm
        ─ repeat to E·Q rows + offsets = queries
    anchors [E·2K, d'] ─ [patch_proj] ─┐
    queries ─ (LayerNorm ─ multi-head attention under mask ─ + ─ LayerNorm, MLP ─ +)* ─ LayerNorm
        = content [E·Q, d]
    rows [P + E·Q, d] = gate ⊙ [0 (P rows); content] + slot

The n events of a request fill the LAST n event slots (oldest first), so the block (prompt and
events) is the last P + Q·n rows of the slot and its valid rows end where the slot ends. The
additive slot input carries the age rows on the events' rows and the prompt's embedding rows on
the P rows before them; the gate keeps the encoder's own rows only on the events' rows. Every
operator is a plain convolution, linear, matmul, LayerNorm, softmax, GELU, multiply or add. The
host builds the six inputs (memory_inputs, the single statement of their construction); the rows
before the block are masked when the prefix is assembled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.action.checkpoint import float_param
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.action.vla_config import MEMORY_ENCODER_LAYER, Bind
from sima_lmm.model.base import LayerConfiguration, TensorTessellateParameters
from sima_lmm.model.model_graph import ModelGraph

# Input ports (each binds input:<port>) and the host tables (npy_files/<name>.npy): the age
# embedding [max_age, d] and the prompt's embedding rows [P, d].
MEMORY_INPUTS = ("memory_segments", "memory_pool", "memory_anchors", "memory_mask", "memory_slot", "memory_gate")
MEMORY_AGE_TABLE = "memory_age_embedding"
MEMORY_PROMPT_TABLE = "memory_prompt_embedding"
# The convolutions' kernel width (padding 1 on both sides, as Conv1d(kernel_size=3, padding=1)).
CONV_KERNEL = 3


@dataclass(frozen=True)
class MemoryEncoderSpec:
    """What a family tells the compiler about its memory encoder (canonical module names).

    The modules under ``segment``: ``conv.0`` and ``conv.2`` (Conv1d, kernel 3, padding 1, weight
    [out, in, 3]), ``head`` (Linear), ``query_norm`` (LayerNorm), ``token_offsets`` (tensor
    [tokens, width]), ``age_embedding`` (table [max_age, width]). Under ``attention``: an optional
    ``patch_proj`` (Linear), per layer i ``layers.i.q_norm``, ``layers.i.kv_norm`` (LayerNorm),
    ``layers.i.attn.qkv_proj`` (the fused [3·width, width] input projection with its bias),
    ``layers.i.attn.o_proj``, ``layers.i.mlp.0`` (LayerNorm), ``layers.i.mlp.1`` and
    ``layers.i.mlp.4`` (Linear, GELU between), and ``out_norm`` (LayerNorm).

    Attributes:
        segment: Module of the action-segment encoder.
        attention: Module of the cross-attention.
        events: Event slots E.
        tokens: Rows per event Q.
        segment_rows: Rows L of one event's slot in memory_segments: at least the longest
            segment plus one (the convolutions read one row past the segment's end).
        anchor_rows: Feature rows K of one anchor frame.
        anchor_width: Width of an anchor feature row.
        action_dim: Values per executed action A.
        heads: Attention heads.
        layers: Cross-attention layers.
        patch_proj: The anchors are projected to the width first (patch_proj exists).
        norm_epsilon: Every LayerNorm's epsilon.
        prompt: Token ids of the block's lead text (P rows before the events' rows).
        embedding: Canonical name of the token embedding table the prompt's rows come from
            (needed with a prompt).
    """
    segment: str
    attention: str
    events: int
    tokens: int
    segment_rows: int
    anchor_rows: int
    anchor_width: int
    action_dim: int
    heads: int
    layers: int = 1
    patch_proj: bool = False
    norm_epsilon: float = 1e-5
    prompt: tuple[int, ...] = ()
    embedding: str = ""

    def __post_init__(self):
        sizes = (self.events, self.tokens, self.segment_rows, self.anchor_rows, self.anchor_width, self.action_dim,
                 self.heads, self.layers)
        if min(sizes) <= 0:
            raise ValueError(f"A memory encoder needs positive sizes, got {sizes}")
        if self.segment_rows < 2:
            raise ValueError("An event slot needs at least two rows (a segment and the row after it)")
        if self.prompt and not self.embedding:
            raise ValueError("A memory prompt needs the embedding table its rows come from")

    @property
    def prompt_rows(self) -> int:
        """P: rows of the block's lead text."""
        return len(self.prompt)

    @property
    def event_rows(self) -> int:
        """E·Q: rows of the event slots."""
        return self.events * self.tokens

    @property
    def rows(self) -> int:
        """Prefix rows written (the slot): P + E·Q."""
        return self.prompt_rows + self.event_rows

    def valid_rows(self, events: int) -> int:
        """The block's rows with ``events`` events, counted from the end of the slot (0 without events)."""
        if not 0 <= events <= self.events:
            raise ValueError(f"{events} events; the encoder has {self.events} slots")
        return self.prompt_rows + self.tokens * events if events else 0

    @property
    def keys(self) -> int:
        """Anchor rows: E·2K (start frame, then end frame, per event)."""
        return self.events * 2 * self.anchor_rows

    def layer(self, i: int) -> str:
        return f"{self.attention}.layers.{i}"

    def linears(self) -> list[str]:
        names = [f"{self.segment}.head"] + ([f"{self.attention}.patch_proj"] if self.patch_proj else [])
        for i in range(self.layers):
            layer = self.layer(i)
            names += [f"{layer}.attn.qkv_proj", f"{layer}.attn.o_proj", f"{layer}.mlp.1", f"{layer}.mlp.4"]
        return names


def memory_input_shapes(spec: MemoryEncoderSpec, width: int) -> dict[str, tuple[int, ...]]:
    """Shapes of the six inputs, in graph input order."""
    return {
        "memory_segments": (1, spec.events, spec.segment_rows, spec.action_dim),
        "memory_pool": (1, 1, spec.events, spec.events * spec.segment_rows),
        "memory_anchors": (1, 1, spec.keys, spec.anchor_width),
        "memory_mask": (1, 1, spec.event_rows, spec.keys),
        "memory_slot": (1, 1, spec.rows, width),
        "memory_gate": (1, 1, spec.rows, 1),
    }


@dataclass(frozen=True)
class MemoryEvent:
    """One event as the host has it.

    Attributes:
        actions: The executed rows of its segment, start..end inclusive, [length, A] (model
            coordinates).
        start: Vision features of the frame at the segment's start [K, d'].
        end: Vision features of the frame at the segment's end [K, d'].
    """
    actions: np.ndarray
    start: np.ndarray
    end: np.ndarray


def memory_inputs(spec: MemoryEncoderSpec, events: Sequence[MemoryEvent], age_table: np.ndarray,
                  prompt_rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """The six float32 inputs of one request from its events, oldest first (at most E).

    With n events, event k (k < n) fills slot j = E - n + k (the last n slots):
      - memory_segments[0, j, :len]: its action rows; every other row is zero.
      - memory_pool[0, 0, j, j·L : j·L + len] = 1/len (the mean over the segment's rows).
      - memory_anchors[0, 0, j·2K : j·2K + K] = start features, the next K rows the end features.
      - memory_mask[0, 0, j·Q : (j+1)·Q] is 0 on the slot's own 2K anchor rows and float32 min on
        every other column.
      - memory_slot rows P + j·Q .. P + j·Q + Q - 1 = age_table[min(n - 1 - k, max_age - 1)]
        (0 = newest); its P rows just before the first event's rows (P + (E - n)·Q - P ..) are
        the prompt's embedding rows ``prompt_rows`` [P, d].
      - memory_gate is 1 on the events' rows, else 0.
    A slot without an event is zero everywhere except its mask, which keeps its first anchor row
    open so the attention stays finite. Without events every input is zero but the masks and
    nothing of the slot is valid (spec.valid_rows).
    """
    count = len(events)
    if count > spec.events:
        raise ValueError(f"{count} events; the encoder has {spec.events} slots")
    age_table = np.asarray(age_table, np.float32)
    width = age_table.shape[1]
    if spec.prompt_rows:
        if prompt_rows is None:
            raise ValueError(f"The memory block starts with {spec.prompt_rows} prompt rows; give their embedding")
        prompt_rows = np.asarray(prompt_rows, np.float32).reshape(spec.prompt_rows, width)
    shapes = memory_input_shapes(spec, width)
    inputs = {name: np.zeros(shape, np.float32) for name, shape in shapes.items()}
    lowest = np.finfo(np.float32).min
    inputs["memory_mask"][:] = lowest
    rows, two, first = spec.segment_rows, 2 * spec.anchor_rows, spec.events - count
    for j in range(spec.events):
        queries = slice(j * spec.tokens, (j + 1) * spec.tokens)
        if j < first:
            inputs["memory_mask"][0, 0, queries, j * two] = 0
            continue
        k = j - first
        event = events[k]
        actions = np.asarray(event.actions, np.float32).reshape(-1, spec.action_dim)
        length = actions.shape[0]
        if not 0 < length < rows:
            raise ValueError(f"Event {k} has {length} steps; the encoder takes 1..{rows - 1}")
        inputs["memory_segments"][0, j, :length] = actions
        inputs["memory_pool"][0, 0, j, j * rows:j * rows + length] = np.float32(1) / np.float32(length)
        for end, features in enumerate((event.start, event.end)):
            features = np.asarray(features, np.float32).reshape(spec.anchor_rows, spec.anchor_width)
            begin = j * two + end * spec.anchor_rows
            inputs["memory_anchors"][0, 0, begin:begin + spec.anchor_rows] = features
        inputs["memory_mask"][0, 0, queries, j * two:(j + 1) * two] = 0
        slot = slice(spec.prompt_rows + j * spec.tokens, spec.prompt_rows + (j + 1) * spec.tokens)
        inputs["memory_slot"][0, 0, slot] = age_table[min(count - 1 - k, age_table.shape[0] - 1)]
        inputs["memory_gate"][0, 0, slot] = 1
    if count and spec.prompt_rows:
        lead = spec.prompt_rows + first * spec.tokens
        inputs["memory_slot"][0, 0, lead - spec.prompt_rows:lead] = prompt_rows
    return inputs


@dataclass
class EventMemoryEncoderModel(ActionHeadPart):
    """The six memory inputs -> the rows of the embeds segment [1, 1, P + E·Q, width].

    Attributes:
        spec: The family's MemoryEncoderSpec.
        width: Backbone hidden width.
        row: The embeds segment's first row in the prefix.
    """
    spec: MemoryEncoderSpec = field(kw_only=True)
    width: int = field(kw_only=True)
    row: int = field(kw_only=True)

    PART: ClassVar[str] = MEMORY_ENCODER_LAYER
    PHASE: ClassVar[str] = "request"

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, 0)

    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        return {name: (shape, f"input:{name}") for name, shape in memory_input_shapes(self.spec, self.width).items()}

    def outputs(self) -> dict[str, str]:
        return {"rows": Bind.INPUT_EMBEDS}

    def begins(self) -> dict[str, int]:
        """The rows start at the embeds segment's row of the prefix input."""
        return {"rows": self.row}

    def output_shapes(self) -> list[tuple[int, ...]]:
        return [(1, 1, self.spec.rows, self.width)]

    def linears(self) -> list[str]:
        return self.spec.linears()

    def host_tables(self) -> dict[str, np.ndarray]:
        """Tables the host reads to build the inputs (npy_files/<name>.npy)."""
        tables = {MEMORY_AGE_TABLE: np.asarray(
            float_param(self.hf_model, f"{self.spec.segment}.age_embedding.weight"), np.float32)}
        if self.spec.prompt:
            tables[MEMORY_PROMPT_TABLE] = prompt_embedding(lambda name: float_param(self.hf_model, name), self.spec)
        return tables

    def _layer_norm(self, graph: ModelGraph, name: str, data):
        return graph.layer_norm(name, data, epsilon=self.spec.norm_epsilon,
                                affine=self.hf_model.param_exists(f"{name}.weight"))

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        spec, width = self.spec, self.width
        graph = ModelGraph(self, {port: shape for port, (shape, _) in self.inputs().items()}, quantizable)
        hidden = graph.inputs["memory_segments"]
        for name in ("conv.0", "conv.2"):
            hidden = graph.activation(graph.conv(f"{spec.segment}.{name}", hidden, padding=((0, 0), (1, 1))), "gelu")
        channels = int(hidden_channels(self.hf_model, spec))
        hidden = graph.reshape(hidden, [1, 1, spec.events * spec.segment_rows, channels])
        pooled = graph.matmul(graph.inputs["memory_pool"], hidden)
        query = self._layer_norm(graph, f"{spec.segment}.query_norm", graph.linear(f"{spec.segment}.head", pooled))
        repeat = np.kron(np.eye(spec.events, dtype=np.float32), np.ones((spec.tokens, 1), np.float32))
        query = graph.matmul(graph.constant(repeat[None, None]), query)
        offsets = np.asarray(float_param(self.hf_model, f"{spec.segment}.token_offsets"), np.float32)
        x = graph.add(query, graph.constant(np.tile(offsets.reshape(spec.tokens, width), (spec.events, 1))[None, None]))
        anchors = graph.inputs["memory_anchors"]
        if spec.patch_proj:
            anchors = graph.linear(f"{spec.attention}.patch_proj", anchors)
        mask = graph.read_once(graph.inputs["memory_mask"]) if spec.layers > 1 else graph.inputs["memory_mask"]
        head_dim = width // spec.heads
        for i in range(spec.layers):
            layer = spec.layer(i)
            queries = self._layer_norm(graph, f"{layer}.q_norm", x)
            keys = self._layer_norm(graph, f"{layer}.kv_norm", anchors)

            def project(name, data, scale=1.0):
                return graph.split_heads(graph.linear(f"{layer}.attn.{name}", data, scale=scale, q_size=width,
                                                      kv_size=width), spec.heads)

            context = graph.attention(project("q_proj", queries, head_dim ** -0.5), project("k_proj", keys),
                                      project("v_proj", keys), mask=mask)
            x = graph.add(x, graph.linear(f"{layer}.attn.o_proj", graph.merge_heads(context)))
            mlp = self._layer_norm(graph, f"{layer}.mlp.0", x)
            mlp = graph.linear(f"{layer}.mlp.4", graph.activation(graph.linear(f"{layer}.mlp.1", mlp), "gelu"))
            x = graph.add(x, mlp)
        x = self._layer_norm(graph, f"{spec.attention}.out_norm", x)
        if spec.prompt_rows:
            x = graph.concat([graph.constant(np.zeros((1, 1, spec.prompt_rows, width), np.float32)), x], axis=2)
        graph.finish([graph.add(graph.mul(x, graph.inputs["memory_gate"]), graph.inputs["memory_slot"])])
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.finished_graph(quantizable).save()

    def get_mla_input_tessellate_params(self) -> dict[int, TensorTessellateParameters]:
        return {}


def prompt_embedding(params: Callable[[str], np.ndarray], spec: MemoryEncoderSpec) -> np.ndarray:
    """The prompt's embedding rows [P, d] (float32) from the embedding table."""
    table = params(spec.embedding)
    return np.asarray(np.asarray(table)[np.asarray(spec.prompt, np.int64)], np.float32)


def hidden_channels(hf_model, spec: MemoryEncoderSpec) -> int:
    """Output channels of the convolutions."""
    return int(np.shape(float_param(hf_model, f"{spec.segment}.conv.2.weight"))[0])


def memory_encoder_reference(params: Callable[[str], np.ndarray], spec: MemoryEncoderSpec,
                             inputs: dict[str, np.ndarray]) -> np.ndarray:
    """The graph's math in FP64 NumPy from canonical tensors (``params(name)``) and the six
    inputs: rows [P + E·Q, width]. Used by tests and float references."""
    def p(name):
        return np.asarray(params(name), np.float64)

    def linear(name, x):
        y = x @ p(f"{name}.weight").T
        try:
            return y + p(f"{name}.bias")
        except KeyError:
            return y

    def layer_norm(name, x):
        y = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + spec.norm_epsilon)
        try:
            return y * p(f"{name}.weight") + p(f"{name}.bias")
        except KeyError:
            return y

    def gelu(x):
        from math import erf, sqrt
        return 0.5 * x * (1 + np.vectorize(erf)(x / sqrt(2)))

    def conv(name, x):  # x [E, L, C]; Conv1d(kernel 3, padding 1) per event
        weight = p(f"{name}.weight")  # [out, in, 3]
        padded = np.pad(x, ((0, 0), (1, 1), (0, 0)))
        y = sum(padded[:, j:j + x.shape[1]] @ weight[:, :, j].T for j in range(CONV_KERNEL))
        return y + p(f"{name}.bias")

    x = np.asarray(inputs["memory_segments"], np.float64)[0]
    for name in ("conv.0", "conv.2"):
        x = gelu(conv(f"{spec.segment}.{name}", x))
    pooled = np.asarray(inputs["memory_pool"], np.float64)[0, 0] @ x.reshape(spec.events * spec.segment_rows, -1)
    query = layer_norm(f"{spec.segment}.query_norm", linear(f"{spec.segment}.head", pooled))
    width = query.shape[1]
    x = np.repeat(query, spec.tokens, axis=0) + np.tile(p(f"{spec.segment}.token_offsets"), (spec.events, 1))
    anchors = np.asarray(inputs["memory_anchors"], np.float64)[0, 0]
    if spec.patch_proj:
        anchors = linear(f"{spec.attention}.patch_proj", anchors)
    mask = np.asarray(inputs["memory_mask"], np.float64)[0, 0]
    head_dim = width // spec.heads
    for i in range(spec.layers):
        layer = spec.layer(i)
        queries, keys = layer_norm(f"{layer}.q_norm", x), layer_norm(f"{layer}.kv_norm", anchors)
        weight, bias = p(f"{layer}.attn.qkv_proj.weight"), p(f"{layer}.attn.qkv_proj.bias")
        q, k, v = (data @ weight[j * width:(j + 1) * width].T + bias[j * width:(j + 1) * width]
                   for j, data in enumerate((queries, keys, keys)))
        context = np.zeros_like(q)
        for h in range(spec.heads):
            cols = slice(h * head_dim, (h + 1) * head_dim)
            scores = q[:, cols] @ k[:, cols].T / np.sqrt(head_dim) + mask
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            context[:, cols] = (scores / scores.sum(-1, keepdims=True)) @ v[:, cols]
        x = x + linear(f"{layer}.attn.o_proj", context)
        x = x + linear(f"{layer}.mlp.4", gelu(linear(f"{layer}.mlp.1", layer_norm(f"{layer}.mlp.0", x))))
    content = np.concatenate([np.zeros((spec.prompt_rows, width)), layer_norm(f"{spec.attention}.out_norm", x)])
    gate = np.asarray(inputs["memory_gate"], np.float64)[0, 0]
    return gate * content + np.asarray(inputs["memory_slot"], np.float64)[0, 0]


# ------------------------------------------------------------------------------------------
# The memory rule: which events an episode's executed rows give a request.

ANCHORS = ("exact", "request")


@dataclass(frozen=True)
class MemoryRule:
    """The causal event rule (the contract's ``memory`` block, whose ``mode`` states the rule).

    Attributes:
        window: Executed steps the rule looks at (the last ``window``).
        threshold: A step closes an event when its row differs from the previous one by more than
            this (Euclidean, normalized rows).
        max_segment: A step closes an event when it is this many steps after the last close.
        min_gap: Steps after a close before the next one may close.
        live_tail: The last executed step closes an event too.
        max_events: The newest events kept (E).
    """
    window: int
    threshold: float
    max_segment: int
    min_gap: int
    live_tail: bool
    max_events: int

    @staticmethod
    def from_contract(memory: dict) -> "MemoryRule":
        if "mode" not in memory:
            raise ValueError("the policy contract's memory block has no mode (memory.mode); the event rule must "
                             "be stated: \"causal\"")
        if memory["mode"] != "causal":
            raise ValueError(f"memory.mode {memory['mode']!r}: only the causal rule is supported")
        return MemoryRule(int(memory["window"]), float(memory["tau_action"]), int(memory["max_segment"]),
                          int(memory["min_gap"]), bool(memory["live_tail"]), int(memory["max_events"]))


@dataclass(frozen=True)
class EpisodeEvent:
    """One event of a request.

    Attributes:
        start, end: Executed steps, absolute in the episode, inclusive.
        start_frame, end_frame: Steps of the frames whose features anchor its two ends (frame i is
            the observation before action i).
    """
    start: int
    end: int
    start_frame: int
    end_frame: int


def nearest_frame(frames: Sequence[int], step: int) -> int:
    """The step in ``frames`` nearest to ``step``; the earlier one on a tie."""
    if not len(frames):
        raise ValueError("No frame to anchor an event at")
    return min(frames, key=lambda frame: (abs(int(frame) - step), int(frame)))


def episode_events(rows: np.ndarray, frames: Sequence[int], rule: MemoryRule, anchors: str = "exact"
                   ) -> list[EpisodeEvent]:
    """The events a request reads, oldest first, from the episode's executed rows so far.

    Args:
        rows: Normalized executed rows of steps 0 .. n-1 of the episode, [n, A].
        frames: Steps of the frames there are (ascending): every step for ``"exact"``, the
            requests' frames (this request's is step n) for ``"request"``.
        rule: The memory rule.
        anchors: ``"exact"``: an event's ends are anchored at their own steps' frames (which must
            be in ``frames``); ``"request"``: at the nearest of ``frames`` (the earlier on a tie).

    The rule looks at the last ``window`` steps: their first step closes an event; a later step
    closes one when it is at least min_gap steps after the last close and its row differs from
    the previous one by more than the threshold, or when it is max_segment steps after the last
    close; with live_tail the last step closes one too. Event k runs from close k-1 to close k
    (the first from its own close); the newest max_events are kept.
    """
    if anchors not in ANCHORS:
        raise ValueError(f"Unknown anchors {anchors!r}; expected one of {ANCHORS}")
    rows = np.asarray(rows, np.float32)
    steps = len(rows)
    if steps == 0:
        return []
    first = max(0, steps - rule.window)
    closes = [first]
    for step in range(first + 1, steps):
        if step - closes[-1] < rule.min_gap:
            continue
        if float(np.linalg.norm(rows[step] - rows[step - 1])) > rule.threshold \
                or step - closes[-1] >= rule.max_segment:
            closes.append(step)
    if rule.live_tail and closes[-1] != steps - 1:
        closes.append(steps - 1)
    segments = [(closes[k - 1] if k else closes[0], closes[k]) for k in range(len(closes))][-rule.max_events:]
    known = set(int(frame) for frame in frames)

    def anchor(step: int) -> int:
        if anchors == "request":
            return nearest_frame(sorted(known), step)
        if step not in known:
            raise ValueError(f"No frame of step {step} for an exact anchor")
        return step

    return [EpisodeEvent(start, end, anchor(start), anchor(end)) for start, end in segments]


def memory_events(rows: np.ndarray, events: Sequence[EpisodeEvent], features: Callable[[int], np.ndarray]
                  ) -> list[MemoryEvent]:
    """The encoder's events: each event's executed rows and its anchors' features (``features(frame step)``)."""
    rows = np.asarray(rows, np.float32)
    return [MemoryEvent(rows[event.start:event.end + 1], features(event.start_frame), features(event.end_frame))
            for event in events]
