"""Keys and values of cross-attention layers, projected once per request.

A head whose layers cross-attend to request-constant tensors (the prefix K/V, or features
derived from the prefix) projects them with each layer's own key and value linears once
per request instead of in every Euler step. One graph produces the keys and values of a
group of such layers:

    source (bound tensor) -> [merge heads] -> key / value linear -> split heads -> buffer

The sources and linears are the head's choice: an expert's cross layers project the
backbone's per-layer K/V caches (heads merged first); a DiT's cross-attention blocks
project the context features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from afe.apis.defines import TensorDRAMLayout

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.base import LayerConfiguration, TensorTessellateParameters
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.model_graph import ModelGraph, Node
from sima_lmm.model.action.vla_config import KV_PRODUCER_LAYER


def _port(bind: str) -> str:
    """Port name of a bound tensor: the bind without its kind (``buffer:k_00`` -> ``k_00``)."""
    return bind.split(":", 1)[1]


@dataclass(frozen=True)
class KvProjection:
    """Keys and values of one cross-attention layer.

    Attributes:
        key_source: Bind of the tensor the keys are projected from.
        value_source: Bind of the tensor the values are projected from.
        key_linear: Canonical module of the key projection.
        value_linear: Canonical module of the value projection.
        key_output: Bind of the produced keys [1, heads, tokens, head_dim].
        value_output: Bind of the produced values.
    """
    key_source: str
    value_source: str
    key_linear: str
    value_linear: str
    key_output: str
    value_output: str


@dataclass
class KvProducerModel(ActionHeadPart):
    """One request-phase graph producing the keys and values of a group of layers.

    Attributes:
        projections: The layers' projections, in output order.
        source_shape: Shape of every source tensor: [1, heads, tokens, head_dim] with
            ``merge_source_heads``, else [1, 1, tokens, channels].
        num_heads: Heads of the produced keys and values.
        head_dim: Channels per head of the produced keys and values.
        merge_source_heads: Join the source's heads per token before projecting.
        source_dram_shape: DRAM shape of strided sources (a backbone cache), or None.
        first: First layer or block of the group; the hook's index.
    """
    projections: list[KvProjection] = field(kw_only=True)
    source_shape: tuple[int, int, int, int] = field(kw_only=True)
    num_heads: int = field(kw_only=True)
    head_dim: int = field(kw_only=True)
    merge_source_heads: bool = field(default=False, kw_only=True)
    source_dram_shape: tuple[int, int, int, int] | None = field(default=None, kw_only=True)
    first: int = field(default=0, kw_only=True)

    PART: ClassVar[str] = KV_PRODUCER_LAYER
    PHASE: ClassVar[str] = "request"

    def __post_init__(self):
        if not self.projections:
            raise ValueError("A KV producer needs at least one projection")
        if not self.merge_source_heads and self.source_shape[1] != 1:
            raise ValueError(f"Unmerged sources must be [1, 1, tokens, channels], got {self.source_shape}")

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, self.first)

    def sources(self) -> list[str]:
        """Source binds, each once, in input order."""
        binds = [bind for p in self.projections for bind in (p.key_source, p.value_source)]
        return list(dict.fromkeys(binds))

    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        """Input port -> (shape, bind), in graph input order."""
        return {_port(bind): (tuple(self.source_shape), bind) for bind in self.sources()}

    def outputs(self) -> dict[str, str]:
        """Output port -> bind, in graph output order."""
        return {_port(bind): bind for p in self.projections for bind in (p.key_output, p.value_output)}

    def output_shapes(self) -> list[tuple[int, ...]]:
        """Shapes of outputs(), in order."""
        shape = (1, self.num_heads, self.source_shape[2], self.head_dim)
        return [shape] * len(self.outputs())

    def linears(self) -> list[str]:
        return [name for p in self.projections for name in (p.key_linear, p.value_linear)]

    def _project(self, graph: ModelGraph, source: Node, linear: str) -> Node:
        if self.merge_source_heads:
            source = graph.merge_heads(source)
        return graph.split_heads(graph.linear(linear, source), self.num_heads)

    def build(self, graph: ModelGraph) -> list[Node]:
        inputs = graph.inputs
        outputs = []
        for p in self.projections:
            outputs.append(self._project(graph, inputs[_port(p.key_source)], p.key_linear))
            outputs.append(self._project(graph, inputs[_port(p.value_source)], p.value_linear))
        return outputs

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        graph = ModelGraph(self, {port: shape for port, (shape, _) in self.inputs().items()}, quantizable)
        graph.finish(self.build(graph))
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.finished_graph(quantizable).save()

    def get_mla_input_tessellate_params(self) -> dict[int, TensorTessellateParameters]:
        """Strided sources (a backbone cache) are read in their DRAM layout."""
        if self.source_dram_shape is None:
            return {}
        return {
            index: TensorTessellateParameters(
                tile_shape=(0, 0, 0, 0), enable_mla=True, dram_layout=TensorDRAMLayout.HWC16,
                dram_shape=tuple(self.source_dram_shape),
            )
            for index in range(len(self.sources()))
        }
