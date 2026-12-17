"""The state row of a prefix: the robot state projected into the backbone's width.

A prefix with a ``state`` segment (SmolVLA) holds one row computed from the normalized,
padded state by the policy's ``state_proj`` linear. One request-phase graph computes it
before the prefix and writes it straight into the prefix's input rows, at the state
segment's row (``backbone:input_embeds`` with that begin).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.base import LayerConfiguration, TensorTessellateParameters
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.action.vla_config import STATE_ENCODER_LAYER, Bind

# Canonical module of the state projection (see the families' weight renames).
STATE_PROJ = "state_proj"


@dataclass
class StateEncoderModel(ActionHeadPart):
    """state [1, 1, 1, lanes] -> state_proj -> the prefix's state row [1, 1, 1, width].

    Attributes:
        lanes: Padded state width the model takes.
        width: Backbone hidden width.
        row: The state segment's first row in the prefix.
    """
    lanes: int = field(kw_only=True)
    width: int = field(kw_only=True)
    row: int = field(kw_only=True)

    PART: ClassVar[str] = STATE_ENCODER_LAYER
    PHASE: ClassVar[str] = "request"

    @property
    def layer_id(self) -> LayerID:
        return LayerID(self.PART, 0)

    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        return {"state": ((1, 1, 1, self.lanes), Bind.STATE)}

    def outputs(self) -> dict[str, str]:
        return {"state_row": Bind.INPUT_EMBEDS}

    def begins(self) -> dict[str, int]:
        """The output's rows start at the state segment's row of the prefix input."""
        return {"state_row": self.row}

    def output_shapes(self) -> list[tuple[int, ...]]:
        return [(1, 1, 1, self.width)]

    def linears(self) -> list[str]:
        return [STATE_PROJ]

    def finished_graph(self, quantizable: bool) -> ModelGraph:
        graph = ModelGraph(self, {port: shape for port, (shape, _) in self.inputs().items()}, quantizable)
        graph.finish([graph.linear(STATE_PROJ, graph.inputs["state"])])
        return graph

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        self.finished_graph(quantizable).save()

    def get_mla_input_tessellate_params(self) -> dict[int, TensorTessellateParameters]:
        return {}
