"""The base class of every action-head graph (a "part" of the head)."""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.base import BaseModel


class ActionHeadPart(BaseModel):
    """One compiled action-head graph: what the generic compiler and the host engine read.

    Attributes:
        PART: Its LayerID part (a key of vla_config.ACTION_HEAD_PARTS).
        PHASE: "request" (once per request, before the steps) or "step" (once per Euler step).
    """
    PART: ClassVar[str]
    PHASE: ClassVar[str]

    @property
    @abstractmethod
    def layer_id(self) -> LayerID:
        """The graph's LayerID (part_idx = its first layer or block)."""

    @abstractmethod
    def inputs(self) -> dict[str, tuple[tuple[int, ...], str]]:
        """Input port -> (shape, bind), in graph input order."""

    @abstractmethod
    def outputs(self) -> dict[str, str]:
        """Output port -> bind, in graph output order."""

    @abstractmethod
    def output_shapes(self) -> list[tuple[int, ...]]:
        """Shape of each output, in outputs() order."""

    @abstractmethod
    def linears(self) -> list[str]:
        """Canonical module names of the linears the graph compiles."""

    def begins(self) -> dict[str, int | str]:
        """Port -> the first row it reads or writes (a row, or Bind.BEGIN_PREFIX_VALID); others start at 0."""
        return {}
