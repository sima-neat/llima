"""Action-head types: how a head's configuration becomes compiled graphs and step tables.

A head type supplies
* ``config(fields) -> ActionHead``: the head configuration from a family's head fields;
* ``parts(vla, model_name, **model_kwargs)``: every head graph in execution order;
* ``tables(vla, family_tables)``: the family's per-step tables as one table per reading port.

A head graph (part) is a head_part.ActionHeadPart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from sima_lmm.model.action import dit_head
from sima_lmm.model.action.expert_model import expert_head_parts, expert_step_tables
from sima_lmm.model.action.vla_config import ActionHead, ActionHeadType, ExpertHeadConfig, VlaConfig


@dataclass(frozen=True)
class HeadType:
    config: Callable[[dict[str, Any]], ActionHead]
    parts: Callable[..., list[Any]]
    tables: Callable[[VlaConfig, dict[str, np.ndarray]], dict[str, np.ndarray]]


HEAD_TYPES: dict[str, HeadType] = {
    ActionHeadType.EXPERT: HeadType(
        config=lambda fields: ExpertHeadConfig(**fields),
        parts=expert_head_parts,
        tables=lambda vla, tables: expert_step_tables(vla.head, tables),
    ),
    dit_head.DIT: HeadType(
        config=dit_head.DitHeadConfig.from_fields,
        parts=dit_head.head_parts,
        tables=dit_head.head_tables,
    ),
}


def head_type(name: str) -> HeadType:
    if name not in HEAD_TYPES:
        raise ValueError(f"Unknown action head type {name!r}; known: {', '.join(HEAD_TYPES)}")
    return HEAD_TYPES[name]
