"""Action-model families: how a checkpoint type maps onto LLiMa's generic action model.

A family is a module ``sima_lmm.model.action.<family>`` with

* ``matches(policy_config: dict) -> bool``: whether a checkpoint's config.json is this family;
* ``load(checkpoint: Path, options: ActionCompileOptions) -> ActionFamily``;
* optionally ``OPTIONS: frozenset[str]``, the family-specific options it reads.

The returned object answers everything the generic compiler needs (ActionFamily). Versions
inside a family are configuration; nothing outside the family module names a family.
"""

from __future__ import annotations

import importlib
import json
import shutil
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sima_lmm.model.action.conditioning import EulerSchedule, FlowSource
from sima_lmm.model.action.prefix_layout import PrefixSegment

if TYPE_CHECKING:
    from sima_lmm.model.action.source_prior import SourcePriorSpec

# Family modules in sima_lmm.model.action, tried in order.
FAMILY_MODULES: tuple[str, ...] = ("pi05", "smolvla", "gr00t")


@dataclass(frozen=True)
class ActionCompileOptions:
    """Compile options of an action model (the compiler's Python API).

    Attributes:
        tokenizer: Directory holding the backbone's files as its Hugging Face repository
            publishes them (llima-compile's --tokenizer): the instruction tokenizer
            (tokenizer.json, or a SentencePiece tokenizer.model for pi0.5) and the backbone's
            config.json (SmolVLA, GR00T; GR00T also reads preprocessor_config.json). Every
            family reads these files from it alone. None reads them from the local Hugging
            Face cache.
        num_steps: Euler steps to compile; None keeps the checkpoint's.
        layers_per_graph: Head layers per compiled graph; None takes the family default.
        embodiment: Embodiment to compile, for checkpoints trained on several; None takes
            the one the checkpoint records.
        dataset: LeRobot dataset (v3) whose frames are replayed through the float model to
            write fixtures and the policy contract's robot section; None writes neither.
        num_fixtures: Fixtures written from ``dataset``, spread over its episodes.
        max_instruction_tokens: Prefix rows reserved for the instruction; None keeps the
            trained length. Fewer rows make the prefix and every step faster; a prompt longer
            than this is then refused, never cut (see limit_instruction).
        camera_size: Camera images' (height, width), for families whose compiled image size
            depends on it; None reads it from ``dataset`` (ActionModel.from_checkpoint).

    Every option shapes the written package, so provenance.json records them all and a
    resumed build refuses options that differ from the build it resumes.
    """
    tokenizer: Path | None = None
    num_steps: int | None = None
    layers_per_graph: int | None = None
    embodiment: str | None = None
    dataset: Path | None = None
    num_fixtures: int = 8
    max_instruction_tokens: int | None = None
    camera_size: tuple[int, int] | None = None

    def __post_init__(self):
        if self.num_fixtures <= 0:
            raise ValueError("The number of fixtures must be positive")
        if self.dataset is not None and not (Path(self.dataset) / "meta" / "info.json").is_file():
            raise ValueError(f"{self.dataset} is not a LeRobot dataset (no meta/info.json)")
        if self.tokenizer is not None and not Path(self.tokenizer).is_dir():
            raise ValueError(f"--tokenizer {self.tokenizer} is not a directory")


def backbone_files_error(family: str, folder: Path, missing: Sequence[str]) -> FileNotFoundError:
    """The error for a folder given with --tokenizer (ActionCompileOptions.tokenizer) that lacks
    files a family reads; ``missing`` lists them, alternatives joined by "or"."""
    return FileNotFoundError(
        f"{family}: the --tokenizer folder {folder} has no {', '.join(missing)}; download them from the "
        "backbone's Hugging Face repository into it (ActionCompileOptions.tokenizer in the Python API)"
    )


class ActionFamily(ABC):
    """What a family tells the generic compiler about one checkpoint. Families derive from it;
    the abstract methods are required, the others have defaults."""

    name: str
    # LeRobot policy type whose processor files ship with the model ("" if none).
    source_type: str

    @abstractmethod
    def backbone_hf_config(self) -> dict[str, Any]:
        """Hugging Face config of the backbone VLM, prefix layers included."""

    @abstractmethod
    def prefix_layers(self) -> int:
        """Backbone layers the prefix runs."""

    @abstractmethod
    def prefix_outputs(self) -> list[str]:
        """What the head reads from the prefix ("kv", "hidden")."""

    @abstractmethod
    def prefix_segments(self) -> list[PrefixSegment]:
        """The prefix layout."""

    @abstractmethod
    def head_config(self, layers_per_graph: int | None) -> dict[str, Any]:
        """The head's configuration fields; "type" selects the head type (heads.HEAD_TYPES)."""

    def expert_hf_config(self) -> dict[str, Any] | None:
        """Hugging Face text config of an "expert" head's layer stack; None for other heads."""
        return None

    def image_resolution(self) -> list[int] | None:
        """[height, width] when the backbone needs a fixed image size; None otherwise."""
        return None

    def check_weight_shapes(self, shapes: Mapping[str, tuple[int, ...]]) -> None:
        """Refuse a checkpoint whose tensor shapes contradict what the family derived from its
        config (canonical name -> shape; compressed-tensors linears with their original shape).
        Nothing by default."""

    def tied_weights(self) -> set[str]:
        """Canonical tensors several stored tensors may provide (e.g. a tied embedding stored as
        the LM head); the earliest weight-rename rule wins. Empty by default."""
        return set()

    def float_reference(self, vla: Any, load: Callable[[str], np.ndarray]) -> Any | None:
        """The FP32 reference model for fixtures and checks (embed, vision, prefix, velocity,
        and with a flow source ``source(backbone, pad, state) -> {buffer name: value}``);
        None when the family has none."""
        return None

    def transcribed_from(self) -> dict[str, str]:
        """Package -> version of the reference implementation the family's host-side rules
        (prompt, preprocessing, normalization) were transcribed from; recorded in provenance."""
        return {}

    def prefix_embedding_scales(self) -> dict[str, float]:
        """Factors folded at compile time into the vision projector's last linear ("image")
        and the written token embedding table ("language"); absent = 1. Constant segment
        rows stay unscaled."""
        return {}

    def flow_source(self) -> FlowSource | None:
        """Where the flow starts, for the compiled environment; None (default) = the
        standard-normal draws. A source needs source_prior()."""
        return None

    def source_prior(self) -> SourcePriorSpec | None:
        """The prior graph a flow source reads; None (default) without a flow source."""
        return None

    @abstractmethod
    def integrator(self) -> EulerSchedule:
        """The Euler schedule."""

    @abstractmethod
    def weight_renames(self) -> Sequence[tuple[str, str | None]]:
        """(stored prefix, canonical prefix or None to hide), first match wins."""

    @abstractmethod
    def step_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
        """Per-step tables computed in FP32 from canonical tensors (dequantized by load)."""

    @abstractmethod
    def folded_linears(self) -> list[str]:
        """Canonical names of linears folded into step tables (never compiled as graphs)."""

    @abstractmethod
    def policy_contract(self) -> dict[str, Any]:
        """devkit/policy_contract.json without its robot section."""

    @abstractmethod
    def tokenizer_files(self, staging: Path) -> None:
        """Write the instruction tokenizer's files into staging."""

    @abstractmethod
    def image_processor_config(self) -> dict[str, Any]:
        """preprocessor_config.json of the backbone's image processor."""

    @abstractmethod
    def policy_files(self, directory: Path) -> None:
        """Write the LeRobot processor files (and license notices) into directory, next to the
        root config.json: copied from the checkpoint when it has them, else written."""


def read_policy_config(checkpoint: Path) -> dict[str, Any]:
    path = Path(checkpoint) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{checkpoint} has no config.json")
    return json.loads(path.read_text())


def find_action_family(checkpoint: Path) -> str | None:
    """Name of the family whose module accepts the checkpoint, or None for other models."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir() or not (checkpoint / "config.json").is_file():
        return None
    return family_of(read_policy_config(checkpoint))


def family_of(policy: dict[str, Any]) -> str | None:
    """Name of the family whose module accepts a checkpoint's config.json, or None."""
    for name in FAMILY_MODULES:
        module = importlib.import_module(f"sima_lmm.model.action.{name}")
        if module.matches(policy):
            return name
    return None


def family_options(name: str) -> frozenset[str]:
    """The family-specific options (its module's OPTIONS) a family reads."""
    if name not in FAMILY_MODULES:
        raise ValueError(f"Unknown action-model family {name!r}; known: {', '.join(FAMILY_MODULES)}")
    return frozenset(getattr(importlib.import_module(f"sima_lmm.model.action.{name}"), "OPTIONS", ()))


def load_action_family(
    name: str, checkpoint: Path, policy: dict[str, Any], options: ActionCompileOptions
) -> ActionFamily:
    """A family module's load(checkpoint, policy, options); policy = the checkpoint's config.json."""
    if name not in FAMILY_MODULES:
        raise ValueError(f"Unknown action-model family {name!r}; known: {', '.join(FAMILY_MODULES)}")
    return importlib.import_module(f"sima_lmm.model.action.{name}").load(Path(checkpoint), policy, options)


def with_optional_prefix(
    renames: Sequence[tuple[str, str | None]], prefix: str
) -> list[tuple[str, str | None]]:
    """Each rule also for stored names that carry ``prefix`` (LeRobot saves ``model.``)."""
    return [(prefix + old, new) for old, new in renames] + list(renames)


def copy_lerobot_policy_files(checkpoint: Path, directory: Path) -> None:
    """Copy a checkpoint's LeRobot processor files and license notices byte for byte."""
    checkpoint = Path(checkpoint)
    patterns = ("policy_preprocessor*.json", "policy_postprocessor*.json",
                "policy_preprocessor_step_*.safetensors", "policy_postprocessor_step_*.safetensors",
                "LICENSE*", "NOTICE*")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for source in sorted({path for pattern in patterns for path in checkpoint.glob(pattern) if path.is_file()}):
        shutil.copyfile(source, directory / source.name)
