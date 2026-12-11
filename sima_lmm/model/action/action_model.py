"""Compilation of an action model (vision-language-action policy) into a model directory.

    checkpoint ──(family)──> backbone VLM config + canonical tensor view + head + contract
        ├─ vision graphs, prefix-only backbone groups      (LLiMa's VLM builders)
        ├─ action-head graphs                                (expert_model)
        └─ devkit/{vla_config,units,policy_contract,provenance}.json, npy_files/step_*.npy,
           policy/ (LeRobot files; deployed at the model directory's root)
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import math
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field, fields as dataclass_fields
from functools import cached_property
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.logging import sima_log_info
from sima_lmm.utils import llima_versions
from sima_lmm.model.base import (
    BaseModel, EvalMode, FileGenMode, FileGenPrecision, GenConfiguration, layer_configuration,
)
from sima_lmm.model.vision_language_model import VisionLanguageModel
from sima_lmm.model.vision_model import VisionModel, projector_base_name
from sima_lmm.model.action import lerobot
from sima_lmm.model.action.host_engine import RANGE_BOUNDS, range_bounds
from sima_lmm.model.action.image import ENCODER_RESIZES
from sima_lmm.model.action.fixtures import FIXTURES_FILE_NAME
from sima_lmm.model.action.checkpoint import (
    checkpoint_view, float_param, linear_of, renamed_view, stored_linear, stored_weight_bits, tensor_shapes,
)
from sima_lmm.model.action.head_part import ActionHeadPart
from sima_lmm.model.action.heads import head_type
from sima_lmm.model.action.mpk_ports import graph_output_nodes, traced_ports
from sima_lmm.model.action.conditioning import FlowSource
from sima_lmm.model.action.source_prior import SourcePriorModel
from sima_lmm.model.action.memory_encoder import EventMemoryEncoderModel
from sima_lmm.model.action.state_encoder import StateEncoderModel
from sima_lmm.model.action.prefix_layout import SegmentKind, instruction_rows, limit_instruction
from sima_lmm.model.action.family import (
    ActionCompileOptions, ActionFamily, check_family_options, family_options, find_action_family, load_action_family,
    read_policy_config,
)
from sima_lmm.model.action.vla_config import (
    ACTION_HEAD_PARTS, MEMORY_ENCODER_LAYER, POLICY_CONTRACT_FILE_NAME, STATE_ENCODER_LAYER, Bind, UNITS_FILE_NAME,
    UNITS_SCHEMA, VLA_CONFIG_FILE_NAME, PrefixConfig, PrefixVlmConfig, StepTable, VlaConfig, align_prefix,
    prefix_alignment, prefix_context,
)

_DTYPE_OF_ELEMENT_SIZE = {1: "int8", 2: "bfloat16", 4: "float32"}

# Graphs an embeds segment may name (its key), built from the family's prefix_writer(key).
PREFIX_WRITERS: dict[str, type[ActionHeadPart]] = {MEMORY_ENCODER_LAYER: EventMemoryEncoderModel}


def _port_dtype(size: int, shape: tuple[int, ...], is_input: bool) -> str | None:
    """The element type of an MLA port of ``size`` MPK bytes, or None if none fits exactly. An
    input's size is the logical tensor (a cast node); an output's is HWC16, each row (last axis)
    padded to 16 bytes (the MLA node). Rows under 16 bytes can fit several element types; the
    graphs' activation type, BF16, is then taken, and any other ambiguity is refused (None)."""
    rows, row = int(np.prod(shape[:-1])), int(shape[-1])
    fits = [dtype for element, dtype in _DTYPE_OF_ELEMENT_SIZE.items()
            if size == (rows * row * element if is_input else rows * (-(-row * element // 16) * 16))]
    if "bfloat16" in fits:
        return "bfloat16"
    return fits[0] if len(fits) == 1 else None
# The LeRobot policy type of the root config.json: LeRobot loads the model directory as
# a SimaConfig policy.
_ROOT_CONFIG_TYPE = "sima"


# The configuration files of the other model kinds (language and Whisper) a devkit/ may hold.
_OTHER_MODEL_CONFIGS = ("vlm_config.json", "whisper_config.json")

# How the compiler's command line spells an option, for messages.
_OPTION_FLAGS = {"dataset": "--data", "num_fixtures": "--num_fixtures", "quantize_embeddings": "--quantize_embeddings",
                 "precision": "the precisions (configuration file)", "tokenizer": "--tokenizer",
                 "node_precision": "the per-node precisions (configuration file)",
                 "configuration": "the configuration file (-c) the fixtures' instructions come from"}


# What transformers records in tokenizer_config.json about how a tokenizer was loaded, not what
# it is: where from, whether from a local directory, and whether it was offline
# (HF_HUB_OFFLINE turns local_files_only on).
_LOAD_RECORDS = frozenset({"name_or_path", "is_local", "local_files_only"})


def _drop_load_records(path: Path) -> None:
    """Drop the entries of a staged JSON file that record how or where it was written rather than
    what it describes: values that are absolute paths (tokenizer_config.json's vocab_file, ...;
    the files sit beside it) and transformers' load records. A package must not carry a build
    machine's paths or settings, and the staged files, which the resume digest covers, must be
    a function of the tokenizer alone."""
    document = json.loads(path.read_text())
    if not isinstance(document, dict):
        return
    kept = {key: value for key, value in document.items()
            if key not in _LOAD_RECORDS and not (isinstance(value, str) and os.path.isabs(value))}
    if kept != document:
        path.write_text(json.dumps(kept, indent=2, ensure_ascii=False))


def _digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + _sha256(path).encode())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"




def check_policy_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """Validate the parts of a family's policy contract the engine computes with; return it.

    * actions.relative_state_index (optional): one entry per action value, the raw-state
      index the engine adds after unnormalizing, or -1 for an absolute value.
    * normalization statistics: [dim], or [rows, dim] with rows = actions.horizon for
      per-step statistics.
    * normalization.<feature>.no_range (optional, range modes): booleans of the bounds' shape,
      the dimensions the reference treats as having no range (normalized to 0, unnormalized to
      low). With it, every zero spread must be listed.
    * cameras[].encoder_resize: required with ``patchify``, the reference's integer resize to
      the encoder's size.
    """
    for camera in contract.get("cameras", []):
        if "patchify" in camera and camera.get("encoder_resize") not in ENCODER_RESIZES:
            raise ValueError(f"Camera {camera.get('key')}: encoder_resize must be one of {ENCODER_RESIZES}, "
                             f"got {camera.get('encoder_resize')!r}")
    actions, state = contract["actions"], contract.get("state") or {}
    size, horizon = int(actions["size"]), int(actions["horizon"])
    relative = actions.get("relative_state_index")
    if relative is not None:
        state_size = int(state.get("size", 0))
        if len(relative) != size or any(not -1 <= int(i) < state_size for i in relative):
            raise ValueError(
                f"actions.relative_state_index must hold {size} entries in -1..{state_size - 1}, got {relative}"
            )
    for feature, spec in contract.get("normalization", {}).items():
        if not isinstance(spec, dict) or "mode" not in spec:
            continue  # e.g. clip
        dim = size if feature == "action" else int(state.get("size", 0))
        for name in ("mean", "std", "min", "max", "q01", "q99", "q10", "q90"):
            if name not in spec:
                continue
            shape = np.shape(spec[name])
            if shape not in ((dim,), (horizon, dim)) or (feature != "action" and len(shape) != 1):
                raise ValueError(f"normalization.{feature}.{name} has shape {list(shape)}; expected [{dim}]"
                                 + (f" or [{horizon}, {dim}]" if feature == "action" else ""))
        if "no_range" in spec:
            # The mask is authoritative; it only has to fit the bounds and cover every zero spread
            # at the precision the device computes in (float32).
            if spec["mode"] not in RANGE_BOUNDS:
                raise ValueError(f"normalization.{feature}.no_range applies to the range modes "
                                 f"{sorted(RANGE_BOUNDS)}, not {spec['mode']!r}")
            low_name, high_name = range_bounds(spec)
            low, high = np.asarray(spec[low_name], np.float32), np.asarray(spec[high_name], np.float32)
            no_range = np.asarray(spec["no_range"])
            if no_range.dtype != bool or no_range.shape != low.shape:
                raise ValueError(f"normalization.{feature}.no_range must be booleans of the bounds' shape "
                                 f"{list(low.shape)}, got {list(no_range.shape)} {no_range.dtype}")
            unlisted = np.argwhere((high == low) & ~no_range)
            if len(unlisted):
                raise ValueError(f"normalization.{feature} has no range in float32 at {unlisted[0].tolist()} "
                                 "but no_range does not list it")
    return contract


def _stored_bits(model: "ActionModel", layer_id: LayerID) -> dict[str, int | None]:
    """Each checkpoint linear of a graph -> bits of its stored codes (None: float-stored).
    Linears LLiMa derives itself (folded ones) are not checkpoint linears."""
    return {module: stored_weight_bits(model.hf_model, module) for module in model.part_linears(layer_id)}


def _has_stored_codes(model: "ActionModel", layer_id: LayerID) -> bool:
    """The graph's checkpoint linears all carry stored codes (a pre-quantized graph)."""
    bits = set(_stored_bits(model, layer_id).values())
    return bool(bits) and None not in bits


def _linear_text(model: "ActionModel", module: str) -> str:
    """A linear for a message: its checkpoint name, and the canonical one when they differ."""
    stored = stored_linear(model.hf_model, module)
    return stored if stored == module else f"{stored} (canonically {module})"


def _precision_of_bits(bits: set[int]) -> FileGenPrecision | None:
    """The LLiMa precision of a graph's stored weight codes, or None if they mix bit widths."""
    if bits == {8}:
        return FileGenPrecision.A_BF16_W_INT8
    if bits == {4}:
        return FileGenPrecision.A_BF16_W_INT4
    return None


def _first_difference(was: Any, now: Any, key: str = "") -> str | None:
    """The dotted key of the first value that differs between two parsed JSON documents (a list of
    objects by index, as cameras[0].key), or None when they are equal."""
    if json.dumps(was, sort_keys=True) == json.dumps(now, sort_keys=True):
        return None
    if isinstance(was, dict) and isinstance(now, dict):
        for name in [*now, *(name for name in was if name not in now)]:
            found = _first_difference(was.get(name), now.get(name), f"{key}.{name}" if key else name)
            if found is not None:
                return found
    if (isinstance(was, list) and isinstance(now, list) and len(was) == len(now)
            and any(isinstance(item, (dict, list)) for item in [*was, *now])):
        for index, (old, new) in enumerate(zip(was, now)):
            found = _first_difference(old, new, f"{key}[{index}]")
            if found is not None:
                return found
    return key or "document"


@dataclass
class ActionModel(BaseModel):
    """An action model: prefix-only VLM backbone plus an action head.

    Attributes:
        family: The checkpoint's family (see sima_lmm.model.action.family).
        checkpoint: The source checkpoint directory.
        policy: The checkpoint's config.json.
        options: The compile options the package is written with.
        backbone: The backbone as a VLM (vision and prefix graphs, embeddings, tokenizer).
        episode_instruction: For a family that records episodes, the instruction to record for
            an episode (the compile hook's get_episode_instruction); None keeps the dataset's.
        configuration_file: The configuration file (llima-compile -c) episode_instruction was
            read from; its digest is recorded with the fixtures, so a resume does not keep fixtures
            recorded with another one.
    """
    cfg: VlaConfig
    family: ActionFamily = field(kw_only=True)
    checkpoint: Path = field(kw_only=True)
    policy: dict[str, Any] = field(default_factory=dict, kw_only=True)
    options: ActionCompileOptions = field(default_factory=ActionCompileOptions, kw_only=True)
    backbone: VisionLanguageModel = field(init=False)
    episode_instruction: Callable[[dict[str, Any]], str | None] | None = field(
        default=None, kw_only=True, repr=False, compare=False)
    configuration_file: Path | None = field(default=None, kw_only=True, repr=False, compare=False)

    def __post_init__(self):
        self.backbone = VisionLanguageModel(
            cfg=self.cfg.backbone, model_name=self.model_name, sima_path=self.sima_path,
            hf_model=self.hf_model,
        )
        self.backbone.language_model.embedding_scale = self.embedding_scales[SegmentKind.LANGUAGE]

    @property
    def embedding_scales(self) -> dict[str, float]:
        """Factors folded into the image and language rows of the prefix (family, default 1)."""
        return {SegmentKind.IMAGE: 1.0, SegmentKind.LANGUAGE: 1.0, **self.family.prefix_embedding_scales()}

    # ---------------------------------------------------------------- creation

    @staticmethod
    def from_checkpoint(
        checkpoint: Path | str,
        sima_path: Path | str,
        options: ActionCompileOptions = ActionCompileOptions(),
        *,
        model_name: str | None = None,
        quantize_embeddings: bool = False,
    ) -> "ActionModel":
        """Read an action-model checkpoint directory (the compiler's Python API).

        Args:
            checkpoint: Local checkpoint directory (float or compressed-tensors).
            sima_path: Output sima_files directory; its parent also receives staging/.
            options: Compile options (see ActionCompileOptions).
            model_name: Prefix of the generated file names; default the directory name.
            quantize_embeddings: Store the token embedding table as INT8 rows with scales; refused
                for a family whose prefix has a state row (SmolVLA).
        """
        checkpoint, sima_path = Path(checkpoint), Path(sima_path)
        name = find_action_family(checkpoint)
        if name is None:
            raise ValueError(f"{checkpoint} is not a supported action-model checkpoint")
        policy = read_policy_config(checkpoint)
        check_family_options(name, options)
        if options.camera_size is None and options.dataset is not None and "camera_size" in family_options(name):
            from sima_lmm.model.action.fixtures import dataset_camera_size

            options = dataclasses.replace(options, camera_size=dataset_camera_size(Path(options.dataset)))
        family = load_action_family(name, checkpoint, policy, options)
        if quantize_embeddings and any(segment.kind == SegmentKind.STATE for segment in family.prefix_segments()):
            flag = _OPTION_FLAGS["quantize_embeddings"]
            raise ValueError(f"{flag} does not apply to {name}: its prefix has a state row, which the state encoder "
                             f"writes as BF16 without the INT8 scale every quantized prefix row needs; compile "
                             f"without {flag}")
        model_name = model_name or checkpoint.name

        # Staging plays the role of the Hugging Face source directory LLiMa copies config and
        # tokenizer files from (base.gen_devkit_files skips sources inside sima_files, so it
        # lives beside them). It is derived from the checkpoint, private to this model (several
        # models may stage from one output directory at once) and removed with it.
        (sima_path.parent / "staging").mkdir(parents=True, exist_ok=True)
        staging_run = tempfile.TemporaryDirectory(dir=sima_path.parent / "staging", prefix=f"{model_name}-")
        staging = Path(staging_run.name) / model_name  # the source directory's name is the model's
        staging.mkdir()
        backbone_config = family.backbone_hf_config()
        (staging / "config.json").write_text(json.dumps(backbone_config, indent=2))
        (staging / "preprocessor_config.json").write_text(json.dumps(family.image_processor_config(), indent=2))
        family.tokenizer_files(staging)
        for path in staging.glob("*.json"):
            _drop_load_records(path)

        hf_model = checkpoint_view(
            checkpoint, backbone_config, family.weight_renames(), staging, policy.get("quantization_config"),
            ties=family.tied_weights(),
        )
        resolution = family.image_resolution()
        backbone = PrefixVlmConfig.from_hf_config(
            ModelFormat.FORMAT_HF, staging, backbone_config, image_resolution=resolution
        )
        backbone.model_name = model_name
        backbone.gated_delta_chunk_rows = family.prefix_delta_chunk_rows()
        backbone.fused_graph_forms = family.fused_graph_forms()

        segments = limit_instruction(family.prefix_segments(), options.max_instruction_tokens)
        fields = family.head_config(options.layers_per_graph)
        head = head_type(fields["type"]).config(fields)
        # The prefix is one group of the segment rows, rounded to the width the compiler
        # takes; the context adds the rows the head places after the prefix.
        tokens = align_prefix(sum(segment.rows for segment in segments),
                              prefix_alignment(backbone.lm_cfg.layer_types, family.prefix_layers()))
        if head.suffix_rows >= tokens:
            raise ValueError(f"The head's horizon ({head.suffix_rows} rows) must be smaller than the prefix "
                             f"({tokens} rows)")
        context = prefix_context(tokens, head)
        backbone.set_prefix_width(tokens, context)
        backbone.pipeline_cfg.set_quantize_kv_cache(False)
        backbone.pipeline_cfg.set_quantize_embeddings(quantize_embeddings)

        expert = None
        expert_hf_config = family.expert_hf_config()
        if expert_hf_config is not None:
            expert = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("action_expert"), expert_hf_config)
            expert.pipeline_cfg.max_num_tokens = context
            expert.pipeline_cfg.set_quantize_kv_cache(False)
            expert.fused_graph_forms = family.fused_graph_forms()

        cfg = VlaConfig(
            family=name,
            backbone=backbone,
            expert=expert,
            prefix=PrefixConfig(family.prefix_layers(), tokens, segments, family.prefix_outputs()),
            head=head,
            integrator=family.integrator(),
            source_type=family.source_type,
            flow_source=family.flow_source(),
        )
        model = ActionModel(
            cfg=cfg, model_name=model_name, sima_path=sima_path, hf_model=hf_model,
            family=family, checkpoint=checkpoint, policy=policy, options=options,
        )
        model._staging = staging_run
        model._check_weights()
        return model

    def _check_weights(self):
        """Every linear the head graphs compile exists (missing ones are named), and the family
        accepts the checkpoint's tensor shapes."""
        missing = [
            module for part in self.head_parts() for module in part.linears()
            if not self.hf_model.param_exists(f"{module}.weight")
        ]
        if missing:
            raise ValueError(
                f"{self.checkpoint} lacks {len(missing)} action-head weights, e.g. {', '.join(missing[:3])}"
            )
        self.family.check_weight_shapes(tensor_shapes(self.hf_model))

    # ------------------------------------------------------------------- parts

    @property
    def model_properties(self) -> dict[str, Any]:
        return self.cfg.model_properties()

    @cached_property
    def _head_parts(self) -> tuple[ActionHeadPart, ...]:
        kwargs = {"sima_path": self.sima_path, "hf_model": self.hf_model}
        parts: list[ActionHeadPart] = [self._prefix_writer(part, row, kwargs)
                                       for part, row in self.cfg.prefix.writers()]
        if self.cfg.flow_source is not None:
            spec = self.family.source_prior()
            if spec is None:
                raise ValueError(f"The {self.cfg.family} family gives a flow source but no source_prior()")
            parts.append(SourcePriorModel(
                self.cfg.backbone, self.cfg.flow_source_unit(self.model_name), spec=spec,
                width=self.cfg.backbone.lm_cfg.hidden_size, components=self.cfg.flow_source.components,
                lanes=int(self.family.policy_contract()["state"]["padded_size"]), **kwargs,
            ))
        return tuple(parts + head_type(self.cfg.head.type).parts(self.cfg, self.model_name, **kwargs))

    def _prefix_writer(self, part: str, row: int, kwargs: dict[str, Any]) -> ActionHeadPart:
        """The graph that writes prefix rows from ``row`` on: the state encoder for the state row,
        else the part an embeds segment names, described by the family's prefix_writer(part)."""
        width = self.cfg.backbone.lm_cfg.hidden_size
        name = f"{self.model_name}_{part}"
        if part == STATE_ENCODER_LAYER:
            lanes = int(self.family.policy_contract()["state"]["padded_size"])
            return StateEncoderModel(self.cfg.backbone, name, lanes=lanes, width=width, row=row, **kwargs)
        spec = self.family.prefix_writer(part)
        if part not in PREFIX_WRITERS or spec is None:
            raise ValueError(f"The prefix has an embeds segment {part!r} but the {self.cfg.family} family "
                             "describes no such prefix writer")
        writer = PREFIX_WRITERS[part](self.cfg.backbone, name, spec=spec, width=width, row=row, **kwargs)
        if writer.output_shapes()[0][-2] != self._segment_rows(row):
            raise ValueError(f"{part} writes {writer.output_shapes()[0][-2]} rows; its segment has "
                             f"{self._segment_rows(row)}")
        return writer

    def _segment_rows(self, row: int) -> int:
        first = 0
        for segment in self.cfg.prefix.segments:
            if first == row:
                return segment.rows
            first += segment.rows
        raise ValueError(f"No prefix segment starts at row {row}")

    def head_parts(self) -> list[ActionHeadPart]:
        """Every action-head graph in execution order: the prefix writers (the state encoder of
        a state row, the parts of embeds segments) in segment order, the flow source's prior, if
        any, then the head's graphs (see heads.HEAD_TYPES). Built once."""
        return list(self._head_parts)

    def head_part(self, layer_id: LayerID) -> ActionHeadPart:
        for part in self._head_parts:
            if part.layer_id == layer_id:
                return part
        raise ValueError(f"No action-head graph {layer_id}")

    def part_linears(self, layer_id: LayerID) -> list[str]:
        """Canonical module names of the linears compiled into one graph."""
        part, index = layer_id.part, layer_id.part_idx
        language = self.hf_model.language_model_param_base_name
        if part in ACTION_HEAD_PARTS:
            return self.head_part(layer_id).linears()
        if part == "group_pre":
            return [f"{language}.layers.{index}.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")]
        if part == "group_post":
            return ([f"{language}.layers.{index}.self_attn.o_proj"]
                    + [f"{language}.layers.{index}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")])
        if part == "group_linear":
            return ([f"{language}.layers.{index}.linear_attn.{p}"
                     for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")]
                    + [f"{language}.layers.{index}.mlp.{p}" for p in ("gate_proj", "up_proj", "down_proj")])
        if part == "vision":
            vision = self.hf_model.vision_model_param_base_name
            prefix = f"{vision}.encoder.layers.{index}."
            names = sorted({linear_of(name) for name in self.hf_model.weight_map
                            if name.startswith(prefix) and name.endswith((".weight", ".weight_packed"))
                            and ("self_attn" in name or ".mlp." in name)})
            if index == self.cfg.backbone.num_vision_layers - 1:
                projector = projector_base_name(self.cfg.backbone.model_type) + "."
                names += sorted({linear_of(name) for name in self.hf_model.weight_map
                                 if name.startswith(projector) and name.endswith((".weight", ".weight_packed"))})
            return names
        return []

    def compiled_linears(self) -> list[str]:
        """Stored names (as in the checkpoint) of every linear compiled into a graph; the
        checkpoint's other linears are folded into step tables or not used. A
        pre-quantized checkpoint must carry all of these, and only these, quantized."""
        renamed_view(self.hf_model)  # refuses a model read without checkpoint_view
        return sorted({stored_linear(self.hf_model, module)
                       for layer_id in self.cfg.get_layer_ids() for module in self.part_linears(layer_id)})

    def stored_code_graphs(self, precision: dict[LayerID, FileGenPrecision]) -> list[str]:
        """Graphs built from the checkpoint's stored codes (recorded in provenance)."""
        if not self.hf_model.is_compressed_tensors_model():
            return []
        return sorted(f"{lid.part}_{lid.part_idx}" for lid in precision if _has_stored_codes(self, lid))

    def resolve_precisions(self, configuration: GenConfiguration, from_hook: bool) -> GenConfiguration:
        """For a pre-quantized (compressed-tensors) checkpoint: a graph whose checkpoint linears
        all carry stored codes takes their precision, and a layer configuration that asks for
        another one is an error; a graph whose checkpoint linears are all float is an ordinary
        float graph that the layer configuration decides and LLiMa quantizes; a graph mixing the
        two is refused. A linear LLiMa derives itself stays BF16 in a stored-codes graph."""
        if not self.hf_model.is_compressed_tensors_model():
            return configuration
        precision = dict(configuration["precision"])
        compiled = {module for layer_id in precision for module in self.part_linears(layer_id)}
        expected = compiled | set(self.family.folded_linears())
        stray = sorted(stored_linear(self.hf_model, linear_of(name)) for name in self.hf_model.weight_map
                       if name.endswith(".weight_packed") and linear_of(name) not in expected)
        if stray:
            # e.g. a projector stored under another name than the one the vision graph builds.
            raise ValueError(
                f"the pre-quantized checkpoint stores quantized linears that no compiled graph uses where "
                f"LLiMa expects them ({', '.join(stray[:3])}{', ...' if len(stray) > 3 else ''}); quantize "
                "only ActionModel.compiled_linears()"
            )
        for layer_id, asked in precision.items():
            by_module = _stored_bits(self, layer_id)
            bits = set(by_module.values())
            name = f"{layer_id.part}_{layer_id.part_idx}"
            if None in bits and len(bits) > 1:
                float_one = _linear_text(self, next(m for m, b in by_module.items() if b is None))
                stored_one = _linear_text(self, next(m for m, b in by_module.items() if b is not None))
                raise ValueError(
                    f"{name}: the graph mixes linears with stored codes ({stored_one}) and float-stored "
                    f"linears ({float_one}); quantize every linear of a graph, or none of them"
                )
            if not bits or bits == {None}:
                continue  # an ordinary float graph: the layer configuration decides
            stored = _precision_of_bits(bits)
            if stored is None:
                examples = ", ".join(f"{b}-bit {_linear_text(self, next(m for m, x in by_module.items() if x == b))}"
                                     for b in sorted(bits))
                raise ValueError(
                    f"{name}: the pre-quantized checkpoint mixes weight precisions inside one graph "
                    f"({examples}); quantize every linear of a graph alike"
                )
            if from_hook and asked != stored:
                raise ValueError(
                    f"{name}: the layer configuration asks for {asked.value}, but the pre-quantized "
                    f"checkpoint stores {stored.value} weights; return {stored.value} for this part or "
                    "compile the float checkpoint"
                )
            precision[layer_id] = stored
        return {**configuration, "precision": precision}

    # ------------------------------------------------------------------- files

    def gen_files(
        self,
        gen_mode: FileGenMode = FileGenMode.ALL,
        *,
        gen_config: GenConfiguration,
        log_level: int = logging.NOTSET,
        num_processes: int = 1,
        resume: bool = False,
    ):
        """One compiler pass, or with ALL every pass in order. A resumed build of any pass must
        have the options of the build it resumes: checked once here, before any pass runs."""
        precision = gen_config["precision"]
        if resume:
            # Compiled graph and MPK names carry neither the options nor the precisions.
            self.check_resume(self.options_record(precision, gen_config.get("node_precision")))
        # SOURCE_TO_QUANT builds stored-code graphs as stored and every other graph float, then
        # quantized (graph_passes), so it is the whole graph build of any checkpoint.
        modes = (
            [FileGenMode.DEVKIT, FileGenMode.SOURCE_TO_QUANT, FileGenMode.MODEL_SDK_COMPILE]
            if gen_mode == FileGenMode.ALL else [gen_mode]
        )
        for mode in modes:
            self._gen_pass(mode, gen_config, log_level, num_processes, resume)

    def _gen_pass(self, gen_mode: FileGenMode, gen_config: GenConfiguration, log_level: int,
                  num_processes: int, resume: bool):
        precision = gen_config["precision"]
        nodes = gen_config.get("node_precision")
        if gen_mode == FileGenMode.DEVKIT:
            return self.gen_devkit_files(precision=precision, resume=resume, node_precision=nodes)
        if not (self.sima_devkit_path / VLA_CONFIG_FILE_NAME).is_file():
            self.gen_devkit_files(precision=precision, resume=False, node_precision=nodes)
        for mode, selected in self.graph_passes(gen_mode, precision):
            self._gen_graphs(mode, {**gen_config, "precision": selected}, log_level, num_processes, resume)
        if gen_mode in (FileGenMode.SOURCE_TO_FP, FileGenMode.SOURCE_TO_QUANT):
            # The float pass: the fixtures' reference may run this pass's float graphs.
            self.gen_fixtures(precision, resume, node_precision=nodes)
        if gen_mode == FileGenMode.MODEL_SDK_COMPILE:
            self.write_units(precision)

    def graph_passes(
        self, gen_mode: FileGenMode, precision: dict[LayerID, FileGenPrecision]
    ) -> list[tuple[FileGenMode, dict[LayerID, FileGenPrecision]]]:
        """The passes one compiler pass runs, each over the graphs it applies to.

        The stored-codes pass (SOURCE_TO_QUANT) builds a graph from its stored weights without
        quantizing them, so only the graphs whose linears carry stored codes take it. Every other
        graph, of any checkpoint (a float checkpoint has no stored-code graph), takes the float
        pass and LLiMa's quantization at whatever precision it is asked: SOURCE_TO_QUANT never
        writes an unquantized graph under a quantized file name."""
        if gen_mode != FileGenMode.SOURCE_TO_QUANT:
            return [(gen_mode, precision)]
        compressed = self.hf_model.is_compressed_tensors_model()
        stored = {layer_id: p for layer_id, p in precision.items() if compressed and _has_stored_codes(self, layer_id)}
        floating = {layer_id: p for layer_id, p in precision.items() if layer_id not in stored}
        passes = [(FileGenMode.SOURCE_TO_QUANT, stored)] if stored else []
        if floating:
            passes += [(FileGenMode.SOURCE_TO_FP, floating), (FileGenMode.FP_TO_QUANT, floating)]
        return passes

    def _gen_graphs(self, gen_mode: FileGenMode, gen_config: GenConfiguration, log_level: int,
                    num_processes: int, resume: bool):
        """This pass's files of every graph: vision, prefix layers and the head."""
        precision = gen_config["precision"]
        backbone_cfg = self.cfg.backbone
        if backbone_cfg.vm_cfg is not None and backbone_cfg.is_supported_multimodal:
            VisionModel(
                backbone_cfg, self.backbone.vision_model_name, sima_path=self.sima_path, hf_model=self.hf_model,
                output_scale=self.embedding_scales[SegmentKind.IMAGE],
            ).gen_files(gen_mode, gen_config=gen_config, log_level=log_level,
                        num_processes=num_processes, resume=resume)
        self.backbone.language_model.gen_files(
            gen_mode, gen_config=gen_config, log_level=log_level, num_processes=num_processes, resume=resume
        )
        head_parts = [
            (part, layer_configuration(gen_config, part.layer_id, precision[part.layer_id]))
            for part in self.head_parts() if part.layer_id in precision
        ]
        self.gen_files_from_model_list(head_parts, gen_mode, num_processes, log_level, resume)

    def missing_head_mpks(self) -> list[str]:
        """The head graphs that have no MPK yet (built by this compile or an earlier one)."""
        return [part.model_name for part in self.head_parts() if not part.mpk_file_name.is_file()]

    def package_notice(self) -> str | None:
        missing = self.missing_head_mpks()
        if not missing:
            return None
        return f"{UNITS_FILE_NAME} not written: {len(missing)} head graphs have no MPK: {', '.join(missing)}"

    @property
    def npy_path(self) -> Path:
        return self.sima_path / "npy_files"

    @property
    def policy_path(self) -> Path:
        """Files deployed at the model directory's root (LeRobot config and processors)."""
        return self.sima_path / "policy"

    def _step_tables(self) -> dict[str, StepTable]:
        """Compute and write the per-step tables; return their vla_config entries.

        A head graph reads table <name> through an input port bound to "table:<name>"."""
        family_tables = self.family.step_tables(lambda name: float_param(self.hf_model, name))
        tables = head_type(self.cfg.head.type).tables(self.cfg, family_tables)
        readers = {
            bind.removeprefix(Bind.table("")): (part, port)
            for part in self.head_parts() for port, (_, bind) in part.inputs().items()
            if bind.startswith(Bind.table(""))
        }
        unused, unbound = sorted(set(tables) - set(readers)), sorted(set(readers) - set(tables))
        if unused or unbound:
            raise ValueError(f"Step tables nobody reads: {unused}; table ports without a table: {unbound}")
        self.npy_path.mkdir(parents=True, exist_ok=True)
        entries: dict[str, StepTable] = {}
        for name in sorted(tables):
            table = np.ascontiguousarray(tables[name], np.float32)
            if table.shape[0] != self.cfg.num_steps or not np.isfinite(table).all():
                raise ValueError(f"Step table {name} must hold {self.cfg.num_steps} finite rows, got {table.shape}")
            part, port = readers[name]
            file_name = f"step_{name}.npy"
            np.save(self.npy_path / file_name, table)
            entries[name] = StepTable(f"npy_files/{file_name}", tuple(table.shape), part.model_name, port)
        return entries

    def _root_config(self) -> dict[str, Any]:
        """The root config.json: LeRobot SimaConfig fields only."""
        contract = json.loads((self.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
        features = self.policy.get("input_features") or {}
        input_features = {}
        for camera in contract["cameras"]:
            # The camera's own size (the image LeRobot passes), before the contract's transform.
            size = [camera.get("source_height", camera["height"]), camera.get("source_width", camera["width"])]
            shape = features.get(camera["key"], {}).get("shape", [3, *size])
            input_features[camera["key"]] = {"type": "VISUAL", "shape": list(shape)}
        state = contract.get("state")
        if state:
            input_features[state["key"]] = {"type": "STATE", "shape": [int(state["size"])]}
        actions = contract["actions"]
        document = {
            "type": _ROOT_CONFIG_TYPE,
            "n_obs_steps": 1,
            "device": "cpu",
            "input_features": input_features,
            "output_features": {actions["key"]: {"type": "ACTION", "shape": [int(actions["size"])]}},
            # The actions the policy returns per chunk (the head may denoise a longer chunk).
            "chunk_size": int(actions["horizon"]),
            "n_action_steps": int(actions["horizon"]),
            "source_type": self.cfg.source_type,
        }
        # The checkpoint's action names, else the dataset's (the robot section's action_names).
        names = self.policy.get("action_feature_names")
        if not names and self.options.dataset is not None:
            from sima_lmm.model.action.fixtures import dataset_value_names

            names = dataset_value_names(Path(self.options.dataset), actions["key"])
        if names:
            document["action_feature_names"] = list(names)
        return document

    def policy_contract(self) -> dict[str, Any]:
        """The family's policy contract for the compiled instruction rows. Fewer rows than the
        trained length T set instruction.max_tokens to them and truncation to "none": a longer
        prompt is refused, never cut (cutting can drop what the template appends after it)."""
        contract = self.family.policy_contract()
        if contract["instruction"]["add_bos"]:
            from transformers import AutoTokenizer

            if AutoTokenizer.from_pretrained(self.hf_model.hf_cache).bos_token_id is None:
                raise ValueError(f"The policy contract adds a BOS token, but the tokenizer "
                                 f"({contract['instruction']['tokenizer']}) has none")
        limit = self.options.max_instruction_tokens
        trained = instruction_rows(self.family.prefix_segments())
        if limit is not None and limit < trained:
            instruction = contract["instruction"]
            if int(instruction["max_tokens"]) != trained:
                raise ValueError(f"the policy contract allows {instruction['max_tokens']} instruction tokens but the "
                                 f"prefix reserves {trained} rows; max_instruction_tokens cannot be applied")
            contract["instruction"] = {**instruction, "max_tokens": limit, "truncation": "none"}
        return contract

    def options_record(self, precision: dict[LayerID, FileGenPrecision],
                       node_precision: dict[LayerID, dict[str, FileGenPrecision]] | None = None) -> dict[str, Any]:
        """Every input besides the checkpoint that shapes the written package, as recorded in
        provenance.json. Directories are recorded by name and content digest, never by path."""
        record: dict[str, Any] = {}
        for option in dataclass_fields(self.options):
            value = getattr(self.options, option.name)
            # Recorded as JSON reads it back (a path by name, a tuple as a list).
            record[option.name] = value.name if isinstance(value, Path) else (
                list(value) if isinstance(value, tuple) else value)
        staged = sorted(p for p in self.hf_model.hf_cache.iterdir()
                        if p.is_file() and p.name not in ("config.json", "preprocessor_config.json"))
        record["tokenizer"] = _digest(staged)  # what was staged, wherever it came from
        if self.options.tokenizer is not None:
            # The backbone's files are read from the folder (configuration included), not only the
            # staged tokenizer: recorded like the checkpoint, by file digests, whatever its path.
            record["tokenizer"] = {"files": self.backbone_folder_digests, "staged": record["tokenizer"]}
        if self.options.dataset is not None:
            dataset = Path(self.options.dataset)
            record["dataset"] = {"name": dataset.name, "info": _sha256(dataset / "meta" / "info.json")}
            # The configuration file's hook decides the instructions the fixtures record.
            if self.configuration_file is not None:
                record["configuration"] = _sha256(Path(self.configuration_file))
        record["quantize_embeddings"] = bool(self.cfg.backbone.pipeline_cfg.quantize_embeddings)
        # Compiled graph names do not carry the chunk size: a resume must not mix chunk sizes.
        chunk_rows = self.family.prefix_delta_chunk_rows()
        if chunk_rows is not None:
            record["prefix_delta_chunk_rows"] = chunk_rows
        record["precision"] = {f"{layer.part}_{layer.part_idx}": value.value
                               for layer, value in sorted(precision.items(), key=lambda item: str(item[0]))}
        # Compiled graph names do not carry per-node precisions either.
        nodes = {f"{layer.part}_{layer.part_idx}": {role: FileGenPrecision(p).value for role, p in sorted(roles.items())}
                 for layer, roles in sorted((node_precision or {}).items(), key=lambda item: str(item[0]))
                 if layer in precision and roles}
        if nodes:
            record["node_precision"] = nodes
        return record

    @cached_property
    def backbone_folder_digests(self) -> dict[str, str]:
        """The configuration and tokenizer files of the --tokenizer folder (name -> sha256): its
        .json, .txt and .model files, which are all the families read from it; read once per run."""
        folder = Path(self.options.tokenizer)
        return {p.name: _sha256(p) for p in sorted(folder.iterdir())
                if p.is_file() and p.suffix in (".json", ".txt", ".model")}

    @cached_property
    def checkpoint_digests(self) -> dict[str, str]:
        """The checkpoint's files (name -> sha256), as provenance.json records them; read once per run."""
        return {p.name: _sha256(p) for p in sorted(self.checkpoint.iterdir())
                if p.is_file() and p.suffix in (".json", ".safetensors")}

    def check_resume(self, record: dict[str, Any]):
        """A resumed build must have the options, checkpoint files and tool versions of the build it
        resumes (the checkpoint by its files' digests: its directory may move or be renamed)."""
        path = self.sima_devkit_path / "provenance.json"
        if not path.is_file():
            return
        provenance = json.loads(path.read_text())
        if provenance.get("options") is None:
            raise ValueError(f"{path} records no compile options; rebuild without resume")

        def shown(value):
            return "absent" if value is None else json.dumps(value)

        def differences(recorded: dict[str, Any], now: dict[str, Any], describe) -> list[str]:
            return [describe(name, recorded.get(name), now.get(name))
                    for name in sorted(set(recorded) | set(now)) if recorded.get(name) != now.get(name)]

        changed = {
            "options": differences(provenance["options"], record, lambda name, was, now: (
                f"{_OPTION_FLAGS.get(name, name)} was {shown(was)}, is now {shown(now)}")),
            "checkpoint files": differences(
                provenance.get("checkpoint", {}).get("files", {}), self.checkpoint_digests,
                lambda name, was, now: f"checkpoint file {name} " + (
                    "is new" if was is None else "is gone" if now is None else "has other contents")),
            "tool versions": differences(provenance.get("versions", {}), self._versions(), lambda name, was, now: (
                f"{name} version was {shown(was)}, is now {shown(now)}")),
        }
        if any(changed.values()):
            raise ValueError(
                "resume would change the package written from other inputs: "
                + "; ".join(text for texts in changed.values() for text in texts)
                + ". Pass the same " + " and ".join(kind for kind, texts in changed.items() if texts)
                + ", or rebuild without resume"
            )

    def _check_resumed_file(self, resumed: dict[str, Any], name: str, document: dict[str, Any]) -> None:
        """Refuse a resume that would rewrite a contract file of the engine with other contents: from
        the same checkpoint, options and dataset these files come out the same, so a difference means
        another input (a dataset value no kept fixture records, for example). Parsed contents are compared."""
        if name not in resumed:
            return
        key = _first_difference(resumed[name], json.loads(json.dumps(document)))
        if key is not None:
            raise ValueError(
                f"resume would rewrite {self.sima_devkit_path / name} with another {key}: the build it "
                "resumes was written from other inputs. Pass the same checkpoint, options and dataset, "
                "or rebuild without resume"
            )

    def _provenance(self, options: dict[str, Any], precision: dict[LayerID, FileGenPrecision]) -> dict[str, Any]:
        return {
            "family": self.cfg.family,
            "checkpoint": {"name": self.checkpoint.name, "files": self.checkpoint_digests},
            "versions": self._versions(),
            "transcribed_from": self.family.transcribed_from(),
            "options": options,
            "compressed_tensors": self.hf_model.is_compressed_tensors_model(),
            "stored_code_graphs": self.stored_code_graphs(precision),
        }

    @staticmethod
    def _versions() -> dict[str, str]:
        return {**llima_versions(), "model_sdk": _version("sima_frontend")}

    def gen_devkit_files(self, precision: dict[LayerID, FileGenPrecision], resume: bool = False,
                         node_precision: dict[LayerID, dict[str, FileGenPrecision]] | None = None):
        """devkit/ (vla_config.json, policy_contract.json, provenance.json, embeddings,
        tokenizer, precision.json), npy_files/ step tables and policy/."""
        # Resume skips compiled graphs and the large embedding tables only: every small file
        # derived from the checkpoint and the options is rewritten on every run (gen_files has
        # checked that the options are those of the build it resumes).
        options = self.options_record(precision, node_precision)
        # A package directory holds one model: the runtime refuses a devkit/ with two configurations.
        other = [self.sima_devkit_path / name for name in _OTHER_MODEL_CONFIGS
                 if (self.sima_devkit_path / name).is_file()]
        if other:
            raise ValueError(f"{other[0]} belongs to another model compiled into this output directory; a "
                             "package directory holds one model: use an empty output directory")
        self.sima_devkit_path.mkdir(parents=True, exist_ok=True)
        # The engine's contract files of the build a resume continues: they must come out the same.
        resumed = {name: json.loads((self.sima_devkit_path / name).read_text())
                   for name in (POLICY_CONTRACT_FILE_NAME, VLA_CONFIG_FILE_NAME)
                   if resume and (self.sima_devkit_path / name).is_file()}
        contract = check_policy_contract(self.policy_contract())
        if self.options.dataset is not None:
            contract["robot"] = self._robot_section(contract)
        self._check_resumed_file(resumed, POLICY_CONTRACT_FILE_NAME, contract)
        # A refused or interrupted resume leaves these files of the build it continues as they were.
        kept = {name: (self.sima_devkit_path / name).read_bytes()
                for name in (VLA_CONFIG_FILE_NAME, POLICY_CONTRACT_FILE_NAME, "precision.json", "provenance.json")
                if resume and (self.sima_devkit_path / name).is_file()}
        try:
            self._write_devkit_files(precision, resume, options, contract, resumed)
        except BaseException:
            for name, data in kept.items():
                (self.sima_devkit_path / name).write_bytes(data)
            raise

    def _write_devkit_files(self, precision: dict[LayerID, FileGenPrecision], resume: bool, options: dict[str, Any],
                            contract: dict[str, Any], resumed: dict[str, Any]) -> None:
        """The devkit pass after its checks: removes the small files and writes them again."""
        staged = {p.name for p in self.hf_model.hf_cache.iterdir() if p.is_file()}
        for path in self.sima_devkit_path.iterdir():
            if path.name in staged or path.name in (VLA_CONFIG_FILE_NAME, "precision.json", "provenance.json"):
                path.unlink()
        if self.policy_path.exists():
            shutil.rmtree(self.policy_path)
        (self.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).write_text(json.dumps(contract, indent=2))
        self.cfg.step_tables = self._step_tables()
        if self.cfg.flow_source is not None:
            for name, table in self.cfg.flow_source.tables.items():
                np.save(self.sima_path / FlowSource.table_file(name), table)
        for part in self._head_parts:
            for name, table in getattr(part, "host_tables", dict)().items():
                self.npy_path.mkdir(parents=True, exist_ok=True)
                np.save(self.npy_path / f"{name}.npy", table)

        def wrap(backbone_document: dict[str, Any]) -> dict[str, Any]:
            document = self.cfg.to_json(backbone_document, self._versions())
            self._check_resumed_file(resumed, VLA_CONFIG_FILE_NAME, document)
            return document

        self.backbone.gen_devkit_files(
            precision, resume, config_file_name=VLA_CONFIG_FILE_NAME, wrap_config=wrap,
        )
        provenance = self._provenance(options, precision)
        (self.sima_devkit_path / "provenance.json").write_text(json.dumps(provenance, indent=2))

        self.policy_path.mkdir(parents=True)
        self.family.policy_files(self.policy_path)
        (self.policy_path / "config.json").write_text(json.dumps(self._root_config(), indent=2))
        sima_log_info("Wrote action-model files to %s", self.sima_devkit_path)

    # ---------------------------------------------------------------- fixtures

    @property
    def fixtures_path(self) -> Path:
        return self.sima_path / "fixtures"

    def _robot_section(self, contract: dict[str, Any]) -> dict[str, Any]:
        """The policy contract's robot section, from options.dataset's metadata and states."""
        from sima_lmm.model.action.fixtures import LeRobotDataset, robot_contract, robot_keys

        dataset = LeRobotDataset(Path(self.options.dataset))
        return robot_contract(dataset, *robot_keys(dataset, contract, self._dataset_rename()))

    def _dataset_rename(self) -> dict[str, str]:
        """Dataset key -> model key: the family's dataset_rename, then the checkpoint's
        rename_observations_processor map (it wins)."""
        rename = dict(self.family.dataset_rename())
        if (self.checkpoint / "policy_preprocessor.json").is_file():
            rename.update(lerobot.processor_config(
                self.checkpoint, "policy_preprocessor", "rename_observations_processor").get("rename_map") or {})
        return rename

    def _fixture_selection(self, count: int) -> tuple[int, dict[str, Any]]:
        """write_fixtures' count and options for ``count`` requests: a family that records
        episodes gets as many episodes as the requests need."""
        recording = self.family.episode_recording()
        options: dict[str, Any] = {"rename": self._dataset_rename()}
        if recording is None:
            return count, options
        options.update(episodes=True, requests=recording.requests, every=recording.every,
                       instruction_column=recording.instruction_column,
                       episode_instruction=self.episode_instruction, total=count)
        return math.ceil(count / recording.requests), options

    def check_fixture_requests(self) -> None:
        """Refuse kept fixtures whose requests are not those the dataset given now yields (read
        again with the same selection as write_fixtures, recorded episodes included)."""
        from sima_lmm.model.action.fixtures import LeRobotDataset, check_recorded_requests, dataset_requests

        contract = json.loads((self.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
        count, options = self._fixture_selection(self.options.num_fixtures)
        requests = dataset_requests(LeRobotDataset(Path(self.options.dataset)), contract, self.cfg.head.horizon,
                                    count, **options)
        check_recorded_requests(self.fixtures_path, requests)

    def gen_fixtures(self, precision: dict[LayerID, FileGenPrecision], resume: bool = False,
                     node_precision: dict[LayerID, dict[str, FileGenPrecision]] | None = None):
        """fixtures/ from options.dataset (none without one), written in the float pass. A resumed
        build keeps complete fixtures: gen_files has checked that they were written with its options,
        and their requests are read again from the dataset given now and compared."""
        if resume and self.options.dataset is not None and (self.fixtures_path / FIXTURES_FILE_NAME).is_file():
            self.check_fixture_requests()
            return
        if self.fixtures_path.exists():
            shutil.rmtree(self.fixtures_path)
        if self.options.dataset is not None:
            samples = self.write_fixtures(Path(self.options.dataset), self.options.num_fixtures)
            sima_log_info("Wrote %d fixtures to %s", len(samples), self.fixtures_path)

    def write_fixtures(self, dataset_path: Path, count: int) -> list[dict[str, Any]]:
        """Replay ``count`` requests of a LeRobot dataset through the FP32 reference and write the
        fixtures. The reference is the family's float model, or without one the floating-point
        graphs (generated for the run when this pass made none, and removed after).

        A family that records episodes (ActionFamily.episode_recording) gets the first requests of
        as many episodes as ``count`` requests need, the last one cut to the remainder; each
        episode's instruction is the dataset's unless ``episode_instruction`` (the compile hook's
        get_episode_instruction, set by llima-compile -c) returns another."""
        from sima_lmm.model.action.checkpoint import float_param
        from sima_lmm.model.action.fixtures import LeRobotDataset, envelope_of, write_fixtures
        from sima_lmm.model.action.host_engine import HostActionModel, ReferenceRun

        dataset = LeRobotDataset(dataset_path)
        precisions = [entry["precision"] for entry in json.loads(
            (self.sima_devkit_path / "precision.json").read_text())]
        count, options = self._fixture_selection(count)
        reference = self.family.float_reference(self.cfg, lambda name: float_param(self.hf_model, name))
        if reference is not None:
            return write_fixtures(ReferenceRun(self, reference), dataset, self.fixtures_path, count,
                                  envelope_of(precisions), **options)
        generated = self._generate_float_graphs()
        try:
            return write_fixtures(HostActionModel(self, EvalMode.FP32), dataset, self.fixtures_path, count,
                                  envelope_of(precisions), **options)
        finally:
            for path in generated:
                path.unlink(missing_ok=True)

    def write_stage_values(self) -> None:
        """Write each fixture's host-side stage values (sNN/model/) from its request, for fixture
        directories that already exist (no model run, no compile)."""
        from sima_lmm.model.action.fixtures import write_stage_values
        from sima_lmm.model.action.host_engine import PolicyContract, image_processor_of

        policy = PolicyContract(self)
        image_processor = image_processor_of(self, policy.document)
        samples = json.loads((self.fixtures_path / FIXTURES_FILE_NAME).read_text())["samples"]
        for sample in samples:
            write_stage_values(self, policy, self.fixtures_path / sample["id"], image_processor)

    def _generate_float_graphs(self) -> list[Path]:
        """Generate the floating-point graphs missing after this pass (all of them in the
        SOURCE_TO_QUANT flow); return the files made."""
        precision = {layer_id: FileGenPrecision.BF16 for layer_id in self.cfg.get_layer_ids()}
        before = set(self.sima_model_sdk_path.glob("*.fp32.sima*"))
        self._gen_graphs(FileGenMode.SOURCE_TO_FP, {"precision": precision}, logging.NOTSET, 1, resume=True)
        return sorted(set(self.sima_model_sdk_path.glob("*.fp32.sima*")) - before)

    # ------------------------------------------------------------------- units

    @staticmethod
    def _unit_port(part: Any, index: int, node: dict[str, Any], is_input: bool) -> dict[str, Any]:
        """One units.json port: the part's port traced to MLA port ``index`` (node from traced_ports)."""
        name = node["tensor"]
        inputs, input_names = part.inputs(), list(part.inputs())
        shape = inputs[name][0] if is_input else dict(zip(part.outputs(), part.output_shapes()))[name]
        params = part.get_mla_input_tessellate_params().get(input_names.index(name)) if is_input else None
        dtype = _port_dtype(int(node.get("size", 0)), shape, is_input)
        if dtype is None:
            raise ValueError(f"{part.model_name}: port {name} has {node.get('size', 0)} bytes in the MPK for shape "
                             f"{list(shape)}; no element type gives that size")
        entry = {
            "port": index, "name": name, "shape": list(shape), "dtype": dtype,
            "dram_layout": "HWC16" if params is None else params.dram_layout.name,
        }
        if params is not None and params.dram_shape is not None:
            entry["dram_shape"] = list(params.dram_shape)
        entry["bind"] = inputs[name][1] if is_input else part.outputs()[name]
        begins = part.begins()
        if name in begins:
            entry["begin"] = begins[name]
        return entry

    def write_units(self, precision: dict[LayerID, FileGenPrecision]):
        """devkit/units.json: every head graph in execution order, its phase, and its MLA
        ports in port order with their binds. Written only once every head graph has its MPK;
        while any is missing, a units.json left from an earlier build is removed, so the
        package never looks loadable (package_notice names the missing graphs)."""
        if self.missing_head_mpks():
            (self.sima_devkit_path / UNITS_FILE_NAME).unlink(missing_ok=True)
            return
        units = {}
        for part in self.head_parts():
            archive = part.mpk_file_name
            mpk_inputs, mpk_outputs = traced_ports(
                archive, graph_output_nodes(self.sima_model_sdk_path, part.model_name),
                list(part.inputs()), list(part.outputs()),
            )
            units[part.model_name] = {
                "part": ACTION_HEAD_PARTS[part.layer_id.part],
                "index": part.layer_id.part_idx,
                "phase": part.PHASE,
                "elf": f"elf_files/{part.model_name}_stage1_mla.elf",
                "precision": precision[part.layer_id].value if part.layer_id in precision else None,
                "inputs": [self._unit_port(part, i, node, True) for i, node in enumerate(mpk_inputs)],
                "outputs": [self._unit_port(part, i, node, False) for i, node in enumerate(mpk_outputs)],
            }
        document = {"schema": UNITS_SCHEMA, "units": units}
        (self.sima_devkit_path / UNITS_FILE_NAME).write_text(json.dumps(document, indent=2))
