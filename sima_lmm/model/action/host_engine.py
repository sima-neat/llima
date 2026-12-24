"""Host run of a compiled action model, the reference for fixtures and per-part checks.

It follows the run-time engine's contract step by step (policy_contract.json for the
A65 steps; units' binds for the head graphs), running each graph through the Model SDK
on the host: the quantized graphs (EvalMode.SDK) or the floating-point graphs
(EvalMode.FP32), the fixture reference of families without a float model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from sima_lmm.config.vlm_config import group_cache_model_indices
from sima_lmm.logging import sima_log_warning
from sima_lmm.model.base import EvalMode
from sima_lmm.model.action.image import encoder_resize, resize_with_pad, transformed_camera_image
from sima_lmm.model.vision_model import VisionModel
from sima_lmm.model.action.prefix_layout import (
    ExpertAttention, PrefixTokenMask, SegmentKind, additive_mask, expert_mask, make_att_2d_masks, prefix_att,
    prefix_pad, prefix_positions, prefix_token_mask,
)
from sima_lmm.model.action.conditioning import flow_start
from sima_lmm.model.action.vla_config import POLICY_CONTRACT_FILE_NAME, VLA_CONFIG_FILE_NAME, STATE_ENCODER_LAYER, Bind
from sima_lmm.model.action.mrope import mrope_tables
from sima_lmm.utils import calc_freq_real_imag


# ------------------------------------------------------------- policy contract (A65)


RANGE_BOUNDS = {"min_max": ("min", "max"), "quantiles": ("q01", "q99")}


def range_bounds(spec: dict[str, Any]) -> tuple[str, str]:
    """The names of a range mode's two bounds (quantiles: q01/q99, else q10/q90)."""
    mode = spec["mode"]
    if mode not in RANGE_BOUNDS:
        if "no_range" in spec:
            raise ValueError(f"no_range applies to the range modes {sorted(RANGE_BOUNDS)}, not {mode!r}")
        raise ValueError(f"Unknown normalization mode {mode!r}")
    if mode == "quantiles" and "q01" not in spec:
        return "q10", "q90"
    return RANGE_BOUNDS[mode]


def _range(spec: dict[str, Any], eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(low, high - low, no_range) of a range mode. A dimension in the spec's no_range mask has
    no range by the contract's own definition; without the mask, a zero spread becomes eps, as
    in LeRobot."""
    low_name, high_name = range_bounds(spec)
    low, high = np.asarray(spec[low_name], np.float64), np.asarray(spec[high_name], np.float64)
    spread = high - low
    if "no_range" in spec:
        no_range = np.asarray(spec["no_range"], bool)
        return low, np.where(no_range, 1.0, spread), no_range
    return low, np.where(spread == 0, eps, spread), np.zeros(spread.shape, bool)


def normalize(values: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """LeRobot NormalizerProcessorStep for one feature (normalize_processor._apply_transform).
    Range modes: 2 (x - low) / (high - low) - 1, and 0 on the dimensions the spec's no_range mask
    lists (the same value as 2 ((x - low) / (high - low)) - 1: the factor 2 is exact)."""
    x, eps, mode = np.asarray(values, np.float64), float(spec.get("eps", 1e-8)), spec["mode"]
    if mode == "identity":
        return x.astype(np.float32)
    if mode == "mean_std":
        return ((x - np.asarray(spec["mean"])) / (np.asarray(spec["std"]) + eps)).astype(np.float32)
    low, spread, no_range = _range(spec, eps)
    return np.where(no_range, 0.0, 2.0 * (x - low) / spread - 1.0).astype(np.float32)


def unnormalize(values: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    """LeRobot UnnormalizerProcessorStep for one feature: mean_std is x * std + mean (no eps).
    Range modes: (y + 1) / 2 (high - low) + low, and exactly low on the no_range dimensions."""
    x, eps, mode = np.asarray(values, np.float64), float(spec.get("eps", 1e-8)), spec["mode"]
    if mode == "identity":
        return x.astype(np.float32)
    if mode == "mean_std":
        return (x * np.asarray(spec["std"]) + np.asarray(spec["mean"])).astype(np.float32)
    low, spread, no_range = _range(spec, eps)
    return np.where(no_range, low, (x + 1.0) / 2.0 * spread + low).astype(np.float32)


def camera_input(image: np.ndarray, camera: dict[str, Any], image_processor: Any = None) -> np.ndarray:
    """A uint8 HWC RGB camera image as the vision graph's input: [1, H, W, 3], or with
    ``patchify: qwen`` the Qwen image processor's patches [1, 1, patches, features], or with
    ``patchify: siglip2`` SigLIP2 patches [1, 1, patches, patch_size^2 * 3]."""
    image = transformed_camera_image(np.asarray(image), camera)
    if camera.get("patchify") == "qwen":
        if image_processor is None:
            raise ValueError("A Qwen-patchified camera needs the backbone's image processor")
        # The resize follows the contract's rule; the processor only rescales, normalizes and
        # cuts patches.
        image = encoder_resize(image, camera["height"], camera["width"], camera["encoder_resize"])
        pixels = image_processor(images=[image], do_resize=False, return_tensors="np")
        grid = [int(v) for v in np.asarray(pixels["image_grid_thw"]).reshape(-1)]
        patch = int(image_processor.patch_size)
        if grid[1:] != [camera["height"] // patch, camera["width"] // patch]:
            raise ValueError(f"Camera {camera['key']}: the image processor made grid {grid}; the model was "
                             f"compiled for {camera['height']} x {camera['width']}")
        return np.asarray(pixels["pixel_values"], np.float32)[None, None]
    if camera.get("patchify") == "siglip2":
        # SigLIP2 patches: (u - 127.5) / 127.5 in float32 (mean = std = 0.5 fused with the 1/255
        # rescale), cut into patch x patch squares in row-major order, each flattened as
        # (row, column, channel).
        image = encoder_resize(image, camera["height"], camera["width"], camera["encoder_resize"])
        x = (image.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        patch = int(camera["patch_size"])
        rows, cols = camera["height"] // patch, camera["width"] // patch
        x = x.reshape(rows, patch, cols, patch, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, patch * patch * 3)
        return x[None, None]
    x = np.asarray(image, np.float32) / 255.0
    if camera.get("resize") == "resize_with_pad":
        x = resize_with_pad(x, camera["height"], camera["width"], camera["padding"])
    x = (x - np.asarray(camera["mean"], np.float32)) / np.asarray(camera["std"], np.float32)
    return x[None].astype(np.float32)


def prompt_text(instruction: str, state_norm: np.ndarray, spec: dict[str, Any]) -> str:
    """The instruction as the tokenizer sees it (default, clean text, template, state bins).

    clean_text.lower and clean_text.keep work on ASCII only, as the engine does: an
    instruction with other characters is refused, not changed."""
    text = instruction or spec.get("default", "")
    clean = spec.get("clean_text", {})
    if clean.get("strip"):
        text = text.strip()
    if (clean.get("lower") or clean.get("keep", "all") != "all") and not text.isascii():
        raise ValueError(f"The instruction {text!r} holds non-ASCII characters; the model's text cleaning "
                         "takes ASCII only")
    if clean.get("lower"):
        text = text.lower()
    keep = clean.get("keep", "all")
    if keep == "alnum_space_underscore":
        text = "".join(ch for ch in text if ch.isalnum() or ch.isspace() or ch == "_")
    elif keep != "all":
        raise ValueError(f"Unknown clean_text.keep {keep!r}")
    for old, new in clean.get("replace", []):
        text = text.replace(old, new)
    if spec.get("append_newline") and not text.endswith("\n"):
        text += "\n"
    template = spec.get("template")
    if not template:
        return text
    bins = int(spec.get("state_bins", 0))
    state = ""
    if bins:
        low, high = spec.get("state_range", [-1.0, 1.0])
        state = " ".join(map(str, np.digitize(state_norm, np.linspace(low, high, bins + 1)[:-1]) - 1))
    return template.format(task=text, state=state)


def lane_state(state_norm: np.ndarray, contract: dict[str, Any]) -> np.ndarray:
    """The normalized state padded to the model's state lanes (input:state)."""
    lanes = np.zeros(int(contract["state"].get("padded_size", len(state_norm))), np.float32)
    lanes[: len(state_norm)] = state_norm
    return lanes


def assemble_prefix(
    cfg, missing: set[str], image_rows, language_rows: np.ndarray, state_row: np.ndarray | None,
    constant_rows=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The prefix input of one request: (hidden [T, width], pad [T], att [T]).

    Args:
        cfg: The VlaConfig.
        missing: Keys of absent cameras.
        image_rows: Camera key -> its image rows [rows, width] (called for present cameras).
        language_rows: The instruction's token rows [valid tokens, width].
        state_row: The state row [width], for a prefix with a state segment.
        constant_rows: Token ids -> their embedding rows, for constant segments.
    """
    width, tokens_compiled = cfg.backbone.lm_cfg.hidden_size, cfg.prefix.tokens
    hidden = np.zeros((tokens_compiled, width), np.float32)
    row = 0
    for segment in cfg.prefix.segments:
        if segment.kind == SegmentKind.IMAGE and segment.key not in missing:
            rows = np.asarray(image_rows(segment.key), np.float32)
            hidden[row:row + segment.rows] = rows.reshape(segment.rows, width)
        elif segment.kind == SegmentKind.LANGUAGE:
            hidden[row:row + len(language_rows)] = language_rows
        elif segment.kind == SegmentKind.STATE:
            if state_row is None:
                raise ValueError("The prefix has a state row but no state row was computed")
            hidden[row] = np.asarray(state_row, np.float32).reshape(width)
        elif segment.kind == SegmentKind.CONSTANT:
            if constant_rows is None:
                raise ValueError("The prefix has constant rows but no token embeddings were given")
            hidden[row:row + segment.rows] = np.asarray(constant_rows(segment.tokens), np.float32)
        row += segment.rows
    pad = np.zeros(tokens_compiled, bool)
    pad[: cfg.prefix.rows] = prefix_pad(cfg.prefix.segments, language_tokens=len(language_rows), missing=missing)
    att = np.zeros(tokens_compiled, np.int32)
    att[: cfg.prefix.rows] = prefix_att(cfg.prefix.segments)
    return hidden, pad, att


def _segment_rows(cfg, pad: np.ndarray):
    """(first row, segment, validity of its rows) of every prefix segment in one request."""
    row = 0
    for segment in cfg.prefix.segments:
        yield row, segment, pad[row:row + segment.rows]
        row += segment.rows


def mrope_rows(cfg, pad: np.ndarray, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Qwen-VL multimodal RoPE tables of the prefix rows, [T, head_dim] each.

    Valid rows take the positions Qwen-VL gives the unpadded sequence (text rows one
    position each, an image its temporal/height/width grid); padding rows are zero (masked).
    """
    image = -1  # placeholder id of image rows in the sequence mrope_tables walks
    ids: list[int] = []
    grids = []
    vision = cfg.backbone.vm_cfg
    height, width = (vision.image_size if isinstance(vision.image_size, list)
                     else [vision.image_size, vision.image_size])
    language = iter(np.asarray(tokens).tolist())
    for _, segment, valid in _segment_rows(cfg, pad):
        if not valid.any():
            continue
        if segment.kind == SegmentKind.IMAGE:
            ids += [image] * segment.rows
            grids.append((1, height // vision.patch_size, width // vision.patch_size))
        elif segment.kind == SegmentKind.CONSTANT:
            ids += list(segment.tokens)
        elif segment.kind == SegmentKind.LANGUAGE:
            ids += [next(language) for _ in range(int(valid.sum()))]
        else:
            ids += [0] * int(valid.sum())
    real, imag, _ = mrope_tables(cfg.backbone, ids, grids, image)
    if real.shape[0] != int(pad.sum()):
        raise ValueError(f"M-RoPE covers {real.shape[0]} rows; the prefix has {int(pad.sum())} valid rows")
    row_real = np.zeros((pad.size, real.shape[1]), np.float32)
    row_imag = np.zeros_like(row_real)
    row_real[pad], row_imag[pad] = real, imag
    return row_real, row_imag


def deepstack_rows(cfg, missing: set[str], deepstack: dict[str, list[np.ndarray]]) -> list[np.ndarray]:
    """Qwen3-VL deepstack: per injected layer, the vision tower's intermediate features at
    their image rows of the prefix, zero elsewhere [T, width]."""
    count = len(cfg.backbone.vm_cfg.deepstack_visual_indexes)
    if not count:
        return []
    width = cfg.backbone.lm_cfg.hidden_size
    rows = [np.zeros((cfg.prefix.tokens, width), np.float32) for _ in range(count)]
    for first, segment, _ in _segment_rows(cfg, np.ones(cfg.prefix.tokens, bool)):
        if segment.kind != SegmentKind.IMAGE or segment.key in missing:
            continue
        features = deepstack[segment.key]
        if len(features) != count:
            raise ValueError(f"Camera {segment.key}: {len(features)} deepstack outputs, expected {count}")
        for k in range(count):
            rows[k][first:first + segment.rows] = np.asarray(features[k], np.float32).reshape(segment.rows, width)
    return rows


def head_mask(cfg, pad: np.ndarray, name: str) -> np.ndarray:
    """The additive attention mask a head port bound to mask:<name> reads."""
    head = cfg.head
    if name in ExpertAttention.ALL:
        return additive_mask(expert_mask(pad, head.horizon, name, head.suffix_attention))
    if name in PrefixTokenMask.ALL:
        return additive_mask(prefix_token_mask(cfg.prefix.segments, pad, name))
    raise ValueError(f"Unknown mask {name!r}")


def image_processor_of(model, contract: dict[str, Any]) -> Any:
    """The backbone's Qwen image processor (devkit/preprocessor_config.json), for cameras whose
    contract patchifies with it; None otherwise."""
    if not any(camera.get("patchify") == "qwen" for camera in contract["cameras"]):
        return None
    from transformers import Qwen2VLImageProcessor

    return Qwen2VLImageProcessor.from_pretrained(model.sima_devkit_path)


def _buffer_name(bind: str) -> str:
    return bind.partition(":")[2]


# ---------------------------------------------------------------------- the model


@dataclass
class HostResult:
    actions: np.ndarray                      # [horizon, action_dim], robot units
    actions_norm: np.ndarray                 # [horizon, action_dim], model coordinates
    tokens: np.ndarray                       # int32 valid instruction ids
    state_norm: np.ndarray                   # float32
    parts: dict[str, list[np.ndarray]] = field(default_factory=dict)  # graph outputs, for checks


def truncate_tokens(tokenizer, text: str, spec: dict[str, Any]) -> np.ndarray:
    """Instruction ids within instruction.max_tokens, truncated as in training (Hugging Face
    truncation: the BOS stays, content tokens are cut on instruction.truncation's side) and
    reported; truncation "none" refuses an over-long prompt."""
    limit, side = int(spec["max_tokens"]), spec.get("truncation", "right")
    content = tokenizer(text, add_special_tokens=False)["input_ids"]
    prefix = [tokenizer.bos_token_id] if spec["add_bos"] else []
    room = limit - len(prefix)
    if len(content) > room:
        if side not in ("right", "left"):
            raise ValueError(f"The instruction has {len(prefix) + len(content)} tokens; the model was compiled "
                             f"for at most {limit} and does not truncate")
        sima_log_warning("Instruction truncated on the %s from %d to %d tokens",
                         side, len(prefix) + len(content), limit)
        content = content[:room] if side == "right" else content[len(content) - room:]
    return np.asarray(prefix + content, np.int32)


class PolicyContract:
    """The A65 steps of the policy contract: instruction tokens, state normalization, clipping."""

    def __init__(self, model):
        from transformers import AutoTokenizer

        self.document = json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(model.sima_devkit_path)

    def model_inputs(self, state: np.ndarray, instruction: str) -> tuple[np.ndarray, np.ndarray]:
        """(valid token ids, normalized state), as LeRobot's preprocessor makes them."""
        spec = self.document["instruction"]
        state_norm = self.clip(normalize(state, self.document["normalization"]["state"]))
        text = prompt_text(instruction, state_norm, spec)
        return truncate_tokens(self.tokenizer, text, spec), state_norm

    def clip(self, values: np.ndarray) -> np.ndarray:
        """normalization.clip: limits in model coordinates, if the contract has them."""
        clip = self.document["normalization"].get("clip")
        return values if clip is None else np.clip(values, clip[0], clip[1]).astype(np.float32)

    def actions(self, actions_norm: np.ndarray, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(robot-unit actions, clipped model-coordinate actions): the contract's horizon and
        action size; per-step statistics ([horizon, size] arrays) broadcast over the chunk;
        relative dimensions (actions.relative_state_index >= 0) add that raw state value."""
        spec = self.document["actions"]
        horizon = int(spec.get("horizon", actions_norm.shape[0]))
        actions_norm = self.clip(actions_norm[:horizon, : int(spec["size"])]).astype(np.float32)
        actions = unnormalize(actions_norm, self.document["normalization"]["action"])
        relative = spec.get("relative_state_index") or []
        if any(index >= 0 for index in relative):
            if state is None:
                raise ValueError("Relative actions need the request's state")
            for dim, index in enumerate(relative):
                if index >= 0:
                    actions[:, dim] += np.float32(state[index])
        return actions, actions_norm


@dataclass
class _RunState:
    """What a head graph's binds read during one request."""
    inputs: dict[str, np.ndarray]                       # input:<name>
    tables: dict[str, np.ndarray]                       # table:<name>, row = the step
    buffers: dict[str, Any] = field(default_factory=dict)   # buffer:<name>, graph outputs
    backbone: dict[str, Any] = field(default_factory=dict)  # backbone:<name>, prefix outputs
    pad: np.ndarray | None = None                       # valid prefix rows
    masks: Any = None                                   # mask:<name> -> additive mask
    step: int = 0


class HostActionModel:
    """Runs a compiled ActionModel's graphs on the host, as the engine runs them on the DevKit.

    Args:
        model: The ActionModel whose sima_files hold the graphs.
        eval_mode: EvalMode.SDK runs the quantized Model SDK graphs, EvalMode.FP32 the
            floating-point ones (SOURCE_TO_FP).
        keep_parts: Record every graph's outputs (per-part checks).

    Every graph file is loaded once and kept for later requests.
    """

    def __init__(self, model, eval_mode: EvalMode = EvalMode.SDK, keep_parts: bool = False):
        self.model, self.cfg, self.eval_mode, self.keep_parts = model, model.cfg, eval_mode, keep_parts
        self.policy = PolicyContract(model)
        self.contract = self.policy.document
        self._parts: dict[str, list[np.ndarray]] = {}
        self._networks: dict = {}
        self._step_tables: dict[str, np.ndarray] | None = None
        self._image_processor = None

    @property
    def step_tables(self) -> dict[str, np.ndarray]:
        """The per-step tables written in devkit/vla_config.json, as the engine reads them (a model
        read back for a later pass has none in memory)."""
        if self._step_tables is None:
            document = json.loads((self.model.sima_devkit_path / VLA_CONFIG_FILE_NAME).read_text())
            self._step_tables = {name: np.load(self.model.sima_path / entry["file"])
                                 for name, entry in document["step_tables"].items()}
        return self._step_tables

    @property
    def name(self) -> str:
        """The reference fixtures.json records."""
        return {EvalMode.SDK: "llima-host-sdk", EvalMode.FP32: "llima-host-fp32-graphs"}[self.eval_mode]

    @property
    def image_processor(self) -> Any:
        """The backbone's Qwen image processor, for cameras whose contract patchifies with it."""
        if self._image_processor is None:
            self._image_processor = image_processor_of(self.model, self.contract)
        return self._image_processor

    def embed(self, tokens: np.ndarray) -> np.ndarray:
        """The written embedding rows of ``tokens`` (the table is indexed before it is scaled)."""
        table, scale = self.model.backbone.language_model.get_input_embeddings_tensor(rows=np.asarray(tokens))
        rows = np.asarray(table, np.float32)
        return rows if scale is None else rows * np.asarray(scale, np.float32).reshape(len(rows), -1)

    def _record(self, name: str, outputs: list[np.ndarray]):
        if self.keep_parts:
            self._parts[name] = [np.asarray(o, np.float32) for o in outputs]

    # ------------------------------------------------------------------ backbone

    def prefix(self, images: dict[str, np.ndarray], tokens: np.ndarray, state_row: np.ndarray | None = None
               ) -> tuple[dict[str, Any], np.ndarray]:
        """Run vision and the prefix layers; return the backbone buffers and the prefix pad.

        Args:
            state_row: The state encoder's output, for a prefix with a state segment.
        """
        cfg, backbone = self.cfg, self.model.backbone
        tokens_compiled = cfg.prefix.tokens
        cameras = {camera["key"]: camera for camera in self.contract["cameras"]}
        missing = {key for key in cameras if key not in images}
        vision = VisionModel(cfg.backbone, backbone.vision_model_name, sima_path=self.model.sima_path)
        deepstack: dict[str, list[np.ndarray]] = {}

        def image_rows(key: str) -> np.ndarray:
            features = vision.run_model(self.eval_mode, [camera_input(images[key], cameras[key],
                                                                      self.image_processor)], self._networks)
            self._record(f"vision:{key}", features)
            deepstack[key] = features[1:]
            return features[0]

        hidden, pad, att = assemble_prefix(cfg, missing, image_rows, self.embed(tokens), state_row,
                                           constant_rows=lambda ids: self.embed(np.asarray(ids)))
        mask = additive_mask(make_att_2d_masks(pad, att))[None, None]
        rope = cfg.backbone.lm_cfg.rope_cfg
        table_rows = cfg.backbone.pipeline_cfg.max_num_tokens
        # Multimodal RoPE positions text rows as plain RoPE does: the plain tables are the
        # head's backbone:global_freq_* binds; the prefix rows come from mrope_rows.
        rope_type = "default" if rope.rope_scaling.rope_type == "mrope" else rope.rope_scaling.rope_type
        freq_real, freq_imag = calc_freq_real_imag(
            table_rows, rope_type, rope.rope_theta,
            rope.get_rope_dimension_count("full_attention"), cfg.backbone.lm_cfg.attn_cfg.head_dim,
            asdict(rope.rope_scaling), 0,
        )
        if rope.rope_scaling.mrope_section:
            row_real, row_imag = mrope_rows(cfg, pad, tokens)
        else:
            positions = prefix_positions(pad)
            row_real, row_imag = freq_real[0, 0][positions], freq_imag[0, 0][positions]
        injections = deepstack_rows(cfg, missing, deepstack)
        language = backbone.language_model
        num_tokens = tokens_compiled
        cache_index = group_cache_model_indices(cfg.backbone.pipeline_cfg)[0]
        cache_model = language._get_part_model("cache", num_tokens, token_idx=cache_index)
        x = hidden[None, None]
        buffers: dict[str, Any] = {"global_freq_real": freq_real[0, 0], "global_freq_imag": freq_imag[0, 0]}
        layers = cfg.prefix.num_layers
        post_layers = layers if "hidden" in cfg.prefix.outputs else layers - 1
        for i in range(layers):
            pre = language._get_part_model("pre", num_tokens, layer_idx=i).run_model(
                self.eval_mode, [x, row_real[None, None], row_imag[None, None]], self._networks
            )
            self._record(f"pre_layer{i}", pre)
            buffers[f"cache_key_l{i}"], buffers[f"cache_val_l{i}"] = pre[1], pre[2]
            if i >= post_layers:
                continue
            attention = cache_model.run_model(self.eval_mode, [pre[0], pre[1], mask, pre[2]], self._networks)
            inputs = [x, attention[0]] + ([injections[i][None, None]] if i < len(injections) else [])
            x = language._get_part_model("post", num_tokens, layer_idx=i).run_model(
                self.eval_mode, inputs, self._networks)[0]
            self._record(f"post_layer{i}", [x])
        if "hidden" in cfg.prefix.outputs:
            buffers["prefix_hidden"] = x
        return buffers, pad

    # ----------------------------------------------------------------------- head

    def _port_value(self, part, port: str, shape: tuple[int, ...], bind: str, state: _RunState) -> np.ndarray:
        kind, _, name = bind.partition(":")
        begin = part.begins().get(port)
        if kind == "input":
            value = state.inputs[name]
        elif kind == "buffer":
            value = state.buffers[name]
        elif kind == "table":
            value = state.tables[name][state.step]
        elif kind == "backbone":
            value = state.backbone[name]
            if begin is not None or bind in (Bind.FREQ_REAL, Bind.FREQ_IMAG):
                # A row-indexed buffer (RoPE tables, prefix rows): rows from the begin, else from row 0.
                value = np.asarray(value)
                value = value.reshape(-1, value.shape[-1])
                start = Bind.begin_row(begin, state.pad)
                value = value[start:start + shape[-2]]
        elif kind == "mask":
            value = state.masks(name, shape)
        else:
            raise ValueError(f"Unknown bind {bind!r}")
        return np.asarray(value, np.float32).reshape(shape)

    def _mask(self, pad: np.ndarray) -> Any:
        return lambda name, shape: head_mask(self.cfg, pad, name)

    def run(self, images: dict[str, np.ndarray], state: np.ndarray, instruction: str, noise: np.ndarray,
            tokens: np.ndarray | None = None, state_norm: np.ndarray | None = None) -> HostResult:
        """One request; tokens and state_norm given = model coordinates (as LeRobot made them)."""
        self._parts = {}
        if tokens is None:
            tokens, state_norm = self.policy.model_inputs(state, instruction)
        elif state_norm is not None:
            state_norm = self.policy.clip(np.asarray(state_norm, np.float32))  # normalization.clip, both modes
        tables = self.step_tables
        dt = float(self.cfg.integrator.dt)
        lanes = self.cfg.head.action_lanes
        x = np.asarray(noise, np.float32).reshape(1, 1, self.cfg.head.horizon, lanes)
        state_ = _RunState(inputs={"actions": x, "state": lane_state(state_norm, self.contract)}, tables=tables)
        parts = self.model.head_parts()

        def run_part(part):
            ifms = [self._port_value(part, port, shape, bind, state_)
                    for port, (shape, bind) in part.inputs().items()]
            outputs = part.run_model(self.eval_mode, ifms, self._networks)
            for (port, bind), value in zip(part.outputs().items(), outputs):
                state_.buffers[_buffer_name(bind)] = value
            return outputs

        # The state encoder feeds the prefix's state row, so it runs before the prefix.
        encoders = [part for part in parts if part.PART == STATE_ENCODER_LAYER]
        state_row = None
        for part in encoders:
            outputs = run_part(part)
            self._record(part.model_name, outputs)
            state_row = outputs[0]
        backbone, pad = self.prefix(images, tokens, state_row)
        state_.backbone, state_.pad, state_.masks = backbone, pad, self._mask(pad)
        for part in parts:
            if part.PHASE == "request" and part not in encoders:
                self._record(part.model_name, run_part(part))
        if self.cfg.flow_source is not None:
            # The flow starts where the source puts the draws (conditioning.flow_start).
            x0 = flow_start(self.cfg.flow_source, state_.buffers, x[0, 0])
            self._record("flow_source", [x0])
            x = x0.reshape(x.shape)
            state_.inputs["actions"] = x
        for step in range(self.cfg.num_steps):
            state_.step = step
            for part in parts:
                if part.PHASE == "step":
                    outputs = run_part(part)
                    if step == 0:
                        self._record(part.model_name, outputs)
            velocity = np.asarray(state_.buffers.pop(_buffer_name(Bind.VELOCITY)), np.float32).reshape(x.shape)
            x = x + np.float32(dt) * velocity
            state_.inputs["actions"] = x
        actions, actions_norm = self.policy.actions(x[0, 0], state)
        return HostResult(actions, actions_norm, np.asarray(tokens, np.int32),
                          np.asarray(state_norm, np.float32), self._parts)


class ReferenceRun:
    """The FP32 float pipeline on the host, from the checkpoint (the family's float_reference):
    vision -> prefix backbone -> head x num_steps with the FP32 Euler update. The A65 steps
    follow the policy contract exactly as HostActionModel does."""

    # The reference fixtures.json records.
    name = "llima-host-fp32"

    def __init__(self, model, reference):
        """reference: the family's float_reference."""
        self.model, self.cfg, self.reference = model, model.cfg, reference
        self.policy = PolicyContract(model)
        self.contract = self.policy.document

    def prefix_inputs(self, images: dict[str, np.ndarray], tokens: np.ndarray, state_norm: np.ndarray | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """(hidden [T, width], pad [T], att [T], vision and state rows) of one request."""
        cfg = self.cfg
        cameras = {camera["key"]: camera for camera in self.contract["cameras"]}
        missing = {key for key in cameras if key not in images}
        rows: dict[str, np.ndarray] = {}

        def image_rows(key: str) -> np.ndarray:
            rows[f"vision:{key}"] = self.reference.vision(camera_input(images[key], cameras[key]))
            return rows[f"vision:{key}"]

        state_row = None
        if cfg.prefix.has_state:
            state_row = rows["state_row"] = self.reference.state(lane_state(state_norm, self.contract))
        hidden, pad, att = assemble_prefix(cfg, missing, image_rows, self.reference.embed(tokens), state_row,
                                           constant_rows=lambda ids: self.reference.embed(np.asarray(ids)))
        return hidden, pad, att, rows

    def run(self, images: dict[str, np.ndarray], state: np.ndarray, instruction: str, noise: np.ndarray,
            tokens: np.ndarray | None = None, state_norm: np.ndarray | None = None) -> HostResult:
        if tokens is None:
            tokens, state_norm = self.policy.model_inputs(state, instruction)
        elif state_norm is not None:
            state_norm = self.policy.clip(np.asarray(state_norm, np.float32))  # normalization.clip, both modes
        hidden, pad, att, rows = self.prefix_inputs(images, tokens, state_norm)
        backbone = self.reference.prefix(hidden, make_att_2d_masks(pad, att), prefix_positions(pad))
        dt = np.float32(self.cfg.integrator.dt)
        x = np.asarray(noise, np.float32).copy()
        if self.cfg.flow_source is not None:
            # The reference's prior: its outputs by buffer name (conditioning.SOURCE_LOGITS, ...).
            source = self.reference.source(backbone, pad, lane_state(state_norm, self.contract))
            rows.update({name: np.asarray(value) for name, value in source.items()})
            x = rows["flow_source"] = flow_start(self.cfg.flow_source, source, x)
        for step in range(self.cfg.num_steps):
            x = x + dt * self.reference.velocity(x, step, backbone, pad)
        actions, actions_norm = self.policy.actions(x, state)
        parts = {**{name: [value] for name, value in rows.items()},
                 **{name: [value] for name, value in backbone.items()}}
        return HostResult(actions, actions_norm, np.asarray(tokens, np.int32),
                          np.asarray(state_norm, np.float32), parts)
