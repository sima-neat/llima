"""SmolVLA (LeRobot ``type: smolvla``) as an action-model family.

Everything here is read from the checkpoint's config.json, its LeRobot processor files
and the SmolVLM backbone it names (``vlm_model_name``, config and tokenizer from the
``ActionCompileOptions.tokenizer`` folder, else from the local Hugging Face cache):

* backbone: SmolVLM, first ``num_vlm_layers`` text layers, prefix-only, per-layer K/V out;
* prefix: per camera the image tokens (``empty_cameras`` slots, masked in every request,
  are left out); the instruction padded to ``tokenizer_max_length``; one state row with
  att = 1. Checkpoints with ``add_image_special_tokens`` are refused;
* head: an expert of the pi0.5 head type whose layers alternate joint and cross
  attention (``self_attn_every_n_layers``), conditioned by a concat MLP on the time;
* integrator: ``num_steps`` Euler steps from t = 1 (noise) to t = 0.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action import lerobot
from sima_lmm.model.action.conditioning import Conditioning, EulerSchedule, concat_mlp_fold
from sima_lmm.model.action.image import PADDING_LEFT_TOP
from sima_lmm.model.action.family import (
    ActionCompileOptions, ActionFamily, backbone_files_error,
)
from sima_lmm.model.action.prefix_layout import (
    ExpertAttention,
    PrefixSegment,
    SegmentKind,
    SuffixAttention,
    prefix_rows,
)

FAMILY = "smolvla"
LANGUAGE_KEY = "observation.language"
# LeRobot's SmolVLA applies RoPE with a fixed base (smolvlm_with_expert.apply_rope),
# whatever the backbone config says (SmolVLM2: 100000).
ROPE_THETA = 10000.0
ATTENTION_MODES = ("cross_attn", "self_attn")
# The processor step that ends the task with a newline before tokenizing.
NEWLINE_STEP = "smolvla_new_line_processor"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "vocab.json", "merges.txt")

# Stored (LeRobot) name prefix -> canonical name prefix; None hides the tensors.
WEIGHT_RENAMES: tuple[tuple[str, str | None], ...] = (
    ("model.vlm_with_expert.vlm.lm_head.", None),
    ("model.vlm_with_expert.vlm.model.", "model."),
    ("model.vlm_with_expert.lm_expert.", "action_expert."),
    ("model.state_proj.", "state_proj."),
    ("model.action_in_proj.", "action_in_proj."),
    ("model.action_out_proj.", "action_out_proj."),
    ("model.action_time_mlp_in.", "action_time_mlp_in."),
    ("model.action_time_mlp_out.", "action_time_mlp_out."),
)


def expert_intermediate_size(hidden: int, multiplier: int = 4, multiple_of: int = 256) -> int:
    """LeRobot ``get_intermediate_size``: the expert MLP width for a given hidden width."""
    width = int(multiplier * int(2 * hidden / 3))
    return multiple_of * ((width + multiple_of - 1) // multiple_of)


def _error(message: str) -> ValueError:
    return ValueError(f"SmolVLA: {message}")


@dataclass
class SmolVla(ActionFamily):
    """One SmolVLA checkpoint.

    Attributes:
        checkpoint: The checkpoint directory.
        policy: Its LeRobot config.json.
        vlm: The config.json of the SmolVLM backbone (``vlm_model_name``).
        backbone: Directory holding the backbone's config and tokenizer files.
        options: Compile options.
    """
    checkpoint: Path
    policy: Mapping[str, Any]
    vlm: Mapping[str, Any]
    backbone: Path | None = None
    options: ActionCompileOptions = field(default_factory=ActionCompileOptions)

    name = FAMILY
    source_type = FAMILY

    def __post_init__(self):
        policy = self.policy
        if policy.get("type") != FAMILY:
            raise _error(f"config.json type is {policy.get('type')!r}, expected {FAMILY!r}")
        if policy.get("attention_mode", "cross_attn") not in ATTENTION_MODES:
            raise _error(f"attention_mode {policy.get('attention_mode')!r} is not one of {ATTENTION_MODES}")
        for flag in ("adapt_to_pi_aloha", "use_delta_joint_actions_aloha"):
            if policy.get(flag):
                raise _error(f"config.json enables {flag}, which changes state and actions outside the model")
        if not self.camera_keys:
            raise _error("config.json input_features has no VISUAL feature")
        if self.empty_cameras < 0:
            raise _error(f"empty_cameras = {self.empty_cameras}")
        if self.vlm_layers > self.vlm["text_config"]["num_hidden_layers"]:
            raise _error(
                f"num_vlm_layers = {self.vlm_layers} exceeds the backbone's "
                f"{self.vlm['text_config']['num_hidden_layers']} layers"
            )
        if self.vlm_layers % self.expert_layer_count:
            raise _error(
                f"num_vlm_layers = {self.vlm_layers} is not a multiple of num_expert_layers = {self.expert_layer_count}"
            )
        if self.horizon < int(policy.get("n_action_steps", self.horizon)):
            raise _error("n_action_steps exceeds chunk_size")
        for key, lane in ((lerobot.STATE_KEY, "max_state_dim"), (lerobot.ACTION_KEY, "max_action_dim")):
            if self.feature_size(key) > int(policy[lane]):
                raise _error(f"{key} has {self.feature_size(key)} values, more than {lane} = {policy[lane]}")
        if self.steps <= 0:
            raise _error(f"num_steps must be positive, got {self.steps}")
        if self.tokens_per_image <= 0:
            raise _error(f"image size {self.image_size} gives no image tokens")
        if policy.get("add_image_special_tokens"):
            # The framing tokens would be constant rows gathered from the embedding table, which
            # carries SmolVLA's folded sqrt(hidden) scale; LeRobot leaves them unscaled.
            raise _error("add_image_special_tokens = true is not supported: its image framing rows "
                         "cannot be taken from the scaled embedding table")

    # --------------------------------------------------------------- features

    def feature_size(self, key: str) -> int:
        return lerobot.feature_size(self.policy, key)

    @property
    def camera_keys(self) -> list[str]:
        """Real cameras in the order the model consumes them (config.json input_features)."""
        return lerobot.camera_keys(self.policy)

    @property
    def empty_cameras(self) -> int:
        return int(self.policy.get("empty_cameras", 0))

    @property
    def vlm_layers(self) -> int:
        count = int(self.policy.get("num_vlm_layers", -1))
        return count if count > 0 else int(self.vlm["text_config"]["num_hidden_layers"])

    @property
    def expert_layer_count(self) -> int:
        count = int(self.policy.get("num_expert_layers", -1))
        return count if count > 0 else self.vlm_layers

    @property
    def horizon(self) -> int:
        return int(self.policy["chunk_size"])

    @property
    def steps(self) -> int:
        return self.options.num_steps or int(self.policy["num_steps"])

    # ------------------------------------------------------------------ prefix

    @property
    def image_size(self) -> tuple[int, int]:
        """(height, width) the cameras are resized and padded to."""
        side = int(self.vlm["vision_config"]["image_size"])
        resize = self.policy.get("resize_imgs_with_padding")
        # LeRobot stores the target as (width, height).
        size = (int(resize[1]), int(resize[0])) if resize else (side, side)
        if size != (side, side):
            # A non-square target cannot run even in LeRobot: SmolVLM's connector pixel-shuffles
            # a square token grid. A smaller square one would need a vision tower compiled at that
            # size with interpolated patch positions, which LLiMa does not build.
            raise _error(f"resize_imgs_with_padding {resize} differs from the backbone's {side}x{side} image "
                         "size; LLiMa compiles SmolVLM's vision tower at that square size only (SmolVLM's "
                         "connector needs a square token grid)")
        return size

    @property
    def tokens_per_image(self) -> int:
        height, width = self.image_size
        step = int(self.vlm["vision_config"]["patch_size"]) * int(self.vlm["scale_factor"])
        if height % step or width % step:
            raise _error(f"image size {height}x{width} is not a multiple of patch_size x scale_factor = {step}")
        return (height // step) * (width // step)

    @property
    def embedding_scale(self) -> float:
        """sqrt(hidden), which SmolVLA applies to image and instruction embeddings."""
        return math.sqrt(int(self.vlm["text_config"]["hidden_size"]))

    def prefix_embedding_scales(self) -> dict[str, float]:
        """Factors folded at compile time into the rows of image and language segments: the
        vision connector's last linear and the written token embedding table. Constant rows
        (image framing tokens) stay unscaled."""
        return {SegmentKind.IMAGE: self.embedding_scale, SegmentKind.LANGUAGE: self.embedding_scale}

    def prefix_layers(self) -> int:
        return self.vlm_layers

    def prefix_outputs(self) -> list[str]:
        return ["kv"]

    def prefix_segments(self) -> list[PrefixSegment]:
        # LeRobot fills the empty_cameras slots with masked padding in every request; they
        # are not compiled (exact: positions are cumsum(valid) - 1, masked keys get no weight).
        segments = [PrefixSegment(SegmentKind.IMAGE, self.tokens_per_image, key=key) for key in self.camera_keys]
        segments.append(PrefixSegment(
            SegmentKind.LANGUAGE, int(self.policy["tokenizer_max_length"]), key=LANGUAGE_KEY,
        ))
        segments.append(PrefixSegment(SegmentKind.STATE, 1, att=1, key=lerobot.STATE_KEY))
        return segments

    @property
    def prefix_tokens(self) -> int:
        return prefix_rows(self.prefix_segments())

    # ---------------------------------------------------------------- backbone

    @cached_property
    def _backbone_config(self) -> dict[str, Any]:
        import transformers

        config = transformers.SmolVLMConfig(**copy.deepcopy(dict(self.vlm))).to_dict()
        text = config["text_config"]
        text["num_hidden_layers"] = self.vlm_layers
        text["rope_theta"] = ROPE_THETA
        if "rope_parameters" in text:
            text["rope_parameters"]["rope_theta"] = ROPE_THETA
        return config

    def backbone_hf_config(self) -> dict[str, Any]:
        """The SmolVLM config the prefix is compiled from: the first num_vlm_layers text
        layers, with SmolVLA's RoPE base. Fields the source config leaves to their
        defaults (SmolVLM2 omits the vision tower's depth) are filled in by Transformers.
        Built once; callers get their own copy."""
        return copy.deepcopy(self._backbone_config)

    def image_processor_config(self) -> dict[str, Any]:
        return lerobot.siglip_processor_config(*self.image_size)

    def _tokenizer_source(self) -> Path:
        source = self.options.tokenizer or self.backbone
        if source is None:
            raise _error("no tokenizer directory; pass ActionCompileOptions.tokenizer")
        return Path(source)

    def tokenizer_files(self, staging: Path) -> None:
        """The SmolVLM tokenizer: from ``options.tokenizer``, else the backbone's directory."""
        source = self._tokenizer_source()
        files = [source / name for name in TOKENIZER_FILES if (source / name).is_file()]
        if not any(path.name == "tokenizer.json" for path in files):
            raise FileNotFoundError(f"{source} holds no tokenizer.json")
        staging.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy(path, staging / path.name)

    # -------------------------------------------------------------------- head

    @cached_property
    def _expert_config(self) -> dict[str, Any]:
        text = self._backbone_config["text_config"]
        hidden = int(text["hidden_size"] * float(self.policy.get("expert_width_multiplier", 0.75)))
        return copy.deepcopy({
            **text,
            "hidden_size": hidden,
            "intermediate_size": expert_intermediate_size(hidden),
            "num_hidden_layers": self.expert_layer_count,
            "head_dim": int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]),
            "architectures": ["LlamaForCausalLM"],
            "dtype": "float32",
        })

    def expert_hf_config(self) -> dict[str, Any]:
        """The expert's text config: the backbone's, narrowed by expert_width_multiplier.
        Built once; callers get their own copy."""
        return copy.deepcopy(self._expert_config)

    def expert_layers(self) -> list[dict[str, Any]]:
        """Per expert layer: the backbone layer whose K/V it reads and how it attends."""
        every = int(self.policy.get("self_attn_every_n_layers", -1))
        cross = "cross" in self.policy.get("attention_mode", "cross_attn")
        stride = self.vlm_layers // self.expert_layer_count
        layers = []
        for index in range(self.expert_layer_count):
            kv_layer = index * stride
            joint = not cross or (every > 0 and kv_layer % every == 0)
            layers.append({
                "kv_layer": kv_layer,
                "attention": ExpertAttention.JOINT if joint else ExpertAttention.CROSS,
            })
        return layers

    def head_config(self, layers_per_graph: int | None) -> dict[str, Any]:
        return {
            "type": "expert",
            "num_layers": self.expert_layer_count,
            "layers_per_graph": layers_per_graph or self.expert_layer_count,
            "horizon": self.horizon,
            "action_dim": self.feature_size(lerobot.ACTION_KEY),
            "action_lanes": int(self.policy["max_action_dim"]),
            "conditioning": Conditioning.CONCAT_MLP,
            "expert_layers": self.expert_layers(),
            "suffix_attention": SuffixAttention.CAUSAL,
            "time_embedding": {
                "dim": int(self.expert_hf_config()["hidden_size"]),
                "min_period": float(self.policy.get("min_period", 4e-3)),
                "max_period": float(self.policy.get("max_period", 4.0)),
            },
        }

    def integrator(self) -> EulerSchedule:
        return lerobot.euler_integrator(self.steps)

    def transcribed_from(self) -> dict[str, str]:
        """SmolVLA's host-side rules follow LeRobot's SmolVLAPolicy and processors of this release."""
        return {"lerobot": "0.7.0"}

    def weight_renames(self) -> list[tuple[str, str | None]]:
        return list(WEIGHT_RENAMES)

    def folded_linears(self) -> list[str]:
        # Folded into the head's first graph (one derived linear) and the time_bias table.
        return ["action_in_proj", "action_time_mlp_in"]

    def step_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
        """``time_bias`` [num_steps, expert hidden]: row k = the concat MLP's constant at step k
        (conditioning.concat_mlp_fold).

        Args:
            load: Returns a canonical tensor as FP32 (dequantized if needed).
        """
        time = self.head_config(None)["time_embedding"]
        times = self.integrator().times()
        weight = load("action_time_mlp_in.weight")
        if weight.shape != (time["dim"], 2 * time["dim"]):
            raise _error(
                f"action_time_mlp_in.weight is {list(weight.shape)}, expected [{time['dim']}, {2 * time['dim']}]"
            )
        _, bias = concat_mlp_fold(
            load("action_in_proj.weight"), load("action_in_proj.bias"), weight, load("action_time_mlp_in.bias"),
            times, time["min_period"], time["max_period"],
        )
        return {"time_bias": bias}

    def float_reference(self, vla, load: Callable[[str], np.ndarray]):
        """The FP32 reference model (fixtures and per-part checks)."""
        from sima_lmm.model.action.smolvla_reference import SmolVlaReference

        return SmolVlaReference(vla, load, self.embedding_scale, int(self.vlm["scale_factor"]))

    def check_weight_shapes(self, shapes: Mapping[str, tuple[int, ...]]) -> None:
        """Fail when the checkpoint's expert projections contradict the derived layer kinds (a
        wrong attention_mode or self_attn_every_n_layers); called when the checkpoint is read."""
        expert = self.expert_hf_config()
        kv_width = int(expert["num_key_value_heads"]) * int(expert["head_dim"])
        text = self.backbone_hf_config()["text_config"]
        backbone_kv = int(text["num_key_value_heads"]) * int(text.get("head_dim") or expert["head_dim"])
        for index, layer in enumerate(self.expert_layers()):
            name = f"action_expert.layers.{index}.self_attn.k_proj.weight"
            source = backbone_kv if layer["attention"] == ExpertAttention.CROSS else int(expert["hidden_size"])
            if tuple(shapes.get(name, ())) != (kv_width, source):
                raise _error(
                    f"{name} is {list(shapes.get(name, ()))}, but a {layer['attention']} layer needs "
                    f"[{kv_width}, {source}]; check attention_mode and self_attn_every_n_layers"
                )

    # ---------------------------------------------------------------- contract

    def _tokenizer_settings(self) -> dict[str, Any]:
        path = self._tokenizer_source() / "tokenizer_config.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def policy_contract(self) -> dict[str, Any]:
        """LeRobot SmolVLA preprocessing: resize_with_pad padding on the left and top, so the
        image sits bottom right (bilinear, black), [0, 1] -> [-1, 1]; the task ends with a
        newline and is tokenized by SmolVLM's tokenizer without special tokens around it."""
        tokenizer = lerobot.processor_config(self.checkpoint, "policy_preprocessor", "tokenizer_processor")
        max_tokens = lerobot.instruction_max_tokens(self.checkpoint, int(self.policy["tokenizer_max_length"]))
        settings = self._tokenizer_settings()
        height, width = self.image_size
        return {
            "cameras": [lerobot.camera_entry(self.policy, key, order, height, width, PADDING_LEFT_TOP)
                        for order, key in enumerate(self.camera_keys)],
            "instruction": {
                "tokenizer": "devkit/tokenizer.json",
                "max_tokens": max_tokens,
                # LeRobot leaves the side to the tokenizer (SmolVLM2: left).
                "truncation": str(settings.get("truncation_side", "right")) if tokenizer.get("truncation", True)
                else "none",
                "add_bos": bool(settings.get("add_bos_token", False)),
                "append_newline": lerobot.processor_step(self.checkpoint, "policy_preprocessor", NEWLINE_STEP)
                is not None,
                "template": "{task}",
                "state_bins": 0,
            },
            **lerobot.io_contract(self.checkpoint, self.policy, self.horizon),
        }

    def policy_files(self, directory: Path) -> None:
        lerobot.copy_policy_files(self.checkpoint, directory)


# Family-specific compile options SmolVLA reads (family.FAMILY_OPTIONS): the backbone's files folder.
OPTIONS = frozenset({"tokenizer"})


# ------------------------------------------------------------------------ files


def matches(policy: Mapping[str, Any]) -> bool:
    return policy.get("type") == FAMILY


def backbone_directory(policy: Mapping[str, Any]) -> Path:
    """``vlm_model_name``'s config and tokenizer files in the local Hugging Face cache."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repository = policy["vlm_model_name"]
    try:
        directory = Path(snapshot_download(
            repository, local_files_only=True, allow_patterns=["config.json", *TOKENIZER_FILES],
        ))
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError(
            f"The SmolVLA backbone {repository} is not in the local Hugging Face cache; download its "
            f"config and tokenizer files (hf download {repository} config.json {' '.join(TOKENIZER_FILES)}), "
            "or pass a folder holding them with --tokenizer"
        ) from error
    return directory


# The backbone files SmolVLA cannot do without.
_REQUIRED_FILES = ("config.json", "tokenizer.json")


def load(checkpoint: Path, policy: dict[str, Any], options: ActionCompileOptions) -> SmolVla:
    """A SmolVLA checkpoint (its config.json read by the caller) and its backbone's config, from
    ``options.tokenizer`` when given, else from the local Hugging Face cache."""
    checkpoint = Path(checkpoint)
    backbone = Path(options.tokenizer) if options.tokenizer is not None else backbone_directory(policy)
    missing = [name for name in _REQUIRED_FILES if not (backbone / name).is_file()]
    if missing and options.tokenizer is not None:
        raise backbone_files_error("SmolVLA", backbone, missing)
    if missing:
        raise FileNotFoundError(f"The SmolVLA backbone directory {backbone} has no {', '.join(missing)}")
    vlm = json.loads((backbone / "config.json").read_text())
    return SmolVla(checkpoint=checkpoint, policy=policy, vlm=vlm, backbone=backbone, options=options)
