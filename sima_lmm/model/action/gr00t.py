"""NVIDIA Isaac-GR00T family: checkpoint recognition, DiT head config, weights and contract.

A GR00T checkpoint is a VLM backbone plus a DiT action head. Versions differ in their
backbone and in config values only; the head is described entirely by config.json:

    N1.7  Cosmos-Reason2 (Qwen3-VL), layer 16, 4 context layers, 32 blocks, 4 steps, horizon 40
    N1.6  Eagle-Block2A, layer 16, no context layers, 32 blocks, 4 steps, horizon 50
    N1.5  Eagle 2.5, layer 12, 4 context layers, 16 blocks, 4 steps, horizon 16

so adding N1.6 or N1.5 is a backbone addition (an LLiMa VLM type), not a head change.
"""

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action.dit_head import DIT, DitHeadConfig, step_tables
from sima_lmm.model.action.conditioning import EulerSchedule
from sima_lmm.model.action.family import ActionCompileOptions, ActionFamily, backbone_files_error
from sima_lmm.model.action.gr00t_eagle import EAGLE_BLOCK2A_2B_V2, EAGLE_WEIGHT_RENAMES
from sima_lmm.model.action.gr00t_lerobot import action_names, write_lerobot_pipelines
from sima_lmm.model.action.prefix_layout import PrefixSegment, PrefixTokenMask, SegmentKind


# Embodiment tag -> category row of N1.7's encoder and decoder weights, for checkpoints
# without embodiment_id.json.
N17_EMBODIMENTS = {
    "oxe_droid_relative_eef_relative_joint": 24,
    "xdof_relative_eef_relative_joint": 27,
    "xdof_relative_eef_relative_joint_subtask": 27,
    "real_g1_relative_eef_relative_joints": 25,
    "real_r1_pro_sharpa_relative_eef": 26,
    "real_r1_pro_sharpa_relative_eef_human": 26,
    "real_r1_pro_sharpa_relative_eef_maxinsights": 26,
    "real_r1_pro_sharpa_relative_eef_mecka": 26,
    "unitree_g1_full_body_with_waist_height_nav_cmd": 25,
    "simpler_env_google": 0,
    "simpler_env_widowx": 1,
    "libero_sim": 2,
    "new_embodiment": 10,
}


def no_range(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Isaac-GR00T's "no range" test of min-max normalization (gr00t/data/utils.py,
    normalize_values_minmax: ``~np.isclose(max, min)`` selects the normalized dimensions, with
    numpy's default tolerances); such a dimension normalizes to 0."""
    return np.isclose(np.asarray(high, np.float64), np.asarray(low, np.float64))


@dataclass(frozen=True)
class BackboneLayout:
    """How a GR00T backbone sees a request: its chat message, its image processor and what the
    head reads.

    Attributes:
        chat_start: Text before the first segment.
        chat_end: Text after the last segment.
        image_start: Text before one camera's image tokens ("{}" = its 1-based number).
        image_end: Text after them.
        instruction_first: The instruction comes before the images (else after them).
        resize_factor: Two backbone-config paths whose product is the image pixels per image
            token along a side (the processor's resize multiple).
        pixel_bounds: (min, max) pixels the processor resizes within, when it fixes them;
            None reads them from preprocessor_config.json.
        always_letter_box: The eval transform letterboxes whatever processor_config.json says.
        patchify: The contract's camera patchify.
        encoder_resize: The contract's camera encoder_resize (the reference's integer resize).
        reads_after_final_norm: The head reads the prefix output after the language model's
            final norm (else before it).
    """

    chat_start: str
    chat_end: str
    image_start: str
    image_end: str
    instruction_first: bool
    resize_factor: tuple[str, str]
    pixel_bounds: tuple[int, int] | None
    always_letter_box: bool
    patchify: str
    encoder_resize: str
    reads_after_final_norm: bool


# Qwen3-VL (Cosmos-Reason2) as GR00T N1.7 prompts it: one user message, each camera between
# vision markers, then the instruction; the Qwen2-VL image processor (torch's antialiased uint8
# bicubic); the head reads the hidden state before the final norm.
QWEN3_VL_LAYOUT = BackboneLayout(
    chat_start="<|im_start|>user\n", chat_end="<|im_end|>\n",
    image_start="<|vision_start|>", image_end="<|vision_end|>", instruction_first=False,
    resize_factor=("vision_config.patch_size", "vision_config.spatial_merge_size"), pixel_bounds=None,
    always_letter_box=False, patchify="qwen", encoder_resize="torch_bicubic", reads_after_final_norm=False,
)

# Eagle-Block2A-2B-v2 as GR00T N1.6 prompts it (Isaac-GR00T n1.6.1-release): the chat template
# (Eagle-Block2A-2B-v2/chat_template.json) adds a system message before a first user message, whose
# text comes before its images; the processor writes each image as "<image N><img>" + tokens +
# "</img>" and resizes with Pillow's bicubic to multiples of 28 within 4 x 28^2 .. 4096 x 28^2 pixels
# (processing_eagle3_vl.py IMAGE_FACTOR, MIN_PIXELS, MAX_PIXELS); the eval transform always
# letterboxes (gr00t_n1d6/image_augmentations.py); the backbone returns hidden_states[-1], after
# the final norm (modules/eagle_backbone.py).
EAGLE_LAYOUT = BackboneLayout(
    chat_start="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
    chat_end="<|im_end|>\n", image_start="<image {}><img>", image_end="</img>", instruction_first=True,
    resize_factor=("vision_config.patch_size", "downsample_factor"), pixel_bounds=(4 * 28 * 28, 4096 * 28 * 28),
    always_letter_box=True, patchify="siglip2", encoder_resize="pillow_bicubic", reads_after_final_norm=True,
)


@dataclass(frozen=True)
class Gr00tVersion:
    """Backbone of one GR00T version.

    Attributes:
        name: Version label.
        backbone_type: LLiMa VLM type of the backbone, or None when LLiMa has no builder yet.
        backbone_models: Hugging Face IDs accepted as the backbone (config.json model_name).
        embodiments: Embodiment tag -> category row, for checkpoints without embodiment_id.json.
        layout: How the backbone sees a request.
        backbone_renames: Stored backbone prefix -> canonical prefix, after the head's.
        backbone_config: The backbone's configuration when LLiMa writes it out (Eagle ships
            inside Isaac-GR00T); None reads config.json from the backbone directory.
    """

    name: str
    backbone_type: str | None
    backbone_models: tuple[str, ...]
    embodiments: dict[str, int] = field(default_factory=dict, hash=False)
    layout: BackboneLayout = QWEN3_VL_LAYOUT
    backbone_renames: tuple[tuple[str, str | None], ...] = ()
    backbone_config: dict[str, Any] | None = field(default=None, hash=False)


# config.json "model_type" -> version.
VERSIONS = {
    "Gr00tN1d7": Gr00tVersion(
        "N1.7", "vlm-qwen3_vl", ("nvidia/Cosmos-Reason2-2B",), N17_EMBODIMENTS,
        # Backbone tensors keep their Hugging Face Qwen3-VL names.
        backbone_renames=(("backbone.model.", ""),),
    ),
    "Gr00tN1d6": Gr00tVersion(
        "N1.6", "vlm-eagle", ("nvidia/Eagle-Block2A-2B-v2",), layout=EAGLE_LAYOUT,
        # The head reads the prefix after the language model's final norm.
        backbone_renames=(("backbone.model.language_model.model.norm.", "dit.backbone_norm."),
                          *EAGLE_WEIGHT_RENAMES),
        backbone_config=EAGLE_BLOCK2A_2B_V2,
    ),
    "Gr00tN1d5": Gr00tVersion("N1.5", None, ()),
}

# Stored head prefix -> canonical prefix, first match wins (checkpoint.checkpoint_view); the
# version's backbone renames follow.
WEIGHT_RENAMES: list[tuple[str, str | None]] = [
    ("action_head.vl_self_attention.transformer_blocks.", "dit.context."),
    ("action_head.vlln.", "dit.context_norm."),
    ("action_head.model.transformer_blocks.", "dit.blocks."),
    ("action_head.model.timestep_encoder.timestep_embedder.", "dit.timestep."),
    ("action_head.model.", "dit.out."),
    ("action_head.", "dit."),
]


FAMILY = "gr00t"
STATE_KEY = "observation.state"
LANGUAGE_KEY = "observation.language"
ACTION_KEY = "action"
CAMERA_PREFIX = "observation.images."
# Instruction rows compiled into the prefix unless ActionCompileOptions.max_instruction_tokens
# sets them: a compile choice (GR00T has no trained instruction length), and a longer prompt
# is refused, never cut.
INSTRUCTION_TOKENS = 64
# GR00T's instruction when a request has none.
DEFAULT_INSTRUCTION = "Perform the task."
# DiT blocks per compiled graph. Measured on N1.7 (simulated): 4 blocks = 1.305 M cycles and
# 110 MB per graph, 8 = 2.654 M and 221 MB (+1.7 % cycles per step for 4 fewer jobs; compile
# 2:06 vs 4:32, 3.5 vs 4.0 GB), 16 = 5.451 M and 447 MB (+4.4 %; 8:14, 6.5 GB).
BLOCKS_PER_GRAPH = 4
# Files of the backbone's Hugging Face repository LLiMa reads.
_BACKBONE_FILES = (
    "config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "chat_template.json",
)
# Linears folded into step tables (never compiled as graphs).
_TIMESTEP_LINEARS = ("dit.timestep.linear_1", "dit.timestep.linear_2", "dit.out.proj_out_1")
# Normalized state and actions are clipped to this range (policy contract normalization.clip).
NORMALIZATION_CLIP = (-1.0, 1.0)


def _error(message: str) -> ValueError:
    return ValueError(f"GR00T: {message}")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"GR00T checkpoint file missing: {path}") from None


# Family-specific compile options GR00T reads (family.FAMILY_OPTIONS): the embodiment, the camera
# size and the backbone's files folder.
OPTIONS = frozenset({"embodiment", "camera_size", "tokenizer"})


def matches(config: dict[str, Any]) -> bool:
    """Whether a checkpoint config.json describes a GR00T policy."""
    return config.get("model_type") in VERSIONS


def version(config: dict[str, Any]) -> Gr00tVersion:
    """The checkpoint's version; refuse versions whose backbone LLiMa cannot build."""
    model_type = config.get("model_type")
    if model_type not in VERSIONS:
        raise ValueError(f"Not a GR00T checkpoint: model_type={model_type!r}")
    selected = VERSIONS[model_type]
    if selected.backbone_type is None:
        raise ValueError(
            f"GR00T {selected.name} needs its Eagle backbone, which LLiMa does not support yet; "
            "supported: " + ", ".join(v.name for v in VERSIONS.values() if v.backbone_type)
        )
    model_name = str(config.get("model_name", "")).rstrip("/")
    if model_name not in selected.backbone_models:
        raise ValueError(
            f"GR00T {selected.name} backbone {model_name!r} is not supported; "
            f"expected one of {list(selected.backbone_models)}"
        )
    return selected


def dit_config(
    config: dict[str, Any],
    embodiment_tag: str,
    embodiment: int,
    *,
    num_steps: int | None = None,
    blocks_per_graph: int = BLOCKS_PER_GRAPH,
    kv_blocks_per_graph: int = 2,
    backbone_norm: bool = False,
    backbone_norm_eps: float = 1e-6,
) -> DitHeadConfig:
    """DitHeadConfig from a GR00T config.json; num_steps overrides num_inference_timesteps;
    backbone_norm: the head applies the backbone's final RMSNorm (epsilon backbone_norm_eps)."""
    if config.get("use_future_tokens"):
        raise ValueError("GR00T future tokens are not supported")
    if int(config.get("state_history_length", 1)) != 1:
        raise ValueError("GR00T state history longer than one step is not supported")
    if not 0 <= embodiment < int(config.get("max_num_embodiments", 32)):
        raise ValueError(f"GR00T embodiment row {embodiment} is outside the checkpoint's embodiments")
    dit = config["diffusion_model_cfg"]
    if dit.get("norm_type", "ada_norm") != "ada_norm" or dit.get("positional_embeddings"):
        raise ValueError(f"Unsupported GR00T DiT form: {dit}")
    blocks = int(dit["num_layers"])
    if config.get("use_alternate_vl_dit"):
        if not dit.get("interleave_self_attention"):
            raise ValueError("GR00T alternate VL DiT requires interleave_self_attention")
        period = 2 * int(config.get("attend_text_every_n_blocks", 2))
        text, image = PrefixTokenMask.TEXT, PrefixTokenMask.IMAGE
        sources = tuple(None if i % 2 else (text if i % period == 0 else image) for i in range(blocks))
    else:
        interleave = dit.get("interleave_self_attention", False)
        sources = tuple(None if interleave and i % 2 else PrefixTokenMask.VALID for i in range(blocks))
    context = config.get("vl_self_attention_cfg") or {}
    context_layers = int(context.get("num_layers", 0))
    if not config.get("use_vl_self_attention", True):
        context_layers = 0
    if context.get("positional_embeddings") and context_layers:
        raise ValueError("GR00T context positional embeddings are not supported")
    steps = int(config["num_inference_timesteps"]) if num_steps is None else num_steps
    width = int(dit["num_attention_heads"]) * int(dit["attention_head_dim"])
    if int(config.get("input_embedding_dim", width)) != width:
        raise ValueError(
            f"GR00T input_embedding_dim {config['input_embedding_dim']} differs from "
            f"the DiT width {width}"
        )
    return DitHeadConfig(
        width=width,
        num_heads=int(dit["num_attention_heads"]),
        block_sources=sources,
        context_width=int(config["backbone_embedding_dim"]),
        context_layers=context_layers,
        context_heads=int(context.get("num_attention_heads", 1)),
        context_norm=bool(config.get("use_vlln", True)),
        output_dim=int(dit["output_dim"]),
        hidden_size=int(config["hidden_size"]),
        state_dim=int(config["max_state_dim"]),
        action_dim=int(config["max_action_dim"]),
        horizon=int(config["action_horizon"]),
        num_steps=steps,
        embodiment=embodiment,
        embodiment_tag=embodiment_tag,
        timestep_buckets=int(config.get("num_timestep_buckets", 1000)),
        position_embedding=bool(config.get("add_pos_embed", True)),
        blocks_per_graph=blocks_per_graph,
        kv_blocks_per_graph=kv_blocks_per_graph,
        backbone_norm=backbone_norm,
        backbone_norm_eps=backbone_norm_eps,
    )


def _resize_shortest_edge(height: int, width: int, edge: int) -> tuple[int, int]:
    """GR00T's albumentations resize: the shortest edge to ``edge``, aspect kept, sides rounded."""
    shortest = min(height, width)
    if shortest == edge:
        return height, width
    scale = edge / float(shortest)
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def crop_fraction(kwargs: dict[str, Any]) -> float | None:
    """The eval transform's centre-crop fraction (crop_fraction, else image_crop_size / target)."""
    fraction = kwargs.get("crop_fraction")
    if fraction is None and kwargs.get("image_crop_size") is not None:
        fraction = kwargs["image_crop_size"][0] / float(kwargs["image_target_size"][0])
    return fraction


def transformed_image_size(kwargs: dict[str, Any], height: int, width: int) -> tuple[int, int]:
    """Size of a camera image after GR00T N1.7's albumentations eval transform
    (processor_config.json kwargs): optional letterbox to a square, the shortest edge to
    shortest_image_edge, a centre crop of crop_fraction (floored sides), the shortest edge
    again; the aspect ratio is kept."""
    if kwargs.get("letter_box_transform"):
        height = width = max(height, width)
    edge = int(kwargs.get("shortest_image_edge") or kwargs["image_target_size"][0])
    height, width = _resize_shortest_edge(height, width, edge)
    fraction = crop_fraction(kwargs)
    if fraction is not None and 0.0 < fraction < 1.0:
        height, width = max(1, int(height * fraction)), max(1, int(width * fraction))
    return _resize_shortest_edge(height, width, edge)


@dataclass(frozen=True)
class ActionGroup:
    """One state/action group of the embodiment, in modality.json order."""

    key: str
    width: int
    relative: bool


@dataclass
class Gr00t(ActionFamily):
    """One Isaac-GR00T checkpoint (sima_lmm.model.action.family.ActionFamily), its files read
    once by load().

    The backbone's configuration, image processor and tokenizer come from its Hugging
    Face repository (config.json ``model_name``): ``ActionCompileOptions.tokenizer`` names
    a directory holding those files, else they are read from the local Hugging Face cache.

    The prefix is the Qwen chat message GR00T builds: per (frame, camera) an image between
    vision markers, then the instruction, all causal (att = 1).

    Attributes:
        checkpoint: The checkpoint directory.
        policy: Its config.json.
        options: The compile options.
        kwargs: processor_config.json processor_kwargs.
        tag: The compiled embodiment.
        embodiment_id: Its category row in the encoder and decoder weights.
        statistics: statistics.json of the embodiment.
        backbone_dir: Directory of the backbone's Hugging Face files.
        backbone: The backbone's config.json.
        image_processor: The backbone's preprocessor_config.json.
        version: The checkpoint's GR00T version.
        action_feature_names: The dataset's action names (ActionCompileOptions.dataset), or None.
    """

    checkpoint: Path
    policy: dict[str, Any]
    options: ActionCompileOptions
    kwargs: dict[str, Any]
    tag: str
    embodiment_id: int
    statistics: dict[str, Any]
    backbone_dir: Path
    backbone: dict[str, Any]
    image_processor: dict[str, Any]
    version: Gr00tVersion
    action_feature_names: list[str] | None = None

    name = FAMILY
    source_type = ""

    def __post_init__(self):
        if not self.kwargs.get("use_albumentations"):
            raise _error(
                "processor_config.json has use_albumentations false; its square torch resize "
                "(square_crop) is not supported, only the albumentations eval transform"
            )
        if not (self.kwargs.get("shortest_image_edge") or self.kwargs.get("image_target_size")):
            raise _error("processor_config.json has neither shortest_image_edge nor image_target_size")
        # Isaac-GR00T's processors default to min/max bounds (use_percentiles) and to clipping the
        # normalized state (clip_outliers); the contract always clips it to NORMALIZATION_CLIP.
        if not self.kwargs.get("clip_outliers", True):
            raise _error("processor_config.json has clip_outliers false; the normalized state is always "
                         "clipped to [-1, 1]")
        self.modality = self.kwargs["modality_configs"][self.tag]
        state = self.modality["state"]
        # Isaac-GR00T's state processor encodes these groups as (sin, cos) instead of normalizing
        # them (with apply_sincos_state_encoding), or normalizes them by mean/std.
        if self.kwargs.get("apply_sincos_state_encoding", self.policy.get("apply_sincos_state_encoding")) \
                and state.get("sin_cos_embedding_keys"):
            raise _error(f"embodiment {self.tag} encodes state groups {state['sin_cos_embedding_keys']} as "
                         "sin/cos; that state encoding is not implemented yet")
        if state.get("mean_std_embedding_keys"):
            raise _error(f"embodiment {self.tag} normalizes state groups {state['mean_std_embedding_keys']} by "
                         "mean/std; per-group normalization modes are not implemented yet")
        # Its action processor likewise returns these groups as x * std + mean, unclipped.
        action_mean_std = self.modality["action"].get("mean_std_embedding_keys")
        if action_mean_std:
            raise _error(f"embodiment {self.tag} normalizes action groups {action_mean_std} by mean/std; "
                         "per-group normalization modes are not implemented yet")
        deltas = list(self.modality["video"]["delta_indices"])
        if deltas != [0]:
            raise _error(
                f"embodiment {self.tag} reads camera history (delta_indices {deltas}); "
                "only the current frame is supported"
            )
        layers = self.backbone.get("text_config", {}).get("num_hidden_layers", 0)
        if layers <= self.prefix_layers():
            raise _error(f"the backbone has {layers} language layers; the head reads layer {self.prefix_layers()}")
        self.groups = self._action_groups()
        self.instruction_tokens = self.options.max_instruction_tokens or INSTRUCTION_TOKENS

    # ----------------------------------------------------------------- features

    @property
    def views(self) -> list[str]:
        return list(self.modality["video"]["modality_keys"])

    @property
    def decoded_horizon(self) -> int:
        """Actions per chunk the policy returns (the action delta_indices)."""
        return len(self.modality["action"]["delta_indices"])

    @property
    def camera_size(self) -> tuple[int, int]:
        """The cameras' (height, width); the albumentations transform keeps their aspect ratio."""
        if self.options.camera_size is None:
            raise _error(
                "the image transform keeps the camera's aspect ratio, so the compiled image size depends on "
                "the camera size; give it with llima-compile --data <LeRobot dataset> or "
                "ActionCompileOptions(camera_size=(height, width))"
            )
        return tuple(int(v) for v in self.options.camera_size)

    @property
    def layout(self) -> BackboneLayout:
        return self.version.layout

    @property
    def _transform_kwargs(self) -> dict[str, Any]:
        return {**self.kwargs, "letter_box_transform": True} if self.layout.always_letter_box else self.kwargs

    @cached_property
    def image_size(self) -> list[int]:
        """Size of the images the backbone is compiled for: the camera after GR00T's transform,
        resized by the backbone's image processor (smart_resize) to its patch grid."""
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        height, width = transformed_image_size(self._transform_kwargs, *self.camera_size)
        if self.layout.pixel_bounds is not None:
            low, high = self.layout.pixel_bounds
        else:
            size = self.image_processor.get("size") or {}
            low = int(self.image_processor.get("min_pixels") or size["shortest_edge"])
            high = int(self.image_processor.get("max_pixels") or size["longest_edge"])
        # Both processors resize by Qwen2-VL's rule with their own factor and bounds.
        return list(smart_resize(height, width, factor=self._patch_factor, min_pixels=low, max_pixels=high))

    @property
    def _patch_factor(self) -> int:
        """Image pixels per image token along each side."""
        factor = 1
        for path in self.layout.resize_factor:
            value: Any = self.backbone
            for key in path.split("."):
                value = value[key]
            factor *= int(value)
        return factor

    @cached_property
    def head(self) -> DitHeadConfig:
        return dit_config(
            self.policy, self.tag, self.embodiment_id, num_steps=self.options.num_steps,
            blocks_per_graph=self.options.layers_per_graph or BLOCKS_PER_GRAPH,
            backbone_norm=self.layout.reads_after_final_norm,
            backbone_norm_eps=float(self.backbone["text_config"].get("rms_norm_eps", 1e-6)),
        )

    # ---------------------------------------------------------------- backbone

    def backbone_hf_config(self) -> dict[str, Any]:
        return self.backbone

    def image_resolution(self) -> list[int]:
        return self.image_size

    def image_processor_config(self) -> dict[str, Any]:
        return self.image_processor

    def tokenizer_files(self, staging: Path) -> None:
        staging.mkdir(parents=True, exist_ok=True)
        for name in _BACKBONE_FILES:
            if name not in ("config.json", "preprocessor_config.json"):
                source = self.backbone_dir / name
                if source.is_file():
                    shutil.copy(source, staging / name)
        if not (staging / "tokenizer.json").is_file():
            self._tokenizer.save(str(staging / "tokenizer.json"))

    @cached_property
    def _tokenizer(self):
        """The backbone's tokenizer (tokenizers.Tokenizer): tokenizer.json, else built from the
        vocabulary, merges and added tokens (Eagle ships no tokenizer.json)."""
        from tokenizers import Tokenizer

        if (self.backbone_dir / "tokenizer.json").is_file():
            return Tokenizer.from_file(str(self.backbone_dir / "tokenizer.json"))
        import transformers

        tokenizer = transformers.AutoTokenizer.from_pretrained(self.backbone_dir).backend_tokenizer
        # A tokenizer built from these files depends on the installed transformers: check it.
        vocab = _read_json(self.backbone_dir / "vocab.json")
        added_path = self.backbone_dir / "added_tokens.json"
        added = _read_json(added_path) if added_path.is_file() else {}
        expected = len(set(vocab.values()) | set(added.values()))
        size = tokenizer.get_vocab_size(with_added_tokens=True)
        split = [token for token in added if len(tokenizer.encode(token, add_special_tokens=False).ids) != 1]
        if size != expected or split:
            raise _error(
                f"transformers {transformers.__version__} built a tokenizer from {self.backbone_dir} with "
                f"{size} tokens (vocab.json and added_tokens.json hold {expected})"
                + (f"; these added tokens do not encode to one id: {split}" if split else "")
            )
        return tokenizer

    def _token_ids(self, text: str) -> tuple[int, ...]:
        return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)

    # ------------------------------------------------------------------ prefix

    def prefix_layers(self) -> int:
        """Backbone layers the head reads: the output of layer select_layer - 1, before the final norm."""
        layers = self.policy.get("select_layer")
        if not isinstance(layers, int) or layers <= 0:
            raise _error(f"select_layer must be a positive integer; got {layers!r}")
        return layers

    def prefix_outputs(self) -> list[str]:
        return ["hidden"]

    def prefix_segments(self) -> list[PrefixSegment]:
        """The chat message the backbone was trained on (the version's layout): chat_start, the
        instruction and per camera image_start, its image tokens, image_end (in the layout's
        order), chat_end; all causal (att = 1)."""
        def constant(text: str) -> PrefixSegment:
            ids = self._token_ids(text)
            return PrefixSegment(SegmentKind.CONSTANT, len(ids), att=1, tokens=ids)

        height, width = self.image_size
        image_tokens = (height // self._patch_factor) * (width // self._patch_factor)
        language = PrefixSegment(SegmentKind.LANGUAGE, self.instruction_tokens, att=1, key=LANGUAGE_KEY)
        images = []
        for number, view in enumerate(self.views, start=1):
            images += [constant(self.layout.image_start.format(number)),
                       PrefixSegment(SegmentKind.IMAGE, image_tokens, att=1, key=CAMERA_PREFIX + view),
                       constant(self.layout.image_end)]
        middle = [language, *images] if self.layout.instruction_first else [*images, language]
        return [constant(self.layout.chat_start), *middle, constant(self.layout.chat_end)]

    # -------------------------------------------------------------------- head

    def head_config(self, layers_per_graph: int | None) -> dict[str, Any]:
        # layers_per_graph is options.layers_per_graph, which self.head already reads.
        return {"type": DIT, **asdict(self.head)}

    def integrator(self) -> EulerSchedule:
        steps = self.head.num_steps
        return EulerSchedule(num_steps=steps, t_start=0.0, dt=1.0 / steps)

    def weight_renames(self) -> list[tuple[str, str | None]]:
        return WEIGHT_RENAMES + list(self.version.backbone_renames)

    def folded_linears(self) -> list[str]:
        return list(_TIMESTEP_LINEARS) + [f"dit.blocks.{i}.norm1.linear" for i in range(self.head.num_blocks)]

    def step_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
        return step_tables(self.head, load)

    # ---------------------------------------------------------------- contract

    @cached_property
    def state_groups(self) -> list[tuple[str, int]]:
        """(key, width) of the embodiment's state groups, in modality.json order."""
        return [(key, int(np.asarray(self.statistics["state"][key]["mean"]).shape[-1]))
                for key in self.modality["state"]["modality_keys"]]

    def _action_groups(self) -> list[ActionGroup]:
        """The action groups. A relative action adds the state at the same index, so relative
        actions need the same groups for state and action; absolute ones do not."""
        state_keys = tuple(self.modality["state"]["modality_keys"])
        action = self.modality["action"]
        action_keys = tuple(action["modality_keys"])
        configs = action.get("action_configs") or [{}] * len(action_keys)
        use_relative = bool(self.kwargs.get("use_relative_action", False))
        groups = []
        for key, entry in zip(action_keys, configs, strict=True):
            relative = use_relative and str(entry.get("rep", "")).lower() == "relative"
            if relative and str(entry.get("type", "NON_EEF")).upper() == "EEF":
                raise _error(
                    f"action group {key!r} is a relative end-effector pose ({entry.get('format')}); "
                    "only relative joint-space groups are supported"
                )
            width = np.asarray(self.statistics["action"][key]["mean"]).shape[-1]
            groups.append(ActionGroup(key, int(width), relative))
        if any(g.relative for g in groups) and state_keys != action_keys:
            raise _error(f"relative actions need the same state and action groups: {state_keys} / {action_keys}")
        return groups

    @cached_property
    def normalization(self) -> dict[str, np.ndarray]:
        """Statistics for normalized = 2 (x - low) / (high - low) - 1, then clipped to [-1, 1].

        State and absolute actions use q01/q99 (min/max without use_percentiles); relative
        actions use the per-horizon min/max of statistics.json "relative_action". Returns
        state_low/high [S] and action_low/high [horizon, A], and state_no_range [S] /
        action_no_range [horizon, A]: the dimensions Isaac-GR00T normalizes to 0 because their
        bounds are np.isclose (gr00t/data/utils.py normalize_values_minmax), decided on the
        statistics as stored, before the float32 cast.
        """
        statistics, horizon = self.statistics, self.decoded_horizon
        absolute = ("q01", "q99") if self.kwargs.get("use_percentiles", False) else ("min", "max")
        state_low = np.concatenate([np.asarray(statistics["state"][key][absolute[0]], np.float64)
                                    for key, _ in self.state_groups])
        state_high = np.concatenate([np.asarray(statistics["state"][key][absolute[1]], np.float64)
                                     for key, _ in self.state_groups])
        action_low, action_high = [], []
        for g in self.groups:
            section, low, high = ("relative_action", "min", "max") if g.relative else ("action", *absolute)
            values = statistics[section][g.key]
            for bound, out in ((low, action_low), (high, action_high)):
                array = np.asarray(values[bound], dtype=np.float64)
                if array.ndim == 2 and array.shape[0] < horizon:
                    raise _error(f"{section}.{g.key}.{bound} covers {array.shape[0]} steps; horizon is {horizon}")
                array = array[:horizon] if array.ndim == 2 else np.broadcast_to(array, (horizon, g.width))
                out.append(array)
        action_low, action_high = np.concatenate(action_low, axis=1), np.concatenate(action_high, axis=1)
        return {
            "state_low": state_low.astype(np.float32),
            "state_high": state_high.astype(np.float32),
            "action_low": action_low.astype(np.float32),
            "action_high": action_high.astype(np.float32),
            "state_no_range": no_range(state_low, state_high),
            "action_no_range": no_range(action_low, action_high),
        }

    @property
    def bounds_are_percentiles(self) -> dict[str, bool]:
        """Whether each normalized feature's bounds are percentiles (q01/q99) rather than min/max:
        state and absolute actions follow use_percentiles; relative actions are always min/max."""
        percentiles = bool(self.kwargs.get("use_percentiles", False))
        return {"state": percentiles, "action": percentiles and not any(g.relative for g in self.groups)}

    def _normalization_entry(self, feature: str, key: str, low: np.ndarray, high: np.ndarray,
                             mask: np.ndarray) -> dict[str, Any]:
        # "quantiles" (q01/q99) only when every bound of the feature is a percentile. Otherwise
        # "min_max", the name that claims less: the lower and upper bounds the reference
        # normalizes with. For a percentile checkpoint with relative action groups, the absolute
        # groups' bounds are still their 1st and 99th percentiles. The arithmetic is the same.
        names = ("quantiles", "q01", "q99") if self.bounds_are_percentiles[feature] else ("min_max", "min", "max")
        entry = {"key": key, "mode": names[0], names[1]: low.tolist(), names[2]: high.tolist()}
        if mask.any():
            entry["no_range"] = mask.tolist()
        entry["source"] = "statistics.json"
        return entry

    def _relative_mask(self) -> list[bool]:
        return [g.relative for g in self.groups for _ in range(g.width)]

    def policy_contract(self) -> dict[str, Any]:
        """GR00T N1.7 preprocessing: the albumentations eval transform (optional letterbox,
        shortest edge to shortest_image_edge by area, floored centre crop, shortest edge again),
        then the Qwen image processor's resize to the compiled size and patches."""
        stats = self.normalization
        formalize = bool(self.kwargs.get("formalize_language", True))
        height, width = self.image_size
        source_height, source_width = self.camera_size
        cameras = [{
            "key": CAMERA_PREFIX + view, "order": order, "height": height, "width": width,
            "source_height": source_height, "source_width": source_width, "resize": "shortest_edge_crop",
            "shortest_edge": int(self.kwargs.get("shortest_image_edge") or self.kwargs["image_target_size"][0]),
            "crop_fraction": crop_fraction(self.kwargs),
            "letter_box": bool(self._transform_kwargs.get("letter_box_transform", False)),
            "interpolation": "area", "patchify": self.layout.patchify,
            "encoder_resize": self.layout.encoder_resize,
            **({"patch_size": int(self.backbone["vision_config"]["patch_size"])}
               if self.layout.patchify == "siglip2" else {}),
            "optional": False,
        } for order, view in enumerate(self.views)]
        size = sum(g.width for g in self.groups)
        state_size = sum(width for _, width in self.state_groups)
        return {
            "cameras": cameras,
            "instruction": {
                "tokenizer": "devkit/tokenizer.json",
                "max_tokens": self.instruction_tokens,
                "truncation": "none",
                "add_bos": False,
                "template": "{task}",
                "default": DEFAULT_INSTRUCTION,
                "clean_text": {"lower": formalize, "keep": "alnum_space_underscore" if formalize else "all"},
            },
            "state": {"key": STATE_KEY, "size": state_size, "padded_size": int(self.policy["max_state_dim"])},
            "actions": {"key": ACTION_KEY, "size": size, "horizon": self.decoded_horizon,
                        "padded_size": int(self.policy["max_action_dim"]),
                        # Relative actions have the same state and action groups (_action_groups).
                        "relative_state_index": [d if rel else -1 for d, rel in enumerate(self._relative_mask())]},
            "normalization": {
                "state": self._normalization_entry("state", STATE_KEY, stats["state_low"], stats["state_high"],
                                                   stats["state_no_range"]),
                # Per horizon step: [horizon, size].
                "action": self._normalization_entry("action", ACTION_KEY, stats["action_low"], stats["action_high"],
                                                    stats["action_no_range"]),
                "clip": list(NORMALIZATION_CLIP),
            },
        }

    def policy_files(self, directory: Path) -> None:
        """Minimal LeRobot pipelines from the contract's statistics (gr00t_lerobot), with
        the dataset's action names when one is given, else synthetic ones. LeRobot's policy
        runner requires the dataset's names for relative actions."""
        names = self.action_feature_names or action_names([(g.key, g.width) for g in self.groups])
        width = sum(g.width for g in self.groups)
        if len(names) != width:
            raise _error(f"the dataset names {len(names)} action values; the embodiment has {width}")
        write_lerobot_pipelines(directory, self.normalization, self._relative_mask(), names)


def _embodiment_tag(checkpoint: Path, modalities: dict[str, Any], requested: str | None) -> str:
    """Embodiment to compile: the requested tag, else the checkpoint's only embodiment or the
    single one its experiment_cfg records; anything else is an error naming the choices."""
    if requested:
        tag = requested.strip().lower()
        if tag not in modalities:
            raise _error(f"the checkpoint has no embodiment {tag!r}; available: {sorted(modalities)}")
        return tag
    found = set()
    for relative in ("experiment_cfg/config.yaml", "experiment_cfg/conf.yaml"):
        path = checkpoint / relative
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            found |= {
                value.lower()
                for value in re.findall(r"^\s*embodiment_tag:\s*['\"]?([\w-]+)", text, re.MULTILINE)
                if value.lower() in modalities
            }
    if len(found) == 1:
        return found.pop()
    if len(modalities) == 1:
        return next(iter(modalities))
    raise _error(
        f"the checkpoint has several embodiments ({', '.join(sorted(modalities))}) and does not "
        "record which one it was fine-tuned on; choose one with llima-compile --embodiment or "
        "ActionCompileOptions(embodiment=...)"
    )


def _backbone_dir(policy: dict[str, Any], options: ActionCompileOptions, config_given: bool) -> Path:
    if options.tokenizer is not None:
        directory = Path(options.tokenizer)
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        name = policy["model_name"]
        try:
            directory = Path(snapshot_download(name, local_files_only=True, allow_patterns=list(_BACKBONE_FILES)))
        except LocalEntryNotFoundError as error:
            raise FileNotFoundError(
                f"The GR00T backbone {name} is not in the local Hugging Face cache; download its "
                f"{', '.join(_BACKBONE_FILES)}, or pass a folder holding them with --tokenizer"
            ) from error
    missing = [name for name in ("preprocessor_config.json",) + (() if config_given else ("config.json",))
               if not (directory / name).is_file()]
    if not ((directory / "tokenizer.json").is_file() or (directory / "vocab.json").is_file()):
        missing.append("tokenizer.json or vocab.json")
    if missing and options.tokenizer is not None:
        raise backbone_files_error("GR00T", directory, missing)
    if missing:
        raise FileNotFoundError(f"The GR00T backbone directory has no {', '.join(missing)}: {directory}")
    return directory


def load(checkpoint: Path, policy: dict[str, Any], options: ActionCompileOptions) -> Gr00t:
    """Read the checkpoint's and the backbone's files once (config.json is ``policy``)."""
    checkpoint = Path(checkpoint)
    selected = version(policy)
    processor = _read_json(checkpoint / "processor_config.json")
    kwargs = processor.get("processor_kwargs") or processor
    tag = _embodiment_tag(checkpoint, kwargs.get("modality_configs") or {}, options.embodiment)
    rows_path = checkpoint / "embodiment_id.json"
    rows = _read_json(rows_path) if rows_path.is_file() else selected.embodiments
    if tag not in rows:
        raise _error(f"unknown embodiment {tag!r}; known: {sorted(rows)}")
    backbone_dir = _backbone_dir(policy, options, selected.backbone_config is not None)
    names = None
    if options.dataset is not None:
        from sima_lmm.model.action.fixtures import dataset_value_names

        names = dataset_value_names(Path(options.dataset), ACTION_KEY)
    return Gr00t(
        checkpoint=checkpoint, policy=policy, options=options, kwargs=kwargs, tag=tag,
        embodiment_id=int(rows[tag]), statistics=_read_json(checkpoint / "statistics.json")[tag],
        backbone_dir=backbone_dir,
        backbone=selected.backbone_config or _read_json(backbone_dir / "config.json"),
        image_processor=_read_json(backbone_dir / "preprocessor_config.json"), action_feature_names=names,
        version=selected,
    )
