"""pi0.5 (LeRobot ``type: pi05``, openpi PI05) as an action-model family.

* backbone: PaliGemma (SigLIP So400m/14 + Gemma), every language layer, prefix-only,
  per-layer K/V out;
* prefix: per camera (config.json VISUAL features in order; ``empty_camera_*`` slots,
  masked in every request, are left out) 256 image rows, then the instruction padded to
  ``tokenizer_max_length``;
  all ``att = 0`` (bidirectional);
* head: a Gemma action expert attending jointly to [prefix K/V ; own K/V] of the same
  layer, conditioned by adaptive RMSNorm on the denoising time;
* integrator: ``num_inference_steps`` Euler steps from t = 1 (noise) to t = 0.

The state is not a model input: LeRobot's preprocessor discretizes the normalized state
into 256 bins and writes it into the prompt (policy contract ``instruction``).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action import lerobot
from sima_lmm.model.action.conditioning import Conditioning, EulerSchedule, sinusoidal_embedding
from sima_lmm.model.action.image import PADDING_CENTER
from sima_lmm.model.action.family import (
    ActionCompileOptions, ActionFamily, backbone_files_error, with_optional_prefix,
)
from sima_lmm.model.action.prefix_layout import (
    ExpertAttention, PrefixSegment, SegmentKind, SuffixAttention,
)

FAMILY = "pi05"
LANGUAGE_KEY = "observation.language"

# openpi gemma.py get_config.
GEMMA_VARIANTS: dict[str, dict[str, int]] = {
    "gemma_300m": dict(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256),
    "gemma_2b": dict(width=2048, depth=18, mlp_dim=16384, num_heads=8, num_kv_heads=1, head_dim=256),
}
# PaliGemma's SigLIP So400m/14 at 224 x 224 (google/paligemma-3b-pt-224).
SIGLIP_SO400M = dict(
    hidden_size=1152, intermediate_size=4304, num_hidden_layers=27, num_attention_heads=16,
    patch_size=14, image_size=224, layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh",
)
IMAGE_SIZE = 224
IMAGE_TOKENS = (IMAGE_SIZE // 14) ** 2
VOCAB_SIZE = 257152
ROPE_THETA = 10000.0
RMS_NORM_EPS = 1e-6

# openpi Pi05: "Task: {task}, State: {state};\nAction: " with the normalized state in 256 bins.
PROMPT_TEMPLATE = "Task: {task}, State: {state};\nAction: "
PROMPT_TEMPLATE_WITHOUT_STATE = "Task: {task};\nAction: "
STATE_BINS = 256

_PALIGEMMA = "paligemma_with_expert.paligemma."
_EXPERT = "paligemma_with_expert.gemma_expert."
WEIGHT_RENAMES: list[tuple[str, str | None]] = with_optional_prefix([
    (_PALIGEMMA + "model.language_model.embed_tokens.weight", "language_model.model.embed_tokens.weight"),
    # The token embedding is tied to the LM head; newer checkpoints store only the head.
    (_PALIGEMMA + "lm_head.weight", "language_model.model.embed_tokens.weight"),
    (_PALIGEMMA + "model.language_model.", "language_model.model."),
    (_PALIGEMMA + "model.vision_tower.vision_model.", "vision_tower.vision_model."),
    (_PALIGEMMA + "model.multi_modal_projector.", "multi_modal_projector."),
    (_EXPERT + "model.layers.", "action_expert.layers."),
    (_EXPERT + "model.norm.", "action_expert.norm."),
    (_EXPERT + "lm_head.", None),
    ("action_in_proj.", "action_in_proj."),
    ("action_out_proj.", "action_out_proj."),
    ("time_mlp_in.", "time_mlp_in."),
    ("time_mlp_out.", "time_mlp_out."),
], "model.")

# Features pi0.5 checkpoints may enable that change the computation.
_UNSUPPORTED_FLAGS = ("use_visual_memory", "use_proprioceptive_memory", "use_relative_actions")


def _error(message: str) -> ValueError:
    return ValueError(f"pi0.5: {message}")


@dataclass
class Pi05(ActionFamily):
    """One pi0.5 checkpoint."""
    checkpoint: Path
    policy: dict[str, Any]
    options: ActionCompileOptions = field(default_factory=ActionCompileOptions)

    name = FAMILY
    source_type = FAMILY

    def __post_init__(self):
        for flag in _UNSUPPORTED_FLAGS:
            if self.policy.get(flag):
                raise _error(f"config.json enables {flag}, which LLiMa does not compile")
        for key in ("paligemma_variant", "action_expert_variant"):
            if self.policy.get(key) not in GEMMA_VARIANTS:
                raise _error(f"unknown {key} {self.policy.get(key)!r}; known: {', '.join(GEMMA_VARIANTS)}")
        if list(self.policy.get("image_resolution", [IMAGE_SIZE, IMAGE_SIZE])) != [IMAGE_SIZE, IMAGE_SIZE]:
            raise _error(f"image_resolution {self.policy['image_resolution']} is not {IMAGE_SIZE} x {IMAGE_SIZE}")
        if not self.camera_keys:
            raise _error("config.json input_features has no VISUAL feature")
        if self.options.num_steps is not None and self.options.num_steps <= 0:
            raise _error(f"num_steps must be positive, got {self.options.num_steps}")

    # ----------------------------------------------------------------- features

    @property
    def camera_keys(self) -> list[str]:
        """Real cameras in compiled order."""
        return lerobot.camera_keys(self.policy)

    def feature_size(self, key: str) -> int:
        return lerobot.feature_size(self.policy, key)

    @property
    def horizon(self) -> int:
        return int(self.policy.get("chunk_size", 50))

    @property
    def steps(self) -> int:
        return self.options.num_steps or int(self.policy.get("num_inference_steps", 10))

    @property
    def tokenizer_max_length(self) -> int:
        return int(self.policy.get("tokenizer_max_length", 200))

    # ------------------------------------------------------------------ prefix

    def prefix_layers(self) -> int:
        return GEMMA_VARIANTS[self.policy["paligemma_variant"]]["depth"]

    def prefix_outputs(self) -> list[str]:
        return ["kv"]

    def prefix_segments(self) -> list[PrefixSegment]:
        # LeRobot fills empty_camera_* slots with masked padding in every request; they
        # are not compiled (exact: positions are cumsum(valid) - 1, masked keys get no weight).
        segments = [PrefixSegment(SegmentKind.IMAGE, IMAGE_TOKENS, key=key) for key in self.camera_keys]
        segments.append(PrefixSegment(SegmentKind.LANGUAGE, self.tokenizer_max_length, key=LANGUAGE_KEY))
        return segments

    # ---------------------------------------------------------------- backbone

    @staticmethod
    def _gemma_text_config(variant: dict[str, int]) -> dict[str, Any]:
        return dict(
            model_type="gemma", hidden_size=variant["width"], intermediate_size=variant["mlp_dim"],
            num_hidden_layers=variant["depth"], num_attention_heads=variant["num_heads"],
            num_key_value_heads=variant["num_kv_heads"], head_dim=variant["head_dim"],
            vocab_size=VOCAB_SIZE, hidden_activation="gelu_pytorch_tanh", hidden_act="gelu_pytorch_tanh",
            rope_theta=ROPE_THETA, rms_norm_eps=RMS_NORM_EPS, max_position_embeddings=8192,
        )

    def backbone_hf_config(self) -> dict[str, Any]:
        import transformers

        variant = GEMMA_VARIANTS[self.policy["paligemma_variant"]]
        text = {**self._gemma_text_config(variant), "num_image_tokens": IMAGE_TOKENS}
        vision = {**SIGLIP_SO400M, "model_type": "siglip_vision_model", "num_image_tokens": IMAGE_TOKENS,
                  "projection_dim": variant["width"], "vision_use_head": False}
        config = transformers.PaliGemmaConfig(
            text_config=text, vision_config=vision, projection_dim=variant["width"],
            image_token_index=VOCAB_SIZE, vocab_size=VOCAB_SIZE,
        ).to_dict()
        config.update(
            architectures=["PaliGemmaForConditionalGeneration"], mm_tokens_per_image=IMAGE_TOKENS,
            dtype="float32",
        )
        return config

    def image_processor_config(self) -> dict[str, Any]:
        return lerobot.siglip_processor_config(IMAGE_SIZE, IMAGE_SIZE)

    def tokenizer_files(self, staging: Path) -> None:
        """The PaliGemma tokenizer (Gemma SentencePiece with 1024 location and 128 segmentation
        tokens): from ``options.tokenizer``, else ``tokenizer_name`` in the local HF cache."""
        source = self.options.tokenizer
        if source is None:
            name = lerobot.processor_config(
                self.checkpoint, "policy_preprocessor", "tokenizer_processor"
            ).get("tokenizer_name", self.policy.get("text_tokenizer_name", "google/paligemma-3b-pt-224"))
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError

            try:
                source = Path(snapshot_download(
                    name, local_files_only=True,
                    allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json"],
                ))
            except LocalEntryNotFoundError as error:
                raise FileNotFoundError(
                    f"The pi0.5 tokenizer {name} is not in the local Hugging Face cache; download its "
                    "tokenizer files, or pass a folder holding tokenizer.json or tokenizer.model "
                    "with --tokenizer"
                ) from error
        source = Path(source)
        files = [p for p in source.iterdir() if p.name.startswith("tokenizer")
                 or p.name in ("special_tokens_map.json", "added_tokens.json")] if source.is_dir() else []
        if not any(p.name in ("tokenizer.json", "tokenizer.model") for p in files):
            if self.options.tokenizer is not None:
                raise backbone_files_error("pi0.5", source, ["tokenizer.json or tokenizer.model"])
            raise FileNotFoundError(f"{source} holds neither tokenizer.json nor tokenizer.model")
        staging.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy(path, staging / path.name)
        if not (staging / "tokenizer.json").is_file():
            # A bare SentencePiece model (openpi's paligemma_tokenizer.model): convert it to the
            # tokenizer.json the run time reads, as Hugging Face does for PaliGemma's tokenizer.
            from transformers import AutoTokenizer

            config = staging / "tokenizer_config.json"
            if not config.is_file():
                config.write_text(json.dumps(
                    {"tokenizer_class": "GemmaTokenizer", "add_bos_token": True, "add_eos_token": False}
                ))
            tokenizer = AutoTokenizer.from_pretrained(staging)
            if len(tokenizer) != VOCAB_SIZE:
                raise ValueError(f"The converted tokenizer has {len(tokenizer)} tokens, expected {VOCAB_SIZE}")
            tokenizer.save_pretrained(staging)

    # -------------------------------------------------------------------- head

    def expert_hf_config(self) -> dict[str, Any]:
        return {
            **self._gemma_text_config(GEMMA_VARIANTS[self.policy["action_expert_variant"]]),
            "architectures": ["GemmaForCausalLM"], "dtype": "float32",
        }

    def head_config(self, layers_per_graph: int | None) -> dict[str, Any]:
        expert = GEMMA_VARIANTS[self.policy["action_expert_variant"]]
        backbone = GEMMA_VARIANTS[self.policy["paligemma_variant"]]
        if expert["depth"] != backbone["depth"] or expert["head_dim"] != backbone["head_dim"] \
                or expert["num_kv_heads"] != backbone["num_kv_heads"]:
            raise _error("the action expert must match the backbone's depth, K/V heads and head size")
        return {
            "type": "expert",
            "num_layers": expert["depth"],
            "layers_per_graph": layers_per_graph or expert["depth"],
            "horizon": self.horizon,
            "action_dim": self.feature_size(lerobot.ACTION_KEY),
            "action_lanes": int(self.policy.get("max_action_dim", 32)),
            "conditioning": Conditioning.ADARMS,
            "expert_layers": [{"kv_layer": i, "attention": ExpertAttention.JOINT} for i in range(expert["depth"])],
            "suffix_attention": SuffixAttention.BIDIRECTIONAL,
            "time_embedding": {
                "dim": expert["width"],
                "min_period": float(self.policy.get("min_period", 4e-3)),
                "max_period": float(self.policy.get("max_period", 4.0)),
            },
        }

    def integrator(self) -> EulerSchedule:
        return lerobot.euler_integrator(self.steps)

    def weight_renames(self) -> list[tuple[str, str | None]]:
        return WEIGHT_RENAMES

    def transcribed_from(self) -> dict[str, str]:
        # The prompt template, preprocessing and normalization follow this LeRobot release,
        # and the FP32 reference was compared against it.
        return {"lerobot": "0.7.0"}

    def tied_weights(self) -> set[str]:
        # The token embedding is tied to PaliGemma's LM head; checkpoints store either or both.
        return {"language_model.model.embed_tokens.weight"}

    def _adaptive_norms(self) -> list[str]:
        """The expert's adaptive-norm projections in table order: per layer the input and the
        post-attention norm, then the final norm."""
        names = []
        for i in range(GEMMA_VARIANTS[self.policy["action_expert_variant"]]["depth"]):
            names += [f"action_expert.layers.{i}.input_layernorm.dense",
                      f"action_expert.layers.{i}.post_attention_layernorm.dense"]
        return names + ["action_expert.norm.dense"]

    def folded_linears(self) -> list[str]:
        return ["time_mlp_in", "time_mlp_out", *self._adaptive_norms()]

    def step_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
        """``adarms`` [num_steps, 2 * layers + 1, 3 * width]: per step, every adaptive RMSNorm's
        modulation [1 + scale | shift | gate], layer by layer (input norm, post-attention
        norm), then the final norm. Computed in FP64 from FP32 weights, stored as FP32."""
        head = self.head_config(None)
        time = head["time_embedding"]
        times = self.integrator().times()
        embedding = sinusoidal_embedding(times, time["dim"], time["min_period"], time["max_period"])

        def linear(name: str, x: np.ndarray) -> np.ndarray:
            weight = np.asarray(load(f"{name}.weight"), np.float64)
            return x @ weight.T + np.asarray(load(f"{name}.bias"), np.float64)

        def silu(x: np.ndarray) -> np.ndarray:
            return x / (1.0 + np.exp(-x))

        condition = silu(linear("time_mlp_out", silu(linear("time_mlp_in", embedding))))
        width = time["dim"]
        table = np.stack([linear(name, condition) for name in self._adaptive_norms()], axis=1)
        if table.shape[-1] != 3 * width:
            raise _error(f"adaptive norm modulation has {table.shape[-1]} channels, expected {3 * width}")
        table[..., :width] += 1.0
        return {"adarms": table.astype(np.float32)}

    def float_reference(self, vla, load: Callable[[str], np.ndarray]):
        """The FP32 reference model (fixtures and per-part checks)."""
        from sima_lmm.model.action.pi05_reference import Pi05Reference

        return Pi05Reference(vla, load, self.step_tables(load))

    # ---------------------------------------------------------------- contract

    def policy_contract(self) -> dict[str, Any]:
        """openpi/LeRobot pi0.5 preprocessing: resize_with_pad_torch (centred, bilinear, black),
        [0, 1] -> [-1, 1]; prompt with the discretized normalized state."""
        tokenizer = lerobot.processor_config(self.checkpoint, "policy_preprocessor", "tokenizer_processor")
        state_step = lerobot.processor_step(
            self.checkpoint, "policy_preprocessor", "pi05_prepare_state_tokenizer_processor_step"
        )
        include_state = state_step is None or state_step.get("config", {}).get("include_state_in_prompt", True)
        max_tokens = lerobot.instruction_max_tokens(self.checkpoint, self.tokenizer_max_length)
        return {
            "cameras": [lerobot.camera_entry(self.policy, key, order, IMAGE_SIZE, IMAGE_SIZE, PADDING_CENTER)
                        for order, key in enumerate(self.camera_keys)],
            "instruction": {
                "tokenizer": "devkit/tokenizer.json",
                "max_tokens": max_tokens,
                "truncation": "right" if tokenizer.get("truncation", True) else "none",
                "add_bos": True,
                "append_newline": False,
                "clean_text": {"strip": True, "replace": [["_", " "], ["\n", " "]]},
                "template": PROMPT_TEMPLATE if include_state else PROMPT_TEMPLATE_WITHOUT_STATE,
                "state_bins": STATE_BINS if include_state else 0,
                "state_range": [-1.0, 1.0],
            },
            **lerobot.io_contract(self.checkpoint, self.policy, self.horizon),
        }

    def policy_files(self, directory: Path) -> None:
        lerobot.copy_policy_files(self.checkpoint, directory)


# Family-specific compile options pi0.5 reads (family.FAMILY_OPTIONS): the tokenizer's folder.
OPTIONS = frozenset({"tokenizer"})


def matches(policy: dict[str, Any]) -> bool:
    return policy.get("type") == FAMILY


def load(checkpoint: Path, policy: dict[str, Any], options: ActionCompileOptions) -> Pi05:
    return Pi05(checkpoint=Path(checkpoint), policy=policy, options=options)
