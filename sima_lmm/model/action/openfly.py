"""OpenFly (AeroBrain, ``model_type: openfly``) as an action-model family.

An OpenFly checkpoint is a Qwen3.5 vision-language model with a Qwen3.5-architecture action
expert, a motion prior that replaces the flow's Gaussian source and a flight memory encoder.
Everything is read from the checkpoint directory (config.json, model.safetensors,
tokenizer.json, chat_template.jinja); the state statistics come from the transcribed table
below:

* backbone: the Qwen3.5 language model (Gated DeltaNet and gated attention layers), prefix
  only; K/V of the attention layers and the last layer's rows (the prior's readout row);
* prefix: [flight memory slot][system][image][instruction and the text after it, ending with
  the history token and the chat tail], the chat message the reference renders after its
  memory block. The memory encoder writes the slot each request (its block right-aligned, the
  rows before it masked; a first request has no block, so the whole slot is masked);
* head: an expert of the expert head type whose attention layers attend jointly to
  [prefix K/V ; suffix] and whose linear layers see the suffix alone; the suffix is
  [state row ; actions]; concat-MLP time conditioning;
* source: the motion prior (template mixture) of the compiled environment;
* integrator: ``num_steps`` Euler steps from t = 1 to t = 0 (one by default, as deployed).

The environment (``ActionCompileOptions.embodiment``) selects the prior's rows and the
normalization tables; the checkpoint names no default.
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

from sima_lmm.model.action.conditioning import (
    Conditioning, EulerSchedule, FlowSource, FlowSourceType, TemplateMean, concat_mlp_fold, euler_times,
)
from sima_lmm.model.action.family import ActionCompileOptions, ActionFamily, EpisodeRecording
from sima_lmm.model.action.memory_encoder import MemoryEncoderSpec
from sima_lmm.model.action.prefix_layout import PrefixSegment, SegmentKind, SuffixAttention
from sima_lmm.model.action.vla_config import MEMORY_ENCODER_LAYER
from sima_lmm.model.action.source_prior import SourcePriorSpec

FAMILY = "openfly"
ARCHITECTURE = "OpenFLYModel"
CAMERA_KEY = "observation.images.front"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
LANGUAGE_KEY = "observation.language"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")

# The reference policy's prompt (inference/policy.py, model/constants.py).
SYSTEM_MESSAGE = "You are an assistant proficient in drone visual language navigation."
INSTRUCTION_TEXT = "Instruction:{task}; <|history_token|>"
IMAGE_PAD = "<|image_pad|>"
# Instruction rows compiled (the instruction's own tokens; the fixed text around it is added). The
# reference never truncates. With the fixed text (8 tokens counted without an instruction, 7 with one)
# the language segment has 356 rows. The 1,100 instructions of the reference's fixed test set
# (configs/eval/fixed_test_1100.json) take 32 to 344 language rows (median 86): all of them fit.
# With the flight memory (76 rows), the system text (20) and a 1920 x 1080 camera (60 image rows)
# the prefix is 512 rows, eight chunks of the delta rule.
INSTRUCTION_TOKENS = 348
# Recorded episodes of a policy with memory (llima-compile --data): requests per episode, each after
# the previous request's whole chunk (the horizon, 12 steps) was executed. Episodes too short are skipped.
EPISODE_REQUESTS = 4
# The dataset's per-frame instruction column (the flight's instruction).
EPISODE_INSTRUCTION_COLUMN = "caption"
# The OpenFly LeRobot datasets' camera, state and action columns -> the model's names.
DATASET_RENAME = {"observation.images.image": CAMERA_KEY, "observation.states": STATE_KEY, "actions": ACTION_KEY}
# Rows per chunk of the prefix's delta rule (Gated DeltaNet layers): 64 is the cheapest of the
# chunk sizes measured at a 224-row prefix (one chunk, 32, 64).
PREFIX_DELTA_CHUNK_ROWS = 64
# The time embedding of the reference (aerobrain.create_sinusoidal_pos_embedding defaults).
TIME_PERIODS = (4e-3, 4.0)
# The reference's stop rule (inference/policy.py): a waypoint whose stop value, in robot units, is
# above the threshold has its x, y, z set to 0.
STOP = {"lane": 3, "threshold": 0.7, "zero_lanes": [0, 1, 2]}
# The reference implementation (github.com/SHAILAB-IPEC/OpenFlyV2) at the commit the tables above are
# transcribed from.
REFERENCE = {"OpenFlyV2": "bbccf7529442"}

# Stored prefix -> canonical prefix, first match wins; None hides the tensors.
WEIGHT_RENAMES: tuple[tuple[str, str | None], ...] = (
    ("qwen3_5_with_expert.expert.router_head.", None),
    ("qwen3_5_with_expert.vlm_backbone.lm_head.", None),
    ("qwen3_5_with_expert.vlm_backbone.", ""),
    ("qwen3_5_with_expert.expert.layers.", "action_expert.layers."),
    ("qwen3_5_with_expert.expert.norm.", "action_expert.norm."),
    ("qwen3_5_with_expert.expert.", ""),
    ("motion_prior.prediction_head.", "source_prior.prediction_head."),
    # The prior's tables are read by flow_source, never compiled.
    ("motion_prior.", None),
    # The memory encoder's learned empty-memory token is not read (the causal policy has no
    # block without events).
    ("mam_memory_encoder.empty_kv_token", None),
)
# The flight memory encoder (its attention renamed per layer in weight_renames).
MEMORY = "mam_memory_encoder."
MEMORY_SEGMENT, MEMORY_ATTENTION = MEMORY + "action_encoder", MEMORY + "cross_attn"
EMBEDDING = "model.language_model.embed_tokens.weight"

# ------------------------------------------------------------------------------------------
# Transcribed tables. Source: OpenFlyV2 inference/preprocessing.py (env_state_statistics,
# env_action_statistics), https://github.com/SHAILAB-IPEC/OpenFlyV2 at commit bbccf7529442,
# Apache License 2.0.
# The state table exists only there. The action table is kept to check the checkpoint's own
# action bounds (motion_prior.action_min/max) and for the stop lane's range, which the
# checkpoint does not store. Per environment: [x, y, z, yaw] for the state, [x, y, z, stop] for
# the actions.
STATE_STATISTICS: dict[str, dict[str, list[float]]] = {
    "env_airsim_16": {"min": [-107.07990264892578, -174.0000762939453, -53.482078552246094, -2.2130157947540283],
                      "max": [306.6626892089844, 233.88185119628906, 49.43040466308594, 2.227816581726074]},
    "env_airsim_18": {"min": [-202.79800415039062, -296.9549255371094, -39.11553192138672, -3.1408920288085938],
                      "max": [529.5159912109375, 328.8880310058594, 76.31505584716797, 3.1404521465301514]},
    "env_airsim_26": {"min": [-105.82208251953125, -264.5597229003906, -148.30413818359375, -3.141429901123047],
                      "max": [489.9115295410156, 249.85687255859375, 76.35736083984375, 3.141180992126465]},
    "env_airsim_sh": {"min": [-63.25650405883789, -243.94766235351562, -193.5098876953125, -3.1415843963623047],
                      "max": [505.4674987792969, 224.71109008789062, 134.10305786132812, 3.1405932903289795]},
    "env_ue_bigcity": {"min": [-35.09815979003906, -207.26071166992188, -88.62837219238281, -2.2354836463928223],
                       "max": [323.0238342285156, 206.44888305664062, 83.05187225341797, 2.2410969734191895]},
    "env_ue_smallcity": {"min": [-4.1953277587890625, -198.9232635498047, -84.98026275634766, -2.2257020473480225],
                         "max": [315.2637939453125, 206.6245880126953, 85.7630386352539, 2.2358248233795166]},
    "env_gs_ecust": {"min": [0.0, -128.67343139648438, 0.0, -1.9250867366790771],
                     "max": [216.81182861328125, 128.173583984375, 0.0, 2.013761281967163]},
    "env_gs_nwpu01": {"min": [-78.87391662597656, -196.27178955078125, 0.0, -3.1412293910980225],
                      "max": [277.20654296875, 197.53369140625, 0.0, 3.1390295028686523]},
    "env_gs_nwpu02": {"min": [-59.05873107910156, -219.1360321044922, 0.0, -3.139535665512085],
                      "max": [297.2015686035156, 186.3113250732422, 0.0, 3.129582643508911]},
    "env_gs_sjtu01": {"min": [-86.73867797851562, -210.29580688476562, 0.0, -3.140974521636963],
                      "max": [277.3830261230469, 212.92994689941406, 0.0, 3.138946056365967]},
    "env_gs_sjtu02": {"min": [-75.05720520019531, -200.32345581054688, 0.0, -3.1374599933624268],
                      "max": [302.408203125, 227.5305938720703, 0.0, 3.1383166313171387]},
}
ACTION_STATISTICS: dict[str, dict[str, list[float]]] = {
    "env_airsim_16": {"min": [0.0, -0.35699906945228577, -1.4965858459472656, 0.0],
                      "max": [3.0, 0.3537178933620453, 1.4690570831298828, 1.0]},
    "env_airsim_18": {"min": [0.0, -0.3569123148918152, -1.4701719284057617, 0.0],
                      "max": [3.0, 0.3570823669433594, 1.4688796997070312, 1.0]},
    "env_airsim_26": {"min": [0.0, -0.3565569519996643, -1.49786376953125, 0.0],
                      "max": [3.0, 0.35687369108200073, 1.4752497673034668, 1.0]},
    "env_airsim_sh": {"min": [0.0, -0.35584524273872375, -1.4955596923828125, 0.0],
                      "max": [3.0, 0.35690873861312866, 1.457656741142273, 1.0]},
    "env_ue_bigcity": {"min": [0.0, -0.3562461733818054, -1.4989776611328125, 0.0],
                       "max": [3.0, 0.3569134473800659, 1.477584719657898, 1.0]},
    "env_ue_smallcity": {"min": [0.0, -0.35372626781463623, -1.4919662475585938, 0.0],
                         "max": [3.0, 0.3542056977748871, 1.4835205078125, 1.0]},
    "env_gs_ecust": {"min": [0.0, -0.34693485498428345, 0.0, 0.0], "max": [3.0, 0.35178330540657043, 0.0, 1.0]},
    "env_gs_nwpu01": {"min": [0.0, -0.3570481538772583, 0.0, 0.0], "max": [3.0, 0.3570595383644104, 0.0, 1.0]},
    "env_gs_nwpu02": {"min": [0.0, -0.3568562865257263, 0.0, 0.0], "max": [3.0, 0.3567885160446167, 0.0, 1.0]},
    "env_gs_sjtu01": {"min": [0.0, -0.3570646047592163, 0.0, 0.0], "max": [3.0, 0.35698288679122925, 0.0, 1.0]},
    "env_gs_sjtu02": {"min": [0.0, -0.35692787170410156, 0.0, 0.0], "max": [3.0, 0.35707196593284607, 0.0, 1.0]},
}
# End of the transcribed tables.
# ------------------------------------------------------------------------------------------


def _error(message: str) -> ValueError:
    return ValueError(f"OpenFly: {message}")


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2-VL image processor's target size: multiples of factor, pixels within [min, max]."""
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return max(h, factor), max(w, factor)


@dataclass
class OpenFly(ActionFamily):
    """One OpenFly checkpoint.

    Attributes:
        checkpoint: The checkpoint directory.
        policy: Its config.json.
        options: Compile options; ``embodiment`` is the environment name.
    """
    checkpoint: Path
    policy: Mapping[str, Any]
    options: ActionCompileOptions = field(default_factory=ActionCompileOptions)

    name = FAMILY
    source_type = ""

    def __post_init__(self):
        policy = self.policy
        for flag in ("share_linear_attention_state", "use_action_prefix_conditioning", "use_history"):
            if policy.get(flag):
                raise _error(f"config.json enables {flag}, which this family does not compile")
        if int(policy.get("history_size", 0)):
            raise _error(f"history_size = {policy['history_size']}: history images are not supported")
        if policy.get("action_normalization", "legacy_env") != "legacy_env":
            raise _error(f"action_normalization {policy['action_normalization']!r} is not supported")
        if policy.get("state_mode", "MIN_MAX") != "MIN_MAX":
            raise _error(f"state_mode {policy['state_mode']!r} is not supported")
        # The memory rule is the causal one (events close as the episode runs); the other mode picks events
        # over the whole window afterwards, which a request cannot reproduce.
        if policy.get("use_mam_memory") and policy.get("mam_event_mode", "causal") != "causal":
            raise _error(f"mam_event_mode {policy['mam_event_mode']!r} is not supported; the memory rule is causal")
        if not self.prior:
            raise _error("config.json has no motion_prior_config")
        for key in ("chunk_size", "action_dim", "state_dim"):
            if key not in policy:
                raise _error(f"config.json has no {key}")
        if int(self.prior.get("horizon", policy["chunk_size"])) != int(policy["chunk_size"]):
            raise _error(f"the motion prior's horizon {self.prior['horizon']} differs from chunk_size "
                         f"{policy['chunk_size']}")
        environments = list(self.prior.get("environments", []))
        if self.options.embodiment is None:
            raise _error("give the environment to compile with llima-compile --embodiment or "
                         "ActionCompileOptions(embodiment=...); "
                         f"the checkpoint's: {', '.join(environments)}")
        if self.environment not in environments:
            raise _error(f"unknown environment {self.environment!r}; the checkpoint's: {', '.join(environments)}")
        if self.environment not in STATE_STATISTICS or self.environment not in ACTION_STATISTICS:
            raise _error(f"environment {self.environment!r} has no transcribed statistics")
        if self.steps <= 0:
            raise _error(f"num_steps must be positive, got {self.steps}")
        for name, layers in (("language model", self.text_config), ("expert", self.expert_config)):
            kinds = set(layers["layer_types"])
            if not kinds <= {"linear_attention", "full_attention"}:
                raise _error(f"the {name} has layer types {sorted(kinds)}")
        if self.text_config["layer_types"] != self.expert_config["layer_types"]:
            raise _error("the expert's layer types differ from the language model's")
        text, expert = self.text_config, self.expert_config
        if (int(text["num_key_value_heads"]), int(text["head_dim"])) != \
                (int(expert["num_key_value_heads"]), int(expert["head_dim"])):
            raise _error("the expert's K/V heads differ from the language model's; joint attention needs them equal")

    # --------------------------------------------------------------- features

    @property
    def environment(self) -> str:
        return str(self.options.embodiment)

    @property
    def environment_index(self) -> int:
        return list(self.prior["environments"]).index(self.environment)

    @property
    def prior(self) -> Mapping[str, Any]:
        return self.policy.get("motion_prior_config") or {}

    @property
    def horizon(self) -> int:
        return int(self.policy["chunk_size"])

    @property
    def action_dim(self) -> int:
        return int(self.policy["action_dim"])

    @property
    def state_dim(self) -> int:
        return int(self.policy["state_dim"])

    @property
    def steps(self) -> int:
        return int(self.options.num_steps or 1)

    @property
    def text_config(self) -> dict[str, Any]:
        return self.policy["vlm_config"]["text_config"]

    @property
    def vision_config(self) -> dict[str, Any]:
        return self.policy["vlm_config"]["vision_config"]

    @property
    def expert_config(self) -> dict[str, Any]:
        return self.policy["expert_config"]

    # ------------------------------------------------------------------ image

    @property
    def camera_size(self) -> tuple[int, int]:
        if self.options.camera_size is None:
            raise _error("the compiled image size follows the camera's size; give it with llima-compile --data "
                         "<LeRobot dataset> or ActionCompileOptions(camera_size=(height, width))")
        return tuple(int(v) for v in self.options.camera_size)

    @property
    def image_size(self) -> tuple[int, int]:
        """The camera image's size after the reference processor's resize (smart_resize with the
        policy's pixel budget)."""
        factor = int(self.vision_config["patch_size"]) * int(self.vision_config["spatial_merge_size"])
        return smart_resize(*self.camera_size, factor, int(self.policy["image_min_pixels"]),
                            int(self.policy["image_max_pixels"]))

    def image_resolution(self) -> list[int]:
        return list(self.image_size)

    @property
    def tokens_per_image(self) -> int:
        factor = int(self.vision_config["patch_size"]) * int(self.vision_config["spatial_merge_size"])
        height, width = self.image_size
        return (height // factor) * (width // factor)

    def image_processor_config(self) -> dict[str, Any]:
        source = self.checkpoint / "processor_config.json"
        document = json.loads(source.read_text()) if source.is_file() else {}
        processor = dict(document.get("image_processor", document))
        processor.setdefault("image_processor_type", "Qwen2VLImageProcessor")
        height, width = self.image_size
        # The policy forces the pixel budget at request time (inference/policy.py).
        processor["size"] = {"shortest_edge": int(self.policy["image_min_pixels"]),
                             "longest_edge": int(self.policy["image_max_pixels"])}
        processor["min_pixels"], processor["max_pixels"] = height * width, height * width
        return processor

    # ----------------------------------------------------------------- prompt

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        path = self.checkpoint / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"{self.checkpoint} has no tokenizer.json")
        return Tokenizer.from_file(str(path))

    def _token_ids(self, text: str) -> tuple[int, ...]:
        return tuple(self._tokenizer.encode(text, add_special_tokens=False).ids)

    @cached_property
    def prompt_parts(self) -> tuple[str, str]:
        """(text before the image's tokens, text after them with ``{task}``), rendered by the
        checkpoint's chat template as the reference renders its message."""
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        path = self.checkpoint / "chat_template.jinja"
        if not path.is_file():
            raise FileNotFoundError(f"{self.checkpoint} has no chat_template.jinja")

        def raise_exception(message):
            raise _error(f"the chat template refused the message: {message}")

        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        environment.globals["raise_exception"] = raise_exception
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_MESSAGE}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION_TEXT}]},
        ]
        text = environment.from_string(path.read_text()).render(
            messages=messages, add_generation_prompt=False, enable_thinking=False)
        if text.count(IMAGE_PAD) != 1 or text.count("{task}") != 1:
            raise _error("the chat template does not render one image and one instruction")
        before, after = text.split(IMAGE_PAD)
        return before, after

    @property
    def language_template(self) -> str:
        return self.prompt_parts[1]

    @property
    def fixed_language_tokens(self) -> int:
        """Tokens of the language segment's fixed text (around the instruction)."""
        return len(self._token_ids(self.language_template.replace("{task}", "")))

    @property
    def readout_from_end(self) -> int:
        """n of the prior's readout row: the history token is valid row prefix_valid - n."""
        tail = self.language_template.split("<|history_token|>")
        if len(tail) != 2:
            raise _error("the language template must hold one <|history_token|>")
        return 1 + len(self._token_ids(tail[1]))

    @property
    def instruction_tokens(self) -> int:
        """The instruction's own tokens of the trained language segment (fixed text added); the
        generic max_instruction_tokens option then cuts the whole segment to fewer rows."""
        return INSTRUCTION_TOKENS

    # ------------------------------------------------------------------ prefix

    def prefix_layers(self) -> int:
        return int(self.text_config["num_hidden_layers"])

    def prefix_outputs(self) -> list[str]:
        return ["kv", "hidden"]

    def prefix_delta_chunk_rows(self) -> int | None:
        return PREFIX_DELTA_CHUNK_ROWS

    def fused_graph_forms(self) -> bool:
        return True

    def prefix_segments(self) -> list[PrefixSegment]:
        """[memory slot][system constant][image rows][language: instruction and the fixed text after
        it, last]. Causal (att = 1) as the Qwen3.5 language model attends. The memory slot (with
        use_mam_memory) is first: its block is right-aligned, so the valid rows stay contiguous."""
        system = self._token_ids(self.prompt_parts[0])
        memory = self.memory_encoder
        slot = [] if memory is None else [PrefixSegment(SegmentKind.EMBEDS, memory.rows, att=1,
                                                        key=MEMORY_ENCODER_LAYER)]
        return slot + [
            PrefixSegment(SegmentKind.CONSTANT, len(system), att=1, tokens=system),
            PrefixSegment(SegmentKind.IMAGE, self.tokens_per_image, att=1, key=CAMERA_KEY),
            PrefixSegment(SegmentKind.LANGUAGE, self.instruction_tokens + self.fixed_language_tokens, att=1,
                          key=LANGUAGE_KEY),
        ]

    # ------------------------------------------------------------------ memory

    @property
    def has_memory(self) -> bool:
        return bool(self.policy.get("use_mam_memory"))

    @cached_property
    def memory_encoder(self) -> MemoryEncoderSpec | None:
        """The flight memory encoder (None without use_mam_memory): E = mam_m_max event slots of
        mam_tokens_per_event rows after the mam_prompt_token_ids rows; a segment of up to
        mam_max_seg_steps + 1 steps; the anchors are the vision graph's rows of a frame."""
        if not self.has_memory:
            return None
        policy = self.policy
        for key in ("mam_m_max", "mam_tokens_per_event", "mam_max_seg_steps", "mam_num_heads", "mam_num_layers",
                    "mam_prompt_token_ids", "mam_history_steps", "mam_tau_action", "mam_min_gap", "mam_live_tail"):
            if key not in policy:
                raise _error(f"config.json enables use_mam_memory but has no {key}")
        width = int(self.text_config["hidden_size"])
        return MemoryEncoderSpec(
            segment=MEMORY_SEGMENT, attention=MEMORY_ATTENTION, events=int(policy["mam_m_max"]),
            tokens=int(policy["mam_tokens_per_event"]), segment_rows=int(policy["mam_max_seg_steps"]) + 2,
            anchor_rows=self.tokens_per_image, anchor_width=width, action_dim=self.action_dim,
            heads=int(policy["mam_num_heads"]), layers=int(policy["mam_num_layers"]),
            prompt=tuple(int(token) for token in policy["mam_prompt_token_ids"]), embedding=EMBEDDING)

    def episode_recording(self) -> EpisodeRecording | None:
        """With memory, fixtures are recorded flights: EPISODE_REQUESTS requests a chunk apart."""
        if not self.has_memory:
            return None
        return EpisodeRecording(requests=EPISODE_REQUESTS, every=self.horizon,
                                instruction_column=EPISODE_INSTRUCTION_COLUMN)

    def dataset_rename(self) -> dict[str, str]:
        return dict(DATASET_RENAME)

    def prefix_writer(self, part: str) -> MemoryEncoderSpec | None:
        return self.memory_encoder if part == MEMORY_ENCODER_LAYER else None

    def memory_contract(self) -> dict[str, Any]:
        """The contract's ``memory`` block: the reference's causal event rule, the encoder's sizes
        and where its anchors come from."""
        policy, spec = self.policy, self.memory_encoder
        return {
            "mode": "causal",
            "window": int(policy["mam_history_steps"]),
            "tau_action": float(policy["mam_tau_action"]),
            "max_segment": int(policy["mam_max_seg_steps"]),
            "min_gap": int(policy["mam_min_gap"]),
            "live_tail": bool(policy["mam_live_tail"]),
            "max_events": spec.events,
            "tokens_per_event": spec.tokens,
            "max_age": int(self._stored_shape(f"{MEMORY_SEGMENT}.age_embedding.weight")[0]),
            "prompt": list(spec.prompt),
        }

    def backbone_hf_config(self) -> dict[str, Any]:
        """The Qwen3.5 vision-language config of the backbone, as stored in config.json."""
        config = copy.deepcopy(dict(self.policy["vlm_config"]))
        config.setdefault("architectures", ["Qwen3_5ForConditionalGeneration"])
        return config

    def tied_weights(self) -> set[str]:
        return set()

    # -------------------------------------------------------------------- head

    def expert_hf_config(self) -> dict[str, Any]:
        config = copy.deepcopy(dict(self.expert_config))
        config.setdefault("architectures", ["Qwen3_5ForCausalLM"])
        config["dtype"] = "float32"
        return config

    def expert_layers(self) -> list[dict[str, Any]]:
        """Attention layers attend jointly to the same backbone layer's K/V; linear layers see the
        suffix alone."""
        return [{"kv_layer": index, "attention": "joint"} if kind == "full_attention" else {"attention": "suffix"}
                for index, kind in enumerate(self.expert_config["layer_types"])]

    def head_config(self, layers_per_graph: int | None) -> dict[str, Any]:
        layers = int(self.expert_config["num_hidden_layers"])
        return {
            "type": "expert",
            "num_layers": layers,
            "layers_per_graph": layers_per_graph or layers,
            "horizon": self.horizon,
            "action_dim": self.action_dim,
            "action_lanes": self.action_dim,
            "conditioning": Conditioning.CONCAT_MLP,
            "expert_layers": self.expert_layers(),
            "suffix_state_lanes": self.state_dim,
            # Pinned by the reference specification; bidirectional until then (prefix_layout).
            "suffix_attention": SuffixAttention.BIDIRECTIONAL,
            "time_embedding": {"dim": int(self.expert_config["hidden_size"]), "min_period": TIME_PERIODS[0],
                               "max_period": TIME_PERIODS[1]},
        }

    def integrator(self) -> EulerSchedule:
        return EulerSchedule(self.steps, 1.0, -1.0 / self.steps)

    def transcribed_from(self) -> dict[str, str]:
        return dict(REFERENCE)

    def weight_renames(self) -> list[tuple[str, str | None]]:
        """The stored names, and the memory encoder's fused attention projections under the
        canonical names (qkv_proj, o_proj); without memory the encoder is not read."""
        if not self.has_memory:
            return list(WEIGHT_RENAMES) + [(MEMORY, None)]
        renames = []
        for i in range(int(self.policy["mam_num_layers"])):
            attention = f"{MEMORY_ATTENTION}.layers.{i}.attn."
            renames += [(attention + "in_proj_weight", attention + "qkv_proj.weight"),
                        (attention + "in_proj_bias", attention + "qkv_proj.bias"),
                        (attention + "out_proj.", attention + "o_proj.")]
        return list(WEIGHT_RENAMES) + renames + [(MEMORY, MEMORY)]

    def folded_linears(self) -> list[str]:
        return ["action_in_proj", "action_time_mlp_in"]

    def step_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, np.ndarray]:
        """``time_bias`` [num_steps, expert hidden], as SmolVLA's concat MLP (conditioning.concat_mlp_fold)."""
        time = self.head_config(None)["time_embedding"]
        _, bias = concat_mlp_fold(
            load("action_in_proj.weight"), load("action_in_proj.bias"), load("action_time_mlp_in.weight"),
            load("action_time_mlp_in.bias"), euler_times(self.steps, 1.0, -1.0 / self.steps),
            time["min_period"], time["max_period"],
        )
        return {"time_bias": bias}

    def check_weight_shapes(self, shapes: Mapping[str, tuple[int, ...]]) -> None:
        """The stored layer kinds, the state projection and the prior's tables must match config.json."""
        expert = self.expert_config
        for index, kind in enumerate(expert["layer_types"]):
            for prefix in ("model.language_model.layers", "action_expert.layers"):
                name = f"{prefix}.{index}." + ("linear_attn.in_proj_qkv.weight" if kind == "linear_attention"
                                               else "self_attn.q_proj.weight")
                if name not in shapes:
                    raise _error(f"{name} is missing: layer {index} is {kind} in config.json")
        want = (int(expert["hidden_size"]), self.state_dim)
        if tuple(shapes.get("state_proj.weight", ())) != want:
            raise _error(f"state_proj.weight is {list(shapes.get('state_proj.weight', ()))}, expected {list(want)}")

    # ------------------------------------------------------------------ source

    def flow_source(self) -> FlowSource:
        """The motion prior of the compiled environment, as a template mixture (conditioning.flow_start)."""
        source = self.flow_source_tables(self._stored_tensor)
        return FlowSource(type=FlowSourceType.TEMPLATE_MIXTURE, horizon=self.horizon,
                          components=source["components"], noise_scale=source["noise_scale"],
                          max_normalized_length=source["max_normalized_length"],
                          max_abs_yaw=source["max_abs_yaw"], tables=source["tables"], mean=TemplateMean.LENGTH_YAW)

    def source_prior(self) -> SourcePriorSpec:
        """The prior's network (msp MotionPredictionHead). The reference always feeds its history
        branch zero actions with a zero mask, so the branch's output is a constant: its trunk columns
        are folded into the bias (zero when the head's arm ignores the history)."""
        p = "source_prior.prediction_head"
        settings = self.prior.get("head_settings", {})
        arm = settings.get("arm", "fusion")
        encoder = [self._stored_tensor(f"motion_prior.prediction_head.history_encoder.{i}.{kind}")
                   for i in (0, 2) for kind in ("weight", "bias")]
        if arm in ("history", "fusion"):
            first = encoder[1].astype(np.float64)  # weight @ 0 + bias
            first = first / (1 + np.exp(-first))
            constant = encoder[2].astype(np.float64) @ first + encoder[3]
            constant = constant / (1 + np.exp(-constant))
        else:
            constant = np.zeros(encoder[2].shape[0])
        if arm not in ("token", "fusion"):
            raise _error(f"the prior's arm {arm!r} does not read the history token; not supported")
        return SourcePriorSpec(
            readout=self.readout_from_end, norm=f"{p}.norm", state_dim=self.state_dim,
            state_linears=(f"{p}.state_encoder.0",), trunk=(f"{p}.trunk.0", f"{p}.trunk.2"),
            logits=f"{p}.classifier", coefficients=f"{p}.regressor", norm_epsilon=1e-5,
            final_norm="model.language_model.norm" if REFERENCE_RULES["prior_reads"] == "post_norm" else None,
            trunk_constant=(int(self.text_config["hidden_size"]), constant.astype(np.float32)),
        )

    def flow_source_tables(self, load: Callable[[str], np.ndarray]) -> dict[str, Any]:
        """The template-mixture source's scalars and tables for the compiled environment, from the
        checkpoint (``load`` reads stored tensors by their stored names); the action bounds are
        checked against the reference's table."""
        k, h = int(self.prior["components"]), self.horizon
        e = self.environment_index
        tables = {
            "logit_shift": load("motion_prior.logit_shift"),
            "length_scale": load("motion_prior.length_scale")[e],
            "action_min": load("motion_prior.action_min")[e],
            "action_max": load("motion_prior.action_max")[e],
            "template_distance": load("motion_prior.template_distance"),
            "template_yaw": load("motion_prior.template_yaw"),
            "template_z": load("motion_prior.template_z"),
            "noise_cholesky": load("motion_prior.noise_cholesky"),
        }
        shapes = {"logit_shift": (k,), "length_scale": (), "action_min": (3,), "action_max": (3,),
                  "template_distance": (k, h), "template_yaw": (k, h), "template_z": (k, h),
                  "noise_cholesky": (k, 3 * h, 3 * h)}
        for name, shape in shapes.items():
            tables[name] = np.asarray(tables[name], np.float32)
            if tables[name].shape != shape:
                raise _error(f"motion_prior.{name} has shape {list(tables[name].shape)}, expected {list(shape)}")
        transcribed = ACTION_STATISTICS[self.environment]
        for bound, name in (("min", "action_min"), ("max", "action_max")):
            if not np.allclose(tables[name], np.asarray(transcribed[bound][:3], np.float32), rtol=0, atol=1e-6):
                raise _error(f"the checkpoint's {name} {tables[name].tolist()} differs from the reference's "
                             f"table {transcribed[bound][:3]} for {self.environment}")
        return {
            "type": FlowSourceType.TEMPLATE_MIXTURE,
            "mean": TemplateMean.LENGTH_YAW,
            "components": k,
            "noise_scale": float(self.prior["noise_scale"]),
            "max_normalized_length": float(self.prior["max_normalized_length"]),
            "max_abs_yaw": float(self.prior["max_abs_yaw"]),
            "tables": tables,
        }

    # ---------------------------------------------------------------- contract

    def normalization(self, load: Callable[[str], np.ndarray]) -> dict[str, Any]:
        """min_max entries: the state from the transcribed table; the actions' x, y, z from the
        checkpoint (checked against the transcribed table) and the stop lane from the table."""
        state = STATE_STATISTICS[self.environment]
        source = self.flow_source_tables(load)["tables"]
        stop = ACTION_STATISTICS[self.environment]
        low = [*source["action_min"].tolist(), stop["min"][3]]
        high = [*source["action_max"].tolist(), stop["max"][3]]

        def entry(key, lo, hi, origin):
            lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
            document = {"key": key, "mode": "min_max", "min": lo.tolist(), "max": hi.tolist(), "source": origin}
            if (hi <= lo).any():
                document["no_range"] = (hi <= lo).tolist()
            return document

        return {
            "state": entry(STATE_KEY, state["min"], state["max"], "OpenFlyV2 inference/preprocessing.py"),
            "action": entry(ACTION_KEY, low, high, "checkpoint motion_prior; stop lane from the reference"),
            "clip": [-1.0, 1.0],
        }

    def policy_contract(self, load: Callable[[str], np.ndarray] | None = None) -> dict[str, Any]:
        """One camera (Qwen patches at the reference processor's size), the instruction inside the
        reference's chat message, state 4, 12 x 4 actions with the stop rule, the environment."""
        height, width = self.image_size
        source_height, source_width = self.camera_size
        load = load or self._stored_tensor
        return {
            "environment": self.environment,
            "cameras": [{
                "key": CAMERA_KEY, "order": 0, "height": height, "width": width,
                "source_height": source_height, "source_width": source_width,
                # The first stage keeps the frame (its shortest edge stays); the encoder resize to the
                # processor's size is the antialiased bicubic that matches the reference bit for bit.
                "resize": "shortest_edge_crop", "shortest_edge": min(source_height, source_width),
                "interpolation": "area",
                "patchify": "qwen", "encoder_resize": "torch_bicubic", "optional": False,
            }],
            "instruction": {
                "tokenizer": "devkit/tokenizer.json",
                "max_tokens": self.instruction_tokens + self.fixed_language_tokens,
                "truncation": "none",
                "add_bos": False,
                "template": self.language_template,
            },
            "state": {"key": STATE_KEY, "size": self.state_dim, "padded_size": self.state_dim},
            "actions": {"key": ACTION_KEY, "size": self.action_dim, "horizon": self.horizon,
                        "padded_size": self.action_dim, "stop": dict(STOP)},
            "normalization": self.normalization(load),
            **({"memory": self.memory_contract()} if self.has_memory else {}),
        }

    def _stored_shape(self, name: str) -> tuple[int, ...]:
        """The shape of a stored tensor of the checkpoint by its stored name."""
        from safetensors import safe_open

        from sima_lmm.model.action.checkpoint import _shards

        for path in _shards(self.checkpoint).values():
            with safe_open(str(path), framework="numpy") as handle:
                if name in handle.keys():
                    return tuple(handle.get_slice(name).get_shape())
        raise _error(f"the checkpoint has no tensor {name}")

    def _stored_tensor(self, name: str) -> np.ndarray:
        """A stored F32 tensor of the checkpoint (the prior's tables and weights) by its stored name."""
        from safetensors import safe_open

        from sima_lmm.model.action.checkpoint import _shards

        for path in _shards(self.checkpoint).values():
            with safe_open(str(path), framework="numpy") as handle:
                if name in handle.keys():
                    return np.asarray(handle.get_tensor(name), np.float32)
        raise _error(f"the checkpoint has no tensor {name}")

    def tokenizer_files(self, staging: Path) -> None:
        staging.mkdir(parents=True, exist_ok=True)
        for name in TOKENIZER_FILES:
            if (self.checkpoint / name).is_file():
                shutil.copy(self.checkpoint / name, staging / name)
        if not (staging / "tokenizer.json").is_file():
            raise FileNotFoundError(f"{self.checkpoint} holds no tokenizer.json")

    def policy_files(self, directory: Path) -> None:
        """The checkpoint is not a LeRobot policy: there are no processor files to copy."""
        Path(directory).mkdir(parents=True, exist_ok=True)

    def float_reference(self, vla, load: Callable[[str], np.ndarray]):
        """The FP32 NumPy reference (openfly_reference) with the pinned reference's rules."""
        from sima_lmm.model.action.openfly_reference import OpenFlyReference, ReferenceRules

        rules = ReferenceRules(prior_reads=REFERENCE_RULES["prior_reads"],
                               suffix_attention=self.head_config(None)["suffix_attention"])
        return OpenFlyReference(self.text_config, self.vision_config, self.expert_config, self.prior, load, rules,
                                readout=self.readout_from_end, memory=self.memory_encoder)


# The reference's rules that its pinned specification decides (see ReferenceRules).
REFERENCE_RULES = {"prior_reads": "post_norm"}


# Family-specific compile options OpenFly reads (family.FAMILY_OPTIONS): the environment and the camera size.
# Not the tokenizer folder: the checkpoint holds its own tokenizer files and backbone configuration.
OPTIONS = frozenset({"embodiment", "camera_size"})


def matches(policy: Mapping[str, Any]) -> bool:
    return policy.get("model_type") == FAMILY and ARCHITECTURE in (policy.get("architectures") or [])


def load(checkpoint: Path, policy: dict[str, Any], options: ActionCompileOptions) -> OpenFly:
    return OpenFly(checkpoint=Path(checkpoint), policy=policy, options=options)
