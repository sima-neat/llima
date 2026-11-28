import copy
import logging
import math
from dataclasses import dataclass, field

import numpy as np

from sima_lmm.config.vlm_config import VlmConfig
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.base import BaseModel, EvalMode, FileGenMode, GenConfiguration, LayerConfiguration
from sima_lmm.model.language_cache_model import LanguageCacheModel
from sima_lmm.model.language_post_model import LanguagePostModel
from sima_lmm.model.language_pre_model import LanguagePreModel
from sima_lmm.model.model_graph import ModelGraph, Node


def action_fourier_features(
    actions: np.ndarray, timestep: float, fourier_freqs: list[float]
) -> np.ndarray:
    """Input features of the action input projection.

    For each action value, then for the timestep: sin(2 pi f x) for every frequency f, then
    cos(2 pi f x), scaled by sqrt(2).

    Args:
        actions: (num_waypoints, action_dim) noisy actions.
        timestep: Flow time in [0, 1], shared by every waypoint.
        fourier_freqs: The frequencies f.

    Returns:
        (num_waypoints, (action_dim + 1) * 2 * len(fourier_freqs)) float32 features.
    """
    freqs = np.asarray(fourier_freqs, dtype=np.float32)
    values = np.concatenate(
        [actions.astype(np.float32), np.full((actions.shape[0], 1), timestep, np.float32)], axis=1
    )
    # Same float32 evaluation order as the source model: ((v * f) * 2) * pi.
    arg = values[:, :, None] * freqs * np.float32(2) * np.float32(np.pi)
    features = np.concatenate([np.sin(arg), np.cos(arg)], axis=-1) * np.float32(math.sqrt(2))
    return features.reshape(actions.shape[0], -1).astype(np.float32)


@dataclass
class ActionInProjModel(BaseModel):
    """Input projection of the action expert: Fourier features to action tokens.

    Linear, SiLU, then num_in_proj_layers blocks of RMSNorm + Linear with SiLU between them, then
    LayerNorm. The Fourier features are computed on the host (action_fourier_features).
    """

    def generate_graph(self, layer_cfg: LayerConfiguration, quantizable: bool):
        action_cfg = self.cfg.action_cfg
        graph = ModelGraph(
            self,
            {"features": (1, 1, action_cfg.num_waypoints, action_cfg.num_input_features)},
            quantizable,
        )
        graph.save([self._build_in_proj(graph, graph.inputs["features"])])

    def _build_in_proj(self, graph: ModelGraph, features: Node) -> Node:
        action_cfg = self.cfg.action_cfg
        base_name = f"{action_cfg.param_base_name}.action_in_proj"
        trunk = f"{base_name}.encoder.trunk"
        hidden = graph.activation(graph.linear(f"{trunk}.0", features), "silu")
        # trunk = [Linear, SiLU, (RMSNorm, Linear, SiLU) * (n - 1), RMSNorm, Linear].
        for block in range(action_cfg.num_in_proj_layers):
            idx = 2 + 3 * block
            hidden = graph.rms_norm(f"{trunk}.{idx}", hidden, epsilon=1e-5)
            hidden = graph.linear(f"{trunk}.{idx + 1}", hidden)
            if block < action_cfg.num_in_proj_layers - 1:
                hidden = graph.activation(hidden, "silu")
        return graph.layer_norm(f"{base_name}.norm", hidden, epsilon=1e-5)


@dataclass
class ActionPreModel(LanguagePreModel):
    """Expert layer up to the attention: writes the action tokens' K and V to the language model's
    cache of the same layer."""


@dataclass
class ActionCacheModel(LanguageCacheModel):
    """Attention of the action tokens to the cache, with a runtime mask.

    The mask admits the prefix and the action tokens themselves, without a causal mask among them.
    """

    @property
    def _uses_group_future_token_mask(self) -> bool:
        return True


@dataclass
class ActionPostModel(LanguagePostModel):
    """Expert layer after the attention. The last layer ends with the final RMSNorm and the
    action output projection, which predicts the flow velocity of every action value."""

    def _build_post_transformer(self, graph: ModelGraph, input_node: Node) -> list[Node]:
        norm = graph.rms_norm(f"{self.hf_model.language_model_param_base_name}.norm", input_node)
        return [graph.linear(f"{self.cfg.action_cfg.param_base_name}.action_out_proj", norm)]


@dataclass
class ActionExpertModel(BaseModel):
    """Flow-matching action expert that attends to the language model's KV cache (Alpamayo2-Edge).

    One Euler step runs the input projection, then for each layer the pre, cache and post models,
    with the action tokens' K and V written to the language model's cache right after the prefix.
    Every step overwrites the same cache rows, so each step attends to the prefix only.
    """
    expert_cfg: VlmConfig = field(init=False)
    expert_hf_model: LocalHuggingFaceModel = field(init=False)

    def __post_init__(self):
        self.expert_cfg = self.cfg.for_action_expert()
        # The expert's layers use the language model's tensor names under its own prefix.
        self.expert_hf_model = copy.copy(self.hf_model)
        self.expert_hf_model.__dict__["language_model_param_base_name"] = (
            f"{self.cfg.action_cfg.param_base_name}.expert"
        )
        self._check_kv_geometry()

    def _check_kv_geometry(self):
        attn_cfg = self.cfg.lm_cfg.attn_cfg
        base_name = self.expert_hf_model.language_model_param_base_name
        for name, num_heads in (("q_proj", attn_cfg.num_attention_heads),
                                ("k_proj", attn_cfg.num_key_value_heads)):
            param = f"{base_name}.layers.0.self_attn.{name}.weight"
            if not self.hf_model.param_exists(param):
                raise ValueError(f"The action expert has no tensor {param}")
            shape = self.hf_model.load_np_param(param).shape
            expected = (num_heads * attn_cfg.head_dim, self.cfg.action_cfg.hidden_size)
            if shape != expected:
                raise ValueError(
                    f"{param} has shape {shape}; an expert sharing the language model's attention "
                    f"geometry needs {expected}"
                )

    @property
    def num_tokens(self) -> int:
        return self.cfg.action_cfg.num_waypoints

    def _get_part_model(self, part: str, idx: int = 0) -> BaseModel:
        kwargs = dict(sima_path=self.sima_path, hf_model=self.expert_hf_model)
        prefix = f"{self.model_name}_n{self.num_tokens}"
        match part:
            case "in":
                return ActionInProjModel(self.expert_cfg, f"{prefix}_in", **kwargs)
            case "pre":
                return ActionPreModel(
                    self.expert_cfg, f"{prefix}_pre_layer{idx}", **kwargs,
                    num_tokens=self.num_tokens, layer_idx=idx,
                )
            case "post":
                return ActionPostModel(
                    self.expert_cfg, f"{prefix}_post_layer{idx}", **kwargs,
                    num_tokens=self.num_tokens, layer_idx=idx, final_softcapping=None,
                )
            case "cache":
                # idx is the context length.
                return ActionCacheModel(
                    self.expert_cfg, f"{prefix}_cache_ctx{idx}", **kwargs,
                    num_tokens=self.num_tokens, token_idx=idx - self.num_tokens,
                    logit_softcapping=None,
                )
        raise ValueError(f"Unknown action expert part {part!r}")

    def gen_files(
        self,
        gen_mode: FileGenMode,
        *,
        gen_config: GenConfiguration,
        log_level: int = logging.NOTSET,
        num_processes: int = 1,
        resume: bool = False,
    ):
        parts = {"action_in": "in", "action_pre": "pre", "action_post": "post", "action_cache": "cache"}
        model_list = [
            (self._get_part_model(parts[layer_id.part], layer_id.part_idx), {"precision": precision})
            for layer_id, precision in gen_config["precision"].items()
            if layer_id.part in parts
        ]
        self.gen_files_from_model_list(model_list, gen_mode, num_processes, log_level, resume)

    def sample_actions(
        self,
        eval_mode: EvalMode,
        noise: np.ndarray,
        kv_cache: list[list[np.ndarray]],
        prefix_length: int,
        freq_real: np.ndarray,
        freq_imag: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Integrate the flow from noise to actions on the host.

        Args:
            eval_mode: Evaluation mode of the compiled parts.
            noise: (num_waypoints, action_dim) actions at t=0.
            kv_cache: Per layer, the language model's cache as in LanguageModel.run_model:
                [key, key_scale, value, value_scale] with a quantized KV cache, else [key, value].
                Rows prefix_length to prefix_length + num_waypoints are overwritten.
            prefix_length: Number of cached tokens, up to and including the anchor token.
            freq_real, freq_imag: (1, 1, num_waypoints, rope_dimension_count / 2) RoPE tables of
                the action tokens.

        Returns:
            The actions at t=1 and the velocity of every step.
        """
        action_cfg = self.cfg.action_cfg
        num_tokens = self.num_tokens
        context = action_cfg.get_cache_context_length(
            prefix_length, self.cfg.pipeline_cfg.max_num_tokens
        )
        mask = np.full((1, 1, num_tokens, context), np.finfo(np.float32).min, np.float32)
        mask[..., :prefix_length + num_tokens] = 0
        rows = slice(prefix_length, prefix_length + num_tokens)
        in_proj = self._get_part_model("in")
        cache_model = self._get_part_model("cache", context)
        layers = [
            (self._get_part_model("pre", i), self._get_part_model("post", i))
            for i in range(self.cfg.lm_cfg.num_hidden_layers)
        ]

        actions = noise.astype(np.float32)
        time_steps = np.linspace(0.0, 1.0, action_cfg.num_inference_steps + 1, dtype=np.float32)
        velocities = []
        for step in range(action_cfg.num_inference_steps):
            features = action_fourier_features(actions, time_steps[step], action_cfg.fourier_freqs)
            hidden = in_proj.run_model(eval_mode, [features[None, None]])[0]
            for (pre_model, post_model), layer_cache in zip(layers, kv_cache):
                query, *new_kv = pre_model.run_model(eval_mode, [hidden, freq_real, freq_imag])
                for buffer, rows_value in zip(layer_cache, new_kv):
                    buffer[..., rows, :] = rows_value
                cache_ifms = [query, *(buffer[..., :context, :] for buffer in layer_cache)]
                # The mask follows the keys (and their scales).
                cache_ifms.insert(1 + len(layer_cache) // 2, mask)
                attn = cache_model.run_model(eval_mode, cache_ifms)[0]
                hidden = post_model.run_model(eval_mode, [hidden, attn])[0]
            velocity = hidden.reshape(num_tokens, action_cfg.action_dim)
            velocities.append(velocity)
            actions = actions + (time_steps[step + 1] - time_steps[step]) * velocity
        return actions, velocities
