"""FP32 PyTorch reference of a SmolVLA action model, from the checkpoint's canonical tensors.

It computes what LeRobot's SmolVLAPolicy computes (SmolVLM's SigLIP tower and pixel-shuffle
connector, the Llama prefix with its 2-D mask and cumsum positions, the state row, and the
expert whose layers attend jointly to [prefix K/V ; own K/V] or cross-attend to the prefix
K/V through their own k/v projections), with fixed shapes, in FP32, independent of LLiMa's
graph builders and of the compile-time folds (time conditioning, sqrt(hidden) scales).
Used for fixtures and per-part checks.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from sima_lmm.model.action.conditioning import sinusoidal_embedding
from sima_lmm.model.action.prefix_layout import ExpertAttention, expert_mask, expert_positions
from sima_lmm.model.action.vla_config import VlaConfig

VISION = "model.vision_model"
LANGUAGE = "model.text_model"
CONNECTOR = "model.connector.modality_projection.proj"
EXPERT = "action_expert"


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Split-half RoPE; x [heads, T, D], cos/sin [T, D/2]."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class SmolVlaReference:
    """Args:
        vla: The compiled model's configuration.
        load: Canonical tensor name -> FP32 array (dequantized if stored quantized).
        embedding_scale: The factor SmolVLA applies to image and instruction rows.
        scale_factor: The connector's pixel-shuffle factor.
    """

    def __init__(self, vla: VlaConfig, load: Callable[[str], np.ndarray], embedding_scale: float,
                 scale_factor: int):
        self.vla, self._load, self._cache = vla, load, {}
        self.embedding_scale, self.scale_factor = embedding_scale, scale_factor
        lm = vla.backbone.lm_cfg
        self.heads, self.kv_heads, self.head_dim = (
            lm.attn_cfg.num_attention_heads, lm.attn_cfg.num_key_value_heads, lm.attn_cfg.head_dim)
        self.eps = lm.rms_norm_eps
        self.inv_freq = 1.0 / (lm.rope_cfg.rope_theta ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float64) / self.head_dim))
        self.times = vla.integrator.times()

    def w(self, name: str) -> torch.Tensor:
        if name not in self._cache:
            self._cache[name] = torch.from_numpy(np.ascontiguousarray(self._load(name), np.float32))
        return self._cache[name]

    def linear(self, name: str, x: torch.Tensor, bias: bool = False) -> torch.Tensor:
        return F.linear(x, self.w(f"{name}.weight"), self.w(f"{name}.bias") if bias else None)

    def rope_tables(self, positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.from_numpy(np.asarray(positions, np.float64))[:, None] * self.inv_freq[None, :]
        return angles.cos().float(), angles.sin().float()

    def _rms(self, name: str, x: torch.Tensor, eps: float) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * self.w(f"{name}.weight")

    def _mlp(self, base: str, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.linear(f"{base}.gate_proj", x)) * self.linear(f"{base}.up_proj", x)
        return self.linear(f"{base}.down_proj", gated)

    @staticmethod
    def _attend(q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: np.ndarray,
                head_dim: int) -> torch.Tensor:
        """q [H, T, D], keys/values [KV, S, D] (grouped), mask bool [T, S] -> [T, H * D]."""
        group = q.shape[0] // keys.shape[0]
        bias = torch.from_numpy(np.where(mask, 0.0, -1e30).astype(np.float32))
        a = F.scaled_dot_product_attention(q, keys.repeat_interleave(group, 0), values.repeat_interleave(group, 0),
                                           attn_mask=bias, scale=head_dim ** -0.5)
        return a.transpose(0, 1).reshape(q.shape[1], -1)

    # ------------------------------------------------------------- prefix rows

    def embed(self, tokens: np.ndarray) -> np.ndarray:
        """Instruction rows: the token embedding times sqrt(hidden)."""
        table = self.w(f"{LANGUAGE}.embed_tokens.weight")
        return (table[torch.from_numpy(np.asarray(tokens, np.int64))] * self.embedding_scale).numpy()

    @torch.no_grad()
    def state(self, lanes: np.ndarray) -> np.ndarray:
        """The state row: state_proj over the normalized, padded state."""
        return self.linear("state_proj", torch.from_numpy(np.ascontiguousarray(lanes, np.float32)), True).numpy()

    @torch.no_grad()
    def vision(self, image: np.ndarray) -> np.ndarray:
        """SigLIP + pixel-shuffle connector, times sqrt(hidden): image [1, H, W, 3] in [-1, 1] ->
        image rows [tokens, hidden]."""
        vm = self.vla.backbone.vm_cfg
        x = torch.from_numpy(image).permute(0, 3, 1, 2)
        x = F.conv2d(x, self.w(f"{VISION}.embeddings.patch_embedding.weight"),
                     self.w(f"{VISION}.embeddings.patch_embedding.bias"), stride=vm.patch_size)
        x = x.flatten(2).transpose(1, 2)[0] + self.w(f"{VISION}.embeddings.position_embedding.weight")
        heads = vm.num_attention_heads
        for i in range(vm.num_hidden_layers):
            p = f"{VISION}.encoder.layers.{i}"
            h = F.layer_norm(x, x.shape[-1:], self.w(f"{p}.layer_norm1.weight"), self.w(f"{p}.layer_norm1.bias"),
                             vm.layer_norm_eps)
            q, k, v = (self.linear(f"{p}.self_attn.{n}_proj", h, True).view(-1, heads, x.shape[-1] // heads)
                       .transpose(0, 1) for n in ("q", "k", "v"))
            a = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(x.shape)
            x = x + self.linear(f"{p}.self_attn.out_proj", a, True)
            h = F.layer_norm(x, x.shape[-1:], self.w(f"{p}.layer_norm2.weight"), self.w(f"{p}.layer_norm2.bias"),
                             vm.layer_norm_eps)
            x = x + self.linear(f"{p}.mlp.fc2", F.gelu(self.linear(f"{p}.mlp.fc1", h, True), approximate="tanh"),
                                True)
        x = F.layer_norm(x, x.shape[-1:], self.w(f"{VISION}.post_layernorm.weight"),
                         self.w(f"{VISION}.post_layernorm.bias"), vm.layer_norm_eps)
        # SmolVLMConnector.pixel_shuffle, then the projection.
        seq, channels, s = x.shape[0], x.shape[1], self.scale_factor
        side = int(math.isqrt(seq))
        x = x.view(1, side, side, channels).view(1, side, side // s, channels * s).permute(0, 2, 1, 3)
        x = x.reshape(1, side // s, side // s, channels * s * s).permute(0, 2, 1, 3)
        x = x.reshape(seq // (s * s), channels * s * s)
        return (self.linear(CONNECTOR, x) * self.embedding_scale).numpy()

    # ------------------------------------------------------------------- prefix

    @torch.no_grad()
    def prefix(self, hidden: np.ndarray, mask: np.ndarray, positions: np.ndarray,
               keep_inputs: bool = False) -> dict[str, np.ndarray]:
        """Backbone layers over the prefix rows; returns cache_key_l{i}/cache_val_l{i} [kv, T, D]
        (keys after RoPE) and, with keep_inputs, each layer's input hidden_in_l{i} [T, hidden]."""
        x = torch.from_numpy(np.ascontiguousarray(hidden, np.float32))
        cos, sin = self.rope_tables(positions)
        caches = {}
        for i in range(self.vla.prefix.num_layers):
            p = f"{LANGUAGE}.layers.{i}"
            if keep_inputs:
                caches[f"hidden_in_l{i}"] = x.numpy().copy()
            h = self._rms(f"{p}.input_layernorm", x, self.eps)
            q = _rope(self.linear(f"{p}.self_attn.q_proj", h).view(-1, self.heads, self.head_dim).transpose(0, 1),
                      cos, sin)
            k = _rope(self.linear(f"{p}.self_attn.k_proj", h).view(-1, self.kv_heads, self.head_dim)
                      .transpose(0, 1), cos, sin)
            v = self.linear(f"{p}.self_attn.v_proj", h).view(-1, self.kv_heads, self.head_dim).transpose(0, 1)
            caches[f"cache_key_l{i}"], caches[f"cache_val_l{i}"] = k.numpy(), v.numpy()
            x = x + self.linear(f"{p}.self_attn.o_proj", self._attend(q, k, v, mask, self.head_dim))
            x = x + self._mlp(f"{p}.mlp", self._rms(f"{p}.post_attention_layernorm", x, self.eps))
        return caches

    # ------------------------------------------------------------------- expert

    @torch.no_grad()
    def velocity(self, x: np.ndarray, step: int, caches: dict[str, np.ndarray], pad: np.ndarray) -> np.ndarray:
        """One Euler step's velocity: x [H, lanes], caches from prefix(), pad [T] valid prefix rows."""
        head, lm = self.vla.head, self.vla.expert.lm_cfg
        heads, kv_heads, head_dim = (lm.attn_cfg.num_attention_heads, lm.attn_cfg.num_key_value_heads,
                                     lm.attn_cfg.head_dim)
        eps, horizon = lm.rms_norm_eps, head.horizon
        time = head.time_embedding
        embedding = sinusoidal_embedding(self.times[step:step + 1], time["dim"], time["min_period"], time["max_period"])
        actions = self.linear("action_in_proj", torch.from_numpy(np.ascontiguousarray(x, np.float32)), True)
        times = torch.from_numpy(embedding.astype(np.float32)).expand(horizon, -1)
        h = self.linear("action_time_mlp_out",
                        F.silu(self.linear("action_time_mlp_in", torch.cat([actions, times], dim=1), True)), True)
        tables = {kind: self.rope_tables(expert_positions(pad, horizon, kind)) for kind in ExpertAttention.PREFIX}
        masks = {kind: expert_mask(pad, horizon, kind, head.suffix_attention) for kind in ExpertAttention.PREFIX}
        for i, layer in enumerate(head.expert_layers):
            p, kv, kind = f"{EXPERT}.layers.{i}", layer["kv_layer"], layer["attention"]
            cos, sin = tables[kind]
            n = self._rms(f"{p}.input_layernorm", h, eps)
            q = _rope(self.linear(f"{p}.self_attn.q_proj", n).view(-1, heads, head_dim).transpose(0, 1), cos, sin)
            cached_keys = torch.from_numpy(caches[f"cache_key_l{kv}"])
            cached_values = torch.from_numpy(caches[f"cache_val_l{kv}"])
            if kind == ExpertAttention.JOINT:
                k = _rope(self.linear(f"{p}.self_attn.k_proj", n).view(-1, kv_heads, head_dim).transpose(0, 1),
                          cos, sin)
                v = self.linear(f"{p}.self_attn.v_proj", n).view(-1, kv_heads, head_dim).transpose(0, 1)
                keys, values = torch.cat([cached_keys, k], dim=1), torch.cat([cached_values, v], dim=1)
            else:
                # The prefix K/V (keys after RoPE), heads joined per token, through this layer's projections.
                tokens = cached_keys.shape[1]
                keys = self.linear(f"{p}.self_attn.k_proj", cached_keys.transpose(0, 1).reshape(tokens, -1))
                values = self.linear(f"{p}.self_attn.v_proj", cached_values.transpose(0, 1).reshape(tokens, -1))
                keys = keys.view(tokens, kv_heads, head_dim).transpose(0, 1)
                values = values.view(tokens, kv_heads, head_dim).transpose(0, 1)
            h = h + self.linear(f"{p}.self_attn.o_proj", self._attend(q, keys, values, masks[kind], head_dim))
            h = h + self._mlp(f"{p}.mlp", self._rms(f"{p}.post_attention_layernorm", h, eps))
        return self.linear("action_out_proj", self._rms(f"{EXPERT}.norm", h, eps), True).numpy()
