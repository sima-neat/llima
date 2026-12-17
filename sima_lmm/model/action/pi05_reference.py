"""FP32 PyTorch reference of a pi0.5 action model, from the checkpoint's canonical tensors.

It computes what LeRobot's PI05Pytorch computes (SigLIP + projector, the PaliGemma prefix
with its 2-D mask and cumsum positions, and the action expert with adaptive RMSNorm over
[prefix K/V ; own K/V]) with fixed shapes, in FP32, independent of LLiMa's graph builders.
Used for fixtures and per-part checks.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from sima_lmm.model.action.prefix_layout import expert_mask, expert_positions
from sima_lmm.model.action.vla_config import VlaConfig

VISION = "vision_tower.vision_model"
LANGUAGE = "language_model.model"
PROJECTOR = "multi_modal_projector.linear"


def _gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Split-half RoPE; x [heads, T, D], cos/sin [T, D/2]."""
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class Pi05Reference:
    """Args:
        vla: The compiled model's configuration.
        load: Canonical tensor name -> FP32 array (dequantized if stored quantized).
    """

    def __init__(self, vla: VlaConfig, load: Callable[[str], np.ndarray], tables: dict[str, np.ndarray]):
        self.vla, self._load, self._cache = vla, load, {}
        self.adarms = tables["adarms"]
        lm = vla.backbone.lm_cfg
        self.heads, self.kv_heads, self.head_dim = (
            lm.attn_cfg.num_attention_heads, lm.attn_cfg.num_key_value_heads, lm.attn_cfg.head_dim)
        self.eps = lm.rms_norm_eps
        self.inv_freq = 1.0 / (lm.rope_cfg.rope_theta ** (
            torch.arange(0, self.head_dim, 2, dtype=torch.float64) / self.head_dim))

    def w(self, name: str) -> torch.Tensor:
        if name not in self._cache:
            self._cache[name] = torch.from_numpy(np.ascontiguousarray(self._load(name), np.float32))
        return self._cache[name]

    def linear(self, name: str, x: torch.Tensor, bias: bool = False) -> torch.Tensor:
        return F.linear(x, self.w(f"{name}.weight"), self.w(f"{name}.bias") if bias else None)

    def rope_tables(self, positions: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        angles = torch.from_numpy(np.asarray(positions, np.float64))[:, None] * self.inv_freq[None, :]
        return angles.cos().float(), angles.sin().float()

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def embed(self, tokens: np.ndarray) -> np.ndarray:
        """Instruction rows: the token embedding times sqrt(width), as Gemma's scaled embedding."""
        table = self.w(f"{LANGUAGE}.embed_tokens.weight")
        scale = torch.tensor(self.vla.backbone.lm_cfg.hidden_size ** 0.5, dtype=torch.float32)
        return (table[torch.from_numpy(np.asarray(tokens, np.int64))] * scale).numpy()

    # ------------------------------------------------------------------- vision

    @torch.no_grad()
    def vision(self, image: np.ndarray) -> np.ndarray:
        """SigLIP + projector: image [1, H, W, 3] in [-1, 1] -> image tokens [256, width]."""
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
            x = x + self.linear(f"{p}.mlp.fc2", _gelu(self.linear(f"{p}.mlp.fc1", h, True)), True)
        x = F.layer_norm(x, x.shape[-1:], self.w(f"{VISION}.post_layernorm.weight"),
                         self.w(f"{VISION}.post_layernorm.bias"), vm.layer_norm_eps)
        return self.linear(PROJECTOR, x, True).numpy()

    # ------------------------------------------------------------------- prefix

    @torch.no_grad()
    def prefix(self, hidden: np.ndarray, mask: np.ndarray, positions: np.ndarray,
               keep_inputs: bool = False) -> dict[str, np.ndarray]:
        """Backbone layers over the prefix rows; returns cache_key_l{i}/cache_val_l{i} [kv, T, D]
        and, with keep_inputs, each layer's input hidden_in_l{i} [T, width]."""
        x = torch.from_numpy(np.ascontiguousarray(hidden, np.float32))
        bias = torch.from_numpy(np.where(mask, 0.0, -1e30).astype(np.float32))
        cos, sin = self.rope_tables(positions)
        caches = {}
        group = self.heads // self.kv_heads
        for i in range(self.vla.prefix.num_layers):
            p = f"{LANGUAGE}.layers.{i}"
            if keep_inputs:
                caches[f"hidden_in_l{i}"] = x.numpy().copy()
            h = self._rms(x) * (1.0 + self.w(f"{p}.input_layernorm.weight"))
            q = _rope(self.linear(f"{p}.self_attn.q_proj", h).view(-1, self.heads, self.head_dim).transpose(0, 1),
                      cos, sin)
            k = _rope(self.linear(f"{p}.self_attn.k_proj", h).view(-1, self.kv_heads, self.head_dim)
                      .transpose(0, 1), cos, sin)
            v = self.linear(f"{p}.self_attn.v_proj", h).view(-1, self.kv_heads, self.head_dim).transpose(0, 1)
            caches[f"cache_key_l{i}"], caches[f"cache_val_l{i}"] = k.numpy(), v.numpy()
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(group, 0), v.repeat_interleave(group, 0),
                                               attn_mask=bias, scale=self.head_dim ** -0.5)
            x = x + self.linear(f"{p}.self_attn.o_proj", a.transpose(0, 1).reshape(x.shape[0], -1))
            h = self._rms(x) * (1.0 + self.w(f"{p}.post_attention_layernorm.weight"))
            x = x + self.linear(f"{p}.mlp.down_proj",
                                _gelu(self.linear(f"{p}.mlp.gate_proj", h)) * self.linear(f"{p}.mlp.up_proj", h))
        return caches

    # ------------------------------------------------------------------- expert

    @torch.no_grad()
    def velocity(self, x: np.ndarray, step: int, caches: dict[str, np.ndarray], pad: np.ndarray) -> np.ndarray:
        """One Euler step's velocity: x [H, lanes], caches from prefix(), pad [T] valid prefix rows."""
        head = self.vla.head
        mask = expert_mask(pad, head.horizon, "joint", head.suffix_attention)
        positions = expert_positions(pad, head.horizon, "joint")
        adarms = self.adarms[step]
        width = self.vla.expert.lm_cfg.hidden_size
        heads, kv_heads = self.vla.expert.lm_cfg.attn_cfg.num_attention_heads, \
            self.vla.expert.lm_cfg.attn_cfg.num_key_value_heads
        group = heads // kv_heads
        table = torch.from_numpy(np.ascontiguousarray(adarms, np.float32))
        bias = torch.from_numpy(np.where(mask, 0.0, -1e30).astype(np.float32))
        cos, sin = self.rope_tables(positions)
        h = self.linear("action_in_proj", torch.from_numpy(np.ascontiguousarray(x, np.float32)), True)
        for i, layer in enumerate(self.vla.head.expert_layers):
            p, kv = f"action_expert.layers.{i}", layer["kv_layer"]
            m = table[2 * i]
            n = self._rms(h) * m[:width] + m[width:2 * width]
            q = _rope(self.linear(f"{p}.self_attn.q_proj", n).view(-1, heads, self.head_dim).transpose(0, 1), cos, sin)
            k = _rope(self.linear(f"{p}.self_attn.k_proj", n).view(-1, kv_heads, self.head_dim).transpose(0, 1),
                      cos, sin)
            v = self.linear(f"{p}.self_attn.v_proj", n).view(-1, kv_heads, self.head_dim).transpose(0, 1)
            keys = torch.cat([torch.from_numpy(caches[f"cache_key_l{kv}"]), k], dim=1).repeat_interleave(group, 0)
            values = torch.cat([torch.from_numpy(caches[f"cache_val_l{kv}"]), v], dim=1).repeat_interleave(group, 0)
            a = F.scaled_dot_product_attention(q, keys, values, attn_mask=bias, scale=self.head_dim ** -0.5)
            h = h + self.linear(f"{p}.self_attn.o_proj", a.transpose(0, 1).reshape(h.shape[0], -1)) * m[2 * width:]
            m = table[2 * i + 1]
            n = self._rms(h) * m[:width] + m[width:2 * width]
            mlp = self.linear(f"{p}.mlp.down_proj",
                              _gelu(self.linear(f"{p}.mlp.gate_proj", n)) * self.linear(f"{p}.mlp.up_proj", n))
            h = h + mlp * m[2 * width:]
        m = table[-1]
        return self.linear("action_out_proj", self._rms(h) * m[:width] + m[width:2 * width], True).numpy()
