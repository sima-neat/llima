"""FP32 NumPy reference of one OpenFly (AeroBrain) decision, stage by stage.

It computes what the published OpenFlyV2 policy computes for one request, from the checkpoint's
canonical tensors, independent of LLiMa's graph builders and of the compile-time folds:

1. ``mrope_positions``: the Qwen3.5 multimodal positions of the prompt (text one each, the image
   its temporal/height/width grid);
2. ``vision``: the Qwen3.5 vision tower and merger over the Qwen-patchified camera image;
3. ``prefix``: the hybrid language model (Gated DeltaNet and gated full-attention layers) over the
   prefix rows: the input of every layer, the K/V of the attention layers and the last layer's
   output before the final norm;
4. ``prior``: the motion prior's network on the readout row and the state: raw template logits
   and raw coefficients (the template choice and the source sample are the flow source's host
   math, ``conditioning.flow_start``);
5. ``velocity``: the action expert over the suffix [state row ; action rows]; its linear layers
   see the suffix alone from a zero state, its attention layers attend jointly to [prefix K/V of
   the same layer ; suffix].

The Qwen3.5 layers follow Transformers' ``modeling_qwen3_5`` (RMSNorm with (1 + w), gated RMSNorm
in the linear layers, output-gated attention with q/k norms, partial interleaved M-RoPE), which
the published model runs. The Gated DeltaNet recurrence is written in its recurrent form, which
is the definition (``torch_recurrent_gated_delta_rule``); the published model on CPU calls
Transformers' chunked form (``torch_chunk_gated_delta_rule``), equal to it up to FP32 rounding.

Everything here is FP32. The published policy loaded with ``dtype=float32`` (the checkpoint's
``rl_eval_compute_dtype``) still holds its language model in BF16: the checkpoint's
``text_config.dtype`` is ``bfloat16`` and Transformers loads that sub-model in its own dtype, so
the language model's activations are rounded to BF16 (about 0.3 % relative per layer, 1 to 2 % at
the final hidden state). This reference equals the published policy with the language model
upcast to FP32; against the policy as loaded it differs by that BF16 rounding.

Rules the pinned reference has not fixed yet are explicit fields of ``ReferenceRules``; nothing
here guesses them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from sima_lmm.model.action.conditioning import SOURCE_COEFFICIENTS, SOURCE_LOGITS, sinusoidal_embedding
from sima_lmm.model.action.prefix_layout import SuffixAttention

LANGUAGE = "model.language_model"
VISION = "model.visual"
EXPERT = "action_expert"
PRIOR = "source_prior"

LINEAR = "linear_attention"
FULL = "full_attention"

# The published model's time embedding (aerobrain.create_sinusoidal_pos_embedding defaults).
TIME_MIN_PERIOD = 4e-3
TIME_MAX_PERIOD = 4.0


@dataclass(frozen=True)
class ReferenceRules:
    """Rules of the published reference that its pinned specification decides.

    Attributes:
        prior_reads: "pre_norm" when the prior reads the readout row as the last layer gives it,
            "post_norm" when after the language model's final norm.
        suffix_attention: SuffixAttention value between the suffix rows (state row and actions).
    """
    prior_reads: str
    suffix_attention: str

    def __post_init__(self):
        if self.prior_reads not in ("pre_norm", "post_norm"):
            raise ValueError(f"prior_reads must be 'pre_norm' or 'post_norm', got {self.prior_reads!r}")
        if self.suffix_attention not in SuffixAttention.ALL:
            raise ValueError(f"suffix_attention must be one of {SuffixAttention.ALL}, got {self.suffix_attention!r}")


# ------------------------------------------------------------------------------ math


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    # torch.nn.functional.softplus (beta 1, threshold 20).
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi).astype(np.float32) * (x + 0.044715 * x ** 3)))


def _gelu(x: np.ndarray) -> np.ndarray:
    from math import erf, sqrt

    return (0.5 * x * (1.0 + np.vectorize(erf, otypes=[np.float64])(x / sqrt(2.0)))).astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + np.float32(eps)) * weight + bias


def _rms_one_plus(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Qwen3.5 RMSNorm: x / rms(x) * (1 + w)."""
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(eps)) * (np.float32(1.0) + weight)


def _l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + np.float32(eps))


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def gated_delta_rule(q: np.ndarray, k: np.ndarray, v: np.ndarray, g: np.ndarray, beta: np.ndarray,
                     state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The gated delta rule, recurrent form (Transformers ``torch_recurrent_gated_delta_rule`` with
    ``use_qk_l2norm_in_kernel``): q, k [T, H, Dk], v [T, H, Dv], g, beta [T, H]; state [H, Dk, Dv]
    (None = zero). Returns (out [T, H, Dv], final state)."""
    q = _l2norm(q) * np.float32(q.shape[-1] ** -0.5)
    k = _l2norm(k)
    heads, dk, dv = k.shape[1], k.shape[2], v.shape[2]
    s = np.zeros((heads, dk, dv), np.float32) if state is None else state.astype(np.float32).copy()
    out = np.zeros((q.shape[0], heads, dv), np.float32)
    for t in range(q.shape[0]):
        s = s * np.exp(g[t])[:, None, None]
        memory = np.einsum("hkv,hk->hv", s, k[t])
        delta = (v[t] - memory) * beta[t][:, None]
        s = s + k[t][:, :, None] * delta[:, None, :]
        out[t] = np.einsum("hkv,hk->hv", s, q[t])
    return out, s


# ------------------------------------------------------------------------- reference


class OpenFlyReference:
    """The reference runs the valid prefix rows alone (``runs_valid_rows``), as the published
    policy runs its unpadded sequence.

    Args:
        text: Hugging Face config of the language model (Qwen3.5 text).
        vision: Hugging Face config of the vision tower.
        expert: Hugging Face config of the action expert (Qwen3.5 text).
        prior: The checkpoint's motion_prior_config.
        load: Canonical tensor name -> FP32 array.
        rules: The reference rules (ReferenceRules).
        readout: The prior reads the valid prefix row this many rows before the end.
        memory: The memory encoder's MemoryEncoderSpec (None without a memory slot).
    """

    def __init__(self, text: Mapping[str, Any], vision: Mapping[str, Any], expert: Mapping[str, Any],
                 prior: Mapping[str, Any], load: Callable[[str], np.ndarray], rules: ReferenceRules,
                 readout: int = 1, memory: Any = None):
        self.text, self.vision_cfg, self.expert, self.prior_cfg = text, vision, expert, prior
        self.rules, self._load, self._cache, self.readout = rules, load, {}, readout
        self.memory = memory

    runs_valid_rows = True

    def embeds(self, key: str, inputs: Mapping[str, np.ndarray]) -> np.ndarray:
        """The rows of the embeds segment ``key`` from the request's inputs: the memory slot
        [P + E·Q, d] (memory_encoder_reference, FP64 rounded to FP32). Without inputs the slot is
        all masked: zero rows."""
        from sima_lmm.model.action.memory_encoder import MEMORY_INPUTS, memory_encoder_reference
        from sima_lmm.model.action.vla_config import MEMORY_ENCODER_LAYER

        if key != MEMORY_ENCODER_LAYER or self.memory is None:
            raise ValueError(f"The reference has no embeds segment {key!r}")
        width = int(self.text["hidden_size"])
        if not any(name in inputs for name in MEMORY_INPUTS):
            return np.zeros((self.memory.rows, width), np.float32)
        return memory_encoder_reference(self.w, self.memory, inputs).astype(np.float32)

    def w(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = np.ascontiguousarray(self._load(name), np.float32)
        return self._cache[name]

    def _linear(self, name: str, x: np.ndarray, bias: bool = False) -> np.ndarray:
        y = x @ self.w(f"{name}.weight").T
        return y + self.w(f"{name}.bias") if bias else y

    # ----------------------------------------------------------------- positions

    def mrope_positions(self, ids: np.ndarray, image_token: int, grid: tuple[int, int] | None = None) -> np.ndarray:
        """[3, T] (temporal, height, width) positions of one prompt with at most one image whose
        rows are the runs of ``image_token`` (Qwen3.5 ``get_rope_index`` for a single image).
        ``grid`` is the image's (rows, columns) after the spatial merge; None = a square image."""
        ids = np.asarray(ids)
        positions = np.zeros((3, ids.size), np.int64)
        image = np.flatnonzero(ids == image_token)
        nxt = 0
        if image.size:
            start, rows = int(image[0]), image.size
            if grid is None:
                side = int(round(np.sqrt(rows)))
                grid = (side, side)
            height, width = (int(v) for v in grid)
            if height * width != rows or not np.array_equal(image, np.arange(start, start + rows)):
                raise ValueError(f"The reference expects one contiguous image span of {height} x {width} rows, "
                                 f"got {rows} rows")
            positions[:, :start] = np.arange(start)
            h, w = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
            positions[0, start:start + rows] = start
            positions[1, start:start + rows] = start + h.reshape(-1)
            positions[2, start:start + rows] = start + w.reshape(-1)
            nxt = start + max(height, width)
            tail = ids.size - (start + rows)
            positions[:, start + rows:] = nxt + np.arange(tail)
        else:
            positions[:] = np.arange(ids.size)
        return positions

    def _mrope(self, cfg: Mapping[str, Any], positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """cos, sin [T, rotary dim] of the interleaved M-RoPE for positions [3, T]."""
        rope = cfg["rope_parameters"]
        head_dim = int(cfg["head_dim"])
        dim = int(head_dim * float(rope.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))))
        inv = (1.0 / (float(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))))
        inv = inv.astype(np.float32)
        freqs = positions.astype(np.float32)[:, :, None] * inv[None, None, :]  # [3, T, dim/2]
        merged = freqs[0].copy()
        section = rope.get("mrope_section", [dim // 2, 0, 0])
        for axis, offset in ((1, 1), (2, 2)):
            idx = slice(offset, section[axis] * 3, 3)
            merged[:, idx] = freqs[axis][:, idx]
        emb = np.concatenate([merged, merged], axis=-1)
        return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)

    # -------------------------------------------------------------------- vision

    def vision(self, pixels: np.ndarray, grid: tuple[int, int, int]) -> np.ndarray:
        """Qwen-patchified pixels [patches, 3 * T * P * P] of one image with grid (t, h, w) in
        patches -> image rows [patches / merge^2, out width]."""
        cfg = self.vision_cfg
        hidden, heads, merge = int(cfg["hidden_size"]), int(cfg["num_heads"]), int(cfg["spatial_merge_size"])
        t, h, w = grid
        x = np.asarray(pixels, np.float32).reshape(t * h * w, -1) @ self.w(f"{VISION}.patch_embed.proj.weight") \
            .reshape(hidden, -1).T + self.w(f"{VISION}.patch_embed.proj.bias")
        x = x + self._vision_positions(t, h, w, hidden, merge)
        cos, sin = self._vision_rope(t, h, w, hidden // heads, merge)
        for i in range(int(cfg["depth"])):
            p = f"{VISION}.blocks.{i}"
            n = _layer_norm(x, self.w(f"{p}.norm1.weight"), self.w(f"{p}.norm1.bias"), 1e-6)
            qkv = self._linear(f"{p}.attn.qkv", n, True).reshape(x.shape[0], 3, heads, -1)
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))  # [H, T, D]
            q, k = q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin
            a = _softmax(q @ k.transpose(0, 2, 1) * np.float32((hidden // heads) ** -0.5)) @ v
            x = x + self._linear(f"{p}.attn.proj", a.transpose(1, 0, 2).reshape(x.shape[0], -1), True)
            n = _layer_norm(x, self.w(f"{p}.norm2.weight"), self.w(f"{p}.norm2.bias"), 1e-6)
            act = _gelu_tanh if cfg.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh" else _gelu
            x = x + self._linear(f"{p}.mlp.linear_fc2", act(self._linear(f"{p}.mlp.linear_fc1", n, True)), True)
        m = f"{VISION}.merger"
        x = _layer_norm(x, self.w(f"{m}.norm.weight"), self.w(f"{m}.norm.bias"), 1e-6).reshape(-1, hidden * merge ** 2)
        return self._linear(f"{m}.linear_fc2", _gelu(self._linear(f"{m}.linear_fc1", x, True)), True)

    @staticmethod
    def _block_order(h: int, w: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
        """(row, col) of each patch in the spatial-merge-block order of the patch sequence."""
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        shape = (h // merge, merge, w // merge, merge)
        return rows.reshape(shape).transpose(0, 2, 1, 3).reshape(-1), cols.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)

    def _vision_positions(self, t: int, h: int, w: int, hidden: int, merge: int) -> np.ndarray:
        """The learned square position table resampled bilinearly (align_corners) to (h, w)."""
        table = self.w(f"{VISION}.pos_embed.weight")
        side = int(round(np.sqrt(table.shape[0])))
        rows, cols = self._block_order(h, w, merge)

        def taps(index, size):
            src = index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
            floor = np.floor(src)
            near = np.clip(floor.astype(np.int64), 0, side - 1)
            far = np.clip(floor.astype(np.int64) + 1, 0, side - 1)
            frac = (src - floor).astype(np.float32)
            return near, far, np.float32(1.0) - frac, frac

        hn, hf, hwn, hwf = taps(rows, h)
        wn, wf, wwn, wwf = taps(cols, w)
        out = (table[hn * side + wn] * (hwn * wwn)[:, None] + table[hn * side + wf] * (hwn * wwf)[:, None]
               + table[hf * side + wn] * (hwf * wwn)[:, None] + table[hf * side + wf] * (hwf * wwf)[:, None])
        return np.tile(out, (t, 1))

    def _vision_rope(self, t: int, h: int, w: int, head_dim: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
        dim = head_dim // 2
        inv = (1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
        rows, cols = self._block_order(h, w, merge)
        freqs = np.concatenate([rows[:, None] * inv[None], cols[:, None] * inv[None]], axis=1).astype(np.float32)
        freqs = np.tile(freqs, (t, 1))
        emb = np.concatenate([freqs, freqs], axis=-1)
        return np.cos(emb)[None], np.sin(emb)[None]

    # -------------------------------------------------------------------- layers

    def _linear_attention(self, p: str, cfg: Mapping[str, Any], x: np.ndarray, valid: np.ndarray | None
                          ) -> np.ndarray:
        """Qwen3.5 Gated DeltaNet over rows x [T, width] from a zero conv and delta state; rows
        with valid = False are zeroed at the input (Transformers apply_mask_to_padding_states)."""
        if valid is not None:
            x = x * valid[:, None].astype(np.float32)
        hk, dk = int(cfg["linear_num_key_heads"]), int(cfg["linear_key_head_dim"])
        hv, dv = int(cfg["linear_num_value_heads"]), int(cfg["linear_value_head_dim"])
        a = f"{p}.linear_attn"
        mixed = self._linear(f"{a}.in_proj_qkv", x)  # [T, C]
        kernel = self.w(f"{a}.conv1d.weight")[:, 0, :]  # [C, K]
        size = kernel.shape[1]
        padded = np.concatenate([np.zeros((size - 1, mixed.shape[1]), np.float32), mixed], axis=0)
        conv = sum(padded[j:j + mixed.shape[0]] * kernel[:, j] for j in range(size))
        conv = _silu(conv)
        q, k, v = conv[:, :hk * dk], conv[:, hk * dk:2 * hk * dk], conv[:, 2 * hk * dk:]
        rows = x.shape[0]
        q, k, v = q.reshape(rows, hk, dk), k.reshape(rows, hk, dk), v.reshape(rows, hv, dv)
        beta = _sigmoid(self._linear(f"{a}.in_proj_b", x))
        g = -np.exp(self.w(f"{a}.A_log")) * _softplus(self._linear(f"{a}.in_proj_a", x) + self.w(f"{a}.dt_bias"))
        if hv // hk > 1:
            q, k = np.repeat(q, hv // hk, axis=1), np.repeat(k, hv // hk, axis=1)
        out, _ = gated_delta_rule(q, k, v, g.astype(np.float32), beta.astype(np.float32))
        z = self._linear(f"{a}.in_proj_z", x).reshape(rows, hv, dv)
        normed = out / np.sqrt((out * out).mean(-1, keepdims=True) + np.float32(cfg["rms_norm_eps"]))
        normed = normed * self.w(f"{a}.norm.weight") * _silu(z)
        return self._linear(f"{a}.out_proj", normed.reshape(rows, hv * dv))

    def _qkv(self, p: str, cfg: Mapping[str, Any], n: np.ndarray, cos: np.ndarray, sin: np.ndarray):
        """Query [H, T, D] and its output gate [T, H*D], keys and values [KV, T, D] (keys after k_norm and
        RoPE) of one gated attention layer."""
        heads, kv, dim = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
        eps = float(cfg["rms_norm_eps"])
        a = f"{p}.self_attn"
        rows = n.shape[0]
        qg = self._linear(f"{a}.q_proj", n).reshape(rows, heads, 2 * dim)
        q, gate = qg[..., :dim], qg[..., dim:].reshape(rows, heads * dim)
        q = _rms_one_plus(q, self.w(f"{a}.q_norm.weight"), eps).transpose(1, 0, 2)
        k = _rms_one_plus(self._linear(f"{a}.k_proj", n).reshape(rows, kv, dim), self.w(f"{a}.k_norm.weight"), eps)
        k = k.transpose(1, 0, 2)
        v = self._linear(f"{a}.v_proj", n).reshape(rows, kv, dim).transpose(1, 0, 2)
        rot = cos.shape[-1]

        def rope(x):
            return np.concatenate([x[..., :rot] * cos + _rotate_half(x[..., :rot]) * sin, x[..., rot:]], axis=-1)

        return rope(q), gate, rope(k), v

    def _attend(self, p: str, cfg: Mapping[str, Any], q, gate, keys, values, visible: np.ndarray) -> np.ndarray:
        """Output-gated attention: q [H, T, D], keys/values [KV, S, D], visible bool [T, S]."""
        heads, dim = q.shape[0], q.shape[2]
        group = heads // keys.shape[0]
        keys, values = np.repeat(keys, group, axis=0), np.repeat(values, group, axis=0)
        scores = q @ keys.transpose(0, 2, 1) * np.float32(dim ** -0.5)
        scores = np.where(visible[None], scores, np.float32(-np.inf))
        out = (_softmax(scores) @ values).transpose(1, 0, 2).reshape(q.shape[1], heads * dim)
        return self._linear(f"{p}.self_attn.o_proj", out * _sigmoid(gate))

    def _mlp(self, p: str, x: np.ndarray) -> np.ndarray:
        return self._linear(f"{p}.mlp.down_proj",
                            _silu(self._linear(f"{p}.mlp.gate_proj", x)) * self._linear(f"{p}.mlp.up_proj", x))

    # -------------------------------------------------------------------- prefix

    def embed(self, tokens: np.ndarray) -> np.ndarray:
        return self.w(f"{LANGUAGE}.embed_tokens.weight")[np.asarray(tokens, np.int64)]

    def prefix(self, hidden: np.ndarray, valid: np.ndarray, positions: np.ndarray, keep_inputs: bool = False
               ) -> dict[str, np.ndarray]:
        """The language model over the prefix rows hidden [T, width] (valid [T] bool, positions [3, T]):
        cache_key_l{i} / cache_val_l{i} [kv, T, D] of every attention layer (keys after norm and
        RoPE), ``last_hidden`` [T, width] (the last layer's output, before the final norm) and, with
        keep_inputs, hidden_in_l{i}. Attention is causal over valid rows."""
        cfg = self.text
        valid = np.asarray(valid, bool)
        eps = float(cfg["rms_norm_eps"])
        x = np.asarray(hidden, np.float32)
        cos, sin = self._mrope(cfg, positions)
        rows = x.shape[0]
        visible = np.tril(np.ones((rows, rows), bool)) & valid[None, :]
        visible |= np.eye(rows, dtype=bool)  # a masked row attends to itself (its output is unused)
        out: dict[str, np.ndarray] = {}
        for i, kind in enumerate(cfg["layer_types"]):
            p = f"{LANGUAGE}.layers.{i}"
            if keep_inputs:
                out[f"hidden_in_l{i}"] = x.copy()
            n = _rms_one_plus(x, self.w(f"{p}.input_layernorm.weight"), eps)
            if kind == LINEAR:
                x = x + self._linear_attention(p, cfg, n, valid)
            elif kind == FULL:
                q, gate, k, v = self._qkv(p, cfg, n, cos, sin)
                out[f"cache_key_l{i}"], out[f"cache_val_l{i}"] = k, v
                x = x + self._attend(p, cfg, q, gate, k, v, visible)
            else:
                raise ValueError(f"Unknown layer type {kind!r}")
            x = x + self._mlp(p, _rms_one_plus(x, self.w(f"{p}.post_attention_layernorm.weight"), eps))
        out["last_hidden"] = x
        return out

    def final_norm(self, x: np.ndarray) -> np.ndarray:
        return _rms_one_plus(x, self.w(f"{LANGUAGE}.norm.weight"), float(self.text["rms_norm_eps"]))

    # --------------------------------------------------------------------- prior

    def prior(self, readout: np.ndarray, state_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The motion prior's network (msp MotionPredictionHead with the zero, fully masked history the
        published TemplateMotionPrior passes): readout row [width] and normalized state [4] ->
        (raw logits [K] without logit_shift, raw coefficients [K, 2] before the softplus of column 0)."""
        h = np.asarray(readout, np.float32)
        if self.rules.prior_reads == "post_norm":
            h = self.final_norm(h)
        p = f"{PRIOR}.prediction_head"
        settings = self.prior_cfg.get("head_settings", {})
        arm = settings.get("arm", "fusion")
        steps = int(settings.get("history_steps", 12))
        token = _layer_norm(h, self.w(f"{p}.norm.weight"), self.w(f"{p}.norm.bias"), 1e-5)
        if arm not in ("token", "fusion"):
            token = np.zeros_like(token)
        width = self.w(f"{p}.history_encoder.0.weight").shape[1]
        history = np.zeros(width, np.float32)  # zero actions, mask 0 (steps x (action_dim + 1))
        if width != steps * (int(settings.get("action_dim", 4)) + 1):
            raise ValueError(f"history_encoder takes {width} values; history_steps {steps} implies another width")
        encoded = _silu(self._linear(f"{p}.history_encoder.2", _silu(self._linear(f"{p}.history_encoder.0", history, True)),
                                     True))
        if arm not in ("history", "fusion"):
            encoded = np.zeros_like(encoded)
        state = _silu(self._linear(f"{p}.state_encoder.0", np.asarray(state_norm, np.float32), True))
        z = _silu(self._linear(f"{p}.trunk.0", np.concatenate([token, encoded, state]), True))
        z = _silu(self._linear(f"{p}.trunk.2", z, True))
        return self._linear(f"{p}.classifier", z, True), self._linear(f"{p}.regressor", z, True).reshape(-1, 2)

    def source(self, backbone: Mapping[str, np.ndarray], valid: np.ndarray, state: np.ndarray) -> dict[str, np.ndarray]:
        """The prior's outputs by buffer name for the flow source (conditioning.flow_start): its
        readout row is the valid prefix row ``readout`` rows before the end."""
        row = int(np.flatnonzero(np.asarray(valid, bool))[-self.readout])
        logits, coefficients = self.prior(backbone["last_hidden"][row], np.asarray(state, np.float32)[:int(self.prior_cfg.get("state_dim", 4))])
        return {SOURCE_LOGITS: logits, SOURCE_COEFFICIENTS: coefficients.reshape(-1)}

    # -------------------------------------------------------------------- expert

    def suffix(self, x: np.ndarray, time: float, state_norm: np.ndarray) -> np.ndarray:
        """[state row ; action rows] [1 + horizon, expert width] (aerobrain.embed_suffix)."""
        width = self.w("action_in_proj.weight").shape[0]
        actions = self._linear("action_in_proj", np.asarray(x, np.float32), True)
        times = sinusoidal_embedding(np.asarray([time]), width, TIME_MIN_PERIOD, TIME_MAX_PERIOD).astype(np.float32)
        joint = np.concatenate([actions, np.repeat(times, actions.shape[0], axis=0)], axis=1)
        rows = self._linear("action_time_mlp_out", _silu(self._linear("action_time_mlp_in", joint, True)), True)
        state = self._linear("state_proj", np.asarray(state_norm, np.float32)[None], True)
        return np.concatenate([state, rows], axis=0)

    def velocity(self, x: np.ndarray, time: float, caches: Mapping[str, np.ndarray], prefix_valid: np.ndarray,
                 next_position: int, state_norm: np.ndarray, keep_inputs: bool = False) -> dict[str, np.ndarray]:
        """One Euler step's velocity: x [horizon, lanes] at time t, the prefix caches, the prefix rows'
        validity, the first suffix position (last valid prefix position + 1). Returns velocity
        [horizon, lanes] and, with keep_inputs, each expert layer's input expert_in_l{i}."""
        cfg = self.expert
        eps = float(cfg["rms_norm_eps"])
        h = self.suffix(x, time, state_norm)
        rows = h.shape[0]
        positions = np.repeat((next_position + np.arange(rows))[None], 3, axis=0)
        cos, sin = self._mrope(cfg, positions)
        prefix_valid = np.asarray(prefix_valid, bool)
        if self.rules.suffix_attention == SuffixAttention.CAUSAL:
            own = np.tril(np.ones((rows, rows), bool))
        else:
            own = np.ones((rows, rows), bool)
        visible = np.concatenate([np.repeat(prefix_valid[None], rows, axis=0), own], axis=1)
        out: dict[str, np.ndarray] = {}
        for i, kind in enumerate(cfg["layer_types"]):
            p = f"{EXPERT}.layers.{i}"
            if keep_inputs:
                out[f"expert_in_l{i}"] = h.copy()
            n = _rms_one_plus(h, self.w(f"{p}.input_layernorm.weight"), eps)
            if kind == LINEAR:
                h = h + self._linear_attention(p, cfg, n, None)
            else:
                q, gate, k, v = self._qkv(p, cfg, n, cos, sin)
                keys = np.concatenate([caches[f"cache_key_l{i}"], k], axis=1)
                values = np.concatenate([caches[f"cache_val_l{i}"], v], axis=1)
                h = h + self._attend(p, cfg, q, gate, keys, values, visible)
            h = h + self._mlp(p, _rms_one_plus(h, self.w(f"{p}.post_attention_layernorm.weight"), eps))
        h = _rms_one_plus(h, self.w(f"{EXPERT}.norm.weight"), eps)
        out["velocity"] = self._linear("action_out_proj", h[1:], True)
        return out
