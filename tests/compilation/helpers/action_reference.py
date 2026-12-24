"""NumPy FP64 reference of the action-expert graph (ActionExpertModel), for tests."""

import numpy as np

from sima_lmm.model.action.conditioning import Conditioning
from sima_lmm.model.action.expert_model import (
    ACTION_IN, ACTION_OUT, EXPERT_LAYER, EXPERT_NORM, TIME_BIAS, TIME_MLP_IN, TIME_MLP_OUT,
)
from sima_lmm.model.action.prefix_layout import ExpertAttention
from sima_lmm.model.action.vla_config import VlaConfig


def expert_reference(
    params: dict[str, np.ndarray], vla: VlaConfig, first: int, end: int, inputs: dict[str, np.ndarray]
) -> np.ndarray:
    """NumPy FP64 reference of ActionExpertModel's graph (for tests), from canonical FP32 tensors."""
    lm = vla.expert.lm_cfg
    heads, kv_heads, head_dim = lm.attn_cfg.num_attention_heads, lm.attn_cfg.num_key_value_heads, lm.attn_cfg.head_dim
    width, eps = lm.hidden_size, lm.rms_norm_eps
    head = vla.head
    adaptive = head.conditioning == Conditioning.ADARMS

    def linear(name, x):
        y = x @ params[f"{name}.weight"].astype(np.float64).T
        bias = params.get(f"{name}.bias")
        return y if bias is None else y + bias

    def rms(x):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    def rope(x, real, imag):  # x [T, H, D]; split-half
        half = x.shape[-1] // 2
        a, b = x[..., :half], x[..., half:]
        c, s = real[:, None, :], imag[:, None, :]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

    def activation(x):
        if lm.mlp_cfg.act == "silu":
            return x / (1 + np.exp(-x))
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

    def norm(x, name, row):
        """(normalized x, gate)."""
        if not adaptive:
            return rms(x) * params[f"{name}.weight"], 1.0
        mod = inputs["adarms"][0, 0].astype(np.float64)[row]
        return rms(x) * mod[:width] + mod[width:2 * width], mod[2 * width:]

    def attend(q, keys, values, mask):
        group = heads // kv_heads
        out = np.empty((q.shape[0], heads, head_dim))
        for h in range(heads):
            scores = q[:, h] @ keys[:, h // group].T * head_dim ** -0.5 + mask
            p = np.exp(scores - scores.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            out[:, h] = p @ values[:, h // group]
        return out.reshape(q.shape[0], -1)

    if first == 0:
        actions = inputs["actions"][0, 0].astype(np.float64)
        if head.conditioning == Conditioning.CONCAT_MLP:
            embedded = linear(ACTION_IN, actions)
            mlp_in = params[f"{TIME_MLP_IN}.weight"].astype(np.float64)[:, :width]
            # time_bias already holds the time term and the biases of both folded linears.
            hidden = embedded @ mlp_in.T - params[f"{ACTION_IN}.bias"] @ mlp_in.T + inputs[TIME_BIAS][0, 0]
            x = linear(TIME_MLP_OUT, hidden / (1 + np.exp(-hidden)))
        else:
            x = linear(ACTION_IN, actions)
    else:
        x = inputs["hidden"][0, 0].astype(np.float64)
    horizon = x.shape[0]
    for offset, index in enumerate(range(first, end)):
        base = EXPERT_LAYER.format(index)
        layer = head.expert_layers[index]
        h, gate = norm(x, f"{base}.input_layernorm", 2 * offset)
        if layer["attention"] == ExpertAttention.JOINT:
            real, imag = inputs["freq_real"][0, 0], inputs["freq_imag"][0, 0]
            kv = layer["kv_layer"]
            q = rope(linear(f"{base}.self_attn.q_proj", h).reshape(horizon, heads, head_dim), real, imag)
            k = rope(linear(f"{base}.self_attn.k_proj", h).reshape(horizon, kv_heads, head_dim), real, imag)
            v = linear(f"{base}.self_attn.v_proj", h).reshape(horizon, kv_heads, head_dim)
            keys = np.concatenate([inputs[f"cached_keys_l{kv}"][0].transpose(1, 0, 2), k], axis=0)
            values = np.concatenate([inputs[f"cached_values_l{kv}"][0].transpose(1, 0, 2), v], axis=0)
            mask = inputs["attn_mask"][0, 0]
        else:
            real, imag = inputs["freq_cross_real"][0, 0], inputs["freq_cross_imag"][0, 0]
            q = rope(linear(f"{base}.self_attn.q_proj", h).reshape(horizon, heads, head_dim), real, imag)
            keys = inputs[f"cross_keys_l{index}"][0].transpose(1, 0, 2)
            values = inputs[f"cross_values_l{index}"][0].transpose(1, 0, 2)
            mask = inputs["attn_mask_cross"][0, 0]
        x = x + linear(f"{base}.self_attn.o_proj", attend(q, keys, values, mask)) * gate
        h, gate = norm(x, f"{base}.post_attention_layernorm", 2 * offset + 1)
        mlp = linear(f"{base}.mlp.down_proj",
                     activation(linear(f"{base}.mlp.gate_proj", h)) * linear(f"{base}.mlp.up_proj", h))
        x = x + mlp * gate
    if end != head.num_layers:
        return x
    h, _ = norm(x, EXPERT_NORM, 2 * (end - first))
    return linear(ACTION_OUT, h)
