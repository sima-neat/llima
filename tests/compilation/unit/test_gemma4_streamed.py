"""Gemma 4 MoE streamed-expert contracts: config, layer IDs, expert slicing and router folding."""

from pathlib import Path

import numpy as np
import pytest
import torch

from sima_lmm.config.vlm_config import MixtureOfExpertsConfig, ModelFormat, VlmConfig
from sima_lmm.hf.fused_expert_params import (
    fused_expert_source, load_fused_expert_param, per_expert_scale_name,
)

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def _text_config(**overrides):
    from transformers import Gemma4TextConfig

    values = dict(
        hidden_size=64, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=6,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=64,
        num_global_key_value_heads=1, vocab_size=128, enable_moe_block=True, num_experts=8,
        top_k_experts=2, hidden_size_per_layer_input=0, sliding_window=16,
    )
    values.update(overrides)
    return Gemma4TextConfig(**values)


def test_gemma4_moe_config():
    moe = MixtureOfExpertsConfig()
    moe.set_config(_text_config().to_dict())
    assert (moe.num_experts, moe.num_experts_per_tok, moe.moe_intermediate_size) == (8, 2, 16)
    assert moe.streamed_experts and moe.expert_output_norm
    assert moe.norm_topk_prob

    dense = MixtureOfExpertsConfig()
    dense.set_config(_text_config(enable_moe_block=False).to_dict())
    assert not (dense.streamed_experts or dense.expert_output_norm)


def test_gemma4_streamed_layer_ids():
    from transformers import Gemma4Config
    text = _text_config()
    from transformers import Gemma4VisionConfig

    cfg = Gemma4Config(
        text_config=text.to_dict(), vision_config=Gemma4VisionConfig().to_dict()
    ).to_dict()
    cfg.update(architectures=["Gemma4ForConditionalGeneration"], dtype="bfloat16")
    vlm = VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path("tiny"), cfg, image_resolution=[384, 384]
    )
    vlm.config_pipeline(None, None, 1024, 128, 128)
    layers = [layer_id for layer_id in vlm.get_layer_ids()]
    parts = [layer_id.part for layer_id in layers]
    n = text.num_hidden_layers
    assert parts.count("single_router") == n and parts.count("single_moe_combine") == n
    # The last layer runs single-token only, as for the router.
    assert parts.count("group_router") == n - 1 and parts.count("group_moe_combine") == n - 1
    assert "single_post" not in parts and "single_expert" not in parts
    for part in ("group_expert_template", "single_expert_template", "single_final_head"):
        assert parts.count(part) == 1


def test_gemma4_expert_names_and_scale():
    gemma = "model.language_model.layers.3.mlp.experts.5.down_proj.weight"
    stored = {"model.language_model.layers.3.experts.down_proj"}
    assert fused_expert_source(gemma, stored.__contains__) == (
        "model.language_model.layers.3.experts.down_proj", 5, "down_proj"
    )
    assert fused_expert_source(gemma, lambda _: False) is None
    assert per_expert_scale_name("model.language_model.layers.3.experts.down_proj") == (
        "model.language_model.layers.3.router.per_expert_scale"
    )
    # Qwen3.5's fused tensors live under .mlp.experts and have no per-expert scale.
    assert per_expert_scale_name("model.layers.3.mlp.experts.down_proj") is None


def test_gemma4_router_and_experts_match_hf():
    """Top-k softmax + experts with per_expert_scale folded into down_proj equals HF."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts, Gemma4TextRouter

    cfg = _text_config()
    rng = np.random.default_rng(0)
    router, experts = Gemma4TextRouter(cfg), Gemma4TextExperts(cfg)
    with torch.no_grad():
        for p in (*router.parameters(), *experts.parameters()):
            p.copy_(torch.from_numpy(rng.standard_normal(p.shape).astype(np.float32)))
    tokens = 5
    h = rng.standard_normal((tokens, cfg.hidden_size)).astype(np.float32)
    x = rng.standard_normal((tokens, cfg.hidden_size)).astype(np.float32)  # expert input
    with torch.no_grad():
        _, weights, index = router(torch.from_numpy(h))
        want = experts(torch.from_numpy(x), index, weights).numpy()

    layer = "model.language_model.layers.0"
    tensors = {
        f"{layer}.experts.gate_up_proj": experts.gate_up_proj.detach().numpy(),
        f"{layer}.experts.down_proj": experts.down_proj.detach().numpy(),
        f"{layer}.router.per_expert_scale": router.per_expert_scale.detach().numpy(),
    }

    def load(proj, e):
        return load_fused_expert_param(
            f"{layer}.mlp.experts.{e}.{proj}.weight", lambda n, i: tensors[n][i],
            tensors.__contains__, tensors.__getitem__,
        )

    # The router graph: RMSNorm(h) * scale / sqrt(hidden) -> proj -> top-k -> softmax of top-k.
    eps = cfg.rms_norm_eps
    norm = h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + eps)
    scale = router.scale.detach().numpy() * cfg.hidden_size ** -0.5
    logits = (norm * scale) @ router.proj.weight.detach().numpy().T
    got = np.zeros_like(x)
    for t in range(tokens):
        top = np.argsort(-logits[t], kind="stable")[: cfg.top_k_experts]
        np.testing.assert_array_equal(np.sort(top), np.sort(index[t].numpy()))
        w = np.exp(logits[t, top] - logits[t, top].max())
        w /= w.sum()
        for weight, e in zip(w, top):
            gate, up = x[t] @ load("gate_proj", e).T, x[t] @ load("up_proj", e).T
            act = 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate ** 3)))
            got[t] += weight * ((act * up) @ load("down_proj", e).T)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
