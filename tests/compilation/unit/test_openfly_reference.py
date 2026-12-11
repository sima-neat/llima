"""The OpenFly FP32 NumPy reference against Transformers' Qwen3.5 on tiny random weights."""

import numpy as np
import pytest

from sima_lmm.model.action.openfly_reference import (
    EXPERT, LANGUAGE, PRIOR, VISION, OpenFlyReference, ReferenceRules, gated_delta_rule,
)
from tests.compilation.helpers.tiny_openfly import text_config

torch = pytest.importorskip("torch")
qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers import Qwen3_5TextConfig, Qwen3_5VisionConfig  # noqa: E402

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

RULES = ReferenceRules(prior_reads="pre_norm", suffix_attention="bidirectional")
# Measured FP32 differences against Transformers are far below these; a larger one is a defect.
TOLERANCE = 1e-4


def _text(layers=4, hidden=64, heads=2, kv=1):
    cfg = text_config(hidden, layers, 128, heads, kv, 32, 2, 16, 64)
    cfg["linear_num_value_heads"] = 4  # value heads a multiple of key heads, as in the release (16/16) or more
    return cfg


def _hf_text(cfg):
    config = Qwen3_5TextConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = qwen.Qwen3_5TextModel(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "norm" in name.split(".")[-2]:
                p.normal_(0, 0.1)
            elif name.endswith("A_log"):
                p.uniform_(0, 2)
            else:
                p.normal_(0, 0.08)
    return model


def _loader(model, prefix):
    tensors = {f"{prefix}.{name}": p.detach().float().numpy() for name, p in model.state_dict().items()}
    return tensors.__getitem__


def _close(got, want, tolerance=TOLERANCE):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    scale = max(np.abs(want).max(), 1e-6)
    error = np.abs(got - want).max() / scale
    assert error <= tolerance, f"relative max error {error:.3g} > {tolerance}"
    return error


def test_recurrent_delta_rule_equals_the_chunked_form():
    rng = np.random.default_rng(0)
    t, h, dk, dv = 37, 3, 8, 6
    q, k = rng.standard_normal((t, h, dk)).astype(np.float32), rng.standard_normal((t, h, dk)).astype(np.float32)
    v = rng.standard_normal((t, h, dv)).astype(np.float32)
    g = -rng.uniform(0, 1, (t, h)).astype(np.float32)
    beta = rng.uniform(0, 1, (t, h)).astype(np.float32)
    ours, state = gated_delta_rule(q, k, v, g, beta)
    theirs, final = qwen.torch_chunk_gated_delta_rule(
        *(torch.from_numpy(x)[None] for x in (q, k, v, g, beta)), chunk_size=16, output_final_state=True,
        use_qk_l2norm_in_kernel=True)
    _close(ours, theirs[0].numpy(), 1e-5)
    _close(state, final[0].numpy(), 1e-5)


def _prefix_case(model, cfg, valid):
    rng = np.random.default_rng(1)
    rows = valid.size
    hidden = rng.standard_normal((rows, cfg["hidden_size"])).astype(np.float32)
    positions = np.cumsum(valid) - 1
    positions = np.where(valid, positions, 1)
    positions3 = np.stack([positions, positions + 2 * (np.arange(rows) % 3 == 0), positions]).astype(np.int64)
    reference = OpenFlyReference(cfg, {}, cfg, {}, _loader(model, LANGUAGE), RULES)
    ours = reference.prefix(hidden, valid, positions3)
    with torch.no_grad():
        out = model(inputs_embeds=torch.from_numpy(hidden)[None], position_ids=torch.from_numpy(positions3)[:, None],
                    attention_mask=torch.from_numpy(valid.astype(np.int64))[None], use_cache=True)
    return reference, ours, out


def test_prefix_equals_transformers_qwen35():
    cfg = _text()
    model = _hf_text(cfg)
    valid = np.ones(21, bool)
    reference, ours, out = _prefix_case(model, cfg, valid)
    _close(reference.final_norm(ours["last_hidden"]), out.last_hidden_state[0].numpy())
    cache = out.past_key_values
    for i, kind in enumerate(cfg["layer_types"]):
        if kind == "full_attention":
            _close(ours[f"cache_key_l{i}"], cache.layers[i].keys[0].numpy())
            _close(ours[f"cache_val_l{i}"], cache.layers[i].values[0].numpy())


def test_masked_rows_mirror_transformers():
    # A masked run in the middle and a masked leading run: valid rows equal Transformers' with the mask.
    cfg = _text()
    model = _hf_text(cfg)
    valid = np.ones(24, bool)
    valid[:5] = False
    valid[11:14] = False
    reference, ours, out = _prefix_case(model, cfg, valid)
    _close(reference.final_norm(ours["last_hidden"])[valid], out.last_hidden_state[0].numpy()[valid])


def test_masked_leading_run_equals_the_shorter_sequence():
    cfg = _text()
    model = _hf_text(cfg)
    reference = OpenFlyReference(cfg, {}, cfg, {}, _loader(model, LANGUAGE), RULES)
    rng = np.random.default_rng(2)
    hidden = rng.standard_normal((16, cfg["hidden_size"])).astype(np.float32)
    valid = np.r_[np.zeros(4, bool), np.ones(12, bool)]
    positions = np.where(valid, np.cumsum(valid) - 1, 1)
    full = reference.prefix(hidden, valid, np.repeat(positions[None], 3, 0))
    short = reference.prefix(hidden[4:], valid[4:], np.repeat(positions[None, 4:], 3, 0))
    # A masked leading run zeroes the linear layers' inputs but the decay still acts on a zero
    # state, so the valid rows match the shorter sequence exactly up to rounding.
    _close(full["last_hidden"][4:], short["last_hidden"], 1e-5)


def test_vision_equals_transformers_qwen35():
    cfg = {"depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64, "hidden_act": "gelu_pytorch_tanh",
           "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 16,
           "out_hidden_size": 64, "in_channels": 3}
    config = Qwen3_5VisionConfig(**cfg)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = qwen.Qwen3_5VisionModel(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.1)
    grid = (1, 8, 6)
    rng = np.random.default_rng(3)
    pixels = rng.standard_normal((48, 3 * 2 * 16 * 16)).astype(np.float32)
    reference = OpenFlyReference({}, cfg, {}, {}, _loader(model, VISION), RULES)
    with torch.no_grad():
        theirs = model(torch.from_numpy(pixels), grid_thw=torch.tensor([grid])).pooler_output.numpy()
    _close(reference.vision(pixels, grid), theirs)


def test_mrope_positions_equal_transformers_rope_index():
    image = 7
    ids = np.array([1, 2, 3] + [image] * 16 + [4, 5, 6])
    reference = OpenFlyReference({}, {"spatial_merge_size": 2}, {}, {}, None, RULES)
    ours = reference.mrope_positions(ids, image)
    assert ours[:, :3].tolist() == [[0, 1, 2]] * 3
    assert ours[:, 3].tolist() == [3, 3, 3] and ours[:, 18].tolist() == [3, 6, 6]
    assert ours[:, 19:].tolist() == [[7, 8, 9]] * 3


def _prior_case(arm="token"):
    rng = np.random.default_rng(4)
    d, k = 64, 4
    names = {"norm": (d,), "state_encoder.0": (64, 4), "history_encoder.0": (128, 60), "history_encoder.2": (128, 128),
             "trunk.0": (512, d + 128 + 64), "trunk.2": (256, 512), "classifier": (k, 256), "regressor": (8, 256)}
    tensors = {}
    for name, shape in names.items():
        tensors[f"{PRIOR}.prediction_head.{name}.weight"] = rng.standard_normal(shape).astype(np.float32) * 0.1
        tensors[f"{PRIOR}.prediction_head.{name}.bias"] = rng.standard_normal(shape[0]).astype(np.float32) * 0.1
    prior = {"head_settings": {"arm": arm, "history_steps": 12, "action_dim": 4, "hidden_size": d}}
    return tensors, prior, rng.standard_normal(d).astype(np.float32), rng.standard_normal(4).astype(np.float32)


@pytest.mark.parametrize("arm", ["token", "fusion"])
def test_prior_network_equals_the_published_head(arm):
    tensors, prior, hidden, state = _prior_case(arm)
    reference = OpenFlyReference({}, {}, {}, prior, tensors.__getitem__, RULES)
    logits, coefficients = reference.prior(hidden, state)

    # msp.MotionPredictionHead.forward with the zero, fully masked history of TemplateMotionPrior.
    def t(name):
        return torch.from_numpy(tensors[f"{PRIOR}.prediction_head.{name}"])

    silu, f = torch.nn.functional.silu, torch.nn.functional
    h = torch.from_numpy(hidden)
    history = torch.zeros(60)
    encoded = silu(f.linear(silu(f.linear(history, t("history_encoder.0.weight"), t("history_encoder.0.bias"))),
                            t("history_encoder.2.weight"), t("history_encoder.2.bias")))
    token = f.layer_norm(h, (64,), t("norm.weight"), t("norm.bias"))
    if arm == "token":
        encoded = torch.zeros_like(encoded)
    s = silu(f.linear(torch.from_numpy(state), t("state_encoder.0.weight"), t("state_encoder.0.bias")))
    z = silu(f.linear(torch.cat([token, encoded, s]), t("trunk.0.weight"), t("trunk.0.bias")))
    z = silu(f.linear(z, t("trunk.2.weight"), t("trunk.2.bias")))
    _close(logits, f.linear(z, t("classifier.weight"), t("classifier.bias")).numpy(), 1e-5)
    _close(coefficients, f.linear(z, t("regressor.weight"), t("regressor.bias")).reshape(4, 2).numpy(), 1e-5)


def test_prior_coefficients_are_the_regressor_before_the_head_softplus():
    """The published head returns [softplus(a), b] per template; the reference returns the raw
    regressor (a, b) and the flow source (conditioning.flow_start) applies the softplus."""
    from sima_lmm.model.action.conditioning import softplus

    tensors, prior, hidden, state = _prior_case("fusion")
    raw = OpenFlyReference({}, {}, {}, prior, tensors.__getitem__, RULES).prior(hidden, state)[1]
    published = torch.from_numpy(raw).reshape(-1, 4, 2)
    published = torch.stack((torch.nn.functional.softplus(published[..., 0]), published[..., 1]), -1)[0]
    _close(np.stack([softplus(raw[:, 0]), raw[:, 1]], -1), published.numpy(), 1e-6)


def test_mrope_positions_of_a_wide_image():
    """A camera wider than high gives a grid that is not square (6 x 9 merged rows and columns on
    a 1440 x 1080 frame); text after the image continues from the image's start plus its longer
    side."""
    image = 7
    ids = np.array([1, 2] + [image] * 6 + [4])
    reference = OpenFlyReference({}, {"spatial_merge_size": 2}, {}, {}, None, RULES)
    ours = reference.mrope_positions(ids, image, (2, 3))
    assert ours[:, 2].tolist() == [2, 2, 2] and ours[:, 7].tolist() == [2, 3, 4]
    assert ours[:, 8].tolist() == [5, 5, 5]
    with pytest.raises(ValueError, match="2 x 2"):
        reference.mrope_positions(ids, image, (2, 2))


def test_expert_linear_layer_runs_the_suffix_alone_from_a_zero_state():
    # A suffix-only expert layer is a Transformers Gated DeltaNet over the suffix rows alone.
    cfg = _text(hidden=32)
    model = _hf_text(cfg)
    layer = model.layers[0]
    rng = np.random.default_rng(5)
    rows = rng.standard_normal((13, 32)).astype(np.float32)
    reference = OpenFlyReference(cfg, {}, cfg, {}, _loader(model, LANGUAGE), RULES)
    ours = reference._linear_attention(f"{LANGUAGE}.layers.0", cfg, rows, None)
    with torch.no_grad():
        theirs = layer.linear_attn(torch.from_numpy(rows)[None])[0].numpy()
    _close(ours, theirs)


def test_expert_joint_layer_equals_attention_over_prefix_and_suffix():
    # A joint layer equals the Transformers attention layer run over [prefix ; suffix] with the
    # prefix rows' K/V taken from the cache: build both sides from one layer's weights.
    cfg = _text(hidden=32)
    model = _hf_text(cfg)
    attention = model.layers[3].self_attn
    rng = np.random.default_rng(6)
    prefix_rows, suffix_rows = 9, 13
    x = rng.standard_normal((prefix_rows + suffix_rows, 32)).astype(np.float32)
    positions = np.repeat(np.arange(prefix_rows + suffix_rows)[None], 3, 0)
    reference = OpenFlyReference(cfg, {}, cfg, {}, _loader(model, LANGUAGE), RULES)
    p = f"{LANGUAGE}.layers.3"
    cos, sin = reference._mrope(cfg, positions)
    q, gate, k, v = reference._qkv(p, cfg, x, cos, sin)
    visible = np.zeros((suffix_rows, prefix_rows + suffix_rows), bool)
    visible[:, :] = True  # bidirectional suffix, every prefix row valid
    ours = reference._attend(p, cfg, q[:, prefix_rows:], gate[prefix_rows:], k, v, visible)
    rope = qwen.Qwen3_5TextRotaryEmbedding(model.config)
    with torch.no_grad():
        embeddings = rope(torch.from_numpy(x)[None], torch.from_numpy(positions)[:, None])
        theirs, _ = attention(torch.from_numpy(x)[None], embeddings, attention_mask=None)
    _close(ours, theirs[0, prefix_rows:].numpy())


def test_rules_are_explicit():
    with pytest.raises(ValueError, match="prior_reads"):
        ReferenceRules(prior_reads="guess", suffix_attention="causal")
    with pytest.raises(ValueError, match="suffix_attention"):
        ReferenceRules(prior_reads="pre_norm", suffix_attention="prefix_lm")
    assert EXPERT == "action_expert"
