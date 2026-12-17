"""Mixed-layer (Gated DeltaNet + attention) language models in action models: the prefix
layer's masked rows, and expert graphs whose suffix layers see only the suffix, both against
the Transformers Qwen3.5 implementation on random weights."""

import numpy as np
import pytest

from sima_lmm.model.model_graph import ModelGraph

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tests.compilation.helpers import tiny_qwen35 as tiny  # noqa: E402

TOKENS = 32


def _run_linear_layer(monkeypatch, cfg, params, layer: int, x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The compiled prefix's group_linear graph of ``layer``, run in FP32 from a zero state."""
    from sima_lmm.model.language_linear_model import LanguageLinearModel

    graphs = []
    monkeypatch.setattr(ModelGraph, "save", lambda self, outputs=None, **_: (self.finish(outputs), graphs.append(self)))
    model = LanguageLinearModel(cfg, "tiny_linear", hf_model=tiny.local_model(params), num_tokens=TOKENS,
                                layer_idx=layer)
    model.generate_graph({}, quantizable=True)
    # A prefix-only backbone's graph has no state ports.
    feeds = {"input": x[None, None].astype(np.float32),
             "linear_valid_mask": valid.astype(np.float32).reshape(1, 1, -1, 1)}
    return graphs[0].run(**feeds)[0][0, 0]


def _reference_layer(layer, x: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    """Transformers' Qwen3.5 decoder layer (Gated DeltaNet) over x, no cache (zero state)."""
    hidden = torch.from_numpy(x[None].astype(np.float32))
    mask = None if valid is None else torch.from_numpy(valid[None].astype(np.int64))
    with torch.no_grad():
        residual = hidden
        h = layer.linear_attn(hidden_states=layer.input_layernorm(hidden), cache_params=None, attention_mask=mask)
        hidden = residual + h
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden[0].numpy()


@pytest.fixture
def linear_layer():
    config = tiny.text_config()
    layer = tiny.randomized(modeling.Qwen3_5DecoderLayer(config, layer_idx=0), seed=1)
    params = tiny.numpy_params(layer, "model.language_model.layers.0.")
    return layer, params, tiny.backbone_config(TOKENS)


def test_prefix_linear_layer_masks_rows_inside_the_sequence_as_transformers(monkeypatch, linear_layer):
    layer, params, cfg = linear_layer
    rng = np.random.default_rng(0)
    x = rng.standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.ones(TOKENS, bool)
    valid[5:10] = False   # an absent block inside the prefix
    valid[26:] = False    # trailing padding
    got = _run_linear_layer(monkeypatch, cfg, params, 0, x, valid)
    want = _reference_layer(layer, x, valid)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_prefix_linear_layer_masked_leading_rows_equal_the_shorter_sequence(monkeypatch, linear_layer):
    layer, params, cfg = linear_layer
    rng = np.random.default_rng(1)
    lead = 8
    x = rng.standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.ones(TOKENS, bool)
    valid[:lead] = False
    got = _run_linear_layer(monkeypatch, cfg, params, 0, x, valid)
    want = _reference_layer(layer, x[lead:], None)
    np.testing.assert_allclose(got[lead:], want, rtol=1e-4, atol=1e-4)



def test_the_vlm_mask_semantics_differ_from_the_reference_inside_the_sequence(monkeypatch, linear_layer):
    """The language-model route keeps masked rows out of the recurrent state (right padding
    only); a prefix with masked rows inside it needs the reference's semantics instead."""
    from sima_lmm.model.action.vla_config import PrefixVlmConfig

    layer, params, cfg = linear_layer
    monkeypatch.setattr(PrefixVlmConfig, "linear_valid_mask_on_input", property(lambda self: False))
    x = np.random.default_rng(0).standard_normal((TOKENS, tiny.WIDTH)).astype(np.float32)
    valid = np.ones(TOKENS, bool)
    valid[5:10] = False
    got = _run_linear_layer(monkeypatch, cfg, params, 0, x, valid)
    want = _reference_layer(layer, x, valid)
    np.testing.assert_allclose(got[:5], want[:5], rtol=1e-4, atol=1e-4)
    assert np.abs(got[10:] - want[10:]).max() > 1e-2


# ------------------------------------------------------------------ mixed-layer expert

HORIZON, LANES, STATE_LANES = 12, 4, 3
TIME = {"dim": tiny.WIDTH, "min_period": 4e-3, "max_period": 4.0}
EXPERT_ATTENTION = ["suffix", "suffix", "suffix", "joint"]


def _mixed_vla(layers_per_graph: int, state_lanes: int = STATE_LANES):
    from sima_lmm.model.action.conditioning import EulerSchedule
    from sima_lmm.model.action.prefix_layout import PrefixSegment, SegmentKind
    from sima_lmm.model.action.vla_config import ExpertHeadConfig, PrefixConfig, VlaConfig

    head = ExpertHeadConfig(
        type="expert", num_layers=len(EXPERT_ATTENTION), layers_per_graph=layers_per_graph, horizon=HORIZON,
        action_dim=LANES, action_lanes=LANES, conditioning="concat_mlp", suffix_attention="bidirectional",
        time_embedding=TIME, suffix_state_lanes=state_lanes,
        expert_layers=[{"attention": a, **({"kv_layer": i} if a == "joint" else {})}
                       for i, a in enumerate(EXPERT_ATTENTION)],
    )
    context = TOKENS + 16
    segments = [PrefixSegment(SegmentKind.LANGUAGE, 30, key="text")]
    return VlaConfig(
        family="tiny", backbone=tiny.backbone_config(TOKENS, context), expert=tiny.expert_config(context),
        prefix=PrefixConfig(len(EXPERT_ATTENTION), TOKENS, segments, ["kv", "hidden"]), head=head,
        integrator=EulerSchedule(1, t_start=1.0, dt=-1.0),
    )


def _expert_modules(seed: int = 3):
    config = tiny.text_config()
    layers = [tiny.randomized(modeling.Qwen3_5DecoderLayer(config, layer_idx=i), seed=seed + i)
              for i in range(len(EXPERT_ATTENTION))]
    rng = np.random.default_rng(seed)
    params = {}
    for i, layer in enumerate(layers):
        params.update(tiny.numpy_params(layer, f"action_expert.layers.{i}."))
    for name, shape in {"action_in_proj": (tiny.WIDTH, LANES), "action_time_mlp_in": (tiny.WIDTH, 2 * tiny.WIDTH),
                        "action_time_mlp_out": (tiny.WIDTH, tiny.WIDTH), "state_proj": (tiny.WIDTH, STATE_LANES),
                        "action_out_proj": (LANES, tiny.WIDTH)}.items():
        params[f"{name}.weight"] = (0.2 * rng.standard_normal(shape)).astype(np.float32)
        params[f"{name}.bias"] = (0.1 * rng.standard_normal(shape[0])).astype(np.float32)
    params["action_expert.norm.weight"] = (0.1 * rng.standard_normal(tiny.WIDTH)).astype(np.float32)
    return config, layers, params


def _expert_reference(config, layers, params, inputs, pad, next_position) -> np.ndarray:
    """The expert step as the reference runs it: Transformers' Qwen3.5 layers over
    [state_proj(state) ; embedded actions], linear layers from a zero state on the suffix
    alone, attention layers over [prefix K/V ; suffix] with a full suffix mask."""
    from transformers.cache_utils import DynamicCache
    from sima_lmm.model.action.expert_model import concat_mlp_action_weight
    from sima_lmm.model.action.prefix_layout import additive_mask, expert_mask

    def linear(name, x):
        return x @ params[f"{name}.weight"].T + params[f"{name}.bias"]

    vla = inputs["vla"]
    folded = concat_mlp_action_weight(lambda name: params[name], vla)
    hidden = inputs["actions"][0, 0] @ folded.T + inputs["time_bias"][0, 0]
    hidden = linear("action_time_mlp_out", hidden / (1 + np.exp(-hidden)))
    hidden = np.concatenate([linear("state_proj", inputs["state"][0, 0]), hidden])
    rows = hidden.shape[0]
    x = torch.from_numpy(hidden[None].astype(np.float32))
    positions = torch.arange(next_position, next_position + rows)[None].expand(3, 1, -1)
    rotary = modeling.Qwen3_5TextRotaryEmbedding(config)
    mask = torch.from_numpy(additive_mask(expert_mask(pad, rows, "joint", "bidirectional"))[None, None])
    with torch.no_grad():
        for index, layer in enumerate(layers):
            h = layer.input_layernorm(x)
            if EXPERT_ATTENTION[index] == "suffix":
                h = layer.linear_attn(hidden_states=h, cache_params=None, attention_mask=None)
            else:
                attention = modeling.Qwen3_5Attention(config, layer_idx=0)
                attention.load_state_dict(layer.self_attn.state_dict())
                cache = DynamicCache()
                cache.update(torch.from_numpy(inputs[f"cached_keys_l{index}"]),
                             torch.from_numpy(inputs[f"cached_values_l{index}"]), 0)
                h = attention(h, position_embeddings=rotary(h, positions), attention_mask=mask,
                              past_key_values=cache)[0]
            x = x + h
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = (x[:, 1:] if vla.head.suffix_state_lanes else x)[0].numpy()
    # The final norm is a Qwen3.5 RMSNorm (weight offset by one).
    x = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + config.rms_norm_eps)
    return linear("action_out_proj", x * (1 + params["action_expert.norm.weight"]))


def _expert_inputs(vla, pad, next_position, rng):
    from sima_lmm.model.action.conditioning import concat_mlp_fold, euler_times
    from sima_lmm.model.action.prefix_layout import additive_mask, expert_mask
    from sima_lmm.utils import calc_freq_real_imag

    rope = vla.expert.lm_cfg.rope_cfg
    real, imag = calc_freq_real_imag(vla.prefix_context + 64, "default", rope.rope_theta,
                                     rope.get_rope_dimension_count("full_attention"),
                                     vla.expert.lm_cfg.attn_cfg.head_dim, {}, 0)
    rows = vla.head.suffix_tokens
    kv = (1, tiny.KV_HEADS, vla.prefix.tokens, tiny.HEAD_DIM)
    return {
        "vla": vla,
        "actions": rng.standard_normal((1, 1, HORIZON, LANES)).astype(np.float32),
        "state": rng.standard_normal((1, 1, 1, STATE_LANES)).astype(np.float32),
        "freq_real": real[:, :, next_position:next_position + rows],
        "freq_imag": imag[:, :, next_position:next_position + rows],
        "attn_mask": additive_mask(expert_mask(pad, rows, "joint", "bidirectional"))[None, None],
        "cached_keys_l3": rng.standard_normal(kv).astype(np.float32),
        "cached_values_l3": rng.standard_normal(kv).astype(np.float32),
    }


def _expert_step(layers_per_graph: int, fused: bool):
    """(the expert graphs' output, the reference's) on one set of inputs; ``fused``: the expert
    configuration's fused_graph_forms."""
    from sima_lmm.model.action.conditioning import concat_mlp_fold
    from sima_lmm.model.action.expert_model import ActionExpertModel, TIME_BIAS

    rng = np.random.default_rng(7)
    vla = _mixed_vla(layers_per_graph)
    vla.expert.fused_graph_forms = fused
    config, layers, params = _expert_modules()
    hf = tiny.local_model(params)
    pad = np.zeros(TOKENS, bool)
    pad[:9], pad[14:27] = True, True   # an absent block inside the prefix, trailing padding
    next_position = 25
    inputs = _expert_inputs(vla, pad, next_position, rng)
    times = vla.integrator.times()
    _, time_bias = concat_mlp_fold(params["action_in_proj.weight"], params["action_in_proj.bias"],
                                   params["action_time_mlp_in.weight"], params["action_time_mlp_in.bias"],
                                   times, TIME["min_period"], TIME["max_period"])
    inputs[TIME_BIAS] = time_bias[0][None, None, None]
    hidden = None
    for first, end in vla.head.graph_layers():
        part = ActionExpertModel(vla.expert, f"tiny_l{first}", hf_model=hf, vla=vla, first=first, end=end)
        feeds = {name: hidden if name == "hidden" else inputs[name] for name in part.input_specs()}
        hidden = part.build_graph(quantizable=True).run(**feeds)[0]
        assert hidden.shape == part.output_shapes()[0]
    return hidden[0, 0], _expert_reference(config, layers, params, inputs, pad, next_position)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("layers_per_graph", [4, 2, 1])
def test_mixed_expert_graphs_match_transformers(layers_per_graph, fused):
    got, want = _expert_step(layers_per_graph, fused)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-4)


def test_fused_expert_graph_equals_the_unfused_graph():
    """The suffix layers as one chunk of the chunked delta rule and the attention layers' q|gate
    rows permuted: the same function, the products' constants regrouped (FP32 rounding)."""
    fused, _ = _expert_step(4, True)
    base, _ = _expert_step(4, False)
    np.testing.assert_allclose(fused, base, rtol=1e-5, atol=1e-5)
    assert np.abs(fused - base).max() <= 1e-5 * np.abs(base).max()


def test_mixed_expert_ports_and_layer_kinds():
    from sima_lmm.model.action.expert_model import ActionExpertModel
    from sima_lmm.model.action.vla_config import Bind

    vla = _mixed_vla(4)
    part = ActionExpertModel(vla.expert, "tiny_l0", vla=vla, first=0, end=4)
    inputs = part.inputs()
    rows = HORIZON + 1
    assert inputs["actions"] == ((1, 1, HORIZON, LANES), Bind.ACTIONS)
    assert inputs["state"] == ((1, 1, 1, STATE_LANES), Bind.STATE)
    assert inputs["attn_mask"][0] == (1, 1, rows, TOKENS + rows)
    assert inputs["freq_real"][0][2] == rows and part.begins()["freq_real"] == Bind.BEGIN_PREFIX_NEXT_POSITION
    assert [name for name in inputs if name.startswith("cached_")] == ["cached_keys_l3", "cached_values_l3"]
    assert part.output_shapes() == [(1, 1, HORIZON, LANES)] and part.suffix_layers() == [0, 1, 2]
    assert part.gated_delta_tokens == 16
    assert "action_expert.layers.0.linear_attn.in_proj_qkv" in part.linears() and "state_proj" in part.linears()
    assert vla.head.prefix_kv_layers() == [3] and vla.head.suffix_rows == rows
    assert vla.head.to_json()["suffix_state_lanes"] == STATE_LANES
    assert "suffix_state_lanes" not in _mixed_vla(4, state_lanes=0).head.to_json()


def test_mixed_prefix_layer_ids_alignment_and_kv_layers():
    from sima_lmm.config.layer_id import LayerID
    from sima_lmm.model.action.vla_config import prefix_alignment

    vla = _mixed_vla(4)
    ids = [layer for layer in vla.get_layer_ids() if layer.part.startswith("group_")]
    assert ids == [LayerID("group_pre", 3), LayerID("group_post", 3)] + [LayerID("group_linear", i) for i in range(3)] \
        + [ids[-1]] and ids[-1].part == "group_cache"
    assert prefix_alignment(tiny.LAYER_TYPES, 4) == 32 and prefix_alignment(["full_attention"] * 4, 4) == 8
    with pytest.raises(ValueError, match="no attention K/V"):
        from sima_lmm.model.action.vla_config import ExpertHeadConfig

        bad = _mixed_vla(4)
        bad.head.expert_layers[3]["kv_layer"] = 2
        type(bad)(family="tiny", backbone=bad.backbone, expert=bad.expert, prefix=bad.prefix, head=bad.head,
                  integrator=bad.integrator)


def test_prefix_only_last_layer_carries_no_lm_head():
    cfg = tiny.backbone_config(TOKENS)
    assert not cfg.lm_head_in_last_layer and cfg.linear_valid_mask_on_input
