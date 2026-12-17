"""DiT action head graphs and the GR00T family against a NumPy model of the LeRobot GR00T N1.7 head."""

import dataclasses
import json
import math
import types

import numpy as np
import pytest
from ml_dtypes import bfloat16, int4

from sima_lmm.config.layer_id import LayerID
from sima_lmm.model.action import dit_head, gr00t, gr00t_lerobot
from sima_lmm.model.action.action_model import check_policy_contract
from sima_lmm.model.action.family import ActionCompileOptions
from sima_lmm.model.action.heads import HEAD_TYPES
from sima_lmm.model.action.kv_producer import KvProducerModel
from sima_lmm.model.action.checkpoint import canonical_name, checkpoint_view
from sima_lmm.model.action.dit_head import (
    DitHeadConfig, DitBlocksModel, dit_parts, integrator_times, step_tables,
    timestep_bucket,
)


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

WIDTH, HEADS = 32, 2               # DiT blocks: 2 heads of 16
CONTEXT, CONTEXT_HEADS = 32, 2     # backbone feature width
OUTPUT, HIDDEN = 24, 24
STATE, ACTION, HORIZON = 8, 8, 5
EMBODIMENTS, EMBODIMENT = 12, 10           # category rows, compiled row
TAG = "new_embodiment"
VALID, PREFIX = 8, 9               # valid feature rows, padded rows
IMAGE_ROWS = slice(2, 6)           # image-token rows of the prefix

CONFIG = {
    "model_type": "Gr00tN1d7",
    "model_name": "nvidia/Cosmos-Reason2-2B",
    "select_layer": 16,
    "backbone_embedding_dim": CONTEXT,
    "hidden_size": HIDDEN,
    "input_embedding_dim": WIDTH,
    "max_state_dim": STATE,
    "max_action_dim": ACTION,
    "action_horizon": HORIZON,
    "num_inference_timesteps": 4,
    "num_timestep_buckets": 1000,
    "add_pos_embed": True,
    "use_vlln": True,
    "use_vl_self_attention": True,
    "use_alternate_vl_dit": True,
    "attend_text_every_n_blocks": 2,
    "diffusion_model_cfg": {
        "num_layers": 6, "num_attention_heads": HEADS, "attention_head_dim": WIDTH // HEADS,
        "norm_type": "ada_norm", "output_dim": OUTPUT, "interleave_self_attention": True,
        "positional_embeddings": None,
    },
    "vl_self_attention_cfg": {
        "num_layers": 2, "num_attention_heads": CONTEXT_HEADS,
        "attention_head_dim": CONTEXT // CONTEXT_HEADS, "positional_embeddings": None,
    },
}


N17_RENAMES = gr00t.WEIGHT_RENAMES + list(gr00t.VERSIONS["Gr00tN1d7"].backbone_renames)


def _weights(cfg: DitHeadConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    params = {}

    def linear(name, inputs, outputs, scale=1.0):
        weight = rng.normal(0, scale / math.sqrt(inputs), (outputs, inputs))
        params[f"{name}.weight"] = weight.astype(np.float32)
        params[f"{name}.bias"] = rng.normal(0, 0.05, outputs).astype(np.float32)

    def category(name, inputs, outputs):
        weight = rng.normal(0, 1 / math.sqrt(inputs), (EMBODIMENTS, inputs, outputs))
        params[f"{name}.W"] = weight.astype(np.float32)
        params[f"{name}.b"] = rng.normal(0, 0.05, (EMBODIMENTS, outputs)).astype(np.float32)

    def norm(name, width):
        params[f"{name}.weight"] = (1 + rng.normal(0, 0.1, width)).astype(np.float32)
        params[f"{name}.bias"] = rng.normal(0, 0.1, width).astype(np.float32)

    def block(name, width, source_width):
        linear(f"{name}.attn1.to_q", width, width)
        linear(f"{name}.attn1.to_k", source_width, width)
        linear(f"{name}.attn1.to_v", source_width, width)
        linear(f"{name}.attn1.to_out.0", width, width)
        linear(f"{name}.ff.net.0.proj", width, 4 * width)
        linear(f"{name}.ff.net.2", 4 * width, width)

    norm("dit.context_norm", CONTEXT)
    for i in range(cfg.context_layers):
        block(f"dit.context.{i}", CONTEXT, CONTEXT)
        norm(f"dit.context.{i}.norm1", CONTEXT)
        norm(f"dit.context.{i}.norm3", CONTEXT)
    for i, source in enumerate(cfg.block_sources):
        block(f"dit.blocks.{i}", WIDTH, CONTEXT if source else WIDTH)
        linear(f"dit.blocks.{i}.norm1.linear", WIDTH, 2 * WIDTH, scale=0.3)
    linear("dit.timestep.linear_1", 256, WIDTH)
    linear("dit.timestep.linear_2", WIDTH, WIDTH)
    linear("dit.out.proj_out_1", WIDTH, 2 * WIDTH, scale=0.3)
    linear("dit.out.proj_out_2", WIDTH, OUTPUT)
    category("dit.state_encoder.layer1", STATE, HIDDEN)
    category("dit.state_encoder.layer2", HIDDEN, WIDTH)
    category("dit.action_encoder.W1", ACTION, WIDTH)
    category("dit.action_encoder.W2", 2 * WIDTH, WIDTH)
    category("dit.action_encoder.W3", WIDTH, WIDTH)
    category("dit.action_decoder.layer1", OUTPUT, HIDDEN)
    category("dit.action_decoder.layer2", HIDDEN, ACTION)
    params["dit.position_embedding.weight"] = rng.normal(0, 0.1, (64, WIDTH)).astype(np.float32)
    return params


# --------------------------------------------------------------------------- NumPy reference
# Written from LeRobot's GR00T N1.7 action head (groot_n1_7.py, cross_attention_dit.py).

def _layer_norm(x, eps, weight=None, bias=None):
    x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
    return x * (1 if weight is None else weight) + (0 if bias is None else bias)


def _silu(x):
    return x / (1 + np.exp(-x))


def _gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


class Reference:
    def __init__(self, params, cfg):
        self.p = {k: v.astype(np.float64) for k, v in params.items()}
        self.cfg = cfg
        self.e = cfg.embodiment

    def linear(self, name, x):
        return x @ self.p[f"{name}.weight"].T + self.p[f"{name}.bias"]

    def category(self, name, x):
        return x @ self.p[f"{name}.W"][self.e] + self.p[f"{name}.b"][self.e]

    def attention(self, name, x, source, heads, allowed=None):
        q, k, v = (
            self.linear(f"{name}.attn1.to_{t}", y) for t, y in (("q", x), ("k", source), ("v", source))
        )
        split = lambda t: t.reshape(t.shape[0], heads, -1).transpose(1, 0, 2)
        q, k, v = split(q), split(k), split(v)
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[-1])
        if allowed is not None:
            scores = np.where(allowed[None, None, :], scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        out = (weights @ v).transpose(1, 0, 2).reshape(x.shape[0], -1)
        return self.linear(f"{name}.attn1.to_out.0", out)

    def feed_forward(self, name, x):
        return self.linear(f"{name}.ff.net.2", _gelu_tanh(self.linear(f"{name}.ff.net.0.proj", x)))

    def context(self, features):
        p = self.p
        x = _layer_norm(features, 1e-5, p["dit.context_norm.weight"], p["dit.context_norm.bias"])
        for i in range(self.cfg.context_layers):
            n = f"dit.context.{i}"
            h = _layer_norm(x, 1e-5, p[f"{n}.norm1.weight"], p[f"{n}.norm1.bias"])
            x = x + self.attention(n, h, h, CONTEXT_HEADS)
            h = _layer_norm(x, 1e-5, p[f"{n}.norm3.weight"], p[f"{n}.norm3.bias"])
            x = x + self.feed_forward(n, h)
        return x

    def temb(self, t):
        half = 128
        f = t * np.exp(-math.log(10000) * np.arange(half) / (half - 1))
        projection = np.concatenate([np.cos(f), np.sin(f)])
        hidden = _silu(self.linear("dit.timestep.linear_1", projection))
        return self.linear("dit.timestep.linear_2", hidden)

    def velocity(self, actions, state_features, context, image_mask, t):
        cfg, p = self.cfg, self.p
        tau = t * np.exp(-np.arange(WIDTH // 2) * (math.log(10000.0) / (WIDTH // 2)))
        tau = np.broadcast_to(np.concatenate([np.sin(tau), np.cos(tau)]), (HORIZON, WIDTH))
        a = self.category("dit.action_encoder.W1", actions)
        a = _silu(self.category("dit.action_encoder.W2", np.concatenate([a, tau], -1)))
        a = self.category("dit.action_encoder.W3", a)
        x = np.concatenate([state_features, a + p["dit.position_embedding.weight"][:HORIZON]])
        temb = self.temb(t)
        for i, source in enumerate(cfg.block_sources):
            n = f"dit.blocks.{i}"
            scale, shift = np.split(self.linear(f"{n}.norm1.linear", _silu(temb)), 2)
            h = _layer_norm(x, 1e-5) * (1 + scale) + shift
            if source is None:
                x = x + self.attention(n, h, h, HEADS)
            else:
                allowed = ~image_mask if source == "text" else image_mask
                x = x + self.attention(n, h, context, HEADS, allowed)
            x = x + self.feed_forward(n, _layer_norm(x, 1e-5))
        shift, scale = np.split(self.linear("dit.out.proj_out_1", _silu(temb)), 2)
        x = self.linear("dit.out.proj_out_2", _layer_norm(x, 1e-6) * (1 + scale) + shift)
        x = np.maximum(self.category("dit.action_decoder.layer1", x), 0)
        pred = self.category("dit.action_decoder.layer2", x)
        return pred[-HORIZON:]

    def actions(self, features, image_mask, state, noise):
        context = self.context(features)
        hidden = np.maximum(self.category("dit.state_encoder.layer1", state[None]), 0)
        state_features = self.category("dit.state_encoder.layer2", hidden)
        x, n = noise.astype(np.float64), self.cfg.num_steps
        for k in range(n):
            x = x + self.velocity(x, state_features, context, image_mask, int(k / n * 1000)) / n
        return x


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def head():
    cfg = gr00t.dit_config(CONFIG, TAG, EMBODIMENT, blocks_per_graph=4, kv_blocks_per_graph=2)
    return cfg, _weights(cfg)


def _parts(cfg, params):
    parts = dit_parts(cfg, "groot", PREFIX)
    for part in parts:
        part.get_hf_param, part.check_hf_param = params.__getitem__, params.__contains__
    return parts


def _inputs():
    rng = np.random.default_rng(3)
    features = rng.normal(0, 1, (VALID, CONTEXT))
    image = np.zeros(VALID, bool)
    image[IMAGE_ROWS] = True
    return features, image, rng.normal(0, 1, STATE), rng.normal(0, 1, (HORIZON, ACTION))


def _masks(image):
    """Additive masks over the padded prefix, as the engine writes them."""
    valid = np.arange(PREFIX) < VALID
    padded = np.zeros(PREFIX, bool)
    padded[:VALID] = image
    def additive(allowed):
        return np.where(allowed, 0.0, -10000.0).reshape(1, 1, 1, PREFIX).astype(np.float32)

    return {"valid": additive(valid), "image": additive(padded), "text": additive(valid & ~padded)}


# --------------------------------------------------------------------------- tests

def test_gr00t_config_describes_alternating_cross_attention(head):
    cfg, _ = head
    assert cfg.block_sources == ("text", None, "image", None, "text", None)
    assert cfg.embodiment == EMBODIMENT
    assert cfg.width == WIDTH and cfg.context_layers == 2 and cfg.num_steps == 4
    assert cfg.block_ranges() == [(0, 4), (4, 2)]
    assert cfg.kv_groups() == [[0, 2], [4]]
    assert gr00t.dit_config(CONFIG, TAG, EMBODIMENT, num_steps=8).num_steps == 8


def test_hook_index_is_the_first_layer_of_each_graph(head):
    cfg, _ = head
    ids = [part.layer_id for part in dit_parts(cfg, "groot", PREFIX)]
    assert ids == [
        LayerID("context_layer", 0), LayerID("kv_producer", 0), LayerID("kv_producer", 4),
        LayerID("state_encoder", 0), LayerID("action_encoder", 0),
        LayerID("dit_block", 0), LayerID("dit_block", 4), LayerID("action_decoder", 0),
    ]


def test_ports_bind_into_one_chain(head):
    cfg, _ = head
    parts = dit_parts(cfg, "groot", PREFIX)
    produced = {bind for part in parts for bind in part.outputs().values()}
    for part in parts:
        for port, (_, bind) in part.inputs().items():
            if bind.startswith("buffer:"):
                assert bind in produced, (part.model_name, port, bind)
    blocks = next(p for p in parts if isinstance(p, DitBlocksModel))
    assert list(blocks.inputs()) == [
        "hidden", "ada", "k_00", "v_00", "k_02", "v_02", "mask_image", "mask_text",
    ]
    assert [p.PHASE for p in parts] == ["request"] * 4 + ["step"] * 4


def test_step_tables_fold_timestep_modulation(head):
    cfg, params = head
    tables = step_tables(cfg, params.__getitem__)
    ref = Reference(params, cfg)
    assert tables["ada_00"].shape == (4, 4 * 2 * WIDTH) and tables["ada_04"].shape == (4, 2 * 2 * WIDTH)
    for k in range(cfg.num_steps):
        temb = ref.temb(timestep_bucket(cfg, k))
        scale, shift = np.split(ref.linear("dit.blocks.5.norm1.linear", _silu(temb)), 2)
        np.testing.assert_allclose(
            tables["ada_04"][k, 2 * WIDTH:], np.concatenate([1 + scale, shift]), rtol=1e-5, atol=1e-6
        )
        shift, scale = np.split(ref.linear("dit.out.proj_out_1", _silu(temb)), 2)
        np.testing.assert_allclose(
            tables["out_modulation"][k], np.concatenate([1 + scale, shift]), rtol=1e-5, atol=1e-6
        )
    assert [timestep_bucket(cfg, k) for k in range(4)] == [0, 250, 500, 750]


@pytest.mark.parametrize("num_steps", [1, 3, 4, 7, 10, 16, 50])
def test_timestep_buckets_follow_the_reference(head, num_steps):
    """LeRobot GR00T N1.7 buckets t = k / N as int(k / N * 1000), for every step k."""
    cfg = gr00t.dit_config(CONFIG, TAG, EMBODIMENT, num_steps=num_steps)
    times = integrator_times(cfg)
    np.testing.assert_allclose(times, np.arange(num_steps) / num_steps, atol=1e-7)
    for k in range(num_steps):
        assert timestep_bucket(cfg, k) == int(k / float(num_steps) * 1000)
        assert 0 <= timestep_bucket(cfg, k) < 1000


def test_step_tables_dequantize_packed_weights(head):
    cfg, params = head
    name = "dit.blocks.0.norm1.linear.weight"
    weight = params[name]
    scales = np.abs(weight).max(1, keepdims=True) / 127
    codes = np.round(weight / scales).astype(np.int8)
    quantized = dict(params, **{name: (scales, codes)})
    tables = step_tables(cfg, quantized.__getitem__)
    exact = step_tables(cfg, params.__getitem__)
    np.testing.assert_allclose(tables["ada_00"], exact["ada_00"], atol=0.02)
    assert not np.array_equal(tables["ada_00"], exact["ada_00"])


def test_float_graphs_match_the_reference_action_chunk(head):
    """Run every part as the engine would: request parts once, step parts per step, Euler on host."""
    cfg, params = head
    features, image, state, noise = _inputs()
    expected = Reference(params, cfg).actions(features, image, state, noise)

    padded = np.zeros((PREFIX, CONTEXT))
    padded[:VALID] = features
    sources = {"backbone:prefix_hidden": padded[None, None]}
    sources.update({f"mask:{name}": value for name, value in _masks(image).items()})
    state_input = state.reshape(1, 1, 1, STATE)
    tables = step_tables(cfg, params.__getitem__)
    parts = _parts(cfg, params)
    graphs = {part.model_name: part.finished_graph(quantizable=True) for part in parts}

    def run(part, step=None):
        feeds = {}
        for port, (shape, bind) in part.inputs().items():
            if bind.startswith("table:"):
                value = tables[bind[len("table:"):]][step]
            elif bind == "input:state":
                value = state_input
            elif bind == "input:actions":
                value = actions[None, None]
            else:
                value = sources[bind]
            feeds[port] = np.asarray(value, np.float32).reshape(shape)
        outputs = graphs[part.model_name].run(**feeds)
        sources.update(zip(part.outputs().values(), outputs))

    actions = noise.astype(np.float32)
    for part in parts:
        if part.PHASE == "request":
            run(part)
    for step in range(cfg.num_steps):
        for part in parts:
            if part.PHASE == "step":
                run(part, step)
        actions = actions + sources["buffer:velocity"].reshape(HORIZON, ACTION) / cfg.num_steps
    np.testing.assert_allclose(actions, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_block_weights_run_in_bf16(head, bits):
    """Pre-quantized (scales, codes[, group]) weights, as a compressed-tensors checkpoint gives them."""
    cfg, params = head
    quantized, group = dict(params), 16
    for name, weight in params.items():
        if name.startswith("dit.blocks.") and name.endswith(".weight") and "norm1" not in name:
            limit = 2 ** (bits - 1) - 1
            if bits == 4:
                blocks = weight.reshape(weight.shape[0], -1, group)
                scales = np.abs(blocks).max(-1) / limit
                codes = np.round(blocks / scales[..., None]).reshape(weight.shape).astype(int4)
                quantized[name] = (scales.astype(np.float32), codes, group)
            else:
                scales = np.abs(weight).max(1, keepdims=True) / limit
                quantized[name] = (scales.astype(np.float32), np.round(weight / scales).astype(np.int8))
    part = next(p for p in dit_parts(cfg, "groot", PREFIX) if isinstance(p, DitBlocksModel))
    rng = np.random.default_rng(11)
    feeds = {
        port: rng.normal(0, 0.5, shape).astype(np.float32) for port, (shape, _) in part.inputs().items()
    }
    feeds["ada"] = step_tables(cfg, params.__getitem__)["ada_00"][1].reshape(feeds["ada"].shape)
    masks = _masks(_inputs()[1])
    feeds.update({port: masks[port[len("mask_"):]] for port in feeds if port.startswith("mask_")})
    outputs = {}
    for label, source, quantizable in (("float", params, True), ("quant", quantized, False)):
        part.get_hf_param, part.check_hf_param = source.__getitem__, source.__contains__
        graph = part.finished_graph(quantizable=quantizable)
        dtype = np.float32 if quantizable else bfloat16
        result = graph.run(**{k: v.astype(dtype) for k, v in feeds.items()})[0]
        outputs[label] = result.astype(np.float32)
    error = np.abs(outputs["quant"] - outputs["float"]).max() / np.abs(outputs["float"]).max()
    assert np.isfinite(outputs["quant"]).all() and error < (0.05 if bits == 8 else 0.25)


def test_gr00t_normalization_reads_statistics(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    statistics = json.loads((checkpoint / "statistics.json").read_text())
    group = lambda width, value: {"mean": [0.0] * width, "q01": [-value] * width, "q99": [value] * width}
    statistics["new_embodiment"].update(
        state={"arm": group(2, 1.0), "gripper": group(1, 2.0)},
        action={"arm": group(2, 3.0), "gripper": group(1, 4.0)},
        relative_action={"arm": {"min": [[-0.5, -0.5]] * 6, "max": [[0.5, 0.5]] * 6}},
    )
    (checkpoint / "statistics.json").write_text(json.dumps(statistics))
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    family = gr00t.load(checkpoint, _policy(checkpoint), options)
    assert family.tag == "new_embodiment" and family.embodiment_id == gr00t.N17_EMBODIMENTS["new_embodiment"]
    assert [(g.key, g.width, g.relative) for g in family.groups] == [("arm", 2, True), ("gripper", 1, False)]
    stats = family.normalization
    np.testing.assert_array_equal(stats["state_high"], [1, 1, 2])
    assert stats["action_low"].shape == (4, 3)
    np.testing.assert_array_equal(stats["action_high"][0], [0.5, 0.5, 4.0])
    _set_kwargs(checkpoint, lambda kwargs: kwargs["modality_configs"]["new_embodiment"]["action"].update(
        delta_indices=list(range(8))))
    with pytest.raises(ValueError, match="covers 6 steps"):
        gr00t.load(checkpoint, _policy(checkpoint), options).normalization
    _set_kwargs(checkpoint, lambda kwargs: kwargs["modality_configs"]["new_embodiment"]["action"][
        "action_configs"][0].update(type="EEF"))
    with pytest.raises(ValueError, match="relative end-effector"):
        gr00t.load(checkpoint, _policy(checkpoint), options)


def test_gr00t_no_range_is_isaac_isclose():
    """The no-range mask is Isaac-GR00T's criterion (np.isclose with numpy's default tolerances),
    decided on the statistics before the float32 cast."""
    low = np.array([0.0, 1.0, 1.0, 1.0, -2.0])
    # equal; within rtol 1e-5 * |high| + atol 1e-8; just outside it; a real range; equal negatives
    high = np.array([0.0, 1.0 + 9e-6, 1.0 + 2e-5, 2.0, -2.0])
    np.testing.assert_array_equal(gr00t.no_range(low, high), [True, True, False, False, True])
    np.testing.assert_array_equal(gr00t.no_range(low, high), np.isclose(high, low))


def test_gr00t_contract_marks_dimensions_without_range(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    statistics = json.loads((checkpoint / "statistics.json").read_text())
    entry = lambda low, high: {"mean": [0.0] * len(low), "min": low, "max": high, "q01": low, "q99": high}
    statistics["new_embodiment"].update(
        state={"arm": entry([0.0, -1.0], [0.0, 1.0]), "gripper": entry([1.0], [1.0 + 2e-5])},
        action={"arm": entry([-1.0, -1.0], [1.0, 1.0]), "gripper": entry([0.0], [0.0])},
    )
    (checkpoint / "statistics.json").write_text(json.dumps(statistics))
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(use_percentiles=False))
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    contract = gr00t.load(checkpoint, _policy(checkpoint), options).policy_contract()
    state, action = contract["normalization"]["state"], contract["normalization"]["action"]
    assert state["mode"] == action["mode"] == "min_max" and "q01" not in state
    assert state["no_range"] == [True, False, False]
    assert np.shape(action["no_range"]) == (4, 3) and [row[2] for row in action["no_range"]] == [True] * 4
    assert not any(row[0] or row[1] for row in action["no_range"])
    assert check_policy_contract(contract) is contract  # the generic check accepts the mask


def test_gr00t_embodiment_rows(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    (checkpoint / "embodiment_id.json").write_text(json.dumps({"new_embodiment": 3}))
    assert gr00t.load(checkpoint, _policy(checkpoint), options).embodiment_id == 3
    (checkpoint / "embodiment_id.json").unlink()
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(
        modality_configs={"nonexistent_robot": kwargs["modality_configs"]["new_embodiment"]}))
    with pytest.raises(ValueError, match="unknown embodiment"):
        gr00t.load(checkpoint, _policy(checkpoint), options)
    assert gr00t.VERSIONS["Gr00tN1d7"].embodiments is gr00t.N17_EMBODIMENTS


def test_kv_producer_heads_keys_for_the_blocks(head):
    cfg, params = head
    part = next(p for p in _parts(cfg, params) if isinstance(p, KvProducerModel) and p.first == 4)
    assert part.inputs() == {"context": ((1, 1, PREFIX, CONTEXT), "buffer:context")}
    assert part.linears() == ["dit.blocks.4.attn1.to_k", "dit.blocks.4.attn1.to_v"]
    context = np.random.default_rng(5).normal(0, 1, (1, 1, PREFIX, CONTEXT)).astype(np.float32)
    keys, values = part.finished_graph(quantizable=True).run(context=context)
    ref = Reference(params, cfg)
    expected = ref.linear("dit.blocks.4.attn1.to_k", context[0, 0])
    expected = expected.reshape(PREFIX, HEADS, -1).transpose(1, 0, 2)
    np.testing.assert_allclose(keys[0], expected, rtol=1e-5, atol=1e-5)
    assert values.shape == (1, HEADS, PREFIX, WIDTH // HEADS)


@pytest.mark.parametrize(
    ("stored", "canonical"),
    [
        ("action_head.model.transformer_blocks.3.attn1.to_q.weight", "dit.blocks.3.attn1.to_q.weight"),
        ("action_head.vl_self_attention.transformer_blocks.1.norm1.bias", "dit.context.1.norm1.bias"),
        ("action_head.vlln.weight", "dit.context_norm.weight"),
        ("action_head.model.proj_out_2.weight", "dit.out.proj_out_2.weight"),
        ("action_head.model.timestep_encoder.timestep_embedder.linear_1.bias",
         "dit.timestep.linear_1.bias"),
        ("action_head.state_encoder.layer1.W", "dit.state_encoder.layer1.W"),
        ("backbone.model.model.language_model.layers.0.mlp.up_proj.weight",
         "model.language_model.layers.0.mlp.up_proj.weight"),
    ],
)
def test_renames_map_canonical_names(stored, canonical):
    assert canonical_name(stored, N17_RENAMES) == canonical


def test_checkpoint_view_reads_renamed_tensors(tmp_path):
    from safetensors.numpy import save_file

    tensors = {
        "action_head.model.transformer_blocks.0.attn1.to_q.weight": np.eye(4, dtype=np.float32),
        "backbone.model.model.language_model.norm.weight": np.ones(4, np.float32),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    model = checkpoint_view(tmp_path, {}, N17_RENAMES, tmp_path / "staging")
    np.testing.assert_array_equal(model.load_np_param("dit.blocks.0.attn1.to_q.weight"), np.eye(4))
    assert model.param_exists("model.language_model.norm.weight")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model_type": "Gr00tN1d5"}, "Eagle backbone"),
        ({"model_name": "someone/other-vlm"}, "backbone"),
        ({"input_embedding_dim": 64}, "input_embedding_dim"),
    ],
)
def test_unsupported_checkpoints_are_refused(change, message):
    config = dict(CONFIG, **change)
    with pytest.raises(ValueError, match=message):
        gr00t.version(config)
        gr00t.dit_config(config, TAG, EMBODIMENT)


def test_embodiment_row_outside_the_checkpoint_is_refused():
    with pytest.raises(ValueError, match="embodiment row"):
        gr00t.dit_config(CONFIG, TAG, 40)


def test_lerobot_pipelines_hold_contract_statistics(tmp_path):
    from safetensors.numpy import load_file

    stats = {
        "state_low": np.full(3, -1, np.float32), "state_high": np.full(3, 2, np.float32),
        "action_low": np.zeros((4, 3), np.float32), "action_high": np.ones((4, 3), np.float32),
    }
    names = gr00t_lerobot.action_names([("arm", 2), ("gripper", 1)])
    assert names == ["0:arm.0", "1:arm.1", "2:gripper.0"]
    gr00t_lerobot.write_lerobot_pipelines(tmp_path, stats, [True, True, False], names)
    pre = json.loads((tmp_path / "policy_preprocessor.json").read_text())
    post = json.loads((tmp_path / "policy_postprocessor.json").read_text())
    pre_steps = [s["registry_name"] for s in pre["steps"]]
    assert pre_steps == [
        "rename_observations_processor", "to_batch_processor", "relative_actions_processor",
        "device_processor", "normalizer_processor",
    ]
    assert pre["steps"][2]["config"]["exclude_joints"] == ["2:gripper.0"]
    assert [s["registry_name"] for s in post["steps"]] == [
        "unnormalizer_processor", "absolute_actions_processor", "device_processor",
    ]
    state = load_file(str(tmp_path / pre["steps"][4]["state_file"]))
    np.testing.assert_array_equal(state["observation.state.q99"], stats["state_high"])
    action = load_file(str(tmp_path / post["steps"][0]["state_file"]))
    assert action["action.q01"].shape == (4, 3)


def test_head_type_describes_graphs_for_the_action_model(head):
    cfg, params = head
    fields = {"type": "dit", **dataclasses.asdict(cfg)}
    rebuilt = HEAD_TYPES["dit"].config(fields)
    assert rebuilt == cfg
    assert rebuilt.layer_ids() == [part.layer_id for part in dit_parts(cfg, "groot", PREFIX)]
    assert cfg.part_layers() == {
        "CONTEXT_LAYER": [[0, 2]], "KV_PRODUCER": [[0, 3], [4, 5]], "STATE_ENCODER": [[0, 1]],
        "ACTION_ENCODER": [[0, 1]], "DIT_BLOCK": [[0, 4], [4, 6]], "ACTION_DECODER": [[0, 1]],
    }
    document = cfg.to_json()
    assert document["type"] == "dit" and document["block_sources"][:3] == ["text", None, "image"]
    assert json.loads(json.dumps(document))["graphs"][0] == ["CONTEXT_LAYER", 0, 2]
    for part in _parts(cfg, params):
        assert all(f"{module}.weight" in params for module in part.linears()), part.model_name
        graph = part.finished_graph(quantizable=True)
        feeds = {port: np.zeros(shape, np.float32) for port, (shape, _) in part.inputs().items()}
        shapes = [tuple(output.shape) for output in graph.run(**feeds)]
        assert shapes == part.output_shapes(), part.model_name


def test_head_tables_must_match_the_reading_ports(head):
    cfg, params = head
    vla = types.SimpleNamespace(head=cfg)
    tables = step_tables(cfg, params.__getitem__)
    assert dit_head.head_tables(vla, tables) is tables
    with pytest.raises(ValueError, match="step tables"):
        dit_head.head_tables(vla, {**tables, "unused": tables["action_bias"]})


def _policy(checkpoint):
    return json.loads((checkpoint / "config.json").read_text())


def _checkpoint(tmp_path):
    """A GR00T N1.7 checkpoint directory (configs only) and its backbone directory."""
    from tokenizers import Tokenizer, models

    checkpoint, backbone = tmp_path / "checkpoint", tmp_path / "backbone"
    checkpoint.mkdir()
    backbone.mkdir()
    modality = {
        "video": {"delta_indices": [0], "modality_keys": ["front", "wrist"]},
        "state": {"modality_keys": ["arm", "gripper"]},
        "action": {"modality_keys": ["arm", "gripper"], "delta_indices": list(range(4)),
                   "action_configs": [{"rep": "RELATIVE", "type": "NON_EEF"},
                                      {"rep": "ABSOLUTE", "type": "NON_EEF"}]},
    }
    kwargs = {"modality_configs": {"new_embodiment": modality}, "use_relative_action": True,
              "use_percentiles": True, "image_target_size": [64, 64], "shortest_image_edge": 64,
              "crop_fraction": 0.95, "formalize_language": True, "use_albumentations": True}
    (checkpoint / "processor_config.json").write_text(json.dumps({"processor_kwargs": kwargs}))
    stats = lambda width: {"mean": [0.0] * width, "q01": [-1.0] * width, "q99": [1.0] * width}
    (checkpoint / "statistics.json").write_text(json.dumps({"new_embodiment": {
        "state": {"arm": stats(2), "gripper": stats(1)}, "action": {"arm": stats(2), "gripper": stats(1)},
        "relative_action": {"arm": {"min": [[-0.5] * 2] * 4, "max": [[0.5] * 2] * 4}},
    }}))
    (checkpoint / "config.json").write_text(json.dumps(CONFIG))
    (backbone / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 28}, "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
    }))
    (backbone / "preprocessor_config.json").write_text(json.dumps(
        {"patch_size": 16, "size": {"shortest_edge": 4096, "longest_edge": 16777216}}))
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(backbone / "tokenizer.json"))
    return checkpoint, backbone


def _set_kwargs(checkpoint, change):
    """Apply change(processor_kwargs) to the checkpoint's processor_config.json."""
    document = json.loads((checkpoint / "processor_config.json").read_text())
    change(document["processor_kwargs"])
    (checkpoint / "processor_config.json").write_text(json.dumps(document))


def test_gr00t_family_describes_prefix_head_and_contract(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    family = gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(
        tokenizer=backbone, embodiment="new_embodiment", camera_size=(64, 64)))
    segments = family.prefix_segments()
    assert [(s.kind, s.key) for s in segments] == [
        ("constant", None), ("constant", None), ("image", "observation.images.front"), ("constant", None),
        ("constant", None), ("image", "observation.images.wrist"), ("constant", None),
        ("language", "observation.language"), ("constant", None),
    ]
    assert {s.att for s in segments} == {1} and segments[2].rows == 4 and segments[7].rows == 64
    assert segments[0].tokens == (0,)  # the test tokenizer knows no word
    assert family.image_resolution() == [64, 64] and family.prefix_outputs() == ["hidden"]
    assert family.integrator().to_json() == {"method": "euler", "num_steps": 4, "t_start": 0.0, "dt": 0.25}
    cfg = HEAD_TYPES["dit"].config(family.head_config(None))
    assert cfg.embodiment == gr00t.N17_EMBODIMENTS["new_embodiment"] and cfg.blocks_per_graph == 4
    assert cfg.embodiment_tag == "new_embodiment"
    contract = family.policy_contract()
    assert [c["key"] for c in contract["cameras"]] == ["observation.images.front", "observation.images.wrist"]
    assert contract["actions"]["relative_state_index"] == [0, 1, -1] and contract["actions"]["horizon"] == 4
    assert contract["normalization"]["clip"] == [-1.0, 1.0]
    # The state's bounds are percentiles; the actions mix them with a relative group's min/max.
    assert contract["normalization"]["state"]["mode"] == "quantiles"
    assert contract["normalization"]["action"]["mode"] == "min_max"
    assert np.shape(contract["normalization"]["action"]["min"]) == (4, 3)
    assert "no_range" not in contract["normalization"]["state"] and "no_range" not in contract["normalization"]["action"]
    assert contract["instruction"]["max_tokens"] == 64 and contract["instruction"]["truncation"] == "none"
    assert contract["instruction"]["add_bos"] is False and "padding" not in contract["instruction"]
    assert "embodiment" not in contract and "groups" not in contract["state"]
    family.policy_files(tmp_path / "policy")
    names = {path.name for path in (tmp_path / "policy").iterdir()}
    assert {"policy_preprocessor.json", "policy_postprocessor.json"} <= names


def test_gr00t_pipelines_take_the_dataset_action_names(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)

    def pipelines(names):
        (dataset / "meta" / "info.json").write_text(json.dumps(
            {"features": {"action": {"dtype": "float32", "shape": [3], "names": names}}}))
        family = gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64), dataset=dataset))
        family.policy_files(tmp_path / "policy")
        pre = json.loads((tmp_path / "policy" / "policy_preprocessor.json").read_text())
        return pre["steps"][2]["config"]

    config = pipelines(["shoulder.pos", "elbow.pos", "gripper.pos"])
    assert config["action_names"] == ["shoulder.pos", "elbow.pos", "gripper.pos"]
    assert config["exclude_joints"] == ["gripper.pos"]
    with pytest.raises(ValueError, match="'gripper.pos_x' is relative but contains .*'gripper.pos'"):
        pipelines(["gripper.pos_x", "elbow.pos", "gripper.pos"])


def test_gr00t_instruction_rows_are_a_compile_choice(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64), max_instruction_tokens=100)
    family = gr00t.load(checkpoint, _policy(checkpoint), options)
    language = [s for s in family.prefix_segments() if s.kind == "language"]
    assert [s.rows for s in language] == [100]
    assert family.policy_contract()["instruction"]["max_tokens"] == 100


def test_gr00t_embodiment_must_be_unambiguous(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    document = json.loads((checkpoint / "processor_config.json").read_text())
    modalities = document["processor_kwargs"]["modality_configs"]
    def tag(embodiment=None):
        return gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, embodiment=embodiment)).tag

    assert tag() == "new_embodiment"
    modalities["gr1"] = modalities["new_embodiment"]
    (checkpoint / "processor_config.json").write_text(json.dumps(document))
    (checkpoint / "embodiment_id.json").write_text(json.dumps({"new_embodiment": 10, "gr1": 11}))
    statistics = json.loads((checkpoint / "statistics.json").read_text())
    (checkpoint / "statistics.json").write_text(json.dumps({**statistics, "gr1": statistics["new_embodiment"]}))
    with pytest.raises(ValueError, match=r"ActionCompileOptions\(embodiment=\.\.\.\)"):
        tag()
    (checkpoint / "experiment_cfg").mkdir()
    (checkpoint / "experiment_cfg" / "config.yaml").write_text("data:\n  embodiment_tag: gr1\n")
    assert tag() == "gr1"
    assert tag("new_embodiment") == "new_embodiment"


def test_gr00t_aspect_keeping_transform_needs_the_camera_size(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(image_target_size=[256, 256], shortest_image_edge=256))
    options = ActionCompileOptions(tokenizer=backbone, embodiment="new_embodiment")
    with pytest.raises(ValueError, match="camera_size"):
        gr00t.load(checkpoint, _policy(checkpoint), options).image_resolution()
    family = gr00t.load(checkpoint, _policy(checkpoint), dataclasses.replace(options, camera_size=(480, 640)))
    assert family.image_resolution() == [256, 352]
    camera = family.policy_contract()["cameras"][0]
    assert (camera["resize"], camera["interpolation"], camera["patchify"]) == ("shortest_edge_crop", "area", "qwen")
    assert camera["encoder_resize"] == "torch_bicubic"
    check_policy_contract(family.policy_contract())
    # The compiled size is the Qwen image processor's own grid for the transformed frame.
    from transformers import Qwen2VLImageProcessor

    preprocessor = json.loads((backbone / "preprocessor_config.json").read_text())
    processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                      min_pixels=preprocessor["size"]["shortest_edge"],
                                      max_pixels=preprocessor["size"]["longest_edge"])
    kwargs = json.loads((checkpoint / "processor_config.json").read_text())["processor_kwargs"]
    for source in ((480, 640), (720, 1280), (600, 800)):
        frame = gr00t.transformed_image_size(kwargs, *source)
        grid = processor(images=[np.zeros((*frame, 3), np.uint8)], return_tensors="np")["image_grid_thw"][0]
        family = gr00t.load(checkpoint, _policy(checkpoint), dataclasses.replace(options, camera_size=source))
        assert family.image_resolution() == [int(grid[1]) * 16, int(grid[2]) * 16], source
    assert (camera["source_height"], camera["source_width"], camera["height"], camera["width"]) == (480, 640, 256, 352)


def test_gr00t_family_refuses_camera_history(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    document = json.loads((checkpoint / "processor_config.json").read_text())
    document["processor_kwargs"]["modality_configs"]["new_embodiment"]["video"]["delta_indices"] = [-15, 0]
    (checkpoint / "processor_config.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="camera history"):
        gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, embodiment="new_embodiment"))


def test_gr00t_tokenizer_folder_names_the_missing_files(tmp_path, monkeypatch):
    import huggingface_hub

    checkpoint, backbone = _checkpoint(tmp_path)
    # With the folder given, the Hugging Face cache is never looked at.
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **kwargs: pytest.fail("cache read"))
    (backbone / "preprocessor_config.json").unlink()
    (backbone / "tokenizer.json").unlink()
    missing = r"preprocessor_config\.json, tokenizer\.json or vocab\.json; download them"
    with pytest.raises(FileNotFoundError, match=r"GR00T: the --tokenizer folder \S*backbone has no " + missing):
        gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64)))


def test_gr00t_square_torch_transform_is_refused(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(use_albumentations=False))
    with pytest.raises(ValueError, match="use_albumentations"):
        gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone))


@pytest.mark.parametrize(
    ("source", "transformed"),
    [
        # LeRobot's N1.7 port on 480 x 640 cameras: frames 256 x 340 (Qwen grid 16 x 22).
        ((480, 640), (256, 340)),
        ((256, 256), (256, 256)),
    ],
)
def test_gr00t_image_geometry_follows_the_eval_transform(source, transformed):
    kwargs = {"image_target_size": [256, 256], "image_crop_size": [230, 230], "shortest_image_edge": 256,
              "crop_fraction": 0.95, "use_albumentations": True}
    assert gr00t.transformed_image_size(kwargs, *source) == transformed


def test_gr00t_refuses_state_encodings_per_embodiment(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(apply_sincos_state_encoding=True))
    assert gr00t.load(checkpoint, _policy(checkpoint), options).tag == "new_embodiment"  # no group listed
    state = lambda kwargs: kwargs["modality_configs"]["new_embodiment"]["state"]
    _set_kwargs(checkpoint, lambda kwargs: state(kwargs).update(sin_cos_embedding_keys=["arm"]))
    with pytest.raises(ValueError, match="sin/cos"):
        gr00t.load(checkpoint, _policy(checkpoint), options)
    _set_kwargs(checkpoint, lambda kwargs: state(kwargs).update(sin_cos_embedding_keys=None,
                                                                mean_std_embedding_keys=["gripper"]))
    with pytest.raises(ValueError, match="mean/std"):
        gr00t.load(checkpoint, _policy(checkpoint), options)


def test_gr00t_refuses_actions_normalized_by_mean_std(tmp_path):
    """Isaac-GR00T returns the action groups in mean_std_embedding_keys as x * std + mean (its oxe_google
    and oxe_widowx embodiments list six); the contract's bounds would return them wrong."""
    checkpoint, backbone = _checkpoint(tmp_path)
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    action = lambda kwargs: kwargs["modality_configs"]["new_embodiment"]["action"]
    _set_kwargs(checkpoint, lambda kwargs: action(kwargs).update(mean_std_embedding_keys=None))
    assert gr00t.load(checkpoint, _policy(checkpoint), options).tag == "new_embodiment"
    _set_kwargs(checkpoint, lambda kwargs: action(kwargs).update(mean_std_embedding_keys=["arm"]))
    with pytest.raises(ValueError, match=r"action groups \['arm'\] by mean/std"):
        gr00t.load(checkpoint, _policy(checkpoint), options)


def test_gr00t_processor_defaults_follow_isaac_gr00t(tmp_path):
    """Without use_percentiles Isaac-GR00T normalizes by min/max; clip_outliers false (no clip of the
    normalized state) is refused, since the contract always clips it."""
    checkpoint, backbone = _checkpoint(tmp_path)
    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    _set_kwargs(checkpoint, lambda kwargs: kwargs.pop("use_percentiles"))
    assert gr00t.load(checkpoint, _policy(checkpoint), options).bounds_are_percentiles == {"state": False,
                                                                                         "action": False}
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(clip_outliers=True))
    gr00t.load(checkpoint, _policy(checkpoint), options)
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(clip_outliers=False))
    with pytest.raises(ValueError, match="clip_outliers false"):
        gr00t.load(checkpoint, _policy(checkpoint), options)


def test_dit_graphs_read_shared_inputs_once(head, monkeypatch):
    """The modulation table and the masks every block reads go through ModelGraph.read_once; the
    graphs' inputs keep their names and order, so units.json and the engine's bindings do not change."""
    from sima_lmm.model.model_graph import ModelGraph

    cfg, params = head
    read = []
    original = ModelGraph.read_once
    monkeypatch.setattr(ModelGraph, "read_once", lambda self, data: read.append((self, data)) or original(self, data))
    for part in _parts(cfg, params):
        if part.layer_id.part not in ("dit_block", "context_layer"):
            continue
        read.clear()
        graph = part.finished_graph(quantizable=True)
        names = sorted(name for g, node in read for name, value in g.inputs.items() if value is node)
        expected = ["mask_valid"] if part.layer_id.part == "context_layer" else sorted(
            ["ada"] + [p for p in part.inputs() if p.startswith("mask_")])
        assert names == expected, part.model_name
        feeds = {port: np.zeros(shape, np.float32) for port, (shape, _) in part.inputs().items()}
        assert len(graph.run(**feeds)) == len(part.outputs())
def test_backbone_norm_comes_first_in_the_context_graph(head):
    cfg, params = head
    cfg = dataclasses.replace(cfg, context_layers=0, backbone_norm=True, backbone_norm_eps=1e-6)
    weight = (1 + np.random.default_rng(9).normal(0, 0.1, CONTEXT)).astype(np.float32)
    params = dict(params, **{"dit.backbone_norm.weight": weight})
    part = next(p for p in _parts(cfg, params) if p.layer_id.part == "context_layer")
    x = np.random.default_rng(10).normal(0, 2, (1, 1, PREFIX, CONTEXT)).astype(np.float32)
    out = part.finished_graph(quantizable=True).run(features=x)[0]
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * weight
    mean, var = y.mean(-1, keepdims=True), y.var(-1, keepdims=True)
    want = (y - mean) / np.sqrt(var + cfg.context_norm_eps) * params["dit.context_norm.weight"] \
        + params["dit.context_norm.bias"]
    np.testing.assert_allclose(out, want, rtol=1e-4, atol=1e-4)
    document = cfg.to_json()
    assert document["backbone_norm"] is True and document["backbone_norm_eps"] == 1e-6


def test_gr00t_n16_reads_eagle_prefix_and_normed_hidden(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    policy = dict(CONFIG, model_type="Gr00tN1d6", model_name="nvidia/Eagle-Block2A-2B-v2")
    policy.pop("vl_self_attention_cfg")
    policy["use_vl_self_attention"] = False
    (checkpoint / "config.json").write_text(json.dumps(policy))
    (backbone / "config.json").unlink()  # Eagle's configuration is written out by LLiMa
    (checkpoint / "embodiment_id.json").write_text(json.dumps({"new_embodiment": EMBODIMENT}))
    _set_kwargs(checkpoint, lambda kwargs: kwargs.update(image_target_size=None, shortest_image_edge=256))
    family = gr00t.load(checkpoint, policy, ActionCompileOptions(tokenizer=backbone, camera_size=(480, 640)))
    # Letterbox to 640 x 640, 256, crop 243, 256; Eagle rounds to multiples of 28: 252 (9 x 9 tokens).
    assert family.image_resolution() == [252, 252]
    segments = family.prefix_segments()
    assert [(s.kind, s.key) for s in segments] == [
        ("constant", None), ("language", "observation.language"),
        ("constant", None), ("image", "observation.images.front"), ("constant", None),
        ("constant", None), ("image", "observation.images.wrist"), ("constant", None), ("constant", None),
    ]
    assert segments[3].rows == 81
    head = HEAD_TYPES["dit"].config(family.head_config(None))
    assert head.backbone_norm and head.backbone_norm_eps == 1e-6 and head.context_layers == 0 and head.has_context
    camera = family.policy_contract()["cameras"][0]
    assert (camera["patchify"], camera["encoder_resize"], camera["letter_box"]) == ("siglip2", "pillow_bicubic", True)
    renames = family.weight_renames()
    assert canonical_name("backbone.model.language_model.model.norm.weight", renames) == "dit.backbone_norm.weight"
    assert canonical_name("backbone.model.mlp1.1.weight", renames) == "multi_modal_projector.linear_1.weight"
    assert family.backbone_hf_config()["model_type"] == "eagle"


def test_tokenizer_from_vocabulary_files_is_checked(tmp_path, monkeypatch):
    """A backbone without tokenizer.json (Eagle) gets one built from vocab.json, merges.txt and
    added_tokens.json; a build that loses tokens or splits an added token is refused."""
    checkpoint, backbone = _checkpoint(tmp_path)
    (backbone / "tokenizer.json").unlink()
    vocab = {chr(c): i for i, c in enumerate(range(ord("a"), ord("z") + 1))}
    (backbone / "vocab.json").write_text(json.dumps(vocab))
    (backbone / "merges.txt").write_text("#version: 0.2\n")
    (backbone / "added_tokens.json").write_text(json.dumps({"<img>": 26, "</img>": 27, "<|endoftext|>": 28}))
    (backbone / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}))
    family = gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64)))
    assert family._token_ids("<img>") == (26,)
    family.tokenizer_files(tmp_path / "staging")
    assert (tmp_path / "staging" / "tokenizer.json").is_file()
    # A transformers that builds a five-token tokenizer from the same files is refused.
    import transformers
    from tokenizers import Tokenizer, models

    small = Tokenizer(models.WordLevel({t: i for i, t in enumerate("abcd")} | {"[UNK]": 4}, unk_token="[UNK]"))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda directory: types.SimpleNamespace(backend_tokenizer=small))
    family = gr00t.load(checkpoint, _policy(checkpoint), ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64)))
    with pytest.raises(ValueError, match=r"built a tokenizer .* with 5 tokens .* hold 29"):
        family._token_ids("<img>")


def test_gr00t_absolute_actions_may_have_their_own_groups(tmp_path):
    checkpoint, backbone = _checkpoint(tmp_path)
    statistics = json.loads((checkpoint / "statistics.json").read_text())
    stats = lambda width: {"mean": [0.0] * width, "q01": [-1.0] * width, "q99": [1.0] * width}
    statistics["new_embodiment"]["action"] = {"motion": stats(4)}
    (checkpoint / "statistics.json").write_text(json.dumps(statistics))

    def action_groups(configs):
        _set_kwargs(checkpoint, lambda kwargs: kwargs["modality_configs"]["new_embodiment"]["action"].update(
            modality_keys=["motion"], action_configs=configs))

    options = ActionCompileOptions(tokenizer=backbone, camera_size=(64, 64))
    action_groups([{"rep": "ABSOLUTE", "type": "NON_EEF"}])
    contract = gr00t.load(checkpoint, _policy(checkpoint), options).policy_contract()
    assert contract["state"]["size"] == 3 and contract["actions"]["size"] == 4
    assert contract["actions"]["relative_state_index"] == [-1] * 4
    assert np.shape(contract["normalization"]["action"]["q01"]) == (4, 4)
    action_groups([{"rep": "RELATIVE", "type": "NON_EEF"}])
    with pytest.raises(ValueError, match="same state and action groups"):
        gr00t.load(checkpoint, _policy(checkpoint), options)
