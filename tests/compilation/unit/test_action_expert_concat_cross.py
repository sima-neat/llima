"""Expert graphs with concat-MLP time conditioning, plain RMSNorms and cross-attention layers."""

from pathlib import Path

import numpy as np
import pytest

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.action.conditioning import concat_mlp_fold, euler_times
from sima_lmm.model.action.expert_model import ActionExpertModel, expert_head_parts
from tests.compilation.helpers.action_reference import expert_reference
from sima_lmm.model.action.kv_producer import KvProducerModel, KvProjection
from sima_lmm.model.action.prefix_layout import (
    PrefixSegment, SegmentKind, additive_mask, expert_mask, expert_positions, prefix_pad,
)
from sima_lmm.model.action.state_encoder import StateEncoderModel
from sima_lmm.model.action.vla_config import ExpertHeadConfig, Bind, PrefixConfig, VlaConfig
from tests.compilation.unit.test_action_model import HEAD_DIM, HEADS, HORIZON, LANES, LAYERS, _head_dim_tables, _vla

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

# Narrower than its attention (heads x head_dim = 64), as SmolVLA's 720-wide expert is.
WIDTH = 48
INTERMEDIATE = 96
ATTENTION = ["joint", "cross", "joint"]
TIME = {"dim": WIDTH, "min_period": 0.004, "max_period": 4.0}


def _concat_cross_vla(layers_per_graph=LAYERS) -> VlaConfig:
    base = _vla()
    expert = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("expert"), dict(
        model_type="llama", architectures=["LlamaForCausalLM"], dtype="float32", hidden_size=WIDTH,
        intermediate_size=INTERMEDIATE, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        num_key_value_heads=1, head_dim=HEAD_DIM, vocab_size=300, hidden_act="silu", rope_theta=10000.0,
        rms_norm_eps=1e-5, max_position_embeddings=2048,
    ))
    expert.pipeline_cfg.set_max_num_tokens(1024)
    head = ExpertHeadConfig(
        type="expert", num_layers=LAYERS, layers_per_graph=layers_per_graph, horizon=HORIZON, action_dim=6,
        action_lanes=LANES, conditioning="concat_mlp", suffix_attention="causal", time_embedding=TIME,
        expert_layers=[{"kv_layer": i, "attention": a} for i, a in enumerate(ATTENTION)],
    )
    return VlaConfig(
        family="tiny", backbone=base.backbone, expert=expert,
        prefix=PrefixConfig(LAYERS, base.prefix.tokens, base.prefix.segments), head=head,
        integrator=base.integrator,
    )


def _params(rng) -> dict[str, np.ndarray]:
    params = {
        "action_in_proj.weight": rng.normal(0, 0.3, (WIDTH, LANES)),
        "action_in_proj.bias": rng.normal(0, 0.1, WIDTH),
        "action_time_mlp_in.weight": rng.normal(0, 0.1, (WIDTH, 2 * WIDTH)),
        "action_time_mlp_in.bias": rng.normal(0, 0.1, WIDTH),
        "action_time_mlp_out.weight": rng.normal(0, 0.15, (WIDTH, WIDTH)),
        "action_time_mlp_out.bias": rng.normal(0, 0.1, WIDTH),
        "action_out_proj.weight": rng.normal(0, 0.1, (LANES, WIDTH)),
        "action_out_proj.bias": rng.normal(0, 0.1, LANES),
        "action_expert.norm.weight": 1 + rng.normal(0, 0.1, WIDTH),
    }
    for i, attention in enumerate(ATTENTION):
        base = f"action_expert.layers.{i}"
        shapes = {"self_attn.q_proj": (HEADS * HEAD_DIM, WIDTH), "self_attn.o_proj": (WIDTH, HEADS * HEAD_DIM),
                  "mlp.gate_proj": (INTERMEDIATE, WIDTH), "mlp.up_proj": (INTERMEDIATE, WIDTH),
                  "mlp.down_proj": (WIDTH, INTERMEDIATE)}
        if attention == "joint":
            shapes |= {"self_attn.k_proj": (HEAD_DIM, WIDTH), "self_attn.v_proj": (HEAD_DIM, WIDTH)}
        for name, shape in shapes.items():
            params[f"{base}.{name}.weight"] = rng.normal(0, 0.15, shape)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            params[f"{base}.{norm}.weight"] = 1 + rng.normal(0, 0.1, WIDTH)
    return {name: value.astype(np.float32) for name, value in params.items()}


def _rope(positions):
    angles = positions[:, None] * (1.0 / 10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))[None, :]
    return np.cos(angles)[None, None].astype(np.float32), np.sin(angles)[None, None].astype(np.float32)


@pytest.mark.parametrize("layers_per_graph", [LAYERS, 1, 2])
def test_concat_mlp_cross_expert_graph_matches_reference(layers_per_graph):
    rng = np.random.default_rng(0)
    vla = _concat_cross_vla(layers_per_graph)
    params = _params(rng)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    pad = np.zeros(vla.prefix.tokens, bool)
    pad[: vla.prefix.rows] = prefix_pad(vla.prefix.segments, language_tokens=7)
    times = euler_times(4, 1.0, -0.25)
    _, time_bias = concat_mlp_fold(params["action_in_proj.weight"], params["action_in_proj.bias"],
                                   params["action_time_mlp_in.weight"], params["action_time_mlp_in.bias"],
                                   times, TIME["min_period"], TIME["max_period"])
    hidden = None
    for first, end in vla.head.graph_layers():
        part = ActionExpertModel(vla.expert, f"tiny_l{first}", hf_model=hf, vla=vla, first=first, end=end)
        inputs = {}
        for name, shape in part.input_specs().items():
            if name == "time_bias":
                inputs[name] = time_bias[1][None, None, None]
            elif name in ("freq_real", "freq_imag"):
                inputs[name] = _rope(expert_positions(pad, HORIZON, "joint"))[name == "freq_imag"]
            elif name in ("freq_cross_real", "freq_cross_imag"):
                inputs[name] = _rope(expert_positions(pad, HORIZON, "cross"))[name == "freq_cross_imag"]
            elif name == "attn_mask":
                inputs[name] = additive_mask(expert_mask(pad, HORIZON, "joint", "causal"))[None, None]
            elif name == "attn_mask_cross":
                inputs[name] = additive_mask(expert_mask(pad, HORIZON, "cross", "causal"))[None, None]
            elif name == "hidden":
                inputs[name] = hidden.astype(np.float32)[None, None]
            else:
                inputs[name] = rng.standard_normal(shape).astype(np.float32)
        got = part.build_graph(quantizable=True).run(**_head_dim_tables(inputs))[0][0, 0]
        want = expert_reference(params, vla, first, end, inputs)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
        hidden = got


def test_cross_layers_bind_projected_kv_and_positions_from_zero():
    vla = _concat_cross_vla(layers_per_graph=LAYERS)
    part = ActionExpertModel(vla.expert, "tiny_l0", vla=vla, first=0, end=LAYERS)
    inputs = part.inputs()
    assert list(inputs)[:2] == ["actions", "time_bias"] and inputs["time_bias"][1] == Bind.table("time_bias")
    assert inputs["cross_keys_l1"] == ((1, 1, vla.prefix.tokens, HEAD_DIM), Bind.cross_key(1))
    assert inputs["cross_values_l1"][1] == Bind.cross_value(1)
    assert "cached_keys_l1" not in inputs and inputs["cached_keys_l2"][1] == Bind.cache_key(2)
    assert inputs["attn_mask_cross"] == ((1, 1, HORIZON, vla.prefix.tokens), "mask:cross")
    assert inputs["attn_mask"][1] == "mask:joint"
    assert inputs["freq_cross_real"][1] == Bind.FREQ_REAL and "freq_cross_real" not in part.begins()
    assert part.begins()["freq_real"] == Bind.BEGIN_PREFIX_VALID
    # The folded action linear is derived; the cross layer's k/v projections run in the KV producer.
    assert part.linears()[0] == "action_time_mlp_out" and "action_in_proj" not in part.linears()
    assert "action_expert.layers.1.self_attn.k_proj" not in part.linears()
    tessellated = {list(part.input_specs())[i] for i in part.get_mla_input_tessellate_params()}
    assert tessellated == {"cached_keys_l0", "cached_values_l0", "cached_keys_l2", "cached_values_l2"}


def test_cross_only_graph_has_no_joint_ports():
    vla = _concat_cross_vla(layers_per_graph=1)
    part = ActionExpertModel(vla.expert, "tiny_l1", vla=vla, first=1, end=2)
    assert not {"freq_real", "attn_mask"} & set(part.inputs()) and part.begins() == {}


def test_kv_producers_run_once_per_request_before_the_steps():
    vla = _concat_cross_vla(layers_per_graph=2)
    assert vla.head.kv_producer_groups() == [[1]]
    ids = vla.head.layer_ids()
    assert ids[0] == LayerID("kv_producer", 1) and [i.part for i in ids[1:]] == ["action_expert"] * 2
    assert vla.head.part_layers() == {"ACTION_EXPERT": [[0, 2], [2, 3]], "KV_PRODUCER": [[1, 2]]}
    producer = expert_head_parts(vla, "tiny")[0]
    assert (producer.PART, producer.PHASE, producer.layer_id) == ("kv_producer", "request", LayerID("kv_producer", 1))
    assert producer.inputs() == {
        "cache_key_l1": ((1, 1, vla.prefix.tokens, HEAD_DIM), Bind.cache_key(1)),
        "cache_val_l1": ((1, 1, vla.prefix.tokens, HEAD_DIM), Bind.cache_value(1)),
    }
    assert producer.outputs() == {"cross_key_l1": Bind.cross_key(1), "cross_val_l1": Bind.cross_value(1)}
    assert producer.linears() == ["action_expert.layers.1.self_attn.k_proj", "action_expert.layers.1.self_attn.v_proj"]
    params = producer.get_mla_input_tessellate_params()
    context = vla.backbone.pipeline_cfg.max_num_tokens
    assert sorted(params) == [0, 1] and {tuple(p.dram_shape) for p in params.values()} == {(1, 1, context, HEAD_DIM)}


def test_kv_producer_projects_merged_heads():
    rng = np.random.default_rng(2)
    source_heads, tokens, head_dim, heads = 2, 6, 8, 4
    params = {f"layer.{t}.weight": rng.normal(0, 0.2, (heads * head_dim, source_heads * head_dim)).astype(np.float32)
              for t in ("k", "v")}
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    producer = KvProducerModel(
        _vla().expert, "producer", hf_model=hf, source_shape=(1, source_heads, tokens, head_dim), num_heads=heads,
        head_dim=head_dim, merge_source_heads=True, projections=[KvProjection(
            key_source="backbone:k", value_source="backbone:v", key_linear="layer.k", value_linear="layer.v",
            key_output="buffer:out_k", value_output="buffer:out_v")],
    )
    keys = rng.standard_normal((1, source_heads, tokens, head_dim)).astype(np.float32)
    values = rng.standard_normal((1, source_heads, tokens, head_dim)).astype(np.float32)
    got = producer.finished_graph(quantizable=True).run(k=keys, v=values)
    for result, source, name in zip(got, (keys, values), ("k", "v")):
        merged = source[0].transpose(1, 0, 2).reshape(tokens, -1).astype(np.float64)
        want = (merged @ params[f"layer.{name}.weight"].T).reshape(tokens, heads, head_dim).transpose(1, 0, 2)
        np.testing.assert_allclose(result[0], want, rtol=1e-4, atol=1e-4)
    assert producer.output_shapes() == [(1, heads, tokens, head_dim)] * 2


def test_kv_producer_projects_one_shared_source_without_merging():
    projections = [KvProjection("buffer:context", "buffer:context", f"block.{b}.to_k", f"block.{b}.to_v",
                                f"buffer:k_{b:02d}", f"buffer:v_{b:02d}") for b in (0, 2)]
    producer = KvProducerModel(_vla().expert, "producer", projections=projections, source_shape=(1, 1, 6, 32),
                               num_heads=4, head_dim=8, first=0)
    assert list(producer.inputs()) == ["context"] and list(producer.outputs()) == ["k_00", "v_00", "k_02", "v_02"]
    assert producer.get_mla_input_tessellate_params() == {}
    with pytest.raises(ValueError, match="Unmerged sources"):
        KvProducerModel(_vla().expert, "producer", projections=projections, source_shape=(1, 2, 6, 16),
                        num_heads=4, head_dim=8)


def test_a_prefix_state_row_adds_the_state_encoder_graph():
    vla = _concat_cross_vla()
    assert not vla.prefix.has_state and LayerID("state_encoder", 0) not in vla.get_layer_ids()
    segments = [*vla.prefix.segments, PrefixSegment(SegmentKind.STATE, 1, att=1, key="observation.state")]
    vla.prefix = PrefixConfig(LAYERS, vla.prefix.tokens, segments)
    assert vla.prefix.has_state and LayerID("state_encoder", 0) in vla.get_layer_ids()
    assert vla.model_properties()["part_layers"]["STATE_ENCODER"] == [[0, 1]]
    assert vla.prefix.first_row(SegmentKind.STATE) == vla.prefix.rows - 1


def test_state_encoder_projects_the_state_into_the_prefix_row():
    rng = np.random.default_rng(3)
    params = {"state_proj.weight": rng.normal(0, 0.2, (96, LANES)).astype(np.float32),
              "state_proj.bias": rng.normal(0, 0.1, 96).astype(np.float32)}
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    encoder = StateEncoderModel(_vla().backbone, "state", hf_model=hf, lanes=LANES, width=96, row=7)
    assert (encoder.PART, encoder.PHASE, encoder.layer_id) == ("state_encoder", "request", LayerID("state_encoder", 0))
    assert encoder.inputs() == {"state": ((1, 1, 1, LANES), Bind.STATE)}
    assert encoder.outputs() == {"state_row": Bind.INPUT_EMBEDS} and encoder.linears() == ["state_proj"]
    assert encoder.begins() == {"state_row": 7}
    state = rng.standard_normal((1, 1, 1, LANES)).astype(np.float32)
    got = encoder.finished_graph(quantizable=True).run(state=state)[0]
    want = state[0, 0] @ params["state_proj.weight"].T.astype(np.float64) + params["state_proj.bias"]
    np.testing.assert_allclose(got[0, 0], want, rtol=1e-4, atol=1e-4)
