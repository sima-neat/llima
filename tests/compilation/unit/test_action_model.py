"""Action models: configuration, hook parts, the expert graph and pre-quantized checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import transformers

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.host.configuration_helper import _encode_layer_id, model_properties
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.action.action_model import ActionModel
from sima_lmm.model.action.expert_model import (
    ActionExpertModel, adarms_rows, expert_head_parts, expert_step_tables,
)
from sima_lmm.utils import expand_rope_tables
from tests.compilation.helpers.action_reference import expert_reference
from sima_lmm.model.action.prefix_layout import (
    PrefixSegment, SegmentKind, additive_mask, expert_mask, expert_positions, prefix_pad,
)
from sima_lmm.model.action.conditioning import EulerSchedule
from sima_lmm.model.action.vla_config import (
    ExpertHeadConfig, PrefixConfig, PrefixVlmConfig, VlaConfig,
)

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

WIDTH, HEADS, HEAD_DIM, LAYERS, HORIZON, LANES = 64, 4, 16, 3, 5, 8


def _text(**extra):
    config = dict(model_type="gemma", hidden_size=WIDTH, intermediate_size=128, num_hidden_layers=LAYERS,
                  num_attention_heads=HEADS, num_key_value_heads=1, head_dim=HEAD_DIM, vocab_size=300,
                  hidden_activation="gelu_pytorch_tanh", hidden_act="gelu_pytorch_tanh", rope_theta=10000.0,
                  rms_norm_eps=1e-6, max_position_embeddings=2048)
    config.update(extra)
    return config


def _vla(layers_per_graph=LAYERS, prefix_rows=40) -> VlaConfig:
    backbone_hf = transformers.PaliGemmaConfig(
        text_config=_text(hidden_size=96), vision_config=dict(
            model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, image_size=28, patch_size=14),
        projection_dim=96, image_token_index=299, vocab_size=300,
    ).to_dict()
    backbone_hf.update(architectures=["PaliGemmaForConditionalGeneration"], mm_tokens_per_image=4, dtype="float32")
    backbone = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("tiny"), backbone_hf)
    backbone = PrefixVlmConfig(**{name: getattr(backbone, name) for name in
                                  ("model_name", "model_type", "vm_cfg", "mm_cfg", "lm_cfg", "pipeline_cfg")})
    backbone.set_prefix_width(128, 136)
    backbone.pipeline_cfg.set_quantize_kv_cache(False)
    expert = VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path("expert"), {**_text(), "architectures": ["GemmaForCausalLM"], "dtype": "float32"}
    )
    expert.pipeline_cfg.max_num_tokens = 136
    segments = [PrefixSegment(SegmentKind.IMAGE, 8, key="cam"),
                PrefixSegment(SegmentKind.LANGUAGE, prefix_rows - 8, key="observation.language")]
    head = ExpertHeadConfig(
        type="expert", num_layers=LAYERS, layers_per_graph=layers_per_graph, horizon=HORIZON, action_dim=6,
        action_lanes=LANES, conditioning="adarms",
        expert_layers=[{"kv_layer": i, "attention": "joint"} for i in range(LAYERS)],
    )
    return VlaConfig(
        family="tiny", backbone=backbone, expert=expert, prefix=PrefixConfig(LAYERS, 128, segments),
        head=head, integrator=EulerSchedule(4, t_start=1.0, dt=-0.25),
    )


def _expert_params(rng) -> dict[str, np.ndarray]:
    params = {"action_in_proj.weight": rng.normal(0, 0.3, (WIDTH, LANES)),
              "action_in_proj.bias": rng.normal(0, 0.1, WIDTH),
              "action_out_proj.weight": rng.normal(0, 0.1, (LANES, WIDTH)),
              "action_out_proj.bias": rng.normal(0, 0.1, LANES)}
    for i in range(LAYERS):
        base = f"action_expert.layers.{i}"
        shapes = {"self_attn.q_proj": (HEADS * HEAD_DIM, WIDTH), "self_attn.k_proj": (HEAD_DIM, WIDTH),
                  "self_attn.v_proj": (HEAD_DIM, WIDTH), "self_attn.o_proj": (WIDTH, HEADS * HEAD_DIM),
                  "mlp.gate_proj": (128, WIDTH), "mlp.up_proj": (128, WIDTH), "mlp.down_proj": (WIDTH, 128)}
        for name, shape in shapes.items():
            params[f"{base}.{name}.weight"] = rng.normal(0, 0.15, shape)
    return {name: value.astype(np.float32) for name, value in params.items()}


def test_layer_ids_and_hook_parts_index_the_first_layer_of_each_graph():
    vla = _vla(layers_per_graph=2)
    expert_ids = [layer for layer in vla.get_layer_ids() if layer.part == "action_expert"]
    assert expert_ids == [LayerID("action_expert", 0), LayerID("action_expert", 2)]
    assert _encode_layer_id(expert_ids[1]) == {"is_group": False, "part": "ACTION_EXPERT", "index": 2,
                                               "expert_idx": -1}
    parts = {layer.part for layer in vla.get_layer_ids()}
    assert parts == {"group_pre", "group_post", "group_cache", "vision", "action_expert"}
    # pi0.5 reads only K/V: no post graph after the last prefix layer, one prefix group.
    assert LayerID("group_post", LAYERS - 1) not in vla.get_layer_ids()
    assert [layer for layer in vla.get_layer_ids() if layer.part == "group_cache"] == [LayerID("group_cache", 0)]
    encoded = {part: _encode_layer_id(LayerID(part, 4))["part"] for part in
               ("action_expert", "context_layer", "kv_producer", "state_encoder", "action_encoder",
                "dit_block", "action_decoder")}
    assert encoded == {"action_expert": "ACTION_EXPERT", "context_layer": "CONTEXT_LAYER",
                       "kv_producer": "KV_PRODUCER", "state_encoder": "STATE_ENCODER",
                       "action_encoder": "ACTION_ENCODER", "dit_block": "DIT_BLOCK",
                       "action_decoder": "ACTION_DECODER"}
    properties = model_properties(vla)
    assert properties["model_type"] == "vla-tiny"
    assert properties["num_hidden_layers"] == LAYERS
    assert properties["part_layers"] == {"ACTION_EXPERT": [[0, 2], [2, 3]]}


def test_prefix_backbone_takes_the_mask_as_an_input():
    vla = _vla()
    assert vla.backbone.attention_mask_input
    assert vla.backbone.pipeline_cfg.input_token_group_offsets == [0]
    assert vla.backbone.pipeline_cfg.max_num_tokens == 136  # 128 + horizon 5, aligned to 8
    assert "attention_mask_input" not in json.dumps(asdict(vla.backbone))
    assert not vla.expert.attention_mask_input


def test_configuration_rejects_unusable_settings():
    vla = _vla()
    with pytest.raises(ValueError, match="layers_per_graph"):
        ExpertHeadConfig(**{**vla.head.__dict__, "layers_per_graph": 0})
    with pytest.raises(ValueError, match="compiled for"):
        PrefixConfig(LAYERS, 16, vla.prefix.segments)
    vla.backbone.pipeline_cfg.set_quantize_kv_cache(True)
    with pytest.raises(ValueError, match="BF16 K/V"):
        VlaConfig(**{**vla.__dict__})


def _head_dim_tables(inputs: dict) -> dict:
    """The inputs with the split-half RoPE tables laid out head_dim-wide, as the expert graphs take them."""
    out = dict(inputs)
    for real, imag in (("freq_real", "freq_imag"), ("freq_cross_real", "freq_cross_imag")):
        if real in out:
            out[real], out[imag] = expand_rope_tables(out[real], out[imag], HEAD_DIM)
    return out


@pytest.mark.parametrize("layers_per_graph", [LAYERS, 2])
def test_expert_graph_matches_reference(layers_per_graph):
    rng = np.random.default_rng(0)
    vla = _vla(layers_per_graph)
    params = _expert_params(rng)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    pad = np.zeros(vla.prefix.tokens, bool)
    pad[: vla.prefix.rows] = prefix_pad(vla.prefix.segments, language_tokens=7)
    angles = expert_positions(pad, HORIZON, "joint")[:, None] * (
        1.0 / 10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))[None, :]
    hidden = None
    for first, end in vla.head.graph_layers():
        part = ActionExpertModel(vla.expert, f"tiny_l{first}", hf_model=hf, vla=vla, first=first, end=end)
        begin, stop = adarms_rows(first, end, LAYERS)
        inputs = {}
        for name, shape in part.input_specs().items():
            if name == "adarms":
                table = rng.normal(0, 0.2, (stop - begin, 3 * WIDTH))
                table[:, :WIDTH] += 1.0
                inputs[name] = table[None, None].astype(np.float32)
            elif name == "freq_real":
                inputs[name] = np.cos(angles)[None, None].astype(np.float32)
            elif name == "freq_imag":
                inputs[name] = np.sin(angles)[None, None].astype(np.float32)
            elif name == "attn_mask":
                inputs[name] = additive_mask(expert_mask(pad, HORIZON, "joint", "bidirectional"))[None, None]
            elif name == "hidden":
                inputs[name] = hidden.astype(np.float32)[None, None]
            else:
                inputs[name] = rng.standard_normal(shape).astype(np.float32)
        got = part.build_graph(quantizable=True).run(**_head_dim_tables(inputs))[0][0, 0]
        want = expert_reference(params, vla, first, end, inputs)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
        hidden = got
        kv_inputs = [name for name in inputs if name.startswith("cached_")]
        assert kv_inputs == [f"cached_{kind}_l{i}" for i in range(first, end) for kind in ("keys", "values")]
        assert part.inputs()[f"cached_keys_l{first}"][1] == f"backbone:cache_key_l{first}"
        assert part.inputs()["attn_mask"][1] == "mask:joint"
        assert part.inputs()["freq_real"][1] == "backbone:global_freq_real" and part.begins()["freq_real"] == "prefix_valid"
    assert part.outputs() == {"velocity": "buffer:velocity"}


def test_expert_kv_inputs_use_the_backbone_cache_layout():
    vla = _vla()
    part = expert_head_parts(vla, "tiny")[0]
    assert part.layer_id == LayerID("action_expert", 0) and part.PHASE == "step"
    params = part.get_mla_input_tessellate_params()
    names = list(part.input_specs())
    assert sorted(names[i] for i in params) == sorted(n for n in names if n.startswith("cached_"))
    assert {tuple(p.dram_shape) for p in params.values()} == {(1, 1, 136, HEAD_DIM)}


def _resolver(monkeypatch, bits: dict[str, int | None], extra: tuple[str, ...] = ()):
    """An object with what ActionModel.resolve_precisions reads, over stored weights of these bits
    (plus quantized linears ``extra`` that no graph compiles)."""
    import sima_lmm.model.action.action_model as action_model

    monkeypatch.setattr(action_model, "stored_weight_bits", lambda hf, module: bits[module])
    stored = [m for m, b in bits.items() if b] + list(extra)
    return SimpleNamespace(
        hf_model=SimpleNamespace(is_compressed_tensors_model=lambda: True, stored_names={},
                                 weight_map={f"{m}.weight_packed": "model.safetensors" for m in stored}),
        part_linears=lambda layer_id: list(bits),
        family=SimpleNamespace(folded_linears=lambda: ["folded"]),
    )


def test_pre_quantized_checkpoint_sets_precisions_and_refuses_conflicts(monkeypatch):
    layer = LayerID("action_expert", 0)
    model = _resolver(monkeypatch, {"a": 4, "b": 4})
    resolved = ActionModel.resolve_precisions(model, {"precision": {layer: FileGenPrecision.BF16}}, from_hook=False)
    assert resolved["precision"][layer] == FileGenPrecision.A_BF16_W_INT4
    with pytest.raises(ValueError, match="asks for A_BF16_W_INT8, but the pre-quantized checkpoint stores"):
        ActionModel.resolve_precisions(model, {"precision": {layer: FileGenPrecision.A_BF16_W_INT8}}, from_hook=True)
    model = _resolver(monkeypatch, {"a": 4, "b": 8})
    with pytest.raises(ValueError, match="mixes weight precisions"):
        ActionModel.resolve_precisions(model, {"precision": {layer: FileGenPrecision.BF16}}, from_hook=False)


def test_expert_step_tables_split_by_graph():
    vla = _vla(layers_per_graph=2)
    table = np.arange(4 * (2 * LAYERS + 1) * 3, dtype=np.float32).reshape(4, 2 * LAYERS + 1, 3)
    split = expert_step_tables(vla.head, {"adarms": table})
    assert sorted(split) == ["adarms_l0", "adarms_l2"]
    np.testing.assert_array_equal(split["adarms_l0"], table[:, 0:4])
    np.testing.assert_array_equal(split["adarms_l2"], table[:, 4:7])
    with pytest.raises(ValueError, match="no step table named"):
        expert_step_tables(vla.head, {"time_bias": table})
    concat = ExpertHeadConfig(**{**vla.head.__dict__, "conditioning": "concat_mlp"})
    bias = np.ones((4, WIDTH), np.float32)
    assert list(expert_step_tables(concat, {"time_bias": bias})) == ["time_bias"]
    with pytest.raises(ValueError, match="no step table named"):
        expert_step_tables(concat, {"adarms": table})


def test_llima_versions_come_from_the_compiling_tree():
    import sima_lmm
    from sima_lmm.utils import llima_versions

    root = Path(sima_lmm.__file__).parent
    versions = llima_versions()
    if (root / "VERSION").is_file():
        assert versions["llima"].count(".") >= 2
    else:
        manifest = json.loads((root.parent / "deps" / "manifest.json").read_text())
        assert versions == {"llima": manifest["package-version"], "platform": manifest["platform-version"]}


def test_float_reference_expert_matches_the_graph_reference():
    from sima_lmm.model.action.pi05_reference import Pi05Reference

    rng = np.random.default_rng(1)
    vla = _vla()
    params = _expert_params(rng)
    table = rng.normal(0, 0.2, (2, 2 * LAYERS + 1, 3 * WIDTH))
    table[..., :WIDTH] += 1.0
    reference = Pi05Reference(vla, params.__getitem__, {"adarms": table.astype(np.float32)})
    pad = np.zeros(vla.prefix.tokens, bool)
    pad[: vla.prefix.rows] = prefix_pad(vla.prefix.segments, language_tokens=5)
    caches = {f"cache_{kind}_l{i}": rng.standard_normal((1, vla.prefix.tokens, HEAD_DIM)).astype(np.float32)
              for i in range(LAYERS) for kind in ("key", "val")}
    x = rng.standard_normal((HORIZON, LANES)).astype(np.float32)
    angles = expert_positions(pad, HORIZON, "joint")[:, None] * (
        1.0 / 10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))[None, :]
    inputs = {"actions": x[None, None], "adarms": table[1][None, None],
              "freq_real": np.cos(angles)[None, None], "freq_imag": np.sin(angles)[None, None],
              "attn_mask": additive_mask(expert_mask(pad, HORIZON, "joint", "bidirectional"))[None, None],
              **{f"cached_{'keys' if kind == 'key' else 'values'}_l{i}": caches[f"cache_{kind}_l{i}"][None]
                 for i in range(LAYERS) for kind in ("key", "val")}}
    np.testing.assert_allclose(reference.velocity(x, 1, caches, pad), expert_reference(params, vla, 0, LAYERS, inputs),
                               rtol=1e-4, atol=1e-4)


def test_root_config_chunk_is_the_contract_action_horizon(tmp_path):
    """A head may denoise a longer chunk than the policy returns (GR00T: 40 vs 16)."""
    devkit, checkpoint = tmp_path / "devkit", tmp_path / "checkpoint"
    devkit.mkdir()
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (devkit / "policy_contract.json").write_text(json.dumps({
        "cameras": [{"key": "observation.images.front", "height": 64, "width": 64}],
        "state": {"key": "observation.state", "size": 6},
        "actions": {"key": "action", "size": 6, "horizon": 16},
    }))
    model = SimpleNamespace(sima_devkit_path=devkit, checkpoint=checkpoint, policy={},
                            options=SimpleNamespace(dataset=None),
                            cfg=SimpleNamespace(head=SimpleNamespace(horizon=40), source_type=""))
    document = ActionModel._root_config(model)
    assert document["chunk_size"] == document["n_action_steps"] == 16
    assert document["input_features"]["observation.images.front"]["shape"] == [3, 64, 64]
    contract = json.loads((devkit / "policy_contract.json").read_text())
    contract["cameras"][0].update(source_height=480, source_width=640)
    (devkit / "policy_contract.json").write_text(json.dumps(contract))
    assert ActionModel._root_config(model)["input_features"]["observation.images.front"]["shape"] == [3, 480, 640]
    assert "action_feature_names" not in ActionModel._root_config(model)
    # Without names in the checkpoint, a dataset's action names (the robot section's) are written.
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
             "gripper.pos"]
    (dataset / "meta" / "info.json").write_text(json.dumps(
        {"features": {"action": {"dtype": "float32", "shape": [6], "names": names}}}))
    model.options.dataset = dataset
    assert ActionModel._root_config(model)["action_feature_names"] == names


def test_policy_contract_checks_relative_actions_and_statistics_shapes():
    from sima_lmm.model.action.action_model import check_policy_contract

    contract = {"state": {"size": 3}, "actions": {"size": 2, "horizon": 4},
                "normalization": {"state": {"mode": "mean_std", "mean": [0, 0, 0], "std": [1, 1, 1]},
                                  "action": {"mode": "quantiles", "q01": [[0, 0]] * 4, "q99": [[1, 1]] * 4},
                                  "clip": [-1, 1]}}
    assert check_policy_contract(contract) is contract
    check_policy_contract({**contract, "actions": {**contract["actions"], "relative_state_index": [2, -1]}})
    with pytest.raises(ValueError, match="relative_state_index"):
        check_policy_contract({**contract, "actions": {**contract["actions"], "relative_state_index": [3, -1]}})
    bad = {**contract, "normalization": {**contract["normalization"],
                                         "action": {"mode": "mean_std", "mean": [[0, 0]] * 3, "std": [1, 1]}}}
    with pytest.raises(ValueError, match="normalization.action.mean"):
        check_policy_contract(bad)


def test_prefix_width_and_context_are_aligned_to_8():
    from sima_lmm.model.action.vla_config import align_prefix

    assert [align_prefix(rows) for rows in (712, 177, 1, 8)] == [712, 184, 8, 8]
    vla = _vla()
    assert vla.prefix_context == align_prefix(vla.prefix.tokens + HORIZON)


def test_pre_quantized_linear_outside_the_compiled_graphs_is_refused(monkeypatch):
    layer = LayerID("vision", 0)
    model = _resolver(monkeypatch, {"multi_modal_projector.linear": 8}, extra=("folded",))
    ActionModel.resolve_precisions(model, {"precision": {layer: FileGenPrecision.BF16}}, from_hook=False)
    # A projector stored under another prefix than the vision graph builds lands in no graph.
    model = _resolver(monkeypatch, {"vision.linear": 8}, extra=("model.multi_modal_projector.linear",))
    with pytest.raises(ValueError, match="no compiled graph uses .*model.multi_modal_projector.linear"):
        ActionModel.resolve_precisions(model, {"precision": {layer: FileGenPrecision.BF16}}, from_hook=False)


def test_pre_quantized_paths_need_the_renamed_view():
    from sima_lmm.model.action.checkpoint import stored_weight_bits

    plain = SimpleNamespace(stored_names=None, weight_map={"m.weight_packed": "x"})
    with pytest.raises(ValueError, match="no renamed view"):
        ActionModel.compiled_linears(SimpleNamespace(hf_model=plain, cfg=None))
    with pytest.raises(ValueError, match="no renamed view"):
        stored_weight_bits(plain, "m")


def test_packing_that_pads_columns_is_refused():
    from sima_lmm.model.action.checkpoint import packed_bits

    assert packed_bits("m", [4, 10], [4, 40]) == 8 and packed_bits("m", [4, 5], [4, 40]) == 4
    with pytest.raises(ValueError, match="pads columns"):
        packed_bits("m", [4, 3], [4, 20])  # 20 INT4 codes padded to 24


def test_group_size_must_divide_the_columns():
    from sima_lmm.model.action.checkpoint import float_param

    codes = np.ones((2, 8), np.int8)
    model = SimpleNamespace(load_np_param=lambda name: (np.full((2, 2), 0.5), codes, 4))
    np.testing.assert_array_equal(float_param(model, "w"), np.full((2, 8), 0.5, np.float32))
    model = SimpleNamespace(load_np_param=lambda name: (np.full((2, 3), 0.5), np.ones((2, 10), np.int8), 4))
    with pytest.raises(ValueError, match="group size must divide"):
        float_param(model, "w")


def test_head_protocol_gives_the_context():
    from sima_lmm.model.action.vla_config import prefix_context

    vla = _vla()
    assert vla.head.suffix_rows == vla.head.horizon and vla.head.prefix_kv_layers() == list(range(LAYERS))
    assert vla.prefix_context == prefix_context(vla.prefix.tokens, vla.head)
    cross = ExpertHeadConfig(**{**vla.head.__dict__,
                                "expert_layers": [{"kv_layer": i, "attention": "cross"} for i in range(LAYERS)]})
    assert cross.suffix_rows == 0 and prefix_context(40, cross) == 40


def test_family_and_part_interfaces_are_explicit():
    from sima_lmm.model.action.family import ActionFamily
    from sima_lmm.model.action.head_part import ActionHeadPart

    from dataclasses import dataclass

    from sima_lmm.model.action import pi05

    @dataclass
    class Incomplete(ActionFamily):
        checkpoint: str = ""

    with pytest.raises(TypeError, match="abstract methods .*integrator"):
        Incomplete()
    # A family deriving from a complete one (a dataclass) is constructed, with the defaults.
    complete = type("Complete", (pi05.Pi05,), {})
    assert not getattr(complete, "__abstractmethods__")
    with pytest.raises(TypeError, match="abstract"):
        type("Part", (ActionHeadPart,), {})(cfg=None, model_name="p")


def test_units_refuse_a_port_without_an_element_type(tmp_path, monkeypatch):
    from sima_lmm.host.configuration_helper import default_configuration
    from tests.compilation.helpers.tiny_pi05 import build_model, fake_mpk, write_package

    model = build_model(tmp_path, monkeypatch)
    write_package(model, monkeypatch)
    part = model.head_parts()[-1]
    fake_mpk(part, model.sima_mpk_path / f"{part.model_name}_mpk.tar.gz", sizes=False)
    with pytest.raises(ValueError, match=rf"{part.model_name}: port \w+ has 0 bytes in the MPK"):
        model.write_units(default_configuration(model)["precision"])


def test_bos_needs_a_tokenizer_with_one(tmp_path, monkeypatch):
    import transformers

    from tests.compilation.helpers.tiny_pi05 import build_model

    model = build_model(tmp_path, monkeypatch)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda path: SimpleNamespace(bos_token_id=None)))
    with pytest.raises(ValueError, match="adds a BOS token, but the tokenizer .* has none"):
        model.policy_contract()


def test_horizon_must_be_smaller_than_the_prefix(tmp_path, monkeypatch):
    from tests.compilation.helpers.tiny_pi05 import build_model, write_checkpoint

    write_checkpoint(tmp_path, horizon=600)
    with pytest.raises(ValueError, match=r"The head's horizon \(600 rows\) must be smaller than the prefix"):
        build_model(tmp_path, monkeypatch)


def test_euler_schedule_is_checked():
    assert EulerSchedule(4, t_start=0.0, dt=0.25).times().tolist() == [0.0, 0.25, 0.5, 0.75]
    for steps, start, dt in ((0, 1.0, -0.25), (4, 1.0, 0.0), (4, 1.0, 0.25), (4, 1.5, -0.25)):
        with pytest.raises(ValueError):
            EulerSchedule(steps, t_start=start, dt=dt)


def test_port_dtype_follows_the_port_kind():
    from sima_lmm.model.action.action_model import _port_dtype

    shape = (1, 1, 40, 132)  # a 264-byte BF16 row: not a multiple of 16 bytes
    assert _port_dtype(40 * 132 * 2, shape, is_input=True) == "bfloat16"   # inputs: the logical tensor
    assert _port_dtype(40 * 136 * 2, shape, is_input=False) == "bfloat16"  # outputs: rows padded to 16 bytes
    assert _port_dtype(40 * 136 * 2, shape, is_input=True) is None
    assert _port_dtype(40 * 132 * 2, shape, is_input=False) is None
    assert _port_dtype(40 * 132, shape, is_input=True) == "int8"
    # An 8-lane BF16 row is 16 bytes, as an 8-lane INT8 row padded: the activation type is taken.
    assert _port_dtype(4 * 16, (1, 1, 4, 8), is_input=False) == "bfloat16"


def test_dataset_camera_size_needs_one_size(tmp_path):
    from sima_lmm.model.action.fixtures import dataset_camera_size

    (tmp_path / "meta").mkdir()
    def info(*cameras):
        features = {key: {"dtype": "video", "shape": shape, "names": names} for key, shape, names in cameras}
        features["observation.state"] = {"dtype": "float32", "shape": [6]}
        (tmp_path / "meta" / "info.json").write_text(json.dumps({"features": features}))

    info(("observation.images.front", [480, 640, 3], ["height", "width", "channels"]),
         ("observation.images.wrist", [3, 480, 640], ["channels", "height", "width"]))
    assert dataset_camera_size(tmp_path) == (480, 640)
    info(("observation.images.front", [480, 640, 3], None), ("observation.images.wrist", [240, 320, 3], None))
    with pytest.raises(ValueError, match="camera_size"):
        dataset_camera_size(tmp_path)


def test_only_families_that_read_the_camera_size_take_it_from_the_dataset(tmp_path, monkeypatch):
    """pi0.5 resizes each camera to its encoder's size: cameras of different sizes are fine. GR00T
    compiles for one camera size, which the dataset must then give."""
    from sima_lmm.model.action.family import ActionCompileOptions
    from sima_lmm.model.action.host_engine import camera_input
    from tests.compilation.helpers.tiny_pi05 import build_model
    from tests.compilation.unit.test_dit_head import _checkpoint

    sizes = {"observation.images.image": (480, 640), "observation.images.wrist": (240, 320)}
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "info.json").write_text(json.dumps({"features": {
        key: {"dtype": "video", "shape": [height, width, 3]} for key, (height, width) in sizes.items()}}))

    model = build_model(tmp_path, monkeypatch, dataset=dataset)
    assert model.options.camera_size is None
    for camera in model.family.policy_contract()["cameras"]:
        if camera["key"] in sizes:
            image = np.zeros((*sizes[camera["key"]], 3), np.uint8)
            assert camera_input(image, camera).shape == (1, camera["height"], camera["width"], 3)

    (tmp_path / "gr00t").mkdir()
    checkpoint, backbone = _checkpoint(tmp_path / "gr00t")
    with pytest.raises(ValueError, match="cameras have different sizes"):
        ActionModel.from_checkpoint(checkpoint, tmp_path / "gr00t" / "out" / "sima_files",
                                    ActionCompileOptions(tokenizer=backbone, dataset=dataset))


def test_units_wait_for_every_head_graph(tmp_path, monkeypatch):
    from sima_lmm.host.configuration_helper import default_configuration
    from tests.compilation.helpers.tiny_pi05 import build_model, write_package

    model = build_model(tmp_path, monkeypatch)
    write_package(model, monkeypatch)
    units = model.sima_devkit_path / "units.json"
    assert units.is_file() and model.package_notice() is None
    precision = default_configuration(model)["precision"]
    parts = model.head_parts()
    kept = [(part, part.mpk_file_name.read_bytes()) for part in parts]
    for part, _ in kept:
        part.mpk_file_name.unlink()
    # Incomplete: the units.json of the earlier build goes, and the notice names what is missing.
    model.write_units(precision)
    assert not units.exists()
    names = ", ".join(part.model_name for part in parts)
    assert model.package_notice() == f"units.json not written: {len(parts)} head graphs have no MPK: {names}"
    # A later partial pass that builds the missing graphs completes the package.
    for part, data in kept:
        part.mpk_file_name.write_bytes(data)
    model.write_units({parts[-1].layer_id: precision[parts[-1].layer_id]})
    assert units.is_file() and model.package_notice() is None


def test_the_compile_ends_with_the_package_notice(capsys):
    from sima_lmm.host.compile_lmm import _gen_model_files
    from sima_lmm.model.base import FileGenMode

    model = SimpleNamespace(model_name="m", gen_files=lambda *args, **kwargs: None,
                            package_notice=lambda: "units.json not written: 1 head graphs have no MPK: x")
    _gen_model_files(model, {"precision": {}}, FileGenMode.MODEL_SDK_COMPILE, None, 1, 0, False,
                     check_selection=False)
    assert capsys.readouterr().out.splitlines()[-1] == "units.json not written: 1 head graphs have no MPK: x"


def test_expert_reads_shared_tables_once(monkeypatch):
    """Tables every layer reads go through ModelGraph.read_once; the graph's inputs keep their names,
    order and shapes, so units.json and the engine's bindings do not change."""
    from sima_lmm.model.model_graph import ModelGraph

    vla = _vla()
    params = _expert_params(np.random.default_rng(0))
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    part = ActionExpertModel(vla.expert, "tiny_l0", hf_model=hf, vla=vla, first=0, end=LAYERS)
    read = []
    original = ModelGraph.read_once
    monkeypatch.setattr(ModelGraph, "read_once", lambda self, data: read.append(data) or original(self, data))
    graph = part.build_graph(quantizable=True)
    by_node = {id(node): name for name, node in graph.inputs.items()}
    assert sorted(by_node[id(node)] for node in read) == ["adarms", "attn_mask", "freq_imag", "freq_real"]
    assert list(graph.inputs) == list(part.input_specs())
    net = graph._finished_net
    assert len(net.input_node_names) == len(part.input_specs())
    assert all(name.endswith(port) or port in name for name, port in zip(net.input_node_names, part.input_specs()))
