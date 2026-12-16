"""The OpenFly action-model family, from a tiny random-weight checkpoint of the published structure."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from sima_lmm.model.action import openfly
from sima_lmm.model.action.checkpoint import canonical_name
from sima_lmm.model.action.conditioning import concat_mlp_fold, euler_times
from sima_lmm.model.action.family import ActionCompileOptions, find_action_family
from sima_lmm.model.action.prefix_layout import SegmentKind
from tests.compilation.helpers.tiny_openfly import SPECIAL_TOKENS, build

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")


def _stored(checkpoint: Path) -> dict[str, np.ndarray]:
    raw = (checkpoint / "model.safetensors").read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + size])
    out = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        blob = raw[8 + size + start:8 + size + end]
        if entry["dtype"] == "BF16":
            values = (np.frombuffer(blob, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            values = np.frombuffer(blob, np.float32)
        out[name] = values.reshape(entry["shape"])
    return out


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return build(tmp_path_factory.mktemp("openfly"))


def _family(checkpoint, environment="env_airsim_18", **options):
    policy = json.loads((checkpoint / "config.json").read_text())
    options.setdefault("camera_size", (896, 896))
    return openfly.OpenFly(checkpoint, policy, ActionCompileOptions(embodiment=environment, **options))


def test_checkpoint_is_found_as_openfly(checkpoint):
    assert find_action_family(checkpoint) == "openfly"
    assert not openfly.matches({"model_type": "openfly", "architectures": ["Other"]})


@pytest.mark.parametrize(("change", "message"), [
    ({"share_linear_attention_state": True}, "share_linear_attention_state"),
    ({"use_action_prefix_conditioning": True}, "use_action_prefix_conditioning"),
    ({"history_size": 4}, "history_size"),
    ({"action_normalization": "shared_physical"}, "action_normalization"),
    ({"use_mam_memory": True, "mam_event_mode": "nms"}, "mam_event_mode 'nms' is not supported"),
])
def test_unsupported_checkpoints_are_refused(checkpoint, change, message):
    policy = {**json.loads((checkpoint / "config.json").read_text()), **change}
    with pytest.raises(ValueError, match=message):
        openfly.OpenFly(checkpoint, policy, ActionCompileOptions(embodiment="env_airsim_18"))


def test_the_environment_is_required_and_named(checkpoint):
    with pytest.raises(ValueError, match="env_airsim_18, env_gs_ecust"):
        _family(checkpoint, environment=None)
    with pytest.raises(ValueError, match="unknown environment 'env_mars'"):
        _family(checkpoint, environment="env_mars")


def test_image_size_follows_the_reference_pixel_budget(checkpoint):
    # The tiny checkpoint's budget is 4,096 pixels: an 896 x 896 frame becomes 64 x 64.
    family = _family(checkpoint)
    assert family.image_size == (64, 64) and family.tokens_per_image == 4
    assert openfly.smart_resize(896, 896, 32, 32768, 65536) == (256, 256)
    assert openfly.smart_resize(480, 640, 32, 32768, 65536) == (192, 288)


def test_whole_frame_prefix_is_eight_delta_chunks(checkpoint):
    # The reference's budget (32,768 to 65,536 pixels) keeps a whole 1920 x 1080 frame's aspect: 192 x 320,
    # 60 image rows. With the memory slot (76 rows), the reference's system text (20 rows) and its fixed
    # language text (8 rows) the prefix is 512 rows.
    policy = {**json.loads((checkpoint / "config.json").read_text()),
              "image_min_pixels": 32768, "image_max_pixels": 65536}
    family = openfly.OpenFly(checkpoint, policy, ActionCompileOptions(embodiment="env_airsim_18",
                                                                       camera_size=(1080, 1920)))
    assert family.image_size == (192, 320) and family.tokens_per_image == 60
    memory, _, image, _ = family.prefix_segments()
    assert openfly.INSTRUCTION_TOKENS == 348
    rows = memory.rows + 20 + image.rows + openfly.INSTRUCTION_TOKENS + 8
    assert rows == 512 == 8 * openfly.PREFIX_DELTA_CHUNK_ROWS


def test_prompt_follows_the_chat_template(checkpoint):
    family = _family(checkpoint)
    before, after = family.prompt_parts
    assert before == f"<|im_start|>system\n{openfly.SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user\n<|vision_start|>"
    assert after == "<|vision_end|>Instruction:{task}; <|history_token|><|im_end|>\n"
    # The history token, <|im_end|> and the newline end the valid rows.
    assert family.readout_from_end == 3


def test_prefix_segments(checkpoint):
    family = _family(checkpoint, max_instruction_tokens=20)  # the generic option; the family keeps its rows
    memory, system, image, language = family.prefix_segments()
    # The memory slot leads: 4 prompt rows and 12 event slots of 6 rows, written by the memory encoder.
    assert (memory.kind, memory.rows, memory.att, memory.key) == (SegmentKind.EMBEDS, 4 + 12 * 6, 1, "memory_encoder")
    text = family.prompt_parts[0]
    specials = sum(text.count(token) * (len(token) - 1) for token in SPECIAL_TOKENS)
    assert system.kind == SegmentKind.CONSTANT and system.rows == len(text.encode()) - specials
    assert system.tokens[0] == 256 and system.tokens[-1] == 256 + SPECIAL_TOKENS.index("<|vision_start|>")
    assert (image.kind, image.rows) == (SegmentKind.IMAGE, 4)
    # One token per byte of "Instruction:; " and of the newline, plus three special tokens.
    fixed = len("Instruction:; ") + 1 + 3
    assert language.kind == SegmentKind.LANGUAGE and language.rows == openfly.INSTRUCTION_TOKENS + fixed
    assert family.prefix_outputs() == ["kv", "hidden"] and family.prefix_layers() == 4
    assert family.prefix_delta_chunk_rows() == openfly.PREFIX_DELTA_CHUNK_ROWS == 64
    policy = {**family.policy, "use_mam_memory": False}
    without = openfly.OpenFly(checkpoint, policy, family.options)
    assert without.prefix_segments() == [system, image, language] and without.memory_encoder is None
    assert canonical_name("mam_memory_encoder.cross_attn.out_norm.weight", without.weight_renames()) is None


def test_memory_encoder_spec_and_contract(checkpoint):
    family = _family(checkpoint)
    spec = family.prefix_writer("memory_encoder")
    assert family.prefix_writer("other") is None
    assert (spec.events, spec.tokens, spec.segment_rows, spec.prompt, spec.rows) == (12, 6, 42, (1, 2, 3, 4), 76)
    assert (spec.anchor_rows, spec.anchor_width, spec.action_dim, spec.heads, spec.layers) == (4, 64, 4, 4, 1)
    assert spec.embedding == "model.language_model.embed_tokens.weight" and not spec.patch_proj
    memory = family.policy_contract(_stored(checkpoint).__getitem__)["memory"]
    assert memory == {"mode": "causal", "window": 240, "tau_action": 0.25, "max_segment": 40, "min_gap": 4,
                      "live_tail": True, "max_events": 12, "tokens_per_event": 6, "max_age": 16,
                      "prompt": [1, 2, 3, 4]}
    renames = family.weight_renames()
    attention = "mam_memory_encoder.cross_attn.layers.0.attn."
    assert canonical_name(attention + "in_proj_weight", renames) == attention + "qkv_proj.weight"
    assert canonical_name(attention + "in_proj_bias", renames) == attention + "qkv_proj.bias"
    assert canonical_name(attention + "out_proj.bias", renames) == attention + "o_proj.bias"
    assert canonical_name("mam_memory_encoder.action_encoder.head.weight", renames) == \
        "mam_memory_encoder.action_encoder.head.weight"
    policy = {key: value for key, value in family.policy.items() if key != "mam_live_tail"}
    with pytest.raises(ValueError, match="no mam_live_tail"):
        openfly.OpenFly(checkpoint, policy, family.options).prefix_segments()


def test_head_config_and_integrator(checkpoint):
    family = _family(checkpoint)
    head = family.head_config(None)
    assert head["expert_layers"] == [{"attention": "suffix"}] * 3 + [{"kv_layer": 3, "attention": "joint"}]
    assert (head["horizon"], head["action_dim"], head["action_lanes"], head["suffix_state_lanes"]) == (12, 4, 4, 4)
    assert head["conditioning"] == "concat_mlp" and head["layers_per_graph"] == 4
    assert family.integrator().to_json() == {"method": "euler", "num_steps": 1, "t_start": 1.0, "dt": -1.0}
    assert _family(checkpoint, num_steps=5).integrator().dt == -0.2


@pytest.mark.parametrize(("stored", "canonical"), [
    ("qwen3_5_with_expert.vlm_backbone.model.language_model.layers.0.linear_attn.A_log",
     "model.language_model.layers.0.linear_attn.A_log"),
    ("qwen3_5_with_expert.vlm_backbone.model.visual.merger.linear_fc2.bias", "model.visual.merger.linear_fc2.bias"),
    ("qwen3_5_with_expert.expert.layers.3.self_attn.q_proj.weight", "action_expert.layers.3.self_attn.q_proj.weight"),
    ("qwen3_5_with_expert.expert.norm.weight", "action_expert.norm.weight"),
    ("qwen3_5_with_expert.expert.state_proj.weight", "state_proj.weight"),
    ("qwen3_5_with_expert.expert.action_time_mlp_in.bias", "action_time_mlp_in.bias"),
    ("qwen3_5_with_expert.expert.router_head.classifier.weight", None),
    ("motion_prior.prediction_head.trunk.0.weight", "source_prior.prediction_head.trunk.0.weight"),
    ("motion_prior.noise_cholesky", None),
    ("mam_memory_encoder.empty_kv_token", None),
])
def test_weight_renames(stored, canonical):
    assert canonical_name(stored, openfly.WEIGHT_RENAMES) == canonical


def test_weight_shapes_follow_the_layer_kinds(checkpoint):
    family = _family(checkpoint)
    shapes = {}
    for name, value in _stored(checkpoint).items():
        canonical = canonical_name(name, family.weight_renames())
        if canonical:
            shapes[canonical] = value.shape
    family.check_weight_shapes(shapes)
    del shapes["action_expert.layers.3.self_attn.q_proj.weight"]
    with pytest.raises(ValueError, match="layer 3 is full_attention"):
        family.check_weight_shapes(shapes)


def test_step_table_is_the_time_term_of_the_concat_mlp(checkpoint):
    stored = _stored(checkpoint)
    family = _family(checkpoint)
    load = {canonical_name(k, family.weight_renames()): v for k, v in stored.items()}.__getitem__
    _, expected = concat_mlp_fold(load("action_in_proj.weight"), load("action_in_proj.bias"),
                                  load("action_time_mlp_in.weight"), load("action_time_mlp_in.bias"),
                                  euler_times(1, 1.0, -1.0), 4e-3, 4.0)
    np.testing.assert_array_equal(family.step_tables(load)["time_bias"], expected)


def test_flow_source_and_normalization_come_from_the_checkpoint(checkpoint):
    stored = _stored(checkpoint)
    family = _family(checkpoint, environment="env_gs_ecust")
    source = family.flow_source_tables(stored.__getitem__)
    assert source["type"] == "template_mixture" and source["components"] == 4 and source["noise_scale"] == 0.25
    np.testing.assert_array_equal(source["tables"]["length_scale"], stored["motion_prior.length_scale"][1])
    assert source["tables"]["noise_cholesky"].shape == (4, 36, 36)
    norm = family.normalization(stored.__getitem__)
    assert norm["action"]["min"][3] == 0.0 and norm["action"]["max"][3] == 1.0
    # The Gaussian-splatting scenes hold z at 0: no range on that lane of state and actions.
    assert norm["action"]["no_range"] == [False, False, True, False]
    assert norm["state"]["no_range"] == [False, False, True, False]
    assert norm["state"]["min"] == openfly.STATE_STATISTICS["env_gs_ecust"]["min"]


def test_action_bounds_must_match_the_reference_table(checkpoint):
    stored = dict(_stored(checkpoint))
    stored["motion_prior.action_max"] = stored["motion_prior.action_max"] + 0.5
    with pytest.raises(ValueError, match="differs from the reference's table"):
        _family(checkpoint).flow_source_tables(stored.__getitem__)


def test_policy_contract(checkpoint):
    family = _family(checkpoint)
    contract = family.policy_contract(_stored(checkpoint).__getitem__)
    assert contract["environment"] == "env_airsim_18"
    camera, = contract["cameras"]
    assert (camera["height"], camera["width"], camera["patchify"]) == (64, 64, "qwen")
    assert contract["actions"]["stop"] == {"lane": 3, "threshold": 0.7, "zero_lanes": [0, 1, 2]}
    assert contract["instruction"]["template"].endswith("; <|history_token|><|im_end|>\n")
    assert contract["instruction"]["max_tokens"] == family.prefix_segments()[-1].rows
    assert contract["state"] == {"key": "observation.state", "size": 4, "padded_size": 4}


def test_float_reference_is_built_from_the_family(checkpoint):
    stored = _stored(checkpoint)
    family = _family(checkpoint)
    load = {canonical_name(k, family.weight_renames()): v for k, v in stored.items()}.__getitem__
    reference = family.float_reference(None, load)
    logits, coefficients = reference.prior(np.ones(64, np.float32), np.zeros(4, np.float32))
    assert logits.shape == (4,) and coefficients.shape == (4, 2)


def test_flow_source_and_prior_spec_match_the_reference(checkpoint):
    from sima_lmm.model.action.conditioning import SOURCE_COEFFICIENTS, SOURCE_LOGITS, flow_start
    from sima_lmm.model.action.source_prior import source_prior_reference

    stored = _stored(checkpoint)
    family = _family(checkpoint)
    load = {canonical_name(k, family.weight_renames()): v for k, v in stored.items() if
            canonical_name(k, family.weight_renames())}.__getitem__
    spec = family.source_prior()
    assert spec.readout == 3 and spec.final_norm == "model.language_model.norm" and spec.trunk_constant[0] == 64
    source = family.flow_source()
    assert source.components == 4 and source.horizon == 12
    rng = np.random.default_rng(0)
    hidden = rng.standard_normal((10, 64)).astype(np.float32)
    valid = np.r_[np.ones(8, bool), np.zeros(2, bool)]
    state = rng.uniform(-1, 1, 4).astype(np.float32)
    reference = family.float_reference(None, load)
    ours = reference.source({"last_hidden": hidden}, valid, state)
    # The prior reads after Qwen3.5's final RMSNorm: weights with the (1 + w) convention.
    eps = float(family.text_config["rms_norm_eps"])
    logits, coefficients = source_prior_reference(load, spec, hidden[5], state, rms_epsilon=eps, rms_offset=1.0)
    np.testing.assert_allclose(ours[SOURCE_LOGITS], logits, rtol=0, atol=1e-5)
    np.testing.assert_allclose(ours[SOURCE_COEFFICIENTS], coefficients, rtol=0, atol=1e-5)
    eps = rng.standard_normal((12, 4)).astype(np.float32)
    x0 = flow_start(source, ours, eps)
    assert x0.shape == (12, 4) and np.isfinite(x0).all()
    np.testing.assert_array_equal(x0[:, 3], eps[:, 3])


@pytest.mark.parametrize("environment", ["env_airsim_18", "env_gs_ecust"])
def test_host_actions_follow_the_reference_decode(checkpoint, environment):
    """The reference's normalized chunk is x0 + dt * v, not clipped (policy.py returns it as is);
    its robot actions clamp to [-1, 1], de-normalize with the environment's min/max (a lane with
    max == min gives min), then zero x, y, z where the stop lane, in robot units, is above 0.7.
    The host step gives the same robot actions and the clipped normalized chunk."""
    from sima_lmm.model.action.host_engine import PolicyContract

    family = _family(checkpoint, environment=environment)
    stored = _stored(checkpoint)
    policy = PolicyContract.__new__(PolicyContract)
    policy.document = {"normalization": family.normalization(stored.__getitem__),
                       "actions": family.policy_contract(stored.__getitem__)["actions"]}
    rng = np.random.default_rng(3)
    x0, velocity = rng.standard_normal((2, 12, 4)).astype(np.float32) * 1.5
    normalized = x0 + np.float32(-1.0) * velocity  # one Euler step from t = 1 to 0
    normalized[0, 3], normalized[1, 3] = 3.0, -3.0  # one certain stop row, one certain non-stop row
    statistics = openfly.ACTION_STATISTICS[environment]
    low, high = np.asarray(statistics["min"], np.float32), np.asarray(statistics["max"], np.float32)
    want = (np.clip(normalized, -1, 1) + 1) / 2 * (high - low) + low
    stop = want[:, 3] > 0.7
    want[stop, :3] = 0
    got, got_normalized = policy.actions(normalized)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(got[:, 3] > 0.7, stop)
    assert stop[0] and not stop[1]
    np.testing.assert_array_equal(got_normalized, np.clip(normalized, -1, 1))


@pytest.mark.parametrize("events", [0, 1, 3, 12])
def test_the_padded_memory_slot_equals_the_compacted_sequence(checkpoint, tmp_path, events):
    """A request with n events in the compiled layout (the slot's rows before its block masked, in
    front of the mixed layers; trailing padding) gives, on its valid rows, what the reference
    gives for the compacted sequence the published policy runs; its multimodal positions are the
    compacted sequence's and the next position follows the last valid row."""
    from sima_lmm.model.action.action_model import ActionModel
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.host_engine import assemble_prefix, mrope_layout, valid_row_ids
    from sima_lmm.model.action.memory_encoder import MemoryEvent, memory_inputs, prompt_embedding

    options = ActionCompileOptions(embodiment="env_airsim_18", camera_size=(64, 64), max_instruction_tokens=64)
    model = ActionModel.from_checkpoint(checkpoint, tmp_path / "sima_files", options)
    cfg, spec = model.cfg, model.family.memory_encoder
    load = lambda name: float_param(model.hf_model, name)  # noqa: E731
    reference = model.family.float_reference(cfg, load)
    assert cfg.prefix.segments[0].kind == SegmentKind.EMBEDS and cfg.prefix.tokens % 32 == 0
    rng = np.random.default_rng(events)
    width = int(model.family.text_config["hidden_size"])
    found = [MemoryEvent(rng.uniform(-1, 1, (int(rng.integers(1, 42)), 4)),
                         rng.normal(0, 1, (spec.anchor_rows, width)), rng.normal(0, 1, (spec.anchor_rows, width)))
             for _ in range(events)]
    ages = load(f"{spec.segment}.age_embedding.weight")
    inputs = memory_inputs(spec, found, ages, prompt_embedding(load, spec))
    slot = reference.embeds("memory_encoder", inputs)
    tokens = rng.integers(0, 256, 30)
    image = rng.normal(0, 1, (spec.anchor_rows, width)).astype(np.float32)
    hidden, pad, _ = assemble_prefix(cfg, set(), lambda key: image, reference.embed(tokens), {0: slot},
                                     constant_rows=lambda ids: reference.embed(np.asarray(ids)),
                                     embeds_valid={"memory_encoder": spec.valid_rows(events)})
    first = int(np.flatnonzero(pad)[0])
    assert first == spec.rows - spec.valid_rows(events) and pad[first:first + int(pad.sum())].all()
    if events:
        np.testing.assert_array_equal(hidden[first:first + spec.prompt_rows], prompt_embedding(load, spec))
    ids, grids = valid_row_ids(cfg, pad, tokens, -1)
    positions = reference.mrope_positions(np.asarray(ids), -1, (grids[0][1] // 2, grids[0][2] // 2))
    real, imag, next_position = mrope_layout(cfg, pad, tokens)
    assert next_position == int(positions.max()) + 1
    np.testing.assert_allclose(real[first], 1.0)
    np.testing.assert_allclose(imag[first], 0.0)
    assert not real[~pad].any()
    compact = reference.prefix(hidden[pad], np.ones(int(pad.sum()), bool), positions)
    spread = np.zeros((3, pad.size), np.int64)
    spread[:, pad] = positions
    padded = reference.prefix(hidden, pad, spread)
    np.testing.assert_allclose(padded["last_hidden"][pad], compact["last_hidden"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(padded["cache_key_l3"][:, pad], compact["cache_key_l3"], rtol=1e-4, atol=1e-4)


def test_the_head_reads_the_rope_rows_of_the_suffix_positions(checkpoint, tmp_path):
    """The joint expert layers' RoPE rows, read at prefix_next_position from the prefix's table, equal
    Transformers' multimodal RoPE for the suffix positions after a prefix with an image (positions
    [3, T]: the text continues on the three axes from the position after the last valid row). A
    per-axis [3, T, ..] table is refused, never read across its axes."""
    from dataclasses import asdict

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from sima_lmm.model.action.action_model import ActionModel
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.host_engine import HostActionModel, _RunState, assemble_prefix, mrope_layout
    from sima_lmm.model.action.vla_config import Bind
    from sima_lmm.utils import calc_freq_real_imag, expand_rope_tables

    options = ActionCompileOptions(embodiment="env_airsim_18", camera_size=(64, 64), max_instruction_tokens=64)
    model = ActionModel.from_checkpoint(checkpoint, tmp_path / "sima_files", options)
    cfg = model.cfg
    reference = model.family.float_reference(cfg, lambda name: float_param(model.hf_model, name))
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 256, 30)
    width = int(model.family.text_config["hidden_size"])
    spec = model.family.memory_encoder
    image = lambda key: rng.normal(0, 1, (spec.anchor_rows, width)).astype(np.float32)  # noqa: E731
    slot = np.zeros((spec.rows, width), np.float32)
    _, pad, _ = assemble_prefix(cfg, set(), image, reference.embed(tokens), {0: slot},
                                constant_rows=lambda ids: reference.embed(np.asarray(ids)),
                                embeds_valid={"memory_encoder": spec.valid_rows(0)})
    _, _, next_position = mrope_layout(cfg, pad, tokens)
    assert next_position < int(pad.sum())  # the image's grid positions: below the valid row count
    rope = cfg.backbone.lm_cfg.rope_cfg
    table_rows = cfg.backbone.pipeline_cfg.max_num_tokens
    real, imag = calc_freq_real_imag(table_rows, "default", rope.rope_theta,
                                     rope.get_rope_dimension_count("full_attention"),
                                     cfg.backbone.lm_cfg.attn_cfg.head_dim, asdict(rope.rope_scaling), 0)
    tables = {"global_freq_real": real[0, 0], "global_freq_imag": imag[0, 0]}
    state = _RunState(inputs={}, tables={}, backbone={**tables, Bind.BEGIN_PREFIX_NEXT_POSITION: next_position},
                      pad=pad)
    part = next(part for part in model.head_parts() if part.begins().get("freq_real"))
    assert part.begins()["freq_real"] == Bind.BEGIN_PREFIX_NEXT_POSITION
    host = HostActionModel.__new__(HostActionModel)
    shape, bind = part.inputs()["freq_real"]
    got_real = host._port_value(part, "freq_real", shape, bind, state)[0, 0]
    shape, bind = part.inputs()["freq_imag"]
    got_imag = host._port_value(part, "freq_imag", shape, bind, state)[0, 0]

    expert = json.loads((checkpoint / "config.json").read_text())["expert_config"]
    config = transformers.Qwen3_5TextConfig(**{k: v for k, v in expert.items() if k != "model_type"})
    rows = got_real.shape[0]
    positions = torch.arange(next_position, next_position + rows)[None].expand(3, 1, -1)
    with torch.no_grad():
        cos, sin = modeling.Qwen3_5TextRotaryEmbedding(config)(torch.zeros(1, rows, 1), positions)
    # The rows are head_dim wide (ModelGraph.rope): Transformers' rotated pairs, then cos 1 and sin 0.
    rotated = rope.get_rope_dimension_count("full_attention")
    want_real, want_imag = expand_rope_tables(cos[0, :, : rotated // 2].numpy(), sin[0, :, : rotated // 2].numpy(),
                                              cfg.backbone.lm_cfg.attn_cfg.head_dim, rotated)
    assert got_real.shape == want_real.shape
    np.testing.assert_allclose(got_real, want_real, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_imag, want_imag, rtol=1e-5, atol=1e-5)

    # A per-axis table short enough that flattening it would read the next axis's first rows.
    axes = np.stack([real[0, 0, :next_position + 2]] * 3)
    state.backbone["global_freq_real"] = axes
    shape, bind = part.inputs()["freq_real"]
    with pytest.raises(ValueError, match="one row axis"):
        host._port_value(part, "freq_real", shape, bind, state)
