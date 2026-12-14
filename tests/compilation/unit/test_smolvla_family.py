"""The SmolVLA action-model family, from synthetic LeRobot checkpoint and backbone directories."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.model.action import smolvla
from sima_lmm.model.action.action_model import ActionModel
from sima_lmm.model.action.checkpoint import canonical_name
from sima_lmm.model.action.conditioning import concat_mlp_fold, euler_times
from sima_lmm.model.action.family import ActionCompileOptions, find_action_family
from sima_lmm.model.action.heads import head_type
from sima_lmm.model.action.prefix_layout import ExpertAttention, SegmentKind

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def _camera(size=256):
    return {"type": "VISUAL", "shape": [3, size, size]}


# Field values of the public lerobot/smolvla_base config.json.
POLICY = {
    "type": "smolvla",
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.camera1": _camera(),
        "observation.images.camera2": _camera(),
        "observation.images.camera3": _camera(),
    },
    "output_features": {"action": {"type": "ACTION", "shape": [6]}},
    "chunk_size": 50, "n_action_steps": 50, "max_state_dim": 32, "max_action_dim": 32,
    "resize_imgs_with_padding": [512, 512], "empty_cameras": 0, "tokenizer_max_length": 48,
    "num_steps": 10, "vlm_model_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "add_image_special_tokens": False, "attention_mode": "cross_attn", "prefix_length": 0,
    "pad_language_to": "max_length", "num_expert_layers": 0, "num_vlm_layers": 16,
    "self_attn_every_n_layers": 2, "expert_width_multiplier": 0.75, "min_period": 0.004, "max_period": 4.0,
}

# The SmolVLM2-500M-Video-Instruct config.json fields SmolVLA depends on (its vision
# config omits the tower's depth, as the published file does).
VLM = {
    "model_type": "smolvlm", "architectures": ["SmolVLMForConditionalGeneration"], "scale_factor": 4,
    "vocab_size": 49280, "dtype": "float32",
    "text_config": {"model_type": "llama", "hidden_size": 960, "intermediate_size": 2560,
                    "num_attention_heads": 15, "num_key_value_heads": 5, "head_dim": 64,
                    "num_hidden_layers": 32, "rope_theta": 100000, "rms_norm_eps": 1e-5,
                    "vocab_size": 49280, "max_position_embeddings": 8192},
    "vision_config": {"model_type": "smolvlm_vision", "hidden_size": 768, "image_size": 512,
                      "num_attention_heads": 12, "patch_size": 16},
}

NORM_MAP = {"VISUAL": "IDENTITY", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"}


def _policy(**changes):
    policy = copy.deepcopy(POLICY)
    policy.update(changes)
    return policy


def _so101(**changes):
    """A fine-tuned SO-101 checkpoint: two cameras and one empty slot."""
    features = {key: value for key, value in POLICY["input_features"].items() if key != "observation.images.camera3"}
    return _policy(**{"input_features": features, "empty_cameras": 1, **changes})


@pytest.fixture
def backbone(tmp_path):
    directory = tmp_path / "backbone"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(VLM))
    (directory / "tokenizer.json").write_text(json.dumps({"added_tokens": [
        {"id": 49152, "content": "<global-img>"}, {"id": 49189, "content": "<fake_token_around_image>"},
        {"id": 2, "content": "<|im_end|>"},
    ]}))
    (directory / "tokenizer_config.json").write_text(json.dumps({"truncation_side": "left"}))
    return directory


@pytest.fixture
def checkpoint(tmp_path):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(_policy()))
    (directory / "policy_preprocessor.json").write_text(json.dumps({"name": "policy_preprocessor", "steps": [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {"registry_name": "to_batch_processor", "config": {}},
        {"registry_name": "smolvla_new_line_processor", "config": {}},
        {"registry_name": "tokenizer_processor", "config": {
            "max_length": 48, "task_key": "task", "padding_side": "right", "padding": "max_length",
            "truncation": True, "tokenizer_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"}},
        {"registry_name": "device_processor", "config": {"device": "cuda"}},
        {"registry_name": "normalizer_processor", "config": {"eps": 1e-8, "norm_map": NORM_MAP},
         "state_file": "policy_preprocessor_step_5_normalizer_processor.safetensors"},
    ]}))
    (directory / "policy_postprocessor.json").write_text(json.dumps({"name": "policy_postprocessor", "steps": [
        {"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8, "norm_map": NORM_MAP},
         "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors"},
        {"registry_name": "device_processor", "config": {"device": "cpu"}},
    ]}))
    stats = {"observation.state.mean": np.arange(6, dtype=np.float32), "observation.state.std": np.ones(6, np.float32),
             "action.mean": np.full(6, 0.5, np.float32), "action.std": np.full(6, 2.0, np.float32)}
    save_file(stats, str(directory / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    save_file(stats, str(directory / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    return directory


def _family(policy=None, backbone=None, checkpoint=Path("checkpoint"), **options):
    return smolvla.SmolVla(checkpoint=checkpoint, policy=policy or _policy(), vlm=VLM, backbone=backbone,
                           options=ActionCompileOptions(**options))


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (_policy(), 3 * 64 + 48 + 1),
        # The empty camera slot is masked in every request and not compiled.
        (_so101(), 2 * 64 + 48 + 1),
        (_so101(tokenizer_max_length=32), 2 * 64 + 32 + 1),
    ],
)
def test_prefix_length_follows_config(policy, expected):
    family = _family(policy)
    assert family.tokens_per_image == 64
    assert family.prefix_tokens == expected


def test_prefix_segments_of_the_so101_checkpoint():
    segments = _family(_so101()).prefix_segments()
    assert [(s.kind, s.key, s.rows, s.att) for s in segments] == [
        (SegmentKind.IMAGE, "observation.images.camera1", 64, 0),
        (SegmentKind.IMAGE, "observation.images.camera2", 64, 0),
        (SegmentKind.LANGUAGE, "observation.language", 48, 0),
        (SegmentKind.STATE, "observation.state", 1, 1),
    ]
    assert _family().prefix_embedding_scales() == {"image": math.sqrt(960), "language": math.sqrt(960)}


def test_saved_empty_camera_features_are_not_counted_twice():
    features = {**_so101()["input_features"], "observation.images.empty_camera_0": _camera(480)}
    assert _family(_so101(input_features=features)).prefix_tokens == 177


def test_image_special_tokens_are_refused():
    # Their constant rows would come from the embedding table, which carries the folded scale.
    with pytest.raises(ValueError, match="add_image_special_tokens"):
        _family(_policy(add_image_special_tokens=True))


def test_backbone_config_keeps_num_vlm_layers_and_smolvla_rope_base():
    family = _family()
    config = family.backbone_hf_config()
    assert config["text_config"]["num_hidden_layers"] == 16
    assert VLM["text_config"]["num_hidden_layers"] == 32  # the source is not modified
    backbone = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("smolvla"), config)
    assert backbone.model_type == "vlm-smolvlm"
    assert backbone.lm_cfg.num_hidden_layers == family.prefix_layers() == 16
    assert backbone.lm_cfg.rope_cfg.rope_theta == 10000.0
    assert backbone.vm_cfg.num_hidden_layers == 12  # Transformers' default depth
    assert backbone.mm_cfg.mm_tokens_per_image == family.tokens_per_image


def test_expert_config_and_layer_kinds():
    family = _family()
    expert = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("action_expert"), family.expert_hf_config())
    assert (expert.lm_cfg.hidden_size, expert.lm_cfg.num_hidden_layers) == (720, 16)
    assert expert.lm_cfg.attn_cfg.num_attention_heads == 15 and expert.lm_cfg.attn_cfg.head_dim == 64
    assert expert.lm_cfg.rope_cfg.rope_theta == 10000.0
    assert family.expert_hf_config()["intermediate_size"] == 2048
    layers = family.expert_layers()
    assert [layer["kv_layer"] for layer in layers] == list(range(16))
    assert [layer["attention"] for layer in layers] == [ExpertAttention.JOINT, ExpertAttention.CROSS] * 8


def test_fewer_expert_layers_read_every_other_backbone_layer():
    layers = _family(_policy(num_expert_layers=8, self_attn_every_n_layers=4)).expert_layers()
    assert [layer["kv_layer"] for layer in layers] == list(range(0, 16, 2))
    assert [layer["attention"] for layer in layers] == [ExpertAttention.JOINT, ExpertAttention.CROSS] * 4


def test_self_attention_mode_makes_every_layer_joint():
    layers = _family(_policy(attention_mode="self_attn")).expert_layers()
    assert {layer["attention"] for layer in layers} == {ExpertAttention.JOINT}


def test_head_config_is_an_expert_head_and_integrator():
    family = _family(num_steps=5)
    fields = family.head_config(4)
    head = head_type(fields["type"]).config(fields)
    assert (head.num_layers, head.layers_per_graph, head.horizon, head.action_dim, head.action_lanes) == \
        (16, 4, 50, 6, 32)
    assert (head.conditioning, head.suffix_attention) == ("concat_mlp", "causal")
    assert head.time_embedding == {"dim": 720, "min_period": 0.004, "max_period": 4.0}
    assert family.integrator().to_json() == {"method": "euler", "num_steps": 5, "t_start": 1.0, "dt": -0.2}


def test_step_table_is_the_time_term_of_the_concat_mlp():
    rng = np.random.default_rng(0)
    weights = {
        "action_in_proj.weight": rng.standard_normal((720, 32)).astype(np.float32),
        "action_in_proj.bias": rng.standard_normal(720).astype(np.float32),
        "action_time_mlp_in.weight": rng.standard_normal((720, 1440)).astype(np.float32),
        "action_time_mlp_in.bias": rng.standard_normal(720).astype(np.float32),
    }
    tables = _family().step_tables(weights.__getitem__)
    _, expected = concat_mlp_fold(*weights.values(), euler_times(10, 1.0, -0.1), 0.004, 4.0)
    assert tables["time_bias"].shape == (10, 720) and tables["time_bias"].dtype == np.float32
    np.testing.assert_array_equal(tables["time_bias"], expected)
    assert _family().folded_linears() == ["action_in_proj", "action_time_mlp_in"]
    assert _family().transcribed_from() == {"lerobot": "0.7.0"} and _family().tied_weights() == set()


@pytest.mark.parametrize("stored, canonical", [
    ("model.vlm_with_expert.vlm.lm_head.weight", None),
    ("model.vlm_with_expert.vlm.model.text_model.layers.3.self_attn.q_proj.weight",
     "model.text_model.layers.3.self_attn.q_proj.weight"),
    ("model.vlm_with_expert.vlm.model.text_model.embed_tokens.weight", "model.text_model.embed_tokens.weight"),
    ("model.vlm_with_expert.vlm.model.vision_model.post_layernorm.bias", "model.vision_model.post_layernorm.bias"),
    ("model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight",
     "model.connector.modality_projection.proj.weight"),
    ("model.vlm_with_expert.lm_expert.layers.1.self_attn.k_proj.weight_packed",
     "action_expert.layers.1.self_attn.k_proj.weight_packed"),
    ("model.vlm_with_expert.lm_expert.norm.weight", "action_expert.norm.weight"),
    ("model.state_proj.weight", "state_proj.weight"),
    ("model.action_in_proj.bias", "action_in_proj.bias"),
    ("model.action_out_proj.weight", "action_out_proj.weight"),
    ("model.action_time_mlp_in.weight", "action_time_mlp_in.weight"),
    ("model.action_time_mlp_out.bias", "action_time_mlp_out.bias"),
])
def test_weight_renames(stored, canonical):
    assert canonical_name(stored, _family().weight_renames()) == canonical


def test_weight_shapes_must_match_the_layer_kinds():
    shapes = {
        f"action_expert.layers.{i}.self_attn.k_proj.weight": (320, 720 if i % 2 == 0 else 320) for i in range(16)
    }
    _family().check_weight_shapes(shapes)
    with pytest.raises(ValueError, match="cross layer needs"):
        _family(_policy(self_attn_every_n_layers=4)).check_weight_shapes(shapes)


def test_checkpoint_is_found_as_smolvla(checkpoint):
    assert find_action_family(checkpoint) == "smolvla"


def test_load_reads_the_backbone_from_the_hugging_face_cache(checkpoint, backbone, monkeypatch):
    monkeypatch.setattr(smolvla, "backbone_directory", lambda policy: backbone)
    family = smolvla.load(checkpoint, json.loads((checkpoint / "config.json").read_text()), ActionCompileOptions())
    assert smolvla.matches(family.policy) and not smolvla.matches({"type": "pi05"})
    assert family.vlm == VLM and family.backbone == backbone
    assert family.prefix_tokens == 3 * 64 + 49


def test_load_reads_the_backbone_from_the_tokenizer_folder_alone(checkpoint, backbone, monkeypatch):
    def no_cache(policy):
        raise AssertionError("the Hugging Face cache was read")

    monkeypatch.setattr(smolvla, "backbone_directory", no_cache)
    policy = json.loads((checkpoint / "config.json").read_text())
    family = smolvla.load(checkpoint, policy, ActionCompileOptions(tokenizer=backbone))
    assert family.vlm == VLM and family.backbone == backbone
    (backbone / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"SmolVLA: the --tokenizer folder \S*backbone has no tokenizer\.json; "
                                                r"download them from the backbone's Hugging Face repository"):
        smolvla.load(checkpoint, policy, ActionCompileOptions(tokenizer=backbone))


def test_quantized_embeddings_are_refused_for_the_state_row(checkpoint, backbone, monkeypatch, tmp_path):
    # The state encoder writes its prefix row as BF16 with no INT8 scale beside it.
    monkeypatch.setattr(smolvla, "backbone_directory", lambda policy: backbone)
    with pytest.raises(ValueError, match="--quantize_embeddings does not apply to smolvla: its prefix has a state row"):
        ActionModel.from_checkpoint(checkpoint, tmp_path / "out" / "sima_files", quantize_embeddings=True)
    assert not (tmp_path / "out").exists()


def test_policy_contract_and_files(checkpoint, backbone, tmp_path):
    family = _family(_so101(), backbone=backbone, checkpoint=checkpoint)
    contract = family.policy_contract()
    assert [camera["key"] for camera in contract["cameras"]] == [
        "observation.images.camera1", "observation.images.camera2"
    ]
    camera = contract["cameras"][0]
    assert (camera["height"], camera["width"], camera["source_height"], camera["padding"]) == \
        (512, 512, 256, "left_top")
    instruction = contract["instruction"]
    assert (instruction["max_tokens"], instruction["append_newline"], instruction["truncation"],
            instruction["add_bos"], instruction["template"], instruction["state_bins"]) == \
        (48, True, "left", False, "{task}", 0)
    assert contract["state"] == {"key": "observation.state", "size": 6, "padded_size": 32}
    assert contract["actions"]["horizon"] == 50 and contract["actions"]["size"] == 6
    assert contract["normalization"]["state"]["mean"] == list(range(6))
    assert contract["normalization"]["action"]["std"] == [2.0] * 6
    copied = tmp_path / "policy"
    copied.mkdir()
    family.policy_files(copied)
    assert {path.name for path in copied.iterdir()} == {
        "policy_preprocessor.json", "policy_postprocessor.json",
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    }
    staging = tmp_path / "staging"
    family.tokenizer_files(staging)
    assert {path.name for path in staging.iterdir()} == {"tokenizer.json", "tokenizer_config.json"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"type": "pi05"}, "type is 'pi05'"),
        ({"attention_mode": "other"}, "attention_mode"),
        ({"adapt_to_pi_aloha": True}, "adapt_to_pi_aloha"),
        ({"resize_imgs_with_padding": [384, 384]}, "differs from the backbone"),
        ({"num_vlm_layers": 64}, "exceeds the backbone"),
        ({"num_expert_layers": 5}, "not a multiple"),
        ({"max_action_dim": 4}, "more than max_action_dim"),
        ({"input_features": {"observation.state": {"type": "STATE", "shape": [6]}}}, "no VISUAL"),
    ],
)
def test_unsupported_checkpoints_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _family(_policy(**changes))


def test_float_reference_expert_matches_the_graph_reference():
    from tests.compilation.helpers.action_reference import expert_reference
    from sima_lmm.model.action.prefix_layout import additive_mask, expert_mask, expert_positions, prefix_pad
    from sima_lmm.model.action.smolvla_reference import SmolVlaReference
    from tests.compilation.unit.test_action_expert_concat_cross import (
        HEAD_DIM, HORIZON, LANES, LAYERS, TIME, _concat_cross_vla, _params,
    )

    rng = np.random.default_rng(4)
    vla = _concat_cross_vla()
    params = _params(rng)
    for kind in ("k", "v"):  # the cross layer's projections of the prefix K/V (one head of 16)
        params[f"action_expert.layers.1.self_attn.{kind}_proj.weight"] = \
            rng.normal(0, 0.2, (HEAD_DIM, HEAD_DIM)).astype(np.float32)
    reference = SmolVlaReference(vla, params.__getitem__, 1.0, 1)
    pad = np.zeros(vla.prefix.tokens, bool)
    pad[: vla.prefix.rows] = prefix_pad(vla.prefix.segments, language_tokens=5)
    caches = {f"cache_{kind}_l{i}": rng.standard_normal((1, vla.prefix.tokens, HEAD_DIM)).astype(np.float32)
              for i in range(LAYERS) for kind in ("key", "val")}
    x = rng.standard_normal((HORIZON, LANES)).astype(np.float32)
    step = 2
    times = euler_times(4, 1.0, -0.25)
    _, time_bias = concat_mlp_fold(params["action_in_proj.weight"], params["action_in_proj.bias"],
                                   params["action_time_mlp_in.weight"], params["action_time_mlp_in.bias"],
                                   times, TIME["min_period"], TIME["max_period"])

    def rope(kind):
        angles = expert_positions(pad, HORIZON, kind)[:, None] * (
            1.0 / 10000.0 ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))[None, :]
        return np.cos(angles)[None, None].astype(np.float32), np.sin(angles)[None, None].astype(np.float32)

    def project(kind, cache):
        weight = params[f"action_expert.layers.1.self_attn.{kind}_proj.weight"].astype(np.float64)
        return (cache[0] @ weight.T)[None, None]

    (real, imag), (cross_real, cross_imag) = rope("joint"), rope("cross")
    inputs = {"actions": x[None, None], "time_bias": time_bias[step][None, None, None],
              "freq_real": real, "freq_imag": imag, "freq_cross_real": cross_real, "freq_cross_imag": cross_imag,
              "attn_mask": additive_mask(expert_mask(pad, HORIZON, "joint", "causal"))[None, None],
              "attn_mask_cross": additive_mask(expert_mask(pad, HORIZON, "cross", "causal"))[None, None],
              "cross_keys_l1": project("k", caches["cache_key_l1"]),
              "cross_values_l1": project("v", caches["cache_val_l1"]),
              **{f"cached_{'keys' if kind == 'key' else 'values'}_l{i}": caches[f"cache_{kind}_l{i}"][None]
                 for i in (0, 2) for kind in ("key", "val")}}
    np.testing.assert_allclose(reference.velocity(x, step, caches, pad),
                               expert_reference(params, vla, 0, LAYERS, inputs), rtol=1e-4, atol=1e-4)


def test_configs_are_built_once_and_returned_as_copies():
    family = _family()
    first = family.backbone_hf_config()
    first["text_config"]["num_hidden_layers"] = 99
    assert family.backbone_hf_config()["text_config"]["num_hidden_layers"] == 16
    assert family.expert_hf_config() == family.expert_hf_config() and family.expert_hf_config() is not \
        family.expert_hf_config()


def test_the_instruction_carries_no_padding_fields(checkpoint, backbone):
    instruction = _family(_so101(), backbone=backbone, checkpoint=checkpoint).policy_contract()["instruction"]
    assert "padding" not in instruction and "padding_side" not in instruction
