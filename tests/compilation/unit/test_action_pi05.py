"""The pi0.5 action-model family, from a synthetic LeRobot checkpoint directory."""

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from sima_lmm.model.action import pi05
from sima_lmm.model.action.checkpoint import canonical_name
from sima_lmm.model.action.conditioning import euler_times, sinusoidal_embedding
from sima_lmm.model.action.family import ActionCompileOptions, read_policy_config
from sima_lmm.model.action.prefix_layout import SegmentKind, prefix_rows

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

FEATURES = {
    "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.state": {"type": "STATE", "shape": [8]},
    "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 224, 224]},
}


@pytest.fixture
def checkpoint(tmp_path):
    policy = {"type": "pi05", "input_features": FEATURES,
              "output_features": {"action": {"type": "ACTION", "shape": [7]}},
              "paligemma_variant": "gemma_2b", "action_expert_variant": "gemma_300m", "chunk_size": 50,
              "max_state_dim": 32, "max_action_dim": 32, "num_inference_steps": 10, "min_period": 0.004,
              "max_period": 4.0, "image_resolution": [224, 224], "empty_cameras": 1, "tokenizer_max_length": 200}
    (tmp_path / "config.json").write_text(json.dumps(policy))
    norm_map = {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"name": "policy_preprocessor", "steps": [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {"registry_name": "normalizer_processor", "config": {"eps": 1e-8, "norm_map": norm_map},
         "state_file": "policy_preprocessor_step_1_normalizer_processor.safetensors"},
        {"registry_name": "pi05_prepare_state_tokenizer_processor_step", "config": {}},
        {"registry_name": "tokenizer_processor", "config": {"max_length": 200, "padding_side": "right",
                                                            "truncation": True,
                                                            "tokenizer_name": "google/paligemma-3b-pt-224"}},
        {"registry_name": "device_processor", "config": {"device": "cuda"}},
    ]}))
    (tmp_path / "policy_postprocessor.json").write_text(json.dumps({"name": "policy_postprocessor", "steps": [
        {"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8, "norm_map": norm_map},
         "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors"},
    ]}))
    stats = {"observation.state.mean": np.arange(8, dtype=np.float32), "observation.state.std": np.ones(8, np.float32),
             "action.mean": np.full(7, 0.5, np.float32), "action.std": np.full(7, 2.0, np.float32)}
    save_file(stats, str(tmp_path / "policy_preprocessor_step_1_normalizer_processor.safetensors"))
    save_file(stats, str(tmp_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    (tmp_path / "LICENSE").write_text("license")
    return tmp_path


def test_prefix_is_cameras_then_padded_instruction(checkpoint):
    family = pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions())
    segments = family.prefix_segments()
    assert [(s.kind, s.key, s.rows, s.att) for s in segments] == [
        (SegmentKind.IMAGE, "observation.images.image", 256, 0),
        (SegmentKind.IMAGE, "observation.images.image2", 256, 0),
        (SegmentKind.LANGUAGE, "observation.language", 200, 0),
    ]
    assert prefix_rows(segments) == 712
    assert family.prefix_layers() == 18
    assert family.integrator().to_json() == {"method": "euler", "num_steps": 10, "t_start": 1.0, "dt": -0.1}
    assert pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions(num_steps=5)).integrator().dt == -0.2


def test_head_and_backbone_configs(checkpoint):
    family = pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions())
    head = family.head_config(None)
    assert (head["num_layers"], head["layers_per_graph"], head["horizon"], head["action_dim"],
            head["action_lanes"], head["conditioning"], head["suffix_attention"]) == \
        (18, 18, 50, 7, 32, "adarms", "bidirectional")
    assert all(layer == {"kv_layer": i, "attention": "joint"} for i, layer in enumerate(head["expert_layers"]))
    backbone = family.backbone_hf_config()
    assert backbone["architectures"] == ["PaliGemmaForConditionalGeneration"]
    assert backbone["text_config"]["hidden_size"] == 2048 and backbone["vision_config"]["image_size"] == 224
    assert family.expert_hf_config()["hidden_size"] == 1024


@pytest.mark.parametrize("stored, canonical", [
    ("model.paligemma_with_expert.paligemma.model.language_model.layers.3.self_attn.q_proj.weight",
     "language_model.model.layers.3.self_attn.q_proj.weight"),
    ("paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias",
     "vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias"),
    ("model.paligemma_with_expert.paligemma.lm_head.weight", "language_model.model.embed_tokens.weight"),
    ("model.paligemma_with_expert.gemma_expert.model.layers.7.mlp.up_proj.weight_packed",
     "action_expert.layers.7.mlp.up_proj.weight_packed"),
    ("model.paligemma_with_expert.gemma_expert.model.norm.dense.bias", "action_expert.norm.dense.bias"),
    ("model.paligemma_with_expert.gemma_expert.lm_head.weight", None),
    ("model.time_mlp_in.weight", "time_mlp_in.weight"),
])
def test_weight_renames(stored, canonical):
    assert canonical_name(stored, pi05.WEIGHT_RENAMES) == canonical


def test_step_table_is_adaptive_norm_modulation(checkpoint):
    family = pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions(num_steps=3))
    rng = np.random.default_rng(0)
    tensors = {}

    def load(name):
        if name not in tensors:
            if name.startswith("time_mlp"):
                shape = (1024, 1024) if name.endswith("weight") else (1024,)
            else:
                shape = (3072, 1024) if name.endswith("weight") else (3072,)
            tensors[name] = rng.normal(0, 0.05, shape).astype(np.float32)
        return tensors[name]

    table = family.step_tables(load)["adarms"]
    assert table.shape == (3, 37, 3072) and table.dtype == np.float32

    def silu(x):
        return x / (1 + np.exp(-x))

    # Step 1 of 3 runs at t = 1 - 1/3 (FP32, as LeRobot's time tensor); row 2 is layer 1's input norm.
    t = euler_times(3, 1.0, -1 / 3)[1:2]
    emb = sinusoidal_embedding(t, 1024, 0.004, 4.0)[0]
    hidden = silu(tensors["time_mlp_in.weight"].astype(np.float64) @ emb + tensors["time_mlp_in.bias"])
    cond = silu(tensors["time_mlp_out.weight"].astype(np.float64) @ hidden + tensors["time_mlp_out.bias"])
    dense = "action_expert.layers.1.input_layernorm.dense"
    modulation = tensors[f"{dense}.weight"].astype(np.float64) @ cond + tensors[f"{dense}.bias"]
    np.testing.assert_allclose(table[1, 2, :1024], 1 + modulation[:1024], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(table[1, 2, 1024:], modulation[1024:], rtol=1e-5, atol=1e-6)
    assert "time_mlp_in" in family.folded_linears() and len(family.folded_linears()) == 3 + 2 * 18


def test_policy_contract(checkpoint, tmp_path):
    contract = pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions()).policy_contract()
    assert [c["key"] for c in contract["cameras"]] == ["observation.images.image", "observation.images.image2"]
    camera = contract["cameras"][0]
    assert (camera["order"], camera["height"], camera["width"], camera["padding"], camera["mean"]) == \
        (0, 224, 224, "center", [0.5, 0.5, 0.5])
    assert contract["state"]["size"] == 8 and contract["actions"]["size"] == 7
    instruction = contract["instruction"]
    assert instruction["template"] == "Task: {task}, State: {state};\nAction: " and instruction["state_bins"] == 256
    assert instruction["max_tokens"] == 200 and instruction["append_newline"] is False
    state = contract["normalization"]["state"]
    assert state["mode"] == "mean_std" and state["mean"] == list(range(8)) and state["std"] == [1.0] * 8
    assert contract["normalization"]["action"]["std"] == [2.0] * 7
    assert "clip" not in contract["normalization"]
    pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions()).policy_files(tmp_path / "policy")
    names = {p.name for p in (tmp_path / "policy").iterdir()}
    assert names == {"policy_preprocessor.json", "policy_postprocessor.json", "LICENSE",
                     "policy_preprocessor_step_1_normalizer_processor.safetensors",
                     "policy_postprocessor_step_0_unnormalizer_processor.safetensors"}


def test_unsupported_checkpoints_are_refused(checkpoint):
    policy = json.loads((checkpoint / "config.json").read_text())
    (checkpoint / "config.json").write_text(json.dumps({**policy, "use_visual_memory": True}))
    with pytest.raises(ValueError, match="use_visual_memory"):
        pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions())
    (checkpoint / "config.json").write_text(json.dumps({**policy, "image_resolution": [256, 256]}))
    with pytest.raises(ValueError, match="image_resolution"):
        pi05.load(checkpoint, read_policy_config(checkpoint), ActionCompileOptions())
    assert pi05.matches(policy) and not pi05.matches({"type": "smolvla"})


def _view(tmp_path, stored, ties=()):
    from safetensors.numpy import save_file

    from sima_lmm.model.action.checkpoint import checkpoint_view

    directory = tmp_path / "ckpt"
    directory.mkdir(exist_ok=True)
    save_file({name: np.full(2, i, np.float32) for i, name in enumerate(stored)}, str(directory / "model.safetensors"))
    return checkpoint_view(directory, {}, pi05.WEIGHT_RENAMES, tmp_path, ties=ties)


def test_competing_stored_tensors_need_a_declared_tie(tmp_path):
    pali = "model.paligemma_with_expert.paligemma."
    stored = [pali + "lm_head.weight", pali + "model.language_model.embed_tokens.weight"]
    tie = "language_model.model.embed_tokens.weight"
    view = _view(tmp_path, stored, ties={tie})
    assert view.stored_names[tie] == pali + "model.language_model.embed_tokens.weight"  # the earlier rule
    with pytest.raises(ValueError, match="several stored sources"):
        _view(tmp_path, stored)
    # The same layer stored with and without LeRobot's model. prefix is not a tie.
    layer = "paligemma_with_expert.gemma_expert.model.layers.0.mlp.up_proj.weight"
    with pytest.raises(ValueError, match="several stored sources"):
        _view(tmp_path, [layer, "model." + layer], ties={tie})
    assert tie in pi05.Pi05.tied_weights(None)
