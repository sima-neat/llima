"""Contracts specific to LFM3's gates, sandwich norms, rotary layout and FSQ."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sima_lmm.hf.lfm3_audio import _expected_shapes, lfm3_configuration
from sima_lmm.host.prepare_lfm3_audio_runtime import fsq_codebook
from sima_lmm.host.lfm3_audio_contract import PREPROCESSING, CODEC, validate_configuration


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("frames", [8, 9, 17])
def test_lfm3_encoder_plan_requires_a_runtime_attention_mask(tmp_path, frames):
    from types import SimpleNamespace
    from sima_lmm.model.lfm3_audio_compiler import plan_lfm3_audio_components

    backbone = configuration()
    encoder = configuration()
    encoder.update(model_type="lfm2", layer_types=["full_attention"], num_hidden_layers=1,
                   use_sandwich_norm=False, conv_L_cache=3,
                   rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    from transformers import Lfm2Config
    encoder = Lfm2Config(**encoder).to_dict()
    encoder["architectures"] = ["Lfm2ForCausalLM"]

    def source(cfg):
        return SimpleNamespace(config=cfg, hf_cache=tmp_path)
    checkpoint = SimpleNamespace(directory=tmp_path, backbone_config=backbone,
        config={"encoder": {"sliding_window": 32, "dim_in": 128, "dim_conv": 8}, "codebooks": 12},
        language_backbone=lambda: source(backbone), audio_source=lambda: source({}),
        encoder_backbone=lambda: source(encoder), depth_backbone=lambda: source(backbone),
        detokenizer_backbone=lambda: source(backbone), detokenizer_source=lambda: source({}))
    if frames <= 8:
        with pytest.raises(ValueError, match="audio_frames.*9"):
            plan_lfm3_audio_components(checkpoint, tmp_path, audio_frames=frames)
    else:
        plan = plan_lfm3_audio_components(checkpoint, tmp_path, audio_frames=frames)
        cache = next(unit.model for unit in plan if unit.component == "encoder" and unit.role == "cache")
        assert cache.num_tokens == (frames + 7) // 8
        assert cache._uses_group_future_token_mask


def configuration():
    return dict(model_type="lfm3", dtype="bfloat16", hidden_size=32, intermediate_size=64,
                num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, vocab_size=64, conv_L_cache=7, use_sandwich_norm=True,
                layer_types=["conv", "full_attention", "sliding_attention"], sliding_window=256,
                rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 1e6,
                                                     "partial_rotary_factor": .5},
                                 "sliding_attention": {"rope_type": "default", "rope_theta": 10000.}})


def test_lfm3_config_preserves_global_pairing_and_full_local_rotation():
    source = configuration()
    original = deepcopy(source)
    cfg = lfm3_configuration(source, Path("lfm3-audio"))
    assert source == original
    assert cfg.lm_cfg.attn_cfg.attn_output_gate
    assert cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "proportional"
    assert cfg.lm_cfg.rope_cfg.get_rope_dimension_count("full_attention") == 8
    assert cfg.lm_cfg.rope_cfg.get_rope_dimension_count("sliding_attention") == 16
    assert cfg.lm_cfg.rope_cfg.rope_theta == 1e6
    assert cfg.lm_cfg.rope_cfg.rope_local_base_freq == 10000.


def test_lfm3_shape_contract_keeps_scalar_gates_and_unadjusted_ffn():
    shapes = _expected_shapes(configuration(), embedding=True)
    assert shapes["layers.0.conv.conv.weight"] == (32, 1, 7)
    assert shapes["layers.1.self_attn.gate_proj.weight"] == (2, 32)
    assert shapes["layers.1.feed_forward.w1.weight"] == (64, 32)
    assert shapes["layers.0.post_operator_norm.weight"] == (32,)
    assert shapes["layers.0.post_ffn_norm.weight"] == (32,)


def test_lfm3_encoder_keeps_lfm2_ffn_adjustment():
    source = configuration()
    source.update(model_type="lfm2", hidden_size=768, intermediate_size=2560,
                  num_attention_heads=8, num_key_value_heads=4, head_dim=96,
                  block_auto_adjust_ff_dim=True, block_ffn_dim_multiplier=1., block_multiple_of=256,
                  use_sandwich_norm=False, conv_L_cache=3)
    shapes = _expected_shapes(source, embedding=False)
    assert shapes["layers.1.feed_forward.w1.weight"] == (1792, 768)
    assert "layers.1.self_attn.gate_proj.weight" not in shapes
    assert "layers.1.post_ffn_norm.weight" not in shapes


@pytest.mark.parametrize("update", [
    {"conv_bias": True}, {"quantization_config": {"quant_method": "awq"}},
    {"layer_types": ["conv"]}, {"layer_types": ["conv", "full_attention", "unknown"]},
    {"conv_L_cache": 0}, {"num_key_value_heads": 3},
])
def test_lfm3_shape_contract_rejects_unsupported_inputs(update):
    source = configuration()
    source.update(update)
    with pytest.raises(ValueError):
        _expected_shapes(source, embedding=False)


def test_liquid_codec_fsq_table_covers_every_legal_code_without_eos():
    values = fsq_codebook()
    assert values.shape == (2016, 4) and values.dtype == np.float32
    half = np.array([4, 3, 3, 3], np.float32)
    basis = np.array([1, 8, 56, 336], np.int32)
    reconstructed = (np.rint(values * half + half).astype(np.int32) * basis).sum(-1)
    np.testing.assert_array_equal(reconstructed, np.arange(2016))


def native_configuration():
    source = {"format_version": 1, "preprocessor": deepcopy(PREPROCESSING), "lfm": configuration(), "depthformer": configuration(),
              "encoder": {"lfm": {"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}}}
    depth = source["depthformer"]
    depth.update(use_sandwich_norm=False, layer_types=["full_attention"] * 3)
    depth["rope_parameters"] = {"full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 1.}}
    generation = dict(eos_token_id=[124900, 125014], do_sample=False, repetition_penalty=1.,
                      audio_temperature=1., audio_top_k=128, audio_repetition_penalty=1.1, audio_repetition_window=4096)
    return source, deepcopy(CODEC), generation


@pytest.mark.parametrize("change", ["power", "normalized", "frequency", "padding", "depth-partial", "depth-sliding", "depth-sandwich", "local-partial", "encoder-rope", "reveal-schedule", "encoder-partial", "missing-backbone-norm", "missing-depth-norm", "format"])
def test_native_contract_rejects_changed_frontend_or_depth_semantics(change):
    source, codec, generation = native_configuration()
    depth = source["depthformer"]
    validate_configuration(source, codec, generation)
    if change == "power": source["preprocessor"]["power"] = 1.
    elif change == "normalized": source["preprocessor"]["normalized"] = True
    elif change == "frequency": source["preprocessor"]["f_min"] = 20.
    elif change == "padding": source["preprocessor"]["padding"]["length_alignment_multiple"] = 80
    elif change == "depth-partial": depth["rope_parameters"]["full_attention"]["partial_rotary_factor"] = .5
    elif change == "depth-sliding": depth["layer_types"][0] = "sliding_attention"
    elif change == "depth-sandwich": depth["use_sandwich_norm"] = True
    elif change == "local-partial": source["lfm"]["rope_parameters"]["sliding_attention"]["partial_rotary_factor"] = .5
    elif change == "encoder-rope": source["encoder"]["lfm"]["rope_parameters"]["rope_type"] = "linear"
    elif change == "encoder-partial": source["encoder"]["lfm"]["rope_parameters"]["partial_rotary_factor"] = .5
    elif change == "missing-backbone-norm": source["lfm"].pop("use_sandwich_norm")
    elif change == "missing-depth-norm": depth.pop("use_sandwich_norm")
    elif change == "format": source["format_version"] = 2
    else: source["maskgit_schedule"] = [6, 3, 3]
    with pytest.raises(ValueError):
        validate_configuration(source, codec, generation)


@pytest.mark.parametrize("entrypoint", ["compile", "package"])
@pytest.mark.parametrize("change", ["frontend", "depth"])
def test_native_entrypoints_reject_unsupported_semantics_before_output(tmp_path, monkeypatch, entrypoint, change):
    import json
    import sys
    from types import SimpleNamespace
    from sima_lmm.host import compile_lfm3_audio, lfm3_audio_contract, prepare_lfm3_audio_runtime

    source, codec, generation = native_configuration()
    if change == "frontend":
        source["preprocessor"]["power"] = 1.
    else:
        source["depthformer"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] = .5
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "generation_config.json").write_text(json.dumps(generation))
    fake = SimpleNamespace(directory=checkpoint, config=source,
                           detokenizer_source=lambda: SimpleNamespace(config=codec))
    monkeypatch.setattr(lfm3_audio_contract.Lfm3AudioCheckpoint, "from_directory", lambda path: fake)
    output = tmp_path / "build"
    if entrypoint == "package":
        output.mkdir()
        (output / "audio_compile_manifest.json").write_text(json.dumps({"complete_compute_build": True}))
    with pytest.raises(ValueError, match="Native LFM3|Unsupported native LFM3"):
        if entrypoint == "compile":
            monkeypatch.setattr(sys, "argv", ["compile", str(checkpoint), "-o", str(output)])
            compile_lfm3_audio.main()
        else:
            prepare_lfm3_audio_runtime.prepare_runtime(checkpoint, output)
    assert not (output / "runtime").exists()
    if entrypoint == "compile":
        assert not output.exists()
