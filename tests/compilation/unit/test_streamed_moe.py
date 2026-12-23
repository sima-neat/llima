"""Streamed-MoE compile contracts: arch parsing, configuration, layer IDs, record layout."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from sima_lmm.config.streamed_moe import ExpertStreamingConfig
from sima_lmm.config.vlm_config import ModelFormat, VlmArchType, VlmConfig, get_model_arch_gen
from sima_lmm.hf.fused_expert_params import fused_expert_source, load_fused_expert_param

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize(
    "text_type, arch, gen",
    [("qwen3", "qwen", "3"), ("qwen3_5_text", "qwen", "3_5"),
     ("qwen3_5_moe_text", "qwen", "3_5_moe"), ("gpt_oss", "gpt_oss", None)],
)
def test_arch_parsing(text_type, arch, gen):
    _, lm_arch, parsed_gen = get_model_arch_gen(False, text_type, text_type, None)
    assert lm_arch == arch and parsed_gen == gen


def test_arch_parsing_rejects_unknown_variants():
    with pytest.raises(NotImplementedError):
        get_model_arch_gen(False, "qwen3_next", "qwen3_next", None)


def test_fused_expert_slices_match_hf_experts():
    """Per-expert gate/up/down views of fused Qwen3.5-MoE tensors reproduce Qwen3_5MoeExperts."""
    from transformers import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts

    rng = np.random.default_rng(0)
    cfg = Qwen3_5MoeTextConfig(hidden_size=32, moe_intermediate_size=16, num_experts=4)
    experts = Qwen3_5MoeExperts(cfg)
    with torch.no_grad():
        for p in (experts.gate_up_proj, experts.down_proj):
            p.copy_(torch.from_numpy(rng.standard_normal(p.shape).astype(np.float32)))
    prefix = "model.language_model.layers.0.mlp.experts"
    fused = {f"{prefix}.gate_up_proj": experts.gate_up_proj.detach().numpy(),
             f"{prefix}.down_proj": experts.down_proj.detach().numpy()}
    assert fused_expert_source(f"{prefix}.2.up_proj.weight") == (f"{prefix}.gate_up_proj", 2, "up_proj")
    assert fused_expert_source(f"{prefix}.gate_up_proj") is None

    x = rng.standard_normal((3, 32)).astype(np.float32)
    expert = 2
    want = experts(torch.from_numpy(x), torch.full((3, 1), expert), torch.ones(3, 1)).detach().numpy()
    w = {proj: load_fused_expert_param(f"{prefix}.{expert}.{proj}.weight", lambda n, e: fused[n][e])
         for proj in ("gate_proj", "up_proj", "down_proj")}
    gate, up = x @ w["gate_proj"].T, x @ w["up_proj"].T
    got = (gate / (1 + np.exp(-gate)) * up) @ w["down_proj"].T
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def _qwen35_moe_config(**overrides) -> dict:
    from transformers import Qwen3_5MoeTextConfig

    values = dict(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=8,
        num_experts_per_tok=2, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=128,
    )
    values.update(overrides)
    cfg = Qwen3_5MoeTextConfig(**values).to_dict()
    cfg.pop("norm_topk_prob", None)  # absent from the released checkpoints' configs
    cfg.update(architectures=["Qwen3_5MoeForCausalLM"], dtype="bfloat16")
    return cfg


def _qwen35_moe_vlm(**overrides) -> VlmConfig:
    vlm = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("tiny"), _qwen35_moe_config(**overrides))
    vlm.config_pipeline(None, None, 1024, 128, 128)
    return vlm


def test_qwen3_5_moe_streamed_config():
    vlm = _qwen35_moe_vlm()
    lm = vlm.lm_cfg
    assert vlm.model_type == VlmArchType.LLM_QWEN3_5_MOE
    assert lm.streamed_moe and lm.moe_cfg.norm_topk_prob
    assert lm.rms_norm_unit_offset
    parts = [layer_id.part for layer_id in vlm.get_layer_ids()]
    assert "single_expert" not in parts and "single_weightedsum" not in parts
    assert parts.count("single_router") == 4 and parts.count("group_router") == 3
    assert parts.count("single_linear") == 3 and parts.count("single_pre") == 1
    for part in ("group_expert_template", "single_expert_template", "single_final_head"):
        assert parts.count(part) == 1


def test_qwen3_5_moe_compile_defaults():
    lm = _qwen35_moe_vlm().lm_cfg
    moe, linear = lm.moe_cfg, lm.linear_attn_cfg
    assert moe.fused_expert_gate_up and moe.dense_split and not moe.pad_mlp_projections
    assert moe.linear_out_proj_in_router == [2, 33, 36, 37]
    assert linear.decode_state_late and linear.decode_head_transpose and linear.masked_chunk_inverse
    assert moe.uses_dense_unit(1) and not moe.uses_dense_unit(128)
    assert moe.linear_out_proj_runs_in_router(1, 2) and not moe.linear_out_proj_runs_in_router(128, 2)
    assert not moe.linear_out_proj_runs_in_router(1, 3)


def test_dense_split_adds_one_unit_per_layer():
    vlm = _qwen35_moe_vlm()
    assert [layer_id.part for layer_id in vlm.get_layer_ids()].count("single_moe_dense") == 4
    vlm.lm_cfg.moe_cfg.dense_split = False
    assert "single_moe_dense" not in [layer_id.part for layer_id in vlm.get_layer_ids()]


def test_expert_streaming_runtime_defaults():
    qwen = _qwen35_moe_vlm().expert_streaming
    assert qwen == ExpertStreamingConfig()
    assert (qwen.cache_bytes, qwen.prefill_slots) == (8_000_000_000, 72)
    assert (qwen.prefetch_topk, qwen.prefetch_far_topk) == (10, 8)
    assert not qwen.fixed_order and qwen.pcie.queue == 4
    assert qwen.source == "pcie" and qwen.nvme.records_dir == ""
    assert qwen.preload.keep_free == 1500
    assert not any(vars(qwen.debug).values())
    gemma = ExpertStreamingConfig.for_model("gemma4_text")
    assert (gemma.prefetch_topk, gemma.prefetch_far_topk, gemma.prefill_slots) == (5, 0, 64)


def test_expert_streaming_round_trip_and_validation():
    vlm = _qwen35_moe_vlm()
    vlm.expert_streaming.pcie.queue = 5
    vlm.expert_streaming.debug.stats = True
    loaded = ExpertStreamingConfig.load(asdict(vlm.expert_streaming))
    assert loaded == vlm.expert_streaming
    assert ExpertStreamingConfig.load({"pcie": {"queue": 5}}).pcie.queue == 5
    with pytest.raises(ValueError):
        ExpertStreamingConfig.load({"cache_byte": 1})
    with pytest.raises(ValueError):
        ExpertStreamingConfig.load({"pcie": {"piece": 2}})
    with pytest.raises(ValueError):
        ExpertStreamingConfig.load({"io_threads": 8})


def test_expert_streaming_nvme_source():
    vlm = _qwen35_moe_vlm()
    vlm.expert_streaming.source = "nvme"
    vlm.expert_streaming.nvme.records_dir = "/media/nvme/expert_records"
    loaded = ExpertStreamingConfig.load(asdict(vlm.expert_streaming))
    assert loaded == vlm.expert_streaming
    assert loaded.source == "nvme" and loaded.nvme.records_dir == "/media/nvme/expert_records"
    with pytest.raises(ValueError, match="records_dir"):
        ExpertStreamingConfig.load({"source": "nvme"})
    with pytest.raises(ValueError, match="source"):
        ExpertStreamingConfig.load({"source": "disk"})
    with pytest.raises(ValueError):
        ExpertStreamingConfig.load({"nvme": {"dir": "x"}})


def test_dense_models_have_no_streaming_settings():
    from transformers import Qwen3Config

    cfg = Qwen3Config(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, vocab_size=128, intermediate_size=128,
    ).to_dict()
    cfg.update(architectures=["Qwen3ForCausalLM"], dtype="bfloat16")
    vlm = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("tiny"), cfg)
    assert vlm.expert_streaming is None and vlm.lm_cfg.moe_cfg is None


def test_model_configuration_overrides(tmp_path):
    from sima_lmm.host.configuration_helper import apply_model_configuration

    vlm = _qwen35_moe_vlm()
    model = type("Model", (), {"cfg": vlm})()
    config = tmp_path / "config.py"
    config.write_text(
        "def get_model_configuration(model_properties):\n"
        "    return {'moe_cfg': {'dense_split': False, 'linear_out_proj_in_router': []},\n"
        "            'expert_streaming': {'cache_bytes': 5000000000, 'pcie': {'queue': 5}}}\n"
        "def get_layer_configuration(model_properties, layer):\n"
        "    return {'precision': 'BF16'}\n"
    )
    apply_model_configuration(model, config)
    assert not vlm.lm_cfg.moe_cfg.dense_split and vlm.lm_cfg.moe_cfg.linear_out_proj_in_router == []
    assert vlm.expert_streaming.cache_bytes == 5_000_000_000
    assert vlm.expert_streaming.pcie.queue == 5 and vlm.expert_streaming.prefetch_topk == 10
    for bad in ("{'num_experts': 8}", "{'linear_out_proj_in_router': [3]}"):
        config.write_text(f"def get_model_configuration(model_properties):\n    return {{'moe_cfg': {bad}}}\n")
        with pytest.raises(SystemExit):
            apply_model_configuration(model, config)


def test_default_language_group_size():
    from sima_lmm.config.streamed_moe import (
        LANGUAGE_GROUP_SIZE,
        STREAMED_MOE_LANGUAGE_GROUP_SIZE,
        default_language_group_size,
    )

    assert default_language_group_size({"model_type": "qwen3_5_moe_text"}) == STREAMED_MOE_LANGUAGE_GROUP_SIZE
    gemma4 = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "enable_moe_block": True}}
    assert default_language_group_size(gemma4) == STREAMED_MOE_LANGUAGE_GROUP_SIZE
    gemma4["text_config"]["enable_moe_block"] = False
    assert default_language_group_size(gemma4) == LANGUAGE_GROUP_SIZE
    assert default_language_group_size({"model_type": "llama"}) == LANGUAGE_GROUP_SIZE


def test_streamed_moe_checkpoint_support():
    from sima_lmm.config.streamed_moe import check_streamed_moe_checkpoint, supported_streamed_moe_model

    qwen = {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 40, "num_experts": 256, "hidden_size": 2048}
    gemma = {"model_type": "gemma4_text", "enable_moe_block": True, "num_hidden_layers": 30, "num_experts": 128,
             "hidden_size": 2816}
    assert supported_streamed_moe_model(qwen) == "Qwen3.5-35B-A3B"
    check_streamed_moe_checkpoint(qwen)
    check_streamed_moe_checkpoint({"model_type": "gemma4", "text_config": gemma})
    check_streamed_moe_checkpoint(_qwen35_moe_config() | {"model_type": "qwen3"})  # not streamed
    with pytest.raises(ValueError, match="llima-text-only-checkpoint"):
        check_streamed_moe_checkpoint({"model_type": "qwen3_5_moe", "text_config": qwen})
    with pytest.raises(ValueError, match="supports only"):
        check_streamed_moe_checkpoint(qwen | {"num_hidden_layers": 48})
