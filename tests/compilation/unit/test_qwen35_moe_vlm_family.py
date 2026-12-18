"""The MoE VLM shares Qwen3.5 vision without changing its language architecture."""

from pathlib import Path

import pytest
from transformers import Qwen3_5MoeConfig

from sima_lmm.config.vlm_config import (
    ModelFormat,
    SpeculativeDecodingConfig,
    SpeculativeDecodingMethod,
    VlmArchType,
    VlmConfig,
)

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.fixture
def qwen35_moe():
    raw = Qwen3_5MoeConfig().to_dict()
    raw["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    raw["dtype"] = "bfloat16"
    raw["vision_config"].update(depth=27, out_hidden_size=2048, deepstack_visual_indexes=[])
    text = raw["text_config"]
    text.update(hidden_size=2048, num_experts=256, num_experts_per_tok=8)
    text["rope_parameters"] = {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    }
    cfg = VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path("Qwen3.5-35B-A3B"), raw, image_resolution=[448, 448]
    )
    cfg.config_pipeline(None, None, 2048, 128, 128)
    return cfg, text


def test_qwen35_moe_vision_alias_preserves_experts(qwen35_moe):
    cfg, text = qwen35_moe
    assert cfg.model_type == VlmArchType.VLM_QWEN3_5_VL
    assert cfg.vm_cfg is not None
    assert cfg.mm_cfg.mm_tokens_per_image == 196
    assert cfg.mm_cfg.proj_dim == cfg.lm_cfg.hidden_size == 2048
    assert cfg.lm_cfg.rope_cfg.rope_scaling.rope_type == "mrope"
    assert cfg.lm_cfg.rope_cfg.rope_scaling.mrope_section == [11, 11, 10]
    assert cfg.lm_cfg.linear_attn_cfg is not None
    assert cfg.lm_cfg.moe_cfg.streamed_experts
    assert cfg.lm_cfg.moe_cfg.num_experts == text["num_experts"]
    assert cfg.lm_cfg.moe_cfg.num_experts_per_tok == text["num_experts_per_tok"]
    assert cfg.lm_cfg.moe_cfg.shared_expert_intermediate_size == text["shared_expert_intermediate_size"]
    parts = [layer.part for layer in cfg.get_layer_ids()]
    assert parts.count("single_router") == text["num_hidden_layers"]
    assert parts.count("group_router") == text["num_hidden_layers"] - 1
    assert parts.count("single_final_head") == 1


@pytest.mark.parametrize("is_draft", [True, False])
def test_streamed_moe_rejects_dflash(qwen35_moe, is_draft):
    cfg, _ = qwen35_moe
    cfg.lm_cfg.speculative_decoding_cfg = SpeculativeDecodingConfig(
        method=SpeculativeDecodingMethod.DFLASH, is_draft=is_draft
    )
    with pytest.raises(NotImplementedError, match="no speculative decoding"):
        cfg.get_layer_ids()
