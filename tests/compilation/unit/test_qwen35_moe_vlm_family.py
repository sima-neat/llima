"""Check the streamed Qwen3.5 vision and language graph configuration."""
from collections import Counter
from pathlib import Path

import pytest
from transformers import Qwen3_5MoeConfig

from sima_lmm.config.streamed_moe import check_streamed_moe_checkpoint
from sima_lmm.config.vlm_config import ModelFormat, VlmArchType, VlmConfig

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("side", [128, 448])
def test_qwen35_moe_vision_alias_preserves_experts(side):
    raw = Qwen3_5MoeConfig().to_dict()
    raw.update(architectures=["Qwen3_5MoeForConditionalGeneration"], dtype="bfloat16")
    check_streamed_moe_checkpoint(raw)
    with pytest.raises(ValueError, match="supports only"):
        check_streamed_moe_checkpoint(dict(raw, text_config=dict(raw["text_config"], num_experts=64)))

    cfg = VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path("Qwen3.5-35B-A3B"), raw, image_resolution=[side, side],
    )
    cfg.config_pipeline(None, None, 2048, 128, 128)
    assert cfg.model_type == VlmArchType.VLM_QWEN3_5_VL
    assert cfg.vm_cfg is not None
    assert cfg.lm_cfg.linear_attn_cfg is not None
    assert cfg.lm_cfg.streamed_moe
    text = raw["text_config"]
    moe = cfg.lm_cfg.moe_cfg
    assert moe.num_experts == text["num_experts"]
    assert moe.num_experts_per_tok == text["num_experts_per_tok"]
    assert moe.shared_expert_intermediate_size == text["shared_expert_intermediate_size"]
    parts = Counter(layer.part for layer in cfg.get_layer_ids())
    assert parts["vision"] == raw["vision_config"]["depth"]
    assert parts["single_moe_dense"] == text["num_hidden_layers"]
    assert parts["single_expert_template"] == parts["group_expert_template"] == 1
