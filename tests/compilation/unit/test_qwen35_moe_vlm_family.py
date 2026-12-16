"""The MoE VLM shares Qwen3.5 vision without changing its language architecture."""
from pathlib import Path
import pytest
from transformers import Qwen3_5MoeConfig
from sima_lmm.config.vlm_config import VlmConfig, ModelFormat, VlmArchType

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

def test_qwen35_moe_vision_alias_preserves_experts():
    raw = Qwen3_5MoeConfig().to_dict()
    raw['architectures'] = ['Qwen3_5MoeForConditionalGeneration']
    raw['dtype'] = 'bfloat16'
    cfg = VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path('Qwen3.5-35B-A3B'), raw,
        image_resolution=[448, 448],
    )
    assert cfg.model_type == VlmArchType.VLM_QWEN3_5_VL
    assert cfg.vm_cfg is not None
    assert cfg.lm_cfg.linear_attn_cfg is not None
    assert cfg.lm_cfg.moe_cfg.streamed_experts
    assert cfg.lm_cfg.moe_cfg.num_experts == raw['text_config']['num_experts']
    assert cfg.lm_cfg.moe_cfg.num_experts_per_tok == raw['text_config']['num_experts_per_tok']
    assert cfg.lm_cfg.moe_cfg.shared_expert_intermediate_size == raw['text_config']['shared_expert_intermediate_size']
