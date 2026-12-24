"""GR00T N1.6's Eagle-Block2A-2B-v2 backbone as LLiMa's vlm-eagle type."""

from pathlib import Path

import pytest

from sima_lmm.config.vlm_config import ModelFormat, VisionArchType, VlmArchType, VlmConfig
from sima_lmm.model.action.checkpoint import canonical_name
from sima_lmm.model.action.gr00t_eagle import EAGLE_BLOCK2A_2B_V2, EAGLE_WEIGHT_RENAMES

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_eagle_config_is_siglip2_unshuffle_and_qwen3():
    cfg = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("eagle"), EAGLE_BLOCK2A_2B_V2,
                                   image_resolution=[252, 252])
    assert cfg.model_type == VlmArchType.VLM_EAGLE and cfg.vm_cfg.arch == VisionArchType.SIGLIP2
    assert cfg.vm_cfg.num_patches == [18, 18] and cfg.mm_cfg.downsample_factor == 2
    assert cfg.mm_cfg.mm_tokens_per_image == 81 and cfg.mm_cfg.hidden_act == "gelu"
    assert cfg.lm_cfg.hidden_size == 2048 and cfg.num_vision_layers == 27
    assert cfg.mm_cfg.unshuffle_channel_major and cfg.mm_cfg.projector_layer_norm_eps == 1e-5
    # Eagle's image processor rounds sides to multiples of 28 (patch 14 x unshuffle 2).
    with pytest.raises(RuntimeError, match="divisible by 28"):
        VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("eagle"), EAGLE_BLOCK2A_2B_V2,
                                 image_resolution=[256, 256])


@pytest.mark.parametrize(
    ("stored", "canonical"),
    [
        ("backbone.model.vision_model.vision_model.encoder.layers.3.mlp.fc1.weight",
         "vision_model.encoder.layers.3.mlp.fc1.weight"),
        ("backbone.model.vision_model.vision_model.embeddings.position_embedding.weight",
         "vision_model.embeddings.position_embedding.weight"),
        ("backbone.model.vision_model.vision_model.head.probe", None),
        ("backbone.model.mlp1.0.weight", "multi_modal_projector.layer_norm.weight"),
        ("backbone.model.mlp1.1.bias", "multi_modal_projector.linear_1.bias"),
        ("backbone.model.mlp1.3.weight", "multi_modal_projector.linear_2.weight"),
        ("backbone.model.language_model.model.layers.15.self_attn.q_norm.weight",
         "model.language_model.layers.15.self_attn.q_norm.weight"),
        ("backbone.model.language_model.lm_head.weight", None),
    ],
)
def test_eagle_weight_names(stored, canonical):
    assert canonical_name(stored, EAGLE_WEIGHT_RENAMES) == canonical
