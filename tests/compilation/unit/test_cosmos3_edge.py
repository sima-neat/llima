import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from afe.ir.execute import create_node_executor

from sima_lmm.config.vlm_config import (
    LlmArchType,
    ModelFormat,
    VisionArchType,
    VlmArchType,
    VlmConfig,
)
from sima_lmm.model.language_part_base import LanguagePartBaseModel
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.vision_model import StandardVisionLayerModel, _block_major_tokens


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

# Transformers 5.x config of nvidia/Cosmos3-Edge (the backbone of nvidia/Alpamayo2-Edge), trimmed to the
# keys LLiMa reads.
COSMOS3_EDGE_CONFIG = {
    "architectures": ["Cosmos3EdgeForConditionalGeneration"],
    "model_type": "cosmos3_edge",
    "dtype": "bfloat16",
    "image_token_id": 19,
    "projector_hidden_size": 11520,
    "text_config": {
        "model_type": "cosmos3_edge_text",
        "hidden_size": 2048,
        "intermediate_size": 9216,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "relu2",
        "mlp_bias": False,
        "attention_bias": False,
        "rms_norm_eps": 1e-05,
        "vocab_size": 135168,
        "max_position_embeddings": 131072,
        "tie_word_embeddings": False,
        "rope_parameters": {"mrope_section": [24, 20, 20], "rope_theta": 100000000, "rope_type": "default"},
    },
    "vision_config": {
        "model_type": "cosmos3_edge_vision",
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_patches": 256,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "layer_norm_eps": 1e-06,
    },
}


def _config(image_resolution=(320, 576)) -> VlmConfig:
    return VlmConfig.from_hf_config(
        ModelFormat.FORMAT_HF, Path("Cosmos3-Edge"), copy.deepcopy(COSMOS3_EDGE_CONFIG),
        image_resolution=list(image_resolution) if image_resolution else None,
    )


def test_cosmos3_edge_configuration():
    cfg = _config()
    assert cfg.model_type == VlmArchType.VLM_COSMOS3_EDGE
    assert cfg.lm_cfg.arch == LlmArchType.LLAMA
    assert cfg.lm_cfg.model_type == "cosmos3_edge_text"
    assert (cfg.lm_cfg.mlp_cfg.act, cfg.lm_cfg.mlp_cfg.num_layers) == ("relu2", 2)
    assert not cfg.lm_cfg.rms_norm_unit_offset
    rope = cfg.lm_cfg.rope_cfg
    assert rope.rope_theta == 100000000
    assert rope.rope_scaling.rope_type == "mrope"
    assert rope.rope_scaling.mrope_section == [24, 20, 20]
    assert rope.rope_scaling.mrope_interleaved
    assert cfg.vm_cfg.arch == VisionArchType.SIGLIP2
    assert cfg.vm_cfg.image_size == [320, 576]
    assert cfg.vm_cfg.temporal_patch_size == 1
    assert cfg.vm_cfg.seq_len == 20 * 36
    assert cfg.mm_cfg.downsample_factor == 2
    assert cfg.mm_cfg.mm_tokens_per_image == 10 * 18
    assert (cfg.mm_cfg.hidden_act, cfg.mm_cfg.proj_dim) == ("gelu", 2048)
    assert cfg.num_vision_layers == 27


def test_cosmos3_edge_requires_image_resolution():
    with pytest.raises(RuntimeError, match="--input_height and --input_width"):
        _config(image_resolution=None)


@pytest.mark.parametrize("resolution", [(320, 560), (330, 576)])
def test_cosmos3_edge_rejects_unmergeable_resolution(resolution):
    with pytest.raises(RuntimeError, match="divisible by 32"):
        _config(image_resolution=resolution)


def test_block_major_tokens_match_processor_order():
    height, width, merge = 4, 6, 2
    raster = np.arange(height * width, dtype=np.float32).reshape(-1, 1)
    # Cosmos3EdgeImageProcessor.patchify: (grid_h/merge, merge, grid_w/merge, merge) -> blocks first.
    expected = np.arange(height * width).reshape(height // merge, merge, width // merge, merge)
    expected = expected.transpose(0, 2, 1, 3).reshape(-1)
    np.testing.assert_array_equal(_block_major_tokens(raster, height, width, merge)[:, 0], expected)


def _run(graph: ModelGraph, output, x):
    net = graph.finish([output])
    out = net.run({"x": x}, node_callable=create_node_executor(False))
    return out[0] if isinstance(out, (tuple, list)) else out


def test_dense_relu2_mlp_matches_reference():
    rng = np.random.default_rng(3)
    hidden, inner, tokens = 32, 48, 5
    params = {
        "mlp.fc1.weight": rng.normal(0, 0.2, (inner, hidden)).astype(np.float32),
        "mlp.fc2.weight": rng.normal(0, 0.2, (hidden, inner)).astype(np.float32),
    }
    cfg = SimpleNamespace(lm_cfg=SimpleNamespace(
        lora_cfg=None, arch=LlmArchType.LLAMA,
        mlp_cfg=SimpleNamespace(act="relu2", swiglu_limit=None),
    ))
    model = LanguagePartBaseModel(cfg, "dense_mlp")
    model.get_hf_param, model.check_hf_param = params.__getitem__, params.__contains__
    graph = ModelGraph(model, {"x": (1, 1, tokens, hidden)}, True)
    output = model._build_mlp(graph, "mlp", [graph.inputs["x"]])
    x = rng.normal(0, 1, (1, 1, tokens, hidden)).astype(np.float32)
    expected = np.maximum(x @ params["mlp.fc1.weight"].T, 0) ** 2 @ params["mlp.fc2.weight"].T
    np.testing.assert_allclose(_run(graph, output, x), expected, rtol=1e-5, atol=1e-5)


def test_cosmos3_edge_projector_matches_reference():
    rng = np.random.default_rng(7)
    channels, inner, out_channels, tokens, eps = 16, 24, 8, 12, 1e-6
    params = {
        "proj.norm.weight": rng.normal(1, 0.1, channels).astype(np.float32),
        "proj.norm.bias": rng.normal(0, 0.1, channels).astype(np.float32),
        "proj.linear_fc1.weight": rng.normal(0, 0.1, (inner, 4 * channels)).astype(np.float32),
        "proj.linear_fc1.bias": rng.normal(0, 0.1, inner).astype(np.float32),
        "proj.linear_fc2.weight": rng.normal(0, 0.1, (out_channels, inner)).astype(np.float32),
        "proj.linear_fc2.bias": rng.normal(0, 0.1, out_channels).astype(np.float32),
    }
    cfg = SimpleNamespace(
        model_type=VlmArchType.VLM_COSMOS3_EDGE,
        vm_cfg=SimpleNamespace(hidden_size=channels, spatial_merge_size=2, layer_norm_eps=eps),
        mm_cfg=SimpleNamespace(hidden_act="gelu"),
    )
    model = StandardVisionLayerModel(
        cfg, "projector", layer_idx=0, include_embeddings=False, include_mm_proj=True
    )
    model.get_hf_param, model.check_hf_param = params.__getitem__, params.__contains__
    graph = ModelGraph(model, {"x": (1, 1, tokens, channels)}, True)
    output = model._build_mm_projector(graph, "proj", graph.inputs["x"])
    x = rng.normal(0, 1, (1, 1, tokens, channels)).astype(np.float32)

    normed = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)
    normed = normed * params["proj.norm.weight"] + params["proj.norm.bias"]
    merged = normed.reshape(1, 1, tokens // 4, 4 * channels)  # consecutive block-major patches
    fc1 = merged @ params["proj.linear_fc1.weight"].T + params["proj.linear_fc1.bias"]
    gelu = 0.5 * fc1 * (1 + np.vectorize(math.erf)(fc1 / math.sqrt(2)))
    expected = gelu @ params["proj.linear_fc2.weight"].T + params["proj.linear_fc2.bias"]
    np.testing.assert_allclose(_run(graph, output, x), expected, rtol=1e-4, atol=1e-5)
