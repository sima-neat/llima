"""Pre-quantized (compressed-tensors) streamed-MoE checkpoints load as exact floating-point weights."""

from pathlib import Path

import numpy as np
import pytest
from sima_lmm.hf.hf_transformer import (
    DEFAULT_LAYER_NAMES,
    CompressedTensorsConfig,
    LocalHuggingFaceModel,
    dequantize_packed,
)

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

GEMMA4_MOE = {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "enable_moe_block": True}}
GPT_OSS = {"model_type": "gpt_oss"}
LAYER = "model.language_model.layers.0"


def _pack_int4(codes: np.ndarray) -> np.ndarray:
    """compressed-tensors pack-quantized INT4 (8 codes per int32 along the input axis, offset 8)."""
    out, cols = codes.shape
    padded = np.zeros((out, -(-cols // 8) * 8), np.uint32)
    padded[:, :cols] = (codes.astype(np.int32) + 8).astype(np.uint32)
    packed = np.zeros((out, padded.shape[1] // 8), np.uint32)
    for i in range(8):
        packed |= padded[:, i::8] << np.uint32(4 * i)
    return packed.view(np.int32)


def _checkpoint(config: dict, tensors: dict[str, tuple[np.ndarray, np.ndarray]], extra=None) -> LocalHuggingFaceModel:
    """An in-memory checkpoint of packed weights {name: (codes (out, in), scales (out, groups))}."""
    params = dict(extra or {})
    for name, (codes, scales) in tensors.items():
        params[f"{name}_packed"] = _pack_int4(codes)
        params[f"{name}_scale"] = scales
        params[f"{name}_shape"] = np.array(codes.shape, np.int64)
    return LocalHuggingFaceModel(
        hf_cache=Path(), weights={}, config=config, weight_map=dict.fromkeys(params, "shard"),
        metadata={}, layer_names=DEFAULT_LAYER_NAMES, params=params,
        compressed_tensors_config=CompressedTensorsConfig(group_sizes=[256]),
    )


def _codes_and_scales(rng, out, cols, block=256):
    codes = rng.integers(-8, 8, (out, cols)).astype(np.int8)
    scales = rng.uniform(1e-3, 2e-2, (out, -(-cols // block))).astype(np.float32)
    return codes, scales


def test_dequantize_packed_partial_last_group():
    rng = np.random.default_rng(1)
    codes, scales = _codes_and_scales(rng, 4, 704)  # 704 = 256 + 256 + 192
    weight = dequantize_packed((scales, codes, 256))
    np.testing.assert_array_equal(weight[:, 600], codes[:, 600] * scales[:, 2])
    np.testing.assert_array_equal(weight[:, 10], codes[:, 10] * scales[:, 0])
    with pytest.raises(ValueError):
        dequantize_packed((scales[:, :2], codes, 256))


def test_streamed_moe_checkpoint_loads_dequantized_unfused_experts():
    """Gemma 4 GPTQ: per-expert weights under <layer>.experts.<e> load under llima's .mlp.experts.<e> name,
    as code x scale, with the router's per-expert scale folded into down_proj."""
    rng = np.random.default_rng(2)
    down = _codes_and_scales(rng, 16, 704)
    gate = _codes_and_scales(rng, 704, 16)
    per_expert_scale = rng.uniform(0.5, 2.0, 4).astype(np.float32)
    hf = _checkpoint(
        GEMMA4_MOE,
        {f"{LAYER}.experts.1.down_proj.weight": down, f"{LAYER}.experts.1.gate_proj.weight": gate},
        {f"{LAYER}.router.per_expert_scale": per_expert_scale},
    )
    assert hf.dequantizes_prequantized
    assert not hf.is_compressed_tensors_model()
    name = f"{LAYER}.mlp.experts.1.down_proj.weight"
    assert hf.param_exists(name)
    expected = dequantize_packed((down[1], down[0], 256)) * per_expert_scale[1]
    np.testing.assert_array_equal(hf.load_np_param(name), expected)
    np.testing.assert_array_equal(
        hf.load_np_param(f"{LAYER}.mlp.experts.1.gate_proj.weight"), gate[0].astype(np.float32) * gate[1]
    )
    assert not hf.param_exists(f"{LAYER}.mlp.experts.2.down_proj.weight")


def test_other_compressed_tensors_checkpoints_stay_pre_quantized():
    """gpt-oss keeps the (scales, codes, block size) weights of the pre-quantized compile path."""
    rng = np.random.default_rng(3)
    codes, scales = _codes_and_scales(rng, 8, 512)
    hf = _checkpoint(GPT_OSS, {"model.layers.0.mlp.experts.0.down_proj.weight": (codes, scales)})
    assert hf.is_compressed_tensors_model()
    assert not hf.dequantizes_prequantized
    loaded_scales, loaded_codes, block = hf.load_np_param("model.layers.0.mlp.experts.0.down_proj.weight")
    np.testing.assert_array_equal(np.asarray(loaded_codes).astype(np.int8), codes)
    assert block == 256
