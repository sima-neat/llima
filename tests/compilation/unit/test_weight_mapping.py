import pytest

from sima_lmm.gguf.gguf_conversion import DEFAULT_HF_GGUF_WEIGHT_MAP


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def _convert_with_default_gguf_map(name: str) -> str:
    for hf_name, gguf_name in DEFAULT_HF_GGUF_WEIGHT_MAP.items():
        if hf_name in name:
            name = name.replace(hf_name, gguf_name)
    return name


@pytest.mark.parametrize(
    ("hf_name", "gguf_name"),
    [
        ("model.layers.0.self_attn.q_proj.bias", "blk.0.attn_q.bias"),
        ("model.layers.0.self_attn.k_proj.bias", "blk.0.attn_k.bias"),
        ("model.layers.0.self_attn.v_proj.bias", "blk.0.attn_v.bias"),
    ],
)
def test_attention_bias_weight_map(hf_name: str, gguf_name: str):
    assert _convert_with_default_gguf_map(hf_name) == gguf_name


def test_stored_names_read_renamed_float_and_packed_tensors(tmp_path):
    from pathlib import Path

    import numpy as np
    from safetensors.numpy import save_file

    from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel

    weights = np.arange(12, dtype=np.float32).reshape(3, 4)
    codes = np.array([[-8, -1, 0, 7, 3, -4, 1, 2]], dtype=np.int32)  # one row, eight INT4 codes
    packed = np.zeros((1, 1), dtype=np.int64)
    for i, code in enumerate(codes[0]):
        packed[0, 0] |= int(code + 8) << (4 * i)
    stored = {
        "policy.layers.0.q.weight": weights,
        "policy.layers.0.k.weight_packed": packed.astype(np.uint32).view(np.int32),
        "policy.layers.0.k.weight_scale": np.array([[0.5]], dtype=np.float32),
        "policy.layers.0.k.weight_shape": np.array([1, 8], dtype=np.int64),
    }
    save_file(stored, str(tmp_path / "model.safetensors"))
    stored_names = {name.replace("policy.", "model.", 1): name for name in stored}
    model = LocalHuggingFaceModel(
        hf_cache=Path(tmp_path), weights={"model.safetensors": tmp_path / "model.safetensors"},
        config={}, weight_map=dict.fromkeys(stored_names, "model.safetensors"), metadata={},
        layer_names={}, stored_names=stored_names,
    )
    np.testing.assert_array_equal(model.load_np_param("model.layers.0.q.weight"), weights)
    scale, unpacked = model.load_np_param("model.layers.0.k.weight")
    np.testing.assert_array_equal(scale, [[0.5]])
    np.testing.assert_array_equal(unpacked.astype(np.int8), codes.astype(np.int8))
    model.load_all_params()
    assert set(model.params) == set(stored_names)
