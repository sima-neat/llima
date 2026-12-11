"""Host runs of Qwen-VL prefixes: patches, constant rows, multimodal RoPE, deepstack rows,
instruction cleanup and the encoder_resize contract field."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.config.vlm_config import VlmConfig
from sima_lmm.model.action.action_model import check_policy_contract
from sima_lmm.model.action.host_engine import assemble_prefix, camera_input, deepstack_rows, mrope_rows, prompt_text
from sima_lmm.model.action.prefix_layout import PrefixSegment, SegmentKind
from sima_lmm.model.action.mrope import mrope_tables
from sima_lmm.utils import expand_rope_tables

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

REFERENCES = Path(__file__).parents[1] / "configuration" / "references"


def _qwen3_vl() -> VlmConfig:
    return VlmConfig.load(json.loads((REFERENCES / "qwen3_vl_vlm_config.json").read_text()))


def _prefix(image_rows: int, language_rows: int):
    return [
        PrefixSegment(SegmentKind.CONSTANT, 3, att=1, tokens=(10, 11, 12)),
        PrefixSegment(SegmentKind.IMAGE, image_rows, att=1, key="observation.images.front"),
        PrefixSegment(SegmentKind.LANGUAGE, language_rows, att=1, key="observation.language"),
        PrefixSegment(SegmentKind.CONSTANT, 2, att=1, tokens=(13, 14)),
    ]


def test_qwen_patches_match_the_compiled_grid():
    from transformers import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                      min_pixels=65536, max_pixels=16777216)
    camera = {"key": "front", "resize": "shortest_edge_crop", "shortest_edge": 256, "crop_fraction": 0.95,
              "source_height": 480, "source_width": 640, "patchify": "qwen", "encoder_resize": "torch_bicubic",
              "height": 256, "width": 352}
    image = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    patches = camera_input(image, camera, processor)
    assert patches.shape == (1, 1, 16 * 22, 3 * 2 * 16 * 16)
    # The resize to the compiled size follows the contract, whatever size the processor would pick.
    assert camera_input(image, {**camera, "width": 256}, processor).shape == (1, 1, 16 * 16, 3 * 2 * 16 * 16)


def test_constant_rows_are_token_embeddings():
    cfg = SimpleNamespace(backbone=SimpleNamespace(lm_cfg=SimpleNamespace(hidden_size=4)),
                          prefix=SimpleNamespace(tokens=16, rows=11, segments=_prefix(4, 2)))
    table = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
    hidden, pad, att = assemble_prefix(cfg, set(), lambda key: np.ones((4, 4)), table[[1]], None,
                                       constant_rows=lambda ids: table[list(ids)])
    np.testing.assert_array_equal(hidden[:3], table[[10, 11, 12]])
    np.testing.assert_array_equal(hidden[9:11], table[[13, 14]])
    assert pad.tolist() == [True] * 8 + [False] + [True] * 2 + [False] * 5
    with pytest.raises(ValueError, match="constant rows"):
        assemble_prefix(cfg, set(), lambda key: np.ones((4, 4)), table[[1]], None)


def test_mrope_rows_follow_qwen_vl_positions_of_the_unpadded_sequence():
    backbone = _qwen3_vl()
    height, width = (backbone.vm_cfg.image_size if isinstance(backbone.vm_cfg.image_size, list)
                     else [backbone.vm_cfg.image_size] * 2)
    patch, merge = backbone.vm_cfg.patch_size, backbone.vm_cfg.spatial_merge_size
    image_rows = (height // patch // merge) * (width // patch // merge)
    segments = _prefix(image_rows, 4)
    rows = sum(s.rows for s in segments)
    cfg = SimpleNamespace(backbone=backbone, prefix=SimpleNamespace(tokens=rows + 3, segments=segments))
    pad = np.zeros(rows + 3, bool)
    pad[:rows] = True
    pad[3 + image_rows + 2: 3 + image_rows + 4] = False  # two padding instruction rows
    real, imag = mrope_rows(cfg, pad, np.array([5, 6]))
    ids = [10, 11, 12] + [-1] * image_rows + [5, 6, 13, 14]
    want_real, want_imag, _ = mrope_tables(backbone, ids, [(1, height // patch, width // patch)], -1)
    assert real.shape == (pad.size, backbone.lm_cfg.attn_cfg.head_dim)
    np.testing.assert_allclose(real[pad], want_real)
    np.testing.assert_allclose(imag[pad], want_imag)
    assert not real[~pad].any()


def test_deepstack_rows_land_on_the_image_rows():
    segments = _prefix(4, 2)
    cfg = SimpleNamespace(backbone=SimpleNamespace(vm_cfg=SimpleNamespace(deepstack_visual_indexes=[5, 11]),
                                                   lm_cfg=SimpleNamespace(hidden_size=3)),
                          prefix=SimpleNamespace(tokens=16, segments=segments))
    features = [np.full((1, 1, 4, 3), 1.0), np.full((1, 1, 4, 3), 2.0)]
    rows = deepstack_rows(cfg, set(), {"observation.images.front": features})
    assert len(rows) == 2 and rows[1].shape == (16, 3)
    assert rows[0][3:7].tolist() == [[1.0] * 3] * 4 and not rows[0][:3].any() and not rows[1][7:].any()
    assert not any(r.any() for r in deepstack_rows(cfg, {"observation.images.front"}, {}))


def test_instruction_cleanup_lowers_and_keeps_words():
    spec = {"clean_text": {"lower": True, "keep": "alnum_space_underscore"}, "template": "{task}",
            "default": "Perform the task."}
    assert prompt_text("Pick up the cube!", np.zeros(0), spec) == "pick up the cube"
    assert prompt_text("", np.zeros(0), spec) == "perform the task"
    assert prompt_text("Put it in the bin_2", np.zeros(0), spec) == "put it in the bin_2"
    # Python's lower/isalnum are Unicode-aware; the engine's cleaning is ASCII only.
    with pytest.raises(ValueError, match="non-ASCII"):
        prompt_text("Pick up the cube\u00e9", np.zeros(0), spec)
    assert prompt_text("Pick up \u00e9", np.zeros(0), {"template": "{task}"}) == "Pick up \u00e9"


def test_patchified_cameras_name_the_reference_resize():
    contract = {"actions": {"size": 1, "horizon": 1},
                "cameras": [{"key": "front", "patchify": "qwen", "encoder_resize": "torch_bicubic"}]}
    assert check_policy_contract(contract) is contract
    for value in (None, "cv2_bicubic"):
        contract["cameras"][0]["encoder_resize"] = value
        with pytest.raises(ValueError, match="encoder_resize"):
            check_policy_contract(contract)
    check_policy_contract({"actions": {"size": 1, "horizon": 1}, "cameras": [{"key": "front"}]})


def test_qwen_patches_resize_as_torch_uint8_bicubic():
    """encoder_resize "torch_bicubic": the host resizes 256 x 340 to 256 x 352 with the port of torch's
    antialiased uint8 bicubic (checked against torch in test_torch_bicubic_cross_check.py) and patchifies
    the result."""
    from transformers import Qwen2VLImageProcessor

    from sima_lmm.model.action.image import torch_bicubic

    processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3,
                                      image_std=[0.5] * 3, min_pixels=65536, max_pixels=16777216)
    image = np.random.default_rng(3).integers(0, 256, (256, 340, 3), dtype=np.uint8)
    camera = {"key": "front", "patchify": "qwen", "encoder_resize": "torch_bicubic", "height": 256, "width": 352}
    patches = camera_input(image, camera, processor)[0, 0]
    x = (torch_bicubic(image, 256, 352).astype(np.float32) / 255.0 - 0.5) / 0.5
    # Qwen2-VL patches: [grid rows / 2, grid cols / 2, 2, 2] patches of [C, T=2, 16, 16].
    x = np.repeat(x.transpose(2, 0, 1)[None], 2, 0).reshape(1, 2, 3, 8, 2, 16, 11, 2, 16)
    want = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(16 * 22, 3 * 2 * 16 * 16)
    np.testing.assert_allclose(patches, want, atol=1e-6)


def _row(values):
    return np.array(values, np.uint8)[None, :, None].repeat(3, axis=2)


@pytest.mark.parametrize("rule", ["torch_bicubic", "pillow_bicubic"])
def test_encoder_resize_rules_agree_on_shared_vectors(rule):
    from sima_lmm.model.action.image import encoder_resize

    assert encoder_resize(_row([0, 100, 200, 50]), 1, 5, rule)[0, :, 0].tolist() == [0, 65, 166, 165, 44]
    assert encoder_resize(_row([0, 255, 0, 255, 40, 80, 160, 250]), 1, 3, rule)[0, :, 0].tolist() == [115, 113, 162]


def test_encoder_resize_rules_round_differently():
    from sima_lmm.model.action.image import encoder_resize

    row = _row([113, 219, 248, 117, 142, 32, 15, 218])
    assert encoder_resize(row, 1, 5, "torch_bicubic")[0, :, 0].tolist() == [156, 225, 131, 36, 136]
    assert encoder_resize(row, 1, 5, "pillow_bicubic")[0, :, 0].tolist() == [156, 225, 131, 37, 136]
    with pytest.raises(ValueError, match="encoder_resize"):
        encoder_resize(row, 1, 5, "cv2_bicubic")


def test_torch_rule_reproduces_the_committed_torch_bytes():
    """The torch rule against bytes torch's integer kernel returned on AVX2 (up, down, odd sides, the
    families' sides, 1 and 3 channels, random and 0 / 255 images), so every host checks the same kernel."""
    from sima_lmm.model.action.image import encoder_resize
    from tests.compilation.helpers.torch_bicubic_vectors import CASES, read_vectors

    cases = read_vectors()
    assert len(cases) == len(CASES)
    for case in cases:
        got = encoder_resize(case["image"], *case["size"], "torch_bicubic")
        np.testing.assert_array_equal(got, case["expected"], err_msg=f"{case['source']} -> {case['size']}")


def test_siglip2_patches_follow_eagle_patch_order():
    """Eagle's convert_images_to_patches on a [C, H, W] image: (row, column, channel) per patch."""
    import torch

    camera = {"key": "front", "patchify": "siglip2", "encoder_resize": "pillow_bicubic", "patch_size": 14,
              "height": 28, "width": 42}
    image = np.random.default_rng(5).integers(0, 256, (28, 42, 3), dtype=np.uint8)
    patches = camera_input(image, camera)
    x = (torch.from_numpy(image).float() - 127.5) / 127.5
    want = x.permute(2, 0, 1)[None].reshape(1, 3, 2, 14, 3, 14).permute(0, 2, 4, 3, 5, 1).reshape(6, -1)
    assert patches.shape == (1, 1, 6, 588)
    np.testing.assert_array_equal(patches[0, 0], want.numpy())


def test_mrope_tables_are_the_expanded_qwen_vl_tables_of_hand_worked_positions():
    # Text 0 1, one 2 x 3 merged-grid image at temporal 2 / height 2 + i / width 2 + j, text from 5.
    backbone = _qwen3_vl()
    merge = backbone.vm_cfg.spatial_merge_size
    lm = backbone.lm_cfg
    head_dim = lm.attn_cfg.head_dim
    rotated = lm.rope_cfg.get_rope_dimension_count("full_attention") or head_dim
    ids = [7, 8] + [-1] * 6 + [9]
    positions = np.array([[0, 1, 2, 2, 2, 2, 2, 2, 5],
                          [0, 1, 2, 2, 2, 3, 3, 3, 5],
                          [0, 1, 2, 3, 4, 2, 3, 4, 5]], np.float32)
    inv_freq = 1.0 / (lm.rope_cfg.rope_theta ** (np.arange(0, rotated, 2, dtype=np.float32) / rotated))
    freqs = positions[:, :, None] * inv_freq  # [3, rows, rotated / 2]
    sections = list(lm.rope_cfg.rope_scaling.mrope_section)
    for interleaved in (False, True):
        lm.rope_cfg.rope_scaling.mrope_interleaved = interleaved
        if interleaved:
            angles = freqs[0].copy()
            for axis in (1, 2):
                angles[:, axis:sections[axis] * 3:3] = freqs[axis][:, axis:sections[axis] * 3:3]
        else:
            chunks = np.split(freqs, np.cumsum(sections)[:-1], axis=-1)
            angles = np.concatenate([chunks[i][i % 3] for i in range(len(sections))], axis=-1)
        cos, sin, next_position = mrope_tables(backbone, ids, [(1, 2 * merge, 3 * merge)], -1)
        assert next_position == 6 and cos.shape == sin.shape == (len(ids), head_dim)
        want_cos, want_sin = expand_rope_tables(np.cos(angles), np.sin(angles), head_dim, rotated)
        np.testing.assert_allclose(cos, want_cos, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(sin, want_sin, rtol=1e-6, atol=1e-6)
