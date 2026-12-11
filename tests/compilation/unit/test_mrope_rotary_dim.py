"""Multimodal RoPE tables with a partial rotary factor: the frequencies run over the rotated width
(head dimension x factor), as Transformers' Qwen3.5 rotary embedding and the rotation the graphs
apply use, not over the whole head dimension."""

import numpy as np
import pytest

from sima_lmm.model.action.mrope import mrope_tables
from sima_lmm.utils import expand_rope_tables

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tests.compilation.helpers import tiny_qwen35 as tiny  # noqa: E402


def test_mrope_tables_use_the_rotated_width():
    backbone = tiny.backbone_config(64)
    rotated = backbone.lm_cfg.rope_cfg.get_rope_dimension_count("full_attention")
    assert rotated < backbone.lm_cfg.attn_cfg.head_dim  # partial rotary factor below 1
    ids = list(range(10, 22))
    real, imag, next_position = mrope_tables(backbone, ids, [], -1)
    head_dim = backbone.lm_cfg.attn_cfg.head_dim
    assert real.shape == imag.shape == (len(ids), head_dim) and next_position == len(ids)

    # Transformers: text positions on all three axes; cos/sin [T, rotated] = the half table twice. The
    # tables are head_dim wide (ModelGraph.rope): the rotated pairs, then cos 1 and sin 0.
    rotary = modeling.Qwen3_5TextRotaryEmbedding(config=tiny.text_config())
    positions = torch.arange(len(ids))[None, None].expand(3, 1, -1)
    cos, sin = rotary(torch.zeros(1, len(ids), 1), positions)
    want_real, want_imag = expand_rope_tables(cos[0, :, : rotated // 2].numpy(), sin[0, :, : rotated // 2].numpy(),
                                              head_dim, rotated)
    np.testing.assert_allclose(real, want_real, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(imag, want_imag, rtol=1e-6, atol=1e-6)
