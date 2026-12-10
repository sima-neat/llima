from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sima_lmm.host.zac_decoder import ZacDecoderStream
from sima_lmm.model.zac_decoder import stage_positions

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_sliding_mask_and_absolute_rope_after_rollover():
    for start in (0, 2, 5, 19):
        pos = stage_positions(start, 4, 5, 8, np.float32)
        for row in range(4):
            keys = np.arange(start - 4, start + 4)[pos["mask"][0, 0, row] == 0]
            np.testing.assert_array_equal(
                keys, np.arange(max(0, start + row - 4), start + row + 1)
            )
        np.testing.assert_allclose(
            pos["sin"][0, 0, :, 0], np.sin(np.arange(start, start + 4)), atol=2e-7
        )
        np.testing.assert_allclose(
            pos["cos"][0, 0, :, 1], np.cos(0.1 * np.arange(start, start + 4)), atol=2e-7
        )


def test_failed_multigroup_push_restores_stream(monkeypatch):
    # Force an error in the second group after the first already updated real DSP state.
    source = SimpleNamespace(
        config={
            "codec": {
                "n_ffts": [8, 16],
                "head_hop": 2,
                "resample_orig": 4,
                "resample_width": 0,
            }
        },
        tensor=lambda k: torch.from_numpy(
            np.ones((1, 2, 1) if k.endswith("weight") else (4, 1, 4), np.float32)
        ),
    )
    graphs = SimpleNamespace(
        source=source,
        config={"semantic_width": 1, "semantic_depth": 1, "stages": []},
        dtype=np.float32,
        history=1,
        books=np.zeros((2, 5, 1)),
        head=SimpleNamespace(empty_tails=lambda: np.zeros(1, np.float32)),
    )
    s = ZacDecoderStream(graphs)

    def run(codes, present, observe):
        if s.frames:
            raise ArithmeticError("injected")
        s.frames += len(codes)
        return s.waveform.push(
            np.ones((16, 10), np.float32), np.ones((16, 18), np.float32)
        )

    monkeypatch.setattr(s, "_group", run)
    codes = np.zeros((5, 2), np.int32)
    with pytest.raises(ArithmeticError):
        s.push(codes)
    assert s.frames == 0
    for bad in (codes - 1, codes.astype(np.float32), codes[:, :1]):
        with pytest.raises(ValueError):
            s.push(bad)
    with pytest.raises(ValueError):
        s.push(codes, np.ones((5, 2), bool))
    assert s.flush().size == 0
    with pytest.raises(RuntimeError):
        s.push(codes)
    s.reset()
    assert s.push(codes[:1]).size > 0


def test_latent_carries_short_semantic_history_and_masks_projected_residual_bias():
    from sima_lmm.model.zac_decoder import ZacDecoderGraphs

    width = 16
    c = dict(
        semantic_width=width,
        semantic_depth=1,
        stages=[dict(d_model=width)],
        head_depth=1,
        n_ffts=[8, 16],
        residual_codebooks=1,
        codebook_dim=width,
    )
    weights = {}

    def linear(name, weight, bias):
        weights[name + ".weight"] = weight
        weights[name + ".bias"] = torch.full((len(weight),), float(bias))

    kernel = torch.zeros(width, 1, 7)
    weights["codec.head.blocks.0.dwconv.weight"] = kernel
    for i in range(2):
        prefix = f"codec.quantizers.{i}."
        weights[prefix + "codebook"] = torch.zeros(4, width)
        linear(prefix + "out_proj", torch.eye(width), i)
    block = "codec.semantic_head.0."
    linear(block + "dwconv", kernel, 0)
    linear(block + "norm", torch.ones(width), 0)
    linear(block + "pwconv1", torch.zeros(width, width), 0)
    linear(block + "pwconv2", torch.zeros(width, width), 0)
    linear("codec.semantic_head.1", torch.eye(width), 0)
    source = SimpleNamespace(
        config={"codec": c},
        tensor=weights.__getitem__,
        source=SimpleNamespace(weight_map=weights),
    )
    graphs = ZacDecoderGraphs(source, bf16=False)
    book = np.ones((1, 1, 2, width), np.float32)
    history = np.arange(6 * width, dtype=np.float32).reshape(1, 1, 6, width)
    x, tail = graphs.run(
        -1,
        2,
        dict(
            book0=book,
            book1=2 * book,
            present1=np.array([0, 1], np.float32).reshape(1, 1, 2, 1),
            tail0=history,
        ),
        False,
    )
    np.testing.assert_array_equal(
        tail, np.concatenate((history[:, :, 2:], book), axis=2)
    )
    np.testing.assert_array_equal(x[0, 0, :, 0], [1, 4])
