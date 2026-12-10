from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from sima_lmm.host.zac_waveform import ZacWaveform
from sima_lmm.model.zac_spectral_head import ZacSpectralHead

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("counts", [[1], [1, 2, 1, 7, 3, 10]])
def test_centered_dsp_matches_whole_take(counts):
    # Unequal windows, an asymmetric FIR and a resampler with phase-dependent taps.
    rng = np.random.default_rng(178)
    sizes, hop = (8, 24), 2
    stride, phases, width = 8, 7, 2
    mixer = rng.normal(size=(2, 5)).astype(np.float32)
    kernel = rng.normal(size=(phases, stride + 2 * width)).astype(np.float32)
    branch = [rng.normal(size=(sum(counts), n + 2)).astype(np.float32) for n in sizes]
    dsp = ZacWaveform(sizes, hop, mixer, kernel, stride, width)
    offset = 0
    segments = []
    for count in counts:
        segments.append(dsp.push(*(a[offset : offset + count] for a in branch)))
        offset += count
    segments.append(dsp.flush())
    assert dsp.flush().size == 0
    with pytest.raises(RuntimeError):
        dsp.push(*branch)
    waves = []
    for n, a in zip(sizes, branch):
        mag, phase = torch.from_numpy(a).chunk(2, -1)
        waves.append(
            torch.istft(
                torch.polar(mag.clamp(max=np.log(100)).exp(), phase).T,
                n,
                hop_length=hop,
                window=torch.hann_window(n),
                center=True,
                length=offset * hop,
            )
        )
    mix = F.conv1d(torch.stack(waves)[None], torch.from_numpy(mixer)[None], padding=2)
    expected = F.conv1d(
        F.pad(mix, (width, width + stride)),
        torch.from_numpy(kernel)[:, None],
        stride=stride,
    )
    expected = expected.transpose(1, 2).flatten()[
        : (offset * hop * phases + stride - 1) // stride
    ]
    np.testing.assert_allclose(
        np.concatenate(segments), expected.numpy(), atol=2e-6, rtol=1e-5
    )


def test_waveform_invalid_second_input_preserves_state():
    kernel = np.eye(4, dtype=np.float32)

    def make():
        return ZacWaveform((8, 16), 2, np.ones((2, 1), np.float32), kernel, 4, 0)

    dsp = make()
    a = np.ones((12, 10), np.float32)
    b = np.ones((12, 18), np.float32)
    with pytest.raises(ValueError):
        dsp.push(a, b[:-1])
    fresh = make()
    np.testing.assert_array_equal(dsp.push(a, b), fresh.push(a, b))
    np.testing.assert_array_equal(dsp.flush(), fresh.flush())
    assert make().flush().size == 0


def test_spectral_graph_history_matches_two_calls():
    width, hidden = 16, 32
    c = dict(stages=[dict(d_model=width)], head_depth=2, n_ffts=[8, 24])
    rng = np.random.default_rng(23)
    params = {}

    def layer(name, shape):
        params[name + ".weight"] = torch.tensor(
            rng.normal(scale=0.2, size=shape), dtype=torch.float32
        )
        params[name + ".bias"] = torch.tensor(
            rng.normal(scale=0.2, size=shape[0]), dtype=torch.float32
        )

    for i in range(2):
        prefix = f"codec.head.blocks.{i}."
        layer(prefix + "dwconv", (width, 1, 7))
        layer(prefix + "norm", (width,))
        layer(prefix + "pwconv1", (hidden, width))
        layer(prefix + "pwconv2", (width, hidden))
    layer("codec.head.norm", (width,))
    for i, n in enumerate(c["n_ffts"]):
        layer(f"codec.head.outs.{i}", (n + 2, width))
    source = SimpleNamespace(
        config={"codec": c},
        tensor=params.__getitem__,
        source=SimpleNamespace(weight_map=params),
    )
    head = ZacSpectralHead(source, bf16=False)
    features = rng.normal(size=(32, width)).astype(np.float32)
    whole, tail = head.run(features, head.empty_tails())
    left, state = head.run(features[:16], head.empty_tails())
    right, end = head.run(features[16:], state)
    np.testing.assert_array_equal(tail[0], features[-6:])
    np.testing.assert_allclose(tail, end, atol=2e-6)
    for actual, pre, post in zip(whole, left, right):
        np.testing.assert_allclose(actual, np.concatenate([pre, post]), atol=2e-6)
