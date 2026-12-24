"""encoder_resize "torch_bicubic" against torch itself, where torch has its uint8 integer kernel (x86-64 with
AVX2 or AVX-512; elsewhere torch resizes uint8 through a float path that rounds differently, so there is
nothing to compare with). Not in the compiler_unit selection, which allows no skips: there, the committed
vectors (test_action_qwen_prefix.py) check the same kernel on every host.

LLIMA_REGENERATE_TORCH_BICUBIC_VECTORS=1 rewrites the committed vectors from torch; review the diff.
"""

import itertools
import os

import numpy as np
import pytest

from sima_lmm.model.action.image import torch_bicubic
from tests.compilation.helpers.torch_bicubic_vectors import case_image, torch_resize, write_vectors

pytestmark = [pytest.mark.premerge]


def _integer_kernel() -> bool:
    import torch

    return torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")


needs_integer_kernel = pytest.mark.skipif("not _integer_kernel()",
                                          reason="torch has its uint8 integer kernel only with AVX2")

# Sides of one axis: tiny, odd, the families' (224, 252, 256, 340, 352, 448, 896) and others.
SIDES = (1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 32, 64, 99, 224, 225, 252, 256, 340, 352, 448, 480, 640, 896)
# Full frames, both axes at once.
FRAMES = (((896, 896), (256, 256)), ((256, 340), (256, 352)), ((480, 640), (448, 608)), ((224, 224), (252, 252)),
          ((257, 333), (31, 47)), ((15, 9), (64, 40)), ((640, 480), (224, 224)), ((7, 300), (100, 2)))


def _check(source, size, pattern, seed):
    image = case_image(source, pattern, seed)
    want = torch_resize(image, *size)
    got = torch_bicubic(image, *size)
    assert got.dtype == np.uint8 and got.shape == want.shape
    differ = int(np.count_nonzero(got != want))
    assert differ == 0, f"{source} -> {size} {pattern}: {differ} bytes differ"


@needs_integer_kernel
@pytest.mark.parametrize("axis", [0, 1])
def test_each_axis_is_torchs_integer_kernel(axis):
    """Every pair of SIDES on one axis (3 samples across the other), 1 and 3 channels, random and edge images."""
    count = 0
    for (index, (side_in, side_out)) in enumerate(itertools.permutations(SIDES, 2)):
        channels = 3 if index % 2 else 1
        source = (side_in, 3, channels) if axis == 0 else (3, side_in, channels)
        size = (side_out, 3) if axis == 0 else (3, side_out)
        for pattern in ("random", "edges"):
            _check(source, size, pattern, index)
            count += 1
    assert count == 2 * len(SIDES) * (len(SIDES) - 1)


@needs_integer_kernel
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("source,size", FRAMES)
def test_frames_are_torchs_integer_kernel(source, size, channels):
    for seed, pattern in enumerate(("random", "edges")):
        _check(source + (channels,), size, pattern, seed)


@needs_integer_kernel
@pytest.mark.skipif(os.environ.get("LLIMA_REGENERATE_TORCH_BICUBIC_VECTORS") != "1",
                    reason="set LLIMA_REGENERATE_TORCH_BICUBIC_VECTORS=1 to rewrite the committed vectors")
def test_regenerate_the_committed_vectors():
    write_vectors()
