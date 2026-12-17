"""The host's resize_with_pad against LeRobot's, on non-square cameras.

Runs in a LeRobot environment (LeRobot 0.7 with torch) from the repository root:

    python -m pytest -o addopts= tests/compilation/lerobot

CI does not run it (the compiler unit job has no LeRobot); it is a manual check. The module
under test needs only NumPy and torch and is loaded by path.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _image_module():
    path = Path(__file__).resolve().parents[3] / "sima_lmm" / "model" / "action" / "image.py"
    spec = importlib.util.spec_from_file_location("action_image", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("target", [(512, 512), (224, 224)])
@pytest.mark.parametrize("source", [(480, 640), (640, 480)])
def test_resize_with_pad_matches_lerobot(source, target):
    torch = pytest.importorskip("torch")
    vla_utils = pytest.importorskip("lerobot.policies.common.vla_utils")
    image = _image_module()
    pixels = np.random.default_rng(0).random((*source, 3)).astype(np.float32)
    batch = torch.from_numpy(pixels).permute(2, 0, 1)[None]  # [1, 3, H, W], [0, 1]

    # pi0.5: openpi's centred padding.
    want = vla_utils.resize_with_pad_torch(batch, *target)[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(image.resize_with_pad(pixels, *target, image.PADDING_CENTER), want, atol=1e-6)
    # SmolVLA: padding above and left of the image.
    want = vla_utils.resize_with_pad(batch, *target, pad_value=0)[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(image.resize_with_pad(pixels, *target, image.PADDING_LEFT_TOP), want, atol=1e-6)
