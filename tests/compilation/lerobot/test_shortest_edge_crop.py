"""The host's shortest_edge_crop (GR00T's albumentations eval transform) against LeRobot's.

Runs in a LeRobot environment (LeRobot 0.7 with torch and OpenCV) from the repository root:

    python -m pytest -o addopts= tests/compilation/lerobot

CI does not run it (the compiler unit job has no LeRobot); it is a manual check. The module
under test is loaded by path.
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


@pytest.mark.parametrize("letter_box", [False, True])
@pytest.mark.parametrize("source", [(480, 640), (640, 480), (256, 256), (720, 1280)])
def test_shortest_edge_crop_matches_lerobot(source, letter_box):
    groot = pytest.importorskip("lerobot.policies.groot.processor_groot")
    image = _image_module()
    pixels = np.random.default_rng(0).integers(0, 256, (*source, 3), dtype=np.uint8)
    want = groot._transform_n1_7_image_for_vlm_albumentations(
        pixels, image_crop_size=None, image_target_size=[256, 256], shortest_image_edge=256,
        crop_fraction=0.95, letter_box_transform=letter_box)
    camera = {"key": "front", "resize": "shortest_edge_crop", "source_height": source[0],
              "source_width": source[1], "shortest_edge": 256, "crop_fraction": 0.95, "letter_box": letter_box}
    np.testing.assert_array_equal(image.transformed_camera_image(pixels, camera), want)
    with pytest.raises(ValueError, match="compiled for"):
        image.transformed_camera_image(pixels[:-2], camera)
