"""Committed vectors of torch's uint8 antialiased bicubic, for hosts whose torch lacks the integer kernel.

tests/data/action/encoder_resize/torch_bicubic_vectors.json holds, per case, the input's recipe (shape,
pattern, seed) and the bytes torch.nn.functional.interpolate(mode="bicubic", antialias=True) returned on
x86-64 with AVX2. Regenerate there with LLIMA_REGENERATE_TORCH_BICUBIC_VECTORS=1 (see
tests/compilation/unit/test_torch_bicubic_cross_check.py) and review the diff.
"""

import base64
import json
from pathlib import Path

import numpy as np

VECTORS = Path(__file__).resolve().parents[2] / "data" / "action" / "encoder_resize" / "torch_bicubic_vectors.json"

# (source height, width, channels), (height, width), pattern, seed. Thin images keep the file small:
# each axis has its own weights, so a 2 x 896 strip covers the 896 -> 256 columns of a full frame.
CASES = (
    ((4, 5, 3), (7, 9), "random", 1),         # up both axes
    ((37, 29, 3), (11, 13), "random", 2),     # down both axes
    ((13, 31, 1), (29, 7), "random", 3),      # up one axis, down the other, one channel
    ((24, 24, 3), (9, 20), "edges", 4),       # 0 / 255 blocks: the clamp on both sides
    ((1, 1, 3), (5, 4), "random", 5),         # a single pixel
    ((1, 300, 1), (1, 3), "random", 6),       # a wide window
    ((2, 896, 1), (2, 256), "random", 7),     # 896 -> 256 columns
    ((896, 2, 1), (256, 2), "edges", 8),      # 896 -> 256 rows
    ((1, 340, 3), (1, 352), "random", 9),     # 340 -> 352 columns
    ((256, 1, 3), (224, 1), "edges", 10),     # 256 -> 224 rows
    ((2, 225, 1), (2, 252), "random", 11),    # an odd source up to 252
)


def case_image(shape, pattern: str, seed: int) -> np.ndarray:
    """A uint8 HWC input: uniform random bytes, or "edges", random 3 x 3 blocks of 0 and 255."""
    rng = np.random.default_rng(seed)
    if pattern == "random":
        return rng.integers(0, 256, shape, dtype=np.uint8)
    if pattern == "edges":
        height, width, channels = shape
        blocks = rng.integers(0, 2, ((height + 2) // 3, (width + 2) // 3, channels), dtype=np.uint8) * 255
        return np.ascontiguousarray(blocks.repeat(3, 0).repeat(3, 1)[:height, :width])
    raise ValueError(f"Unknown pattern {pattern!r}")


def torch_resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """torch's own call on a uint8 HWC image (its integer kernel only where torch has it)."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
    resized = torch.nn.functional.interpolate(tensor, size=(height, width), mode="bicubic", align_corners=False,
                                              antialias=True)
    return resized[0].permute(1, 2, 0).numpy()


def read_vectors() -> list[dict]:
    """The committed cases, each with its input image and expected bytes."""
    cases = json.loads(VECTORS.read_text(encoding="utf-8"))["cases"]
    for case in cases:
        case["image"] = case_image(tuple(case["source"]), case["pattern"], case["seed"])
        height, width = case["size"]
        expected = np.frombuffer(base64.b64decode(case["expected"]), np.uint8)
        case["expected"] = expected.reshape(height, width, case["source"][2])
    return cases


def write_vectors() -> None:
    """Record torch's bytes for CASES (call only where torch has the integer kernel)."""
    cases = []
    for source, size, pattern, seed in CASES:
        out = torch_resize(case_image(source, pattern, seed), *size)
        cases.append({"source": list(source), "size": list(size), "pattern": pattern, "seed": seed,
                      "expected": base64.b64encode(np.ascontiguousarray(out).tobytes()).decode("ascii")})
    VECTORS.parent.mkdir(parents=True, exist_ok=True)
    VECTORS.write_text(json.dumps({"cases": cases}, indent=1) + "\n", encoding="utf-8")
