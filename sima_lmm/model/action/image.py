"""Camera image steps of the policy contract that need only NumPy, torch and OpenCV, so a
LeRobot environment can check them against LeRobot itself (tests/compilation/lerobot)."""

from __future__ import annotations

import numpy as np

# Where resize_with_pad puts the padding (policy contract cameras[].padding).
PADDING_CENTER = "center"      # openpi / LeRobot resize_with_pad_torch (pi0.5)
PADDING_LEFT_TOP = "left_top"  # LeRobot resize_with_pad (SmolVLA): the image sits bottom right
PADDINGS = (PADDING_CENTER, PADDING_LEFT_TOP)


def resize_with_pad(image: np.ndarray, height: int, width: int, padding: str) -> np.ndarray:
    """LeRobot's resize_with_pad on a float [0, 1] HWC image: keep the aspect ratio, bilinear
    (half-pixel centres, no antialiasing) to h x w, pad with 0 to height x width. "center": the
    top and left padding are (height - h) // 2 and (width - w) // 2, so an odd remainder goes below
    and to the right; "left_top": all padding above and left of the image."""
    import torch
    import torch.nn.functional as F

    if padding not in PADDINGS:
        raise ValueError(f"Unknown padding {padding!r}; expected one of {PADDINGS}")
    h, w = image.shape[:2]
    if (h, w) == (height, width):
        return image.astype(np.float32)
    ratio = max(w / width, h / height)
    rh, rw = int(h / ratio), int(w / ratio)
    tensor = torch.from_numpy(np.ascontiguousarray(image, np.float32)).permute(2, 0, 1)[None]
    resized = F.interpolate(tensor, size=(rh, rw), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    out = np.zeros((height, width, image.shape[2]), np.float32)
    if padding == PADDING_CENTER:
        top, left = (height - rh) // 2, (width - rw) // 2
    else:
        top, left = height - rh, width - rw
    out[top:top + rh, left:left + rw] = resized.numpy()
    return out


def _resize_shortest_edge(image: np.ndarray, edge: int) -> np.ndarray:
    """OpenCV INTER_AREA resize of the shortest edge to ``edge``, the aspect ratio kept and the
    other side rounded (albumentations SmallestMaxSize)."""
    import cv2

    height, width = image.shape[:2]
    if min(height, width) == edge:
        return image
    scale = edge / float(min(height, width))
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _letter_box(image: np.ndarray) -> np.ndarray:
    """Pad an HWC image with zeros to a centred square."""
    height, width = image.shape[:2]
    side = max(height, width)
    out = np.zeros((side, side, image.shape[2]), image.dtype)
    top, left = (side - height) // 2, (side - width) // 2
    out[top:top + height, left:left + width] = image
    return out


def shortest_edge_crop(
    image: np.ndarray, shortest_edge: int, crop_fraction: float | None, letter_box: bool = False
) -> np.ndarray:
    """GR00T's albumentations eval transform on a uint8 HWC image: optional letterbox to a
    square, the shortest edge to ``shortest_edge`` (area), a centre crop of ``crop_fraction``
    (floored sides), the shortest edge again. The aspect ratio is kept."""
    if letter_box:
        image = _letter_box(image)
    image = _resize_shortest_edge(np.ascontiguousarray(image), shortest_edge)
    if crop_fraction is not None and 0.0 < crop_fraction < 1.0:
        height, width = image.shape[:2]
        crop_h, crop_w = max(1, int(height * crop_fraction)), max(1, int(width * crop_fraction))
        top, left = (height - crop_h) // 2, (width - crop_w) // 2
        image = image[top:top + crop_h, left:left + crop_w]
    return _resize_shortest_edge(np.ascontiguousarray(image), shortest_edge)


def transformed_camera_image(image: np.ndarray, camera: dict) -> np.ndarray:
    """A uint8 HWC camera image after the contract's geometric transform, for transforms that
    keep the aspect ratio (``resize: shortest_edge_crop``); other images unchanged. The
    compiled image size follows from the camera's size, so a frame of another size is
    refused."""
    if camera.get("resize") != "shortest_edge_crop":
        return image
    expected = (int(camera["source_height"]), int(camera["source_width"]))
    if tuple(image.shape[:2]) != expected:
        raise ValueError(f"Camera {camera['key']}: the frame is {image.shape[0]} x {image.shape[1]}; the model "
                         f"was compiled for {expected[0]} x {expected[1]} frames")
    return shortest_edge_crop(image, int(camera["shortest_edge"]), camera.get("crop_fraction"),
                              bool(camera.get("letter_box", False)))


# cameras[].encoder_resize: the reference's resize to the encoder's size. Both are an
# antialiased bicubic (a = -0.5) on uint8, with integer weights that round differently.
TORCH_BICUBIC = "torch_bicubic"    # torch's uint8 kernel (int16 weights), as torchvision resizes tensors
PILLOW_BICUBIC = "pillow_bicubic"  # Pillow's Image.resize(BICUBIC) (22-bit weights)
ENCODER_RESIZES = (TORCH_BICUBIC, PILLOW_BICUBIC)


def _cubic(x: np.ndarray) -> np.ndarray:
    a = -0.5
    x = np.abs(x)
    near = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    far = (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return np.where(x < 1.0, near, np.where(x < 2.0, far, 0.0))


def _torch_bicubic_pass(size_in: int, size_out: int) -> tuple[int, np.ndarray, np.ndarray]:
    """The weights of one axis of torch's uint8 antialiased bicubic: the precision P, the first
    input sample per output and the integer weights (outputs x taps, 0 past each window). The
    engine's specification and order (runtime/src/vlm/CameraTransform.hpp), in double: NumPy
    evaluates each operation on its own, without fused multiply-add, and the sums run tap by
    tap, so every value rounds as there."""
    scale = size_in / size_out
    stretch = max(scale, 1.0)
    support = 2.0 * stretch
    reciprocal = 1.0 / stretch
    taps = min(size_in, int(np.ceil(support)) * 2 + 1)
    center = (np.arange(size_out) + 0.5) * scale
    first = np.maximum(np.trunc(center - support + 0.5).astype(np.int64), 0)
    end = np.minimum(np.trunc(center + support + 0.5).astype(np.int64), size_in)
    x = first[:, None] + np.arange(taps)[None, :]
    inside = x < end[:, None]
    weights = np.where(inside, _cubic(((x - center[:, None]) + 0.5) * reciprocal), 0.0)
    total = np.zeros(size_out)
    for j in range(taps):
        total = total + weights[:, j]
    normalized = total != 0.0
    weights = np.where(normalized[:, None], weights / np.where(normalized, total, 1.0)[:, None], weights)
    largest = max(0.0, float(weights[normalized].max(initial=0.0)))
    precision = 0
    while precision < 22 and int(0.5 + largest * (1 << (precision + 1))) < (1 << 15):
        precision += 1
    ints = np.trunc(weights * float(1 << precision) + np.where(weights < 0.0, -0.5, 0.5)).astype(np.int32)
    return precision, first, ints


def _torch_bicubic_axis(image: np.ndarray, size: int, axis: int) -> np.ndarray:
    """One pass of the uint8 kernel along ``axis`` (0: rows, 1: columns) of an HWC image: int32
    sums as the kernel's (they cannot overflow) starting at 2^(P - 1), an arithmetic shift by P,
    clamped to uint8."""
    size_in = image.shape[axis]
    precision, first, weights = _torch_bicubic_pass(size_in, size)
    # Taps past the input are 0-weighted; clip their index so the gather stays in range.
    index = np.minimum(first[:, None] + np.arange(weights.shape[1])[None, :], size_in - 1)
    shape = [1, 1, 1]
    shape[axis] = size
    out_shape = list(image.shape)
    out_shape[axis] = size
    sums = np.full(out_shape, 1 << (precision - 1), np.int32)
    term = np.empty(out_shape, np.int32)
    for j in range(weights.shape[1]):
        np.multiply(np.take(image, index[:, j], axis=axis), weights[:, j].reshape(shape), out=term)
        sums += term
    np.right_shift(sums, precision, out=sums)
    return np.clip(sums, 0, 255).astype(np.uint8)


def torch_bicubic(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """torch.nn.functional.interpolate(mode="bicubic", align_corners=False, antialias=True) on a
    uint8 HWC image as torch's integer kernel computes it on x86-64 with AVX2, on every host:
    columns first, then rows, uint8 between the passes, an axis of the same size skipped. A port
    of the engine's resize_bicubic (runtime/src/vlm/CameraTransform.cpp)."""
    out = np.ascontiguousarray(image, np.uint8)
    squeeze = out.ndim == 2
    if squeeze:
        out = out[:, :, None]
    if width != out.shape[1]:
        out = _torch_bicubic_axis(out, width, 1)
    if height != out.shape[0]:
        out = _torch_bicubic_axis(out, height, 0)
    return out[:, :, 0] if squeeze else out


def encoder_resize(image: np.ndarray, height: int, width: int, rule: str) -> np.ndarray:
    """A uint8 HWC image resized to height x width by the named rule, never through an image
    processor (whose resize backend changes between library versions). Pillow's rule is
    Pillow's own call; torch's rule is torch_bicubic above, the same bytes as torch's integer
    kernel on every host."""
    image = np.ascontiguousarray(image, np.uint8)
    if rule not in ENCODER_RESIZES:
        raise ValueError(f"Unknown encoder_resize {rule!r}; expected one of {ENCODER_RESIZES}")
    if image.shape[:2] == (height, width):
        return image
    if rule == PILLOW_BICUBIC:
        from PIL import Image

        return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BICUBIC))
    return torch_bicubic(image, height, width)
