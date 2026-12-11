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


def encoder_resize(image: np.ndarray, height: int, width: int, rule: str) -> np.ndarray:
    """A uint8 HWC image resized to height x width by the named rule, each library called
    directly (never through an image processor, whose resize backend changes between
    library versions).

    torch's rule is its integer kernel, which exists only on CPUs with AVX2: elsewhere torch
    falls back to a float path that rounds differently, so it is refused there.
    """
    image = np.ascontiguousarray(image, np.uint8)
    if rule not in ENCODER_RESIZES:
        raise ValueError(f"Unknown encoder_resize {rule!r}; expected one of {ENCODER_RESIZES}")
    if image.shape[:2] == (height, width):
        return image
    if rule == PILLOW_BICUBIC:
        from PIL import Image

        return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BICUBIC))
    import torch
    import torch.nn.functional as F

    capability = torch.backends.cpu.get_cpu_capability()
    if capability not in ("AVX2", "AVX512"):
        raise RuntimeError(f"torch reports CPU capability {capability}: its uint8 bicubic is not the integer "
                           "kernel the reference used (AVX2), so the resize would round differently")
    tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
    resized = F.interpolate(tensor, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
    return resized[0].permute(1, 2, 0).numpy()
