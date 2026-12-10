"""Rowwise weight-only storage for the ZONOS backbone host experiment."""

from pathlib import Path
import os
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def is_shared_projection(name):
    return name == "lm.multi_output.weight" or (
        name.startswith("lm.layers.")
        and name.endswith(
            (
                ".attention.in_proj.weight",
                ".attention.wo.weight",
                ".attention.wq.weight",
                ".attention.wkv.weight",
                ".attention.gater.weight",
                ".feed_forward.w_in.weight",
                ".feed_forward.w_out.weight",
                ".feed_forward.latent_up.weight",
                ".feed_forward.latent_down.weight",
            )
        )
    )


def quantize_rows(weights):
    x = np.asarray(weights, dtype=np.float32)
    if x.ndim < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite output-major matrix weights")
    scale = np.max(np.abs(x), axis=-1, keepdims=True) / np.float32(127)
    scale = np.where(scale == 0, np.float32(1), scale)
    return np.rint(x / scale).clip(-127, 127).astype(np.int8), scale


def write_int8_overlay(source, path, revision):
    """Build a scale-validated local overlay for an immutable source revision."""
    arrays = {}
    for name, shape in source.shapes.items():
        if ".experts." not in name and not is_shared_projection(name):
            continue
        t = source.tensor(name)
        w = np.empty(shape, np.int8)
        s = np.empty((*shape[:-1], 1), np.float32)
        # Bound temporary memory for the packed 64-expert banks.
        for i in range(shape[0]) if t.ndim > 2 else (slice(None),):
            x = t[i].float().numpy()
            w[i], s[i] = quantize_rows(x)
            if not np.all(np.abs(w[i].astype(np.float32) * s[i] - x) <= s[i] * 0.5001):
                raise ValueError(f"Quantization check failed for {name}")
        arrays[name] = w
        arrays[name + ".scale"] = s
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        save_file(
            arrays,
            str(temp),
            metadata={"revision": revision, "format": "zonos-rowwise-w8-v1"},
        )
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class ZonosInt8Weights:
    def __init__(self, source, path, *, revision, shared=False, head_only=False):
        self.source = source
        if shared and head_only:
            raise ValueError("Choose all shared projections or just the audio head")
        self.shared = shared
        self.head_only = head_only
        self.file = safe_open(str(path), framework="numpy")
        if self.file.metadata() != {
            "revision": revision,
            "format": "zonos-rowwise-w8-v1",
        }:
            raise ValueError("Mismatched ZONOS INT8 overlay revision or format")
        for name, shape in source.shapes.items():
            if ".experts." in name or self._shared_key(name):
                for key, dims, typ in (
                    (name, shape, "I8"),
                    (name + ".scale", (*shape[:-1], 1), "F32"),
                ):
                    t = self.file.get_slice(key)
                    if tuple(t.get_shape()) != dims or t.get_dtype() != typ:
                        raise ValueError(f"Invalid INT8 overlay tensor {key}")

    def _shared_key(self, key):
        return (self.shared and is_shared_projection(key)) or (
            self.head_only and key == "lm.multi_output.weight"
        )

    def projection(self, name):
        key, indices = self.source.views.get(name, (name, ()))
        if self._shared_key(key) or (indices and ".experts." in key):

            def read(k):
                return (
                    self.file.get_slice(k)[indices]
                    if indices
                    else self.file.get_tensor(k)
                )

            return read(key + ".scale"), read(key)
        return None

    def expert_matrix(self, layer, expert, kind):
        name = f"lm.layers.{layer}.feed_forward.experts.{kind}"
        return self.file.get_slice(name + ".scale")[expert], self.file.get_slice(name)[
            expert
        ]
