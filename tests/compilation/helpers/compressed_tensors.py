"""Write linears in the compressed-tensors layout llm-compressor exports (symmetric, INT32-packed)."""

import numpy as np


def pack_int32(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack signed codes [rows, columns] into INT32 words along the columns, lowest bits first
    (the inverse of compressed_tensors' unpack_from_int32)."""
    per_word = 32 // bits
    rows, columns = codes.shape
    unsigned = (codes.astype(np.int64) + (1 << (bits - 1))) & ((1 << bits) - 1)
    unsigned = np.pad(unsigned, ((0, 0), (0, -columns % per_word))).reshape(rows, -1, per_word)
    words = sum(unsigned[:, :, i] << (bits * i) for i in range(per_word))
    return words.astype(np.uint32).view(np.int32)


def quantize_linear(name: str, weight: np.ndarray, bits: int = 8) -> dict[str, np.ndarray]:
    """The stored tensors of one linear quantized per output channel: ``<name>.weight_packed``,
    ``.weight_scale`` [rows, 1] and ``.weight_shape``."""
    top = (1 << (bits - 1)) - 1
    scale = (np.abs(weight).max(axis=1, keepdims=True) / top).astype(np.float32)
    codes = np.clip(np.round(weight / scale), -top, top).astype(np.int8)
    return {f"{name}.weight_packed": pack_int32(codes, bits), f"{name}.weight_scale": scale,
            f"{name}.weight_shape": np.asarray(weight.shape, np.int64)}


def quantization_config(bits: int = 8) -> dict:
    """A config.json quantization_config for per-channel symmetric weights of ``bits``."""
    return {"quant_method": "compressed-tensors", "config_groups": {"group_0": {
        "targets": ["Linear"], "weights": {"num_bits": bits, "symmetric": True, "strategy": "channel"}}}}
