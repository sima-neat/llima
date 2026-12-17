"""A policy checkpoint viewed in LLiMa's tensor layout, without rewriting it."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open

from sima_lmm.hf.hf_transformer import (
    HF_SINGLE_MODEL_FILENAME, HF_WEIGHT_INDEX_FILENAME, CompressedTensorsConfig, LocalHuggingFaceModel,
)
from sima_lmm.logging import sima_log_info


def _rename(stored: str, renames: Sequence[tuple[str, str | None]]) -> tuple[int, str | None]:
    """(index of the first matching prefix rule, canonical name or None)."""
    for index, (old, new) in enumerate(renames):
        if stored.startswith(old):
            return index, None if new is None else new + stored[len(old):]
    return len(renames), None


def canonical_name(stored: str, renames: Sequence[tuple[str, str | None]]) -> str | None:
    """Canonical name of a stored tensor by the first matching prefix rule, or None."""
    return _rename(stored, renames)[1]


def _shards(checkpoint: Path) -> dict[str, Path]:
    single = checkpoint / HF_SINGLE_MODEL_FILENAME
    if single.is_file():
        return {single.name: single}
    index = checkpoint / HF_WEIGHT_INDEX_FILENAME
    if not index.is_file():
        raise FileNotFoundError(
            f"{checkpoint} has neither {HF_SINGLE_MODEL_FILENAME} nor {HF_WEIGHT_INDEX_FILENAME}"
        )
    names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    shards = {name: checkpoint / name for name in names}
    missing = [name for name, path in shards.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing weight files in {checkpoint}: {', '.join(missing)}")
    return shards


def checkpoint_view(
    checkpoint: Path,
    config: dict[str, Any],
    renames: Sequence[tuple[str, str | None]],
    staging: Path,
    quantization_config: dict[str, Any] | None = None,
    ties: Collection[str] = (),
) -> LocalHuggingFaceModel:
    """The checkpoint's tensors under canonical names, read in place.

    Args:
        checkpoint: Directory with model.safetensors or a sharded index.
        config: The Hugging Face config the graphs are built from.
        renames: (stored prefix, canonical prefix or None to hide), first match wins.
        staging: Directory holding the config, tokenizer and processor files LLiMa copies.
        quantization_config: The checkpoint's compressed-tensors quantization_config, if any.
        ties: Canonical tensors that several stored tensors may provide (a tied embedding stored
            as the LM head); the earliest rule wins. Any other competition is an error.
    """
    checkpoint = Path(checkpoint)
    shards = _shards(checkpoint)
    chosen: dict[str, tuple[int, str, str]] = {}  # canonical -> (rule, stored, shard)
    competing: dict[str, list[str]] = {}
    hidden = 0
    for shard_name, path in shards.items():
        with safe_open(path, framework="numpy") as handle:
            for stored in handle.keys():
                rule, name = _rename(stored, renames)
                if name is None:
                    hidden += 1
                    continue
                if name in chosen:
                    competing.setdefault(name, [chosen[name][1]]).append(stored)
                if name not in chosen or rule < chosen[name][0]:
                    chosen[name] = (rule, stored, shard_name)
    untied = {name: stored for name, stored in competing.items() if name not in ties}
    if untied:
        name, stored = next(iter(untied.items()))
        raise ValueError(
            f"{checkpoint}: {len(untied)} canonical tensors have several stored sources, e.g. {name} from "
            f"{', '.join(sorted(stored))}; the family's weight renames must map each stored tensor to its own name"
        )
    weight_map = {name: shard for name, (_, _, shard) in chosen.items()}
    stored_names = {name: stored for name, (_, stored, _) in chosen.items()}
    sima_log_info("Checkpoint %s: %d tensors used, %d not used by LLiMa", checkpoint, len(weight_map), hidden)
    compressed = CompressedTensorsConfig.from_hf_config(
        {"quantization_config": quantization_config} if quantization_config else {}
    )
    return LocalHuggingFaceModel(
        hf_cache=Path(staging),
        weights=shards,
        config=config,
        weight_map=weight_map,
        metadata={"source": str(checkpoint)},
        layer_names={},
        compressed_tensors_config=compressed,
        stored_names=stored_names,
    )


def renamed_view(model: LocalHuggingFaceModel) -> dict[str, str]:
    """The canonical -> stored name map of a checkpoint_view; refuses any other model."""
    if getattr(model, "stored_names", None) is None:
        raise ValueError(
            "action models read checkpoints through checkpoint_view (canonical names mapped to stored "
            "ones); this LocalHuggingFaceModel has no renamed view"
        )
    return model.stored_names


def linear_of(tensor: str) -> str:
    """The linear a weight tensor belongs to: ``m.weight`` and ``m.weight_packed`` -> ``m``."""
    return tensor.removesuffix("_packed").removesuffix(".weight")


def stored_linear(model: LocalHuggingFaceModel, module: str) -> str:
    """A canonical linear's name as the checkpoint stores it."""
    stored = renamed_view(model)
    weight = f"{module}.weight"
    return linear_of(stored.get(weight) or stored.get(f"{weight}_packed") or weight)


def tensor_shapes(model: LocalHuggingFaceModel) -> dict[str, tuple[int, ...]]:
    """Shape of every canonical tensor, read from the safetensors headers (no data is loaded).
    A compressed-tensors linear is listed under ``<module>.weight`` with its original shape."""
    stored_names = renamed_view(model)
    by_shard: dict[str, list[str]] = {}
    for name, shard in model.weight_map.items():
        by_shard.setdefault(shard, []).append(name)
    shapes: dict[str, tuple[int, ...]] = {}
    for shard, names in by_shard.items():
        with safe_open(model.weights[shard], framework="numpy") as handle:
            for name in names:
                stored = stored_names.get(name, name)
                if name.endswith(".weight_shape"):
                    module = name.removesuffix(".weight_shape")
                    shapes[f"{module}.weight"] = tuple(int(v) for v in handle.get_tensor(stored))
                else:
                    shapes.setdefault(name, tuple(handle.get_slice(stored).get_shape()))
    return shapes


def float_param(model: LocalHuggingFaceModel, name: str) -> np.ndarray:
    """A tensor as FP32, dequantizing compressed-tensors weights (scale x code per group)."""
    value = model.load_np_param(name)
    if not isinstance(value, tuple):
        return np.asarray(value, np.float32)
    scale, codes, *group = value
    codes = np.asarray(codes, np.float32)
    rows, columns = codes.shape
    scale = np.asarray(scale, np.float32).reshape(rows, -1)
    if scale.shape[1] == 1:
        return codes * scale
    size = int(group[0]) if group else columns // scale.shape[1]
    if columns % size or columns // size != scale.shape[1]:
        raise ValueError(
            f"{name}: {columns} input channels with {scale.shape[1]} scales per row and group size {size}; "
            "the group size must divide the input channels"
        )
    return (codes.reshape(rows, -1, size) * scale[:, :, None]).reshape(rows, columns)


def stored_weight_bits(model: LocalHuggingFaceModel, module: str) -> int | None:
    """Bits of a compressed-tensors linear's stored weight codes; None for a float weight."""
    stored_names = renamed_view(model)
    packed = f"{module}.weight_packed"
    if packed not in model.weight_map:
        return None
    path = model.weights[model.weight_map[packed]]
    with safe_open(path, framework="numpy") as handle:
        packed_shape = handle.get_slice(stored_names.get(packed, packed)).get_shape()
        shape_name = f"{module}.weight_shape"
        original = [int(v) for v in handle.get_tensor(stored_names.get(shape_name, shape_name))]
    return packed_bits(module, list(packed_shape), original)


def packed_bits(module: str, packed_shape: list[int], original: list[int]) -> int:
    """Bits per code of INT32-packed weights [rows, columns * bits / 32]; refuses padded packing."""
    rows, columns = original
    for bits in (4, 8):
        if packed_shape == [rows, columns * bits // 32] and columns * bits % 32 == 0:
            return bits
    raise ValueError(
        f"{module}: packed weights {packed_shape} for a [{rows}, {columns}] linear are not 4 or 8 bits per "
        "code without padding; packing that pads columns is not supported"
    )
