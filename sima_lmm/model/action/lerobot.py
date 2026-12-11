"""Readers for LeRobot policy checkpoints shared by LeRobot-based families."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action.conditioning import EulerSchedule
from sima_lmm.model.action.family import copy_lerobot_policy_files

# LeRobot NormalizationMode -> the contract's mode and the statistics it needs.
_NORMALIZATION_MODES: dict[str, tuple[str, tuple[str, ...]]] = {
    "IDENTITY": ("identity", ()),
    "MEAN_STD": ("mean_std", ("mean", "std")),
    "MIN_MAX": ("min_max", ("min", "max")),
    "QUANTILES": ("quantiles", ("q01", "q99")),
    "QUANTILE10": ("quantiles", ("q10", "q90")),
}


def _processor(checkpoint: Path, name: str) -> dict[str, Any]:
    path = Path(checkpoint) / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{checkpoint} has no {path.name}; LeRobot saves it with the policy")
    return json.loads(path.read_text())


def processor_step(checkpoint: Path, processor: str, registry_name: str) -> dict[str, Any] | None:
    """The first step of a saved processor pipeline with this registry name, or None."""
    for step in _processor(checkpoint, processor).get("steps", []):
        if step.get("registry_name") == registry_name:
            return step
    return None


def normalization(
    checkpoint: Path, key: str, feature_type: str, *, processor: str, registry_name: str
) -> dict[str, Any]:
    """How the saved pipeline normalizes one feature: mode, statistics and their source file."""
    step = processor_step(checkpoint, processor, registry_name)
    if step is None:
        raise ValueError(f"{checkpoint}/{processor}.json has no {registry_name} step")
    config = step.get("config", {})
    mode_name = config.get("norm_map", {}).get(feature_type, "IDENTITY")
    if mode_name not in _NORMALIZATION_MODES:
        raise ValueError(f"Unsupported LeRobot normalization {mode_name} for {key}")
    mode, statistics = _NORMALIZATION_MODES[mode_name]
    document: dict[str, Any] = {"key": key, "mode": mode, "eps": float(config.get("eps", 1e-8))}
    if statistics:
        from safetensors.numpy import load_file

        state_file = step.get("state_file")
        if not state_file or not (Path(checkpoint) / state_file).is_file():
            raise FileNotFoundError(f"{processor}.json names statistics file {state_file!r}, not found")
        stats = load_file(str(Path(checkpoint) / state_file))
        for name in statistics:
            tensor = stats.get(f"{key}.{name}")
            if tensor is None:
                raise ValueError(f"{state_file} has no {key}.{name}")
            document[name] = np.asarray(tensor, np.float64).reshape(-1).tolist()
        document["source"] = state_file
    return document


def processor_config(checkpoint: Path, processor: str, registry_name: str) -> dict[str, Any]:
    step = processor_step(checkpoint, processor, registry_name)
    return {} if step is None else dict(step.get("config", {}))


# ------------------------------------------------------------- shared family rules

STATE_KEY = "observation.state"
ACTION_KEY = "action"
# LeRobot fills these slots with masked padding in every request, so they are not compiled.
EMPTY_CAMERA_PREFIX = "observation.images.empty_camera_"


def camera_keys(policy: dict[str, Any]) -> list[str]:
    """Real cameras in the order the model consumes them (config.json VISUAL input features,
    ``empty_camera_*`` slots left out)."""
    features = policy.get("input_features") or {}
    return [key for key, feature in features.items()
            if feature.get("type") == "VISUAL" and not key.startswith(EMPTY_CAMERA_PREFIX)]


def feature_size(policy: dict[str, Any], key: str) -> int:
    """Values of a one-dimensional input or output feature of config.json."""
    features = {**(policy.get("input_features") or {}), **(policy.get("output_features") or {})}
    if key not in features:
        raise ValueError(f"config.json has no feature {key}")
    shape = list(features[key]["shape"])
    if len(shape) != 1:
        raise ValueError(f"config.json feature {key} must be one-dimensional, got shape {shape}")
    return int(shape[0])


def euler_integrator(num_steps: int) -> EulerSchedule:
    """LeRobot's flow-matching schedule: Euler steps from t = 1 (noise) to t = 0."""
    return EulerSchedule(num_steps, t_start=1.0, dt=-1.0 / num_steps)


def instruction_max_tokens(checkpoint: Path, trained: int) -> int:
    """The saved tokenizer step's max_length, which must be the length the model was trained for."""
    tokenizer = processor_config(checkpoint, "policy_preprocessor", "tokenizer_processor")
    max_tokens = int(tokenizer.get("max_length", trained))
    if max_tokens != trained:
        raise ValueError(f"the tokenizer pads to {max_tokens} tokens but the model was trained for {trained}")
    return max_tokens


def camera_entry(policy: dict[str, Any], key: str, order: int, height: int, width: int,
                 padding: str) -> dict[str, Any]:
    """The policy contract's entry of one camera: resize_with_pad to [height, width]
    (bilinear, black, ``padding`` one of image.PADDING_*) and [0, 1] -> [-1, 1]."""
    _, source_height, source_width = (policy.get("input_features") or {})[key].get("shape", [3, height, width])
    return {
        "key": key, "order": order, "height": height, "width": width,
        "source_height": int(source_height), "source_width": int(source_width),
        "resize": "resize_with_pad", "padding": padding, "interpolation": "bilinear",
        "range": [-1.0, 1.0], "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
        "missing_camera_value": -1.0, "optional": True,
    }


def io_contract(checkpoint: Path, policy: dict[str, Any], horizon: int) -> dict[str, Any]:
    """The policy contract's ``state``, ``actions`` and ``normalization`` blocks: sizes from
    config.json, lanes from max_state_dim / max_action_dim, statistics from the saved
    normalizer and unnormalizer steps."""
    return {
        "state": {"key": STATE_KEY, "size": feature_size(policy, STATE_KEY),
                  "padded_size": int(policy.get("max_state_dim", 32))},
        "actions": {"key": ACTION_KEY, "size": feature_size(policy, ACTION_KEY), "horizon": horizon,
                    "padded_size": int(policy.get("max_action_dim", 32))},
        "normalization": {
            "state": normalization(checkpoint, STATE_KEY, "STATE", processor="policy_preprocessor",
                                   registry_name="normalizer_processor"),
            "action": normalization(checkpoint, ACTION_KEY, "ACTION", processor="policy_postprocessor",
                                    registry_name="unnormalizer_processor"),
        },
    }


def siglip_processor_config(height: int, width: int) -> dict[str, Any]:
    """preprocessor_config.json of a SigLIP-style image processor ([-1, 1] at height x width)."""
    return {
        "image_processor_type": "SiglipImageProcessor", "do_resize": True, "do_rescale": True,
        "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "rescale_factor": 1 / 255, "resample": 2, "size": {"height": height, "width": width},
    }


def copy_policy_files(checkpoint: Path, directory: Path) -> None:
    """Copy the checkpoint's LeRobot processor files and license notices into ``directory``;
    the two pipelines must exist."""
    for required in ("policy_preprocessor.json", "policy_postprocessor.json"):
        if not (Path(checkpoint) / required).is_file():
            raise FileNotFoundError(f"{checkpoint} has no {required}; LeRobot saves it with the policy")
    copy_lerobot_policy_files(checkpoint, directory)
