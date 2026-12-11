"""LeRobot processor pipelines for a GR00T checkpoint, written from its statistics.

GR00T checkpoints ship no LeRobot processor files, so LLiMa writes a minimal pair from core
LeRobot steps. This module imports only NumPy and safetensors, so a LeRobot environment can
load it by path to check the files with LeRobot's own loader
(tests/compilation/lerobot/test_gr00t_pipelines.py).
"""

import json
from pathlib import Path

import numpy as np


def action_names(groups: list[tuple[str, int]]) -> list[str]:
    """Names for checkpoints compiled without a dataset: one per action value,
    "<index>:<group>.<i>" with a fixed-width index.

    LeRobot's relative_actions_processor excludes every action whose lowercased name
    contains an excluded name, so no name may be part of another: the fixed-width index
    before ":" makes each name unique from its first character (keys hold no ":").
    """
    total = sum(width for _, width in groups)
    digits = len(str(max(total - 1, 0)))
    names, index = [], 0
    for key, width in groups:
        if ":" in key:
            raise ValueError(f"GR00T action group {key!r} holds ':'")
        for i in range(width):
            names.append(f"{index:0{digits}d}:{key}.{i}")
            index += 1
    return names


def write_lerobot_pipelines(
    directory: Path,
    stats: dict[str, np.ndarray],
    relative_mask: list[bool],
    names: list[str],
) -> None:
    """policy_preprocessor.json and policy_postprocessor.json with their statistics files.

    QUANTILES normalization with q01/q99 = the contract's low/high reproduces GR00T's
    affine normalization, per horizon step for actions ([horizon, A] statistics broadcast
    over the [batch, horizon, A] chunk); relative actions become absolute with the raw
    state the preprocessor cached. LeRobot does not clip normalized values; the engine
    applies normalization.clip.
    """
    from safetensors.numpy import save_file

    state_width = int(stats["state_low"].shape[0])
    action_width = int(stats["action_low"].shape[-1])
    if not action_width == len(relative_mask) == len(names) or (any(relative_mask) and state_width != action_width):
        raise ValueError(
            f"State/action widths {state_width}/{action_width} do not fit {len(names)} action names"
            + (" with relative actions" if any(relative_mask) else "")
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    relative = any(relative_mask)
    excluded = [name for name, rel in zip(names, relative_mask, strict=True) if not rel]
    # LeRobot keeps a value absolute when its lowercased name contains an excluded name.
    for name in excluded:
        for other, rel in zip(names, relative_mask, strict=True):
            if rel and name.lower() in other.lower():
                raise ValueError(
                    f"Action {other!r} is relative but contains the absolute action's name {name!r}; "
                    "LeRobot's relative_actions_processor would keep both absolute"
                )

    def normalizer(registry_name, key, feature_type, low, high, pipeline, index):
        state_file = f"{pipeline}_step_{index}_{registry_name}.safetensors"
        save_file(
            {f"{key}.q01": np.ascontiguousarray(low, np.float32),
             f"{key}.q99": np.ascontiguousarray(high, np.float32)},
            str(directory / state_file),
        )
        return {
            "registry_name": registry_name,
            "config": {
                "eps": 1e-8,
                "features": {key: {"type": feature_type, "shape": [low.shape[-1]]}},
                "norm_map": {feature_type: "QUANTILES"},
            },
            "state_file": state_file,
        }

    pre = [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {"registry_name": "to_batch_processor", "config": {}},
        {"registry_name": "relative_actions_processor",
         "config": {"enabled": relative, "exclude_joints": excluded, "action_names": names}},
        {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": None}},
    ]
    pre.append(normalizer("normalizer_processor", "observation.state", "STATE",
                          stats["state_low"], stats["state_high"], "policy_preprocessor", len(pre)))
    post = [normalizer("unnormalizer_processor", "action", "ACTION",
                       stats["action_low"], stats["action_high"], "policy_postprocessor", 0)]
    post += [
        {"registry_name": "absolute_actions_processor", "config": {"enabled": relative}},
        {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": None}},
    ]
    for name, steps in (("policy_preprocessor", pre), ("policy_postprocessor", post)):
        document = json.dumps({"name": name, "steps": steps}, indent=2)
        (directory / f"{name}.json").write_text(document + "\n")
