"""GR00T's generated LeRobot pipelines, loaded and run by LeRobot itself.

Runs in a LeRobot environment (LeRobot 0.7 with torch) from the repository root:

    python -m pytest -o addopts= tests/compilation/lerobot

CI does not run it (the compiler unit job has no LeRobot); it is a manual check.

The module under test imports only NumPy and safetensors and is loaded by path, so the
compiler (and its front end) need not be installed there.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

HORIZON = 16
GROUPS = [("single_arm", 5), ("gripper", 1)]
RELATIVE = [True] * 5 + [False]


def _writer():
    path = Path(__file__).resolve().parents[3] / "sima_lmm" / "model" / "action" / "gr00t_lerobot.py"
    spec = importlib.util.spec_from_file_location("gr00t_lerobot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Without a dataset the names are synthetic; with one they are the dataset's (SO-101 here).
SO101_NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos",
               "gripper.pos"]


@pytest.mark.parametrize("dataset_names", [False, True])
def test_lerobot_runs_the_generated_pipelines_as_the_contract_computes(tmp_path, dataset_names):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.processor.factory import load_pretrained_policy_processors

    writer = _writer()
    rng = np.random.default_rng(0)
    width = sum(w for _, w in GROUPS)
    state_low = rng.uniform(-50, 0, width).astype(np.float32)
    action_low = rng.uniform(-5, 0, (HORIZON, width)).astype(np.float32)
    stats = {
        "state_low": state_low, "state_high": state_low + rng.uniform(1, 50, width).astype(np.float32),
        "action_low": action_low,
        "action_high": action_low + rng.uniform(1, 5, (HORIZON, width)).astype(np.float32),
    }
    names = SO101_NAMES if dataset_names else writer.action_names(GROUPS)
    writer.write_lerobot_pipelines(tmp_path, stats, RELATIVE, names)
    preprocessor, postprocessor = load_pretrained_policy_processors(tmp_path)
    assert preprocessor.steps[2].action_names == names

    state = rng.uniform(-60, 60, width).astype(np.float32)
    batch = preprocessor({"observation.state": torch.from_numpy(state)})
    low, high = stats["state_low"], stats["state_high"]
    np.testing.assert_allclose(batch["observation.state"].numpy()[0], 2 * (state - low) / (high - low) - 1,
                               rtol=1e-5, atol=1e-5)

    # The engine's arithmetic (policy contract): per-step unnormalization, then the raw state
    # added at relative_state_index for relative values.
    normalized = rng.uniform(-1, 1, (1, HORIZON, width)).astype(np.float32)
    actions = postprocessor(torch.from_numpy(normalized)).numpy()
    low, high = stats["action_low"], stats["action_high"]
    expected = (normalized + 1) / 2 * (high - low) + low
    relative_state_index = [d if relative else -1 for d, relative in enumerate(RELATIVE)]
    for d, index in enumerate(relative_state_index):
        if index >= 0:
            expected[..., d] += state[index]
    np.testing.assert_allclose(actions, expected, rtol=1e-5, atol=1e-4)


def test_action_names_survive_lerobot_exclusion_by_substring():
    writer = _writer()
    groups = [("arm", 12), ("left_arm", 2)]
    names = writer.action_names(groups)
    assert not any(a != b and a in b for a in names for b in names)
