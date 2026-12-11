"""Action-model fixtures: the policy contract's host steps, the LeRobot dataset reader and the
float reference's expert."""

import numpy as np
import pytest

from sima_lmm.model.action.fixtures import LeRobotDataset, envelope_of, robot_contract
from sima_lmm.model.action.host_engine import normalize, prompt_text, unnormalize
from sima_lmm.model.action.image import resize_with_pad
from tests.compilation.helpers.lerobot_dataset import write_dataset

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("spec", [
    {"mode": "mean_std", "mean": [1.0, -2.0], "std": [2.0, 0.5], "eps": 1e-8},
    {"mode": "min_max", "min": [-1.0, 0.0], "max": [3.0, 2.0], "eps": 1e-8},
    {"mode": "quantiles", "q01": [-1.0, 0.0], "q99": [3.0, 2.0], "eps": 1e-8},
    {"mode": "identity"},
])
def test_normalization_round_trips(spec):
    values = np.array([0.5, 1.5], np.float32)
    np.testing.assert_allclose(unnormalize(normalize(values, spec), spec), values, rtol=1e-6, atol=1e-6)


def test_mean_std_normalization_matches_lerobot():
    spec = {"mode": "mean_std", "mean": [1.0], "std": [2.0], "eps": 1e-8}
    np.testing.assert_allclose(normalize(np.array([5.0]), spec), [(5.0 - 1.0) / (2.0 + 1e-8)])


def test_pi05_prompt_discretizes_the_normalized_state():
    spec = {"template": "Task: {task}, State: {state};\nAction: ", "state_bins": 256, "state_range": [-1.0, 1.0],
            "clean_text": {"strip": True, "replace": [["_", " "], ["\n", " "]]}}
    state = np.array([-1.0, 0.0, 0.999, -0.5], np.float32)
    bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1  # LeRobot Pi05PrepareStateTokenizer
    assert prompt_text("  pick_up\nthe cube ", state, spec) == \
        f"Task: pick up the cube, State: {' '.join(map(str, bins))};\nAction: "


def test_resize_with_pad_keeps_aspect_and_places_the_padding():
    wide, tall = np.ones((100, 200, 3), np.float32), np.ones((200, 100, 3), np.float32)
    out = resize_with_pad(wide, 50, 50, "center")
    assert out.shape == (50, 50, 3)
    assert out[:12].max() == 0 and out[13:37].min() == 1 and out[38:].max() == 0
    # LeRobot's resize_with_pad (SmolVLA): padding above and left, the image at the bottom right.
    left_top = resize_with_pad(wide, 50, 50, "left_top")
    assert left_top[:25].max() == 0 and left_top[25:].min() == 1
    left_top = resize_with_pad(tall, 50, 50, "left_top")
    assert left_top[:, :25].max() == 0 and left_top[:, 25:].min() == 1
    with pytest.raises(ValueError, match="Unknown padding 'top_left'"):
        resize_with_pad(wide, 50, 50, "top_left")


def test_envelopes_follow_the_compiled_precisions():
    assert envelope_of(["BF16", "A_BF16_W_INT8"])["max_mean_abs"] == 0.03
    assert envelope_of(["BF16"])["min_cosine"] == 0.999
    int4 = envelope_of(["A_BF16_W_INT4", "A_BF16_W_INT8", "BF16"])
    assert (int4["precision"], int4["gate"]) == ("A_BF16_W_INT4", True)  # the loosest precision present
    assert (int4["min_cosine"], int4["max_mean_abs"]) == (0.995, 0.03)    # the fixed-point bar, as INT8
    from sima_lmm.model.action.fixtures import fidelity_report

    results = {"s00": (np.ones((2, 2)), np.ones((2, 2)))}
    assert "pass" not in fidelity_report(results, {"precision": "A_BF16_W_INT4", "gate": False})["gate"]


@pytest.fixture
def dataset(tmp_path):
    """A two-episode LeRobot v3 dataset with one 16 x 16 camera at 10 fps."""
    pytest.importorskip("av")
    return write_dataset(tmp_path / "ds")


def test_dataset_frames_and_robot_section(dataset):
    data = LeRobotDataset(dataset)
    frames = data.frames(3, "observation.state", {"observation.images.cam": "observation.images.cam"})
    assert [(f.episode, f.frame, f.task) for f in frames] == [(0, 0, "pick"), (1, 0, "place"), (1, 3, "place")]
    # Frame 6 of the video is episode 1, frame 3: grey level 180 (lossy codec).
    assert abs(int(frames[2].images["observation.images.cam"].mean()) - 180) <= 8
    np.testing.assert_allclose(frames[2].state, [1.3, -2.0], rtol=1e-6)
    robot = robot_contract(data, "observation.state", "action")
    assert robot["fps"] == 10 and robot["joint_names"] == ["a", "b"] and robot["action_names"] is None
    np.testing.assert_allclose(robot["rest_pose"], [0.5, 1.0])


def test_normalization_follows_lerobot_epsilon_rules():
    # LeRobot: mean_std divides by std + eps and unnormalizes as x * std + mean; range modes
    # use the plain spread and substitute eps only for a zero spread.
    eps = 1e-3  # large enough to see
    spec = {"mode": "mean_std", "mean": [1.0], "std": [2.0], "eps": eps}
    np.testing.assert_allclose(normalize(np.array([5.0]), spec), [4.0 / (2.0 + eps)], rtol=1e-6)
    np.testing.assert_allclose(unnormalize(np.array([1.5]), spec), [1.5 * 2.0 + 1.0], rtol=1e-6)
    spec = {"mode": "quantiles", "q01": [0.0, 1.0], "q99": [4.0, 1.0], "eps": eps}
    np.testing.assert_allclose(normalize(np.array([1.0, 1.0]), spec), [2 * 1.0 / 4.0 - 1, 2 * 0.0 / eps - 1])
    np.testing.assert_allclose(unnormalize(np.array([0.0, 0.0]), spec), [2.0, 1.0 + eps / 2], rtol=1e-6)


@pytest.mark.parametrize("shape", ["per_dimension", "per_step"])
def test_no_range_dimensions_normalize_to_zero_and_back_to_low(shape):
    low, high = [0.25, 1.5, -2.0], [4.25, 1.5, -2.0]  # dimensions 1 and 2 have no range
    no_range = [False, True, True]
    if shape == "per_step":
        low, high, no_range = [low, low], [high, high], [no_range, no_range]
    spec = {"mode": "min_max", "min": low, "max": high, "no_range": no_range}
    x = np.array([2.25, 7.0, -2.0] if shape == "per_dimension" else [[2.25, 7.0, -2.0]] * 2)
    y = normalize(x, spec)
    np.testing.assert_array_equal(y[..., 1:], 0.0)
    np.testing.assert_allclose(y[..., 0], 2 * (2.25 - 0.25) / 4.0 - 1)
    back = unnormalize(np.array([0.5, 0.9, -0.3] if shape == "per_dimension" else [[0.5, 0.9, -0.3]] * 2), spec)
    low_bits = np.broadcast_to(np.float32([1.5, -2.0]), back[..., 1:].shape)
    np.testing.assert_array_equal(back[..., 1:], low_bits)  # exactly low
    np.testing.assert_allclose(back[..., 0], 1.5 / 2 * 4.0 + 0.25)


def test_the_contract_mask_must_fit_and_cover_zero_spreads():
    from sima_lmm.model.action.action_model import check_policy_contract

    def contract(**state):
        spec = {"mode": "min_max", "min": [0.0, 1.0], "max": [2.0, 1.0], **state}
        return {"actions": {"size": 1, "horizon": 2}, "state": {"size": 2},
                "normalization": {"state": spec}}

    check_policy_contract(contract())                               # no field: LeRobot's eps rule
    check_policy_contract(contract(no_range=[False, True]))
    check_policy_contract(contract(no_range=[True, True]))          # the mask is authoritative
    with pytest.raises(ValueError, match="no_range must be booleans of the bounds' shape"):
        check_policy_contract(contract(no_range=[True]))
    with pytest.raises(ValueError, match=r"no range in float32 at \[1\] but no_range does not list it"):
        check_policy_contract(contract(no_range=[False, False]))
    # Bounds that differ only below float32 precision have no range on the device.
    tiny = {"mode": "min_max", "min": [0.0, 1.0], "max": [2.0, 1.0 + 1e-12], "no_range": [False, False]}
    with pytest.raises(ValueError, match="no range in float32 at"):
        check_policy_contract({"actions": {"size": 1, "horizon": 2}, "state": {"size": 2},
                               "normalization": {"state": tiny}})


def test_no_range_needs_a_range_mode():
    from sima_lmm.model.action.action_model import check_policy_contract
    from sima_lmm.model.action.host_engine import range_bounds

    spec = {"mode": "mean_std", "mean": [0.0], "std": [1.0], "no_range": [True]}
    with pytest.raises(ValueError, match="no_range applies to the range modes"):
        range_bounds(spec)
    with pytest.raises(ValueError, match="no_range applies to the range modes"):
        check_policy_contract({"actions": {"size": 1, "horizon": 2}, "state": {"size": 1},
                               "normalization": {"state": spec}})


@pytest.mark.parametrize("side", ["right", "left"])
def test_over_long_instructions_are_truncated_as_in_training(tmp_path, side, caplog):
    from transformers import AutoTokenizer

    from sima_lmm.model.action.host_engine import truncate_tokens
    from tests.compilation.helpers.tiny_pi05 import _tokenizer

    _tokenizer(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    text = "pick the cube 1 2 3 4 5 6 7"
    content = tokenizer(text, add_special_tokens=False)["input_ids"]
    spec = {"max_tokens": 5, "truncation": side, "add_bos": True}
    ids = truncate_tokens(tokenizer, text, spec)
    kept = content[:4] if side == "right" else content[-4:]
    assert ids.tolist() == [tokenizer.bos_token_id] + kept
    assert truncate_tokens(tokenizer, "pick the", spec).tolist() == [tokenizer.bos_token_id] + content[:2]
    with pytest.raises(ValueError, match="does not truncate"):
        truncate_tokens(tokenizer, text, {**spec, "truncation": "none"})


def test_fidelity_report_finds_a_shifted_switch():
    from sima_lmm.model.action.fixtures import fidelity_report, format_fidelity

    want = np.zeros((6, 2))
    want[:, 0] = np.linspace(0.1, 0.6, 6)      # a continuous dimension
    want[:, 1] = [-1, -1, -1, 1, 1, 1]          # a switch at step 3
    got = want.copy()
    got[:, 0] += 0.01
    got[3, 1] = -1                               # the switch lands one step later
    envelope = {"gate": True, "min_cosine": 0.995, "max_mean_abs": 0.03}
    report = fidelity_report({"s00": (got, want), "s01": (want, want)}, envelope)
    assert "switches" not in report["dims"][0] and report["dims"][0]["mean_abs"] == pytest.approx(0.005)
    assert report["dims"][1]["switches"] == {"s00": {"expected": [3], "got": [4]}, "s01": {"expected": [3], "got": [3]}}
    assert report["fixtures"][0]["worst"] == {"abs": 2.0, "step": 3, "dim": 1}
    assert report["gate"]["pass"] is False
    assert "s00 [3] -> [4]" in format_fidelity(report)
