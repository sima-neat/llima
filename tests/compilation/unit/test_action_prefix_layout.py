import numpy as np
import pytest

from sima_lmm.model.action.conditioning import (
    concat_mlp_fold, concat_mlp_step_bias, euler_times, sinusoidal_embedding,
)
from sima_lmm.model.action.prefix_layout import (
    ExpertAttention,
    PrefixSegment,
    PrefixTokenMask,
    SegmentKind,
    SuffixAttention,
    additive_mask,
    prefix_token_mask,
    expert_mask,
    expert_positions,
    prefix_mask,
    prefix_pad,
    prefix_positions,
    prefix_rows,
)


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

IMAGE_ROWS, LANGUAGE_ROWS, HORIZON = 4, 6, 3


def _segments():
    """Two cameras, the instruction and a state row. LeRobot's empty camera slots are masked
    in every request, so the compiled prefix leaves them out."""
    segments = [
        PrefixSegment(SegmentKind.IMAGE, IMAGE_ROWS, key="camera1"),
        PrefixSegment(SegmentKind.IMAGE, IMAGE_ROWS, key="camera2"),
    ]
    return segments + [
        PrefixSegment(SegmentKind.LANGUAGE, LANGUAGE_ROWS, key="observation.language"),
        PrefixSegment(SegmentKind.STATE, 1, att=1, key="observation.state"),
    ]


def _lerobot_prefix(cameras, language_tokens, empty_cameras):
    """LeRobot SmolVLA embed_prefix + make_att_2d_masks + cumsum positions, transcribed
    for one request with variable-length ("longest") language padding: only the present
    cameras, then the empty slots, then exactly the valid language tokens."""
    pad, att = [], []
    for present in cameras:
        pad += [present] * IMAGE_ROWS
        att += [0] * IMAGE_ROWS
    for _ in range(empty_cameras):
        pad += [False] * IMAGE_ROWS
        att += [0] * IMAGE_ROWS
    pad += [True] * language_tokens + [True]
    att += [0] * language_tokens + [1]
    pad, att = np.array(pad), np.cumsum(att)
    mask = (att[None, :] <= att[:, None]) & pad[None, :] & pad[:, None]
    return pad, mask, np.cumsum(pad) - 1


@pytest.mark.parametrize("language_tokens", [1, 4, LANGUAGE_ROWS])
@pytest.mark.parametrize("missing", [(), ("camera2",)])
def test_padded_prefix_equals_lerobot_on_valid_rows(language_tokens, missing):
    segments = _segments()
    pad = prefix_pad(segments, language_tokens=language_tokens, missing=missing)
    mask, positions = prefix_mask(segments, pad), prefix_positions(pad)

    reference_pad, reference_mask, reference_positions = _lerobot_prefix(
        [key not in missing for key in ("camera1", "camera2")], language_tokens, 1
    )
    # LeRobot's sequence has an empty camera slot the compiled prefix leaves out, and the
    # compiled prefix pads the language to its maximum; the valid rows must see exactly
    # what LeRobot's sequence sees.
    valid, reference_valid = np.flatnonzero(pad), np.flatnonzero(reference_pad)
    assert valid.size == reference_valid.size
    np.testing.assert_array_equal(mask[np.ix_(valid, valid)], reference_mask[np.ix_(reference_valid, reference_valid)])
    np.testing.assert_array_equal(positions[valid], reference_positions[reference_valid])
    assert not mask[:, ~pad].any()


def test_state_row_sees_the_prefix_and_nothing_sees_it():
    segments = _segments()
    pad = prefix_pad(segments, language_tokens=LANGUAGE_ROWS)
    mask = prefix_mask(segments, pad)
    state = prefix_rows(segments) - 1
    assert mask[state].all()
    assert not mask[:state, state].any()
    assert mask[:state, :state].all()


def test_language_count_outside_the_compiled_range_is_refused():
    with pytest.raises(ValueError, match="compiled for 1..6"):
        prefix_pad(_segments(), language_tokens=LANGUAGE_ROWS + 1)


@pytest.mark.parametrize(
    ("suffix_attention", "expected"),
    [(SuffixAttention.CAUSAL, np.tril(np.ones((HORIZON, HORIZON), bool))),
     (SuffixAttention.BIDIRECTIONAL, np.ones((HORIZON, HORIZON), bool))],
)
def test_expert_masks_follow_lerobot_denoise_step(suffix_attention, expected):
    segments = _segments()
    pad = prefix_pad(segments, language_tokens=2)
    joint = expert_mask(pad, HORIZON, ExpertAttention.JOINT, suffix_attention)
    cross = expert_mask(pad, HORIZON, ExpertAttention.CROSS, suffix_attention)
    rows = prefix_rows(segments)
    assert joint.shape == (HORIZON, rows + HORIZON) and cross.shape == (HORIZON, rows)
    np.testing.assert_array_equal(joint[:, :rows], np.broadcast_to(pad, (HORIZON, rows)))
    np.testing.assert_array_equal(joint[:, rows:], expected)
    np.testing.assert_array_equal(cross, joint[:, :rows])


def test_expert_positions():
    pad = prefix_pad(_segments(), language_tokens=2)
    valid = 2 * IMAGE_ROWS + 2 + 1
    joint = expert_positions(pad, HORIZON, ExpertAttention.JOINT)
    np.testing.assert_array_equal(joint, np.arange(valid, valid + HORIZON))
    np.testing.assert_array_equal(expert_positions(pad, HORIZON, ExpertAttention.CROSS), np.arange(HORIZON))


def test_additive_mask():
    np.testing.assert_array_equal(
        additive_mask(np.array([True, False])), np.array([0, np.finfo(np.float32).min], np.float32)
    )


def test_segment_json_round_trip_and_validation():
    segment = PrefixSegment(SegmentKind.CONSTANT, 2, tokens=(7, 9))
    assert segment.to_json() == {"kind": "constant", "rows": 2, "att": 0, "tokens": [7, 9]}
    assert PrefixSegment.from_json(segment.to_json()) == segment
    with pytest.raises(ValueError, match="Token ids"):
        PrefixSegment(SegmentKind.IMAGE, 2, tokens=(1, 2))
    with pytest.raises(ValueError, match="Unknown prefix segment kind"):
        PrefixSegment("video", 2)


@pytest.mark.parametrize(("t_start", "dt"), [(1.0, -0.1), (0.0, 0.1)])
def test_euler_times_match_lerobot_uniform_schedule(t_start, dt):
    # LeRobot euler_integrate: uniform_time(k) = 1 + k * dt (noise at one) or k * dt (noise at zero).
    np.testing.assert_array_equal(
        euler_times(10, t_start, dt), np.float32([t_start + k * dt for k in range(10)])
    )


@pytest.mark.parametrize(
    ("num_steps", "t_start", "dt"), [(0, 1.0, -0.1), (4, 1.0, 0.0), (4, 1.0, 0.25), (4, 0.0, -0.25)]
)
def test_euler_times_refuse_invalid_schedules(num_steps, t_start, dt):
    with pytest.raises(ValueError):
        euler_times(num_steps, t_start, dt)


def test_sinusoidal_embedding_matches_the_openpi_formula():
    times = np.float32([1.0, 0.3])
    embedding = sinusoidal_embedding(times, 8, 4e-3, 4.0)
    period = 4e-3 * 1000.0 ** (np.arange(4) / 3)
    angle = times.astype(np.float64)[:, None] * 2 * np.pi / period
    np.testing.assert_allclose(embedding, np.concatenate([np.sin(angle), np.cos(angle)], 1), rtol=0, atol=1e-12)


def test_concat_mlp_step_bias_reproduces_the_time_mlp_input():
    rng = np.random.default_rng(0)
    width, steps = 8, 4
    weight, bias = rng.standard_normal((width, 2 * width)), rng.standard_normal(width)
    action = rng.standard_normal(width)
    times = euler_times(steps, 1.0, -1.0 / steps)
    table = concat_mlp_step_bias(weight.astype(np.float32), bias.astype(np.float32), times, 4e-3, 4.0)
    for k, time in enumerate(sinusoidal_embedding(times, width, 4e-3, 4.0)):
        full = weight @ np.concatenate([action, time]) + bias
        np.testing.assert_allclose(weight[:, :width] @ action + table[k], full, rtol=1e-5, atol=1e-5)


def test_concat_mlp_fold_reproduces_action_embedding_and_time_mlp_input():
    rng = np.random.default_rng(1)
    width, lanes, steps = 8, 3, 4
    action_in, action_bias = rng.standard_normal((width, lanes)), rng.standard_normal(width)
    mlp_in, mlp_bias = rng.standard_normal((width, 2 * width)), rng.standard_normal(width)
    x = rng.standard_normal(lanes)
    times = euler_times(steps, 1.0, -1.0 / steps)
    fused, bias = concat_mlp_fold(action_in, action_bias, mlp_in, mlp_bias, times, 4e-3, 4.0)
    assert fused.shape == (width, lanes) and bias.shape == (steps, width)
    for k, time in enumerate(sinusoidal_embedding(times, width, 4e-3, 4.0)):
        full = mlp_in @ np.concatenate([action_in @ x + action_bias, time]) + mlp_bias
        np.testing.assert_allclose(fused @ x + bias[k], full, rtol=1e-5, atol=1e-5)


def test_prefix_token_masks_split_valid_rows_into_image_and_text():
    segments = [
        PrefixSegment(SegmentKind.CONSTANT, 2, att=1, tokens=(7, 8)),
        PrefixSegment(SegmentKind.IMAGE, 3, att=1, key="observation.images.front"),
        PrefixSegment(SegmentKind.LANGUAGE, 3, att=1, key="observation.language"),
    ]
    pad = np.array([True] * 6 + [False] * 4)  # 2 padding instruction rows, 2 compiled padding rows
    image = prefix_token_mask(segments, pad, PrefixTokenMask.IMAGE)
    text = prefix_token_mask(segments, pad, PrefixTokenMask.TEXT)
    np.testing.assert_array_equal(image, [False, False, True, True, True] + [False] * 5)
    np.testing.assert_array_equal(text, [True, True, False, False, False, True] + [False] * 4)
    np.testing.assert_array_equal(prefix_token_mask(segments, pad, PrefixTokenMask.VALID), pad)
    with pytest.raises(ValueError, match="Unknown prefix token mask"):
        prefix_token_mask(segments, pad, "joint")
