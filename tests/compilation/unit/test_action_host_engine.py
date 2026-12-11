"""Host runs of action models: prefix state rows, RoPE table rows and dataset camera names."""

from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.model.action.fixtures import camera_map
from sima_lmm.model.action.host_engine import HostActionModel, ReferenceRun, _RunState, assemble_prefix
from sima_lmm.model.action.prefix_layout import PrefixSegment, SegmentKind
from sima_lmm.model.action.vla_config import Bind, PrefixConfig, STATE_ENCODER_LAYER
from tests.compilation.unit.test_action_model import HORIZON, LANES, LAYERS, _vla

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

WIDTH = 96  # the tiny backbone's hidden width
CONTRACT = {"cameras": [{"key": "cam", "mean": [0.5] * 3, "std": [0.5] * 3}],
            "state": {"key": "observation.state", "padded_size": 4}}


def _vla_with_state():
    vla = _vla()
    segments = [*vla.prefix.segments, PrefixSegment(SegmentKind.STATE, 1, att=1, key="observation.state")]
    vla.prefix = PrefixConfig(LAYERS, vla.prefix.tokens, segments)
    return vla


def test_assemble_prefix_places_the_state_row_after_the_instruction():
    vla = _vla_with_state()
    language = np.full((5, WIDTH), 2.0, np.float32)
    state_index = vla.prefix.rows - 1
    state_row = np.full(WIDTH, 3.0, np.float32)
    hidden, pad, att = assemble_prefix(vla, set(), lambda key: np.ones((8, WIDTH)), language, {state_index: state_row})
    assert (hidden[:8] == 1).all() and (hidden[8:13] == 2).all() and (hidden[state_index] == 3).all()
    assert pad[state_index] and not pad[13:state_index].any() and att[state_index] == 1
    with pytest.raises(ValueError, match="state rows at .* were not computed"):
        assemble_prefix(vla, set(), lambda key: np.ones((8, WIDTH)), language, None)


def test_reference_run_computes_the_state_row_from_the_padded_state():
    run = ReferenceRun.__new__(ReferenceRun)
    seen = {}

    def state(lanes):
        seen["lanes"] = lanes
        return np.full(WIDTH, 5.0, np.float32)

    run.cfg, run.contract = _vla_with_state(), CONTRACT
    run.reference = SimpleNamespace(vision=lambda image: np.ones((8, WIDTH), np.float32), state=state,
                                    embed=lambda tokens: np.zeros((len(tokens), WIDTH), np.float32))
    images = {"cam": np.zeros((28, 28, 3), np.uint8)}
    hidden, pad, _, rows = run.prefix_inputs(images, np.arange(4), np.array([0.5, -0.5], np.float32))
    np.testing.assert_array_equal(seen["lanes"], [0.5, -0.5, 0.0, 0.0])
    assert (hidden[run.cfg.prefix.rows - 1] == 5).all() and "state_row" in rows


class _Part:
    """A head graph stand-in: fixed binds and a function of its inputs."""

    def __init__(self, part, phase, inputs, outputs, function, begins=None):
        self.PART, self.PHASE, self.model_name = part, phase, part
        self._inputs, self._outputs, self._function, self._begins = inputs, outputs, function, begins or {}

    def inputs(self):
        return self._inputs

    def outputs(self):
        return self._outputs

    def begins(self):
        return self._begins

    def run_model(self, eval_mode, ifms, networks=None):
        return self._function(*ifms)


def test_host_run_encodes_the_state_before_the_prefix():
    vla = _vla_with_state()
    vla.step_tables = {}
    calls = []
    encoder = _Part(STATE_ENCODER_LAYER, "request", {"state": ((1, 1, 1, 4), Bind.STATE)},
                    {"state_row": Bind.INPUT_EMBEDS},
                    lambda state: calls.append("encoder") or [state.reshape(-1)[:2] * 2], {"state_row": 7})
    step = _Part("action_expert", "step", {"actions": ((1, 1, HORIZON, LANES), Bind.ACTIONS)},
                 {"velocity": Bind.VELOCITY}, lambda actions: [np.zeros_like(actions)])
    host = HostActionModel.__new__(HostActionModel)
    host.model = SimpleNamespace(head_parts=lambda: [encoder, step], sima_path=None)
    host.cfg, host.contract, host.eval_mode, host.keep_parts = vla, CONTRACT, None, False
    host._networks = {}
    host._step_tables = {}
    host.policy = SimpleNamespace(actions=lambda x, state: (x, x), clip=lambda values: values)

    def prefix(images, tokens, written=None, embeds_valid=None):
        calls.append("prefix")
        assert list(written) == [7] and embeds_valid is None
        np.testing.assert_array_equal(written[7], [[1.0, -2.0]])
        return {}, np.zeros(vla.prefix.tokens, bool)

    host.prefix = prefix
    noise = np.ones((HORIZON, LANES), np.float32)
    result = host.run({}, None, "", noise, tokens=np.arange(3), state_norm=np.array([0.5, -1.0], np.float32))
    assert calls == ["encoder", "prefix"]
    np.testing.assert_array_equal(result.actions_norm, noise[None, None].reshape(1, 1, HORIZON, LANES)[0, 0])


def test_table_rows_start_at_zero_without_a_begin_and_after_the_prefix_with_one():
    host = HostActionModel.__new__(HostActionModel)
    table = np.arange(20, dtype=np.float32).reshape(10, 2)
    pad = np.array([True] * 3 + [False] * 5)
    state = _RunState(inputs={}, tables={}, backbone={"global_freq_real": table}, pad=pad)
    plain = SimpleNamespace(begins=lambda: {})
    shifted = SimpleNamespace(begins=lambda: {"freq": Bind.BEGIN_PREFIX_VALID})
    got = host._port_value(plain, "freq", (1, 1, 4, 2), Bind.FREQ_REAL, state)
    np.testing.assert_array_equal(got[0, 0], table[0:4])
    got = host._port_value(shifted, "freq", (1, 1, 4, 2), Bind.FREQ_REAL, state)
    np.testing.assert_array_equal(got[0, 0], table[3:7])


def test_camera_map_follows_the_checkpoint_renames():
    dataset = SimpleNamespace(video_keys=["observation.images.image", "observation.images.image2"])
    keys = ["observation.images.camera1", "observation.images.camera2"]
    rename = {"observation.images.image": "observation.images.camera1",
              "observation.images.image2": "observation.images.camera2"}
    assert camera_map(dataset, keys, rename) == dict(zip(keys, dataset.video_keys))
    assert camera_map(dataset, dataset.video_keys) == {key: key for key in dataset.video_keys}
    with pytest.raises(ValueError, match="no camera"):
        camera_map(dataset, keys)


def test_masks_name_expert_attention_and_prefix_tokens():
    assert [Bind.mask(name) for name in ("joint", "cross", "valid", "image", "text")] == [
        "mask:joint", "mask:cross", "mask:valid", "mask:image", "mask:text",
    ]
    with pytest.raises(ValueError, match="Unknown attention mask"):
        Bind.mask("everything")
    host = HostActionModel.__new__(HostActionModel)
    segments = [PrefixSegment(SegmentKind.IMAGE, 2, att=1, key="observation.images.front"),
                PrefixSegment(SegmentKind.LANGUAGE, 2, att=1, key="observation.language")]
    host.cfg = SimpleNamespace(head=SimpleNamespace(horizon=2, suffix_attention="bidirectional"),
                               prefix=SimpleNamespace(segments=segments))
    mask = host._mask(np.array([True, True, True, False]))
    np.testing.assert_array_equal(mask("image", (1, 1, 1, 4)) == 0, [True, True, False, False])
    np.testing.assert_array_equal(mask("text", (1, 1, 1, 4)) == 0, [False, False, True, False])


def test_model_coordinate_states_are_clipped_as_normalized_ones():
    """normalization.clip applies in both request modes: a model-coordinates state out
    of range gives the result of the same request with the value clipped."""
    vla = _vla_with_state()
    vla.step_tables = {}
    seen = []
    encoder = _Part(STATE_ENCODER_LAYER, "request", {"state": ((1, 1, 1, 4), Bind.STATE)},
                    {"state_row": Bind.INPUT_EMBEDS},
                    lambda state: seen.append(state.copy()) or [state.reshape(-1)[:2]], {"state_row": 7})
    step = _Part("action_expert", "step", {"actions": ((1, 1, HORIZON, LANES), Bind.ACTIONS)},
                 {"velocity": Bind.VELOCITY}, lambda actions: [np.zeros_like(actions)])
    host = HostActionModel.__new__(HostActionModel)
    host.model = SimpleNamespace(head_parts=lambda: [encoder, step], sima_path=None)
    host.cfg, host.contract, host.eval_mode, host.keep_parts = vla, CONTRACT, None, False
    host._networks = {}
    host._step_tables = {}
    host.policy = SimpleNamespace(actions=lambda x, state: (x, x), clip=lambda values: np.clip(values, -0.75, 0.75))
    host.prefix = lambda images, tokens, written=None, embeds_valid=None: ({}, np.zeros(vla.prefix.tokens, bool))
    noise = np.ones((HORIZON, LANES), np.float32)
    out = host.run({}, None, "", noise, tokens=np.arange(3), state_norm=np.array([0.5, -1.0], np.float32))
    clipped = host.run({}, None, "", noise, tokens=np.arange(3), state_norm=np.array([0.5, -0.75], np.float32))
    np.testing.assert_array_equal(seen[0], seen[1])
    np.testing.assert_array_equal(out.state_norm, [0.5, -0.75])
    np.testing.assert_array_equal(out.actions_norm, clipped.actions_norm)


def test_actions_use_per_step_statistics_and_add_the_state_to_relative_dimensions():
    from sima_lmm.model.action.host_engine import PolicyContract

    policy = PolicyContract.__new__(PolicyContract)
    policy.document = {
        "actions": {"size": 2, "horizon": 3, "relative_state_index": [1, -1]},
        "normalization": {"clip": [-1.0, 1.0], "action": {
            "key": "action", "mode": "quantiles", "eps": 0.0,
            "q01": [[0.0, 0.0]] * 3, "q99": [[2.0, 4.0], [2.0, 4.0], [2.0, 8.0]]}},
    }
    actions_norm = np.zeros((5, 4), np.float32)  # longer chunk and padded lanes than the contract's
    actions, norm = policy.actions(actions_norm, state=np.array([10.0, 20.0], np.float32))
    assert norm.shape == actions.shape == (3, 2)
    np.testing.assert_allclose(actions, [[21.0, 2.0], [21.0, 2.0], [21.0, 4.0]])
    with pytest.raises(ValueError, match="state"):
        policy.actions(actions_norm)
