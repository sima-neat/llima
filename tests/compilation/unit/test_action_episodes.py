"""Recorded episodes and decision checks of action-model fixtures (optional fields: other policies
keep today's fixtures.json)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.model.action import fixtures
from sima_lmm.model.action.conditioning import SOURCE_LOGITS
from sima_lmm.model.action.host_engine import HostResult, PolicyContract, stop_mask
from tests.compilation.helpers.lerobot_dataset import write_dataset

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

TODAY_KEYS = {"schema", "dataset", "reference", "envelope", "noise", "samples"}
STOP = {"lane": 1, "threshold": 0.7, "zero_lanes": [0]}


class _Host:
    """A float host of 2 action lanes and horizon 3, with an optional stop rule and flow source."""
    name = "fake"

    def __init__(self, stop=False, source=False):
        actions = {"key": "action", "size": 2, "horizon": 3, "padded_size": 2}
        if stop:
            actions["stop"] = STOP
        self.contract = {"cameras": [{"key": "observation.images.cam"}], "state": {"key": "observation.state"},
                         "actions": actions}
        flow = SimpleNamespace(tables={"logit_shift": np.array([0.0, 5.0, 0.0], np.float32)}) if source else None
        self.cfg = SimpleNamespace(head=SimpleNamespace(horizon=3, action_lanes=2), flow_source=flow)
        self.model, self.policy, self.source = None, None, source

    def run(self, images, state, task, noise):
        actions = np.array([[1.0, 0.9], [2.0, 0.1], [3.0, 0.75]], np.float32)
        parts = {SOURCE_LOGITS: [np.array([1.0, 0.0, 2.0], np.float32)], "flow_source": [noise]} if self.source else {}
        return HostResult(actions, actions / 4, np.array([1, 2], np.int32), state, parts)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setattr(fixtures, "write_stage_values", lambda *args, **kwargs: None)
    return fixtures.LeRobotDataset(write_dataset(tmp_path / "ds"))


def test_other_policies_keep_todays_fixtures(dataset, tmp_path):
    envelope = fixtures.envelope_of(["BF16"])
    fixtures.write_fixtures(_Host(), dataset, tmp_path / "f", 2, envelope)
    document = json.loads((tmp_path / "f" / "fixtures.json").read_text())
    assert set(document) == TODAY_KEYS and "decisions" not in document["envelope"]
    assert not any("template_margin" in s for s in document["samples"])
    assert sorted(p.name for p in (tmp_path / "f" / "s00" / "expected").iterdir()) == \
        ["actions.npy", "actions_norm.npy"]
    assert fixtures.decisions_of({"actions": {"size": 2}}, has_source=False) == {}


def test_episodes_record_the_first_request_and_the_decisions(dataset, tmp_path):
    host = _Host(stop=True, source=True)
    host.contract["environment"] = "env_test"
    fixtures.write_fixtures(host, dataset, tmp_path / "f", 2, fixtures.envelope_of(["BF16"]), episodes=True,
                            instructions={("env_test", 1): "fly over", ("other", 0): "unused"})
    document = json.loads((tmp_path / "f" / "fixtures.json").read_text())
    assert document["episodes"] == [{"id": "e00", "environment": "env_test", "episode": 0, "steps": ["s00"]},
                                    {"id": "e01", "environment": "env_test", "episode": 1, "steps": ["s01"]}]
    assert [s["frame"] for s in document["samples"]] == [0, 0]
    assert [s["instruction"] for s in document["samples"]] == ["pick", "fly over"]
    assert np.load(tmp_path / "f" / "s00" / "request" / "history" / "actions.npy").shape == (0, 2)
    decisions = document["envelope"]["decisions"]
    assert set(decisions) == {"template", "stop", "endpoint"}
    assert not any(check["gate"] for check in decisions.values())
    expected = tmp_path / "f" / "s01" / "expected"
    # Shifted logits [1, 5, 2]: template 1. Stop lane above 0.7 on rows 0 and 2.
    assert int(np.load(expected / "template.npy")) == 1
    assert np.load(expected / "stop.npy").tolist() == [1, 0, 1]
    assert np.load(expected / "x0.npy").shape == (3, 2)
    # Its margin: 5 - 2; no memory, so no request-frame run.
    assert [s["template_margin"] for s in document["samples"]] == [3.0, 3.0]
    assert not any("template_margin_request_frames" in s for s in document["samples"])


def test_stop_rule_zeroes_the_lanes_of_stopped_waypoints():
    policy = _Policy({
        "actions": {"key": "action", "size": 2, "horizon": 3, "stop": STOP},
        "normalization": {"action": {"mode": "min_max", "min": [0.0, 0.0], "max": [4.0, 1.0]}, "clip": [-1.0, 1.0]},
    })
    actions, _ = policy.actions(np.array([[0.0, 0.9], [0.0, 0.0], [1.0, 0.5]], np.float32))
    # Robot units: stop lane (x + 1) / 2 -> 0.95, 0.5, 0.75.
    assert actions[:, 0].tolist() == [0.0, 2.0, 0.0]
    assert stop_mask(actions, STOP).tolist() == [True, False, True]


class _Policy(PolicyContract):
    def __init__(self, document):
        self.document = document


def test_decision_report_counts_misses_and_ties():
    spec = fixtures.decisions_of({"actions": {"size": 2, "stop": STOP}}, has_source=True)
    want = np.array([[1.0, 0.9], [2.0, 0.71], [3.0, 0.1]])
    got = np.array([[1.0, 0.5], [2.0, 0.6], [3.2, 0.1]])
    report = fixtures.decision_report({"s00": {"template": (2, 2), "actions": (got, want)},
                                       "s01": {"template": (0, 1), "actions": (want, want)}}, spec)
    assert report["template"] == {"agreement": 0.5, "misses": ["s01"]}
    assert report["stop"]["misses"] == [{"id": "s00", "step": 0}]
    assert report["stop"]["ties"] == [{"id": "s00", "step": 1}, {"id": "s01", "step": 1}]
    assert report["stop"]["agreement"] == pytest.approx(3 / 4)
    assert report["endpoint"]["worst"] == "s00" and report["endpoint"]["max_error"] == pytest.approx(0.2)
    full = fixtures.fidelity_report({"s00": (got, want)}, {**fixtures.envelope_of(["BF16"]), "decisions": spec},
                                    {"s00": {"actions": (got, want)}})
    assert "decisions" in full and "pass" not in full["decisions"]["stop"]
    assert "decision stop" in fixtures.format_fidelity(full)
    assert "decisions" not in fixtures.fidelity_report({"s00": (got, want)}, fixtures.envelope_of(["BF16"]),
                                                       {"s00": {"actions": (got, want)}})


def test_episodes_record_consecutive_requests_with_their_history(dataset, tmp_path):
    host = _Host()
    fixtures.write_fixtures(host, dataset, tmp_path / "f", 1, fixtures.envelope_of(["BF16"]), episodes=True,
                            requests=2, every=3)
    document = json.loads((tmp_path / "f" / "fixtures.json").read_text())
    # Only the second episode (4 frames) has frames 0 and 3.
    assert document["episodes"] == [{"id": "e00", "environment": None, "episode": 1, "steps": ["s00", "s01"]}]
    assert [s["frame"] for s in document["samples"]] == [0, 3]
    history = np.load(tmp_path / "f" / "s01" / "request" / "history" / "actions.npy")
    np.testing.assert_array_equal(history, [[0, 1], [0.5, 1.5], [1, 2]])
    with pytest.raises(ValueError, match="0 episodes have 5 frames"):
        fixtures.write_fixtures(host, dataset, tmp_path / "g", 2, fixtures.envelope_of(["BF16"]), episodes=True,
                                requests=3, every=2)
