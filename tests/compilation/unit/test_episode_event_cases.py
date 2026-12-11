"""Worked cases of the causal episode-event rule (memory_encoder.episode_events).

tests/data/action/episode_events/worked_cases.json holds synthetic episodes (piecewise-constant
normalized rows on a 1/8 grid, exact in binary, with steps that tie the threshold) under three
rules, and the events of every request with request-frame and exact anchors; the run-time
engine's tests read the same file. Regenerate after an intended change with
LLIMA_REGENERATE_EPISODE_EVENT_CASES=1 and review the diff.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from sima_lmm.model.action.memory_encoder import MemoryRule, episode_events

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

CASES = Path(__file__).resolve().parents[2] / "data" / "action" / "episode_events" / "worked_cases.json"
RULES = [
    {"mode": "causal", "window": 240, "tau_action": 0.25, "max_segment": 40, "min_gap": 4, "live_tail": True,
     "max_events": 12},
    {"mode": "causal", "window": 30, "tau_action": 0.25, "max_segment": 10, "min_gap": 3, "live_tail": True,
     "max_events": 4},
    {"mode": "causal", "window": 50, "tau_action": 0.5, "max_segment": 12, "min_gap": 2, "live_tail": False,
     "max_events": 3},
]
DESCRIPTION = (
    "Worked cases of the causal episode-event rule (memory_encoder.episode_events), synthetic rows only. "
    "Per episode: the contract's memory block (the rule's fields), the normalized executed rows [steps, A], "
    "the request steps. Per result: 'executed' = n rows executed before the request (rows[:n]); 'anchors' "
    "'request' (frames = the request steps <= n, nearest frame, the earlier on a tie) or 'exact' (frames = "
    "every step 0..n); 'events' oldest first as [start, end, start_frame, end_frame], absolute steps, "
    "inclusive.")


def _frames(requests: list[int], executed: int, anchors: str) -> list[int]:
    return [r for r in requests if r <= executed] if anchors == "request" else list(range(executed + 1))


def _events(rows: np.ndarray, frames: list[int], memory: dict, anchors: str) -> list[list[int]]:
    events = episode_events(rows, frames, MemoryRule.from_contract(memory), anchors)
    return [[e.start, e.end, e.start_frame, e.end_frame] for e in events]


def _generate() -> dict:
    rng = np.random.default_rng(20261211)
    episodes = []
    for number in range(12):
        memory = RULES[number % len(RULES)]
        steps = int(rng.integers(20, 130))
        rows, value = [], rng.integers(-8, 9, 4) / 8.0
        while len(rows) < steps:
            kind = rng.integers(0, 3)
            value = value + (rng.integers(-8, 9, 4) / 8.0 if kind == 0 else
                             np.eye(4)[rng.integers(0, 4)] * (memory["tau_action"] if kind == 1 else 0.125))
            value = np.clip(value, -1, 1)
            rows += [value.copy()] * int(rng.integers(1, 9))
        rows = np.asarray(rows[:steps], np.float32)
        requests = list(range(0, steps + 1, int(rng.choice([1, 4, 12]))))
        results = [{"executed": n, "anchors": anchors,
                    "events": _events(rows[:n], _frames(requests, n, anchors), memory, anchors)}
                   for n in requests for anchors in ("request", "exact")]
        episodes.append({"id": f"e{number:02d}", "memory": memory, "rows": rows.tolist(), "requests": requests,
                         "results": results})
    return {"description": DESCRIPTION, "episodes": episodes}


def test_worked_cases_follow_the_rule():
    if os.environ.get("LLIMA_REGENERATE_EPISODE_EVENT_CASES"):
        CASES.parent.mkdir(parents=True, exist_ok=True)
        CASES.write_text(json.dumps(_generate(), separators=(",", ":")))
    document = json.loads(CASES.read_text())
    assert document == json.loads(json.dumps(_generate()))  # the file is what the generator writes
    checked = snapped = 0
    for episode in document["episodes"]:
        rows = np.asarray(episode["rows"], np.float32)
        for result in episode["results"]:
            n, anchors = result["executed"], result["anchors"]
            got = _events(rows[:n], _frames(episode["requests"], n, anchors), episode["memory"], anchors)
            assert got == result["events"], (episode["id"], n, anchors)
            checked += 1
            snapped += any(e[0] != e[2] or e[1] != e[3] for e in got)
    # Enough cases, a full memory, window and max_events cuts, and snapped anchors are all present.
    assert checked == 1000 and snapped > 0
    assert any(len(r["events"]) == 12 or len(r["events"]) == e["memory"]["max_events"]
               for e in document["episodes"] for r in e["results"])
