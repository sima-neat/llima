"""The compiled-graph host path (HostActionModel on the FP32 graphs) of the tiny Gated DeltaNet family
with its memory encoder, driven through recorded episodes against the NumPy reference."""

import json

import numpy as np
import pytest

from sima_lmm.model.action import fixtures
from sima_lmm.model.action.family import ActionCompileOptions
from tests.compilation.helpers.tiny_openfly import build

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

pytest.importorskip("tokenizers")
pytest.importorskip("jinja2")

ENVIRONMENT = "env_airsim_18"


class _Recorded:
    """A host whose runs are kept, in order (each with the memory inputs it was given)."""

    def __init__(self, host):
        self.host, self.runs = host, []

    def __getattr__(self, name):
        return getattr(self.host, name)

    def run(self, *args, **kwargs):
        result = self.host.run(*args, **kwargs)
        self.runs.append((kwargs, result))
        return result


def _episode(rng, index: int, camera: str, steps: int, requests: list[int], lanes: int, state: int):
    images = [{camera: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)} for _ in range(steps + 1)]
    # A random walk: its steps close events by the threshold and by the segment length.
    actions = np.cumsum(rng.normal(0, 1, (steps, lanes)), axis=0).astype(np.float32)
    return fixtures.Episode(index, "go up", images, rng.normal(0, 1, (steps + 1, state)).astype(np.float32),
                            actions, requests, environment=ENVIRONMENT)


def test_host_graphs_with_memory_follow_the_reference_through_episodes(tmp_path):
    """Two episodes of consecutive requests: every request's actions and memory-encoder rows from the
    FP32 graphs equal the NumPy reference's, for the exact anchors and for the anchors snapped to the
    request frames, and the fixture files written from both hosts agree."""
    from sima_lmm.host.configuration_helper import default_configuration
    from sima_lmm.model import FileGenMode
    from sima_lmm.model.action.action_model import ActionModel
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.host_engine import HostActionModel, ReferenceRun
    from sima_lmm.model.action.vla_config import POLICY_CONTRACT_FILE_NAME
    from sima_lmm.model.base import EvalMode

    checkpoint = build(tmp_path / "openfly")
    options = ActionCompileOptions(embodiment=ENVIRONMENT, camera_size=(64, 64), max_instruction_tokens=64)
    model = ActionModel.from_checkpoint(checkpoint, tmp_path / "out" / "sima_files", options)
    configuration = model.resolve_precisions(default_configuration(model), from_hook=False)
    model.gen_files(FileGenMode.SOURCE_TO_FP, gen_config=configuration)
    contract = json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
    assert contract["memory"]["mode"] == "causal"
    encoder = next(part for part in model.head_parts() if part.PART == "memory_encoder")
    camera = contract["cameras"][0]["key"]
    lanes, state = int(contract["actions"]["size"]), int(contract["state"]["size"])
    rng = np.random.default_rng(0)
    episodes = [_episode(rng, 0, camera, 14, [0, 6, 13], lanes, state),
                _episode(rng, 1, camera, 9, [0, 8], lanes, state)]

    reference = model.family.float_reference(model.cfg, lambda name: float_param(model.hf_model, name))
    expected = _Recorded(ReferenceRun(model, reference))
    host = _Recorded(HostActionModel(model, EvalMode.FP32, keep_parts=True))
    envelope = fixtures.envelope_of(["BF16"])
    fixtures.record_episodes(expected, episodes, tmp_path / "reference", envelope)
    fixtures.record_episodes(host, episodes, tmp_path / "host", envelope)

    # Per request: the exact-anchor run, then the request-frame run.
    assert len(host.runs) == len(expected.runs) == 2 * 5
    valid = [kwargs["embeds_valid"]["memory_encoder"] for kwargs, _ in host.runs]
    assert [kwargs["embeds_valid"] for kwargs, _ in expected.runs] == [kwargs["embeds_valid"] for kwargs, _ in host.runs]
    assert valid[0] == valid[1] == 0 and min(valid[2:4]) > 0  # the first request has no event, a later one has
    rows = {}
    for index, ((_, want), (_, got)) in enumerate(zip(expected.runs, host.runs)):
        np.testing.assert_allclose(got.actions, want.actions, rtol=1e-4, atol=1e-4, err_msg=f"run {index}")
        np.testing.assert_allclose(got.actions_norm, want.actions_norm, rtol=1e-4, atol=1e-4, err_msg=f"run {index}")
        want_rows = np.asarray(want.parts["embeds:memory_encoder"][0], np.float32).reshape(encoder.spec.rows, -1)
        got_rows = np.asarray(got.parts[encoder.model_name][0], np.float32).reshape(encoder.spec.rows, -1)
        np.testing.assert_allclose(got_rows, want_rows, rtol=1e-4, atol=1e-4, err_msg=f"run {index}")
        rows[index] = got_rows
    # The two anchor rules read different frames for at least one request.
    assert any(not np.array_equal(rows[2 * k], rows[2 * k + 1]) for k in range(5))

    samples = sorted(path.name for path in (tmp_path / "reference").glob("s*"))
    assert samples == sorted(path.name for path in (tmp_path / "host").glob("s*")) and len(samples) == 5
    for sample in samples:
        for name in ("expected/actions.npy", "expected_request_frames/actions.npy", "expected/segments.npy",
                     "model/memory_rows.npy"):
            want, got = tmp_path / "reference" / sample / name, tmp_path / "host" / sample / name
            assert want.is_file() == got.is_file(), f"{sample}/{name}"
            if want.is_file():
                np.testing.assert_allclose(np.load(got), np.load(want), rtol=1e-4, atol=1e-4,
                                           err_msg=f"{sample}/{name}")
