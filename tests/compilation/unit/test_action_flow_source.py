"""Flow sources: the template-mixture start (conditioning.flow_start), its prior graph and its package entries.

tests/data/action/flow_source/worked_cases.json holds worked cases with every intermediate value of
flow_start's seven steps; the run-time engine's tests read the same file. Regenerate after an
intended change with LLIMA_REGENERATE_FLOW_SOURCE_CASES=1 and review the diff.
"""

import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.config.layer_id import LayerID
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.action.conditioning import (
    SOURCE_COEFFICIENTS, SOURCE_LOGITS, FlowSource, flow_start, softplus,
)
import sima_lmm.model.action.host_engine as host_engine
from sima_lmm.model.action.host_engine import HostActionModel, _RunState
from sima_lmm.model.action.source_prior import SourcePriorModel, SourcePriorSpec, source_prior_reference
from sima_lmm.model.action.vla_config import (
    VLA_CONFIG_SCHEMA, VLA_CONFIG_SCHEMA_FLOW_SOURCE, Bind, PrefixConfig, VlaConfig,
)
from tests.compilation.unit.test_action_model import HORIZON, LANES, LAYERS, _vla

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

CASES = Path(__file__).resolve().parents[2] / "data" / "action" / "flow_source" / "worked_cases.json"
SCALARS = dict(noise_scale=0.25, max_normalized_length=8.0, max_abs_yaw=2 * math.pi)


def _tables(rng, components: int, horizon: int, frozen_lane: int | None = None) -> dict[str, np.ndarray]:
    cholesky = np.tril(rng.normal(0, 0.3, (components, 3 * horizon, 3 * horizon)))
    lo = rng.uniform(-3, -1, 3)
    hi = rng.uniform(1, 3, 3)
    if frozen_lane is not None:
        hi[frozen_lane] = lo[frozen_lane]
    return {
        "logit_shift": rng.normal(0, 0.5, components), "length_scale": np.array(rng.uniform(0.5, 3.0)),
        "action_min": lo, "action_max": hi,
        "template_distance": rng.uniform(0, 0.3, (components, horizon)),
        "template_yaw": rng.normal(0, 0.2, (components, horizon)),
        "template_z": rng.normal(0, 0.05, (components, horizon)), "noise_cholesky": cholesky,
    }


def _source(tables, horizon, **scalars) -> FlowSource:
    return FlowSource(type="template_mixture", horizon=horizon, components=len(tables["logit_shift"]),
                      tables=tables, **{**SCALARS, **scalars})


def _steps_fp64(source: FlowSource, logits, coefficients, eps) -> dict:
    """flow_start's seven steps in FP64, written independently, with every intermediate."""
    t = {name: np.asarray(value, np.float64) for name, value in source.tables.items()}
    horizon = source.horizon
    coefficients = np.asarray(coefficients, np.float64).reshape(-1, 2)
    eps = np.asarray(eps, np.float64)
    shifted = np.asarray(logits, np.float64) + t["logit_shift"]
    m = int(np.flatnonzero(shifted == shifted.max())[0])
    raw = coefficients[m, 0]
    a = raw if raw > 20 else math.log1p(math.exp(raw))
    b = coefficients[m, 1]
    length = min(max(a, 0.0), source.max_normalized_length) * float(t["length_scale"])
    phi = min(max(b * math.pi, -source.max_abs_yaw), source.max_abs_yaw)
    limit = math.pi / 2 - 1e-4
    yaw = np.clip(t["template_yaw"][m] + (phi - t["template_yaw"][m].sum()) / horizon, -limit, limit)
    distance = t["template_distance"][m] * length
    physical = np.stack([distance * np.cos(yaw), distance * np.sin(yaw), t["template_z"][m] * length], -1)
    lo, hi = t["action_min"], t["action_max"]
    mean = np.empty_like(physical)
    residual = (t["noise_cholesky"][m] @ eps[:, :3].reshape(-1)).reshape(horizon, 3)
    x0 = eps.copy()
    for j in range(3):
        if hi[j] > lo[j]:
            mean[:, j] = (physical[:, j] - lo[j]) / (hi[j] - lo[j] + 1e-8) * 2 - 1
            x0[:, j] = mean[:, j] + source.noise_scale * residual[:, j]
        else:
            mean[:, j] = -1.0
            x0[:, j] = -1.0
    return {"m": m, "a": a, "b": b, "length": length, "phi": phi, "yaw": yaw, "distance": distance,
            "physical": physical, "mean": mean, "residual": residual, "x0": x0}


def _outputs(logits, coefficients) -> dict:
    return {SOURCE_LOGITS: np.asarray(logits, np.float32), SOURCE_COEFFICIENTS: np.asarray(coefficients, np.float32)}


def _worked_cases() -> list[dict]:
    """Three cases: an ordinary one; a logit tie (lowest index wins) with softplus above its
    threshold and both clips active; a frozen lane (hi = lo) and a padded stop lane."""
    cases = []
    for name, seed, horizon, lanes, frozen, logits, coefficients in (
        ("ordinary", 11, 3, 4, None, [0.3, -0.2], [0.7, 0.1, -0.4, 0.05]),
        ("tie_softplus_clips", 12, 3, 4, None, None, None),
        ("frozen_lane", 13, 2, 5, 2, [-1.0, 0.5, 0.2], [0.2, -0.3, 1.1, 0.25, -0.6, 0.0]),
    ):
        rng = np.random.default_rng(seed)
        components = len(logits) if logits is not None else 2
        tables = {k: np.asarray(v, np.float32) for k, v in _tables(rng, components, horizon, frozen).items()}
        if logits is None:
            # Equal shifted logits; c[0, 0] = 25 > 20 and > max length; c[0, 1] * pi > max_abs_yaw.
            tables["logit_shift"] = np.array([0.25, -0.25], np.float32)
            logits = [0.0, 0.5]
            coefficients = [25.0, 3.0, 0.1, 0.1]
        eps = rng.standard_normal((horizon, lanes)).astype(np.float32)
        source = _source(tables, horizon)
        steps = _steps_fp64(source, logits, coefficients, eps)
        cases.append({
            "name": name, "horizon": horizon, **SCALARS,
            "tables": {k: v.tolist() for k, v in tables.items()},
            "logits": list(map(float, logits)), "coefficients": list(map(float, coefficients)),
            "eps": eps.tolist(),
            "expected": {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in steps.items()},
        })
    return cases


def test_worked_cases_match_the_committed_file():
    cases = _worked_cases()
    if os.environ.get("LLIMA_REGENERATE_FLOW_SOURCE_CASES") == "1":
        CASES.parent.mkdir(parents=True, exist_ok=True)
        CASES.write_text(json.dumps({"description": "flow_start worked cases: inputs and every intermediate "
                                     "(conditioning.flow_start steps 1-7), FP64", "cases": cases}, indent=1) + "\n")
    committed = json.loads(CASES.read_text())["cases"]
    assert [c["name"] for c in committed] == [c["name"] for c in cases]
    for got, want in zip(cases, committed):
        np.testing.assert_allclose(got["expected"]["x0"], want["expected"]["x0"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("index", range(3))
def test_flow_start_reproduces_the_worked_cases(index):
    case = json.loads(CASES.read_text())["cases"][index]
    tables = {k: np.asarray(v, np.float32) for k, v in case["tables"].items()}
    source = _source(tables, case["horizon"], noise_scale=case["noise_scale"],
                     max_normalized_length=case["max_normalized_length"], max_abs_yaw=case["max_abs_yaw"])
    x0 = flow_start(source, _outputs(case["logits"], case["coefficients"]), np.asarray(case["eps"], np.float32))
    assert x0.dtype == np.float32
    np.testing.assert_allclose(x0, case["expected"]["x0"], rtol=0, atol=1e-5)
    if case["name"] == "tie_softplus_clips":
        assert case["expected"]["m"] == 0
        assert case["expected"]["length"] == pytest.approx(8.0 * float(tables["length_scale"]))
        assert case["expected"]["phi"] == pytest.approx(2 * math.pi)
    if case["name"] == "frozen_lane":
        np.testing.assert_array_equal(x0[:, 2], -1.0)
        np.testing.assert_array_equal(x0[:, 3:], np.asarray(case["eps"], np.float32)[:, 3:])


def test_flow_start_equals_an_fp64_transcription_on_random_cases():
    rng = np.random.default_rng(7)
    worst = 0.0
    for case in range(100):
        components, horizon = int(rng.integers(1, 6)), int(rng.integers(1, 13))
        tables = _tables(rng, components, horizon, frozen_lane=int(rng.integers(0, 3)) if case % 10 == 0 else None)
        source = _source(tables, horizon)
        logits = rng.normal(0, 2, components).astype(np.float32)
        coefficients = rng.normal(0, 3, 2 * components).astype(np.float32)
        eps = rng.standard_normal((horizon, 4)).astype(np.float32)
        got = flow_start(source, _outputs(logits, coefficients), eps)
        want = _steps_fp64(source, logits, coefficients, eps)["x0"]
        worst = max(worst, float(np.abs(got - want).max()))
    assert worst <= 1e-5


def test_a_normal_source_starts_at_the_draws():
    eps = np.random.default_rng(0).standard_normal((HORIZON, LANES)).astype(np.float32)
    x0 = flow_start(None, {}, eps)
    np.testing.assert_array_equal(x0, eps)
    assert x0 is not eps


def test_softplus_follows_pytorch_threshold():
    np.testing.assert_allclose(softplus(np.array([-3.0, 0.0, 19.0, 20.0, 21.0], np.float32)),
                               [math.log1p(math.exp(-3)), math.log(2), math.log1p(math.exp(19)),
                                math.log1p(math.exp(20)), 21.0], rtol=1e-6)


def test_flow_source_refuses_wrong_tables_and_types():
    tables = _tables(np.random.default_rng(1), 2, 3)
    with pytest.raises(ValueError, match="normal source is no FlowSource"):
        FlowSource(type="normal", horizon=3, components=2, tables=tables, **SCALARS)
    with pytest.raises(ValueError, match="needs the tables"):
        _source({k: v for k, v in tables.items() if k != "template_z"}, 3)
    with pytest.raises(ValueError, match="noise_cholesky"):
        _source({**tables, "noise_cholesky": np.zeros((2, 3, 3))}, 3)


def test_flow_source_json_round_trip(tmp_path):
    source = _source(_tables(np.random.default_rng(2), 2, 3), 3)
    document = source.to_json("m_source_prior")
    assert document["unit"] == "m_source_prior" and document["lanes"] == 3
    assert document["tables"]["noise_cholesky"] == {"file": "npy_files/source_noise_cholesky.npy",
                                                   "shape": [2, 9, 9], "dtype": "float32"}
    (tmp_path / "npy_files").mkdir()
    for name, table in source.tables.items():
        np.save(tmp_path / FlowSource.table_file(name), table)
    loaded = FlowSource.from_json(json.loads(json.dumps(document)), tmp_path, horizon=3)
    for name in source.tables:
        np.testing.assert_array_equal(loaded.tables[name], source.tables[name])
    assert FlowSource.from_json({"type": "normal"}, tmp_path, horizon=3) is None


def _vla_with_source(source: FlowSource | None) -> VlaConfig:
    base = _vla()
    backbone = copy.deepcopy(base.backbone)
    backbone.lm_cfg.num_hidden_layers = LAYERS + 1  # the prefix's hidden state is not the last layer's
    return VlaConfig(
        family="tiny", backbone=backbone, expert=base.expert,
        prefix=PrefixConfig(LAYERS, base.prefix.tokens, base.prefix.segments, ["kv", "hidden"]),
        head=base.head, integrator=base.integrator, flow_source=source,
    )


def test_vla_config_without_a_source_is_unchanged():
    vla = _vla_with_source(None)
    document = vla.to_json({}, {})
    assert "flow_source" not in document and document["schema"] == VLA_CONFIG_SCHEMA == 1
    assert LayerID("source_prior", 0) not in vla.get_layer_ids()
    assert "SOURCE_PRIOR" not in vla.model_properties()["part_layers"]


def test_vla_config_with_a_source_adds_the_prior_and_bumps_the_schema():
    source = _source(_tables(np.random.default_rng(3), 2, HORIZON), HORIZON)
    vla = _vla_with_source(source)
    document = vla.to_json({}, {})
    assert document["schema"] == VLA_CONFIG_SCHEMA_FLOW_SOURCE == 2
    assert document["flow_source"]["unit"] == f"{vla.backbone.model_name}_source_prior"
    ids = vla.get_layer_ids()
    assert ids.index(LayerID("source_prior", 0)) < ids.index(vla.head.layer_ids()[0])
    assert vla.model_properties()["part_layers"]["SOURCE_PRIOR"] == [[0, 1]]
    base = _vla()
    with pytest.raises(ValueError, match="prefix hidden state"):
        VlaConfig(family="tiny", backbone=base.backbone, expert=base.expert, prefix=base.prefix, head=base.head,
                  integrator=base.integrator, flow_source=source)
    with pytest.raises(ValueError, match="flow source shapes"):
        _vla_with_source(_source(_tables(np.random.default_rng(3), 2, HORIZON + 1), HORIZON + 1))


def test_begin_rows_count_back_over_valid_rows():
    pad = np.array([False] * 3 + [True] * 4 + [False, True, True] + [False] * 2)
    assert Bind.begin_row(None, pad) == 0 and Bind.begin_row(5, pad) == 5
    assert Bind.begin_row(Bind.BEGIN_PREFIX_VALID, pad) == 6
    assert Bind.before_prefix_valid(1) == "prefix_valid-1"
    assert Bind.begin_row("prefix_valid-1", pad) == 9
    assert Bind.begin_row("prefix_valid-3", pad) == 6
    with pytest.raises(ValueError, match="before the prefix"):
        Bind.begin_row("prefix_valid-7", pad)
    with pytest.raises(ValueError, match="Unknown begin symbol"):
        Bind.begin_row("prefix_valid+1", pad)


def test_host_reads_the_readout_row_of_the_prefix_hidden_state():
    host = HostActionModel.__new__(HostActionModel)
    hidden = np.arange(12 * 3, dtype=np.float32).reshape(1, 1, 12, 3)
    pad = np.array([False] * 3 + [True] * 4 + [False, True, True] + [False] * 2)
    state = _RunState(inputs={}, tables={}, backbone={"prefix_hidden": hidden}, pad=pad)
    part = SimpleNamespace(begins=lambda: {"hidden": Bind.before_prefix_valid(2)})
    got = host._port_value(part, "hidden", (1, 1, 1, 3), Bind.PREFIX_HIDDEN, state)
    np.testing.assert_array_equal(got[0, 0, 0], hidden[0, 0, 8])


SPEC = SourcePriorSpec(readout=2, norm="source_prior.norm", state_dim=4, state_linears=("source_prior.state.0",),
                       trunk=("source_prior.trunk.0", "source_prior.trunk.2"), logits="source_prior.classifier",
                       coefficients="source_prior.regressor")


def _prior_params(rng, width, constant=0) -> dict[str, np.ndarray]:
    def w(*shape, scale=0.2):
        return rng.normal(0, scale, shape).astype(np.float32)
    return {
        "final_norm.weight": w(width, scale=0.1), "source_prior.norm.weight": 1 + w(width, scale=0.1),
        "source_prior.norm.bias": w(width, scale=0.1),
        "source_prior.state.0.weight": w(16, 4), "source_prior.state.0.bias": w(16),
        "source_prior.trunk.0.weight": w(32, width + constant + 16, scale=0.1), "source_prior.trunk.0.bias": w(32),
        "source_prior.trunk.2.weight": w(24, 32), "source_prior.trunk.2.bias": w(24),
        "source_prior.classifier.weight": w(3, 24), "source_prior.classifier.bias": w(3),
        "source_prior.regressor.weight": w(6, 24), "source_prior.regressor.bias": w(6),
    }


@pytest.mark.parametrize("variant", ["plain", "constant_columns_and_final_norm"])
def test_source_prior_graph_matches_the_reference(variant):
    rng = np.random.default_rng(5)
    backbone = _vla().backbone
    width = backbone.lm_cfg.hidden_size
    spec, constant = SPEC, 0
    if variant != "plain":
        constant = 5
        spec = SourcePriorSpec(**{**SPEC.__dict__, "final_norm": "final_norm",
                                  "trunk_constant": (width, rng.normal(0, 0.5, constant))})
    params = _prior_params(rng, width, constant)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    part = SourcePriorModel(backbone, "m_source_prior", hf_model=hf, spec=spec, width=width, lanes=LANES,
                            components=3)
    assert (part.PART, part.PHASE, part.layer_id) == ("source_prior", "request", LayerID("source_prior", 0))
    assert part.inputs() == {"hidden": ((1, 1, 1, width), Bind.PREFIX_HIDDEN), "state": ((1, 1, 1, LANES), Bind.STATE)}
    assert part.outputs() == {"logits": "buffer:source_logits", "coefficients": "buffer:source_coefficients"}
    assert part.begins() == {"hidden": "prefix_valid-2"} and part.output_shapes() == [(1, 1, 1, 3), (1, 1, 1, 6)]
    graph = part.finished_graph(quantizable=True)
    offset = 1.0 if backbone.lm_cfg.rms_norm_unit_offset else 0.0
    for _ in range(3):
        hidden = rng.normal(0, 1, (1, 1, 1, width)).astype(np.float32)
        state = rng.normal(0, 1, (1, 1, 1, LANES)).astype(np.float32)
        logits, coefficients = graph.run(hidden=hidden, state=state)
        want = source_prior_reference(params.__getitem__, spec, hidden, state,
                                      rms_epsilon=backbone.lm_cfg.rms_norm_eps, rms_offset=offset)
        np.testing.assert_allclose(logits.reshape(-1), want[0], rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(coefficients.reshape(-1), want[1], rtol=1e-3, atol=1e-4)


def test_host_run_starts_the_flow_at_the_source(monkeypatch):
    source = _source(_tables(np.random.default_rng(4), 2, HORIZON), HORIZON)
    vla = _vla_with_source(source)
    vla.step_tables = {}
    logits, coefficients = np.array([0.1, 0.4], np.float32), np.array([0.5, 0.2, 1.0, -0.1], np.float32)
    seen = []

    class _Part:
        def __init__(self, phase, inputs, outputs, function):
            self.PART = self.model_name = phase
            self.PHASE, self._inputs, self._outputs, self._function = phase, inputs, outputs, function

        def inputs(self):
            return self._inputs

        def outputs(self):
            return self._outputs

        def begins(self):
            return {}

        def run_model(self, eval_mode, ifms, networks=None):
            return self._function(*ifms)

    prior = _Part("request", {}, {"logits": Bind.buffer(SOURCE_LOGITS), "coefficients": Bind.buffer(SOURCE_COEFFICIENTS)},
                  lambda: [logits, coefficients])
    step = _Part("step", {"actions": ((1, 1, HORIZON, LANES), Bind.ACTIONS)}, {"velocity": Bind.VELOCITY},
                 lambda actions: seen.append(actions.copy()) or [np.zeros_like(actions)])
    host = HostActionModel.__new__(HostActionModel)
    host.model = SimpleNamespace(head_parts=lambda: [prior, step], sima_path=None)
    host.cfg, host.contract, host.eval_mode, host.keep_parts = vla, {"state": {"padded_size": 4}}, None, True
    host._networks, host._step_tables = {}, {}
    host.policy = SimpleNamespace(actions=lambda x, state: (x, x), clip=lambda values: values)
    host.prefix = lambda images, tokens, written=None, embeds_valid=None: ({}, np.ones(vla.prefix.tokens, bool))
    noise = np.random.default_rng(9).standard_normal((HORIZON, LANES)).astype(np.float32)
    monkeypatch.setattr(host_engine, "lane_state", lambda state, contract: np.zeros((1, 1, 1, 4), np.float32))
    result = host.run({}, None, "", noise, tokens=np.arange(3), state_norm=np.zeros(4, np.float32))
    want = flow_start(source, _outputs(logits, coefficients), noise)
    np.testing.assert_array_equal(seen[0][0, 0], want)
    np.testing.assert_array_equal(result.actions_norm, want)
