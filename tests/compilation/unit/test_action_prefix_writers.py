"""Head parts that write prefix rows (prefix writers), the embeds segment and the memory encoder."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.config.layer_id import LayerID
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.action.host_engine import HostActionModel, ReferenceRun, assemble_prefix
from sima_lmm.model.action.memory_encoder import (
    MEMORY_INPUTS, EpisodeEvent, EventMemoryEncoderModel, MemoryEncoderSpec, MemoryEvent, MemoryRule, episode_events,
    memory_encoder_reference, memory_events, memory_inputs, nearest_frame,
)
from sima_lmm.model.action.prefix_layout import (
    PrefixSegment, SegmentKind, check_contiguous, prefix_pad, prefix_positions,
)
from sima_lmm.model.action.vla_config import (
    VLA_CONFIG_SCHEMA_FLOW_SOURCE, Bind, PrefixConfig, VlaConfig,
)
from tests.compilation.unit.test_action_model import HORIZON, LANES, LAYERS, _vla

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

WIDTH = 96  # the tiny backbone's hidden width
EVENTS, TOKENS, PROMPT = 3, 2, (5, 6)
SLOT = len(PROMPT) + EVENTS * TOKENS


def _segments(memory_rows=SLOT):
    return [PrefixSegment(SegmentKind.EMBEDS, memory_rows, key="memory_encoder"),
            PrefixSegment(SegmentKind.IMAGE, 8, key="cam"),
            PrefixSegment(SegmentKind.LANGUAGE, 10, key="observation.language")]


def _vla_with_memory(state=False) -> VlaConfig:
    vla = _vla()
    segments = _segments() + ([PrefixSegment(SegmentKind.STATE, 1, att=1, key="observation.state")] if state else [])
    vla.prefix = PrefixConfig(LAYERS, vla.prefix.tokens, segments)
    return vla


# ------------------------------------------------------------------ the embeds segment


def test_an_embeds_segment_needs_the_key_of_its_writer():
    with pytest.raises(ValueError, match="key of the head part"):
        PrefixSegment(SegmentKind.EMBEDS, 4)
    assert PrefixSegment.from_json(_segments()[0].to_json()) == _segments()[0]
    with pytest.raises(ValueError, match="names no head part"):
        PrefixConfig(LAYERS, 64, [PrefixSegment(SegmentKind.EMBEDS, 4, key="unknown")])
    with pytest.raises(ValueError, match="distinct"):
        PrefixConfig(LAYERS, 64, [PrefixSegment(SegmentKind.EMBEDS, 4, key="memory_encoder")] * 2)


def test_the_last_valid_rows_of_an_embeds_segment_are_valid():
    segments = _segments()
    pad = prefix_pad(segments, language_tokens=3, embeds_valid={"memory_encoder": 4})
    assert pad.tolist() == [False] * 4 + [True] * 4 + [True] * 8 + [True] * 3 + [False] * 7
    # Masked rows do not advance positions: the valid rows are dense from the block on.
    assert prefix_positions(pad)[4] == 0 and prefix_positions(pad)[8] == 4


def test_an_empty_memory_block_masks_the_whole_slot():
    for valid in ({}, {"memory_encoder": 0}):
        pad = prefix_pad(_segments(), language_tokens=3, embeds_valid=valid)
        assert not pad[:8].any() and pad[8:19].all()
        assert prefix_positions(pad)[8] == 0


def test_bad_valid_counts_are_refused():
    with pytest.raises(ValueError, match="8 rows; 9 valid"):
        prefix_pad(_segments(), language_tokens=3, embeds_valid={"memory_encoder": 9})
    with pytest.raises(ValueError, match="embeds segments"):
        prefix_pad(_segments(), language_tokens=3, embeds_valid={"other": 1})


def test_layouts_whose_valid_rows_can_split_are_refused():
    check_contiguous(_segments())
    image, language = _segments()[1:]
    with pytest.raises(ValueError, match="must be the first"):
        check_contiguous([image, _segments()[0], language])
    with pytest.raises(ValueError, match="must be the last"):
        check_contiguous([_segments()[0], language, image])


def test_writers_come_in_segment_order_and_bump_the_schema():
    vla = _vla_with_memory(state=True)
    assert vla.prefix.writers() == [("memory_encoder", 0), ("state_encoder", 26)]
    ids = vla.get_layer_ids()
    first = ids.index(vla.head.layer_ids()[0])
    assert ids[first - 2:first] == [LayerID("memory_encoder", 0), LayerID("state_encoder", 0)]
    assert list(vla.model_properties()["part_layers"])[:2] == ["MEMORY_ENCODER", "STATE_ENCODER"]
    assert vla.to_json({}, {})["schema"] == VLA_CONFIG_SCHEMA_FLOW_SOURCE
    assert _vla().to_json({}, {})["schema"] == 1


# --------------------------------------------------------------------- the host engine


def test_assemble_prefix_zeroes_the_rows_before_the_valid_ones():
    vla = _vla_with_memory()
    rows = np.arange(1, 9, dtype=np.float32)[:, None] * np.ones((1, WIDTH), np.float32)
    hidden, pad, _ = assemble_prefix(vla, set(), lambda key: np.ones((8, WIDTH)), np.ones((3, WIDTH)), {0: rows},
                                     constant_rows=lambda ids: np.full((len(ids), WIDTH), 9.0),
                                     embeds_valid={"memory_encoder": 4})
    np.testing.assert_array_equal(hidden[0:8, 0], [0, 0, 0, 0, 5, 6, 7, 8])
    assert pad[4:8].all() and not pad[:4].any()
    with pytest.raises(ValueError, match="embeds rows at 0 were not computed"):
        assemble_prefix(vla, set(), lambda key: np.ones((8, WIDTH)), np.ones((3, WIDTH)), {},
                        constant_rows=lambda ids: np.zeros((len(ids), WIDTH)))


class _Part:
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


def test_a_writer_runs_before_the_prefix_and_its_rows_land_at_its_begin():
    vla = _vla_with_memory()
    vla.step_tables = {}
    calls = []
    memory = np.full((1, 1, 2, 3), 4.0, np.float32)
    writer = _Part("memory_encoder", "request", {"memory_segments": ((1, 1, 2, 3), "input:memory_segments")},
                   {"rows": Bind.INPUT_EMBEDS},
                   lambda segments: calls.append("writer") or [np.repeat(segments, 3, axis=2)], {"rows": 0})
    reader = _Part("source_prior", "request", {}, {"out": Bind.buffer("unused")},
                   lambda: calls.append("reader") or [np.zeros(1)])
    step = _Part("action_expert", "step", {"actions": ((1, 1, HORIZON, LANES), Bind.ACTIONS)},
                 {"velocity": Bind.VELOCITY}, lambda actions: [np.zeros_like(actions)])
    host = HostActionModel.__new__(HostActionModel)
    host.model = SimpleNamespace(head_parts=lambda: [reader, writer, step], sima_path=None)
    host.cfg, host.contract, host.eval_mode, host.keep_parts = vla, {"state": {"padded_size": 4}}, None, False
    host._networks, host._step_tables = {}, {}
    host.policy = SimpleNamespace(actions=lambda x, state: (x, x), clip=lambda values: values)

    def prefix(images, tokens, written=None, embeds_valid=None):
        calls.append("prefix")
        assert list(written) == [0] and written[0].shape == (6, 3) and (written[0] == 4).all()
        assert embeds_valid == {"memory_encoder": 2}
        return {}, np.ones(vla.prefix.tokens, bool)

    host.prefix = prefix
    host.run({}, None, "", np.zeros((HORIZON, LANES), np.float32), tokens=np.arange(3),
             state_norm=np.zeros(2, np.float32), inputs={"memory_segments": memory},
             embeds_valid={"memory_encoder": 2})
    assert calls == ["writer", "prefix", "reader"]


def test_reference_run_takes_embeds_rows_from_the_float_reference():
    run = ReferenceRun.__new__(ReferenceRun)
    run.cfg, run.contract = _vla_with_memory(), {"cameras": [{"key": "cam", "mean": [0.5] * 3, "std": [0.5] * 3}],
                                                 "state": {"padded_size": 4}}
    seen = {}

    def embeds(key, inputs):
        seen[key] = inputs
        return np.full((SLOT, WIDTH), 7.0, np.float32)

    run.reference = SimpleNamespace(vision=lambda image: np.ones((8, WIDTH), np.float32), embeds=embeds,
                                    embed=lambda tokens: np.zeros((len(tokens), WIDTH), np.float32))
    hidden, pad, _, rows = run.prefix_inputs({"cam": np.zeros((28, 28, 3), np.uint8)}, np.arange(4), None,
                                             {"memory_slot": np.ones(1)}, {"memory_encoder": 1})
    assert list(seen["memory_encoder"]) == ["memory_slot"] and "embeds:memory_encoder" in rows
    np.testing.assert_array_equal(hidden[0:8, 0], [0, 0, 0, 0, 0, 0, 0, 7])
    assert pad[7] and not pad[:7].any()


# -------------------------------------------------------------------- the memory encoder


def _spec(patch_proj=False, layers=1, prompt=PROMPT) -> MemoryEncoderSpec:
    return MemoryEncoderSpec(segment="mam.action_encoder", attention="mam.cross_attn", events=EVENTS,
                             tokens=TOKENS, segment_rows=6, anchor_rows=4, anchor_width=24 if patch_proj else 32,
                             action_dim=4, heads=4, layers=layers, patch_proj=patch_proj, prompt=prompt,
                             embedding="embed.weight" if prompt else "")


def _params(rng, spec: MemoryEncoderSpec, width=32, hidden=32, max_age=5) -> dict[str, np.ndarray]:
    def w(*shape, scale=0.2):
        return rng.normal(0, scale, shape).astype(np.float32)

    seg, att = spec.segment, spec.attention
    params = {
        f"{seg}.conv.0.weight": w(hidden, spec.action_dim, 3, scale=0.5), f"{seg}.conv.0.bias": w(hidden),
        f"{seg}.conv.2.weight": w(hidden, hidden, 3), f"{seg}.conv.2.bias": w(hidden),
        f"{seg}.head.weight": w(width, hidden), f"{seg}.head.bias": w(width),
        f"{seg}.query_norm.weight": 1 + w(width), f"{seg}.query_norm.bias": w(width),
        f"{seg}.token_offsets": w(spec.tokens, width), f"{seg}.age_embedding.weight": w(max_age, width),
        f"{att}.out_norm.weight": 1 + w(width), f"{att}.out_norm.bias": w(width),
        "embed.weight": w(10, width),
    }
    if spec.patch_proj:
        params |= {f"{att}.patch_proj.weight": w(width, spec.anchor_width), f"{att}.patch_proj.bias": w(width)}
    for i in range(spec.layers):
        layer = spec.layer(i)
        params |= {
            f"{layer}.q_norm.weight": 1 + w(width), f"{layer}.q_norm.bias": w(width),
            f"{layer}.kv_norm.weight": 1 + w(width), f"{layer}.kv_norm.bias": w(width),
            f"{layer}.attn.qkv_proj.weight": w(3 * width, width), f"{layer}.attn.qkv_proj.bias": w(3 * width),
            f"{layer}.attn.o_proj.weight": w(width, width), f"{layer}.attn.o_proj.bias": w(width),
            f"{layer}.mlp.0.weight": 1 + w(width), f"{layer}.mlp.0.bias": w(width),
            f"{layer}.mlp.1.weight": w(2 * width, width), f"{layer}.mlp.1.bias": w(2 * width),
            f"{layer}.mlp.4.weight": w(width, 2 * width), f"{layer}.mlp.4.bias": w(width),
        }
    return params


def _events(rng, spec: MemoryEncoderSpec, lengths) -> list[MemoryEvent]:
    return [MemoryEvent(rng.normal(0, 1, (length, spec.action_dim)),
                        rng.normal(0, 1, (spec.anchor_rows, spec.anchor_width)),
                        rng.normal(0, 1, (spec.anchor_rows, spec.anchor_width))) for length in lengths]


def _direct(params, spec: MemoryEncoderSpec, events, history=240) -> np.ndarray:
    """Every event on its own, as the published memory encoder computes it: its actions at the
    front of a zeroed history-long buffer, two Conv1d(3, padding 1) + GELU over the whole buffer,
    the mean over the event's steps, head, LayerNorm, + per-token offsets; one pre-norm
    cross-attention block (nn.MultiheadAttention with a packed input projection) to the two
    anchor frames; the output LayerNorm; + the age embedding (age 0 = newest). FP64."""
    p = {name: np.asarray(value, np.float64) for name, value in params.items()}
    gelu = np.vectorize(lambda v: 0.5 * v * (1 + math.erf(v / math.sqrt(2))))

    def norm(name, x):
        y = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + spec.norm_epsilon)
        return y * p[f"{name}.weight"] + p[f"{name}.bias"]

    def conv(name, x):
        weight, padded = p[f"{name}.weight"], np.pad(x, ((1, 1), (0, 0)))
        return sum(padded[j:j + len(x)] @ weight[:, :, j].T for j in range(3)) + p[f"{name}.bias"]

    seg, att, layer = spec.segment, spec.attention, spec.layer(0)
    width = p[f"{seg}.head.weight"].shape[0]
    heads, out = spec.heads, []
    for k, event in enumerate(events):
        x = np.zeros((history, spec.action_dim))
        x[:len(event.actions)] = event.actions
        h = gelu(conv(f"{seg}.conv.2", gelu(conv(f"{seg}.conv.0", x))))
        pooled = h[:len(event.actions)].mean(0)
        q = norm(f"{seg}.query_norm", pooled @ p[f"{seg}.head.weight"].T + p[f"{seg}.head.bias"])
        queries = q + p[f"{seg}.token_offsets"]
        kv = np.concatenate([event.start, event.end]).astype(np.float64)
        if spec.patch_proj:
            kv = kv @ p[f"{att}.patch_proj.weight"].T + p[f"{att}.patch_proj.bias"]
        qn, kvn = norm(f"{layer}.q_norm", queries), norm(f"{layer}.kv_norm", kv)
        w, b = p[f"{layer}.attn.qkv_proj.weight"], p[f"{layer}.attn.qkv_proj.bias"]
        qq, kk, vv = qn @ w[:width].T + b[:width], kvn @ w[width:2 * width].T + b[width:2 * width], \
            kvn @ w[2 * width:].T + b[2 * width:]
        d = width // heads

        def softmax(s):
            e = np.exp(s - s.max(-1, keepdims=True))
            return e / e.sum(-1, keepdims=True)

        context = np.concatenate([
            softmax(qq[:, i * d:(i + 1) * d] @ kk[:, i * d:(i + 1) * d].T / math.sqrt(d)) @ vv[:, i * d:(i + 1) * d]
            for i in range(heads)], axis=1)
        y = queries + context @ p[f"{layer}.attn.o_proj.weight"].T + p[f"{layer}.attn.o_proj.bias"]
        m = gelu(norm(f"{layer}.mlp.0", y) @ p[f"{layer}.mlp.1.weight"].T + p[f"{layer}.mlp.1.bias"])
        y = y + m @ p[f"{layer}.mlp.4.weight"].T + p[f"{layer}.mlp.4.bias"]
        age = p[f"{seg}.age_embedding.weight"][min(len(events) - 1 - k, len(p[f"{seg}.age_embedding.weight"]) - 1)]
        out.append(norm(f"{att}.out_norm", y) + age)
    return np.concatenate(out)


def test_memory_inputs_follow_the_stated_construction():
    """Two events in the last two of three slots: the prompt's rows just before them."""
    spec, rng = _spec(), np.random.default_rng(1)
    events = _events(rng, spec, [1, 5])
    ages = np.arange(5, dtype=np.float32)[:, None] * np.ones((1, 32), np.float32)
    prompt = np.full((2, 32), -3.0, np.float32)
    inputs = memory_inputs(spec, events, ages, prompt)
    assert list(inputs) == list(MEMORY_INPUTS)
    assert inputs["memory_segments"].shape == (1, 3, 6, 4) and inputs["memory_mask"].shape == (1, 1, 6, 24)
    assert inputs["memory_slot"].shape == (1, 1, 8, 32) and inputs["memory_gate"].shape == (1, 1, 8, 1)
    np.testing.assert_array_equal(inputs["memory_segments"][0, 2, :5], events[1].actions.astype(np.float32))
    assert not inputs["memory_segments"][0, 2, 5:].any() and not inputs["memory_segments"][0, 0].any()
    np.testing.assert_allclose(inputs["memory_pool"][0, 0, 2, 12:17], 0.2)
    assert inputs["memory_pool"][0, 0, 2].sum() == pytest.approx(1) and not inputs["memory_pool"][0, 0, 0].any()
    assert (inputs["memory_mask"][0, 0, 2:4, 8:16] == 0).all() and (inputs["memory_mask"][0, 0, 2:4, :8] < -1e38).all()
    assert (inputs["memory_mask"][0, 0, 0:2] == 0).sum() == 2 and (inputs["memory_mask"][0, 0, 0:2, 0] == 0).all()
    # Slot rows: 2 masked (the empty first event slot), prompt, event 0 (age 1), event 1 (age 0).
    np.testing.assert_array_equal(inputs["memory_slot"][0, 0, :, 0], [0, 0, -3, -3, 1, 1, 0, 0])
    np.testing.assert_array_equal(inputs["memory_gate"][0, 0, :, 0], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(inputs["memory_anchors"][0, 0, 20:24], events[1].end.astype(np.float32))
    assert spec.valid_rows(2) == 6 and spec.valid_rows(0) == 0 and spec.rows == SLOT
    empty = memory_inputs(spec, [], ages, prompt)
    assert not empty["memory_slot"].any() and not empty["memory_gate"].any()
    with pytest.raises(ValueError, match="takes 1..5"):
        memory_inputs(spec, _events(rng, spec, [6]), ages, prompt)
    with pytest.raises(ValueError, match="3 slots"):
        memory_inputs(spec, _events(rng, spec, [1] * 4), ages, prompt)
    with pytest.raises(ValueError, match="give their embedding"):
        memory_inputs(spec, events, ages)


@pytest.mark.parametrize("patch_proj", [False, True])
def test_the_slotted_formulation_equals_each_event_on_its_own(patch_proj):
    """The longest segment (slot rows - 1) reads the row after its end exactly as the history-long
    buffer does; old ages are clamped to the table."""
    spec, rng = _spec(patch_proj), np.random.default_rng(2)
    params = _params(rng, spec, max_age=2)
    prompt = params["embed.weight"][list(PROMPT)]
    for lengths in ([5, 1, 3], [2], [5, 5], []):
        events = _events(rng, spec, lengths)
        inputs = memory_inputs(spec, events, params[f"{spec.segment}.age_embedding.weight"], prompt)
        got = memory_encoder_reference(params.__getitem__, spec, inputs)
        block = spec.valid_rows(len(events))
        # The rows before the block are zero; the block is the prompt, then each event on its own.
        assert not got[:spec.rows - block].any()
        if events:
            np.testing.assert_array_equal(got[spec.rows - block:][:len(PROMPT)], prompt)
            # The inputs are float32 (the pool's 1/len included); the rest is FP64 on both sides.
            np.testing.assert_allclose(got[spec.rows - block + len(PROMPT):], _direct(params, spec, events),
                                       rtol=1e-6, atol=1e-6)
        assert np.isfinite(got).all()


@pytest.mark.parametrize("patch_proj", [False, True])
def test_memory_encoder_graph_matches_the_reference(patch_proj):
    spec, rng = _spec(patch_proj), np.random.default_rng(3)
    params = _params(rng, spec)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    backbone = _vla().backbone
    part = EventMemoryEncoderModel(backbone, "m_memory_encoder", hf_model=hf, spec=spec, width=32, row=2)
    assert (part.PART, part.PHASE, part.layer_id, part.writes_prefix) == (
        "memory_encoder", "request", LayerID("memory_encoder", 0), True)
    binds = {port: bind for port, (_, bind) in part.inputs().items()}
    assert binds == {name: f"input:{name}" for name in MEMORY_INPUTS}
    assert part.outputs() == {"rows": Bind.INPUT_EMBEDS} and part.begins() == {"rows": 2}
    assert part.output_shapes() == [(1, 1, SLOT, 32)]
    tables = part.host_tables()
    np.testing.assert_array_equal(tables["memory_age_embedding"], params[f"{spec.segment}.age_embedding.weight"])
    np.testing.assert_array_equal(tables["memory_prompt_embedding"], params["embed.weight"][list(PROMPT)])
    graph = part.finished_graph(quantizable=True)
    for lengths in ([5, 1, 3], [2], []):
        inputs = memory_inputs(spec, _events(rng, spec, lengths), params[f"{spec.segment}.age_embedding.weight"],
                               tables["memory_prompt_embedding"])
        got = graph.run(**inputs)[0].reshape(spec.rows, 32).astype(np.float64)
        want = memory_encoder_reference(params.__getitem__, spec, inputs)
        # Outside the events' rows the graph's rows are the slot input itself: zero or the prompt.
        events = inputs["memory_gate"][0, 0, :, 0] > 0
        np.testing.assert_array_equal(got[~events], want[~events])
        if events.any():
            cosine = (got[events] * want[events]).sum() / np.linalg.norm(got[events]) / np.linalg.norm(want[events])
            assert cosine >= 0.9999
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)
        assert np.isfinite(got).all()
    part.finished_graph(quantizable=False)  # the BF16 graph builds from the same operators


def test_the_model_builds_writers_from_the_family_and_checks_their_rows():
    from sima_lmm.model.action.action_model import ActionModel

    spec, hf = _spec(), object()
    vla = _vla_with_memory()
    model = SimpleNamespace(cfg=vla, model_name="m", family=SimpleNamespace(prefix_writer=lambda part: spec))
    model._segment_rows = lambda row: ActionModel._segment_rows(model, row)
    writer = ActionModel._prefix_writer(model, "memory_encoder", 0, {"sima_path": Path("."), "hf_model": hf})
    assert isinstance(writer, EventMemoryEncoderModel) and writer.row == 0 and writer.model_name == "m_memory_encoder"
    assert writer.width == WIDTH
    model.family = SimpleNamespace(prefix_writer=lambda part: None)
    with pytest.raises(ValueError, match="describes no such prefix writer"):
        ActionModel._prefix_writer(model, "memory_encoder", 0, {})
    model.family = SimpleNamespace(prefix_writer=lambda part: MemoryEncoderSpec(**{**spec.__dict__, "events": 2}))
    with pytest.raises(ValueError, match="writes 6 rows; its segment has 8"):
        ActionModel._prefix_writer(model, "memory_encoder", 0, {})


def test_the_state_encoder_is_a_prefix_writer():
    from sima_lmm.model.action.source_prior import SourcePriorModel, SourcePriorSpec
    from sima_lmm.model.action.state_encoder import StateEncoderModel

    backbone = _vla().backbone
    assert StateEncoderModel(backbone, "m_state_encoder", lanes=4, width=WIDTH, row=7).writes_prefix
    spec = SourcePriorSpec(readout=1, norm="n", state_dim=2, state_linears=(), trunk=("t",), logits="l",
                           coefficients="c")
    assert not SourcePriorModel(backbone, "m_source_prior", spec=spec, width=WIDTH, lanes=4, components=2).writes_prefix


# ----------------------------------------------------------------------------- the memory rule


def _window_rule(window_rows, mask, rule: MemoryRule):
    """The reference's append-only causal rule over its fixed window buffer (valid slots in mask),
    written as the reference states it: (start, end) slots of the window, oldest first."""
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        return []
    present = set(valid.tolist())
    closes = [int(valid[0])]
    for i in range(int(valid[0]) + 1, int(valid[-1]) + 1):
        if i not in present or i - closes[-1] < rule.min_gap:
            continue
        novelty = float(np.linalg.norm(window_rows[i] - window_rows[i - 1])) if (i - 1) in present else 0.0
        if novelty > rule.threshold or i - closes[-1] >= rule.max_segment:
            closes.append(i)
    if rule.live_tail and closes[-1] != int(valid[-1]):
        closes.append(int(valid[-1]))
    return [(closes[k - 1] if k else closes[k], closes[k]) for k in range(len(closes))][-rule.max_events:]


@pytest.mark.parametrize("live_tail", [True, False])
def test_episode_events_follow_the_reference_rule_over_its_window(live_tail):
    rule = MemoryRule(window=30, threshold=0.6, max_segment=7, min_gap=3, live_tail=live_tail, max_events=5)
    rng = np.random.default_rng(4)
    # Runs of constant rows with jumps, so both close conditions occur.
    rows = np.repeat(rng.normal(0, 1, (40, 4)), rng.integers(1, 6, 40), axis=0)[:80].astype(np.float32)
    for steps in (0, 1, 2, 5, 17, 30, 31, 47, 80):
        window = np.zeros((rule.window, 4), np.float32)
        mask = np.zeros(rule.window, bool)
        kept = min(steps, rule.window)
        if kept:
            window[-kept:], mask[-kept:] = rows[steps - kept:steps], True
        want = [(s - rule.window + steps, e - rule.window + steps) for s, e in _window_rule(window, mask, rule)]
        got = episode_events(rows[:steps], range(steps + 1), rule)
        assert [(event.start, event.end) for event in got] == want
        assert all((event.start_frame, event.end_frame) == (event.start, event.end) for event in got)


def test_request_anchors_snap_to_the_nearest_request_frame():
    assert nearest_frame([0, 4, 8], 2) == 0 and nearest_frame([0, 4, 8], 3) == 4 and nearest_frame([0, 4, 8], 6) == 4
    assert nearest_frame([0, 4, 8], 11) == 8
    rule = MemoryRule(window=240, threshold=0.25, max_segment=40, min_gap=4, live_tail=True, max_events=12)
    rows = np.zeros((8, 4), np.float32)
    rows[5:] = 1.0
    got = episode_events(rows, [0, 4, 8], rule, anchors="request")
    assert [(e.start, e.end) for e in got] == [(0, 0), (0, 5), (5, 7)]
    assert [(e.start_frame, e.end_frame) for e in got] == [(0, 0), (0, 4), (4, 8)]
    with pytest.raises(ValueError, match="No frame of step 5"):
        episode_events(rows, [0, 4, 8], rule)
    with pytest.raises(ValueError, match="Unknown anchors"):
        episode_events(rows, [0, 4, 8], rule, anchors="nearest")
    features = {step: np.full((4, 32), step, np.float32) for step in (0, 4, 8)}
    events = memory_events(rows, got, features.__getitem__)
    assert [len(event.actions) for event in events] == [1, 6, 3] and (events[2].end == 8).all()
    assert MemoryRule.from_contract({"window": 240, "tau_action": 0.25, "max_segment": 40, "min_gap": 4,
                                     "live_tail": True, "max_events": 12, "mode": "causal"}) == rule


@pytest.mark.parametrize("mode, message", [(None, r"no mode \(memory.mode\)"), ("nms", "only the causal rule")])
def test_the_memory_rule_needs_a_stated_causal_mode(mode, message):
    memory = {"window": 240, "tau_action": 0.25, "max_segment": 40, "min_gap": 4, "live_tail": True, "max_events": 12}
    if mode is not None:
        memory["mode"] = mode
    with pytest.raises(ValueError, match=message):
        MemoryRule.from_contract(memory)


@pytest.mark.parametrize("patch_proj", [False, True])
def test_memory_encoder_treats_its_anchor_pair_slots_alike(patch_proj):
    """Permuting the anchor pair slots (2K rows each) of memory_anchors and the columns of
    memory_mask the same way leaves every output row unchanged: no per-slot term on the anchors."""
    spec, rng = _spec(patch_proj, layers=2), np.random.default_rng(5)
    params = _params(rng, spec)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params=params)
    part = EventMemoryEncoderModel(_vla().backbone, "m_memory_encoder", hf_model=hf, spec=spec, width=32, row=2)
    graph = part.finished_graph(quantizable=True)
    inputs = memory_inputs(spec, _events(rng, spec, [5, 1, 3]), params[f"{spec.segment}.age_embedding.weight"],
                           part.host_tables()["memory_prompt_embedding"])
    pair = 2 * spec.anchor_rows
    slots = spec.keys // pair
    assert slots * pair == spec.keys and slots > 1
    order = rng.permutation(slots)
    columns = (order[:, None] * pair + np.arange(pair)).reshape(-1)
    permuted = dict(inputs)
    permuted["memory_anchors"] = inputs["memory_anchors"][..., columns, :]
    permuted["memory_mask"] = inputs["memory_mask"][..., columns]
    np.testing.assert_allclose(graph.run(**permuted)[0], graph.run(**inputs)[0], rtol=1e-5, atol=1e-5)
