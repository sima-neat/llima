from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sima_lmm.hf.zonos import Layer
from sima_lmm.hf.zonos_int8 import quantize_rows, write_int8_overlay, ZonosInt8Weights
from sima_lmm.model.zonos_backbone import BackboneParts, ZonosBackbone
from sima_lmm.host.zonos_generation import complete_codes
from sima_lmm.host.zonos_stream import DelayedCodecFrames

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_int8_overlay_preserves_packed_row_axes_and_zero_channels(tmp_path):
    name = "lm.layers.0.feed_forward.w_in.weight"
    native = torch.arange(2 * 8 * 16).reshape(2, 8, 16).float() / 87 - 0.8
    native[1, 2] = 0
    alias = "layers.0.feed_forward.gate_proj.weight"
    tensors = {name: native, "lm.multi_output.weight": native.reshape(-1, 16)}
    router_name = "lm.layers.0.feed_forward.router.router_linear.weight"
    tensors[router_name] = native[0].to(torch.bfloat16)
    source = SimpleNamespace(
        tensor=tensors.__getitem__,
        shapes={k: t.shape for k, t in tensors.items()},
        views={
            alias: (name, (1,)),
            "audio_head.1.weight": ("lm.multi_output.weight", (slice(8, 16),)),
        },
    )
    path = tmp_path / "overlay.safetensors"
    write_int8_overlay(source, path, "test")
    scale, q = ZonosInt8Weights(source, path, revision="test", shared=True).projection(
        alias
    )
    assert q.dtype == np.int8 and scale.shape == (8, 1)
    assert np.all(np.abs(q * scale - native[1].numpy()) <= scale * 0.5001)
    assert scale[2, 0] == 1 and not q[2].any()
    assert ZonosInt8Weights(source, path, revision="test").projection(alias) is None
    head = ZonosInt8Weights(source, path, revision="test", head_only=True)
    assert head.projection(alias) is None
    head_scale, head_weight = head.projection("audio_head.1.weight")
    np.testing.assert_array_equal(head_weight, q)
    np.testing.assert_array_equal(head_scale, scale)
    for options in ({}, {"shared": True}, {"head_only": True}):
        store = ZonosInt8Weights(source, path, revision="test", **options)
        assert router_name not in store.file.keys()
        assert store.projection(router_name) is None
    with pytest.raises(ValueError, match="revision"):
        ZonosInt8Weights(source, path, revision="wrong")


def test_executed_expert_uses_per_token_int8_and_per_channel_weights():
    src = SimpleNamespace(
        layers=[Layer("gdn", "moe")],
        config={"lm": {"moe_routed_dim": 16, "moe_hidden": 32, "n_experts": 2}},
    )
    rng = np.random.default_rng(5)
    matrices = {}
    for key, shape in (("gate_up_proj", (64, 16)), ("down_proj", (16, 32))):
        w, s = quantize_rows(rng.normal(size=shape))
        matrices[key] = s, w
    store = SimpleNamespace(
        shared=False,
        head_only=False,
        expert_matrix=lambda layer, expert, key: matrices[key],
    )
    part = BackboneParts(src, 0, int8_weights=store, bf16=True, bf16_state=False)
    with pytest.raises(ValueError, match="native quantized projections"):
        part.shared_expert(1)
    prefill = BackboneParts(
        src, 0, int8_weights=store, bf16=True, bf16_state=False, rows=128
    )
    graph = prefill.quantized_expert(0, 128)
    checked = set()
    for node in graph._finished_net.nodes["MLA_0"].ir.nodes.values():
        attrs = getattr(node.ir, "quant_attrs", None)
        if not hasattr(attrs, "weight_quant_data"):
            continue
        kind = attrs.conv_attrs.reloc_name.split(".")[-2]
        scales, weights = matrices[kind]
        assert attrs.per_token_quant and attrs.weight_quant_data.dtype == np.int8
        np.testing.assert_array_equal(
            attrs.weight_quant_data.reshape(weights.T.shape), weights.T
        )
        np.testing.assert_array_equal(attrs.requant.sc_correction, scales.T)
        checked.add(kind)
    assert checked == set(matrices)
    rows = rng.normal(size=(1, 1, 128, 16))
    scales = [0.0, 0.001, 0.1, 0.25, 1.0, 2.0, 8.0, 32.0]
    rows *= np.resize(scales, 128).reshape(1, 1, 128, 1)
    rows = rows.astype(part.dtype)
    actual = graph.run(latent=rows)[0]
    single = part.quantized_expert(0, 1)
    expected = np.concatenate(
        [single.run(latent=rows[:, :, i : i + 1])[0] for i in range(128)], axis=2
    )
    np.testing.assert_array_equal(actual, expected)
    assert not actual[:, :, 0].any() and actual[:, :, 1].any()


@pytest.mark.parametrize(("rows", "valid"), [(128, 17), (128, 128), (1, 1)])
def test_expert_dispatch_runs_each_selected_expert_once_on_full_input(rows, valid):
    latent = np.arange(rows, dtype=np.float32).reshape(1, 1, rows, 1)
    ids = np.full((rows, 2), 4)
    ids[:valid, 0] = np.arange(valid) % 3
    ids[:valid, 1] = 3
    calls = []

    def run(layer, width, part, inputs, expert, expert_width, *, jax):
        assert (layer, width, part, expert_width) == (2, rows, "quantized_expert", rows)
        assert inputs["latent"] is latent
        calls.append(expert)
        return (latent + expert,)

    runner = SimpleNamespace(
        int8_weights=object(), c={"moe_routed_dim": 1}, dtype=np.float32, _run=run
    )
    actual = ZonosBackbone._experts(runner, 2, rows, latent, ids, valid, False)
    np.testing.assert_array_equal(sorted(calls), np.unique(ids[:valid]))
    expected = np.zeros_like(actual)
    expected[:, :valid, 0] = (np.arange(valid)[:, None] + ids[:valid]).T
    np.testing.assert_array_equal(actual, expected)


def test_incremental_delay_matches_batch_at_eos_and_budget_edges():
    lm = dict(n_codebooks=4, eoa_id=12, codebook_size=12)
    rng = np.random.default_rng(17)
    for prefix in (0, 3, 12):
        silence = torch.from_numpy(rng.integers(0, 12, (prefix, 4)))
        for length, eoa in (
            (2, None),
            (9, None),
            (5, (1, 3)),
            (11, (7, 0)),
            (11, (6, 3)),
        ):
            rows = torch.from_numpy(rng.integers(0, 12, (length, 4)))
            eos = None
            if eoa:
                rows[eoa] = 12
                eos = max(0, eoa[0] - eoa[1])
            delay = DelayedCodecFrames(silence, lm, 4)
            actual = [f for row in rows for f in delay.push(row)]
            expected = complete_codes(rows, silence, eos, lm, 4)
            np.testing.assert_array_equal(np.asarray(actual).reshape(-1, 4), expected)
