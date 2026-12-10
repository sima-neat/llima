from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sima_lmm.hf.zonos import Layer
from sima_lmm.model.zonos_recurrent_layer import ZonosRecurrentLayer

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_zonos_top2_uses_fp32_bias_and_weights_original_scores():
    # Scores 0 and 1 tie if the balancing biases are rounded to BF16 first.
    logits = np.array([0.25, 0.25, 2.0, -1], np.float32).reshape(1, 1, 1, 4)
    bias = torch.tensor([1.001, 1.0005, 0.0, 0.0])
    prefix = "lm.layers.1.feed_forward."
    params = {
        prefix + "router.balancing_biases": bias,
        prefix + "latent_up.weight": torch.eye(16),
    }
    source = SimpleNamespace(
        layers=[Layer("gdn", "dense"), Layer("gdn", "moe")],
        config={"lm": {"n_experts": 4, "moe_topk": 2, "moe_routed_dim": 16}},
        tensor=params.__getitem__,
        views={},
        shapes=params,
    )
    layer = ZonosRecurrentLayer(source, 1, bf16=False, bf16_state=False)
    ids, adjusted = layer.select_experts().run(scores=logits)
    np.testing.assert_array_equal(ids.ravel(), [2, 1])
    np.testing.assert_array_equal(adjusted.ravel(), logits.ravel() - bias.numpy())
    selected = logits[..., ids.ravel()]
    first = np.ones((1, 1, 1, 16), np.float32)
    value, weights = layer.combine().run(scores=selected, first=first, second=-first)
    expected = np.exp(selected - selected.max())
    expected /= expected.sum()
    np.testing.assert_allclose(weights, expected, atol=1e-6)
    np.testing.assert_allclose(
        value, first * (expected[..., 0] - expected[..., 1]), atol=1e-6
    )


@pytest.mark.parametrize("bf16_state", [False, True])
def test_zonos_recurrence_carries_key_first_state(bf16_state):
    # A non-symmetric matrix exposes accidental key/value transposes.
    prefix = "lm.layers.1.attention."
    params = {prefix + "dt_bias": torch.zeros(1), prefix + "A_log": torch.zeros(1)}
    source = SimpleNamespace(
        layers=[Layer("gdn", "dense"), Layer("gdn", "moe")],
        config={"lm": {"gdn_heads": 1, "gdn_head_dim": 16}},
        tensor=params.__getitem__,
        views={},
        shapes=params,
    )
    layer = ZonosRecurrentLayer(source, 1, bf16=True, bf16_state=bf16_state)
    graph = layer.recurrence()
    rng = np.random.default_rng(903)
    state = rng.normal(size=(16, 16)).astype(layer.state_dtype)
    for _ in range(3):
        features = rng.normal(size=48).astype(np.float32)
        q, k, v = np.split(features, 3)
        q = q / np.sqrt(q @ q + 1e-6) / 4
        k = k / np.sqrt(k @ k + 1e-6)
        decayed = state.astype(np.float32) * 0.5
        expected = decayed + np.outer(k, (v - k @ decayed) * 0.5)
        zero = np.zeros((1, 1, 1, 1), np.float32)
        out, new = graph.run(
            features=features.reshape(1, 1, 1, 48),
            a=zero,
            b=zero,
            delta=state.reshape(1, 1, 16, 16),
        )
        np.testing.assert_allclose(out.ravel(), q @ expected, atol=1e-6)
        np.testing.assert_allclose(
            new.reshape(16, 16),
            expected.astype(layer.state_dtype).astype(np.float32),
            atol=1e-6,
        )
        state = new.reshape(16, 16).astype(layer.state_dtype)


def test_grouped_prefill_masks_tail_and_hands_off_state():
    prefix = "lm.layers.1.attention."
    params = {prefix + "dt_bias": torch.zeros(1), prefix + "A_log": torch.zeros(1)}
    src = SimpleNamespace(
        layers=[Layer("gdn", "dense"), Layer("gdn", "moe")],
        config={"lm": {"gdn_heads": 1, "gdn_head_dim": 16}},
        tensor=params.__getitem__,
        views={},
        shapes=params,
    )
    grouped = ZonosRecurrentLayer(src, 1, bf16=True, bf16_state=False, rows=128)
    graph = grouped.recurrence(grouped=True)
    single = ZonosRecurrentLayer(src, 1, bf16=True, bf16_state=False).recurrence()
    rng = np.random.default_rng(29)
    reference = rng.normal(0, 0.1, (1, 1, 16, 16)).astype(np.float32)
    state = reference.astype(grouped.dtype)
    for valid in (128, 3):
        features = rng.normal(0, 0.2, (1, 1, 128, 48)).astype(grouped.dtype)
        a = np.full((1, 1, 128, 1), -3, grouped.dtype)
        b = np.zeros_like(a)
        mask = np.zeros_like(a)
        mask[:, :, :valid] = 1
        args = dict(features=features, a=a, b=b, valid=mask, delta=state)
        out, state = graph.run(**args)
        if valid < 128:
            features[:, :, valid:] = 5
            a[:, :, valid:] = 2
            b[:, :, valid:] = 3
            other_out, other_state = graph.run(**args)
            np.testing.assert_array_equal(other_state, state)
            np.testing.assert_array_equal(other_out[:, :, :valid], out[:, :, :valid])
        expected_rows = []
        for row in range(valid):
            sl = slice(row, row + 1)
            y, reference = single.run(
                features=features[:, :, sl].astype(np.float32),
                a=a[:, :, sl].astype(np.float32),
                b=b[:, :, sl].astype(np.float32),
                delta=reference,
            )
            expected_rows.append(y)
        np.testing.assert_allclose(
            out[:, :, :valid].astype(np.float32),
            np.concatenate(expected_rows, axis=2),
            rtol=0.04,
            atol=0.004,
        )
        np.testing.assert_allclose(
            state.astype(np.float32), reference, rtol=0.04, atol=0.005
        )
        state = state.astype(grouped.dtype)
