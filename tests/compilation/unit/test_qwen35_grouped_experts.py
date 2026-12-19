"""Numerical and relocation checks for the Qwen3.5 INT4 expert templates."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from sima_lmm.host.compile_qwen35_experts import _ExpertTemplate, _validate_layout, _weights

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("slots,packed_rows", [(2, 16), (4, 16), (8, 16), (8, 8)])
def test_weighted_expert_chain(tmp_path, slots, packed_rows):
    # Drive gate and up from different input blocks. Only output channel 0 changes.
    gate_up = np.zeros((1024, 2048), dtype=bfloat16)
    gate_up[0, 0] = gate_up[512, 1024] = 1
    down = np.zeros((2048, 512), dtype=bfloat16)
    down[0, 0] = 1
    gate_up.tofile(tmp_path / "gate_up_proj.bin")
    down.tofile(tmp_path / "down_proj.bin")
    weights = _weights(tmp_path)
    model = _ExpertTemplate(cfg=None, model_name="expert_test", sima_path=tmp_path)
    model.slots = slots
    model.packed_rows = packed_rows
    model.weights = {f"experts.{i}.{k}": v for i in range(slots) for k, v in weights.items()}

    tokens = 128 if slots == 8 else 1
    hidden = np.zeros((1, 1, tokens, 2048), dtype=bfloat16)
    hidden[..., 0], hidden[..., 1024] = 1, 2
    acc = np.full_like(hidden, 0.5)
    expected = acc.astype(np.float32)
    value = 2 / (1 + np.exp(-1))
    inputs = {}
    if slots == 8:
        # Two experts contribute to token 5. Token 17 has one route. Other slots are padded.
        selector = np.zeros((1, 1, slots * packed_rows, 128), dtype=bfloat16)
        scale = np.zeros((1, 1, slots * packed_rows, 1), dtype=bfloat16)
        for row, token, weight in ((0, 5, 0.25), (packed_rows, 5, 0.75), (2 * packed_rows, 17, 0.5)):
            selector[0, 0, row, token] = 1
            scale[0, 0, row, 0] = weight
        inputs.update(selector=selector, scale=scale)
        expected[0, 0, 5, 0] += value
        expected[0, 0, 17, 0] += value / 2
    else:
        for i in range(slots):
            inputs[f"weight_{i}"] = np.full((1, 1, 1, 1), 1 / slots, dtype=bfloat16)
        expected[0, 0, 0, 0] += value
    actual = model.graph().run(norm_hidden=hidden, acc=acc, **inputs)[0]
    np.testing.assert_allclose(actual, expected, atol=0.025)


def test_incompatible_slot_is_rejected():
    row = dict(section="reloc.filter.down.weight", dram_start=0, channel_range=[0, 512])
    reference = {"down.weight": [row]}
    layout = {
        f"experts.{i}.down.weight": [dict(row, section=f"reloc.filter.experts.{i}.down.weight")]
        for i in range(2)
    }
    _validate_layout(layout, reference, 2)
    layout["experts.1.down.weight"][0]["dram_start"] = 64
    with pytest.raises(ValueError, match="experts.1.down.weight"):
        _validate_layout(layout, reference, 2)
