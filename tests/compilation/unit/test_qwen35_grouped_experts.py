"""Numerical and relocation checks for the Qwen3.5 INT4 expert templates."""

import numpy as np
import pytest
from ml_dtypes import bfloat16

from sima_lmm.host.compile_qwen35_experts import _ExpertTemplate, _validate_layout, _weights

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


@pytest.mark.parametrize("slots,packed_rows", [(2, 0), (4, 0), (8, 0), (8, 16), (8, 8)])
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
    model.weights = weights

    tokens = 128 if packed_rows else 1
    hidden = np.zeros((1, 1, tokens, 2048), dtype=bfloat16)
    hidden[..., 0], hidden[..., 1024] = 1, 2
    acc = np.full_like(hidden, 0.5)
    expected = acc.astype(np.float32)
    value = 2 / (1 + np.exp(-1))
    inputs = {}
    if packed_rows:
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


def test_split_int4_shared_record():
    from sima_lmm.host.expert_streaming.records import (
        TemplateLayout, build_record, layout_from_map, shared_layout,
    )
    from sima_lmm.model import FileGenPrecision
    from sima_lmm.model.qwen35_expert import CHUNKS

    base = "model.layers.0.mlp.experts.0"
    mapping = {}
    for name in CHUNKS:
        outputs, inputs = (2048, 512) if name.startswith("down") else (1024, 1024)
        key = f"{base}.{name}.weight"
        mapping[key] = [dict(section=f"reloc.filter.{key}", channel_range=[0, inputs, 0, outputs],
                             dram_start=0, dram_size=inputs * outputs // 2)]
        mapping["scale." + key] = [dict(section=f"reloc.scale.{key}", channel_range=[0, 1, 0, outputs],
                                        dram_start=0, dram_size=2 * outputs)]
    specs = layout_from_map(mapping, base)
    layouts = {n: TemplateLayout(n, mapping, specs) for n in (1, 128)}
    size, offsets = shared_layout(layouts)
    assert size == 1585152 and offsets[1] == offsets[128]
    weights = {"gate_up_proj": np.ones((1024, 2048), np.float32), "down_proj": np.ones((2048, 512), np.float32)}
    weights["gate_up_proj"][:, 1024:] = -2
    data = build_record(weights, mapping, specs, FileGenPrecision.A_BF16_W_INT4)
    for spec in specs:
        section = data[spec.offset:spec.offset + spec.size]
        second = spec.projection.endswith("chunk1")
        if spec.is_scale:
            # MLA stores the two BF16 byte planes separately.
            expected = np.full(spec.size // 2, (2 if second else 1) / 7, dtype=bfloat16)
            np.testing.assert_array_equal(np.sort(section), np.sort(expected.view(np.int8)))
        else:
            assert np.all(section.view(np.uint8) == (0x99 if second else 0x77))
    with pytest.raises(ValueError, match="require INT4"):
        build_record(weights, mapping, specs, FileGenPrecision.A_BF16_W_INT8)
    bad = dict(mapping)
    bad["scale." + key] = [dict(mapping["scale." + key][0], channel_range=[0, 1, 8, 16])]
    with pytest.raises(ValueError, match="differs"):
        shared_layout({**layouts, 128: TemplateLayout(128, bad, specs)})
    with pytest.raises(ValueError, match="three split"):
        layout_from_map(dict(list(mapping.items())[1:]), base)


def test_grouped_settings(tmp_path):
    from types import SimpleNamespace

    from sima_lmm.config.streamed_moe import ExpertStreamingConfig
    from sima_lmm.host.configuration_helper import apply_model_configuration
    from tests.compilation.unit.test_streamed_moe import _qwen35_moe_vlm

    model = SimpleNamespace(cfg=_qwen35_moe_vlm(
        hidden_size=2048, moe_intermediate_size=512, num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
    ))
    path = tmp_path / "config.py"
    path.write_text(
        "def get_model_configuration(model_properties):\n"
        "    return {'moe_cfg': {'split_expert_int4': True},\n"
        "            'expert_streaming': {'qwen35_grouped': 'full', 'cache_bytes': 16 * 2**30}}\n"
    )
    apply_model_configuration(model, path)
    assert model.cfg.expert_streaming.qwen35_grouped == "full"
    with pytest.raises(ValueError, match="cache_bytes"):
        ExpertStreamingConfig.load({"qwen35_grouped": "full"})
    with pytest.raises(ValueError, match="off, full"):
        ExpertStreamingConfig.load({"qwen35_grouped": "invalid"})
    model.cfg.pipeline_cfg.input_token_group_size = 256
    with pytest.raises(SystemExit):
        apply_model_configuration(model, path)
