"""Relocatable MoE expert templates: their records, their LoRA ports and their adapter files."""
from types import SimpleNamespace

import numpy as np
import pytest
from ml_dtypes import int4
from sima_lmm.config.layer_id import LayerID
from sima_lmm.host.compile_lora_adapter import _expert_template_targets, _layer_id_from_weight_map
from sima_lmm.host.expert_templates.records import (
    adapter_sections_from_map,
    layout_from_map,
    quantized_projection,
)
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.language_moe_template_model import (
    TEMPLATE_EXPERT_IDX,
    TEMPLATE_LAYER_IDX,
    LanguageMoeExpertTemplateModel,
)
from sima_lmm.model.model_graph import ModelGraph

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_prequantized_projection_padded_like_the_template():
    # A pre-quantized INT4 projection keeps its values and scales, padded to the template's 32-way
    # split: zero weights and unit scales in the added output channels.
    out_channels, in_channels, blocks = 2880, 512, 2
    rng = np.random.default_rng(0)
    quantized = rng.integers(-8, 8, size=(out_channels, in_channels)).astype(int4)
    scales = rng.uniform(0.01, 0.1, size=(out_channels, blocks)).astype(np.float32)
    qw, qs, extra, precision = quantized_projection((scales, quantized, 256), FileGenPrecision.BF16)
    padded = ModelGraph.int4_split_padded_channels(out_channels)
    assert padded == 3072
    assert extra == padded - out_channels
    assert precision == FileGenPrecision.A_BF16_W_INT4
    assert qw.shape[-1] == padded
    assert qs.shape == (blocks, padded)
    np.testing.assert_array_equal(qw.reshape(in_channels, padded)[:, :out_channels], quantized.astype(np.int8).T)
    assert not qw.reshape(in_channels, padded)[:, out_channels:].any()
    np.testing.assert_array_equal(qs[:, :out_channels], scales.T)
    np.testing.assert_array_equal(qs[:, out_channels:], 1)


def _section(name, size):
    return [{"section": name, "dram_start": 0, "dram_size": size}]


def test_template_lora_sections_are_adapter_ports_not_record_sections():
    base = "model.layers.0.mlp.experts.0"
    lora = "base_model.model.model.layers.0.mlp.experts.0.gate_proj"
    weight_map = {
        f"{base}.gate_proj.weight": _section("data.reloc.a_gate", 4096),
        f"scale.{base}.gate_proj.weight": _section("data.reloc.b_gate_scale", 128),
        f"{lora}.lora_A.weight": _section("data.reloc.c_lora_a", 256),
        f"scale.{lora}.lora_A.weight": _section("data.reloc.d_lora_a_scale", 64),
    }
    specs = layout_from_map(weight_map, base)
    assert [spec.name for spec in specs] == ["data.reloc.a_gate", "data.reloc.b_gate_scale"]
    assert adapter_sections_from_map(weight_map) == [
        {"name": "data.reloc.c_lora_a", "size": 256, "key": f"{lora}.lora_A.weight"},
        {"name": "data.reloc.d_lora_a_scale", "size": 64, "key": f"scale.{lora}.lora_A.weight"},
    ]


def test_adapter_files_of_a_template_are_written_per_expert():
    base = SimpleNamespace(config={"num_hidden_layers": 2, "num_experts": 3})
    path = "/out/M_language_n128_moe_expert_template_stage1_mla_reloc.json"
    targets = _expert_template_targets(path, base)
    assert len(targets) == 6
    name, rename = targets[5]
    assert name == "/out/M_language_n128_moe_expert_template_layer1_expert2_stage1_mla_reloc.json"
    assert _layer_id_from_weight_map(name) == LayerID("group_expert_template", 0)
    assert _layer_id_from_weight_map(path) == LayerID("group_expert_template", 0)
    lora = "base_model.model.model.layers.0.mlp.experts.0.down_proj.lora_B.weight"
    assert rename(lora) == "base_model.model.model.layers.1.mlp.experts.2.down_proj.lora_B.weight"
    assert rename("model.layers.0.mlp.experts.0.up_proj.weight") == "model.layers.1.mlp.experts.2.up_proj.weight"


def _template(num_layers, rank):
    """An expert template whose config answers LoRA lookups with rank(base_name, module)."""
    cfg = SimpleNamespace(lm_cfg=SimpleNamespace(num_hidden_layers=num_layers, get_lora_rank=rank,
                                                 speculative_decoding_cfg=None))
    model = LanguageMoeExpertTemplateModel.__new__(LanguageMoeExpertTemplateModel)
    model.cfg, model.layer_idx, model.expert_idx = cfg, TEMPLATE_LAYER_IDX, TEMPLATE_EXPERT_IDX
    model.hf_model = SimpleNamespace(language_model_param_base_name="model")
    return model


def test_template_has_lora_ports_when_an_adapter_skips_its_layer():
    # The adapter adapts layer 2's experts only; the template, built from layer 0, still gets the ports.
    def rank(base_name, module):
        return 8 if ".layers.2." in base_name and module in ("gate_proj", "down_proj") else None

    ranks = _template(4, rank)._lora_ranks("model.layers.0.mlp.experts.0", ("gate_proj", "up_proj", "down_proj"))
    assert ranks == {"gate_proj": 8, "up_proj": None, "down_proj": 8}


def test_template_rejects_lora_ranks_that_differ_between_layers():
    def rank(base_name, _module):
        return 8 if ".layers.1." in base_name else 16

    with pytest.raises(NotImplementedError, match="differ between layers"):
        _template(3, rank)._lora_ranks("model.layers.0.mlp.experts.0", ("gate_proj",))
