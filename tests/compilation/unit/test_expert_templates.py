"""Relocatable MoE expert templates: their records, their LoRA ports and their adapter files."""
import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from ml_dtypes import int4
from safetensors.numpy import save_file
from sima_lmm.config.layer_id import LayerID
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.host.compile_lora_adapter import _expert_template_targets, _layer_id_from_weight_map
from sima_lmm.host.expert_templates.records import (
    SectionSpec,
    adapter_sections_from_map,
    bind_expert_weights,
    build_record,
    layout_from_map,
    quantized_projection,
)
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.language_moe_template_model import (
    TEMPLATE_EXPERT_IDX,
    TEMPLATE_LAYER_IDX,
    LanguageMoeExpertTemplateModel,
    expert_weights,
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


@dataclass
class _Requant:
    sc_correction: np.ndarray


@dataclass
class _ConvQuantAttrs:
    conv_attrs: SimpleNamespace
    weight_quant_data: np.ndarray
    bias_quant_data: np.ndarray | None
    requant: _Requant


@pytest.mark.parametrize("template_channels", [2880, 3072])
def test_bound_expert_weights_follow_the_template_padding(template_channels):
    # A template with a LoRA branch keeps its INT4 outputs unpadded (2880), one without pads them to
    # the 32-way split (3072); the bound expert fills the real channels either way.
    out_channels, in_channels, blocks = 2880, 512, 2
    rng = np.random.default_rng(1)
    quantized = rng.integers(-8, 8, size=(out_channels, in_channels)).astype(int4)
    scales = rng.uniform(0.01, 0.1, size=(out_channels, blocks)).astype(np.float32)
    attrs = _ConvQuantAttrs(
        SimpleNamespace(reloc_name="model.layers.0.mlp.experts.0.down_proj.weight"),
        np.zeros((1, 1, in_channels, 1, template_channels), int4), None,
        _Requant(np.ones((blocks, template_channels), np.float32)),
    )
    node = SimpleNamespace(ir=SimpleNamespace(quant_attrs=attrs))
    bind_expert_weights(SimpleNamespace(nodes={"conv": node}), {"down_proj": (scales, quantized, 256)})
    bound = node.ir.quant_attrs
    weight = np.asarray(bound.weight_quant_data, np.int8).reshape(in_channels, template_channels)
    np.testing.assert_array_equal(weight[:, :out_channels], quantized.astype(np.int8).T)
    assert not weight[:, out_channels:].any()
    np.testing.assert_array_equal(bound.requant.sc_correction[:, :out_channels], scales.T)
    np.testing.assert_array_equal(bound.requant.sc_correction[:, out_channels:], 1)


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
                                                 moe_cfg=SimpleNamespace(num_experts=4),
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


def test_template_has_lora_ports_when_an_adapter_names_one_expert():
    # The adapter adapts expert 3 of layer 1 only; the template, built from expert 0, still gets the port.
    def rank(base_name, module):
        return 8 if base_name.endswith(".layers.1.mlp.experts.3") and module == "up_proj" else None

    ranks = _template(2, rank)._lora_ranks("model.layers.0.mlp.experts.0", ("gate_proj", "up_proj", "down_proj"))
    assert ranks == {"gate_proj": None, "up_proj": 8, "down_proj": None}


def test_template_rejects_lora_ranks_that_differ_between_layers():
    def rank(base_name, _module):
        return 8 if ".layers.1." in base_name else 16

    with pytest.raises(NotImplementedError, match="differ"):
        _template(3, rank)._lora_ranks("model.layers.0.mlp.experts.0", ("gate_proj",))


def _checkpoint(path, model_type, tensors):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    save_file(tensors, str(path / "model.safetensors"))
    return LocalHuggingFaceModel.create_from_directory(path)


@pytest.mark.parametrize("expert", [0, 2])
def test_fused_gpt_oss_experts_read_as_per_expert_tensors(tmp_path, expert):
    # gpt-oss: gate_up_proj (E, hidden, 2 * inter) with gate/up interleaved on the last axis, as
    # transformers' GptOssExperts computes it; down_proj (E, inter, hidden); biases alongside.
    np_rng = np.random.default_rng(5)
    experts, hidden, inter = 3, 8, 6
    gate_up = np_rng.normal(size=(experts, hidden, 2 * inter)).astype(np.float32)
    gate_up_bias = np_rng.normal(size=(experts, 2 * inter)).astype(np.float32)
    down = np_rng.normal(size=(experts, inter, hidden)).astype(np.float32)
    down_bias = np_rng.normal(size=(experts, hidden)).astype(np.float32)
    base = "model.layers.1.mlp.experts"
    hf = _checkpoint(tmp_path / "ckpt", "gpt_oss", {
        f"{base}.gate_up_proj": gate_up, f"{base}.gate_up_proj_bias": gate_up_bias,
        f"{base}.down_proj": down, f"{base}.down_proj_bias": down_bias,
    })
    name = f"{base}.{expert}"
    x = np_rng.normal(size=(hidden,)).astype(np.float32)
    fused_gate_up = x @ gate_up[expert] + gate_up_bias[expert]
    for proj, ref in [("gate_proj", fused_gate_up[0::2]), ("up_proj", fused_gate_up[1::2])]:
        assert hf.param_exists(f"{name}.{proj}.weight")
        w, b = hf.load_np_param(f"{name}.{proj}.weight"), hf.load_np_param(f"{name}.{proj}.bias")
        assert w.shape == (inter, hidden)
        np.testing.assert_allclose(w @ x + b, ref, rtol=1e-5, atol=1e-5)
    y = np_rng.normal(size=(inter,)).astype(np.float32)
    w, b = hf.load_np_param(f"{name}.down_proj.weight"), hf.load_np_param(f"{name}.down_proj.bias")
    np.testing.assert_allclose(w @ y + b, y @ down[expert] + down_bias[expert], rtol=1e-5, atol=1e-5)
    # A layer without fused tensors has no per-expert view.
    assert not hf.param_exists("model.layers.5.mlp.experts.0.gate_proj.weight")
    # The record builder reads the same per-expert views.
    weights = expert_weights(hf.load_np_param, name, False, hf.param_exists)
    assert set(weights) == {"gate_proj", "up_proj", "down_proj", "gate_proj.bias", "up_proj.bias",
                            "down_proj.bias"}


def test_fused_chunked_experts_read_as_per_expert_tensors(tmp_path):
    # Qwen3.5-MoE layout: gate_up_proj (E, 2 * inter, hidden), first half gate; down_proj (E, hidden, inter).
    np_rng = np.random.default_rng(6)
    experts, hidden, inter = 2, 8, 6
    gate_up = np_rng.normal(size=(experts, 2 * inter, hidden)).astype(np.float32)
    down = np_rng.normal(size=(experts, hidden, inter)).astype(np.float32)
    base = "model.layers.0.mlp.experts"
    hf = _checkpoint(tmp_path / "ckpt", "qwen3_5_moe_text",
                     {f"{base}.gate_up_proj": gate_up, f"{base}.down_proj": down})
    np.testing.assert_array_equal(hf.load_np_param(f"{base}.1.gate_proj.weight"), gate_up[1, :inter])
    np.testing.assert_array_equal(hf.load_np_param(f"{base}.1.up_proj.weight"), gate_up[1, inter:])
    np.testing.assert_array_equal(hf.load_np_param(f"{base}.1.down_proj.weight"), down[1])
    assert not hf.param_exists(f"{base}.1.gate_proj.bias")


def test_records_reject_expert_biases_without_a_relocatable_bias_section():
    # A template whose bias is compiled into the ELF (no bias section) would give every expert the
    # template expert's bias; the records refuse to be built for it.
    specs = [SectionSpec("reloc.filter.w", 4096, 0, "model.layers.0.mlp.experts.0.down_proj.weight",
                         "down_proj", "weight")]
    weights = {"down_proj": np.zeros((32, 32), np.float32), "down_proj.bias": np.zeros(32, np.float32)}
    with pytest.raises(ValueError, match="no relocatable bias section"):
        build_record(weights, {}, specs, FileGenPrecision.A_BF16_W_INT8)
