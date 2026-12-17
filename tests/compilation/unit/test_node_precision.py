"""Per-node precision: a layer configuration names weight convolutions by role (the last part of
the projection's source name); the float pass records the nodes the roles name, and quantization
passes them to the front end's per-node configuration."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

import afe.ir.serializer
from afe.ir.execute import create_node_executor
from sima_lmm.config.layer_id import LayerID
from sima_lmm.host.configuration_helper import _decode_layer_configuration, default_configuration
from sima_lmm.model.base import BaseModel, FileGenMode, FileGenPrecision, layer_configuration
from sima_lmm.model.model_graph import ModelGraph
from tests.compilation.helpers.tiny_pi05 import build_model, write_package

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

BF16, INT8 = FileGenPrecision.BF16, FileGenPrecision.A_BF16_W_INT8
ROWS, WIDTH, HIDDEN = 4, 32, 64


@dataclass
class _Block(BaseModel):
    """x -> blk.out_proj -> blk.mlp.down_proj, random weights."""

    def __post_init__(self):
        rng = np.random.default_rng(0)
        self.params = {
            "blk.out_proj.weight": rng.standard_normal((HIDDEN, WIDTH)).astype(np.float32),
            "blk.mlp.down_proj.weight": rng.standard_normal((WIDTH, HIDDEN)).astype(np.float32),
        }

    def get_hf_param(self, name):
        return self.params[name]

    def check_hf_param(self, name):
        return name in self.params

    def generate_graph(self, layer_cfg, quantizable):
        graph = ModelGraph(self, {"x": (1, 1, ROWS, WIDTH)}, quantizable)
        hidden = graph.linear("blk.out_proj", graph.inputs["x"])
        graph.save([graph.linear("blk.mlp.down_proj", hidden)])


def _block(tmp_path):
    return _Block(SimpleNamespace(), "block", sima_path=tmp_path)


def _quantized_kinds(model):
    net = afe.ir.serializer.load_awesomenet(model.model_name, str(model.sima_model_sdk_path))
    return sorted((type(node.ir.quant_attrs).__name__ if node.ir.quant_attrs is not None else "float")
                  for node in net.iter_nodes_recursive() if node.name.startswith("conv"))


def test_a_role_in_bf16_keeps_its_convolution_float_and_the_others_int8(tmp_path):
    model = _block(tmp_path)
    cfg = {"precision": INT8, "node_precision": {"down_proj": BF16}}
    model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg=cfg)
    record = json.loads(model.sdk_node_precision_file_name.read_text())
    assert record["roles"] == {"down_proj": "BF16"} and list(record["nodes"].values()) == ["BF16"]
    model.gen_files(FileGenMode.FP_TO_QUANT, layer_cfg=cfg)
    assert _quantized_kinds(model) == ["ConvQuantAttrs", "float"]


def test_without_node_precision_nothing_is_recorded_and_every_convolution_is_int8(tmp_path):
    model = _block(tmp_path)
    model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg={"precision": INT8})
    assert not model.sdk_node_precision_file_name.exists()
    model.gen_files(FileGenMode.FP_TO_QUANT, layer_cfg={"precision": INT8})
    assert _quantized_kinds(model) == ["ConvQuantAttrs", "ConvQuantAttrs"]


def test_the_float_graph_is_unchanged_by_node_precision(tmp_path):
    x = np.random.default_rng(1).standard_normal((1, 1, ROWS, WIDTH)).astype(np.float32)
    outputs = []
    for name, nodes in (("plain", {}), ("split", {"out_proj": BF16, "down_proj": BF16})):
        model = _Block(SimpleNamespace(), "block", sima_path=tmp_path / name)
        model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg={"precision": INT8, "node_precision": nodes})
        net = afe.ir.serializer.load_awesomenet("block.fp32", str(model.sima_model_sdk_path))
        out = net.run({net.input_node_names[0]: x}, node_callable=create_node_executor(False))
        outputs.append(np.asarray(out[0] if isinstance(out, (list, tuple)) else out))
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_an_unknown_role_is_refused_naming_the_graph_and_its_roles(tmp_path):
    model = _block(tmp_path)
    with pytest.raises(ValueError, match=r"block: node_precision names unknown role\(s\) o_proj; "
                                         r"this graph's weight-convolution roles are down_proj, out_proj"):
        model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg={"precision": INT8, "node_precision": {"o_proj": BF16}})


def test_an_unsupported_node_precision_is_refused(tmp_path):
    model = _block(tmp_path)
    with pytest.raises(ValueError, match=r"out_proj=A_BF16_W_INT4 is not supported; a node can take BF16"):
        model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg={
            "precision": INT8, "node_precision": {"out_proj": FileGenPrecision.A_BF16_W_INT4}})


def test_quantization_refuses_other_node_precisions_than_the_float_graph_was_written_for(tmp_path):
    model = _block(tmp_path)
    model.gen_files(FileGenMode.SOURCE_TO_FP, layer_cfg={"precision": INT8})
    with pytest.raises(ValueError, match=r"written for node_precision none, the quantization asks for "
                                         r"\{'out_proj': 'BF16'\}; regenerate the floating-point graph"):
        model.gen_files(FileGenMode.FP_TO_QUANT, layer_cfg={"precision": INT8, "node_precision": {"out_proj": BF16}})


def test_the_layer_configuration_hook_returns_node_precision_by_role():
    decoded = _decode_layer_configuration({"precision": "A_BF16_W_INT8", "node_precision": {"down_proj": "BF16"}})
    assert decoded["node_precision"] == {"down_proj": BF16}
    assert "node_precision" not in _decode_layer_configuration({"precision": "A_BF16_W_INT8"})
    layer = LayerID("linear", 0)
    gen = {"precision": {layer: INT8}, "node_precision": {layer: {"down_proj": BF16}}}
    assert layer_configuration(gen, layer, INT8) == {"precision": INT8, "node_precision": {"down_proj": BF16}}
    assert layer_configuration({"precision": {layer: INT8}}, layer, INT8) == {"precision": INT8}


def test_resume_refuses_other_node_precisions(tmp_path, monkeypatch):
    # Compiled graph names do not carry per-node precisions: provenance does.
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    write_package(model, monkeypatch)
    provenance = model.sima_devkit_path / "provenance.json"
    assert "node_precision" not in json.loads(provenance.read_text())["options"]  # unchanged without
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    selected = default_configuration(model)["precision"]
    layer = next(iter(selected))
    with pytest.raises(ValueError, match=r"the per-node precisions \(configuration file\) was absent, is now"):
        model.gen_files(FileGenMode.DEVKIT, gen_config={"precision": selected,
                                                         "node_precision": {layer: {"down_proj": BF16}}}, resume=True)
    model.gen_devkit_files(selected, node_precision={layer: {"down_proj": BF16}})
    assert json.loads(provenance.read_text())["options"]["node_precision"] == {
        f"{layer.part}_{layer.part_idx}": {"down_proj": "BF16"}}
