"""Floating-point graph runs on the host (EvalMode.FP32), and networks kept loaded."""

import numpy as np
import pytest

import afe.ir.serializer
from sima_lmm.model.base import BaseModel, EvalMode, FileGenMode
from sima_lmm.model.model_graph import ModelGraph

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


class _Scale(BaseModel):
    """A one-input graph, y = 2 x, generated and run through the FP32 Model SDK files."""

    def generate_graph(self, layer_cfg, quantizable):
        graph = ModelGraph(self, {"x": (1, 1, 2, 16)}, quantizable)
        graph.save([graph.mul(graph.inputs["x"], graph.constant([2.0]))])


def test_fp32_eval_mode_runs_the_floating_point_graph(tmp_path):
    model = _Scale(cfg=None, model_name="scale", sima_path=tmp_path)
    with pytest.raises(FileNotFoundError, match="SOURCE_TO_FP"):
        model.run_model(EvalMode.FP32, [np.ones((1, 1, 2, 16), np.float32)])
    model.gen_files(FileGenMode.SOURCE_TO_FP)
    x = np.random.default_rng(2).normal(size=(1, 1, 2, 16)).astype(np.float32)
    np.testing.assert_allclose(model.run_model(EvalMode.FP32, [x])[0], 2 * x, rtol=1e-6)


def test_networks_given_load_each_file_once(tmp_path, monkeypatch):
    model = _Scale(cfg=None, model_name="scale", sima_path=tmp_path)
    model.gen_files(FileGenMode.SOURCE_TO_FP)
    loads = []
    load = afe.ir.serializer.load_awesomenet
    monkeypatch.setattr(afe.ir.serializer, "load_awesomenet", lambda *args: loads.append(args) or load(*args))
    x = np.ones((1, 1, 2, 16), np.float32)
    model.run_model(EvalMode.FP32, [x])
    model.run_model(EvalMode.FP32, [x])
    assert len(loads) == 2  # without a cache every call loads
    networks = {}
    for _ in range(2):
        model.run_model(EvalMode.FP32, [x], networks)
        model.run_model(EvalMode.FP32, [x], networks)
    assert len(loads) == 3 and len(networks) == 1
