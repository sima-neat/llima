"""Prefix embedding scales folded at compile time: the vision projector's last linear and the
token embedding table."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.language_model import LanguageModel
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.vision_model import StandardVisionLayerModel, VisionModel
from tests.compilation.unit.test_action_model import _vla

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def _projected(scale: float) -> np.ndarray:
    channels, hidden, factor, grid = 16, 24, 2, 4
    config = SimpleNamespace(model_type="vlm-smolvlm", vm_cfg=SimpleNamespace(num_patches=grid),
                             mm_cfg=SimpleNamespace(downsample_factor=factor))
    model = StandardVisionLayerModel(config, "connector", layer_idx=0, include_embeddings=False,
                                     include_mm_proj=True, output_scale=scale)
    rng = np.random.default_rng(0)
    params = {"connector.proj.weight": rng.normal(0, 0.05, (hidden, channels * factor**2)).astype(np.float32)}
    model.get_hf_param, model.check_hf_param = params.__getitem__, params.__contains__
    value = rng.normal(0, 0.5, (1, 1, grid * grid, channels)).astype(np.float32)
    graph = ModelGraph(model, {"hidden": value.shape}, True)
    graph.finish([model._build_mm_projector(graph, "connector", graph.inputs["hidden"])])
    return graph.run(hidden=value)[0]


def test_projector_output_scale_is_folded_into_its_last_linear():
    np.testing.assert_allclose(_projected(30.0), 30.0 * _projected(1.0), rtol=1e-5, atol=1e-6)


def test_projector_output_scale_is_passed_to_the_last_vision_layer():
    vla = _vla()
    vision = VisionModel(vla.backbone, "vision", output_scale=2.5)
    last = vision._get_part_model(vla.backbone.num_vision_layers - 1)
    assert last.include_mm_proj and last.output_scale == 2.5
    assert VisionModel(vla.backbone, "vision")._get_part_model(0).output_scale == 1.0


def test_embedding_scale_multiplies_the_written_token_table():
    vla = _vla()
    table = np.random.default_rng(1).normal(0, 0.1, (300, 96)).astype(np.float32)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params={"language_model.model.embed_tokens.weight": table})
    hf.weight_map = {"language_model.model.embed_tokens.weight": "params"}
    plain = LanguageModel(vla.backbone, "language", hf_model=hf).get_embeddings_tensor()[0]
    scaled = LanguageModel(vla.backbone, "language", hf_model=hf, embedding_scale=4.0).get_embeddings_tensor()[0]
    # Gemma's own sqrt(hidden) applies in both; the extra factor 4 is exact in BF16.
    np.testing.assert_array_equal(scaled, 4.0 * plain)
