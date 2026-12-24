"""VlmConfig.fused_graph_forms: the attention pre graph of a tiny random-weight Qwen3.5-style model
computes the same outputs with and without the fused forms (row-permuted q|gate projection, a
power-of-two score scale folded into the q norm's weight): bit for bit in FP32."""

import numpy as np
import pytest

from sima_lmm.model.model_graph import ModelGraph

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tests.compilation.helpers import tiny_qwen35 as tiny  # noqa: E402

TOKENS = 32
# A head size whose score scale (1/4) is a power of two, so it folds into the q norm.
HEAD_DIM = 16


def _graphs(monkeypatch, build) -> list[ModelGraph]:
    graphs = []
    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, "save", lambda self, outputs=None, **_: (self.finish(outputs), graphs.append(self)))
        build()
    return graphs


def _pre_outputs(monkeypatch, fused: bool) -> tuple[list[np.ndarray], list[str]]:
    """The pre graph's outputs and the calls of interest (q norm scale)."""
    from sima_lmm.model.language_pre_model import LanguagePreModel
    from sima_lmm.utils import calc_freq_real_imag

    config = tiny.text_config(head_dim=HEAD_DIM)
    layer = tiny.randomized(modeling.Qwen3_5DecoderLayer(config, layer_idx=3), seed=5)
    params = tiny.numpy_params(layer, "model.language_model.layers.3.")
    cfg = tiny.backbone_config(TOKENS, head_dim=HEAD_DIM)
    cfg.fused_graph_forms = fused
    model = LanguagePreModel(cfg, "tiny_pre", hf_model=tiny.local_model(params), num_tokens=TOKENS, layer_idx=3)
    calls = []
    rms_norm = ModelGraph.rms_norm

    def spy_norm(self, name, data, **kwargs):
        if kwargs.get("scale") is not None:
            calls.append(f"scale {kwargs['scale']}")
        return rms_norm(self, name, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ModelGraph, "rms_norm", spy_norm)
        graph = _graphs(monkeypatch, lambda: model.generate_graph({}, quantizable=True))[0]
    rope = cfg.lm_cfg.rope_cfg
    real, imag = calc_freq_real_imag(TOKENS, "default", rope.rope_theta,
                                     rope.get_rope_dimension_count("full_attention"), HEAD_DIM, {}, 0)
    x = np.random.default_rng(0).standard_normal((1, 1, TOKENS, tiny.WIDTH)).astype(np.float32)
    return graph.run(input=x, freq_real=real[:, :, :TOKENS], freq_imag=imag[:, :, :TOKENS]), calls


def test_attention_pre_graph_is_bit_identical_with_fused_forms(monkeypatch):
    base, base_calls = _pre_outputs(monkeypatch, False)
    fused, fused_calls = _pre_outputs(monkeypatch, True)
    assert base_calls == [] and fused_calls == ["scale 0.25"]
    assert len(base) == len(fused) == 4  # q, k, v, output gate
    for want, got in zip(base, fused):
        np.testing.assert_array_equal(got, want)
