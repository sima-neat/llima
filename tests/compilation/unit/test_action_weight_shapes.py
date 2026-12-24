"""The family's weight-shape check runs when an action model is read, with the checkpoint's
tensor shapes taken from the safetensors headers."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from sima_lmm.model.action import pi05
from sima_lmm.model.action.checkpoint import checkpoint_view, tensor_shapes
from tests.compilation.helpers.tiny_pi05 import HEAD_DIM, KV_HEADS, WIDTH, build_model

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_the_family_check_receives_the_checkpoint_shapes(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(pi05.Pi05, "check_weight_shapes", lambda self, shapes: seen.update(shapes), raising=False)
    build_model(tmp_path, monkeypatch)
    assert seen["action_expert.layers.0.self_attn.k_proj.weight"] == (KV_HEADS * HEAD_DIM, WIDTH)

    def refuse(self, shapes):
        raise ValueError("pi0.5: wrong expert projections")

    monkeypatch.setattr(pi05.Pi05, "check_weight_shapes", refuse, raising=False)
    with pytest.raises(ValueError, match="wrong expert projections"):
        build_model(tmp_path / "again", monkeypatch)


def test_tensor_shapes_list_compressed_linears_with_their_original_shape(tmp_path):
    packed = np.zeros((4, 2), np.int32)  # four rows of sixteen INT4 codes
    save_file({"policy.q.weight": np.zeros((3, 5), np.float32), "policy.k.weight_packed": packed,
               "policy.k.weight_scale": np.ones((4, 1), np.float32),
               "policy.k.weight_shape": np.array([4, 16], np.int64)}, str(tmp_path / "model.safetensors"))
    view = checkpoint_view(tmp_path, {}, [("policy.", "model.")], tmp_path / "staging")
    shapes = tensor_shapes(view)
    assert shapes["model.q.weight"] == (3, 5) and shapes["model.k.weight"] == (4, 16)
    assert shapes["model.k.weight_packed"] == (4, 2)
