"""Rules shared by LeRobot-based action families (sima_lmm.model.action.lerobot)."""

import json

import numpy as np
import pytest

from sima_lmm.model.action import host_engine, lerobot
from sima_lmm.model.action.image import PADDING_LEFT_TOP

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

POLICY = {
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.images.top": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.wrist": {"type": "VISUAL", "shape": [3, 240, 320]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [7]}},
}


def test_cameras_are_the_real_visual_features_in_order():
    assert lerobot.camera_keys(POLICY) == ["observation.images.top", "observation.images.wrist"]


def test_feature_sizes():
    assert lerobot.feature_size(POLICY, "observation.state") == 6
    assert lerobot.feature_size(POLICY, "action") == 7
    with pytest.raises(ValueError, match="has no feature"):
        lerobot.feature_size(POLICY, "observation.environment_state")
    with pytest.raises(ValueError, match="one-dimensional"):
        lerobot.feature_size(POLICY, "observation.images.top")


def test_euler_integrator_runs_from_noise_at_one():
    assert lerobot.euler_integrator(5).to_json() == {"method": "euler", "num_steps": 5, "t_start": 1.0, "dt": -0.2}


def test_camera_entry():
    entry = lerobot.camera_entry(POLICY, "observation.images.wrist", 1, 512, 512, PADDING_LEFT_TOP)
    assert (entry["order"], entry["height"], entry["source_height"], entry["source_width"], entry["padding"]) \
        == (1, 512, 240, 320, "left_top")
    assert entry["mean"] == entry["std"] == [0.5] * 3 and entry["missing_camera_value"] == -1.0


def test_instruction_length_must_be_the_trained_one(tmp_path):
    steps = [{"registry_name": "tokenizer_processor", "config": {"max_length": 48}}]
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    assert lerobot.instruction_max_tokens(tmp_path, 48) == 48
    with pytest.raises(ValueError, match="pads to 48 tokens but the model was trained for 64"):
        lerobot.instruction_max_tokens(tmp_path, 64)


def test_policy_files_need_both_pipelines(tmp_path):
    checkpoint, out = tmp_path / "checkpoint", tmp_path / "out"
    checkpoint.mkdir()
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="policy_preprocessor.json"):
        lerobot.copy_policy_files(checkpoint, out)
    for name in ("policy_preprocessor.json", "policy_postprocessor.json", "LICENSE"):
        (checkpoint / name).write_text("{}")
    lerobot.copy_policy_files(checkpoint, out)
    assert sorted(p.name for p in out.iterdir()) == ["LICENSE", "policy_postprocessor.json", "policy_preprocessor.json"]


def test_siglip_processor_config_size():
    assert lerobot.siglip_processor_config(224, 256)["size"] == {"height": 224, "width": 256}


def test_quantile10_statistics_reach_the_host_engine(tmp_path):
    from safetensors.numpy import save_file

    step = {"registry_name": "normalizer_processor", "state_file": "normalizer.safetensors",
            "config": {"norm_map": {"STATE": "QUANTILE10"}}}
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"steps": [step]}))
    stats = {f"observation.state.{name}": np.full(2, value, np.float32)
             for name, value in (("q01", -9), ("q10", -1), ("q90", 3), ("q99", 9))}
    save_file(stats, str(tmp_path / "normalizer.safetensors"))
    spec = lerobot.normalization(tmp_path, "observation.state", "STATE",
                                 processor="policy_preprocessor", registry_name="normalizer_processor")
    assert spec["mode"] == "quantiles" and "q01" not in spec
    assert (spec["q10"], spec["q90"]) == ([-1.0, -1.0], [3.0, 3.0])
    assert host_engine.range_bounds(spec) == ("q10", "q90")
    np.testing.assert_array_equal(host_engine.normalize(np.array([-1.0, 3.0]), spec), [-1.0, 1.0])
