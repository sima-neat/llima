import json

import pytest
import torch

from sima_lmm.hf.zonos import ZonosCheckpoint
from sima_lmm.model.vision_language_model import VisionLanguageModel
from sima_lmm.preproc.zonos import ZonosFrontend
from tests.compilation.cases import ZONOS_HF_MODEL

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_source]


def test_bundled_zonos_source_and_prompt(model_inputs_path, tmp_path):
    root = model_inputs_path / ZONOS_HF_MODEL
    source = ZonosCheckpoint(root)
    assert [i for i, layer in enumerate(source.layers) if layer.mixer == "gqa"] == [
        3,
        7,
    ]
    assert [layer.ffn for layer in source.layers] == ["dense"] + ["moe"] * 10
    ff = "layers.1.feed_forward."
    bank = source.tensor("lm." + ff + "experts.gate_up_proj")
    for expert in (0, 63):
        gate, up = bank[expert].chunk(2, dim=0)
        for proj, expected in [("gate_proj", gate), ("up_proj", up)]:
            assert torch.equal(
                source.tensor(f"{ff}experts.{expert}.{proj}.weight"), expected
            )
    assert source.tensor("lm." + ff + "router.balancing_biases").dtype == torch.float32
    assert torch.equal(
        source.tensor("audio_head.9.weight"),
        source.tensor("lm.multi_output.weight")[-4098:],
    )

    prompt = ZonosFrontend(source).prepare(
        "Good morning. Shall I open the blinds?", "Liesel", language="en_us"
    )
    expected_ids = [
        2,
        44,
        2768,
        3444,
        19,
        5860,
        299,
        293,
        2283,
        279,
        1199,
        553,
        88,
        36,
        3,
    ]
    assert prompt.rows[4:-3, -1].tolist() == expected_ids
    assert prompt.condition_ids == [10, 10, 30]
    assert prompt.valid_rows().tolist() == [[True] * 22 + [False] * 106]
    assert torch.equal(
        prompt.embeddings[1],
        source.tensor("lm.condition_embeddings.0.weight")[10].float(),
    )

    (tmp_path / "model.safetensors").symlink_to(root / "model.safetensors")
    for key, value, description in [
        ("gdn_period", 3, "schedule"),
        ("moe_hidden", 1535, "expected"),
    ]:
        config = json.loads((root / "config.json").read_text())
        config["lm"][key] = value
        (tmp_path / "config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match=description):
            ZonosCheckpoint(tmp_path)


def test_zonos_devkit_assets_from_hf_cache(model_inputs_path, tmp_path):
    flat = model_inputs_path / ZONOS_HF_MODEL
    cache = tmp_path / "cache"
    snapshot = cache / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    for name in (
        "config.json", "model.safetensors", "tokenizer.json", "voices.json", "voices.safetensors",
    ):
        (snapshot / name).symlink_to(flat / name)
    (snapshot / "NOTICE").write_text("Checkpoint notice")

    model = VisionLanguageModel.from_hf_cache(
        "zonos", cache, tmp_path / "compiled", 512, override_language_group_size=128
    )
    model.gen_devkit_files(precision={})
    assets = model.sima_devkit_path
    assert (assets / "NOTICE").read_text() == "Checkpoint notice"
    mode = (assets / "config.json").stat().st_mode
    weights = assets / "zonos_host.safetensors"
    assert weights.stat().st_mode == mode

    weights.chmod(0o600)
    mtime = weights.stat().st_mtime_ns
    model.gen_devkit_files(precision={}, resume=True)
    assert weights.stat().st_mode == mode
    assert weights.stat().st_mtime_ns == mtime
