"""Coverage of the ZONOS native compile/deploy boundary without checkpoint weights."""

import io
import json
import tarfile
from types import SimpleNamespace

import pytest

from sima_lmm.config.vlm_config import PipelineConfig, VlmArchType
from sima_lmm.config.zonos import zonos_layer_ids, zonos_part_name
from sima_lmm.host.configuration_helper import default_configuration
from sima_lmm.model.base import FileGenPrecision


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_zonos_package_ids_and_precision():
    pipeline = PipelineConfig(max_num_tokens=512)
    pipeline.set_group_size(128)
    pipeline.set_future_token_mask_size(128)
    cfg = SimpleNamespace(
        model_type=VlmArchType.TTS_ZONOS3,
        pipeline_cfg=pipeline,
        lm_cfg=SimpleNamespace(
            layer_types=[
                "full_attention" if i in (3, 7) else "linear_attention"
                for i in range(11)
            ],
            moe_cfg=SimpleNamespace(num_experts=64),
            num_hidden_layers=11,
        ),
    )
    units = zonos_layer_ids(cfg)
    cfg.get_layer_ids = lambda: units
    precision = default_configuration(SimpleNamespace(cfg=cfg))["precision"]
    stems = {zonos_part_name(unit) for unit in units}
    assert len(stems) == len(units) == 1294
    assert {stem for stem in stems if "_zac_" in stem} == {"n4_zac_fused_layer0"}
    assert {stem for stem in stems if stem.startswith("n128_cache_")} == {
        f"n128_cache_token{i}" for i in (0, 128, 256, 384)
    }
    assert {stem for stem in stems if stem.startswith("n1_cache_")} == {
        f"n1_cache_token{i}" for i in (127, 255, 383, 511)
    }
    assert "n1_post_layer10_expert63" in stems
    assert "n128_post_layer10_expert63" not in stems
    assert "n128_linear_fused_layer0" in stems
    assert sum(v == FileGenPrecision.A_BF16_W_INT8 for v in precision.values()) == 1216
    assert all(precision[l] == FileGenPrecision.BF16 for l in units if l.expert_idx < 0)


def test_zonos_deploy_selects_complete_legacy_or_fused_codec(tmp_path, monkeypatch):
    from sima_lmm.config.layer_id import LayerID
    from sima_lmm.config.zonos import split_zac_layers
    from sima_lmm.host.zonos_package import VlmConfig, write_zonos_parts

    (tmp_path / "mpk").mkdir()
    devkit = tmp_path / "devkit"
    devkit.mkdir()
    (devkit / "vlm_config.json").write_text("{}")
    cfg = SimpleNamespace(model_name="tiny", get_layer_ids=lambda: [LayerID("single_norm", 0), LayerID("zac_fused_n4", 0)])
    monkeypatch.setattr(VlmConfig, "load", lambda *_: cfg)

    def add_archive(part, *, sdk_ports=False):
        model = f"tiny_language_{part}"
        elf = model + "_stage1_mla.elf"
        output = {"name": "result", "shape": [1, 1, 1, 8], "size": 16}
        mla = dict(processor="MLA", sequence=0, resources={"executable": elf},
                   input_nodes=[], output_nodes=[output])
        meta = dict(name=model, plugins=[mla], input_nodes=[], output_nodes=[output])
        if sdk_ports:
            from afe.ir.tensor_type import ScalarType

            shape = output.pop("shape")
            del meta["output_nodes"]
            data = {"name": "book", "size": 16}
            mla["input_nodes"] = meta["input_nodes"] = [data]
            spec = {"scalar": {"value": ScalarType.bfloat16.value}, "shape": {"vals": shape}}
            graph = {"name": model, "layers": [
                {"name": "book", "config": {"type": spec}},
                {"name": "result", "config": {"_output_types": [spec]}},
            ], "output_layers": [["result", 0, 0]]}
            (tmp_path / "sdk").mkdir()
            (tmp_path / "sdk" / (model + ".sima.json")).write_text(
                json.dumps({"modelTopology": {"model_config": {"config": graph}}})
            )
        with tarfile.open(tmp_path / "mpk" / (model + "_mpk.tar.gz"), "w:gz") as tar:
            for name, data in ((model + "_mpk.json", json.dumps(meta).encode()), (elf, b"ELF")):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))

    backbone = "n1_norm_layer0"
    add_archive(backbone)
    with pytest.raises(ValueError, match="Missing.*n4_zac_fused_layer0"):
        write_zonos_parts(tmp_path)

    legacy = [zonos_part_name(unit) for n in (1, 2, 4) for unit in split_zac_layers(n)]
    for part in legacy[:-1]:
        add_archive(part)
    with pytest.raises(ValueError, match="Missing.*n4_zac_head_layer0"):
        write_zonos_parts(tmp_path)
    add_archive(legacy[-1])
    assert set(json.loads(write_zonos_parts(tmp_path).read_text())) == {*legacy, backbone}

    add_archive("n4_zac_fused_layer0", sdk_ports=True)
    parts = json.loads(write_zonos_parts(tmp_path, extract_elfs=True).read_text())
    assert set(parts) == {backbone, "n4_zac_fused_layer0"}
    assert {f.name for f in (tmp_path / "elf_files").iterdir()} == {spec["elf"] for spec in parts.values()}
    assert parts["n4_zac_fused_layer0"]["inputs"] == [{"name": "book", "shape": [1, 1, 1, 8]}]
    assert parts["n4_zac_fused_layer0"]["outputs"] == [[1, 1, 1, 8]]
    for part in legacy:
        (tmp_path / "mpk" / f"tiny_language_{part}_mpk.tar.gz").unlink()
    assert json.loads(write_zonos_parts(tmp_path).read_text()) == parts
    (tmp_path / "mpk" / f"tiny_language_{backbone}_mpk.tar.gz").unlink()
    with pytest.raises(ValueError, match=f"Missing.*{backbone}"):
        write_zonos_parts(tmp_path)


@pytest.mark.parametrize("rsh", [None, "ssh -S socket"])
def test_zonos_transfer_lists_runtime_assets_and_selected_elfs(tmp_path, monkeypatch, rsh):
    from sima_lmm.host import deploy_lmm, zonos_package

    devkit = tmp_path / "devkit"
    devkit.mkdir()
    (devkit / "zonos_runtime.json").write_text("{}")
    manifest = devkit / "zonos_parts.json"
    manifest.write_text(json.dumps({"n4_zac_fused_layer0": {"elf": "fused.elf"}}))
    (tmp_path / "npy_files").mkdir()
    monkeypatch.setattr(zonos_package, "write_zonos_parts", lambda *_args, **_kwargs: manifest)
    destination = "devkit:/models" if rsh else tmp_path / "models"

    def transfer(cmd, *, input, check):
        assert check and cmd[-2:] == [tmp_path, destination]
        assert cmd.count("-e") == int(rsh is not None)
        if rsh:
            assert cmd[cmd.index("-e") + 1] == rsh
        assert "--files-from=-" in cmd and "--from0" in cmd
        assert set(input.split(b"\0")) == {b"devkit/", b"elf_files/fused.elf", b"npy_files/"}

    monkeypatch.setattr(deploy_lmm.subprocess, "run", transfer)
    deploy_lmm._deploy_sima_files(tmp_path, destination, rsh)


def test_zonos_router_stays_bf16_in_every_compile_stage():
    from sima_lmm.model.zonos_native import validate_precision

    validate_precision(-1, FileGenPrecision.BF16, "router")
    validate_precision(0, FileGenPrecision.A_BF16_W_INT8, "expert")
    with pytest.raises(ValueError, match="router"):
        validate_precision(-1, FileGenPrecision.A_BF16_W_INT8, "router")


@pytest.mark.parametrize("rows", [1, 128])
def test_zonos_attention_uses_language_parts_with_resident_kv(tmp_path, rows):
    from sima_lmm.config.vlm_config import LlmArchType
    from sima_lmm.model.language_model import LanguageModel
    from sima_lmm.model.language_post_model import LanguagePostModel
    from sima_lmm.model.language_pre_model import LanguagePreModel
    from sima_lmm.model.zonos_native import ZonosNativePart

    language = SimpleNamespace(
        cfg=SimpleNamespace(
            lm_cfg=SimpleNamespace(
                arch=LlmArchType.ZONOS,
                num_hidden_layers=11,
                final_logit_softcapping=None,
                layer_types=["full_attention"] * 11,
                attn_cfg=SimpleNamespace(
                    num_key_value_heads=4, get_head_dim=lambda _: 32
                ),
            ),
            pipeline_cfg=SimpleNamespace(max_num_tokens=512, quantize_kv_cache=False),
        ),
        model_name="zonos_language",
        sima_path=tmp_path,
        hf_model=None,
        dflash_target_hf_model=None,
    )
    pre = LanguageModel._get_part_model(language, "pre", rows, layer_idx=3)
    post = LanguageModel._get_part_model(language, "post", rows, layer_idx=3)
    expert = LanguageModel._get_part_model(
        language, "post", rows, layer_idx=3, expert_idx=1
    )
    assert isinstance(pre, LanguagePreModel)
    assert isinstance(post, LanguagePostModel)
    assert isinstance(expert, ZonosNativePart)
    layouts = pre.get_mla_output_tessellate_params()
    assert set(layouts) == {1, 2}
    assert all(layout.dram_shape == (1, 4, 512, 32) for layout in layouts.values())
    assert len({pre.model_name, post.model_name, expert.model_name}) == 3


@pytest.mark.parametrize("rows", [1, 128])
def test_resident_combine_weights_only_selected_rows(monkeypatch, rows):
    import numpy as np
    from ml_dtypes import bfloat16
    from sima_lmm.model.model_graph import ModelGraph
    from sima_lmm.model.zonos_native import ZonosNativePart

    width, experts = 16, 4
    source = SimpleNamespace(
        layers=[None, None],
        config={"lm": {"moe_routed_dim": width, "n_experts": experts}},
    )
    params = {
        "lm.layers.1.feed_forward.latent_up.weight": np.eye(width, dtype=np.float32)
    }
    part = SimpleNamespace(
        kind="moe_weightedsum",
        model_name="combine",
        expert_idx=-1,
        layer_idx=1,
        rows=rows,
        source=source,
        get_hf_param=params.__getitem__,
        check_hf_param=params.__contains__,
    )
    graphs = []
    monkeypatch.setattr(ModelGraph, "save", lambda graph: graphs.append(graph))
    ZonosNativePart.generate_graph(part, {"precision": FileGenPrecision.BF16}, False)
    slots = 2 if rows == 1 else experts
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(slots, rows, width)).astype(bfloat16)
    inputs = {f"expert_{i}": raw[i].reshape(1, 1, rows, width) for i in range(slots)}
    weights = np.zeros((1, rows, 2, 3 * slots), dtype=bfloat16)
    expected = np.zeros((rows, width), dtype=bfloat16)
    valid = 1 if rows == 1 else 93
    for row in range(valid):
        ids = rng.choice(slots, 2, replace=False)
        score = np.float32(rng.uniform(0.1, 0.9))
        products = []
        for rank, (expert, weight) in enumerate(
            zip(ids, (score, np.float32(1) - score))
        ):
            products.append(
                (raw[expert, row].astype(np.float32) * weight).astype(bfloat16)
            )
            for limb in range(3):
                bits = weight.view(np.uint32) & np.uint32(0xFFFF0000)
                value = bits.view(np.float32)
                weights[0, row, rank, limb * slots + expert] = value
                weight -= value
        expected[row] = products[0] + products[1]
    (graph,) = graphs
    (output,) = graph.run(**inputs, weights=weights)
    np.testing.assert_array_equal(output.reshape(rows, width), expected)
