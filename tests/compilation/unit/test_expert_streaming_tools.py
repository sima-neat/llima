"""Host tools of streamed-MoE packages: shared record layout, predictor gate files and fit,
hot list, text-only checkpoint view."""

import json

import numpy as np
import pytest
from sima_lmm.host.expert_streaming.gates import (
    fit_gates,
    layer_pairs,
    load_gates,
    load_route_dump,
    save_gates,
)
from sima_lmm.host.expert_streaming.hotlist import (
    HOT_LIST_FILE,
    install_hot_list,
    merge_usage,
    write_hot_list,
)
from sima_lmm.host.expert_streaming.text_only import make_text_only_view
from sima_lmm.host.expert_templates.records import (
    SECTION_ALIGNMENT,
    SectionSpec,
    TemplateLayout,
    find_template_precision,
    find_template_widths,
    layer_file_name,
    layout_from_map,
    record_size,
    shared_layout,
    write_layer_records,
)

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

BASE = "model.layers.0.mlp.experts.0"


def _specs(prefix: str, sizes: dict[str, int]) -> list[SectionSpec]:
    specs, offset = [], 0
    for i, (key, size) in enumerate(sizes.items()):
        projection = key.removeprefix("scale.").removeprefix(f"{BASE}.").removesuffix(".weight")
        kind = "scale" if key.startswith("scale.") else "weight"
        specs.append(SectionSpec(f"{prefix}{i}", size, offset, key, projection, kind))
        offset += -(-size // SECTION_ALIGNMENT) * SECTION_ALIGNMENT
    return specs


def test_shared_layout_maps_weights_and_appends_scales():
    weights = {f"{BASE}.down_proj.weight": 3 * SECTION_ALIGNMENT, f"{BASE}.gate_up_proj.weight": 5000}
    n1 = _specs("a", {**weights, f"scale.{BASE}.down_proj.weight": 100, f"scale.{BASE}.gate_up_proj.weight": 200})
    n128 = _specs("b", {f"scale.{BASE}.down_proj.weight": 300, **weights, f"scale.{BASE}.gate_up_proj.weight": 400})
    size, offsets = shared_layout({1: TemplateLayout(1, {}, n1), 128: TemplateLayout(128, {}, n128)})
    n1_size = n1[-1].offset + SECTION_ALIGNMENT
    assert offsets[1] == [s.offset for s in n1]
    # n128: its scales follow the n1 record; its weights are the n1 weight sections.
    assert offsets[128] == [n1_size, n1[0].offset, n1[1].offset, n1_size + SECTION_ALIGNMENT]
    assert size == n1_size + 2 * SECTION_ALIGNMENT
    assert size % SECTION_ALIGNMENT == 0


def test_shared_layout_rejects_different_weight_layouts():
    n1 = _specs("a", {f"{BASE}.down_proj.weight": 4096})
    n128 = _specs("b", {f"{BASE}.down_proj.weight": 8192})
    with pytest.raises(ValueError, match="one weight layout"):
        shared_layout({1: TemplateLayout(1, {}, n1), 128: TemplateLayout(128, {}, n128)})


def _write_dump(path, rows):
    path.write_text("".join(
        f"{tok} {layer} routed {' '.join(f'{e}:m' for e in routed)} near far\n"
        for tok, layer, routed, _ in rows
    ))
    x = np.stack([r[3] for r in rows]).astype(np.float32)
    ((x.view(np.uint32) + 0x8000) >> 16).astype(np.uint16).tofile(f"{path}.hidden")


def test_gate_files_and_fit(tmp_path):
    rng = np.random.default_rng(3)
    layers, experts, hidden = 3, 8, 16
    gates = rng.standard_normal((layers, experts, hidden)).astype(np.float32)
    save_gates(gates, tmp_path / "gates.bin")
    loaded = load_gates(tmp_path / "gates.bin", layers, experts)
    np.testing.assert_allclose(loaded, gates, rtol=1e-2, atol=1e-2)
    with pytest.raises(ValueError):
        load_gates(tmp_path / "gates.bin", layers, experts + 1)

    # Each layer's input is a fixed rotation of the previous one: the fit learns it.
    rotation = np.linalg.qr(rng.standard_normal((hidden, hidden)))[0]
    dumps = []
    for d in range(3):
        rows = []
        for tok in range(40):
            x = rng.standard_normal(hidden)
            for layer in range(layers):
                routed = np.argsort(-(loaded[layer] @ x))[:2].tolist()
                rows.append((tok, layer, routed, x))
                x = rotation @ x
        path = tmp_path / f"dump{d}.txt"
        _write_dump(path, rows)
        dumps.append(load_route_dump(path, hidden))
    xs, ys, routed = layer_pairs(dumps[0], 0, 1)
    assert xs.shape == (40, hidden)
    assert ys.shape == (40, hidden)
    assert len(routed) == 40
    logs = []
    fitted, lam = fit_gates(loaded, dumps, step=1, lambdas=(0.1, 1000.0), k=2, log=logs.append)
    assert lam == 0.1
    assert len(logs) == 2
    assert fitted.shape == loaded.shape
    assert np.array_equal(fitted[0], loaded[0])
    # From layer 0's input, the fitted layer-1 gates rank like layer 1's own routing.
    x = rng.standard_normal(hidden)
    want = set(np.argsort(-(loaded[1] @ (rotation @ x)))[:2].tolist())
    assert set(np.argsort(-(fitted[1] @ x))[:2].tolist()) == want


def test_hot_list_merges_usage(tmp_path):
    (tmp_path / "a.txt").write_text("0 1 5 1 9\n1 2 3 0 4\n")
    (tmp_path / "b.txt").write_text("1 2 4 1 2\n0 3 0 1 1\n")
    rows = merge_usage([tmp_path / "a.txt", tmp_path / "b.txt"])
    assert rows == [(1, 2, 7), (0, 1, 5)]
    write_hot_list(rows, tmp_path / "hot.txt")
    assert (tmp_path / "hot.txt").read_text() == "1 2 7\n0 1 5\n"


@pytest.mark.parametrize(
    "text_config",
    [
        {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 40, "num_experts": 256, "hidden_size": 2048},
        {"model_type": "gemma4_text", "num_hidden_layers": 30, "num_experts": 128, "hidden_size": 2816},
    ],
    ids=["qwen3_5_moe", "gemma4"],
)
def test_shipped_hot_list(tmp_path, text_config):
    path = install_hot_list(text_config, tmp_path)
    assert path == tmp_path / HOT_LIST_FILE
    rows = [tuple(map(int, line.split())) for line in path.read_text().splitlines()]
    pairs = {(layer, expert) for layer, expert, _ in rows}
    assert len(pairs) == len(rows)
    assert all(0 <= layer < text_config["num_hidden_layers"] for layer, _ in pairs)
    assert all(0 <= expert < text_config["num_experts"] for _, expert in pairs)
    uses = [n for _, _, n in rows]
    assert uses == sorted(uses, reverse=True) and uses[-1] > 0


def test_no_shipped_hot_list(tmp_path):
    text_config = {"model_type": "gpt_oss", "num_hidden_layers": 24, "num_experts": 32, "hidden_size": 2880}
    assert install_hot_list(text_config, tmp_path) is None
    assert not (tmp_path / HOT_LIST_FILE).exists()


def test_text_only_view(tmp_path):
    src = tmp_path / "vlm"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5_moe", "tie_word_embeddings": False,
        "text_config": {"model_type": "qwen3_5_moe_text", "rope_parameters": {
            "rope_theta": 1e7, "mrope_section": [11, 11, 10], "mrope_interleaved": True}},
    }))
    (src / "model.safetensors.index.json").write_text("{}")
    text = make_text_only_view(src, tmp_path / "text")
    assert text["architectures"] == ["Qwen3_5MoeForCausalLM"]
    assert text["rope_parameters"] == {"rope_theta": 1e7}
    assert (tmp_path / "text" / "model.safetensors.index.json").is_symlink()
    assert json.loads((tmp_path / "text" / "config.json").read_text())["model_type"] == "qwen3_5_moe_text"
    with pytest.raises(ValueError):
        make_text_only_view(tmp_path / "text", tmp_path / "again")
    # A pre-quantized checkpoint's view keeps its compressed-tensors config.
    quant = {"quant_method": "compressed-tensors", "config_groups": {}}
    cfg = json.loads((src / "config.json").read_text()) | {"quantization_config": quant}
    (src / "config.json").write_text(json.dumps(cfg))
    assert make_text_only_view(src, tmp_path / "quantized")["quantization_config"] == quant


def test_record_layout_sorted_and_aligned():
    base = "model.layers.0.mlp.experts.0"
    rows = 16  # MLA row size on the compile platform is 16 bytes or more; use multiples

    def entry(section, size):
        return [{"section": section, "dram_start": 0, "dram_size": size, "channel_range": [0, 1, 0, 1]}]

    weight_map = {
        f"{base}.up_proj.weight": entry("reloc_c", 300 * rows),
        f"scale.{base}.up_proj.weight": entry("reloc_d", rows),
        f"{base}.gate_proj.weight": entry("reloc_a", 300 * rows),
        f"scale.{base}.gate_proj.weight": entry("reloc_b", rows),
    }
    specs = layout_from_map(weight_map, base)
    assert [s.name for s in specs] == ["reloc_a", "reloc_b", "reloc_c", "reloc_d"]
    assert all(s.offset % SECTION_ALIGNMENT == 0 for s in specs)
    assert record_size(specs) % SECTION_ALIGNMENT == 0
    assert [s.kind for s in specs] == ["weight", "scale", "weight", "scale"]


def test_record_layout_rejects_foreign_weights():
    weight_map = {"model.layers.0.self_attn.o_proj.weight": [
        {"section": "reloc_a", "dram_start": 0, "dram_size": 256, "channel_range": [0, 1, 0, 1]}
    ]}
    with pytest.raises(ValueError):
        layout_from_map(weight_map, "model.layers.0.mlp.experts.0")


def test_card_layer_files_match_host_tree(tmp_path):
    rng = np.random.default_rng(5)
    num_experts, size = 3, 2 * SECTION_ALIGNMENT
    records = [rng.integers(-128, 128, size, dtype=np.int8).tobytes() for _ in range(num_experts)]
    host, card = tmp_path / "host", tmp_path / "card"
    for layer in range(2):
        crcs = write_layer_records(host, card, layer, num_experts, lambda e: records[e])
        assert len(crcs) == num_experts
    for layer in range(2):
        tree = b"".join((host / str(layer) / f"{e}.bin").read_bytes() for e in range(num_experts))
        assert (card / layer_file_name(layer)).read_bytes() == tree
    assert sorted(p.name for p in card.iterdir()) == ["layer_0.bin", "layer_1.bin"]
    assert not list(tmp_path.rglob("*.partial"))
    # Without a card directory only the host tree is written.
    write_layer_records(tmp_path / "host_only", None, 0, num_experts, lambda e: records[e])
    assert sorted(p.name for p in (tmp_path / "host_only" / "0").iterdir()) == ["0.bin", "1.bin", "2.bin"]
    # Without a host tree only the card layer files are written.
    write_layer_records(None, tmp_path / "card_only", 0, num_experts, lambda e: records[e])
    assert (tmp_path / "card_only" / layer_file_name(0)).read_bytes() == b"".join(records)
    with pytest.raises(ValueError):
        write_layer_records(None, None, 0, num_experts, lambda e: records[e])


def test_find_template_widths(tmp_path):
    for width in (256, 1):
        unit = tmp_path / f"m_n{width}_moe_expert_template"
        unit.mkdir()
        (unit / f"m_n{width}_moe_expert_template_stage1_mla_reloc.json").write_text("{}")
    (tmp_path / "m_n128_router_layer0_stage1_mla_reloc.json").write_text("{}")
    assert find_template_widths(tmp_path) == [1, 256]
    with pytest.raises(ValueError, match="n1"):
        find_template_widths(tmp_path / "m_n256_moe_expert_template")


def test_find_template_precision(tmp_path):
    from sima_lmm.model import FileGenPrecision

    devkit = tmp_path / "sima_files" / "devkit"
    devkit.mkdir(parents=True)
    entries = [
        {"part": "single_router", "idx": 0, "expert_idx": -1, "precision": "A_BF16_W_INT8"},
        {"part": "group_expert_template", "idx": 0, "expert_idx": -1, "precision": "A_BF16_W_INT4"},
        {"part": "single_expert_template", "idx": 0, "expert_idx": -1, "precision": "A_BF16_W_INT4"},
    ]
    (devkit / "precision.json").write_text(json.dumps(entries))
    assert find_template_precision(tmp_path) == FileGenPrecision.A_BF16_W_INT4
    entries[1]["precision"] = "A_BF16_W_INT8"
    (devkit / "precision.json").write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="one expert-template precision"):
        find_template_precision(tmp_path)
