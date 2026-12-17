"""A partially pre-quantized checkpoint: graphs with stored codes keep them, float graphs are
decided by the layer configuration and quantized by LLiMa, and a graph mixing the two is refused."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sima_lmm.config.layer_id import LayerID
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.action.action_model import ActionModel
from sima_lmm.model.action.expert_model import ActionExpertModel, concat_mlp_action_weight
from sima_lmm.model.base import FileGenMode
from tests.compilation.unit.test_action_expert_concat_cross import _concat_cross_vla, _params

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

BF16, INT8, INT4 = FileGenPrecision.BF16, FileGenPrecision.A_BF16_W_INT8, FileGenPrecision.A_BF16_W_INT4
EXPERT, POST, CACHE = LayerID("action_expert", 0), LayerID("group_post", 0), LayerID("group_cache", 0)
FOLDED = ("action_in_proj", "action_time_mlp_in")  # derived into the folded action embedding


def _model(monkeypatch, linears: dict[LayerID, dict[str, int | None]], compressed: bool = True):
    """What ActionModel's precision routing reads: graphs holding these linears with these stored bits."""
    import sima_lmm.model.action.action_model as action_model

    bits = {module: b for modules in linears.values() for module, b in modules.items()}
    monkeypatch.setattr(action_model, "stored_weight_bits", lambda hf, module: bits[module])
    return SimpleNamespace(
        hf_model=SimpleNamespace(
            is_compressed_tensors_model=lambda: compressed,
            weight_map={f"{module}.weight_packed": "model.safetensors" for module, b in bits.items() if b},
            # The checkpoint stores every linear under a "model." prefix the canonical names drop.
            stored_names={f"{module}.weight{'_packed' if b else ''}": f"model.{module}.weight{'_packed' if b else ''}"
                          for module, b in bits.items()},
        ),
        part_linears=lambda layer_id: list(linears.get(layer_id, {})),
        family=SimpleNamespace(folded_linears=lambda: []),
    )


def _resolve(model, precision, from_hook):
    return ActionModel.resolve_precisions(model, {"precision": dict(precision)}, from_hook=from_hook)["precision"]


def test_stored_graphs_keep_their_codes_and_float_graphs_follow_the_configuration(monkeypatch):
    model = _model(monkeypatch, {EXPERT: {"e.q": 4, "e.k": 4}, POST: {"p.o": None, "p.mlp": None}, CACHE: {}})
    resolved = _resolve(model, {EXPERT: BF16, POST: INT8, CACHE: BF16}, from_hook=False)
    assert resolved == {EXPERT: INT4, POST: INT8, CACHE: BF16}
    assert _resolve(model, {EXPERT: INT4, POST: INT4, CACHE: BF16}, from_hook=True)[POST] == INT4
    with pytest.raises(ValueError, match="asks for A_BF16_W_INT8, but the pre-quantized checkpoint stores"):
        _resolve(model, {EXPERT: INT8, POST: INT8, CACHE: BF16}, from_hook=True)
    assert ActionModel.stored_code_graphs(model, resolved) == ["action_expert_0"]


def test_a_graph_mixing_stored_and_float_linears_is_refused_naming_both(monkeypatch):
    model = _model(monkeypatch, {EXPERT: {"e.q": 8, "e.k": None}})
    with pytest.raises(ValueError, match=r"action_expert_0: .*stored codes \(model\.e\.q \(canonically e\.q\)\) "
                                         r"and float-stored linears \(model\.e\.k \(canonically e\.k\)\)"):
        _resolve(model, {EXPERT: INT8}, from_hook=False)
    model = _model(monkeypatch, {EXPERT: {"e.q": 8, "e.k": 4}})
    with pytest.raises(ValueError, match=r"mixes weight precisions inside one graph \(4-bit model\.e\.k "
                                         r"\(canonically e\.k\), 8-bit model\.e\.q"):
        _resolve(model, {EXPERT: INT8}, from_hook=False)


def test_every_graph_without_stored_codes_takes_the_float_pass(monkeypatch):
    model = _model(monkeypatch, {EXPERT: {"e.q": 4}, POST: {"p.o": None}, CACHE: {}})
    precision = {EXPERT: INT4, POST: INT8, CACHE: BF16}
    # The route depends only on whether the graph's linears carry stored codes, not on the
    # precision asked: a BF16 graph and a graph with no linear take the float pass too.
    assert ActionModel.graph_passes(model, FileGenMode.SOURCE_TO_QUANT, precision) == [
        (FileGenMode.SOURCE_TO_QUANT, {EXPERT: INT4}),
        (FileGenMode.SOURCE_TO_FP, {POST: INT8, CACHE: BF16}),
        (FileGenMode.FP_TO_QUANT, {POST: INT8, CACHE: BF16}),
    ]
    # Other passes, and a float checkpoint, run as they are.
    assert ActionModel.graph_passes(model, FileGenMode.MODEL_SDK_COMPILE, precision) == [
        (FileGenMode.MODEL_SDK_COMPILE, precision)]
    float_model = _model(monkeypatch, {POST: {"p.o": None}}, compressed=False)
    assert ActionModel.graph_passes(float_model, FileGenMode.SOURCE_TO_FP, {POST: INT8}) == [
        (FileGenMode.SOURCE_TO_FP, {POST: INT8})]
    assert ActionModel.stored_code_graphs(float_model, {POST: INT8}) == []


def test_a_derived_linear_stays_float_in_a_stored_codes_graph():
    """The folded action embedding is not a checkpoint linear: in a graph built from stored
    codes it keeps its float weight while the checkpoint's linears keep their INT8 codes."""
    params = _params(np.random.default_rng(5))
    codes = {}
    for name, value in params.items():
        if name.endswith(".weight") and value.ndim == 2 and not name.startswith(FOLDED):
            scale = (np.abs(value).max(axis=1, keepdims=True) / 127).astype(np.float32)
            codes[name] = (scale, np.round(value / scale).astype(np.int8))
    vla = _concat_cross_vla(layers_per_graph=1)
    hf = LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map={}, metadata={},
                               layer_names={}, params={**params, **codes})
    part = ActionExpertModel(vla.expert, "tiny_l0", hf_model=hf, vla=vla, first=0, end=1)
    mla = part.build_graph(quantizable=False)._finished_net.nodes["MLA_0"].ir
    stored = [node.ir.quant_attrs.weight_quant_data for node in mla.nodes.values()
              if getattr(getattr(node.ir, "quant_attrs", None), "weight_quant_data", None) is not None]
    assert len(stored) == len(part.linears()) and all(w.dtype == np.int8 for w in stored)
    (embedding,) = [node for node in mla.nodes.values() if node.input_node_names == ["MLA_0/actions"]
                    and hasattr(node.ir.attrs, "weights_attrs")]
    assert embedding.ir.quant_attrs is None
    folded = concat_mlp_action_weight(lambda name: params[name], vla)
    weight = embedding.ir.attrs.weights_attrs.data[0, 0, :, 0]
    np.testing.assert_array_equal(weight, folded.T.astype(weight.dtype))


def test_pre_quantized_vision_linears_belong_to_their_graph():
    """A vision layer's linears are found from the checkpoint's tensor names, packed or not."""
    layer = "vision.encoder.layers.0"
    weight_map = {f"{layer}.self_attn.q_proj.weight_packed": "m", f"{layer}.self_attn.q_proj.weight_scale": "m",
                  f"{layer}.self_attn.k_proj.weight": "m", f"{layer}.mlp.fc1.weight_packed": "m",
                  f"{layer}.layer_norm1.weight": "m"}
    model = SimpleNamespace(
        hf_model=SimpleNamespace(language_model_param_base_name="language", vision_model_param_base_name="vision",
                                 weight_map=weight_map,
                                 stored_names={name: f"model.{name}" for name in weight_map}),
        cfg=SimpleNamespace(backbone=SimpleNamespace(num_vision_layers=2),
                            get_layer_ids=lambda: [LayerID("vision", 0)]),
    )
    model.part_linears = lambda layer_id: ActionModel.part_linears(model, layer_id)
    linears = [f"{layer}.mlp.fc1", f"{layer}.self_attn.k_proj", f"{layer}.self_attn.q_proj"]
    assert ActionModel.part_linears(model, LayerID("vision", 0)) == linears
    assert ActionModel.compiled_linears(model) == [f"model.{name}" for name in linears]


def test_a_partly_pre_quantized_checkpoint_compiles_each_graph_once_by_its_route(tmp_path, monkeypatch):
    """The real passes on a tiny pi0.5: the action expert stored as INT8 codes, a prefix graph asked
    INT8 and one kept BF16 (both float in the checkpoint). Each graph's files are written once, by
    its own route, and the stored graph carries the checkpoint's codes."""
    import json
    import shutil

    import afe.ir.serializer
    from safetensors.numpy import load_file, save_file

    from sima_lmm.model.base import BaseModel
    from sima_lmm.model.action.checkpoint import stored_linear
    from tests.compilation.helpers.compressed_tensors import quantization_config, quantize_linear
    from tests.compilation.helpers.tiny_pi05 import build_model

    stored_graph, int8_graph, bf16_graph = LayerID("action_expert", 0), LayerID("group_post", 0), LayerID("group_pre", 0)
    float_model = build_model(tmp_path, monkeypatch)
    modules = float_model.part_linears(stored_graph)
    names = [stored_linear(float_model.hf_model, module) for module in modules]
    checkpoint = tmp_path / "tiny_pi05"  # rewritten in place: build_model reads this directory
    tensors = load_file(str(checkpoint / "model.safetensors"))
    for name in names:
        tensors.update(quantize_linear(name, tensors.pop(f"{name}.weight")))
    save_file(tensors, str(checkpoint / "model.safetensors"))
    config = json.loads((checkpoint / "config.json").read_text())
    (checkpoint / "config.json").write_text(json.dumps({**config, "quantization_config": quantization_config()}))
    shutil.rmtree(tmp_path / "out")
    model = build_model(tmp_path, monkeypatch)
    assert model.hf_model.is_compressed_tensors_model()

    runs = []
    real = BaseModel.gen_files
    monkeypatch.setattr(BaseModel, "gen_files", lambda self, gen_mode, *args, **kwargs: (
        runs.append((self.model_name, gen_mode)), real(self, gen_mode, *args, **kwargs))[1])
    precision = {stored_graph: INT8, int8_graph: INT8, bf16_graph: BF16}
    model.gen_files(FileGenMode.SOURCE_TO_QUANT, gen_config={"precision": precision})

    assert len(runs) == len(set(runs)) == 5  # no file written twice
    by_graph = {}
    for name, mode in runs:
        by_graph.setdefault(name, []).append(mode)
    expert = model.head_part(stored_graph).model_name
    assert by_graph.pop(expert) == [FileGenMode.SOURCE_TO_QUANT]
    assert list(by_graph.values()) == [[FileGenMode.SOURCE_TO_FP, FileGenMode.FP_TO_QUANT]] * 2
    sdk = model.sima_model_sdk_path
    quantized = sorted(p.name for p in sdk.glob("*.sima") if not p.name.endswith(".fp32.sima"))
    assert quantized == sorted(f"{name}.sima" for name in [expert, *by_graph])
    assert sorted(p.name for p in sdk.glob("*.fp32.sima")) == sorted(f"{name}.fp32.sima" for name in by_graph)
    # The stored graph's linears are the checkpoint's INT8 codes.
    net = afe.ir.serializer.load_awesomenet(f"{expert}.sima", str(sdk))
    stored = [node.ir.quant_attrs.weight_quant_data for node in net.nodes["MLA_0"].ir.nodes.values()
              if getattr(getattr(node.ir, "quant_attrs", None), "weight_quant_data", None) is not None]
    assert len(stored) == len(modules) and all(w.dtype == np.int8 for w in stored)
    assert json.loads((model.sima_devkit_path / "provenance.json").read_text())["stored_code_graphs"] == [
        "action_expert_0"]


@pytest.mark.parametrize("bits", [4, 8])
def test_the_packing_helper_inverts_the_loader(bits):
    from sima_lmm.hf.hf_transformer import unpack_compressed_tensor
    from tests.compilation.helpers.compressed_tensors import pack_int32

    top = (1 << (bits - 1)) - 1
    codes = np.random.default_rng(bits).integers(-top - 1, top + 1, (3, 24)).astype(np.int8)
    unpacked = unpack_compressed_tensor(pack_int32(codes, bits), codes.shape, bits)
    np.testing.assert_array_equal(np.asarray(unpacked).astype(np.int8), codes)


def test_a_float_checkpoint_through_the_stored_codes_pass_is_quantized(tmp_path, monkeypatch):
    """SOURCE_TO_QUANT on a float checkpoint takes the float pass and LLiMa's quantization for every
    graph: each quantized graph carries the same INT8 codes and scales as SOURCE_TO_FP followed by
    FP_TO_QUANT. (Model SDK files are not byte-deterministic even between two identical runs, so the
    codes and scales are compared.)"""
    import shutil

    import afe.ir.serializer

    from tests.compilation.helpers.tiny_pi05 import build_model

    graphs = {LayerID("action_expert", 0): INT8, LayerID("group_post", 0): INT8}

    def quantized(model):
        result = {}
        for path in sorted(model.sima_model_sdk_path.glob("*.sima")):
            if path.name.endswith(".fp32.sima"):
                continue
            net = afe.ir.serializer.load_awesomenet(path.name, str(path.parent))
            attrs = [node.ir.quant_attrs for node in net.nodes["MLA_0"].ir.nodes.values()
                     if getattr(getattr(node.ir, "quant_attrs", None), "weight_quant_data", None) is not None]
            result[path.name] = sorted((a.weight_quant_data.tobytes(), np.asarray(a.scale).tobytes()) for a in attrs)
        return result

    routes = {}
    for route in ("stored_codes_pass", "float_passes"):
        shutil.rmtree(tmp_path / "out", ignore_errors=True)  # the same paths for both routes
        model = build_model(tmp_path, monkeypatch)
        assert not model.hf_model.is_compressed_tensors_model()
        if route == "stored_codes_pass":
            model.gen_files(FileGenMode.SOURCE_TO_QUANT, gen_config={"precision": graphs})
        else:
            for mode in (FileGenMode.SOURCE_TO_FP, FileGenMode.FP_TO_QUANT):
                model.gen_files(mode, gen_config={"precision": graphs})
        routes[route] = quantized(model)
    assert len(routes["float_passes"]) == 2 and all(routes["float_passes"].values())
    assert routes["stored_codes_pass"] == routes["float_passes"]
