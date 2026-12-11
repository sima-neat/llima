"""A tiny synthetic pi0.5 checkpoint (LeRobot layout) for tests that run the action-model writers."""

import io
import json
import tarfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import sima_lmm.model.action.action_model as action_model
from sima_lmm.host.configuration_helper import default_configuration
from sima_lmm.model.action import pi05
from sima_lmm.model.action.action_model import ActionModel
from sima_lmm.model.action.family import ActionCompileOptions
from sima_lmm.model.base import FileGenMode

WIDTH, HEADS, KV_HEADS, HEAD_DIM, MLP, DEPTH = 32, 2, 1, 16, 64, 2
VOCAB = 64
VISION = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, patch_size=14,
              image_size=224, layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh")
FEATURES = {
    "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.images.wrist": {"type": "VISUAL", "shape": [3, 256, 256]},
    "observation.state": {"type": "STATE", "shape": [4]},
    "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 224, 224]},
}


def patch_family(monkeypatch):
    """Make the pi0.5 family accept the tiny variants."""
    variant = dict(width=WIDTH, depth=DEPTH, mlp_dim=MLP, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM)
    monkeypatch.setitem(pi05.GEMMA_VARIANTS, "tiny_2b", variant)
    monkeypatch.setitem(pi05.GEMMA_VARIANTS, "tiny_300m", variant)
    monkeypatch.setattr(pi05, "SIGLIP_SO400M", VISION)
    monkeypatch.setattr(pi05, "VOCAB_SIZE", VOCAB)


def _weights(rng) -> dict[str, np.ndarray]:
    def w(*shape):
        return rng.normal(0, 0.05, shape).astype(np.float32)

    pali, expert = "model.paligemma_with_expert.paligemma.", "model.paligemma_with_expert.gemma_expert.model."
    tensors = {pali + "lm_head.weight": w(VOCAB, WIDTH), pali + "model.language_model.norm.weight": w(WIDTH)}
    for i in range(DEPTH):
        for stack_name, adaptive in ((pali + f"model.language_model.layers.{i}.", False),
                                     (expert + f"layers.{i}.", True)):
            tensors.update({
                stack_name + "self_attn.q_proj.weight": w(HEADS * HEAD_DIM, WIDTH),
                stack_name + "self_attn.k_proj.weight": w(KV_HEADS * HEAD_DIM, WIDTH),
                stack_name + "self_attn.v_proj.weight": w(KV_HEADS * HEAD_DIM, WIDTH),
                stack_name + "self_attn.o_proj.weight": w(WIDTH, HEADS * HEAD_DIM),
                stack_name + "mlp.gate_proj.weight": w(MLP, WIDTH),
                stack_name + "mlp.up_proj.weight": w(MLP, WIDTH),
                stack_name + "mlp.down_proj.weight": w(WIDTH, MLP),
            })
            for norm in ("input_layernorm", "post_attention_layernorm"):
                if adaptive:
                    tensors[stack_name + f"{norm}.dense.weight"] = w(3 * WIDTH, WIDTH)
                    tensors[stack_name + f"{norm}.dense.bias"] = w(3 * WIDTH)
                else:
                    tensors[stack_name + f"{norm}.weight"] = w(WIDTH)
    tensors[expert + "norm.dense.weight"], tensors[expert + "norm.dense.bias"] = w(3 * WIDTH, WIDTH), w(3 * WIDTH)
    vision = pali + "model.vision_tower.vision_model."
    hidden = VISION["hidden_size"]
    tensors.update({
        vision + "embeddings.patch_embedding.weight": w(hidden, 3, 14, 14),
        vision + "embeddings.patch_embedding.bias": w(hidden),
        vision + "embeddings.position_embedding.weight": w(256, hidden),
        vision + "post_layernorm.weight": w(hidden), vision + "post_layernorm.bias": w(hidden),
        pali + "model.multi_modal_projector.linear.weight": w(WIDTH, hidden),
        pali + "model.multi_modal_projector.linear.bias": w(WIDTH),
    })
    layer = vision + "encoder.layers.0."
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        tensors[layer + f"self_attn.{name}.weight"], tensors[layer + f"self_attn.{name}.bias"] = w(hidden, hidden), w(hidden)
    for name in ("layer_norm1", "layer_norm2"):
        tensors[layer + f"{name}.weight"], tensors[layer + f"{name}.bias"] = w(hidden), w(hidden)
    tensors[layer + "mlp.fc1.weight"], tensors[layer + "mlp.fc1.bias"] = w(VISION["intermediate_size"], hidden), \
        w(VISION["intermediate_size"])
    tensors[layer + "mlp.fc2.weight"], tensors[layer + "mlp.fc2.bias"] = w(hidden, VISION["intermediate_size"]), w(hidden)
    tensors.update({"model.action_in_proj.weight": w(WIDTH, 8), "model.action_in_proj.bias": w(WIDTH),
                    "model.action_out_proj.weight": w(8, WIDTH), "model.action_out_proj.bias": w(8),
                    "model.time_mlp_in.weight": w(WIDTH, WIDTH), "model.time_mlp_in.bias": w(WIDTH),
                    "model.time_mlp_out.weight": w(WIDTH, WIDTH), "model.time_mlp_out.bias": w(WIDTH)})
    return tensors


def _tokenizer(directory: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    words = ["task", "state", "action", "pick", "the", "cube", ";", ":", ",", "\n"] + [str(i) for i in range(16)]
    for word in words:
        vocab.setdefault(word, len(vocab))
    while len(vocab) < VOCAB:
        vocab[f"<unused{len(vocab)}>"] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<bos>", eos_token="<eos>",
                                   unk_token="<unk>", pad_token="<pad>")
    fast.save_pretrained(directory)


def write_checkpoint(root: Path, horizon: int = 4, steps: int = 3) -> tuple[Path, Path]:
    """(checkpoint directory, tokenizer directory) of a tiny pi0.5 LeRobot checkpoint."""
    checkpoint, tokenizer = root / "tiny_pi05", root / "tokenizer"
    checkpoint.mkdir(parents=True)
    tokenizer.mkdir()
    save_file(_weights(np.random.default_rng(0)), str(checkpoint / "model.safetensors"))
    policy = {"type": "pi05", "input_features": FEATURES,
              "output_features": {"action": {"type": "ACTION", "shape": [3]}},
              "paligemma_variant": "tiny_2b", "action_expert_variant": "tiny_300m", "chunk_size": horizon,
              "n_action_steps": horizon, "max_state_dim": 8, "max_action_dim": 8, "num_inference_steps": steps,
              "min_period": 0.004, "max_period": 4.0, "image_resolution": [224, 224], "tokenizer_max_length": 8}
    (checkpoint / "config.json").write_text(json.dumps(policy))
    norm_map = {"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}
    (checkpoint / "policy_preprocessor.json").write_text(json.dumps({"name": "policy_preprocessor", "steps": [
        {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
        {"registry_name": "normalizer_processor", "config": {"eps": 1e-8, "norm_map": norm_map},
         "state_file": "policy_preprocessor_step_1_normalizer_processor.safetensors"},
        {"registry_name": "pi05_prepare_state_tokenizer_processor_step", "config": {}},
        {"registry_name": "tokenizer_processor", "config": {"max_length": 8, "padding_side": "right",
                                                            "truncation": True, "tokenizer_name": "tiny"}},
        {"registry_name": "device_processor", "config": {"device": "cpu"}},
    ]}))
    (checkpoint / "policy_postprocessor.json").write_text(json.dumps({"name": "policy_postprocessor", "steps": [
        {"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8, "norm_map": norm_map},
         "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors"},
        {"registry_name": "device_processor", "config": {"device": "cpu"}},
    ]}))
    stats = {"observation.state.mean": np.arange(4, dtype=np.float32), "observation.state.std": np.ones(4, np.float32),
             "action.mean": np.full(3, 0.5, np.float32), "action.std": np.full(3, 2.0, np.float32)}
    save_file(stats, str(checkpoint / "policy_preprocessor_step_1_normalizer_processor.safetensors"))
    save_file(stats, str(checkpoint / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    _tokenizer(tokenizer)
    return checkpoint, tokenizer


def fake_mpk(part, path: Path, sizes: bool = True):
    """An MPK archive of a head graph as the compiler writes it: cast plugins into one MLA
    plugin, and an ELF naming the persistent port buffers (``sizes=False`` leaves out the
    MLA ports' byte sizes)."""
    names = list(part.inputs())
    plugins = [{"name": f"cast_{k}", "processor": "EV74", "input_nodes": [{"name": name}],
                "output_nodes": [{"name": f"cast_{k}"}]} for k, name in enumerate(names)]
    with_sizes = sizes
    in_sizes = [int(np.prod(shape)) * 2 for shape, _ in part.inputs().values()]
    outputs = list(part.outputs())
    # MLA outputs are HWC16: each BF16 row padded to 16 bytes.
    out_sizes = [int(np.prod(shape[:-1])) * (-(-shape[-1] * 2 // 16) * 16) for shape in part.output_shapes()]
    plugins.append({"name": "MLA_0", "processor": "MLA",
                    "input_nodes": [{"name": f"cast_{k}", **({"size": size} if with_sizes else {})}
                                    for k, size in enumerate(in_sizes)],
                    "output_nodes": [{"name": f"MLA_0_{k}" if len(outputs) > 1 else "MLA_0", "size": size}
                                     for k, size in enumerate(out_sizes)]})
    symbols = [f"ifm.persistent.input_{k}/MLA_0/{name}_0.b0".encode() for k, name in enumerate(names)]
    symbols += [f"ofm.persistent.output_{k}/node_{name}.b0".encode() for k, name in enumerate(outputs)]
    with tarfile.open(path, "w:gz") as tar:
        for member, data in ((f"{part.model_name}_mpk.json", json.dumps({"plugins": plugins}).encode()),
                             (f"{part.model_name}_stage1_mla.elf", b"\x7fELF" + b"\0".join(symbols))):
            info = tarfile.TarInfo(member)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def build_model(tmp_path, monkeypatch, **options) -> ActionModel:
    patch_family(monkeypatch)
    monkeypatch.setattr(ActionModel, "_versions",
                        staticmethod(lambda: {"llima": "0.0.0", "platform": "0.0.0", "model_sdk": "0.0.0"}))
    checkpoint, tokenizer = (tmp_path / "tiny_pi05", tmp_path / "tokenizer")
    if not checkpoint.exists():
        checkpoint, tokenizer = write_checkpoint(tmp_path)
    return ActionModel.from_checkpoint(
        checkpoint, tmp_path / "out" / "sima_files", ActionCompileOptions(**{"tokenizer": tokenizer, **options})
    )


def write_package(model: ActionModel, monkeypatch, resume: bool = False):
    configuration = default_configuration(model)
    model.gen_files(FileGenMode.DEVKIT, gen_config=configuration, resume=resume)
    model.gen_fixtures(configuration["precision"], resume=resume)  # as the float pass does
    model.sima_mpk_path.mkdir(parents=True, exist_ok=True)
    for part in model.head_parts():
        fake_mpk(part, model.sima_mpk_path / f"{part.model_name}_mpk.tar.gz")
    parts = {part.model_name: part for part in model.head_parts()}
    monkeypatch.setattr(action_model, "graph_output_nodes",
                        lambda sdk, name: [f"node_{n}" for n in parts[name].outputs()])
    model.write_units(configuration["precision"])
