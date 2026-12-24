"""Numerical checks against the reviewed, pinned LFM3 Audio reference code."""

from unittest.mock import patch
import ast
import json

import numpy as np
import pytest
import torch
from sima_lmm.utils import expand_rope_tables
from safetensors import safe_open
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from sima_lmm.hf.lfm3_audio import Lfm3AudioCheckpoint, lfm3_configuration
from sima_lmm.model.language_cache_model import LanguageCacheModel
from sima_lmm.model.language_conv_model import LanguageConvModel
from sima_lmm.model.language_post_model import LanguagePostModel
from sima_lmm.model.lfm2_audio_model import AudioFinalConvModel, AudioLanguagePostModel
from sima_lmm.model.lfm3_audio_compiler import plan_lfm3_audio_components
from sima_lmm.model.lfm3_audio_model import (
    Lfm3AudioPreModel, Lfm3AudioDepthModel, Lfm3AudioSubsamplingModel, Lfm3CodecInputModel,
)
from sima_lmm.model.model_graph import ModelGraph, tensor_type
from sima_lmm.host.prepare_lfm3_audio_runtime import CHAT_TEMPLATE
from tests.compilation.cases import LFM3_AUDIO_CASE
from tests.compilation.helpers.paths import require_readable_path


pytestmark = [pytest.mark.premerge, pytest.mark.compiler_graph_integration]


@pytest.mark.parametrize("content", ["What is two plus four?", "<|audio|>", "Two plus four equals six. Have a nice day."])
def test_lfm3_audio_prompt_matches_checkpoint_processor(model_inputs_path, content):
    from jinja2 import Environment
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    assert json.loads((path / "config.json").read_text())["format_version"] == 1
    tree = ast.parse((path / "processing_lfm3_audio.py").read_text())
    reference_template = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                              and any(isinstance(target, ast.Name) and target.id == "DEFAULT_CHAT_TEMPLATE"
                                      for target in node.targets))
    arguments = dict(bos_token="<|startoftext|>", add_generation_prompt=True,
                     messages=[dict(role="system", content="Respond with interleaved text and audio."),
                               dict(role="user", content=content)])
    environment = Environment()
    actual = environment.from_string(CHAT_TEMPLATE).render(**arguments)
    expected = environment.from_string(reference_template).render(**arguments)
    assert actual == expected
    assert actual.startswith("<|startoftext|><|im_start|>system\n")


def _graph(model):
    captured = []
    def save(graph, outputs=None, **kwargs):
        graph.finish(outputs)
        captured.append(graph)
    with patch.object(ModelGraph, "save", save):
        model.generate_graph({}, True)
    return captured[0]


def _reference(checkpoint, name):
    return get_class_from_dynamic_module(name, str(checkpoint.directory), local_files_only=True)


@pytest.mark.parametrize("role,index,unblocked_type", [
    ("conv", 0, LanguageConvModel),
    ("post", 2, AudioLanguagePostModel),
    ("final", 23, AudioFinalConvModel),
], ids=["conv-sandwich", "gated-post-sandwich", "final-ffn"])
def test_lfm3_audio_prefill_activation_regions_preserve_math(model_inputs_path, tmp_path, role, index, unblocked_type):
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    plan = plan_lfm3_audio_components(checkpoint, tmp_path)
    model = next(unit.model for unit in plan if unit.model.model_name == f"backbone_n64_layer{index}_{role}")
    blocked = _graph(model)
    original = _graph(unblocked_type(model.cfg, "unblocked", hf_model=model.hf_model, sima_path=tmp_path,
                                     num_tokens=64, layer_idx=index, final_softcapping=None))
    rng = np.random.default_rng(301)
    inputs = {name: rng.normal(0, .1, tensor_type(node).shape).astype(np.float32)
              for name, node in blocked.inputs.items()}
    actual, expected = blocked.run(**inputs), original.run(**inputs)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference)
    np.savez(tmp_path / f"lfm3_activation_regions_{role}.npz", actual=actual[0], expected=expected[0])


@pytest.mark.parametrize("role,index,unbatched_type", [
    ("pre", 2, Lfm3AudioPreModel),
    ("conv", 0, LanguageConvModel),
    ("post", 2, AudioLanguagePostModel),
    ("final", 23, AudioFinalConvModel),
], ids=["query-key-norms", "conv-sandwich", "gated-post-sandwich", "final-ffn"])
def test_lfm3_audio_singleton_norm_batch_preserves_math(model_inputs_path, tmp_path, role, index, unbatched_type):
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    plan = plan_lfm3_audio_components(checkpoint, tmp_path)
    model = next(unit.model for unit in plan if unit.model.model_name == f"backbone_n1_layer{index}_{role}")
    norm_shapes = []
    create_norm = ModelGraph.create_rms_norm_node

    def capture_norm(graph, data, *args, **kwargs):
        norm_shapes.append(tuple(tensor_type(data).shape))
        return create_norm(graph, data, *args, **kwargs)

    with patch.object(ModelGraph, "create_rms_norm_node", new=capture_norm):
        batched = _graph(model)
    if role == "pre":
        assert (1, 1, 2, 2048) in norm_shapes
        assert (1, 16, 1, 128) in norm_shapes
        assert (1, 4, 1, 128) in norm_shapes
    arguments = dict(hf_model=model.hf_model, sima_path=tmp_path, num_tokens=1, layer_idx=index)
    if role != "pre":
        arguments["final_softcapping"] = None
    original = _graph(unbatched_type(model.cfg, "unbatched", **arguments))
    rng = np.random.default_rng(417)
    inputs = {name: rng.normal(0, .1, tensor_type(node).shape).astype(np.float32)
              for name, node in batched.inputs.items()}
    actual, expected = batched.run(**inputs), original.run(**inputs)
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, reference)
    np.savez(tmp_path / f"lfm3_singleton_norm_{role}.npz", actual=actual[0], expected=expected[0])


@pytest.mark.parametrize("index", [0, 2, 4, 23], ids=["conv7-sandwich", "global-gate-rope", "sliding-gate-rope", "final-conv"])
def test_lfm3_audio_backbone_matches_checkpoint(model_inputs_path, tmp_path, index):
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    source = checkpoint.language_backbone()
    cfg = lfm3_configuration(checkpoint.backbone_config, path)
    hf = _reference(checkpoint, "configuration_lfm3.Lfm3Config")(**checkpoint.backbone_config)
    hf._attn_implementation = "eager"
    with torch.device("meta"):
        reference = _reference(checkpoint, "modeling_lfm3.Lfm3DecoderLayer")(hf, index)
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        prefix = f"lfm.model.layers.{index}."
        params = {name.removeprefix(prefix): weights.get_tensor(name).float()
                  for name in weights.keys() if name.startswith(prefix)}
    reference.load_state_dict(params, assign=True)
    reference.eval()
    rng = np.random.default_rng(17)
    x = rng.normal(0, .1, (1, 9, hf.hidden_size)).astype(np.float32)
    common = dict(hf_model=source, sima_path=tmp_path, layer_idx=index)
    if cfg.lm_cfg.layer_types[index] == "conv":
        cache = np.zeros((1, 1, hf.conv_L_cache - 1, hf.hidden_size), np.float32)
        outputs = []
        for start, length in ((0, 4), (4, 1), (5, 4)):
            model = LanguageConvModel(cfg, f"conv_n{length}", num_tokens=length, final_softcapping=None, **common)
            hidden, cache = _graph(model).run(input=x[:, None, start:start + length], conv_cache=cache)
            cache = cache[:, :, -(hf.conv_L_cache - 1):].copy()
            if index == hf.num_hidden_layers - 1:
                final = AudioFinalConvModel(cfg, f"final_n{length}", num_tokens=length, final_softcapping=None, **common)
                hidden = _graph(final).run(input=hidden)[0]
            outputs.append(hidden[:, 0])
        actual = np.concatenate(outputs, axis=1)
        with torch.no_grad():
            expected = reference(torch.from_numpy(x)).numpy()
        if index == hf.num_hidden_layers - 1:
            scale = source.load_np_param("model.embedding_norm.weight").astype(np.float32)
            expected = expected / np.sqrt((expected ** 2).mean(-1, keepdims=True) + hf.norm_eps) * scale
    else:
        length = x.shape[1]
        kind = cfg.lm_cfg.layer_types[index]
        rotary = _reference(checkpoint, "modeling_lfm3.Lfm3RotaryEmbedding")(hf)
        with torch.no_grad():
            cos, sin = rotary(torch.from_numpy(x), torch.arange(length)[None], kind)
        dim = cfg.lm_cfg.rope_cfg.get_rope_dimension_count(kind) // 2
        real, imaginary = expand_rope_tables(cos.numpy()[..., :dim], sin.numpy()[..., :dim],
                                            cfg.lm_cfg.attn_cfg.get_head_dim(kind), dim * 2,
                                            proportional=kind == "full_attention")
        pre = Lfm3AudioPreModel(cfg, "pre", num_tokens=length, **common)
        query, key, value, gate = _graph(pre).run(
            input=x[:, None], freq_real=real[:, None].copy(), freq_imag=imaginary[:, None].copy(),
        )
        cache = LanguageCacheModel(cfg, "cache", hf_model=source, num_tokens=length, token_idx=0, logit_softcapping=None)
        attention = _graph(cache).run(input=query, cached_keys=key, cached_values=value)[0]
        post = LanguagePostModel(cfg, "post", num_tokens=length, final_softcapping=None, **common)
        actual = _graph(post).run(input=x[:, None], self_attn=attention, gate=gate)[0][:, 0]
        mask = torch.full((1, 1, length, length), torch.finfo(torch.float32).min).triu(1)
        with torch.no_grad():
            expected = reference(torch.from_numpy(x), position_embeddings=(cos, sin), attention_mask=mask).numpy()
    np.savez(tmp_path / f"lfm3_layer{index}_reference.npz", actual=actual, expected=expected)
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)


@pytest.mark.parametrize("valid_frames", [1, 20, 65])
def test_lfm3_audio_subsampling_matches_checkpoint(model_inputs_path, tmp_path, valid_frames):
    from types import SimpleNamespace
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    config = SimpleNamespace(conv_channels=256, num_mel_bins=128, hidden_size=768)
    with torch.device("meta"):
        reference = _reference(checkpoint, "modeling_lfm3_audio.Lfm3AudioDownsampler")(config)
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        prefix = "encoder.downsample."
        reference.load_state_dict({name.removeprefix(prefix): weights.get_tensor(name).float()
                                   for name in weights.keys() if name.startswith(prefix)}, assign=True)
    reference.eval()
    x = np.random.default_rng(80).normal(0, .1, (1, 128, 65)).astype(np.float32)
    x[:, :, valid_frames:] = 0
    masks = {}
    for index, divisor in enumerate((2, 4), start=1):
        length, valid = (65 + divisor - 1) // divisor, (valid_frames + divisor - 1) // divisor
        masks[f"stage{index}_valid"] = (np.arange(length) < valid).astype(np.float32).reshape(1, 1, length, 1)
    cfg = lfm3_configuration(checkpoint.backbone_config, path)
    model = Lfm3AudioSubsamplingModel(cfg, "subsampling", hf_model=checkpoint.audio_source(),
                                     sima_path=tmp_path, input_frames=65)
    actual = _graph(model).run(features=x.transpose(0, 2, 1)[:, None].copy(), **masks)[0][:, 0]
    with torch.no_grad():
        expected = reference(torch.from_numpy(x), torch.tensor([valid_frames])).transpose(1, 2).numpy()
    np.savez(tmp_path / "lfm3_subsampling_reference.npz", actual=actual, expected=expected)
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-5)


def test_lfm3_audio_codec_input_matches_checkpoint(model_inputs_path, tmp_path):
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    source = checkpoint.detokenizer_source()
    cfg = lfm3_configuration(checkpoint.detokenizer_backbone().config, path)
    model = Lfm3CodecInputModel(cfg, "codec_input", hf_model=source, sima_path=tmp_path)
    x = np.random.default_rng(97).normal(0, .1, (1, 1, 1, 48)).astype(np.float32)
    actual = _graph(model).run(codes=x)[0]
    expected = torch.from_numpy(x)
    with safe_open(path / "audio_tokenizer/model.safetensors", framework="pt") as weights:
        for prefix in ("quantizer.project_out", "from_quantizer"):
            expected = torch.nn.functional.linear(expected, weights.get_tensor(prefix + ".weight").float(),
                                                  weights.get_tensor(prefix + ".bias").float())
    np.testing.assert_allclose(actual, expected.numpy(), rtol=3e-4, atol=3e-5)


@pytest.mark.parametrize("with_heads", [False, True], ids=["trunk", "all-heads"])
def test_lfm3_audio_depth_trunk_matches_checkpoint(model_inputs_path, tmp_path, with_heads):
    path = require_readable_path(model_inputs_path / LFM3_AUDIO_CASE.model_folder, "LFM3 Audio checkpoint")
    checkpoint = Lfm3AudioCheckpoint.from_directory(path)
    source = checkpoint.depth_backbone()
    cfg = lfm3_configuration(source.config, path)
    hf = _reference(checkpoint, "configuration_lfm3.Lfm3Config")(**source.config)
    hf._attn_implementation = "eager"
    with torch.device("meta"):
        reference = _reference(checkpoint, "modeling_lfm3.Lfm3Model")(hf)
    reference.register_module("embed_tokens", None)
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        prefix = "depthformer.model."
        params = {name.removeprefix(prefix): weights.get_tensor(name).float()
                  for name in weights.keys() if name.startswith(prefix)}
    reference.load_state_dict(params, assign=True)
    reference.eval()
    x = np.random.default_rng(91).normal(0, .1, (1, 12, hf.hidden_size)).astype(np.float32)
    rotary = _reference(checkpoint, "modeling_lfm3.Lfm3RotaryEmbedding")(hf)
    reference.rotary_emb = rotary
    with torch.no_grad():
        cos, sin = rotary(torch.from_numpy(x), torch.arange(12)[None], "full_attention")
        expected = reference(inputs_embeds=torch.from_numpy(x), attention_mask={"full_attention": None},
                             is_causal=False, use_cache=False).last_hidden_state.numpy()
    if with_heads:
        slots = []
        for index in range(12):
            hidden = torch.from_numpy(expected[:, index:index + 1])
            base = f"depth_embeddings.{index}"
            scale = torch.from_numpy(source.load_np_param(f"{base}.embedding_norm.weight").astype(np.float32))
            projection = torch.from_numpy(source.load_np_param(f"{base}.embedding.weight").astype(np.float32))
            normalized = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + hf.norm_eps) * scale
            slots.append(torch.nn.functional.linear(normalized, projection).numpy())
        expected = np.concatenate(slots, axis=1)
    model = Lfm3AudioDepthModel(cfg, "depth", hf_model=source, sima_path=tmp_path, with_heads=with_heads)
    dim = cfg.lm_cfg.attn_cfg.head_dim
    real, imaginary = expand_rope_tables(cos.numpy()[..., :dim // 2], sin.numpy()[..., :dim // 2], dim)
    actual = _graph(model).run(hidden=x[:, None], freq_real=real[:, None].copy(),
                               freq_imag=imaginary[:, None].copy())[0][:, 0]
    np.savez(tmp_path / "lfm3_depth_reference.npz", actual=actual, expected=expected)
    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
