"""Explicit, lazy component views of the pinned LFM3 Audio checkpoint."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from safetensors import safe_open
from transformers import Lfm2Config

from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.hf.lfm2_audio import _AudioTensorView, _local_tensor_source, _positive_integer
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel


_SOURCE_MODULES = ("sima_lmm.hf.lfm3_audio", "sima_lmm.model.lfm3_audio_compiler", "sima_lmm.model.lfm3_audio_model")


class _Lfm3AudioTensorView(_AudioTensorView):
    source_modules = _SOURCE_MODULES


class _Lfm3AudioSource(LocalHuggingFaceModel):
    source_modules = _SOURCE_MODULES


def _tensor_source(directory, config):
    source = _local_tensor_source(directory, config)
    return _Lfm3AudioSource(directory, source.weights, source.config, source.weight_map, source.metadata, source.layer_names)


def lfm3_configuration(source: dict, directory: Path) -> VlmConfig:
    config = deepcopy(source)
    config["architectures"] = ["Lfm3ForCausalLM"]
    config["model_type"] = "lfm3"
    if not config.get("dtype"):
        config["dtype"] = "bfloat16"
    cfg = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, directory, config)
    cfg.lm_cfg.attn_cfg.attn_output_gate = True
    full = config["rope_parameters"].get("full_attention")
    sliding = config["rope_parameters"].get("sliding_attention", full)
    if full and full.get("partial_rotary_factor", 1.) != 1.:
        cfg.lm_cfg.rope_cfg.rope_scaling.rope_type = "proportional"
    if sliding:
        cfg.lm_cfg.rope_cfg.sliding_rope_dimension_count = int(
            cfg.lm_cfg.attn_cfg.head_dim * sliding.get("partial_rotary_factor", 1.)
        )
    return cfg


def _expected_shapes(source: dict, *, embedding: bool) -> dict[str, tuple[int, ...]]:
    width = _positive_integer(source, "hidden_size")
    inner = _positive_integer(source, "intermediate_size")
    heads = _positive_integer(source, "num_attention_heads")
    kv_heads = _positive_integer(source, "num_key_value_heads")
    dim = source.get("head_dim") or width // heads
    if width % heads or heads % kv_heads:
        raise ValueError("Inconsistent LFM Audio attention geometry")
    layers = source.get("layer_types")
    if not isinstance(layers, list) or len(layers) != _positive_integer(source, "num_hidden_layers"):
        raise ValueError("LFM Audio layer_types must match num_hidden_layers")
    if source.get("conv_bias", False) or source.get("quantization_config"):
        raise ValueError("LFM3 Audio requires floating weights and bias-free short convolutions")
    if source.get("block_auto_adjust_ff_dim", False):
        inner = int(2 * inner / 3)
        multiple = source.get("block_multiple_of", 256)
        inner = multiple * ((int(inner * source.get("block_ffn_dim_multiplier", 1.)) + multiple - 1) // multiple)
    shapes = {"embedding_norm.weight": (width,)}
    if embedding:
        shapes["embed_tokens.weight"] = (_positive_integer(source, "vocab_size"), width)
    for index, kind in enumerate(layers):
        base = f"layers.{index}"
        shapes.update({f"{base}.{name}.weight": (width,) for name in ("operator_norm", "ffn_norm")})
        if source.get("use_sandwich_norm", False):
            shapes.update({f"{base}.{name}.weight": (width,) for name in ("post_operator_norm", "post_ffn_norm")})
        for name, shape in (("w1", (inner, width)), ("w3", (inner, width)), ("w2", (width, inner))):
            shapes[f"{base}.feed_forward.{name}.weight"] = shape
        if kind == "conv":
            for name, shape in (("in_proj", (3 * width, width)), ("out_proj", (width, width)),
                                ("conv", (width, 1, _positive_integer(source, "conv_L_cache")))):
                shapes[f"{base}.conv.{name}.weight"] = shape
        elif kind in ("full_attention", "sliding_attention"):
            is_lfm3 = source["model_type"] == "lfm3"
            for name, shape in (("q_proj", (heads * dim, width)), ("k_proj", (kv_heads * dim, width)),
                                ("v_proj", (kv_heads * dim, width)),
                                ("o_proj" if is_lfm3 else "out_proj", (width, heads * dim)),
                                ("q_norm" if is_lfm3 else "q_layernorm", (dim,)),
                                ("k_norm" if is_lfm3 else "k_layernorm", (dim,))):
                shapes[f"{base}.self_attn.{name}.weight"] = shape
            if is_lfm3:
                shapes[f"{base}.self_attn.gate_proj.weight"] = (heads, width)
        else:
            raise ValueError(f"Unsupported LFM Audio layer type {kind!r}")
    return shapes


def _component_view(directory: Path, config: dict, prefix: str, *, embedding: bool = False):
    source = _local_tensor_source(directory, config)
    expected = _expected_shapes(config, embedding=embedding)
    aliases = {"model." + name: prefix + name for name in expected}
    if config.get("use_sandwich_norm", False):
        for index in range(config["num_hidden_layers"]):
            base = f"model.layers.{index}"
            original = f"{prefix}layers.{index}"
            for native, name in (("post_attention_layernorm", "post_operator_norm"),
                                 ("pre_feedforward_layernorm", "ffn_norm"),
                                 ("post_feedforward_layernorm", "post_ffn_norm")):
                aliases[f"{base}.{native}.weight"] = f"{original}.{name}.weight"
    with safe_open(directory / "model.safetensors", framework="numpy") as weights:
        for name, shape in expected.items():
            original = prefix + name
            if original not in source.weight_map:
                raise ValueError(f"Missing LFM3 Audio tensor {original}")
            value = weights.get_slice(original)
            if tuple(value.get_shape()) != shape or value.get_dtype() not in ("F32", "F16", "BF16"):
                raise ValueError(f"Invalid LFM3 Audio tensor {original}; expected floating {shape}")
    return _Lfm3AudioTensorView(
        directory, source.weights, deepcopy(config),
        {name: source.weight_map[original] for name, original in aliases.items()}, source.metadata,
        {"model": {"key": "model", "prefix": "layers"}, "norm": {"key": "model.embedding_norm"},
         "lm_head": {"key": "model.embed_tokens"}}, tensor_aliases=aliases,
    )


@dataclass
class Lfm3AudioCheckpoint:
    directory: Path
    config: dict

    @classmethod
    def from_directory(cls, directory: str | Path):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config.get("architectures") != ["Lfm3AudioForConditionalGeneration"] or config.get("model_type") != "lfm3_audio":
            raise ValueError("Expected an Lfm3AudioForConditionalGeneration checkpoint")
        if config.get("codebooks") != 12 or config.get("audio_vocab_size") != 2017 or config.get("maskgit_steps") != 3:
            raise ValueError("LFM3 Audio currently requires twelve codebooks, 2017 audio tokens and three depth passes")
        if config.get("quantization_config") or config["lfm"].get("model_type") != "lfm3":
            raise ValueError("LFM3 Audio requires its floating LFM3 backbone")
        if not config["lfm"].get("tie_word_embeddings", False):
            raise ValueError("LFM3 Audio currently requires tied text embeddings/logits")
        if config["depthformer"].get("model_type") != "lfm3":
            raise ValueError("LFM3 Audio requires its bidirectional LFM3 depth decoder")
        encoder = config["encoder"]
        if encoder.get("dim_in") != 128 or encoder.get("dim_out") != encoder["lfm"]["hidden_size"]:
            raise ValueError("LFM3 Audio encoder feature/projector dimensions differ")
        for key in ("interleaved_n_text", "interleaved_n_audio"):
            _positive_integer(config, key)
        _positive_integer(encoder, "sliding_window")
        checkpoint = cls(directory, config)
        checkpoint.language_backbone()
        checkpoint.encoder_backbone()
        checkpoint.depth_backbone()
        checkpoint.detokenizer_backbone()
        return checkpoint

    @property
    def backbone_config(self):
        return deepcopy(self.config["lfm"])

    def language_backbone(self):
        return _component_view(self.directory, self.config["lfm"], "lfm.model.", embedding=True)

    def encoder_backbone(self):
        config = Lfm2Config(**deepcopy(self.config["encoder"]["lfm"])).to_dict()
        config["architectures"] = ["Lfm2ForCausalLM"]
        return _component_view(self.directory, config, "encoder.lfm.lfm.")

    def depth_backbone(self):
        view = _component_view(self.directory, self.config["depthformer"], "depthformer.model.")
        for index in range(self.config["codebooks"]):
            for suffix in ("embedding.weight", "embedding_norm.weight"):
                name = f"depth_embeddings.{index}.{suffix}"
                view.tensor_aliases[name] = name
                view.weight_map[name] = "model.safetensors"
        return view

    def audio_source(self):
        return _tensor_source(self.directory, self.config)

    def detokenizer_source(self):
        directory = self.directory / "audio_tokenizer"
        return _tensor_source(directory, json.loads((directory / "config.json").read_text()))

    def detokenizer_backbone(self):
        source = self.detokenizer_source().config
        if source.get("model_type") != "liquid_codec" or source.get("encoder_dim") != 512:
            raise ValueError("Expected the LFM3 LiquidCodec audio decoder")
        config = dict(
            model_type="lfm3", architectures=["Lfm3ForCausalLM"], hidden_size=512, intermediate_size=2304,
            vocab_size=1, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2, head_dim=64,
            norm_eps=1e-5, conv_L_cache=7, conv_bias=False, use_sandwich_norm=True,
            layer_types=["sliding_attention" if index in (2, 4, 6) else "conv" for index in range(8)],
            sliding_window=source["decoder_window"], tie_word_embeddings=False,
            rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 1_000_000.,
                                                     "partial_rotary_factor": 1.}},
        )
        return _component_view(self.directory / "audio_tokenizer", config, "decoder.lfm.")
