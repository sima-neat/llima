"""A tiny random-weight Qwen3.5-style language model (Gated DeltaNet and gated attention layers)
for tests of mixed-layer prefixes and experts against the Transformers implementation."""

from pathlib import Path

import numpy as np

from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.model.action.vla_config import PrefixVlmConfig

WIDTH, INTERMEDIATE, HEADS, KV_HEADS, HEAD_DIM = 64, 96, 2, 1, 32
# Three Gated DeltaNet layers, then one attention layer.
LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
TEXT = dict(
    model_type="qwen3_5_text", hidden_size=WIDTH, intermediate_size=INTERMEDIATE, num_hidden_layers=len(LAYER_TYPES),
    num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, vocab_size=300,
    layer_types=LAYER_TYPES, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
    linear_value_head_dim=16, linear_conv_kernel_dim=4, attn_output_gate=True, rms_norm_eps=1e-6,
    max_position_embeddings=2048, hidden_act="silu",
    rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25,
                         mrope_section=[2, 1, 1], mrope_interleaved=True),
)
VISION = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=WIDTH, patch_size=16,
              spatial_merge_size=2, temporal_patch_size=2)


def text_config(**overrides):
    import transformers

    fields = {k: v for k, v in {**TEXT, **overrides}.items() if k != "model_type"}
    config = transformers.Qwen3_5TextConfig(**fields)
    config._attn_implementation = "eager"
    return config


class PortedPrefixVlmConfig(PrefixVlmConfig):
    """A prefix backbone whose Gated DeltaNet graphs keep their state ports, as a language model's
    own multi-row graphs do: for checks of the delta rule from a given state."""

    @property
    def linear_state_ports(self) -> bool:
        return True


def backbone_config(tokens: int, context: int | None = None, config_type: type = PrefixVlmConfig,
                    **overrides) -> PrefixVlmConfig:
    """The tiny model as a prefix-only backbone of ``tokens`` rows (``config_type``: PrefixVlmConfig
    or a subclass)."""
    import transformers

    document = transformers.Qwen3_5Config(text_config={**TEXT, **overrides}, vision_config=VISION).to_dict()
    document["text_config"]["attn_output_gate"] = True
    document.update(architectures=["Qwen3_5ForConditionalGeneration"], dtype="float32")
    vlm = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("tiny"), document, image_resolution=[64, 64])
    backbone = config_type(**{name: getattr(vlm, name) for name in
                                  ("model_name", "model_type", "vm_cfg", "mm_cfg", "lm_cfg", "pipeline_cfg")})
    backbone.set_prefix_width(tokens, context)
    backbone.pipeline_cfg.set_quantize_kv_cache(False)
    return backbone


def expert_config(context: int, **overrides) -> VlmConfig:
    """The tiny model's text stack as an expert's language-model configuration."""
    document = text_config(**overrides).to_dict()
    document.update(architectures=["Qwen3_5ForCausalLM"], dtype="float32", attn_output_gate=True)
    expert = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, Path("expert"), document)
    expert.pipeline_cfg.max_num_tokens = context
    expert.pipeline_cfg.set_quantize_kv_cache(False)
    return expert


def randomized(module, seed: int):
    """The module with every parameter drawn at random (norm weights near their identity)."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            if name.endswith("A_log"):
                parameter.copy_(torch.log(torch.rand(parameter.shape, generator=generator) * 8 + 0.5))
            elif "norm" in name:
                parameter.copy_(0.1 * noise + (1.0 if name.endswith("linear_attn.norm.weight") else 0.0))
            else:
                parameter.copy_(0.2 * noise)
    return module.eval()


def numpy_params(module, prefix: str) -> dict[str, np.ndarray]:
    return {f"{prefix}{name}": value.detach().float().numpy().copy() for name, value in module.state_dict().items()}


def local_model(params: dict[str, np.ndarray]) -> LocalHuggingFaceModel:
    return LocalHuggingFaceModel(hf_cache=Path("."), weights={}, config={}, weight_map=dict.fromkeys(params, "x"),
                                 metadata={}, layer_names={}, params=params)
