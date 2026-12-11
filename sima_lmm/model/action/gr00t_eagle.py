"""The Eagle-Block2A-2B-v2 backbone of GR00T N1.6 as an LLiMa VLM (``vlm-eagle``).

Eagle ships inside the Isaac-GR00T package (trust_remote_code), not as a Hugging Face
repository LLiMa can read, so its configuration is written out here. Every value names its
source in Isaac-GR00T at tag n1.6.1-release, under
gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/:

    config.json                 the model configuration (line numbers below)
    modeling_eagle3_vl.py       mlp1 (the connector), pixel_shuffle_back
    modeling_siglip2.py         the vision tower

The vision tower is SigLIP2 with a learned 16 x 16 position grid resized to the image grid
and no rope or windowed attention (use_rope, use_windows_attn false); the connector
pixel-unshuffles 2 x 2 patches with torch's pixel_unshuffle (channel-major), then
LayerNorm (torch's default eps), Linear, exact GELU, Linear; the language model is Qwen3.
"""

from typing import Any

# Isaac-GR00T n1.6.1-release, gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2/config.json.
EAGLE_BLOCK2A_2B_V2: dict[str, Any] = {
    "architectures": ["Eagle3_VLForConditionalGeneration"],  # line 5
    # model_type "eagle_3_vl" (line 20) is LLiMa's VLM type vlm-eagle.
    "model_type": "eagle",
    "image_token_index": 151669,  # line 14
    "torch_dtype": "bfloat16",  # line 54
    # downsample_ratio 0.5 (line 12) with use_pixel_shuffle (line 58): a 2 x 2 unshuffle.
    "downsample_factor": 2,
    # mlp1 = LayerNorm, Linear, GELU, Linear (modeling_eagle3_vl.py, mlp_connector_layers 2, line 19).
    "projector_use_layernorm": True,
    # pixel_shuffle_back unshuffles with torch.nn.functional.pixel_unshuffle on [C, H, W]
    # (modeling_eagle3_vl.py), so channels are ordered by input channel.
    "unshuffle_channel_major": True,
    # mlp1's nn.LayerNorm keeps torch's default epsilon (modeling_eagle3_vl.py).
    "projector_layer_norm_eps": 1e-5,
    "text_config": {  # lines 23-53
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 28,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": None,
        "rope_theta": 1000000,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
        "use_sliding_window": False,
        "vocab_size": 151680,
    },
    "vision_config": {  # lines 60-84
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "layer_norm_eps": 1e-06,
        "model_type": "siglip2_vision_model",
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 27,
        # num_patches 256 (line 77), the 16 x 16 position grid, is read from its weight's shape.
        "patch_size": 14,
        "torch_dtype": "bfloat16",
        "use_rope": False,
        "use_windows_attn": False,
    },
}

# Stored N1.6 backbone prefix -> canonical prefix (checkpoint.checkpoint_view), first match wins.
# The vision tower's attention-pool head and the tied LM head are not used.
EAGLE_WEIGHT_RENAMES: list[tuple[str, str | None]] = [
    ("backbone.model.vision_model.vision_model.head.", None),
    ("backbone.model.vision_model.vision_model.", "vision_model."),
    ("backbone.model.mlp1.0.", "multi_modal_projector.layer_norm."),
    ("backbone.model.mlp1.1.", "multi_modal_projector.linear_1."),
    ("backbone.model.mlp1.3.", "multi_modal_projector.linear_2."),
    ("backbone.model.language_model.lm_head.", None),
    ("backbone.model.language_model.model.", "model.language_model."),
]
