"""A tiny random-weight checkpoint with the structure of an OpenFly (AeroBrain) checkpoint.

Config keys, tensor names and shape rules follow the published checkpoint; every dimension is
shrunk and every value is random or synthetic. Needs numpy only: the safetensors file is written
here, BF16 for the language model, vision tower and memory encoder and F32 for the expert and the
motion prior, as the published checkpoint stores them.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

PREFIX = "qwen3_5_with_expert."
SPECIAL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                  "<|history_token|>", "<|endoftext|>")
# A chat template of the same shape as Qwen3.5's for a system message and one user message of image and text.
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{% for part in message.content %}{% if part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ part.text }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
)
VLM = PREFIX + "vlm_backbone.model."
EXPERT = PREFIX + "expert."


def _bf16(x: np.ndarray) -> bytes:
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).tobytes()  # round to nearest even


def write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        array, dtype = tensors[name]
        blob = _bf16(array) if dtype == "BF16" else np.ascontiguousarray(array, np.float32).tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def write_tokenizer(path: Path) -> None:
    """A byte-level tokenizer: one token per byte (ids 0-255), the special tokens after them."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.pre_tokenizers import ByteLevel

    alphabet = ByteLevel.alphabet()
    vocab = {}
    for byte in range(256):
        vocab[sorted(alphabet)[byte]] = byte
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(list(SPECIAL_TOKENS))
    tokenizer.save(str(path))


def text_config(hidden: int, layers: int, intermediate: int, heads: int, kv_heads: int, head_dim: int,
                linear_heads: int, linear_dim: int, vocab: int) -> dict:
    return {
        "model_type": "qwen3_5_text", "hidden_size": hidden, "num_hidden_layers": layers,
        "intermediate_size": intermediate, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "head_dim": head_dim, "attn_output_gate": True, "attention_bias": False, "hidden_act": "silu",
        "full_attention_interval": 4,
        "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)],
        "linear_conv_kernel_dim": 4, "linear_num_key_heads": linear_heads, "linear_key_head_dim": linear_dim,
        "linear_num_value_heads": linear_heads, "linear_value_head_dim": linear_dim, "mamba_ssm_dtype": "float32",
        "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.25, "max_position_embeddings": 4096,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000, "rope_type": "default"},
        "tie_word_embeddings": True, "vocab_size": vocab, "mlp_only_layers": [],
    }


def build(directory: Path, *, seed: int = 0, layers: int = 4, environments: tuple[str, ...] = ("env_airsim_18", "env_gs_ecust"),
          prior_history_in: int = 60, **overrides) -> Path:
    """Write config.json, model.safetensors, chat_template.jinja and processor_config.json into directory."""
    rng = np.random.default_rng(seed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    vocab = 256 + len(SPECIAL_TOKENS)
    history_token = 256 + SPECIAL_TOKENS.index("<|history_token|>")
    d, de = 64, 32                       # backbone and expert widths
    head_dim, linear_heads, linear_dim = 32, 2, 16
    vision = {"model_type": "qwen3_5", "depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64,
              "hidden_act": "gelu_pytorch_tanh", "patch_size": 16, "temporal_patch_size": 2,
              "spatial_merge_size": 2, "num_position_embeddings": 16, "out_hidden_size": d, "in_channels": 3,
              "deepstack_visual_indexes": []}
    text = text_config(d, layers, 128, 2, 1, head_dim, linear_heads, linear_dim, vocab)
    expert = text_config(de, layers, 48, 1, 1, head_dim, linear_heads, linear_dim, vocab)
    K, H, E = 4, 12, len(environments)
    prior = {"components": K, "horizon": H, "environments": list(environments), "noise_scale": 0.25,
             "hidden_dims": [32, 16], "hidden_dim": 16, "state_dim": 4, "state_embed_dim": 8,
             "feature_source": "history_token_last_hidden", "condition_on_state": True,
             "head_settings": {"action_dim": 4, "arm": "token", "hidden_size": d, "history_steps": 12, "state_dim": 4},
             "max_abs_yaw": float(2 * np.pi), "max_normalized_length": 8.0, "temporal_rank": 3, "version": 5}
    config = {
        "architectures": ["OpenFLYModel"], "model_type": "openfly", "chunk_size": H, "action_dim": 4, "state_dim": 4,
        "hidden_size": d, "expert_hidden_size": de, "history_size": 0, "use_history": False, "use_mam_memory": True,
        "share_linear_attention_state": False, "use_action_prefix_conditioning": False,
        "history_token_id": history_token, "image_min_pixels": 32 * 32 * 4, "image_max_pixels": 64 * 64,
        "state_mode": "MIN_MAX", "action_normalization": "legacy_env", "rl_eval_compute_dtype": "float32",
        "mam_history_steps": 240, "mam_tau_action": 0.25, "mam_max_seg_steps": 40, "mam_min_gap": 4,
        "mam_nms_gap": 6, "mam_live_tail": True, "mam_m_max": 12, "mam_tokens_per_event": 6, "mam_num_heads": 4, "mam_num_layers": 1,
        "mam_prompt_text": "Recent flight memory:", "mam_prompt_token_ids": [1, 2, 3, 4],
        "vlm_config": {"model_type": "qwen3_5", "dtype": "bfloat16", "text_config": text, "vision_config": vision,
                       "image_token_id": 256 + SPECIAL_TOKENS.index("<|image_pad|>"), "video_token_id": 0,
                       "vision_start_token_id": 256 + SPECIAL_TOKENS.index("<|vision_start|>"),
                       "vision_end_token_id": 256 + SPECIAL_TOKENS.index("<|vision_end|>"), "tie_word_embeddings": True},
        "expert_config": expert, "motion_prior_config": prior, "vocab_size": vocab, "eos_token_id": 256 + SPECIAL_TOKENS.index("<|im_end|>"),
        "pad_token_id": 0,
    }
    config.update(overrides)

    tensors: dict[str, tuple[np.ndarray, str]] = {}

    def put(name, shape, dtype="BF16", scale=0.05):
        tensors[name] = (rng.standard_normal(shape).astype(np.float32) * scale, dtype)

    def ones(name, size, dtype="BF16"):
        tensors[name] = (1.0 + 0.05 * rng.standard_normal(size).astype(np.float32), dtype)

    def stack(base, cfg, dtype):
        w = cfg["hidden_size"]
        for i, kind in enumerate(cfg["layer_types"]):
            p = f"{base}layers.{i}."
            ones(p + "input_layernorm.weight", w, dtype)
            ones(p + "post_attention_layernorm.weight", w, dtype)
            for n, shape in (("gate_proj", (cfg["intermediate_size"], w)), ("up_proj", (cfg["intermediate_size"], w)),
                             ("down_proj", (w, cfg["intermediate_size"]))):
                put(p + f"mlp.{n}.weight", shape, dtype)
            if kind == "linear_attention":
                hk, dk = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
                hv, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
                conv = 2 * hk * dk + hv * dv
                q = p + "linear_attn."
                put(q + "in_proj_qkv.weight", (conv, w), dtype)
                put(q + "in_proj_z.weight", (hv * dv, w), dtype)
                put(q + "in_proj_a.weight", (hv, w), dtype)
                put(q + "in_proj_b.weight", (hv, w), dtype)
                tensors[q + "A_log"] = (np.log(rng.uniform(1, 16, hv)).astype(np.float32), dtype)
                put(q + "dt_bias", hv, dtype, 0.5)
                put(q + "conv1d.weight", (conv, 1, cfg["linear_conv_kernel_dim"]), dtype, 0.3)
                ones(q + "norm.weight", dv, dtype)
                put(q + "out_proj.weight", (w, hv * dv), dtype)
            else:
                h, kv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
                q = p + "self_attn."
                put(q + "q_proj.weight", (2 * h * hd, w), dtype)
                put(q + "k_proj.weight", (kv * hd, w), dtype)
                put(q + "v_proj.weight", (kv * hd, w), dtype)
                put(q + "o_proj.weight", (w, h * hd), dtype)
                ones(q + "q_norm.weight", hd, dtype)
                ones(q + "k_norm.weight", hd, dtype)

    # Backbone and vision (BF16 as stored).
    put(VLM + "language_model.embed_tokens.weight", (vocab, d), scale=0.5)
    ones(VLM + "language_model.norm.weight", d)
    stack(VLM + "language_model.", text, "BF16")
    v, hv_ = vision, vision["hidden_size"]
    put(VLM + "visual.patch_embed.proj.weight", (hv_, 3, v["temporal_patch_size"], v["patch_size"], v["patch_size"]))
    put(VLM + "visual.patch_embed.proj.bias", hv_)
    put(VLM + "visual.pos_embed.weight", (v["num_position_embeddings"], hv_), scale=0.5)
    for i in range(v["depth"]):
        p = VLM + f"visual.blocks.{i}."
        for n in ("norm1", "norm2"):
            ones(p + f"{n}.weight", hv_)
            put(p + f"{n}.bias", hv_)
        put(p + "attn.qkv.weight", (3 * hv_, hv_)); put(p + "attn.qkv.bias", 3 * hv_)
        put(p + "attn.proj.weight", (hv_, hv_)); put(p + "attn.proj.bias", hv_)
        put(p + "mlp.linear_fc1.weight", (v["intermediate_size"], hv_)); put(p + "mlp.linear_fc1.bias", v["intermediate_size"])
        put(p + "mlp.linear_fc2.weight", (hv_, v["intermediate_size"])); put(p + "mlp.linear_fc2.bias", hv_)
    merged = hv_ * v["spatial_merge_size"] ** 2
    ones(VLM + "visual.merger.norm.weight", hv_); put(VLM + "visual.merger.norm.bias", hv_)
    put(VLM + "visual.merger.linear_fc1.weight", (merged, merged)); put(VLM + "visual.merger.linear_fc1.bias", merged)
    put(VLM + "visual.merger.linear_fc2.weight", (d, merged)); put(VLM + "visual.merger.linear_fc2.bias", d)

    # Expert (F32 as stored), its I/O and the unused router head.
    stack(EXPERT, expert, "F32")
    ones(EXPERT + "norm.weight", de, "F32")
    for n, shape in (("state_proj", (de, 4)), ("action_in_proj", (de, 4)), ("action_out_proj", (4, de)),
                     ("action_time_mlp_in", (de, 2 * de)), ("action_time_mlp_out", (de, de))):
        put(EXPERT + f"{n}.weight", shape, "F32", 0.2)
        put(EXPERT + f"{n}.bias", shape[0], "F32")
    put(EXPERT + "router_head.classifier.weight", (3, de), "F32")
    put(EXPERT + "router_head.classifier.bias", 3, "F32")

    # Motion prior (F32): head and tables.
    mp, h1, h2, se, hh = "motion_prior.", 32, 16, 8, 16
    p = mp + "prediction_head."
    for n, shape in (("state_encoder.0", (se, 4)), ("history_encoder.0", (hh, prior_history_in)),
                     ("history_encoder.2", (hh, hh)), ("trunk.0", (h1, d + se + hh)), ("trunk.2", (h2, h1)),
                     ("classifier", (K, h2)), ("regressor", (8, h2))):
        put(p + f"{n}.weight", shape, "F32", 0.2)
        put(p + f"{n}.bias", shape[0], "F32")
    ones(p + "norm.weight", d, "F32"); put(p + "norm.bias", d, "F32")
    t = np.linspace(0, 1, H, dtype=np.float32)
    prior["max_std"], prior["min_std"] = 2.0, 0.05
    tensors[mp + "template_distance"] = (np.stack([t * (k + 1) for k in range(K)]), "F32")
    tensors[mp + "template_yaw"] = (np.stack([t * (k - 1.5) * 0.3 for k in range(K)]), "F32")
    tensors[mp + "template_z"] = (np.stack([t * 0.1 * (k % 2) for k in range(K)]), "F32")
    a = rng.standard_normal((K, 3 * H, 3 * H)).astype(np.float32) * 0.1
    tensors[mp + "noise_cholesky"] = (np.tril(a) + np.eye(3 * H, dtype=np.float32)[None], "F32")
    # The reference's own action bounds of these environments (x, y, z), as the checkpoint stores them.
    from sima_lmm.model.action.openfly import ACTION_STATISTICS

    low = np.asarray([ACTION_STATISTICS[e]["min"][:3] for e in environments], np.float32)
    high = np.asarray([ACTION_STATISTICS[e]["max"][:3] for e in environments], np.float32)
    tensors[mp + "action_min"], tensors[mp + "action_max"] = (low, "F32"), (high, "F32")
    tensors[mp + "length_scale"] = (rng.uniform(0.5, 2.0, E).astype(np.float32), "F32")
    tensors[mp + "logit_shift"] = (0.1 * rng.standard_normal(K).astype(np.float32), "F32")
    prior.update({"action_min": low.tolist(), "action_max": high.tolist(),
                  "length_scale": tensors[mp + "length_scale"][0].tolist(),
                  "logit_shift": tensors[mp + "logit_shift"][0].tolist()})

    # Memory encoder (BF16).
    me, m = "mam_memory_encoder.", config["mam_tokens_per_event"]
    put(me + "action_encoder.conv.0.weight", (d, 4, 3)); put(me + "action_encoder.conv.0.bias", d)
    put(me + "action_encoder.conv.2.weight", (d, d, 3)); put(me + "action_encoder.conv.2.bias", d)
    put(me + "action_encoder.head.weight", (d, d)); put(me + "action_encoder.head.bias", d)
    put(me + "action_encoder.age_embedding.weight", (16, d))
    put(me + "action_encoder.token_offsets", (m, d))
    ones(me + "action_encoder.query_norm.weight", d); put(me + "action_encoder.query_norm.bias", d)
    c = me + "cross_attn."
    put(c + "layers.0.attn.in_proj_weight", (3 * d, d)); put(c + "layers.0.attn.in_proj_bias", 3 * d)
    put(c + "layers.0.attn.out_proj.weight", (d, d)); put(c + "layers.0.attn.out_proj.bias", d)
    for n in ("q_norm", "kv_norm"):
        ones(c + f"layers.0.{n}.weight", d); put(c + f"layers.0.{n}.bias", d)
    ones(c + "layers.0.mlp.0.weight", d); put(c + "layers.0.mlp.0.bias", d)
    put(c + "layers.0.mlp.1.weight", (2 * d, d)); put(c + "layers.0.mlp.1.bias", 2 * d)
    put(c + "layers.0.mlp.4.weight", (d, 2 * d)); put(c + "layers.0.mlp.4.bias", d)
    ones(c + "out_norm.weight", d); put(c + "out_norm.bias", d)
    put(me + "empty_kv_token", (1, 1, d))

    write_safetensors(directory / "model.safetensors", tensors)
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    (directory / "chat_template.jinja").write_text(CHAT_TEMPLATE)
    write_tokenizer(directory / "tokenizer.json")
    (directory / "processor_config.json").write_text(json.dumps({"image_processor": {
        "image_processor_type": "Qwen2VLImageProcessor", "resample": 3, "rescale_factor": 1 / 255,
        "do_normalize": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "patch_size": 16,
        "merge_size": 2, "temporal_patch_size": 2}}))
    return directory

