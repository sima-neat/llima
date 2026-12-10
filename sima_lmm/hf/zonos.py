"""Compiler-side reader for the bundled ZONOS3-Mini TTS safetensors layout."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from sima_lmm.config.vlm_config import get_model_arch_gen
from sima_lmm.hf.zonos_int8 import ZonosInt8Weights
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel


@dataclass(frozen=True)
class Layer:
    mixer: str
    ffn: str


class ZonosCheckpoint:
    """Expose logical projection views while leaving the expert banks memory mapped."""

    def __init__(self, directory: Path):
        self.source = LocalHuggingFaceModel.create_from_directory(directory)
        self.config = self.source.config
        if (
            self.config.get("model_type") != "zonos3_mini"
            or self.config.get("architectures") != ["Zonos3MiniForTextToSpeech"]
            or "lm" not in self.config
        ):
            raise ValueError(
                "Expected the bundled ZONOS3-Mini-hf checkpoint with an lm config"
            )
        model_type = self.config["model_type"]
        _, self.architecture, _ = get_model_arch_gen(
            False, model_type, model_type, None
        )
        c = self.config["lm"]
        if c["n_layers"] < 1 or not 1 <= c["gdn_period"] <= c["n_layers"]:
            raise ValueError("Invalid ZONOS layer count or GDN period")
        if c["moe_topk"] != 2 or c["n_heads"] % c["n_kv_heads"]:
            raise ValueError("Invalid ZONOS routing or attention head counts")
        vocab = c["codebook_size"]
        if (c["eoa_id"], c["audio_pad_id"], c["text_rows"]) != (
            vocab,
            vocab + 1,
            c["text_vocab"] + 1,
        ):
            raise ValueError("Inconsistent ZONOS special IDs or embedding dimensions")
        names, counts = c["condition_names"], c["condition_bucket_counts"]
        if len(names) != len(set(names)) or len(names) != len(counts):
            raise ValueError("Inconsistent ZONOS condition tables")
        for name, count in zip(names, counts, strict=True):
            edges = c["condition_edges"].get(name, [])
            if len(edges) != count - 1 or any(a >= b for a, b in zip(edges, edges[1:])):
                raise ValueError(f"Invalid ZONOS bucket edges for {name}")
        silence = self.config["generation"]["silence_frame"]
        if len(silence) != c["n_codebooks"] or any(
            not 0 <= code < vocab for code in silence
        ):
            raise ValueError("Invalid ZONOS silence frame")
        codec = self.config["codec"]
        if (
            codec["residual_codebooks"] + 1 != c["n_codebooks"]
            or codec["codebook_size"] != vocab
        ):
            raise ValueError("Codec and backbone codebook configurations disagree")
        self.layers = [
            Layer(
                "gqa" if (i + 1) % c["gdn_period"] == 0 else "gdn",
                "dense" if i == 0 else "moe",
            )
            for i in range(c["n_layers"])
        ]
        self.shapes = {}
        self.views = {}
        self._build_layout()
        self._validate_tensors()

    def _build_layout(self):
        c = self.config["lm"]
        width, n, v = c["dim"], c["n_codebooks"], c["codebook_size"] + 2

        def add(name, *shape):
            self.shapes["lm." + name] = shape
            return "lm." + name

        add("out_norm.weight", width)
        add("block_attnres_queries", 2 * len(self.layers) + 1, width)
        add("speaker_projection.weight", width, c["speaker_embedding_dim"])
        add("speaker_projection.bias", width)
        head = add("multi_output.weight", n * v, width)
        for j in range(n):
            self.views[f"audio_head.{j}.weight"] = head, (slice(j * v, (j + 1) * v),)
        for j, size in enumerate([v] * n + [c["text_rows"]]):
            add(f"multi_embedder.embedders.{j}.weight", size, width)
        for i, size in enumerate(c["condition_bucket_counts"]):
            add(f"condition_embeddings.{i}.weight", size + 1, width)
        for i, layer in enumerate(self.layers):
            base = f"layers.{i}."
            add(base + "attention_norm.weight", width)
            add(base + "ffn_norm.weight", width)
            a = base + "attention."
            if layer.mixer == "gdn":
                h, d = c["gdn_heads"], c["gdn_head_dim"]
                inner = h * d
                packed = add(a + "in_proj.weight", 4 * inner + 2 * h, width)
                offset = 0
                for name, size in zip(
                    ("q", "k", "v", "z", "a", "b"),
                    (inner, inner, inner, inner, h, h),
                    strict=True,
                ):
                    self.views[a + name + "_proj.weight"] = (
                        packed,
                        (slice(offset, offset + size),),
                    )
                    offset += size
                add(a + "conv.weight", 3 * inner, 1, c["gdn_kernel"])
                add(a + "out_weight", d)
                add(a + "A_log", h)
                add(a + "dt_bias", h)
                add(a + "wo.weight", width, inner)
            else:
                h, d = c["n_heads"], c["head_dim"]
                add(a + "wq.weight", h * d, width)
                kv = add(a + "wkv.weight", 2, c["n_kv_heads"] * d, width)
                self.views[a + "k_proj.weight"] = kv, (0,)
                self.views[a + "v_proj.weight"] = kv, (1,)
                add(a + "gater.weight", h, width)
                add(a + "temp", 1, h, 1)
                add(a + "wo.weight", width, h * d)
            f = base + "feed_forward."
            if layer.ffn == "dense":
                packed = add(f + "w_in.weight", 2, c["ffn_hidden"], width)
                # The dense FFN applies SiLU to the second plane.
                self.views[f + "up_proj.weight"] = packed, (0,)
                self.views[f + "gate_proj.weight"] = packed, (1,)
                add(f + "w_out.weight", width, c["ffn_hidden"])
            else:
                e, h, latent = c["n_experts"], c["moe_hidden"], c["moe_routed_dim"]
                add(f + "latent_down.weight", latent, width)
                add(f + "latent_up.weight", width, latent)
                add(f + "router.router_linear.weight", e, width)
                add(f + "router.rmsnorm_eda.weight", width)
                add(f + "router.balancing_biases", e)
                packed = add(f + "experts.gate_up_proj", e, 2 * h, latent)
                down = add(f + "experts.down_proj", e, latent, h)
                for j in range(e):
                    expert = f + f"experts.{j}."
                    self.views[expert + "gate_proj.weight"] = packed, (j, slice(0, h))
                    self.views[expert + "up_proj.weight"] = packed, (j, slice(h, 2 * h))
                    self.views[expert + "down_proj.weight"] = down, (j,)

    def _validate_tensors(self):
        names = {key for key in self.source.weight_map if key.startswith("lm.")}
        if names != self.shapes.keys():
            missing = sorted(self.shapes.keys() - names)
            extra = sorted(names - self.shapes.keys())
            raise ValueError(
                f"Backbone tensors disagree with layer schedule: missing {missing}, unexpected {extra}"
            )
        for filename, path in self.source.weights.items():
            with safe_open(path, framework="pt") as weights:
                for name, shape in self.shapes.items():
                    if self.source.weight_map[name] != filename:
                        continue
                    tensor = weights.get_slice(name)
                    dtype = "F32" if name.endswith(".balancing_biases") else "BF16"
                    if (
                        tuple(tensor.get_shape()) != shape
                        or tensor.get_dtype() != dtype
                    ):
                        raise ValueError(
                            f"{name}: expected {shape} {dtype}, got {tensor.get_shape()} {tensor.get_dtype()}"
                        )

    def tensor(self, name: str) -> torch.Tensor:
        """Read one native checkpoint tensor or one unpacked logical projection."""
        key, indices = self.views.get(name, (name, ()))
        path = self.source.weights[self.source.weight_map[key]]
        with safe_open(path, framework="pt") as weights:
            return weights.get_tensor(key)[indices]


@dataclass
class ZonosPartSource:
    source: ZonosCheckpoint
    model_name: str
    sima_model_sdk_path: Path

    int8_weights: ZonosInt8Weights | None = None

    def get_hf_param(self, name: str) -> np.ndarray | tuple:
        if self.int8_weights is not None:
            quantized = self.int8_weights.projection(name)
            if quantized is not None:
                return quantized
        return self.source.tensor(name).float().numpy()

    def check_hf_param(self, name: str) -> bool:
        if name.startswith("codec."):
            return name in self.source.source.weight_map
        return name in self.source.views or name in self.source.shapes
