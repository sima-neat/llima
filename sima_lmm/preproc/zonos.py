"""Host prompt packing for ZONOS preset speakers, with compiler-side asset references."""

import bisect
from dataclasses import asdict, dataclass
import json
import math
from numbers import Integral
import re

from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from sima_lmm.hf.zonos import ZonosCheckpoint


@dataclass
class ZonosPrompt:
    rows: torch.Tensor
    embeddings: torch.Tensor  # before the backbone's initial RMSNorm
    silence_rows: torch.Tensor
    condition_ids: list[int]
    speaker: torch.Tensor

    def valid_rows(self, group_size: int = 128) -> torch.Tensor:
        if group_size < 1:
            raise ValueError("group_size must be positive")
        groups = (len(self.rows) + group_size - 1) // group_size
        return (torch.arange(groups * group_size) < len(self.rows)).reshape(
            groups, group_size
        )


class ZonosFrontend:
    def __init__(self, checkpoint: ZonosCheckpoint):
        self.checkpoint = checkpoint
        self.root = checkpoint.source.hf_cache
        self.lm = checkpoint.config["lm"]
        self.generation = checkpoint.config["generation"]
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.voices = json.loads((self.root / "voices.json").read_text())
        with safe_open(self.root / "voices.safetensors", framework="pt") as voices:
            for name in self.voices:
                vector = voices.get_slice(f"{name}.embedding")
                if (
                    vector.get_shape() != [self.lm["speaker_embedding_dim"]]
                    or vector.get_dtype() != "F32"
                ):
                    raise ValueError(f"Invalid speaker embedding for {name}")

    def _conditions(self, buckets: dict, values: dict) -> list[int]:
        c = self.lm
        names = c["condition_names"]
        unknown = (buckets.keys() | values.keys()) - set(names)
        if unknown:
            raise ValueError(f"Unknown ZONOS controls: {sorted(unknown)}")
        result = []
        for name, count in zip(names, c["condition_bucket_counts"], strict=True):
            bucket = buckets.get(name)
            if bucket is not None:
                if not isinstance(bucket, Integral) or not 0 <= bucket <= count:
                    raise ValueError(f"Invalid bucket for {name}: {bucket}")
            elif values.get(name) is not None:
                value = float(values[name])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {name} value")
                bucket = bisect.bisect_right(c["condition_edges"][name], value)
            else:
                bucket = count
            result.append(int(bucket))
        return result

    def prepare(
        self,
        text: str,
        voice: str,
        *,
        language: str,
        condition_buckets: dict | None = None,
        condition_values: dict | None = None,
        silence_frames: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> ZonosPrompt:
        """Pack written-out text, corresponding to upstream text_normalization=False."""
        c, g = self.lm, self.generation
        if language.strip().lower().replace("-", "_") not in g["languages"]:
            raise ValueError(f"Unsupported ZONOS language {language!r}")
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"Unsupported embedding precision {dtype}")
        name = next(
            (s for s in self.voices if s.casefold() == voice.strip().casefold()), None
        )
        if name is None:
            raise ValueError(f"Unknown ZONOS preset {voice!r}")
        with safe_open(self.root / "voices.safetensors", framework="pt") as voices:
            speaker = voices.get_tensor(f"{name}.embedding")
        n = c["n_codebooks"]
        ids = self.tokenizer.encode(re.sub(r"\s*[^\S ]\s*", " ", text)).ids
        controls = self._conditions(condition_buckets or {}, condition_values or {})
        silence = (
            g["silence_prefill_frames"] if silence_frames is None else silence_frames
        )
        if (
            not isinstance(silence, Integral)
            or not 0 <= silence <= g["silence_prefill_max_frames"]
        ):
            raise ValueError(f"Invalid silence frame count {silence}")
        first_text = 1 + len(controls)
        first_silence = first_text + len(ids)
        if first_silence + silence > c["max_seqlen"]:
            raise ValueError("ZONOS prompt exceeds the checkpoint context")
        rows = torch.full(
            (first_silence + silence, n + 1), c["audio_pad_id"], dtype=torch.int32
        )
        rows[:, n] = c["text_vocab"]
        rows[first_text:first_silence, n] = torch.tensor(ids, dtype=torch.int32)
        for book, code in enumerate(g["silence_frame"]):
            rows[first_silence + book :, book] = code
        # Preserve the checkpoint's accumulation order (audio slots, then text).
        embeddings = sum(
            F.embedding(
                rows[:, i],
                self.checkpoint.tensor(f"lm.multi_embedder.embedders.{i}.weight"),
            ).to(dtype)
            for i in range(n + 1)
        )
        weight = self.checkpoint.tensor("lm.speaker_projection.weight").to(dtype)
        bias = self.checkpoint.tensor("lm.speaker_projection.bias").to(dtype)
        embeddings[0] = F.linear(speaker.to(dtype), weight, bias)
        for i, bucket in enumerate(controls):
            embeddings[1 + i] = self.checkpoint.tensor(
                f"lm.condition_embeddings.{i}.weight"
            )[bucket].to(dtype)
        return ZonosPrompt(rows, embeddings, rows[first_silence:], controls, speaker)

    def manifest(self) -> dict:
        """Describe source assets relative to the HF snapshot for compiler consumers."""
        model = self.checkpoint
        vocab = self.lm["codebook_size"] + 2
        n = self.lm["n_codebooks"]
        return {
            "format_version": 1,
            "model_type": model.config["model_type"],
            "architecture": model.architecture,
            "layers": [asdict(layer) for layer in model.layers],
            "lm": self.lm,
            "codec": model.config["codec"],
            "generation": self.generation,
            "sampling_rate": model.config["sampling_rate"],
            "row_slots": [f"audio.{i}" for i in range(n)] + ["text"],
            "audio_head_offsets": [i * vocab for i in range(n + 1)],
            "assets": {
                "config": "config.json",
                "tokenizer": "tokenizer.json",
                "presets": "voices.json",
                "speaker_vectors": "voices.safetensors",
                "weight_files": sorted(model.source.weights),
            },
            "speakers": sorted(self.voices),
            "backbone_tensors": {
                key: {
                    "file": model.source.weight_map[key],
                    "shape": shape,
                    "dtype": "F32" if key.endswith(".balancing_biases") else "BF16",
                }
                for key, shape in sorted(model.shapes.items())
            },
            "projection_views": {
                name: {
                    "source": key,
                    "indices": [
                        [i.start, i.stop] if isinstance(i, slice) else i
                        for i in indices
                    ],
                }
                for name, (key, indices) in sorted(model.views.items())
            },
        }
