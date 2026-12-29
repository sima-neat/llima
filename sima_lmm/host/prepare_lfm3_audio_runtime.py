"""Package audited LFM3 native executables and checkpoint/DSP lookup assets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers.audio_utils import mel_filter_bank

from sima_lmm.hf.lfm3_audio import Lfm3AudioCheckpoint
from sima_lmm.host.compile_lfm2_audio import _sha256
from sima_lmm.host.lfm3_audio_contract import load_supported_checkpoint, validate_configuration
from sima_lmm.host.prepare_lfm2_audio_runtime import prepare_runtime as prepare_audio_runtime
from sima_lmm.model.lfm3_audio_compiler import plan_lfm3_audio_components


# The format-version-1 processor replaces the root text-only template with ChatML plus BOS.
CHAT_TEMPLATE = (
    "{{- bos_token -}}{%- for message in messages -%}"
    "{{- '<|im_start|>' + message['role'] + '\\n' -}}"
    "{{- message['content'] -}}{{- '<|im_end|>\\n' -}}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
)


def fsq_codebook() -> np.ndarray:
    levels = np.array([8, 7, 6, 6], np.int32)
    basis = np.concatenate(([1], np.cumprod(levels[:-1])))
    half = levels // 2
    indices = np.arange(int(np.prod(levels)))[:, None]
    return ((indices // basis) % levels - half).astype(np.float32) / half.astype(np.float32)


def export_host_tables(checkpoint: Lfm3AudioCheckpoint, output: Path) -> dict:
    source, decoder = checkpoint.audio_source(), checkpoint.detokenizer_source()
    validate_configuration(checkpoint.config, decoder.config,
                           json.loads((checkpoint.directory / "generation_config.json").read_text()))
    output.mkdir(parents=True, exist_ok=True)
    assets = {}

    def save(name, tensor):
        path = output / f"{name}.bin"
        tensor.tofile(path)
        assets[name] = {"path": path.name, "shape": list(tensor.shape), "dtype": tensor.dtype.name,
                        "sha256": _sha256(path)}

    for name, weights, tensor in [
        ("text_embeddings", source, "lfm.model.embed_tokens.weight"),
        ("audio_embeddings", source, "codebook_embedding.weight"),
        ("mask_embedding", source, "mask_embedding"),
        ("window", decoder, "decoder.istft.window"),
        *[(f"depth_embeddings_{index}", source, f"depth_embeddings.{index}.embedding.weight") for index in range(12)],
    ]:
        save(name, weights.load_np_param(tensor))
    save("analysis_window", torch.hann_window(400, periodic=True).numpy())
    save("mel_filters", mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0.,
         max_frequency=8000., sampling_rate=16000, norm="slaney", mel_scale="slaney").astype(np.float32).T.copy())
    save("fsq_codes", fsq_codebook())
    return assets


def prepare_runtime(checkpoint_path: Path, build_path: Path) -> Path:
    return prepare_audio_runtime(checkpoint_path, build_path, checkpoint_loader=load_supported_checkpoint,
                                 planner=plan_lfm3_audio_components, table_exporter=export_host_tables,
                                 model_type="lfm3_audio", chat_template=CHAT_TEMPLATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("build_path", type=Path)
    args = parser.parse_args()
    print(prepare_runtime(args.model_path, args.build_path))


if __name__ == "__main__":
    main()
