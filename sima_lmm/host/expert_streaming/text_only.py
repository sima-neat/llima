"""Text-only view of a Qwen3.5-MoE VLM checkpoint for llima's language-model path.

The view directory holds a config.json whose top level is the checkpoint's text_config, and
symlinks to every other file (weights, index, tokenizer, chat template). Vision weights stay in the
shards; nothing reads them.

mRoPE: for text tokens all three position components (t, h, w) are equal, so interleaved mRoPE
gives every frequency the same angle pos * inv_freq[i] as standard RoPE. The view therefore drops
mrope_section / mrope_interleaved and keeps rope_theta and partial_rotary_factor.

A pre-quantized checkpoint's quantization_config (compressed-tensors) is kept, so the view's weights
load as the checkpoint's (hf_transformer.LocalHuggingFaceModel.dequantizes_prequantized).
"""

import argparse
import json
import os
from pathlib import Path


def make_text_only_view(src: Path, dst: Path) -> dict:
    """Write the view of src into dst; returns its config."""
    src = Path(src).resolve()
    cfg = json.loads((src / "config.json").read_text())
    if "text_config" not in cfg or cfg["text_config"].get("model_type") != "qwen3_5_moe_text":
        raise ValueError(f"{src} is not a Qwen3.5-MoE VLM checkpoint")
    text = dict(cfg["text_config"])
    text["architectures"] = ["Qwen3_5MoeForCausalLM"]
    text["tie_word_embeddings"] = cfg.get("tie_word_embeddings", False)
    rope = dict(text.get("rope_parameters", {}))
    rope.pop("mrope_section", None)
    rope.pop("mrope_interleaved", None)
    text["rope_parameters"] = rope
    if "quantization_config" in cfg:
        text["quantization_config"] = cfg["quantization_config"]
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == "config.json" or f.name.startswith("."):
            continue
        link = dst / f.name
        if not link.exists():
            os.symlink(os.path.relpath(f, dst), link)
    (dst / "config.json").write_text(json.dumps(text, indent=2) + "\n")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path, help="Qwen3.5-MoE VLM checkpoint directory")
    parser.add_argument("output", type=Path, help="View directory to create")
    args = parser.parse_args()
    text = make_text_only_view(args.checkpoint, args.output)
    print(f"wrote {args.output}: model_type={text['model_type']}")


if __name__ == "__main__":
    main()
