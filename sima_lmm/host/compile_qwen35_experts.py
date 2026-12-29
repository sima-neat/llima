"""Compile supplemental Qwen3.5-35B-A3B INT4 templates for an existing expert bank."""

import argparse
import json
import logging
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from sima_lmm.model.base import BaseModel
from sima_lmm.model.language_moe_streamed_model import expert_param_base, expert_weights
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.model.qwen35_expert import split_mlp, split_projections


def _weights(source: Path):
    """Match the bank's merged gate/up and down projection block sizes."""
    weights = {}
    for name, shape in (("gate_up_proj", (1024, 2048)), ("down_proj", (2048, 512))):
        raw = np.fromfile(source / f"{name}.bin", dtype="<u2")
        if raw.size != shape[0] * shape[1]:
            raise ValueError(f"{name} requires a BF16 matrix of shape {shape}")
        weights[name] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return split_projections(weights)


class _ExpertTemplate(BaseModel):
    """Each relocatable slot is rebound to a different expert at dispatch."""

    def graph(self):
        prefill = self.packed_rows > 0
        tokens = 128 if prefill else 1
        spec = {"norm_hidden": (1, 1, tokens, 2048), "acc": (1, 1, tokens, 2048)}
        if prefill:
            rows = self.slots * self.packed_rows
            spec.update(selector=(1, 1, rows, tokens), scale=(1, 1, rows, 1))
        else:
            spec.update({f"weight_{i}": (1, 1, 1, 1) for i in range(self.slots)})
        g = ModelGraph(self, spec, False)
        hidden, acc = g.inputs["norm_hidden"], g.inputs["acc"]
        if prefill:
            hidden = g.matmul(g.inputs["selector"], hidden)
        else:
            # The decode projection requires two rows. Only the first contributes.
            hidden = g.concat([hidden, g.constant(np.zeros((1, 1, 1, 2048), np.float32))], axis=2)
        results = []
        for slot in range(self.slots):
            start = slot * self.packed_rows
            x = g.slice(hidden, start=start, stop=start + self.packed_rows, axis=2) if prefill else hidden
            prefix = f"experts.{slot}."
            y = split_mlp(g, x, prefix, self.weights)
            if prefill:
                results.append(y)
            else:
                acc = g.add(acc, g.mul(g.slice(y, start=0, stop=1, axis=2), g.inputs[f"weight_{slot}"]))
        if prefill:
            # Weight compact rows first, then scatter once for all eight jobs.
            scaled = g.mul(g.concat(results, axis=2), g.inputs["scale"])
            acc = g.add(acc, g.matmul(g.inputs["selector"], scaled, transpose_a=True))
        g.finish([acc])
        return g


def _validate_layout(layout, reference, slots):
    """Every slot must accept the same relocation records as the single-expert template."""
    def canonical(rows):
        return sorted(rows, key=lambda row: (row["section"], row["dram_start"], row["channel_range"]))

    if not reference or len(layout) != len(reference) * slots:
        raise ValueError("Unexpected number of expert relocation ports")
    for slot in range(slots):
        prefix = f"experts.{slot}."
        for name, rows in reference.items():
            # llima-compile names the source layer and expert; original templates used bare names.
            weight = name.removeprefix("scale.")
            suffix = ".".join(weight.split(".")[-2:])
            base = weight.removesuffix(suffix)
            key = ("scale." if name.startswith("scale.") else "") + prefix + suffix
            actual = [dict(row, section=row["section"].replace(prefix, base, 1)) for row in layout.get(key, [])]
            if not rows or canonical(actual) != canonical(rows):
                raise ValueError(f"Incompatible expert record layout for {key}")


def compile_grouped_package(model, *, resume=False):
    """Emit the grouped MPKs next to llima-compile's normal language units."""
    prefix = model.language_model_name
    output = model.sima_mpk_path
    ref = output / f"{prefix}_n1_moe_expert_template_stage1_mla_reloc.json"
    base = expert_param_base(model.hf_model.language_model_param_base_name, 0, 0)
    weights = split_projections(expert_weights(model.get_hf_param, base, padded=True))
    _compile(weights, ref, output, packed_rows=16, language_prefix=prefix, resume=resume)


def compile_templates(source: Path, reference_reloc: Path, output: Path, *, packed_rows: int = 16):
    """Keep the standalone BF16 matrix input for existing external build scripts."""
    _compile(_weights(source), reference_reloc, output, packed_rows=packed_rows)


def _compile(weights, reference_reloc, output, *, packed_rows, language_prefix=None, resume=False):
    if packed_rows not in (8, 16):
        raise ValueError("Grouped prefill supports 8 or 16 rows per slot")
    reference = json.loads(reference_reloc.read_text())
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        files = []
        for slots, rows in ((2, 0), (4, 0), (8, 0), (8, packed_rows)):
            name = f"prefill8x{rows}.elf" if rows else f"decode{slots}.elf"
            root = Path(temp) / name.removesuffix(".elf")
            root.mkdir()
            unit = f"{language_prefix}_moe_{root.name}" if language_prefix else "qwen35_int4_expert"
            if resume and (output / f"{unit}_mpk.tar.gz").is_file():
                saved = output / f"{unit}_stage1_mla_reloc.json"
                _validate_layout(json.loads(saved.read_text()), reference, slots)
                continue
            model = _ExpertTemplate(cfg=None, model_name=unit, sima_path=root)
            model.slots = slots
            model.packed_rows = rows
            model.weights = weights
            model.sima_model_sdk_path.mkdir(exist_ok=True)
            model.sima_mpk_path.mkdir(exist_ok=True)
            model.graph().save()
            model.gen_mpk_files(logging.INFO)
            reloc, = model.sima_mpk_path.glob("*_reloc.json")
            _validate_layout(json.loads(reloc.read_text()), reference, slots)
            archive, = model.sima_mpk_path.glob("*_mpk.tar.gz")
            if language_prefix:
                files.extend([archive, reloc])
                continue
            with tarfile.open(archive) as mpk:
                elf, = [m for m in mpk if m.isfile() and m.name.endswith(".elf")]
                path = Path(temp) / name
                with mpk.extractfile(elf) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                files.append(path)
        # Publish only after all graphs have passed relocation checks.
        for path in files:
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-dir", required=True, type=Path, help="BF16 gate_up_proj.bin and down_proj.bin")
    parser.add_argument("--reference-reloc", required=True, type=Path, help="Single-expert INT4 relocation JSON")
    parser.add_argument("--output", required=True, type=Path, help="Supplemental kernel directory")
    parser.add_argument("--packed-rows", type=int, choices=(8, 16), default=16)
    args = parser.parse_args()
    compile_templates(args.expert_dir, args.reference_reloc, args.output, packed_rows=args.packed_rows)
