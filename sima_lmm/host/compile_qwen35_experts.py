"""Compile supplemental Qwen3.5-35B-A3B INT4 templates for an existing expert bank."""

import argparse
import json
import logging
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

import ml_dtypes
import numpy as np

from sima_lmm.model.base import BaseModel
from sima_lmm.model.model_graph import ModelGraph


def _weights(source: Path):
    """Match the bank's merged gate/up and down projection block sizes."""
    weights = {}
    for name, shape, block in (("gate_up_proj", (1024, 2048), 1024), ("down_proj", (2048, 512), 512)):
        raw = np.fromfile(source / f"{name}.bin", dtype="<u2")
        if raw.size != shape[0] * shape[1]:
            raise ValueError(f"{name} requires a BF16 matrix of shape {shape}")
        matrix = (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite {name} weights")
        for i, chunk in enumerate(np.split(matrix, shape[1] // block, axis=1)):
            scale = np.maximum(np.max(np.abs(chunk), axis=1) / 7, np.finfo(np.float32).tiny)
            packed = np.clip(np.rint(chunk / scale[:, None]), -7, 7).astype(ml_dtypes.int4)
            weights[f"{name}_chunk{i}.weight"] = (scale, packed)
    return weights


class _ExpertTemplate(BaseModel):
    """Each relocatable slot is rebound to a different expert at dispatch."""

    def get_hf_param(self, name):
        return self.weights[name]

    def check_hf_param(self, name):
        return name in self.weights

    def graph(self):
        prefill = self.slots == 8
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
            gate_up = g.add(*[
                g.linear(
                    prefix + f"gate_up_proj_chunk{i}",
                    g.slice(x, start=i * 1024, stop=(i + 1) * 1024, axis=3),
                    relocatable=True,
                )
                for i in range(2)
            ])
            gate = g.slice(gate_up, start=0, stop=512, axis=3)
            up = g.slice(gate_up, start=512, stop=1024, axis=3)
            activated = g.mul(g.activation(gate, "silu"), up)
            y = g.linear(prefix + "down_proj_chunk0", g.slice(activated, start=0, stop=512, axis=3),
                         relocatable=True)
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
            key = "scale." + prefix + name[6:] if name.startswith("scale.") else prefix + name
            actual = [dict(row, section=row["section"].replace(prefix, "", 1)) for row in layout.get(key, [])]
            if not rows or canonical(actual) != canonical(rows):
                raise ValueError(f"Incompatible expert record layout for {key}")


def compile_templates(source: Path, reference_reloc: Path, output: Path, *, packed_rows: int = 16):
    if packed_rows not in (8, 16):
        raise ValueError("Grouped prefill supports 8 or 16 rows per slot")
    weights = _weights(source)
    reference = json.loads(reference_reloc.read_text())
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        files = []
        for slots, name in ((2, "decode2.elf"), (4, "decode4.elf"), (8, f"prefill8x{packed_rows}.elf")):
            root = Path(temp) / str(slots)
            root.mkdir()
            model = _ExpertTemplate(cfg=None, model_name="qwen35_int4_expert", sima_path=root)
            model.slots = slots
            model.packed_rows = packed_rows
            model.weights = {f"experts.{i}.{k}": v for i in range(slots) for k, v in weights.items()}
            model.sima_model_sdk_path.mkdir(exist_ok=True)
            model.sima_mpk_path.mkdir(exist_ok=True)
            model.graph().save()
            model.gen_mpk_files(logging.INFO)
            reloc, = model.sima_mpk_path.glob("*_reloc.json")
            _validate_layout(json.loads(reloc.read_text()), reference, slots)
            archive, = model.sima_mpk_path.glob("*_mpk.tar.gz")
            with tarfile.open(archive) as mpk:
                elf, = [m for m in mpk if m.isfile() and m.name.endswith(".elf")]
                path = Path(temp) / name
                with mpk.extractfile(elf) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                files.append(path)
        # Publish only after all three graphs have passed relocation checks.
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
