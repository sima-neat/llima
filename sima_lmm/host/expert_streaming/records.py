"""Generate streamed-MoE expert records for the relocatable expert templates.

The compiler emits a reloc map for each expert template (``*_moe_expert_template*.json``): for
every relocatable weight and its scale it lists the reloc section and the DRAM rows each (input,
output) channel range occupies inside that section. Every routed expert has the template's
shapes, so each expert's weights are quantized exactly like the template's (the LoRA reloc path:
``quantize_lora_weight`` + ``populate_numpy``) and written into the same section layout.

One record per (layer, expert) serves every token width ("shared records"): the decode (n1)
record holds the weights and the n1 scales, and the scales of every other width follow it, each
section 4 KiB aligned. This needs the wider templates to lay out their weight sections like the
decode one; that is checked for every record. Split INT4 uses one set of scales for all widths
after checking that the complete relocation maps agree.

Outputs:
    <card_out>/n<N>/index.json  per token width: record size, that width's sections (name, offset,
                                size) in reloc order. The card reads only these (and the gates and
                                hot list beside them) from the package's expert_files.
    <card_out>/expert_hotlist.txt
                                the model's shipped cache preload hot list (hotlist).
    <card_out>/n1/record_crc32.bin
                                zlib CRC-32 of every record, uint32 little-endian, layer-major
                                (expert_streaming.debug.verify_crc).
    <host_out>/<layer>/<expert>.bin
                                the records, for the host expert server (llima-pcie-expert-server)
                                of the PCIe source.
    <card_records>/layer_<L>.bin
                                the records of each layer back to back, expert e at e x record_size
                                (the same bytes as the host tree), for the NVMe source on the card
                                (expert_streaming.nvme.records_dir).

At least one of the two record outputs is written; each is optional.

Reloc order is the sorted section-name order, which is the order MLA-RT expects reloc ports in.
"""

import argparse
import json
import multiprocessing
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mlc.compiler.arch_constants import ARCH_CONSTS

from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.host.compile_lora_adapter import (
    dense_matrix_to_conv_weight,
    populate_numpy,
    quantize_lora_weight,
)
from sima_lmm.host.expert_streaming.hotlist import install_hot_list
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.language_moe_streamed_model import (
    EXPERT_PROJECTIONS,
    PADDED_EXPERT_PROJECTIONS,
    TEMPLATE_EXPERT_IDX,
    TEMPLATE_LAYER_IDX,
    expert_param_base,
    expert_weights,
)
from sima_lmm.model.qwen35_expert import CHUNKS, quantize_chunk, split_projections
from sima_lmm.utils import round_up_to

# Record sections start on 4 KiB boundaries: O_DIRECT reads and DMA-BUF offsets both need it.
SECTION_ALIGNMENT = 4096


@dataclass(frozen=True)
class SectionSpec:
    """One reloc section of the expert template."""

    name: str
    size: int            # bytes, from the reloc map's DRAM extent
    offset: int          # byte offset inside an expert record
    key: str             # reloc map key (weight name, or "scale." + weight name)
    projection: str      # gate_proj / up_proj / down_proj
    is_scale: bool


def find_template_widths(compile_out: Path) -> list[int]:
    """Token widths of the expert templates the compiler wrote reloc maps for."""
    widths = sorted({
        int(m.group(1)) for p in compile_out.rglob("*_moe_expert_template_stage1_mla_reloc.json")
        if (m := re.search(r"_n(\d+)_moe_expert_template_stage1_mla_reloc\.json$", p.name))
    })
    if 1 not in widths:
        raise ValueError(f"No n1 expert-template reloc map under {compile_out}; found widths {widths}")
    return widths


def find_template_precision(compile_out: Path) -> FileGenPrecision:
    """Weight precision the expert templates were compiled with (the package's precision.json)."""
    files = sorted(compile_out.rglob("precision.json"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one precision.json under {compile_out}, got {files}")
    precisions = {e["precision"] for e in json.loads(files[0].read_text()) if e["part"].endswith("_expert_template")}
    if len(precisions) != 1:
        raise ValueError(f"{files[0]}: expected one expert-template precision, got {sorted(precisions)}")
    return FileGenPrecision(precisions.pop())


def find_template_map(compile_out: Path, num_tokens: int) -> Path:
    """Reloc map the compiler wrote for the expert template of one token width."""
    maps = sorted(compile_out.rglob(f"*_n{num_tokens}_moe_expert_template_stage1_mla_reloc.json"))
    if len(maps) != 1:
        raise FileNotFoundError(
            f"Expected one n{num_tokens} expert-template reloc map under {compile_out}, got {maps}"
        )
    return maps[0]


def _section_extents(weight_map: dict) -> dict[str, tuple[str, int]]:
    """Map each reloc key to (section name, byte size)."""
    extents = {}
    for key, entries in weight_map.items():
        sections = {e["section"] for e in entries}
        if len(sections) != 1:
            raise ValueError(f"{key}: expected one reloc section, got {sorted(sections)}")
        size = max(e["dram_start"] + e["dram_size"] for e in entries)
        if size % ARCH_CONSTS.num_bytes_per_row:
            raise ValueError(f"{key}: reloc size {size} is not a whole number of MLA rows")
        extents[key] = (sections.pop(), size)
    return extents


def layout_from_map(weight_map: dict, template_base: str) -> list[SectionSpec]:
    """Record layout: sections in reloc (sorted name) order, each 4 KiB aligned."""
    extents = _section_extents(weight_map)
    specs = []
    offset = 0
    for key, (section, size) in sorted(extents.items(), key=lambda kv: kv[1][0]):
        weight_name = key.removeprefix("scale.")
        projection = weight_name.removeprefix(f"{template_base}.").removesuffix(".weight")
        if projection not in EXPERT_PROJECTIONS + PADDED_EXPERT_PROJECTIONS + CHUNKS:
            raise ValueError(f"Unexpected relocatable weight {weight_name} in the expert template")
        specs.append(SectionSpec(section, size, offset, key, projection, key.startswith("scale.")))
        offset += round_up_to(size, SECTION_ALIGNMENT)
    if any(spec.projection in CHUNKS for spec in specs):
        expected = {(name, scale) for name in CHUNKS for scale in (True, False)}
        if {(spec.projection, spec.is_scale) for spec in specs} != expected or len(specs) != len(expected):
            raise ValueError("Expected three split INT4 projections and their scales")
    return specs


def record_size(specs: list[SectionSpec]) -> int:
    last = specs[-1]
    return last.offset + round_up_to(last.size, SECTION_ALIGNMENT)


def build_record(
    weights: dict[str, np.ndarray], weight_map: dict, specs: list[SectionSpec],
    precision: FileGenPrecision,
) -> np.ndarray:
    """One expert's record: every reloc section populated in the template's MLA layout."""
    record = np.zeros(record_size(specs), dtype=np.int8)
    by_projection = {}
    for spec in specs:
        by_projection.setdefault(spec.projection, {})[spec.is_scale] = spec
    split = any(name in CHUNKS for name in by_projection)
    if split:
        if precision != FileGenPrecision.A_BF16_W_INT4:
            raise ValueError("Split Qwen3.5 records require INT4 expert templates")
        weights = split_projections(weights)
    for projection, pair in by_projection.items():
        if split:
            qs, matrix = quantize_chunk(weights[projection])
            qw = dense_matrix_to_conv_weight(matrix)
        else:
            qw, qs = quantize_lora_weight(dense_matrix_to_conv_weight(weights[projection]), precision)
        for is_scale, value, value_precision in (
            (False, qw, precision), (True, qs, FileGenPrecision.BF16)
        ):
            spec = pair[is_scale]
            rows = np.zeros(
                (spec.size // ARCH_CONSTS.num_bytes_per_row, ARCH_CONSTS.num_bytes_per_row),
                dtype=np.int8,
            )
            populate_numpy(rows, weight_map[spec.key], value, value_precision, is_scale=is_scale)
            record[spec.offset:spec.offset + spec.size] = rows.reshape(-1)
    return record


def _expert_weights(
    hf: LocalHuggingFaceModel, base_name: str, layer: int, expert: int, padded: bool = False
) -> dict[str, np.ndarray]:
    """The expert's weights in the template's layout (padded: pad_mlp_projections)."""
    # load_np_param also slices fused expert tensors (Qwen3.5-MoE, Gemma 4).
    return expert_weights(hf.load_np_param, expert_param_base(base_name, layer, expert), padded)


def is_padded_layout(specs: list[SectionSpec]) -> bool:
    """Whether the template uses the pad_mlp_projections layout (a fused gate_up section)."""
    return any(spec.projection == "gate_up_proj" or spec.projection in CHUNKS for spec in specs)


@dataclass(frozen=True)
class TemplateLayout:
    """One token width's expert template: its reloc map and record sections."""

    num_tokens: int
    weight_map: dict
    specs: list[SectionSpec]


def shared_layout(layouts: dict[int, TemplateLayout]) -> tuple[int, dict[int, list[int]]]:
    """Shared record size and, per width, the record offset of each of its sections.

    The decode (n1) sections keep their offsets; every other width maps its weight sections onto
    the decode ones (same weight, same size) and appends its scale sections, 4 KiB aligned.
    """
    if 1 not in layouts:
        raise ValueError("Shared expert records need the decode (n1) expert template")
    decode = layouts[1].specs
    size = record_size(decode)
    offsets = {1: [spec.offset for spec in decode]}
    # Split INT4 templates use identical filter and scale maps, so one packed
    # record can serve every token width without duplicating scales.
    if any(spec.projection in CHUNKS for spec in decode):
        def canonical(layout):
            return {key: sorted(rows, key=lambda row: row["dram_start"])
                    for key, rows in layout.weight_map.items()}

        reference = canonical(layouts[1])
        for width, layout in layouts.items():
            if layout.specs != decode or canonical(layout) != reference:
                raise ValueError(f"n{width} split INT4 relocation map differs from n1")
            offsets[width] = offsets[1]
        return size, offsets
    decode_weights = {spec.key: spec for spec in decode if not spec.is_scale}
    for width, layout in sorted(layouts.items()):
        if width == 1:
            continue
        width_offsets = []
        for spec in layout.specs:
            if spec.is_scale:
                width_offsets.append(size)
                size += round_up_to(spec.size, SECTION_ALIGNMENT)
                continue
            match = decode_weights.get(spec.key)
            if match is None or match.size != spec.size:
                raise ValueError(
                    f"n{width} expert template weight {spec.key} does not match the n1 template; "
                    "records need one weight layout for every token width"
                )
            width_offsets.append(match.offset)
        offsets[width] = width_offsets
    return size, offsets


def build_shared_record(
    weights: dict[int, dict[str, np.ndarray]], layouts: dict[int, TemplateLayout],
    size: int, offsets: dict[int, list[int]], precision: FileGenPrecision,
) -> np.ndarray:
    """One expert's shared record (see shared_layout); weights per width in its layout."""
    shared = np.zeros(size, dtype=np.int8)
    decode = build_record(weights[1], layouts[1].weight_map, layouts[1].specs, precision)
    shared[:decode.size] = decode
    for width, layout in layouts.items():
        if width == 1:
            continue
        record = build_record(weights[width], layout.weight_map, layout.specs, precision)
        for spec, offset in zip(layout.specs, offsets[width], strict=True):
            section = record[spec.offset:spec.offset + spec.size]
            if spec.is_scale:
                shared[offset:offset + spec.size] = section
            elif not np.array_equal(shared[offset:offset + spec.size], section):
                raise ValueError(
                    f"n{width} expert weights {spec.key} differ from the n1 record; records need "
                    "one weight layout for every token width"
                )
    return shared


def layer_file_name(layer: int) -> str:
    """Name of a layer's record file in the card records directory."""
    return f"layer_{layer}.bin"


def _write_layer(args) -> tuple[int, list[int]]:
    model_dir, host_out, card_records, layer, num_experts, layouts, size, offsets, precision = args
    hf = LocalHuggingFaceModel.create_from_directory(model_dir)
    base_name = hf.language_model_param_base_name

    split = any(spec.projection in CHUNKS for spec in layouts[1].specs)

    def build(expert: int) -> bytes:
        if split:
            weights = _expert_weights(hf, base_name, layer, expert, padded=True)
            return build_record(weights, layouts[1].weight_map, layouts[1].specs, precision).tobytes()
        weights = {
            width: _expert_weights(hf, base_name, layer, expert, is_padded_layout(layout.specs))
            for width, layout in layouts.items()
        }
        return build_shared_record(weights, layouts, size, offsets, precision).tobytes()

    host_dir = Path(host_out) if host_out else None
    card_dir = Path(card_records) if card_records else None
    return layer, write_layer_records(host_dir, card_dir, layer, num_experts, build)


def write_layer_records(
    host_out: Path | None, card_records: Path | None, layer: int, num_experts: int,
    build: Callable[[int], bytes],
) -> list[int]:
    """Write one layer's records; return the CRC-32 of each.

    Args:
        host_out: Host record tree, or None; the records go to <host_out>/<layer>/<expert>.bin.
        card_records: Card records directory, or None; the records go back to back, in expert
            order, to <card_records>/layer_<layer>.bin.
        layer: Layer index.
        num_experts: Experts of the layer.
        build: Returns the record bytes of an expert.

    Every file is written under a temporary name and renamed when complete.
    """
    if host_out is None and card_records is None:
        raise ValueError("write_layer_records needs a host tree or a card records directory")
    layer_dir = None
    if host_out is not None:
        layer_dir = host_out / str(layer)
        layer_dir.mkdir(parents=True, exist_ok=True)
    layer_file = None
    if card_records is not None:
        card_records.mkdir(parents=True, exist_ok=True)
        layer_path = card_records / layer_file_name(layer)
        layer_tmp = layer_path.with_suffix(".bin.partial")
        layer_file = layer_tmp.open("wb")
    crcs = []
    try:
        for expert in range(num_experts):
            record = build(expert)
            if layer_dir is not None:
                path = layer_dir / f"{expert}.bin"
                tmp = path.with_suffix(".bin.partial")
                tmp.write_bytes(record)
                tmp.replace(path)
            if layer_file is not None:
                layer_file.write(record)
            crcs.append(zlib.crc32(record))
    finally:
        if layer_file is not None:
            layer_file.close()
    if layer_file is not None:
        layer_tmp.replace(layer_path)
    return crcs


def generate(
    model_dir: Path, compile_out: Path, card_out: Path, host_out: Path | None,
    precision: FileGenPrecision, jobs: int, widths: list[int], layers: list[int] | None = None,
    card_records: Path | None = None,
) -> dict[int, dict]:
    """Write the card indexes, the hot list and the records, as a host tree and/or card layer files.

    Args:
        model_dir: HF checkpoint directory.
        compile_out: llima-compile output with the expert templates.
        card_out: Package directory of the record indexes.
        host_out: Record tree for the host expert server (None: not written).
        precision: Expert weight precision.
        jobs: Layers written in parallel.
        widths: Token widths of the compiled expert templates.
        layers: Only these layers (default: all).
        card_records: Directory of the per-layer record files for the card's NVMe (None: not
            written).

    Returns:
        The record index of each width.
    """
    if host_out is None and card_records is None:
        raise ValueError("Expert records need a host tree (host_out) or card layer files (card_records)")
    hf = LocalHuggingFaceModel.create_from_directory(model_dir)
    # VLM checkpoints (Gemma 4) keep the language model's settings under text_config.
    cfg = hf.config.get("text_config", hf.config)
    num_layers, num_experts = cfg["num_hidden_layers"], cfg["num_experts"]
    base_name = hf.language_model_param_base_name
    template_base = expert_param_base(base_name, TEMPLATE_LAYER_IDX, TEMPLATE_EXPERT_IDX)

    layouts, maps = {}, {}
    for width in widths:
        maps[width] = find_template_map(compile_out, width)
        weight_map = json.loads(maps[width].read_text())
        layouts[width] = TemplateLayout(width, weight_map, layout_from_map(weight_map, template_base))
    size, offsets = shared_layout(layouts)

    layers = list(range(num_layers)) if layers is None else layers
    work = [
        (str(model_dir), str(host_out) if host_out else None, str(card_records) if card_records else None, L,
         num_experts, layouts, size, offsets, precision)
        for L in layers
    ]
    crc_table = np.zeros((num_layers, num_experts), dtype="<u4")
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for layer, crcs in pool.imap_unordered(_write_layer, work):
            crc_table[layer] = crcs
            print(f"layer {layer}: {num_experts} records of {size} bytes", flush=True)

    indexes = {}
    for width, layout in layouts.items():
        index = {
            "format": "sima-llima-expert-records/1",
            "source_model": Path(model_dir).name,
            "precision": precision.value,
            "num_layers": num_layers,
            "num_experts": num_experts,
            "num_tokens": width,
            "record_size": size,
            "section_alignment": SECTION_ALIGNMENT,
            "template_map": maps[width].name,
            "template_weight_base": template_base,
            "sections": [
                {"name": spec.name, "offset": offset, "size": spec.size, "key": spec.key,
                 "projection": spec.projection, "is_scale": spec.is_scale}
                for spec, offset in zip(layout.specs, offsets[width], strict=True)
            ],
        }
        width_dir = Path(card_out) / f"n{width}"
        width_dir.mkdir(parents=True, exist_ok=True)
        (width_dir / "index.json").write_text(json.dumps(index, indent=2))
        indexes[width] = index
    if layers == list(range(num_layers)):
        crc_table.tofile(Path(card_out) / "n1" / "record_crc32.bin")
    hot_list = install_hot_list(cfg, card_out)
    print(f"hot list: {hot_list}" if hot_list else
          f"no shipped hot list for {cfg.get('model_type')}: the cache is not preloaded", flush=True)
    return indexes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_path", type=Path, help="HF checkpoint directory")
    parser.add_argument("compile_out", type=Path, help="llima-compile output with the expert templates")
    parser.add_argument("--host-out", type=Path, default=None,
                        help="Record tree for the host expert server of the PCIe source "
                             "(<layer>/<expert>.bin)")
    parser.add_argument("--card-out", type=Path, default=None,
                        help="Record indexes for the package (default <compile_out>/sima_files/expert_files)")
    parser.add_argument("--card-records", type=Path, default=None,
                        help="Per-layer record files (layer_<L>.bin) for the NVMe source on the card")
    parser.add_argument("--num_tokens", type=int, nargs="+", default=None,
                        help="Token widths of the expert templates (default: every compiled width)")
    parser.add_argument("--precision", default=None,
                        choices=[FileGenPrecision.A_BF16_W_INT4.value, FileGenPrecision.A_BF16_W_INT8.value],
                        help="Expert weight precision (default: the templates' precision in the package)")
    parser.add_argument("-j", "--jobs", type=int, default=1)
    parser.add_argument("--layers", type=int, nargs="*", help="Only these layers (default: all)")
    args = parser.parse_args()
    if args.host_out is None and args.card_records is None:
        parser.error("give --host-out (PCIe source), --card-records (NVMe source) or both")
    card_out = args.card_out or args.compile_out / "sima_files" / "expert_files"
    precision = find_template_precision(args.compile_out)
    if args.precision is not None and FileGenPrecision(args.precision) != precision:
        parser.error(f"--precision {args.precision}: the expert templates were compiled {precision.value}")
    generate(args.model_path, args.compile_out, card_out, args.host_out, precision, args.jobs,
             args.num_tokens or find_template_widths(args.compile_out), args.layers,
             args.card_records)


if __name__ == "__main__":
    main()
