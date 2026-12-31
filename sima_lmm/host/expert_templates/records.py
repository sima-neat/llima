"""Write the expert records of a MoE package with relocatable expert templates.

The compiler emits a reloc map for each expert template (``*_moe_expert_template*.json``): for
every relocatable weight, its scale and its bias (if any) it lists the reloc section and the DRAM
rows each (input, output) channel range occupies inside that section. Every routed expert has the
template's shapes, so each expert's weights are quantized exactly like the template's (the LoRA
reloc path: ``quantize_lora_weight`` + ``populate_numpy``) and written into the same section layout.

One record per (layer, expert) serves every token width ("shared records"): the decode (n1)
record holds the weights and the n1 scales and biases, and the scales and biases of every other
width follow it, each section 4 KiB aligned. This needs the wider templates to lay out their weight
sections like the decode one; that is checked for every record.

Outputs, in the package's expert_files directory (llima-compile writes them for resident records):
    n<N>/index.json     per token width: record size, that width's sections (name, offset, size)
                        in reloc order, and the template's LoRA sections (adapter_sections), which
                        LoRA adapters fill per (layer, expert) instead of the records.
    layer_<L>.bin       the records of layer L back to back, expert e at e x record_size. The
                        runtime reads them into MLA memory at load.
    n1/record_crc32.bin zlib CRC-32 of every record, uint32 little-endian, layer-major (the streamed
                        runtime's expert_streaming.debug.verify_crc).
    expert_hotlist.txt  the model's shipped cache preload hot list, for streamed models (hotlist).

Streamed packages (MixtureOfExpertsConfig.streamed_experts) keep their records outside the package;
``llima-expert-records`` (main) writes the indexes into the package and the records to one or both
of the expert sources:
    <host_out>/<layer>/<expert>.bin
                        the record tree of the host expert server (llima-pcie-expert-server) of the
                        PCIe source.
    <card_records>/layer_<L>.bin
                        the layer files above (the same bytes as the host tree), for the NVMe source
                        on the card (expert_streaming.nvme.records_dir).

Reloc order is the sorted section-name order, which is the order MLA-RT expects reloc ports in.
"""

import argparse
import dataclasses
import json
import multiprocessing
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from afe.ir.net import AwesomeNet
from mlc.compiler.arch_constants import ARCH_CONSTS

from sima_lmm.config.vlm_config import MixtureOfExpertsConfig
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.host.compile_lora_adapter import (
    dense_matrix_to_conv_weight,
    populate_bias_numpy,
    populate_numpy,
    quantize_lora_weight,
)
from sima_lmm.host.expert_streaming.hotlist import install_hot_list
from sima_lmm.model import FileGenPrecision
from sima_lmm.model.language_moe_template_model import (
    EXPERT_PROJECTIONS,
    PADDED_EXPERT_PROJECTIONS,
    TEMPLATE_EXPERT_IDX,
    TEMPLATE_LAYER_IDX,
    expert_param_base,
    expert_weights,
)
from sima_lmm.model.model_graph import ModelGraph
from sima_lmm.utils import round_up_to

# Record sections start on 4 KiB boundaries: O_DIRECT reads and DMA-BUF offsets both need it.
SECTION_ALIGNMENT = 4096
# Reloc map key prefixes of a relocatable weight's scale and bias entries (n2a RelocInfo).
SECTION_KIND_PREFIXES = {"scale": "scale.", "bias": "bias."}


@dataclass(frozen=True)
class SectionSpec:
    """One reloc section of the expert template."""

    name: str
    size: int            # bytes, from the reloc map's DRAM extent
    offset: int          # byte offset inside an expert record
    key: str             # reloc map key (weight name, or "scale." / "bias." + weight name)
    projection: str      # gate_proj / up_proj / down_proj
    kind: str            # "weight", "scale" or "bias"


def section_kind(key: str) -> tuple[str, str]:
    """(kind, weight name) of a reloc map key: "weight", "scale" or "bias"."""
    for kind, prefix in SECTION_KIND_PREFIXES.items():
        if key.startswith(prefix):
            return kind, key.removeprefix(prefix)
    return "weight", key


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


def is_lora_key(key: str) -> bool:
    """Whether a reloc map key belongs to a LoRA branch weight (or its scale) of the template."""
    return ".lora_A." in key or ".lora_B." in key


def adapter_sections_from_map(weight_map: dict) -> list[dict]:
    """The template's LoRA sections, which adapters fill: name, size and reloc map key, in name order.

    They are not part of the expert records. The runtime binds them to an adapter's tensors for the
    instance's (layer, expert), and to zeros otherwise.
    """
    extents = _section_extents(weight_map)
    return [
        {"name": section, "size": size, "key": key}
        for key, (section, size) in sorted(extents.items(), key=lambda kv: kv[1][0]) if is_lora_key(key)
    ]


def layout_from_map(weight_map: dict, template_base: str) -> list[SectionSpec]:
    """Record layout: the expert's sections in reloc (sorted name) order, each 4 KiB aligned. LoRA
    sections (adapter_sections_from_map) are not part of the record."""
    extents = _section_extents(weight_map)
    specs = []
    offset = 0
    for key, (section, size) in sorted(extents.items(), key=lambda kv: kv[1][0]):
        if is_lora_key(key):
            continue
        kind, weight_name = section_kind(key)
        projection = weight_name.removeprefix(f"{template_base}.").removesuffix(".weight")
        if projection not in EXPERT_PROJECTIONS + PADDED_EXPERT_PROJECTIONS:
            raise ValueError(f"Unexpected relocatable weight {weight_name} in the expert template")
        specs.append(SectionSpec(section, size, offset, key, projection, kind))
        offset += round_up_to(size, SECTION_ALIGNMENT)
    return specs


def record_size(specs: list[SectionSpec]) -> int:
    last = specs[-1]
    return last.offset + round_up_to(last.size, SECTION_ALIGNMENT)


# Weight precision of a pre-quantized checkpoint's weights, by their integer type.
PREQUANTIZED_PRECISIONS = {"int4": FileGenPrecision.A_BF16_W_INT4, "int8": FileGenPrecision.A_BF16_W_INT8}


def quantized_projection(
    weight: np.ndarray | tuple, precision: FileGenPrecision
) -> tuple[np.ndarray, np.ndarray, int, FileGenPrecision]:
    """One projection's quantized weight and scales as the expert template compiles them.

    Args:
        weight: The projection weight (out, in), or a pre-quantized checkpoint's (scales, quantized
            weight, block size), which is used as is and output-padded like the template's
            (ModelGraph.int4_split_padded_channels: zero weights, unit scales).
        precision: The template's weight precision, for a weight that still needs quantizing.

    Returns:
        The weight in the conv layout, its scales (one row per input-channel block), the output
        channels added by padding, and the weight's precision (a pre-quantized weight's own).
    """
    if not isinstance(weight, tuple):
        qw, qs = quantize_lora_weight(dense_matrix_to_conv_weight(weight), precision)
        return qw, qs, 0, precision
    scales, quantized, _ = weight
    weight_precision = PREQUANTIZED_PRECISIONS[np.asarray(quantized).dtype.name]
    out_channels = quantized.shape[0]
    extra = ModelGraph.int4_split_padded_channels(out_channels) - out_channels
    qw = dense_matrix_to_conv_weight(np.asarray(quantized).astype(np.int8))
    qs = np.reshape(np.asarray(scales, np.float32), (out_channels, -1)).T
    if extra:
        qw = np.pad(qw, ((0, 0),) * (qw.ndim - 1) + ((0, extra),))
        qs = np.pad(qs, ((0, 0), (0, extra)), constant_values=1)
    return qw, qs, extra, weight_precision


def build_record(
    weights: dict[str, np.ndarray], weight_map: dict, specs: list[SectionSpec],
    precision: FileGenPrecision,
) -> np.ndarray:
    """One expert's record: every reloc section populated in the template's MLA layout."""
    record = np.zeros(record_size(specs), dtype=np.int8)
    by_projection = {}
    for spec in specs:
        by_projection.setdefault(spec.projection, {})[spec.kind] = spec
    for projection, by_kind in by_projection.items():
        if f"{projection}.bias" in weights and "bias" not in by_kind:
            raise ValueError(
                f"The expert template's {projection} has no relocatable bias section, but the experts have "
                "biases: every expert would run with the template expert's bias"
            )
        qw, qs, extra, weight_precision = quantized_projection(weights[projection], precision)
        for kind, spec in by_kind.items():
            rows = np.zeros(
                (spec.size // ARCH_CONSTS.num_bytes_per_row, ARCH_CONSTS.num_bytes_per_row),
                dtype=np.int8,
            )
            if kind == "bias":
                bias = np.pad(np.asarray(weights[f"{projection}.bias"], np.float32), (0, extra))
                populate_bias_numpy(rows, weight_map[spec.key], bias)
            elif kind == "scale":
                populate_numpy(rows, weight_map[spec.key], qs, FileGenPrecision.BF16, is_scale=True)
            else:
                populate_numpy(rows, weight_map[spec.key], qw, weight_precision)
            record[spec.offset:spec.offset + spec.size] = rows.reshape(-1)
    return record


def _pad_channels(array: np.ndarray, channels: int, value: float = 0) -> np.ndarray:
    """array padded on its last (output channel) axis to channels."""
    extra = channels - array.shape[-1]
    if extra < 0:
        raise ValueError(f"Expert weight has {array.shape[-1]} output channels; the template has {channels}")
    return np.pad(array, ((0, 0),) * (array.ndim - 1) + ((0, extra),), constant_values=value)


def bind_expert_weights(net: AwesomeNet, weights: dict[str, np.ndarray]) -> None:
    """Puts one expert's weights into a loaded quantized expert template, as its record does on the MLA.

    Every relocatable convolution of the template gets the expert's weight, scales and bias, quantized
    like the expert's record (quantized_projection) and padded to the template's output channels with
    zero weights, unit scales and zero bias. Only INT4 and INT8 templates are supported.

    Args:
        net: The template's quantized network (the quantized Model SDK file), changed in place.
        weights: The expert's weights and biases (expert_weights).
    """
    for node in net.nodes.values():
        if isinstance(node.ir, AwesomeNet):
            bind_expert_weights(node.ir, weights)
            continue
        attrs = getattr(node.ir, "quant_attrs", None)
        reloc_name = getattr(getattr(attrs, "conv_attrs", None), "reloc_name", None)
        # LoRA branch weights stay zero, as without an adapter.
        if not reloc_name or is_lora_key(reloc_name):
            continue
        projection = reloc_name.removesuffix(".weight").rsplit(".", 1)[-1]
        # BF16 convolutions keep float weights in weights_attrs and have no weight_quant_data.
        weight = getattr(attrs, "weight_quant_data", None)
        precision = None if weight is None else PREQUANTIZED_PRECISIONS.get(weight.dtype.name)
        if precision is None:
            raise NotImplementedError(
                f"{reloc_name}: Model SDK evaluation binds expert weights into INT4 or INT8 expert "
                "templates only; compile the EXPERT part with A_BF16_W_INT4 or A_BF16_W_INT8"
            )
        qw, qs, extra, _ = quantized_projection(weights[projection], precision)
        # The template pads INT4 outputs only without a LoRA branch (ModelGraph.linear), so drop
        # quantized_projection's padding and pad to the template's channels instead.
        out_channels = qw.shape[-1] - extra
        channels = weight.shape[-1]
        qw = _pad_channels(qw[..., :out_channels], channels).astype(weight.dtype)
        qs = _pad_channels(np.asarray(qs, np.float32)[..., :out_channels], channels, 1)
        if qw.shape != weight.shape or qs.shape != attrs.requant.sc_correction.shape:
            raise ValueError(
                f"{reloc_name}: expert weight {qw.shape} / scales {qs.shape} do not fit the template's "
                f"{weight.shape} / {attrs.requant.sc_correction.shape}"
            )
        bias = attrs.bias_quant_data
        if bias is not None:
            bias = _pad_channels(
                np.asarray(weights[f"{projection}.bias"], np.float32).reshape(bias.shape[:-1] + (-1,)),
                channels,
            ).astype(bias.dtype)
        node.ir.quant_attrs = dataclasses.replace(
            attrs, weight_quant_data=qw, bias_quant_data=bias,
            requant=dataclasses.replace(attrs.requant, sc_correction=qs),
        )


def _expert_weights(
    hf: LocalHuggingFaceModel, base_name: str, layer: int, expert: int, padded: bool = False
) -> dict[str, np.ndarray]:
    """The expert's weights and biases in the template's layout (padded: pad_mlp_projections)."""
    # load_np_param also slices fused expert tensors (Qwen3.5-MoE, Gemma 4, gpt-oss).
    return expert_weights(
        hf.load_np_param, expert_param_base(base_name, layer, expert), padded, hf.param_exists
    )


def is_padded_layout(specs: list[SectionSpec]) -> bool:
    """Whether the template uses the pad_mlp_projections layout (a fused gate_up section)."""
    return any(spec.projection == "gate_up_proj" for spec in specs)


@dataclass(frozen=True)
class TemplateLayout:
    """One token width's expert template: its reloc map and record sections."""

    num_tokens: int
    weight_map: dict
    specs: list[SectionSpec]


def shared_layout(layouts: dict[int, TemplateLayout]) -> tuple[int, dict[int, list[int]]]:
    """Shared record size and, per width, the record offset of each of its sections.

    The decode (n1) sections keep their offsets; every other width maps its weight sections onto
    the decode ones (same weight, same size) and appends its scale and bias sections, 4 KiB
    aligned.
    """
    if 1 not in layouts:
        raise ValueError("Shared expert records need the decode (n1) expert template")
    decode = layouts[1].specs
    size = record_size(decode)
    offsets = {1: [spec.offset for spec in decode]}
    decode_weights = {spec.key: spec for spec in decode if spec.kind == "weight"}
    for width, layout in sorted(layouts.items()):
        if width == 1:
            continue
        width_offsets = []
        for spec in layout.specs:
            if spec.kind != "weight":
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
            if spec.kind != "weight":
                shared[offset:offset + spec.size] = section
            elif not np.array_equal(shared[offset:offset + spec.size], section):
                raise ValueError(
                    f"n{width} expert weights {spec.key} differ from the n1 record; records need "
                    "one weight layout for every token width"
                )
    return shared


def layer_file_name(layer: int) -> str:
    """Name of a layer's record file (the package's expert_files, or the card records directory)."""
    return f"layer_{layer}.bin"


def _write_layer(args) -> tuple[int, list[int]]:
    model_dir, host_out, records_dir, layer, num_experts, layouts, size, offsets, precision = args
    hf = LocalHuggingFaceModel.create_from_directory(model_dir)
    base_name = hf.language_model_param_base_name

    def build(expert: int) -> bytes:
        weights = {
            width: _expert_weights(hf, base_name, layer, expert, is_padded_layout(layout.specs))
            for width, layout in layouts.items()
        }
        return build_shared_record(weights, layouts, size, offsets, precision).tobytes()

    host_dir = Path(host_out) if host_out else None
    layer_dir = Path(records_dir) if records_dir else None
    return layer, write_layer_records(host_dir, layer_dir, layer, num_experts, build)


def write_layer_records(
    host_out: Path | None, records_dir: Path | None, layer: int, num_experts: int,
    build: Callable[[int], bytes],
) -> list[int]:
    """Write one layer's records; return the CRC-32 of each.

    Args:
        host_out: Host record tree, or None; the records go to <host_out>/<layer>/<expert>.bin.
        records_dir: Layer file directory (the package's expert_files, or the card records
            directory), or None; the records go back to back, in expert order, to
            <records_dir>/layer_<layer>.bin.
        layer: Layer index.
        num_experts: Experts of the layer.
        build: Returns the record bytes of an expert.

    Every file is written under a temporary name and renamed when complete.
    """
    if host_out is None and records_dir is None:
        raise ValueError("write_layer_records needs a host tree or a layer file directory")
    layer_dir = None
    if host_out is not None:
        layer_dir = host_out / str(layer)
        layer_dir.mkdir(parents=True, exist_ok=True)
    layer_file = None
    if records_dir is not None:
        records_dir.mkdir(parents=True, exist_ok=True)
        layer_path = records_dir / layer_file_name(layer)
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


_SAME_AS_OUT_DIR = object()


def generate(
    model_dir: Path, compile_out: Path, out_dir: Path, precision: FileGenPrecision, jobs: int,
    widths: list[int], layers: list[int] | None = None,
    records_dir: Path | None | object = _SAME_AS_OUT_DIR, host_out: Path | None = None,
) -> dict[int, dict]:
    """Write the record indexes, the record CRCs, the hot list and the per-layer records.

    Args:
        model_dir: HF checkpoint directory.
        compile_out: llima-compile output with the expert templates.
        out_dir: The package's expert_files directory (indexes, CRCs, hot list).
        precision: Expert weight precision.
        jobs: Layers written in parallel.
        widths: Token widths of the compiled expert templates.
        layers: Only these layers (default: all).
        records_dir: Directory of the layer record files (default: out_dir, resident records;
            the card records directory of a streamed package's NVMe source; None: not written).
        host_out: Record tree of the host expert server (None: not written).

    Returns:
        The record index of each width.
    """
    if records_dir is _SAME_AS_OUT_DIR:
        records_dir = out_dir
    if records_dir is None and host_out is None:
        raise ValueError("Expert records need a layer file directory (records_dir) or a host tree (host_out)")
    hf = LocalHuggingFaceModel.create_from_directory(model_dir)
    # VLM checkpoints (Gemma 4) keep the language model's settings under text_config.
    cfg = hf.config.get("text_config", hf.config)
    moe = MixtureOfExpertsConfig()
    moe.set_config(cfg)
    num_layers, num_experts = cfg["num_hidden_layers"], moe.num_experts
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
        (str(model_dir), str(host_out) if host_out else None, str(records_dir) if records_dir else None, L,
         num_experts, layouts, size, offsets, precision)
        for L in layers
    ]
    crc_table = np.zeros((num_layers, num_experts), dtype="<u4")
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for layer, crcs in pool.imap_unordered(_write_layer, work):
            crc_table[layer] = crcs
            print(f"layer {layer}: {num_experts} expert records of {size} bytes", flush=True)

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
                 "projection": spec.projection, "kind": spec.kind}
                for spec, offset in zip(layout.specs, offsets[width], strict=True)
            ],
            "adapter_sections": adapter_sections_from_map(layout.weight_map),
        }
        width_dir = Path(out_dir) / f"n{width}"
        width_dir.mkdir(parents=True, exist_ok=True)
        (width_dir / "index.json").write_text(json.dumps(index, indent=2))
        indexes[width] = index
    if layers == list(range(num_layers)):
        crc_table.tofile(Path(out_dir) / "n1" / "record_crc32.bin")
    hot_list = install_hot_list(cfg, Path(out_dir))
    if hot_list:
        print(f"hot list: {hot_list}", flush=True)
    return indexes


def write_package_records(model_dir: Path, compile_out: Path, jobs: int) -> dict[int, dict] | None:
    """Write the expert records into the package (<compile_out>/sima_files/expert_files).

    Args:
        model_dir: HF checkpoint directory.
        compile_out: llima-compile output.
        jobs: Layers written in parallel.

    Returns:
        The record index of each width, or None when the output has no expert templates (a
        configuration that does not compile them).
    """
    if not any(compile_out.rglob("*_n1_moe_expert_template_stage1_mla_reloc.json")):
        return None
    return generate(
        model_dir, compile_out, compile_out / "sima_files" / "expert_files",
        find_template_precision(compile_out), jobs, find_template_widths(compile_out),
    )


def main():
    """llima-expert-records: the records of a streamed-MoE package, outside the package."""
    parser = argparse.ArgumentParser(
        description="Write the expert record indexes of a streamed-MoE package and its records for the "
                    "PCIe host (--host-out) and/or the card's NVMe (--card-records)"
    )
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
    generate(args.model_path, args.compile_out, card_out, precision, args.jobs,
             args.num_tokens or find_template_widths(args.compile_out), args.layers,
             records_dir=args.card_records, host_out=args.host_out)


if __name__ == "__main__":
    main()
