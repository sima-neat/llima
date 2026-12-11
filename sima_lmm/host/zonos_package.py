"""Read the GEN2 MPK interfaces for the ZONOS native graph runner."""

import json
import tarfile
from math import prod
from tempfile import NamedTemporaryFile, TemporaryDirectory
from pathlib import Path
from shutil import copymode

from sima_lmm.config.vlm_config import VlmConfig
from sima_lmm.config.zonos import split_zac_layers, zonos_part_name


def _add_sdk_port_types(meta, graph_path):
    """SDK 3.0 MPKs record port sizes. Read their logical tensor types from the compiled graph."""
    from afe.ir.tensor_type import ScalarType

    if not graph_path.is_file():
        raise ValueError(f"Missing compiled graph metadata for {meta['name']}: {graph_path}")
    graph = json.loads(graph_path.read_text())["modelTopology"]["model_config"]["config"]
    if graph["name"] != meta["name"]:
        raise ValueError(f"Compiled graph does not match {meta['name']}: {graph['name']}")
    layers = {layer["name"]: layer["config"] for layer in graph["layers"]}
    for node in meta["input_nodes"]:
        spec = layers[node["name"]]["type"]
        node["scalar"] = ScalarType(spec["scalar"]["value"]).name
        node["shape"] = spec["shape"]["vals"]
        if node["scalar"] != "bfloat16" or node["size"] != 2 * prod(node["shape"]):
            raise ValueError(f"Unexpected input binding for {meta['name']}: {node['name']}")

    (output,) = graph["output_layers"]
    types = layers[output[0]]["_output_types"]
    terminal = max(meta["plugins"], key=lambda p: p["sequence"])
    meta["output_nodes"] = [
        {**node, "shape": spec["shape"]["vals"]}
        for node, spec in zip(terminal["output_nodes"], types, strict=True)
    ]


def _elf_outputs(meta, mla):
    # ModelGraph.finish adds outer casts and a pass-through. Follow the edges
    # to prove that binding the ELF directly preserves the logical output order.
    lineage = {node["name"]: i for i, node in enumerate(mla["output_nodes"])}
    padded = {}
    for plugin in sorted(meta["plugins"], key=lambda p: p["sequence"]):
        if plugin is mla:
            continue
        cfg = plugin["config_params"]
        if cfg.get("kernel") == "cast_transform":
            if (cfg["params"]["in_dtype"], cfg["params"]["out_dtype"]) != (
                "bfloat16",
                "float32",
            ):
                raise ValueError(f"Unexpected outer cast in {meta['name']}")
        elif cfg.get("kernel") == "slice_transform":
            # HWC16 stores the tail of each BF16 row padded to eight channels.
            # MLABuffer.download removes exactly this padding when called with
            # the logical shape. Reject crops requiring any other transformation.
            params = cfg["params"]
            (src,) = plugin["input_nodes"]
            shape = params["output_shape"]
            raw = [*shape[:-1], (shape[-1] + 7) // 8 * 8]
            if (
                params["begin"] != [0] * len(shape)
                or params["end"] != shape
                or params["input_shape"] != raw
            ):
                raise ValueError(
                    f"Unexpected MLA output slice in {meta['name']}: {params}"
                )
            padded[lineage[src["name"]]] = (raw, shape)
        elif cfg.get("kernel") != "pass_through":
            raise ValueError(
                f"Unexpected outer operation in {meta['name']}: {plugin['name']}"
            )
        for src, dst in zip(plugin["input_nodes"], plugin["output_nodes"], strict=True):
            lineage[dst["name"]] = lineage[src["name"]]
    outputs = []
    for index, (node, outer) in enumerate(
        zip(mla["output_nodes"], meta["output_nodes"], strict=True)
    ):
        shape = outer["shape"]
        raw, logical = padded.get(index, (shape, shape))
        if (
            lineage[outer["name"]] != index
            or shape != logical
            or node["size"] != 2 * prod(raw)
        ):
            raise ValueError(
                f"Unexpected MLA binding for {meta['name']} output {index}"
            )
        outputs.append(shape)
    return outputs


def write_zonos_parts(sima_dir: Path, *, extract_elfs: bool = False):
    devkit = sima_dir / "devkit"
    cfg = VlmConfig.load(json.loads((devkit / "vlm_config.json").read_text()))
    prefix = f"{cfg.model_name}_language_"
    archives = {
        path.name.removeprefix(prefix).removesuffix("_mpk.tar.gz"): path
        for path in sorted((sima_dir / "mpk").glob(f"{prefix}*_mpk.tar.gz"))
    }
    expected = {zonos_part_name(unit) for unit in cfg.get_layer_ids()}
    legacy_codec = {zonos_part_name(unit) for width in (1, 2, 4) for unit in split_zac_layers(width)}
    if "n4_zac_fused_layer0" in archives:
        # A resumed build can contain split decoder MPKs from all three widths.
        for name in legacy_codec:
            archives.pop(name, None)
    elif legacy_codec & archives.keys():
        expected.remove("n4_zac_fused_layer0")
        expected.update(legacy_codec)
    if expected != archives.keys():
        raise ValueError(
            f"Incomplete ZONOS package. Missing {sorted(expected - archives.keys())[:5]}, "
            f"unexpected {sorted(archives.keys() - expected)[:5]}"
        )
    elf_dir = sima_dir / "elf_files"
    if extract_elfs:
        elf_dir.mkdir(exist_ok=True)
    parts = {}
    for part, archive in archives.items():
        name = prefix + part
        with tarfile.open(archive, "r:gz") as tar:
            meta = json.load(tar.extractfile(name + "_mpk.json"))
            if "output_nodes" not in meta:
                _add_sdk_port_types(meta, sima_dir / "sdk" / (name + ".sima.json"))
            (mla,) = [p for p in meta["plugins"] if p.get("processor") == "MLA"]
            elf = mla["resources"]["executable"]
            member = tar.getmember(elf)
            if Path(elf).name != elf or not member.isfile():
                raise ValueError(f"Invalid MLA executable in {archive}")
            ins = {entry["name"]: entry for entry in meta["input_nodes"]}
            inputs = []
            for node in mla["input_nodes"]:
                desc = ins[node["name"]]
                if desc["scalar"] != "bfloat16":
                    raise ValueError(f"Unexpected {desc['scalar']} input to {name}")
                inputs.append({"name": desc["name"], "shape": desc["shape"]})
            outputs = _elf_outputs(meta, mla)
            parts[part] = dict(elf=elf, inputs=inputs, outputs=outputs)
            if extract_elfs:
                dest = elf_dir / elf
                cached = dest.stat() if dest.is_file() else None
                if cached is None or cached.st_size != member.size or cached.st_ctime_ns < archive.stat().st_ctime_ns:
                    with TemporaryDirectory(dir=elf_dir) as tmp:
                        tar.extract(member, tmp, filter="data")
                        (Path(tmp) / elf).replace(dest)
    output = devkit / "zonos_parts.json"
    with NamedTemporaryFile("w", dir=devkit, delete=False) as tmp:
        json.dump(parts, tmp, indent=2)
        tmp.write("\n")
    copymode(devkit / "vlm_config.json", tmp.name)
    Path(tmp.name).replace(output)
    return output
