"""Read the GEN2 MPK interfaces for the ZONOS native graph runner."""

import json
import tarfile
from math import prod
from tempfile import NamedTemporaryFile
from pathlib import Path
from shutil import copymode

from sima_lmm.config.vlm_config import VlmConfig
from sima_lmm.config.zonos import zonos_part_name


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


def write_zonos_parts(sima_dir: Path):
    devkit = sima_dir / "devkit"
    cfg = VlmConfig.load(json.loads((devkit / "vlm_config.json").read_text()))
    prefix = f"{cfg.model_name}_language_"
    parts = {}
    for archive in sorted((sima_dir / "mpk").glob(f"{prefix}*_mpk.tar.gz")):
        name = archive.name.removesuffix("_mpk.tar.gz")
        with tarfile.open(archive, "r:gz") as tar:
            meta = json.load(tar.extractfile(name + "_mpk.json"))
            (mla,) = [p for p in meta["plugins"] if p.get("processor") == "MLA"]
            elf = mla["resources"]["executable"]
            if Path(elf).name != elf or not tar.getmember(elf).isfile():
                raise ValueError(f"Invalid MLA executable in {archive}")
            ins = {entry["name"]: entry for entry in meta["input_nodes"]}
            inputs = []
            for node in mla["input_nodes"]:
                desc = ins[node["name"]]
                if desc["scalar"] != "bfloat16":
                    raise ValueError(f"Unexpected {desc['scalar']} input to {name}")
                inputs.append({"name": desc["name"], "shape": desc["shape"]})
            outputs = _elf_outputs(meta, mla)
            parts[name.removeprefix(prefix)] = dict(
                elf=elf, inputs=inputs, outputs=outputs
            )
    expected = {zonos_part_name(unit) for unit in cfg.get_layer_ids()}
    if expected != parts.keys():
        raise ValueError(
            f"Incomplete ZONOS package. Missing {sorted(expected - parts.keys())[:5]}, "
            f"unexpected {sorted(parts.keys() - expected)[:5]}"
        )
    output = devkit / "zonos_parts.json"
    with NamedTemporaryFile("w", dir=devkit, delete=False) as tmp:
        json.dump(parts, tmp, indent=2)
        tmp.write("\n")
    copymode(devkit / "vlm_config.json", tmp.name)
    Path(tmp.name).replace(output)
    return output
