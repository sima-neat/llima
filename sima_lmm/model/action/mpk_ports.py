"""The MLA ports of a compiled graph, traced to the graph's own input and output names.

A compiled graph's MLA ports are numbered. The MPK JSON names them only by plugin
(``cast_k``, ``MLA_0_k``), but the ELF names every persistent port buffer:
``ifm.persistent.input_<k>/MLA_0/<graph input>_0`` when a cast node feeds the MLA (an FP32
graph input), ``ifm.persistent.input_<k>/MLA_0/<graph input>`` when the graph input feeds it
directly (a BF16 input, as graphs built from stored codes have), and
``ofm.persistent.output_<k>/<node>``. Inputs therefore carry their graph name directly. An
output carries the name of the node that produces it; the graph's output tuple (in the Model SDK file the compile read) puts that node at
the position of one of the part's outputs() ports, in the order ModelGraph.finish was given.
Every port is traced, or the graph is refused: a port bound by position alone could silently
bind the wrong buffer.

This symbol naming was verified on Model SDK 3.0.0.2. A refusal names the SDK version found: on
another release it most likely means the naming changed and this tracer needs updating, not that
the model is wrong.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import tarfile
from pathlib import Path
from typing import Any

_ELF_INPUT = re.compile(rb"ifm\.persistent\.input_(\d+)/MLA_0/([A-Za-z0-9_]+)\.b0")
_ELF_OUTPUT = re.compile(rb"ofm\.persistent\.output_(\d+)/([A-Za-z0-9_]+?)\.b0")
VERIFIED_SDK = "3.0.0.2"


def _sdk_version() -> str:
    try:
        return importlib.metadata.version("sima_frontend")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _untraceable(archive: str, detail: str) -> ValueError:
    return ValueError(
        f"{archive}: the compiled program's port names do not match the form this tracer expects "
        f"({detail}). The naming was verified on Model SDK {VERIFIED_SDK}; this is Model SDK "
        f"{_sdk_version()}. If the SDK changed, update sima_lmm/model/action/mpk_ports.py"
    )


def _numbered(matches: list[tuple[bytes, bytes]], what: str, archive: str) -> list[str]:
    names: dict[int, str] = {}
    for index, name in matches:
        index, name = int(index), name.decode()
        if names.setdefault(index, name) != name:
            raise _untraceable(archive, f"{what} port {index} names both {names[index]} and {name}")
    if sorted(names) != list(range(len(names))):
        raise _untraceable(archive, f"{what} ports {sorted(names)} are not numbered 0..{len(names) - 1}")
    return [names[index] for index in range(len(names))]


def read_mpk(archive: Path) -> tuple[dict[str, Any], bytes]:
    """(MPK JSON document, MLA ELF bytes) of a compiled graph's archive."""
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        document = json.load(tar.extractfile(next(m for m in members if m.name.endswith("_mpk.json"))))
        elf = tar.extractfile(next(m for m in members if m.name.endswith("_stage1_mla.elf"))).read()
    return document, elf


def graph_output_nodes(sima_dir: Path, model_name: str) -> list[str]:
    """Names of the nodes producing the MLA subnet's outputs, in output order, from the
    quantized Model SDK file."""
    import afe.ir.serializer
    from afe.ir.node import node_is_tuple

    net = afe.ir.serializer.load_awesomenet(model_name, str(sima_dir))
    subnet = net.nodes["MLA_0"].ir
    output = subnet.nodes[subnet.output_node_name]
    return list(output.input_node_names) if node_is_tuple(output) else [subnet.output_node_name]


def _graph_input(symbol: str, input_names: list[str], archive: str) -> str:
    """The graph input an ELF input symbol names: itself (fed directly) or with the cast's _0."""
    candidates = {symbol, symbol.removesuffix("_0")} & set(input_names)
    if len(candidates) != 1:
        raise _untraceable(archive, f"the ELF input {symbol} names {len(candidates)} of the graph's inputs "
                                    f"{input_names}")
    return candidates.pop()


def traced_ports(
    archive: Path, output_nodes: list[str], input_names: list[str], output_names: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """MLA input and output ports in port order, each with "tensor" (the part's port name),
    "name" (the MPK node) and "size" (bytes, from the MPK JSON).

    Args:
        archive: The compiled graph's MPK archive.
        output_nodes: graph_output_nodes() of the graph.
        input_names: The part's inputs() names.
        output_names: The part's outputs() names, in the order the graph was finished.
    """
    document, elf = read_mpk(archive)
    mla = [plugin for plugin in document["plugins"] if plugin.get("processor") == "MLA"]
    if len(mla) != 1:
        raise _untraceable(archive.name, f"expected one MLA plugin, found {len(mla)}")
    mpk_inputs, mpk_outputs = mla[0]["input_nodes"], mla[0]["output_nodes"]
    elf_inputs = [_graph_input(name, input_names, archive.name)
                  for name in _numbered(_ELF_INPUT.findall(elf), "input", archive.name)]
    elf_outputs = _numbered(_ELF_OUTPUT.findall(elf), "output", archive.name)
    if (len(elf_inputs), len(elf_outputs)) != (len(mpk_inputs), len(mpk_outputs)):
        raise _untraceable(archive.name, f"the ELF has {len(elf_inputs)}/{len(elf_outputs)} ports, "
                                         f"the MPK {len(mpk_inputs)}/{len(mpk_outputs)}")
    if sorted(elf_inputs) != sorted(input_names):
        raise _untraceable(archive.name, f"the ELF's inputs {elf_inputs} are not the graph's {input_names}")
    if len(output_nodes) != len(output_names) or sorted(elf_outputs) != sorted(output_nodes):
        raise _untraceable(archive.name, f"the ELF's outputs {elf_outputs} are not the graph's output nodes "
                                         f"{output_nodes} for {output_names}")
    inputs = [{**node, "tensor": name} for node, name in zip(mpk_inputs, elf_inputs)]
    outputs = [{**node, "tensor": output_names[output_nodes.index(name)], "node": name}
               for node, name in zip(mpk_outputs, elf_outputs)]
    return inputs, outputs
