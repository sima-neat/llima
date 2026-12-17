"""MLA ports of a compiled graph traced to the graph's input and output names."""

import io
import json
import tarfile

import pytest

from sima_lmm.model.action.mpk_ports import traced_ports

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def _archive(tmp_path, inputs, outputs, elf_symbols):
    """An MPK archive with one MLA plugin (inputs fed by cast plugins) and an ELF holding the
    given persistent-buffer symbols."""
    plugins = [{"name": f"cast_{k}", "processor": "EV74", "input_nodes": [{"name": name}],
                "output_nodes": [{"name": f"cast_{k}", "size": 2}]} for k, name in enumerate(inputs)]
    plugins.append({"name": "MLA_0", "processor": "MLA",
                    "input_nodes": [{"name": f"cast_{k}", "size": 10 + k} for k in range(len(inputs))],
                    "output_nodes": [{"name": f"MLA_0_{k}", "size": 100 + k} for k in range(len(outputs))]})
    path = tmp_path / "part_mpk.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in (("part_mpk.json", json.dumps({"plugins": plugins}).encode()),
                           ("part_stage1_mla.elf", b"\x7fELF" + b"\0".join(elf_symbols))):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_outputs_are_traced_by_node_not_by_position(tmp_path):
    # The graph was finished with outputs (k_l1, v_l1, k_l3); its output tuple holds nodes
    # (n_k1, n_v1, n_k3). The compile numbered the ports in another order.
    archive = _archive(tmp_path, ["x", "mask"], ["a", "b", "c"], [
        b"ifm.persistent.input_0/MLA_0/x_0.b0", b"ifm.persistent.input_1/MLA_0/mask_0.b0",
        b"ofm.persistent.output_0/n_v1.b0", b"ofm.persistent.output_1/n_k3.b0",
        b"ofm.persistent.output_2/n_k1.b0",
    ])
    inputs, outputs = traced_ports(archive, ["n_k1", "n_v1", "n_k3"], ["x", "mask"], ["k_l1", "v_l1", "k_l3"])
    assert [p["tensor"] for p in inputs] == ["x", "mask"]
    assert [p["size"] for p in inputs] == [10, 11]
    assert [(p["name"], p["tensor"], p["size"]) for p in outputs] == [
        ("MLA_0_0", "v_l1", 100), ("MLA_0_1", "k_l3", 101), ("MLA_0_2", "k_l1", 102)]


def test_ports_that_cannot_be_traced_are_refused(tmp_path):
    missing = _archive(tmp_path, ["x"], ["a", "b"], [
        b"ifm.persistent.input_0/MLA_0/x_0.b0", b"ofm.persistent.output_0/n_a.b0"])
    with pytest.raises(ValueError, match=r"port names do not match the form .*ELF has 1/1 ports.*"
                                         r"verified on Model SDK 3\.0\.0\.2; this is Model SDK"):
        traced_ports(missing, ["n_a", "n_b"], ["x"], ["a", "b"])
    unknown = _archive(tmp_path, ["x"], ["a"], [
        b"ifm.persistent.input_0/MLA_0/x_0.b0", b"ofm.persistent.output_0/elsewhere.b0"])
    with pytest.raises(ValueError, match="not the graph's output nodes"):
        traced_ports(unknown, ["n_a"], ["x"], ["a"])
    wrong_input = _archive(tmp_path, ["y"], ["a"], [
        b"ifm.persistent.input_0/MLA_0/y_0.b0", b"ofm.persistent.output_0/n_a.b0"])
    with pytest.raises(ValueError, match="inputs"):
        traced_ports(wrong_input, ["n_a"], ["x"], ["a"])


def test_inputs_fed_directly_are_traced_like_cast_inputs(tmp_path):
    # A graph built from stored codes takes BF16 inputs: no cast node, and the ELF names the
    # buffer after the graph input without the cast's _0.
    archive = _archive(tmp_path, ["x", "mask"], ["a"], [
        b"ifm.persistent.input_0/MLA_0/mask.b0", b"ifm.persistent.input_1/MLA_0/x.b0",
        b"ofm.persistent.output_0/n_a.b0",
    ])
    inputs, _ = traced_ports(archive, ["n_a"], ["x", "mask"], ["a"])
    assert [p["tensor"] for p in inputs] == ["mask", "x"]
    # An input named both ways cannot be traced.
    both = _archive(tmp_path, ["x", "x_0"], ["a"], [
        b"ifm.persistent.input_0/MLA_0/x_0.b0", b"ifm.persistent.input_1/MLA_0/x.b0",
        b"ofm.persistent.output_0/n_a.b0",
    ])
    with pytest.raises(ValueError, match="names 2 of the graph's inputs"):
        traced_ports(both, ["n_a"], ["x", "x_0"], ["a"])
