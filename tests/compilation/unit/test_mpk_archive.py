"""An MPK archive loses the Model SDK's copy of the compiling script and nothing else."""

import io
import json
import tarfile
from pathlib import Path

import pytest

from sima_lmm.model.action.mpk_ports import read_mpk
from sima_lmm.model.base import remove_compile_script

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

DOCUMENT = {"plugins": [{"name": "MLA_0"}]}
ELF = bytes(range(256)) * 9


def _archive(path: Path, script: bool) -> Path:
    """A small MPK archive written as the Model SDK writes one, with or without the script copy."""
    members = [("graph_mpk.json", json.dumps(DOCUMENT).encode(), 0o644),
               ("graph_stage1_mla.elf", ELF, 0o755)]
    if script:
        members.append(("archived_compile_script.compile.py", b"MODEL = '/somewhere/model'\n", 0o664))
    members.append(("graph_stage1_mla_stats.yaml", b"end_cycle: 12\n", 0o600))
    with tarfile.open(path, "w:gz") as tar:
        for name, data, mode in members:
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), mode, 1_700_000_000
            tar.addfile(info, io.BytesIO(data))
    return path


def _members(path: Path) -> list[tuple[str, int, int, bytes]]:
    with tarfile.open(path) as tar:
        return [(m.name, m.mode, m.mtime, tar.extractfile(m).read()) for m in tar.getmembers()]


def test_the_script_copy_goes_and_every_other_member_stays_byte_for_byte(tmp_path):
    archive = _archive(tmp_path / "graph_mpk.tar.gz", script=True)
    before = _members(archive)

    assert remove_compile_script(archive)

    assert _members(archive) == [m for m in before if not m[0].startswith("archived_compile_script.")]
    assert [m[0] for m in _members(archive)] == ["graph_mpk.json", "graph_stage1_mla.elf",
                                                 "graph_stage1_mla_stats.yaml"]
    assert not list(tmp_path.glob(".*partial"))


def test_cleaning_the_same_archive_gives_the_same_bytes(tmp_path):
    first = _archive(tmp_path / "graph_mpk.tar.gz", script=True)
    (tmp_path / "copy").mkdir()
    second = tmp_path / "copy" / first.name
    second.write_bytes(first.read_bytes())
    remove_compile_script(first)
    remove_compile_script(second)
    assert first.read_bytes() == second.read_bytes()


def test_an_archive_without_the_script_copy_is_not_rewritten(tmp_path):
    archive = _archive(tmp_path / "graph_mpk.tar.gz", script=False)
    data, stat = archive.read_bytes(), archive.stat()

    assert not remove_compile_script(archive)

    assert archive.read_bytes() == data
    assert (archive.stat().st_ino, archive.stat().st_mtime_ns) == (stat.st_ino, stat.st_mtime_ns)


def test_read_mpk_reads_a_cleaned_archive(tmp_path):
    archive = _archive(tmp_path / "graph_mpk.tar.gz", script=True)
    remove_compile_script(archive)
    assert read_mpk(archive) == (DOCUMENT, ELF)
