"""The action-model writers against a committed golden package (tests/data/action/tiny_pi05/devkit).

The run-time engine's parser tests read the same files, so a schema change fails on both sides.
Regenerate after an intended change with LLIMA_REGENERATE_ACTION_GOLDEN=1 and review the diff.
"""

import json
import os
from pathlib import Path

import pytest

from sima_lmm.model.action.vla_config import POLICY_CONTRACT_FILE_NAME, UNITS_FILE_NAME, VLA_CONFIG_FILE_NAME
from tests.compilation.helpers.tiny_pi05 import build_model, write_package

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

GOLDEN = Path(__file__).resolve().parents[2] / "data" / "action" / "tiny_pi05" / "devkit"
FILES = (VLA_CONFIG_FILE_NAME, UNITS_FILE_NAME, POLICY_CONTRACT_FILE_NAME)


def test_writers_match_the_golden_package(tmp_path, monkeypatch):
    model = build_model(tmp_path, monkeypatch)
    write_package(model, monkeypatch)
    written = {name: json.loads((model.sima_devkit_path / name).read_text()) for name in FILES}
    if os.environ.get("LLIMA_REGENERATE_ACTION_GOLDEN") == "1":
        GOLDEN.mkdir(parents=True, exist_ok=True)
        for name, document in written.items():
            (GOLDEN / name).write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    for name, document in written.items():
        golden = json.loads((GOLDEN / name).read_text())
        assert document == golden, f"{name} differs from {GOLDEN / name}; regenerate if the change is intended"
