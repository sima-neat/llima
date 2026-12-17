"""`llima run` on an action model: dispatch to the device check and refused options (no device)."""

import importlib
import sys
import types
from pathlib import Path

import pytest

from sima_lmm.devkit.model_manager import LocalModelStore, ModelManager


pytestmark = pytest.mark.no_hardware


# These modules take the C++ extension's names when they are imported.
EXTENSION_USERS = ("sima_lmm.devkit.utils", "sima_lmm.devkit.devkit_demo")


class FakeActionCheck:
    runs: list = []

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def run(self, repeat: int) -> int:
        FakeActionCheck.runs.append((self.model_path, repeat))
        return 1


@pytest.fixture
def demo(monkeypatch, tmp_path: Path):
    """devkit_demo with the C++ extension replaced, models stored under tmp_path."""
    extension = types.ModuleType("sima_lmm.devkit.cpp_ext")
    for name in ("CLI", "WEB", "ZMQServer"):
        setattr(extension, name, object)
    extension.ActionCheck = FakeActionCheck
    extension.connect_cpp = lambda *args: None
    extension.disconnect_cpp = lambda: None
    monkeypatch.setitem(sys.modules, "sima_lmm.devkit.cpp_ext", extension)
    for name in EXTENSION_USERS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    devkit_demo = importlib.import_module("sima_lmm.devkit.devkit_demo")

    monkeypatch.setattr(devkit_demo, "MODEL_MANAGER",
                        ModelManager(store=LocalModelStore(tmp_path / "models", "LLIMA_TEST_MODELS_PATH")))
    monkeypatch.setattr(devkit_demo, "_kill_existing_llima_session", lambda: None)
    monkeypatch.setattr(devkit_demo, "_init_logging", lambda mode, level: None)
    FakeActionCheck.runs = []
    yield devkit_demo
    # They hold the fake extension: a later test must import them with the real one.
    for name in EXTENSION_USERS:
        sys.modules.pop(name, None)


def action_package(root: Path) -> Path:
    for name in ("devkit", "elf_files", "fixtures"):
        (root / name).mkdir(parents=True)
    (root / "devkit" / "vla_config.json").write_text("{}")
    return root


def run(demo, monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["llima", "run", *argv])
    with pytest.raises(SystemExit) as stop:
        demo.main()
    return stop.value.code


def test_action_model_by_path_runs_the_check(demo, monkeypatch, tmp_path: Path) -> None:
    package = action_package(tmp_path / "pi05_out")
    assert run(demo, monkeypatch, str(package)) == 1  # The check's status is the exit status.
    assert FakeActionCheck.runs == [(package.resolve(), demo.ACTION_CHECK_REPEAT)]


def test_action_model_by_id_with_repeat(demo, monkeypatch, tmp_path: Path) -> None:
    package = action_package(tmp_path / "models" / "pi05_out")
    assert run(demo, monkeypatch, "pi05_out", "--repeat", "5") == 1
    assert FakeActionCheck.runs == [(package.resolve(), 5)]


@pytest.mark.parametrize("options", [["--mode", "web"], ["--system_prompt", "x"], ["--repeat", "0"]])
def test_action_model_refuses_other_options(demo, monkeypatch, tmp_path: Path, capsys, options) -> None:
    package = action_package(tmp_path / "pi05_out")
    assert run(demo, monkeypatch, str(package), *options) == 2
    assert FakeActionCheck.runs == []
    assert capsys.readouterr().out.count("\n") == 1  # One sentence.


def test_repeat_is_refused_for_a_language_model(demo, monkeypatch, tmp_path: Path) -> None:
    package = tmp_path / "llm_out"
    for name in ("devkit", "elf_files"):
        (package / name).mkdir(parents=True)
    assert run(demo, monkeypatch, str(package), "--repeat", "5") == 1
    assert FakeActionCheck.runs == []
