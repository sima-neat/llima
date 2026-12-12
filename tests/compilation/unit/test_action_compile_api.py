"""Options that do not apply to action models are refused through the Python API as well."""

import logging

import pytest

from sima_lmm.host.compile_lmm import gen_files
from sima_lmm.model import FileGenMode
from sima_lmm.model.action.family import ActionCompileOptions
from tests.compilation.helpers.tiny_pi05 import patch_family, write_checkpoint

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

ARGUMENTS = dict(
    num_processes=1, resume=False, lora_path=None, file_gen_mode=FileGenMode.DEVKIT, configuration_path=None,
    system_prompt=None, chat_template=None, max_num_tokens=None, language_group_size=None,
    future_token_mask_size=None, quantize_embeddings=None, quantize_kv_cache=None, return_logits=False,
    log_level=logging.WARNING, image_resolution=None, draft_model_path=None, draft_output_path=None,
)


@pytest.mark.parametrize("name, value", [
    ("max_num_tokens", 4096), ("language_group_size", 128), ("future_token_mask_size", 128),
    ("quantize_kv_cache", True), ("return_logits", True), ("system_prompt", "be brief"),
    ("chat_template", "{{ x }}"), ("image_resolution", [224, 224]), ("speculative_block_size", 8),
])
def test_llm_options_are_refused_for_action_models(tmp_path, monkeypatch, capsys, name, value):
    patch_family(monkeypatch)
    checkpoint, _ = write_checkpoint(tmp_path)
    with pytest.raises(SystemExit):
        gen_files(model_path=checkpoint, output_path=tmp_path / "out", **{**ARGUMENTS, name: value})
    assert f"{name} do not apply to action-model checkpoints" in capsys.readouterr().err


def test_fixture_options_are_checked(tmp_path):
    with pytest.raises(ValueError, match="must be positive"):
        ActionCompileOptions(num_fixtures=0)
    with pytest.raises(ValueError, match="is not a LeRobot dataset"):
        ActionCompileOptions(dataset=tmp_path)
    with pytest.raises(ValueError, match="--tokenizer .* is not a directory"):
        ActionCompileOptions(tokenizer=tmp_path / "missing")


def test_cli_passes_the_dataset_as_an_action_option(tmp_path, monkeypatch):
    import sys

    from sima_lmm.host import compile_lmm

    patch_family(monkeypatch)
    checkpoint, _ = write_checkpoint(tmp_path)
    (tmp_path / "ds" / "meta").mkdir(parents=True)
    (tmp_path / "ds" / "meta" / "info.json").write_text("{}")
    calls = []
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["llima-compile", str(checkpoint), "-o", str(tmp_path / "out"), "-j", "1",
                                      "--data", str(tmp_path / "ds"), "--num_fixtures", "3"])
    compile_lmm.main()
    assert calls[0]["action_options"] == ActionCompileOptions(dataset=tmp_path / "ds", num_fixtures=3)


def test_cli_passes_the_tokenizer_folder_as_an_action_option(tmp_path, monkeypatch, capsys):
    import sys

    from sima_lmm.host import compile_lmm

    patch_family(monkeypatch)
    checkpoint, tokenizer = write_checkpoint(tmp_path)
    calls = []
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: calls.append(kwargs))
    command = ["llima-compile", str(checkpoint), "-o", str(tmp_path / "out"), "-j", "1", "--tokenizer"]
    monkeypatch.setattr(sys, "argv", [*command, str(tokenizer)])
    compile_lmm.main()
    assert calls[0]["action_options"] == ActionCompileOptions(tokenizer=tokenizer)
    # A path that is not a folder is refused before anything is compiled.
    monkeypatch.setattr(sys, "argv", [*command, str(tmp_path / "missing")])
    with pytest.raises(SystemExit):
        compile_lmm.main()
    assert f"--tokenizer {tmp_path / 'missing'} is not a directory" in capsys.readouterr().err
    assert len(calls) == 1


@pytest.mark.parametrize("option, value", [("--data", "ds"), ("--num_fixtures", "3"), ("--tokenizer", "backbone")])
def test_cli_refuses_action_options_for_other_models(tmp_path, monkeypatch, capsys, option, value):
    import sys

    from sima_lmm.host import compile_lmm

    (tmp_path / "model").mkdir()
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: pytest.fail("compiled"))
    monkeypatch.setattr(sys, "argv", ["llima-compile", str(tmp_path / "model"), "-o", str(tmp_path / "out"), "-j", "1",
                                      option, value])
    with pytest.raises(SystemExit):
        compile_lmm.main()
    assert f"{option} applies to action-model checkpoints only" in capsys.readouterr().err


def test_cli_refuses_a_fixture_count_without_a_dataset(tmp_path, monkeypatch, capsys):
    import sys

    from sima_lmm.host import compile_lmm

    patch_family(monkeypatch)
    checkpoint, _ = write_checkpoint(tmp_path)
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: pytest.fail("compiled"))
    monkeypatch.setattr(sys, "argv", ["llima-compile", str(checkpoint), "-o", str(tmp_path / "out"), "-j", "1",
                                      "--num_fixtures", "3"])
    with pytest.raises(SystemExit):
        compile_lmm.main()
    assert "--num_fixtures needs --data" in capsys.readouterr().err


def test_cli_applies_the_default_fixture_count(tmp_path, monkeypatch):
    import sys

    from sima_lmm.host import compile_lmm

    patch_family(monkeypatch)
    checkpoint, _ = write_checkpoint(tmp_path)
    calls = []
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["llima-compile", str(checkpoint), "-o", str(tmp_path / "out"), "-j", "1"])
    compile_lmm.main()
    assert calls[0]["action_options"] == ActionCompileOptions()
    assert calls[0]["action_options"].num_fixtures == 8


def test_cli_keeps_the_llm_defaults_for_other_models(tmp_path, monkeypatch):
    import inspect
    import sys

    from sima_lmm.host import compile_lmm

    (tmp_path / "model").mkdir()
    calls = []
    monkeypatch.setattr(compile_lmm, "gen_files", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["llima-compile", str(tmp_path / "model"), "-o", str(tmp_path / "out"), "-j", "1"])
    compile_lmm.main()
    args, kwargs = calls[0]
    bound = inspect.signature(gen_files).bind(*args, **kwargs).arguments
    assert {name: bound[name] for name in ("max_num_tokens", "language_group_size", "future_token_mask_size",
                                           "quantize_embeddings", "quantize_kv_cache")} == {
        "max_num_tokens": 4096, "language_group_size": 128, "future_token_mask_size": 128,
        "quantize_embeddings": True, "quantize_kv_cache": True}
    assert bound["action_options"] is None
