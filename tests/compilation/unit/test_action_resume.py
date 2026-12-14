"""Resume skips compiled graphs only. Every small derived file is rewritten, and only with the
options of the build it resumes: provenance.json records them, and a change is refused."""

import json
from pathlib import Path

import numpy as np
import pytest

from sima_lmm.host.configuration_helper import default_configuration
from sima_lmm.model.action.vla_config import POLICY_CONTRACT_FILE_NAME, VLA_CONFIG_FILE_NAME
from sima_lmm.model.base import FileGenMode
from tests.compilation.helpers.lerobot_dataset import write_dataset
from tests.compilation.helpers.tiny_pi05 import VOCAB, build_model, write_package

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

CAMERAS = ("observation.images.image", "observation.images.wrist")


def test_resume_rewrites_every_derived_file(tmp_path, monkeypatch):
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    write_package(model, monkeypatch)
    devkit = model.sima_devkit_path
    (devkit / "tokenizer_config.json").write_text("{}")  # a stale staged file
    (model.policy_path / "stale.json").write_text("{}")
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    write_package(model, monkeypatch, resume=True)
    assert json.loads((devkit / "tokenizer_config.json").read_text()) != {}
    assert not (model.policy_path / "stale.json").exists()
    provenance = json.loads((devkit / "provenance.json").read_text())
    assert provenance["transcribed_from"] == {"lerobot": "0.7.0"}
    assert provenance["options"]["num_steps"] == 2 and provenance["options"]["dataset"] is None


def test_resume_refuses_changed_options(tmp_path, monkeypatch):
    write_package(build_model(tmp_path, monkeypatch, num_steps=3), monkeypatch)
    with pytest.raises(ValueError, match=r"num_steps was 3, is now 2\. Pass the same options"):
        write_package(build_model(tmp_path, monkeypatch, num_steps=2), monkeypatch, resume=True)
    # Without resume, the build starts over with the new options.
    write_package(build_model(tmp_path, monkeypatch, num_steps=2), monkeypatch)


def test_resume_refuses_another_delta_chunk_size(tmp_path, monkeypatch):
    # Compiled graph names do not carry the chunk size of the prefix's delta rule: provenance does.
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    write_package(model, monkeypatch)
    assert "prefix_delta_chunk_rows" not in json.loads(
        (model.sima_devkit_path / "provenance.json").read_text())["options"]  # unchanged without chunks
    monkeypatch.setattr(type(model.family), "prefix_delta_chunk_rows", lambda self: 64)
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    with pytest.raises(ValueError, match=r"prefix_delta_chunk_rows was absent, is now 64"):
        write_package(model, monkeypatch, resume=True)
    write_package(model, monkeypatch)
    assert json.loads((model.sima_devkit_path / "provenance.json").read_text())[
        "options"]["prefix_delta_chunk_rows"] == 64


@pytest.mark.parametrize("mode", ["SOURCE_TO_FP", "FP_TO_QUANT", "SOURCE_TO_QUANT", "MODEL_SDK_COMPILE"])
@pytest.mark.parametrize("change", ["max_instruction_tokens", "prefix_delta_chunk_rows", "precision",
                                    "node_precision"])
def test_a_resumed_pass_refuses_changes_before_reusing_any_graph(tmp_path, monkeypatch, mode, change):
    """Graph and MPK names carry neither the prefix rows, the delta-rule chunk size nor the precisions:
    every compiler pass checks them against provenance.json before it builds or reuses a graph."""
    from sima_lmm.host.configuration_helper import default_configuration
    from sima_lmm.model import FileGenMode, FileGenPrecision
    from sima_lmm.model.action.action_model import ActionModel

    model = build_model(tmp_path, monkeypatch, num_steps=2)
    write_package(model, monkeypatch)
    options = {"num_steps": 2}
    if change == "max_instruction_tokens":
        options["max_instruction_tokens"] = 4
    if change == "prefix_delta_chunk_rows":
        monkeypatch.setattr(type(model.family), "prefix_delta_chunk_rows", lambda self: 64)
    model = build_model(tmp_path, monkeypatch, **options)
    configuration = default_configuration(model)
    layer = sorted(configuration["precision"], key=str)[0]
    if change == "precision":
        configuration["precision"] = {**configuration["precision"], layer: FileGenPrecision.A_BF16_W_INT8}
    if change == "node_precision":
        configuration["node_precision"] = {layer: {"o_proj": FileGenPrecision.BF16}}
    built = []
    monkeypatch.setattr(ActionModel, "_gen_graphs", lambda self, *args, **kwargs: built.append(args))
    shown = {"precision": r"the precisions \(configuration file\)",
             "node_precision": r"the per-node precisions \(configuration file\)"}.get(change, change)
    with pytest.raises(ValueError, match=rf"{shown} was .*, is now .*\. Pass the same options"):
        model.gen_files(FileGenMode[mode], gen_config=configuration, resume=True)
    assert built == []
    # The same options resume.
    write_package(build_model(tmp_path, monkeypatch, num_steps=2), monkeypatch)


def test_resume_refuses_a_changed_checkpoint_file(tmp_path, monkeypatch):
    # Graphs and MPKs are kept by file name: other weights at the same path must not be mixed in.
    write_package(build_model(tmp_path, monkeypatch), monkeypatch)
    config = tmp_path / "tiny_pi05" / "config.json"
    config.write_text(config.read_text() + "\n")
    model = build_model(tmp_path, monkeypatch)
    calls = _record_passes(model, monkeypatch)
    with pytest.raises(ValueError, match=r"checkpoint file config\.json has other contents\. "
                                         r"Pass the same checkpoint files, or rebuild without resume"):
        model.gen_files(gen_config=default_configuration(model), resume=True)
    assert calls == []


def test_resume_refuses_changed_tool_versions(tmp_path, monkeypatch):
    write_package(build_model(tmp_path, monkeypatch), monkeypatch)
    model = build_model(tmp_path, monkeypatch)
    monkeypatch.setattr(type(model), "_versions",
                        staticmethod(lambda: {"llima": "0.0.1", "platform": "0.0.0", "model_sdk": "0.0.0"}))
    with pytest.raises(ValueError, match=r"llima version was \"0\.0\.0\", is now \"0\.0\.1\"\. "
                                         r"Pass the same tool versions, or rebuild without resume"):
        write_package(model, monkeypatch, resume=True)


def _record_passes(model, monkeypatch) -> list:
    """Replace every pass's work with a record of it."""
    calls = []

    def devkit(precision, resume=False, **_):
        calls.append("devkit")
        model.sima_devkit_path.mkdir(parents=True, exist_ok=True)
        (model.sima_devkit_path / VLA_CONFIG_FILE_NAME).write_text("{}")

    monkeypatch.setattr(model, "gen_devkit_files", devkit)
    monkeypatch.setattr(model, "_gen_graphs", lambda mode, *_: calls.append(mode))
    monkeypatch.setattr(model, "gen_fixtures", lambda precision, resume=False, **_: calls.append("fixtures"))
    monkeypatch.setattr(model, "write_units", lambda precision: calls.append("units"))
    return calls


@pytest.mark.parametrize("mode", [FileGenMode.FP_TO_QUANT, FileGenMode.MODEL_SDK_COMPILE])
def test_a_resumed_graph_pass_refuses_changed_options(tmp_path, monkeypatch, mode):
    # The graphs and MPKs of a resumed build were compiled with the recorded options.
    write_package(build_model(tmp_path, monkeypatch, num_steps=3), monkeypatch)
    model = build_model(tmp_path, monkeypatch, num_steps=2)
    calls = _record_passes(model, monkeypatch)
    with pytest.raises(ValueError, match=r"num_steps was 3, is now 2\. Pass the same options"):
        model.gen_files(mode, gen_config=default_configuration(model), resume=True)
    assert calls == []


def test_the_default_mode_runs_every_pass_in_order(tmp_path, monkeypatch):
    model = build_model(tmp_path, monkeypatch)
    calls = _record_passes(model, monkeypatch)
    model.gen_files(gen_config=default_configuration(model))
    # A float checkpoint has no stored-code graph: every graph is built float, then quantized.
    assert calls == [
        "devkit", FileGenMode.SOURCE_TO_FP, FileGenMode.FP_TO_QUANT, "fixtures", FileGenMode.MODEL_SDK_COMPILE, "units"
    ]


def _files(directory):
    return {p.relative_to(directory): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def test_resume_keeps_the_dataset_options(tmp_path, monkeypatch):
    pytest.importorskip("av")
    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    write_package(model, monkeypatch)
    contract = json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
    assert contract["robot"]["fps"] == 10
    fixtures = _files(model.fixtures_path)
    assert sorted(p.name for p in model.fixtures_path.iterdir() if p.is_dir()) == ["s00", "s01"]

    # Resume without the dataset would drop the robot section and the fixtures: refused.
    with pytest.raises(ValueError, match=r"--data was \{.*\"name\": \"ds\".*\}, is now absent"):
        write_package(build_model(tmp_path, monkeypatch), monkeypatch, resume=True)
    # The same dataset: the contract and the fixtures are written again, identical.
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    write_package(model, monkeypatch, resume=True)
    assert json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text()) == contract
    assert _files(model.fixtures_path) == fixtures
    with pytest.raises(ValueError, match="--num_fixtures was 2, is now 3"):
        write_package(build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=3), monkeypatch, resume=True)


def test_resume_refuses_fixtures_recorded_from_an_edited_dataset(tmp_path, monkeypatch):
    pytest.importorskip("av")
    import pandas as pd

    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    write_package(build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2), monkeypatch)
    # A data file edited in place under unchanged metadata: the last frame's state.
    path = data / "data" / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    last = rows.index[-1]
    rows.at[last, "observation.state"] = np.asarray(rows.at[last, "observation.state"]) + 1.0
    rows.to_parquet(path)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    with pytest.raises(ValueError, match=r"fixture s01 \(episode 1, frame 3\) was recorded from another dataset: "
                                         r"its state differs\. Pass the dataset the fixtures were recorded from"):
        write_package(model, monkeypatch, resume=True)
    write_package(model, monkeypatch)  # without resume the fixtures are recorded again


def test_resume_refuses_a_contract_changed_by_a_dataset_value_no_fixture_records(tmp_path, monkeypatch):
    pytest.importorskip("av")
    import pandas as pd

    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    write_package(build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2), monkeypatch)
    # The fixtures record episode 0 frame 0 and episode 1 frame 3; episode 1's first state is in the
    # rest pose only. Edited in place under unchanged metadata, the kept fixtures still match.
    path = data / "data" / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    first = rows.index[(rows["episode_index"] == 1) & (rows["frame_index"] == 0)][0]
    rows.at[first, "observation.state"] = np.asarray(rows.at[first, "observation.state"]) + 1.0
    rows.to_parquet(path)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    with pytest.raises(ValueError, match=r"resume would rewrite \S*policy_contract\.json with another robot\.rest_pose: "
                                         r".*Pass the same checkpoint, options and dataset, or rebuild without resume"):
        write_package(model, monkeypatch, resume=True)
    write_package(model, monkeypatch)  # without resume the contract is written again


def test_a_refused_resume_leaves_the_devkit_files_as_they_were(tmp_path, monkeypatch):
    write_package(build_model(tmp_path, monkeypatch), monkeypatch)
    resumed = build_model(tmp_path, monkeypatch)
    devkit = resumed.sima_devkit_path
    names = [name for name in (VLA_CONFIG_FILE_NAME, POLICY_CONTRACT_FILE_NAME, "precision.json", "provenance.json")
             if (devkit / name).is_file()]
    assert {VLA_CONFIG_FILE_NAME, "provenance.json"} <= set(names)
    before = {name: (devkit / name).read_bytes() for name in names}
    # The pass removes the small files before it writes them again; this refusal comes in between.
    to_json = type(resumed.cfg).to_json
    monkeypatch.setattr(type(resumed.cfg), "to_json", lambda self, *args: {**to_json(self, *args), "changed": True})
    with pytest.raises(ValueError, match=r"resume would rewrite \S*vla_config\.json with another changed"):
        write_package(resumed, monkeypatch, resume=True)
    assert {name: (devkit / name).read_bytes() for name in names} == before


def test_fixtures_are_written_by_the_float_pass(tmp_path, monkeypatch):
    pytest.importorskip("av")
    from sima_lmm.host.configuration_helper import default_configuration

    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    precision = default_configuration(model)["precision"]
    model.gen_devkit_files(precision)
    # The devkit pass writes the robot section and runs no model.
    assert _contract_robot(model)["fps"] == 10 and not model.fixtures_path.exists()
    model.gen_fixtures(precision)
    written = _files(model.fixtures_path)
    (model.fixtures_path / "s00" / "noise.npy").write_bytes(b"kept")  # resume keeps complete fixtures
    model.gen_fixtures(precision, resume=True)
    assert (model.fixtures_path / "s00" / "noise.npy").read_bytes() == b"kept"
    model.gen_fixtures(precision)  # without resume they are written again
    assert _files(model.fixtures_path) == written


def test_a_model_read_back_after_compiling_runs_with_the_package_step_tables(tmp_path, monkeypatch):
    from sima_lmm.model.base import EvalMode
    from sima_lmm.model.action.host_engine import HostActionModel

    model = build_model(tmp_path, monkeypatch)
    write_package(model, monkeypatch)
    written = model.cfg.step_tables
    assert written
    # Mark one table on disk: the host engine must read the package's files, not recompute them.
    name, entry = sorted(written.items())[0]
    marked = np.full(entry.shape, 0.25, np.float32)
    np.save(model.sima_path / entry.file, marked)
    # llima-compile writes the fixtures from a fresh model, which holds no step tables in memory.
    fresh = build_model(tmp_path, monkeypatch)
    assert not fresh.cfg.step_tables
    tables = HostActionModel(fresh, EvalMode.FP32).step_tables
    assert sorted(tables) == sorted(written)
    np.testing.assert_array_equal(tables[name], marked)
    for other, table in written.items():
        assert tables[other].shape == table.shape


def _contract_robot(model):
    return json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())["robot"]


def test_models_from_one_output_directory_stage_privately(tmp_path, monkeypatch):
    import gc

    first = build_model(tmp_path, monkeypatch)
    second = build_model(tmp_path, monkeypatch)
    staged = [Path(m.hf_model.hf_cache) for m in (first, second)]
    assert staged[0] != staged[1] and all((s / "tokenizer_config.json").is_file() for s in staged)
    write_package(first, monkeypatch)  # the second's staging is untouched by the first's run
    assert all((s / "tokenizer_config.json").is_file() for s in staged)
    del first, second
    gc.collect()
    assert not any((tmp_path / "out" / "staging").iterdir())


@pytest.mark.parametrize("other", ["vlm_config.json", "whisper_config.json"])
def test_an_output_directory_holding_another_model_is_refused(tmp_path, monkeypatch, other):
    model = build_model(tmp_path, monkeypatch)
    model.sima_devkit_path.mkdir(parents=True)
    (model.sima_devkit_path / other).write_text("{}")
    with pytest.raises(ValueError, match=rf"devkit/{other} belongs to another model compiled into this output "
                                         r"directory; a package directory holds one model: use an empty output"):
        write_package(model, monkeypatch)
    assert not (model.sima_devkit_path / VLA_CONFIG_FILE_NAME).exists()


def test_fixtures_hold_the_stage_values_the_contract_calls_for(tmp_path, monkeypatch):
    pytest.importorskip("av")
    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2)
    write_package(model, monkeypatch)
    contract = json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())
    keys = [camera["key"] for camera in contract["cameras"]]
    sample = model.fixtures_path / "s00" / "model"
    files = sorted(str(p.relative_to(sample)) for p in sample.rglob("*") if p.is_file())
    # pi0.5: 1-D RoPE (positions, no M-RoPE rows), no intermediate camera image, one joint mask.
    assert files == sorted(["tokens.npy", "state_norm.npy", "prompt.txt", "valid.npy", "image.npy", "att.npy",
                            "prefix_mask.npy", "positions.npy", "mask_joint.npy",
                            *(f"pixel_values/{key}.npy" for key in keys)])
    tokens = model.cfg.prefix.tokens
    assert np.load(sample / "prefix_mask.npy").shape == (tokens, tokens)
    assert np.load(sample / "valid.npy").dtype == np.uint8 and np.load(sample / "positions.npy").dtype == np.int32
    joint = next(shape for part in model.head_parts() for shape, bind in part.inputs().values() if bind == "mask:joint")
    assert np.load(sample / "mask_joint.npy").shape == tuple(joint[-2:])
    camera = contract["cameras"][0]
    assert np.load(sample / "pixel_values" / f"{camera['key']}.npy").shape == (camera["height"], camera["width"], 3)
    assert (sample / "prompt.txt").read_text().startswith("Task: pick")
    # The same function writes them for an existing fixture directory: identical files.
    before = _files(model.fixtures_path)
    model.write_stage_values()
    assert _files(model.fixtures_path) == before


def _sentencepiece_tokenizer(directory: Path) -> Path:
    """A bare SentencePiece tokenizer.model (as openpi ships PaliGemma's), which the family converts; the
    Gemma conversion adds three special tokens to the model's pieces."""
    spm = pytest.importorskip("sentencepiece")
    directory.mkdir(parents=True)
    text = directory / "text.txt"
    words = ["task", "pick", "the", "cube", "state", "action"] + [f"w{i}x{i * 7 % 13}" for i in range(200)]
    text.write_text("\n".join(" ".join(words[i:i + 9]) for i in range(len(words))))
    spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(directory / "tokenizer"), vocab_size=VOCAB - 3,
                                   model_type="word", bos_id=2, eos_id=1, unk_id=3, pad_id=0)
    text.unlink()
    (directory / "tokenizer.vocab").unlink()
    return directory


def _absolute_paths(value) -> list[str]:
    if isinstance(value, str):
        return [value] if Path(value).is_absolute() else []
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    return [path for item in items for path in _absolute_paths(item)]


def test_a_tokenizer_staged_online_or_offline_gives_the_same_files_and_digest(tmp_path, monkeypatch):
    import transformers.tokenization_utils_base as loading

    tokenizer = _sentencepiece_tokenizer(tmp_path / "sp")
    staged = {}
    for offline in (False, True):  # HF_HUB_OFFLINE: transformers then loads with local_files_only
        monkeypatch.setattr(loading, "is_offline_mode", lambda offline=offline: offline)
        model = build_model(tmp_path / f"offline_{offline}", monkeypatch, tokenizer=tokenizer)
        files = {p.name: p.read_bytes() for p in Path(model.hf_model.hf_cache).iterdir() if p.is_file()}
        staged[offline] = files, model.options_record({})["tokenizer"]
    assert "tokenizer_config.json" in staged[False][0]
    assert staged[False] == staged[True]
    config = json.loads(staged[True][0]["tokenizer_config.json"])
    assert not {"local_files_only", "is_local", "name_or_path"} & set(config)


def test_a_converted_tokenizer_carries_no_machine_path_and_resumes(tmp_path, monkeypatch):
    tokenizer = _sentencepiece_tokenizer(tmp_path / "sp")
    model = build_model(tmp_path, monkeypatch, tokenizer=tokenizer)
    staged = Path(model.hf_model.hf_cache)
    for path in staged.glob("*.json"):
        assert _absolute_paths(json.loads(path.read_text())) == [], path.name
    write_package(model, monkeypatch)
    for path in model.sima_devkit_path.glob("*.json"):
        assert _absolute_paths(json.loads(path.read_text())) == [], path.name
    # The options record hashes the staged tokenizer: a second model stages in another directory,
    # and the resume is accepted.
    model = build_model(tmp_path, monkeypatch, tokenizer=tokenizer)
    write_package(model, monkeypatch, resume=True)


def test_resume_compares_the_tokenizer_folder_by_its_files(tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    write_package(build_model(tmp_path, monkeypatch), monkeypatch)
    # The same files in another folder: accepted, as for a moved checkpoint.
    moved = shutil.copytree(tmp_path / "tokenizer", tmp_path / "moved")
    write_package(build_model(tmp_path, monkeypatch, tokenizer=moved), monkeypatch, resume=True)
    # A backbone file pi0.5 does not stage still makes it another folder: refused.
    (moved / "config.json").write_text("{}")
    with pytest.raises(ValueError, match=r"--tokenizer was \{\"files\": .*\}, is now \{\"files\": .*\"config\.json\""):
        write_package(build_model(tmp_path, monkeypatch, tokenizer=moved), monkeypatch, resume=True)
    # The flag dropped, the same tokenizer files from the Hugging Face cache: refused.
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **kwargs: str(tmp_path / "tokenizer"))
    with pytest.raises(ValueError, match=r"--tokenizer was \{\"files\": .*\}, is now \"[0-9a-f]{64}\""):
        write_package(build_model(tmp_path, monkeypatch, tokenizer=None), monkeypatch, resume=True)
