"""llima-compile --data records episodes for a policy with an episode memory: the family declares
how (ActionFamily.episode_recording), the dataset or the compile hook supplies each instruction."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from sima_lmm.model import FileGenMode
from sima_lmm.model.action import fixtures
from sima_lmm.model.action.family import ActionCompileOptions, EpisodeRecording
from tests.compilation.helpers.lerobot_dataset import write_dataset

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

ENVIRONMENT = "env_airsim_18"
CAMERA = ("observation.images.front",)
HORIZON = 12  # the tiny checkpoint's chunk_size
REQUESTS = 2  # requests per recorded episode in these tests (fewer frames to decode)
LONG = "fly over the red roof, turn left at the tower and land next to the blue car"
HOOK = '''
def get_layer_configuration(model_properties, layer):
    return {"compile": True}
'''


def _dataset(tmp_path, version="v2.1", captions=("go", "up", "left")):
    pytest.importorskip("av")
    # Episode 1 is too short for two requests a horizon apart (13 frames).
    return write_dataset(tmp_path / f"ds_{version}", cameras=CAMERA, state=4, actions=4, tasks=("t0", "t1", "t2"),
                         lengths=(14, 9, 13), version=version, captions=captions)


def _compile(tmp_path, monkeypatch, data, num_fixtures, hook=None, limit=None, with_config=False):
    """The command's path (compile_lmm.gen_files with -c) up to the float pass's fixtures; returns
    the model (and the configuration, with_config)."""
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    from sima_lmm.host import compile_lmm
    from sima_lmm.model.action import openfly
    from tests.compilation.helpers.tiny_openfly import build

    monkeypatch.setattr(openfly, "EPISODE_REQUESTS", REQUESTS)
    checkpoint = tmp_path / "openfly"
    if not checkpoint.exists():
        build(checkpoint)
    configuration = tmp_path / "hook.py"
    configuration.write_text(HOOK + (hook or ""))
    captured = []
    monkeypatch.setattr(compile_lmm, "_gen_model_files", lambda model, config, *args: captured.append((model, config)))
    options = ActionCompileOptions(embodiment=ENVIRONMENT, camera_size=(16, 16), dataset=data,
                                   num_fixtures=num_fixtures, max_instruction_tokens=limit)
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    compile_lmm.gen_files(
        num_processes=1, resume=False, model_path=checkpoint, lora_path=None, output_path=out,
        file_gen_mode=FileGenMode.DEVKIT, configuration_path=configuration, system_prompt=None, chat_template=None,
        max_num_tokens=None, language_group_size=None, future_token_mask_size=None, quantize_embeddings=None,
        quantize_kv_cache=None, return_logits=False, log_level=logging.WARNING, image_resolution=None,
        draft_model_path=None, draft_output_path=None, action_options=options)
    model, config = captured[0]
    model.gen_devkit_files(config["precision"])
    model.gen_fixtures(config["precision"])  # as the float pass does
    return (model, config) if with_config else model


def _library(model, data, out, count, **kwargs):
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.host_engine import ReferenceRun

    reference = model.family.float_reference(model.cfg, lambda name: float_param(model.hf_model, name))
    return fixtures.write_fixtures(ReferenceRun(model, reference), fixtures.LeRobotDataset(data), out, count,
                                   fixtures.envelope_of(["BF16"]), episodes=True, requests=REQUESTS, every=HORIZON,
                                   instruction_column="caption", **kwargs)


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_a_v21_dataset_reads_as_its_v3_twin(tmp_path):
    v21, v3 = (fixtures.LeRobotDataset(_dataset(tmp_path, version)) for version in ("v2.1", "v3.0"))
    assert [e["episode_index"] for e in v21.episodes] == [0, 1, 2] and v21.tasks == v3.tasks
    assert v21.rest_pose("observation.state") == v3.rest_pose("observation.state")
    cameras = {CAMERA[0]: CAMERA[0]}
    a, b = (d.frames(5, "observation.state", cameras) for d in (v21, v3))
    assert [(f.episode, f.frame, f.task) for f in a] == [(f.episode, f.frame, f.task) for f in b]
    for f, g in zip(a, b):
        np.testing.assert_array_equal(f.images[CAMERA[0]], g.images[CAMERA[0]])
        np.testing.assert_array_equal(f.state, g.state)
    a, b = (d.episode_requests(2, REQUESTS, HORIZON, "observation.state", "action", cameras,
                               instruction_column="caption") for d in (v21, v3))
    assert [(e.episode, e.task, e.requests) for e in a] == [(0, "go", [0, 12]), (2, "left", [0, 12])]
    for e, f in zip(a, b):
        np.testing.assert_array_equal(e.actions, f.actions)
        for x, y in zip(e.images, f.images):
            np.testing.assert_array_equal(x[CAMERA[0]], y[CAMERA[0]])


def test_the_command_records_the_episodes_of_the_library_call(tmp_path, monkeypatch, caplog):
    data = _dataset(tmp_path)
    with caplog.at_level(logging.WARNING):
        model = _compile(tmp_path, monkeypatch, data, num_fixtures=4)
    assert model.family.episode_recording() == EpisodeRecording(requests=REQUESTS, every=HORIZON,
                                                                instruction_column="caption")
    # Shown at the command's default level (--log_level WARNING).
    skipped = [r for r in caplog.records if r.getMessage().startswith("Skipped 1 of 3 episodes shorter than 13 frames")]
    assert len(skipped) == 1 and skipped[0].levelno == logging.WARNING
    _library(model, data, tmp_path / "library", 2)
    command = _files(model.fixtures_path)
    assert command == _files(tmp_path / "library")
    document = json.loads(command["fixtures.json"])
    assert [(e["episode"], e["steps"]) for e in document["episodes"]] == [(0, ["s00", "s01"]), (2, ["s02", "s03"])]
    assert [s["instruction"] for s in document["samples"]] == ["go", "go", "left", "left"]
    assert "expected_request_frames/actions.npy" in "\n".join(command)
    # Three requests: the second episode is cut to its first request.
    model = _compile(tmp_path, monkeypatch, data, num_fixtures=3)
    document = json.loads((model.fixtures_path / "fixtures.json").read_text())
    assert [(e["episode"], e["steps"]) for e in document["episodes"]] == [(0, ["s00", "s01"]), (2, ["s02"])]
    _library(model, data, tmp_path / "library3", 2, total=3)
    assert _files(model.fixtures_path) == _files(tmp_path / "library3")


def test_each_request_records_the_reference_template_margins(tmp_path, monkeypatch):
    """The tiny drone family (a template-mixture source, memory): every sample holds the gap between
    the reference's two best shifted source logits, with exact and with request-frame anchors."""
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.conditioning import SOURCE_LOGITS
    from sima_lmm.model.action.host_engine import ReferenceRun

    data = _dataset(tmp_path)
    model = _compile(tmp_path, monkeypatch, data, num_fixtures=4)
    reference = ReferenceRun(model, model.family.float_reference(
        model.cfg, lambda name: float_param(model.hf_model, name)))
    logits = []

    class _Recorded:
        def __getattr__(self, attribute):
            return getattr(reference, attribute)

        def run(self, *args, **kwargs):
            result = reference.run(*args, **kwargs)
            logits.append(np.asarray(result.parts[SOURCE_LOGITS][0], np.float32).reshape(-1))
            return result

    fixtures.write_fixtures(_Recorded(), fixtures.LeRobotDataset(data), tmp_path / "library", 2,
                            fixtures.envelope_of(["BF16"]), episodes=True, requests=REQUESTS, every=HORIZON,
                            instruction_column="caption")
    shift = np.asarray(model.cfg.flow_source.tables["logit_shift"], np.float32)
    samples = json.loads((tmp_path / "library" / "fixtures.json").read_text())["samples"]
    # Per request: the exact-anchor run, then the request-frame run.
    assert len(logits) == 2 * len(samples) == 8
    for number, sample in enumerate(samples):
        for key, run in (("template_margin", logits[2 * number]),
                         ("template_margin_request_frames", logits[2 * number + 1])):
            best, second = np.sort(run + shift)[::-1][:2]
            assert sample[key] == pytest.approx(float(best - second), abs=1e-6), (sample["id"], key)
            assert sample[key] >= 0
        template = int(np.load(tmp_path / "library" / sample["id"] / "expected" / "template.npy"))
        assert template == int(np.argmax(logits[2 * number] + shift))
    # The command writes the same margins.
    command = json.loads((model.fixtures_path / "fixtures.json").read_text())["samples"]
    assert [(s["template_margin"], s["template_margin_request_frames"]) for s in command] == \
        [(s["template_margin"], s["template_margin_request_frames"]) for s in samples]


def test_a_dataset_in_the_openfly_names_records_as_one_in_the_model_names(tmp_path, monkeypatch):
    """The published OpenFly datasets name the camera, state and action observation.images.image,
    observation.states and actions (OpenFly.dataset_rename)."""
    model_names = _compile(tmp_path, monkeypatch, _dataset(tmp_path), num_fixtures=4)
    data = write_dataset(tmp_path / "ds_openfly", cameras=("observation.images.image",), state=4, actions=4,
                         tasks=("t0", "t1", "t2"), lengths=(14, 9, 13), version="v2.1", captions=("go", "up", "left"),
                         state_key="observation.states", action_key="actions")
    openfly_names = _compile(tmp_path, monkeypatch, data, num_fixtures=4)
    a, b = _files(model_names.fixtures_path), _files(openfly_names.fixtures_path)
    documents = [json.loads(files.pop("fixtures.json")) for files in (a, b)]
    assert a == b and len(a) > 0
    for document in documents:
        assert document.pop("dataset")["episodes"] == 3
    assert documents[0] == documents[1]
    robots = [json.loads((m.sima_devkit_path / "policy_contract.json").read_text())["robot"]
              for m in (model_names, openfly_names)]
    assert robots[0] == robots[1] and robots[0]["joint_names"] == ["a", "b", "c", "d"]
    # Neither name present: refused naming both.
    data = write_dataset(tmp_path / "ds_other", cameras=("observation.images.image",), state=4, actions=4,
                         tasks=("t0", "t1", "t2"), lengths=(14, 9, 13), version="v2.1", captions=("go", "up", "left"),
                         state_key="observation.pose", action_key="actions")
    with pytest.raises(ValueError, match="The dataset has no observation.state or observation.states"):
        _compile(tmp_path, monkeypatch, data, num_fixtures=4)


def test_the_hook_supplies_the_instruction(tmp_path, monkeypatch):
    data = _dataset(tmp_path)
    hook = '''
def get_episode_instruction(model_properties, episode):
    assert set(episode) == {"index", "environment", "dataset", "instruction", "length"}, episode
    assert episode["environment"] == "env_airsim_18" and episode["dataset"] == "ds_v2.1"
    return None if episode["index"] == 0 else "hover then " + episode["instruction"]
'''
    model = _compile(tmp_path, monkeypatch, data, num_fixtures=4, hook=hook)
    document = json.loads((model.fixtures_path / "fixtures.json").read_text())
    assert [s["instruction"] for s in document["samples"]] == ["go", "go", "hover then left", "hover then left"]
    assert (model.fixtures_path / "s02" / "request" / "instruction.txt").read_text() == "hover then left"
    with pytest.raises(ValueError, match="episode 0: get_episode_instruction returned a int; expected a str"):
        _compile(tmp_path, monkeypatch, data, num_fixtures=2,
                 hook="\ndef get_episode_instruction(model_properties, episode):\n    return 3\n")


def test_a_resume_refuses_fixtures_recorded_with_another_configuration_file(tmp_path, monkeypatch):
    """The configuration file's hook decides the recorded instructions: a resume keeps the fixtures
    only when the file is the one they were recorded with."""
    data = _dataset(tmp_path)
    model, config = _compile(tmp_path, monkeypatch, data, num_fixtures=2, with_config=True)
    monkeypatch.setattr(model, "_gen_graphs", lambda *_: None)  # the float pass writes only the fixtures
    model.gen_files(FileGenMode.SOURCE_TO_FP, gen_config=config, resume=True)  # the same file: they are kept
    configuration = tmp_path / "hook.py"
    configuration.write_text(configuration.read_text()
                             + "\ndef get_episode_instruction(model_properties, episode):\n    return 'land'\n")
    with pytest.raises(ValueError, match=r"resume would change .*the configuration file \(-c\) the fixtures' "
                                         r"instructions come from was"):
        model.gen_files(FileGenMode.SOURCE_TO_FP, gen_config=config, resume=True)


def test_a_resume_refuses_episodes_recorded_from_an_edited_dataset(tmp_path, monkeypatch):
    """A resume keeps recorded episodes only when the dataset given yields the same requests: they
    are read again (with the hook's instructions) and compared, the executed actions included."""
    import pandas as pd

    data = _dataset(tmp_path, version="v3.0")
    hook = ("\ndef get_episode_instruction(model_properties, episode):\n"
            "    return 'hover then ' + episode['instruction']\n")
    model, config = _compile(tmp_path, monkeypatch, data, num_fixtures=4, hook=hook, with_config=True)
    kept = _files(model.fixtures_path)
    model.gen_fixtures(config["precision"], resume=True)  # the same dataset: the fixtures are kept
    assert _files(model.fixtures_path) == kept
    # An action executed between the first two requests of episode 0, edited in place.
    path = data / "data" / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    row = rows.index[(rows["episode_index"] == 0) & (rows["frame_index"] == 5)][0]
    rows.at[row, "action"] = np.asarray(rows.at[row, "action"]) + 1.0
    rows.to_parquet(path)
    with pytest.raises(ValueError, match=r"fixture s01 \(episode 0, frame 12\) was recorded from another dataset: "
                                         r"the actions executed since the previous request differ"):
        model.gen_fixtures(config["precision"], resume=True)


def test_a_resume_refuses_a_contract_changed_by_an_episode_that_is_not_recorded(tmp_path, monkeypatch):
    """Episode 1 is too short to be recorded, but its first state is in the contract's rest pose:
    edited in place, the kept fixtures still match and the rewritten contract would differ."""
    import pandas as pd

    data = _dataset(tmp_path, version="v3.0")
    model, config = _compile(tmp_path, monkeypatch, data, num_fixtures=4, with_config=True)
    model.gen_devkit_files(config["precision"], resume=True)  # the same dataset: the same contract
    path = data / "data" / "chunk-000" / "file-000.parquet"
    rows = pd.read_parquet(path)
    first = rows.index[(rows["episode_index"] == 1) & (rows["frame_index"] == 0)][0]
    rows.at[first, "observation.state"] = np.asarray(rows.at[first, "observation.state"]) + 1.0
    rows.to_parquet(path)
    model.gen_fixtures(config["precision"], resume=True)  # the recorded episodes are unchanged
    with pytest.raises(ValueError, match=r"resume would rewrite \S*policy_contract\.json with another robot\.rest_pose: "
                                         r".*or rebuild without resume"):
        model.gen_devkit_files(config["precision"], resume=True)


def test_an_instruction_that_does_not_fit_is_refused_naming_the_episode(tmp_path, monkeypatch):
    data = _dataset(tmp_path, captions=("go", "up", LONG))
    with pytest.raises(ValueError, match=rf"episode 2 \(environment {ENVIRONMENT}\): its instruction needs about "
                                         r"\d+ prompt tokens; the model is compiled for 24 .*llima-compile "
                                         r"--max_instruction_tokens.*get_episode_instruction"):
        _compile(tmp_path, monkeypatch, data, num_fixtures=4, limit=24)
    # Refused before any request ran: no fixture was written.
    assert not list(tmp_path.glob("out*/sima_files/fixtures/s00"))
    # The hook can record a shorter instruction for that episode instead.
    hook = "\ndef get_episode_instruction(model_properties, episode):\n    return 'land'\n"
    model = _compile(tmp_path, monkeypatch, data, num_fixtures=4, hook=hook, limit=24)
    assert json.loads((model.fixtures_path / "fixtures.json").read_text())["samples"][2]["instruction"] == "land"


def test_a_family_without_memory_records_single_requests(tmp_path, monkeypatch):
    from tests.compilation.helpers.tiny_pi05 import build_model

    model = build_model(tmp_path, monkeypatch)
    assert model.family.episode_recording() is None
