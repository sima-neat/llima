"""ActionCompileOptions.max_instruction_tokens: fewer instruction rows, longer prompts refused."""

import json

import numpy as np
import pytest

from sima_lmm.model.action.prefix_layout import PrefixSegment, SegmentKind, limit_instruction
from sima_lmm.model.action.vla_config import POLICY_CONTRACT_FILE_NAME
from tests.compilation.helpers.lerobot_dataset import write_dataset
from tests.compilation.helpers.tiny_pi05 import build_model, write_package

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]

TRAINED = 8  # the tiny checkpoint's tokenizer_max_length
CAMERAS = ("observation.images.image", "observation.images.wrist")


def test_limit_instruction_cuts_only_the_instruction_segment():
    segments = [PrefixSegment(SegmentKind.IMAGE, 4, key="cam"),
                PrefixSegment(SegmentKind.LANGUAGE, 10, key="observation.language")]
    assert limit_instruction(segments, None) == segments
    assert [s.rows for s in limit_instruction(segments, 6)] == [4, 6]
    assert limit_instruction(segments, 10) == segments
    for limit in (0, 11):
        with pytest.raises(ValueError, match="must be 1..10, the trained instruction length"):
            limit_instruction(segments, limit)
    with pytest.raises(ValueError, match="needs one instruction segment; the prefix has 2"):
        limit_instruction(segments + [PrefixSegment(SegmentKind.LANGUAGE, 3, key="other")], 2)


def _contract(model):
    return json.loads((model.sima_devkit_path / POLICY_CONTRACT_FILE_NAME).read_text())


def test_fewer_instruction_rows_shrink_the_prefix_and_refuse_longer_prompts(tmp_path, monkeypatch):
    from sima_lmm.model.action.host_engine import PolicyContract

    full = build_model(tmp_path, monkeypatch, max_instruction_tokens=TRAINED)
    write_package(full, monkeypatch)
    assert _contract(full)["instruction"]["max_tokens"] == TRAINED
    assert _contract(full)["instruction"]["truncation"] == "right"  # the trained length: unchanged
    rows = sum(segment.rows for segment in full.cfg.prefix.segments)

    short = build_model(tmp_path, monkeypatch, max_instruction_tokens=6)
    write_package(short, monkeypatch)
    assert sum(segment.rows for segment in short.cfg.prefix.segments) == rows - 2
    instruction = _contract(short)["instruction"]
    assert (instruction["max_tokens"], instruction["truncation"]) == (6, "none")
    provenance = json.loads((short.sima_devkit_path / "provenance.json").read_text())
    assert provenance["options"]["max_instruction_tokens"] == 6
    with pytest.raises(ValueError, match="compiled for at most 6 and does not truncate"):
        PolicyContract(short).model_inputs(np.zeros(4, np.float32), "pick the cube")
    with pytest.raises(ValueError, match="max_instruction_tokens was 6, is now 7"):
        write_package(build_model(tmp_path, monkeypatch, max_instruction_tokens=7), monkeypatch, resume=True)


def test_fixtures_refuse_a_dataset_whose_longest_prompt_is_too_long(tmp_path, monkeypatch):
    pytest.importorskip("av")
    data = write_dataset(tmp_path / "ds", cameras=CAMERAS, state=4, actions=3)
    model = build_model(tmp_path, monkeypatch, dataset=data, num_fixtures=2, max_instruction_tokens=6)
    # Checked over the whole dataset before any request is recorded; the message names a longest one.
    with pytest.raises(ValueError, match=r"longest instruction needs about \d+ prompt tokens; the model is "
                                         r"compiled for 6 \('\w+'"):
        write_package(model, monkeypatch)



def test_recorded_episodes_name_the_episode_whose_prompt_is_too_long(tmp_path):
    """The dataset-wide check covers the dataset's tasks; a recorded episode may carry its own
    instruction, and a too-long one is refused before any request runs, naming the episode, its
    environment and the remedies."""
    pytest.importorskip("av")
    pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    from sima_lmm.host.configuration_helper import default_configuration
    from sima_lmm.model.action import fixtures
    from sima_lmm.model.action.action_model import ActionModel
    from sima_lmm.model.action.checkpoint import float_param
    from sima_lmm.model.action.family import ActionCompileOptions
    from sima_lmm.model.action.host_engine import ReferenceRun
    from tests.compilation.helpers.tiny_openfly import build

    environment, limit = "env_airsim_18", 24
    data = write_dataset(tmp_path / "ds", cameras=("observation.images.front",), state=4, actions=4,
                         tasks=("go", "up"))
    options = ActionCompileOptions(embodiment=environment, camera_size=(16, 16), max_instruction_tokens=limit)
    model = ActionModel.from_checkpoint(build(tmp_path / "openfly"), tmp_path / "out" / "sima_files", options)
    model.gen_devkit_files(model.resolve_precisions(default_configuration(model), from_hook=False)["precision"])
    reference = model.family.float_reference(model.cfg, lambda name: float_param(model.hf_model, name))
    host = ReferenceRun(model, reference)
    assert host.contract["environment"] == environment
    dataset = fixtures.LeRobotDataset(data)
    fixtures.check_instruction_room(host, dataset)  # the dataset's own tasks fit
    long = "fly over the red roof, turn left at the tower and land next to the blue car"
    with pytest.raises(ValueError, match=rf"episode 1 \(environment {environment}\): its instruction needs about "
                                         rf"\d+ prompt tokens; the model is compiled for {limit} \('{long[:40]}"):
        fixtures.write_fixtures(host, dataset, tmp_path / "fixtures", 2, fixtures.envelope_of(["BF16"]),
                                episodes=True, instructions={(environment, 1): long})
    assert not (tmp_path / "fixtures").exists()
