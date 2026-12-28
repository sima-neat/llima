"""Stop tokens sent to the Modalix text generation server."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import constants
from huggingface_hub.errors import LocalEntryNotFoundError

from sima_lmm.mole.modalixlm import ModalixLM


def make_lm(pretrained, config_eos, tokenizer_eos, revision="main"):
    lm = ModalixLM.__new__(ModalixLM)
    lm.pretrained = str(pretrained)
    lm.revision = revision
    lm.subfolder = ""
    lm._config = SimpleNamespace(eos_token_id=config_eos)
    lm.tokenizer = SimpleNamespace(
        eos_token_id=tokenizer_eos,
        encode=lambda text, **kwargs: [tokenizer_eos if text == "<eos>" else 42],
    )
    return lm


@pytest.mark.parametrize(
    "native, tokenizer_eos, expected",
    [
        ([1, 106, 50], 1, [1, 50, 106]),
        (248044, 248046, [248044, 248046]),
        (None, 2, [2]),
    ],
    ids=["gemma", "qwen", "single-stop"],
)
def test_text_accuracy_preserves_native_and_task_stops(tmp_path, native, tokenizer_eos, expected):
    if native is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": native}))
    lm = make_lm(tmp_path, tokenizer_eos, tokenizer_eos)
    lm._zmq_infer = Mock(return_value=torch.tensor([[7]]))

    for stop, wanted in [(["<eos>", "!"], [*expected, 42]), (["<eos>"], expected)]:
        lm._model_generate(torch.tensor([[3]]), max_length=10, stop=stop)
        assert sorted(lm._zmq_infer.call_args.kwargs["stop_token_ids"]) == sorted(wanted)


def test_native_stops_fall_back_to_tokenizer(tmp_path):
    lm = make_lm(tmp_path, config_eos=None, tokenizer_eos=2)
    assert lm.native_stop_token_ids == [2]


@pytest.mark.parametrize("known_absent", [False, True], ids=["unreachable", "known-absent"])
def test_offline_native_stops_require_known_absent_generation_config(tmp_path, monkeypatch, known_absent):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    commit = "0" * 40
    lm = make_lm("org/model", config_eos=1, tokenizer_eos=1, revision=commit)

    if known_absent:
        # The Hub client records a missing file with this marker.
        marker = tmp_path / "models--org--model" / ".no_exist" / commit / "generation_config.json"
        marker.parent.mkdir(parents=True)
        marker.touch()
        assert lm.native_stop_token_ids == [1]
    else:
        with pytest.raises(LocalEntryNotFoundError):
            _ = lm.native_stop_token_ids
