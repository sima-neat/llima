"""Stop tokens sent to the Modalix text generation server."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sima_lmm.mole.modalixlm import ModalixLM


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
    lm = ModalixLM.__new__(ModalixLM)
    lm.pretrained = str(tmp_path)
    lm.revision = "main"
    lm.subfolder = ""
    lm._config = SimpleNamespace(eos_token_id=tokenizer_eos)
    lm.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [tokenizer_eos if text == "<eos>" else 42])
    lm._zmq_infer = Mock(return_value=torch.tensor([[7]]))

    for stop, wanted in [(["<eos>", "!"], [*expected, 42]), (["<eos>"], expected)]:
        lm._model_generate(torch.tensor([[3]]), max_length=10, stop=stop)
        assert sorted(lm._zmq_infer.call_args.kwargs["stop_token_ids"]) == sorted(wanted)
