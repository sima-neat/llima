import numpy as np
import pytest
import torch

from sima_lmm.host.zonos_generation import complete_codes, sample_delayed
from sima_lmm.model.zonos_backbone import BackboneState, ZonosBackbone

pytestmark = [pytest.mark.premerge, pytest.mark.compiler_unit]


def test_delayed_sampling_starts_from_prefill_and_drains_eos():
    lm = dict(n_codebooks=3, codebook_size=4, audio_pad_id=5, eoa_id=4, text_vocab=31)
    sampling = dict(
        repetition_window=8,
        repetition_codebooks=2,
        repetition_penalty=1.5,
        temperature=0.75,
        topk=1,
        top_p=0.9,
        min_p=0.0,
    )
    prompt = torch.tensor([[5, 5, 5, 31]], dtype=torch.int32)

    def logits(ids):
        scores = torch.full((3, 6), -20.0)
        scores[torch.arange(3), ids] = 10.0
        return scores

    expected = [
        [0, 5, 5],
        [1, 2, 5],
        [2, 3, 1],
        [3, 1, 0],
        [0, 1, 4],
        [1, 1, 2],
        [2, 1, 2],
        [3, 1, 2],
    ]
    consumed = []

    def step(row):
        assert row[0, :3].tolist() == expected[len(consumed)]
        consumed.append(row)
        return logits(expected[len(consumed)] if len(consumed) > 1 else [1, 2, 3])

    rows, eos = sample_delayed(logits([0, 2, 3]), step, prompt, lm, sampling, 12, 20)
    assert eos == 2 and len(consumed) == 7
    assert rows[:, :3].tolist() == expected
    assert complete_codes(rows, prompt[:0], eos, lm, 0).tolist() == [
        [0, 2, 1],
        [1, 3, 0],
    ]


def test_late_eos_column_shortens_the_complete_frame_range():
    lm = dict(n_codebooks=3, eoa_id=8, codebook_size=8)
    silence = torch.tensor([[0, 0, 0, 9], [1, 1, 1, 9]])
    rows = torch.tensor([[2, 3, 4, 9], [4, 5, 6, 9], [2, 8, 8, 9], [1, 0, 3, 9]])
    assert complete_codes(rows, silence, 1, lm, 2).shape == (0, 3)


def test_capacity_rejection_preserves_existing_cache():
    net = object.__new__(ZonosBackbone)
    net.c = {"dim": 4}
    cache = BackboneState(position=511, histories={0: np.ones((3, 4), np.float32)})
    for call in (
        lambda: net.block(np.zeros((128, 4)), 2, cache),
        lambda: net.prefill(np.zeros((2, 4)), cache),
    ):
        with pytest.raises(ValueError, match="context"):
            call()
    assert cache.position == 511 and np.all(cache.histories[0] == 1)
