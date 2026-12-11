"""Run both queue modes in fresh processes against an installed ZONOS package."""
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from array import array
from pathlib import Path

import pytest


def render(model_path):
    from sima_lmm.devkit.cpp_ext import ZonosModel
    from sima_lmm.devkit.utils import connect, disconnect

    connect(logging.WARNING)
    try:
        model = ZonosModel(Path(model_path))
        renders = []
        for _ in range(2):
            digest = hashlib.sha256()
            samples = 0
            first = None

            def consume(chunk):
                nonlocal first, samples
                if chunk and first is None:
                    first = time.perf_counter() - start
                samples += len(chunk)
                digest.update(array("f", chunk))

            start = time.perf_counter()
            model.synthesize("Good morning. Shall I open the blinds?", "Liesel", "en_us",
                             42, 256, consume, {})
            assert first is not None and samples > 0
            renders.append({"samples": samples, "sha256": digest.hexdigest(),
                            "first_audio_ms": round(first * 1000, 2)})
        return renders
    finally:
        # Release MLA buffers while Runner is still connected.
        if "model" in locals():
            del model
        disconnect()


@pytest.fixture
def model_path():
    path = os.environ.get("SIMA_TEST_ZONOS_MODEL")
    if not path:
        pytest.skip("Set SIMA_TEST_ZONOS_MODEL to an extracted ZONOS model directory")
    path = Path(path).resolve()
    assert (path / "devkit/zonos_parts.json").is_file()
    return path


def test_zonos_queued_and_unqueued_audio(tmp_path, model_path):
    runs = []
    for disable_queue in ("0", "1"):
        result = tmp_path / f"render-{disable_queue}.json"
        subprocess.run([sys.executable, __file__, model_path, str(result)], check=True, timeout=300,
                       env={**os.environ, "SIMA_LLIMA_RUN_DISABLE_QUEUE": disable_queue})
        runs.extend(json.loads(result.read_text()))
    assert len({(r["samples"], r["sha256"]) for r in runs}) == 1
    print("First audio in ms, queued cold/warm then blocking cold/warm:",
          [r["first_audio_ms"] for r in runs])


def test_zac_partial_final_chunk(model_path):
    from sima_lmm.devkit.cpp_ext import ZonosModel
    from sima_lmm.devkit.utils import connect, disconnect

    config = json.loads((model_path / "devkit/config.json").read_text())
    books = config["lm"]["n_codebooks"]
    prefix = min(config["generation"]["overlap_frames"], config["generation"]["silence_prefill_frames"])
    connect(logging.WARNING)
    model = None
    try:
        model = ZonosModel(model_path)
        # One full N4 chunk, followed by each possible remainder.
        for frames in range(4, 8):
            budget = frames - prefix + books - 1
            pcm = array("f")
            model.synthesize("Good morning. Shall I open the blinds?", "Liesel", "en_us",
                             42, budget, pcm.extend, {})
            assert len(pcm) == frames * config["codec"]["hop"]
    finally:
        del model
        disconnect()


def test_zac_decodes_fixed_codebooks(tmp_path, model_path):
    from sima_lmm.devkit.cpp_ext import ZonosModel
    from sima_lmm.devkit.utils import connect, disconnect

    # Replay known codes through the real decoder using its audio prefix. With ten
    # delayed codebooks, the first eleven of twenty prefix frames are fully fixed.
    devkit = tmp_path / "devkit"
    devkit.mkdir()
    (tmp_path / "elf_files").symlink_to(model_path / "elf_files")
    for asset in (model_path / "devkit").iterdir():
        if asset.name != "config.json":
            (devkit / asset.name).symlink_to(asset)
    config = json.loads((model_path / "devkit/config.json").read_text())
    config["generation"].update(silence_frame=[17 + 313 * book for book in range(10)],
                                silence_prefill_frames=20, overlap_frames=20)
    (devkit / "config.json").write_text(json.dumps(config))

    pcm = array("f")
    connect(logging.WARNING)
    model = None
    try:
        model = ZonosModel(tmp_path)
        model.synthesize("Hello.", "Liesel", "en_us", 42, 12, pcm.extend, {})
    finally:
        del model
        disconnect()

    # PCM16 samples from Zyphra/ZONOS3-Mini-hf (e39d30df), using
    # output_stage(decode_codes([silence_frame] * 20)). Compare inside the fixed prefix.
    expected = [167, -316, -424, 202, -31, -75, -27, -47, 296, 389, -168, 115, -29, 41, 35, -106,
                24, 210, -4, 91, -11, -15, 174, -141, -315, 154, 1, -42, -27, -59, 246, 256]
    actual = pcm[6000:6000 + 401 * len(expected):401]
    assert len(actual) == len(expected)
    error = sum((sample * 32768 - ref) ** 2 for sample, ref in zip(actual, expected))
    relative_error = (error / sum(ref * ref for ref in expected)) ** 0.5
    assert relative_error < 0.10, f"ZAC waveform relative error: {relative_error:.3f}"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(render(sys.argv[1])))
