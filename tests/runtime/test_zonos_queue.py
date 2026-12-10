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


def test_zonos_queued_and_unqueued_audio(tmp_path):
    path = os.environ.get("SIMA_TEST_ZONOS_MODEL")
    if not path:
        pytest.skip("Set SIMA_TEST_ZONOS_MODEL to an extracted ZONOS model directory")
    assert (Path(path) / "devkit/zonos_parts.json").is_file()
    runs = []
    for disable_queue in ("0", "1"):
        result = tmp_path / f"render-{disable_queue}.json"
        subprocess.run([sys.executable, __file__, path, str(result)], check=True, timeout=300,
                       env={**os.environ, "SIMA_LLIMA_RUN_DISABLE_QUEUE": disable_queue})
        runs.extend(json.loads(result.read_text()))
    assert len({(r["samples"], r["sha256"]) for r in runs}) == 1
    print("First audio in ms, queued cold/warm then blocking cold/warm:",
          [r["first_audio_ms"] for r in runs])


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(render(sys.argv[1])))
