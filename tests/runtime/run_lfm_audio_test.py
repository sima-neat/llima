"""Run a required full-model test against a verified, already prepared fixture."""

import argparse
import os
from pathlib import Path

from prepare_lfm_audio_models import DEFAULT_ROOT, load_index, prepared


def main(binary, model):
    specs = {entry["model"]: entry for entry in load_index()}
    root = Path(os.environ.get("SIMA_TEST_LLIMA_LFM_AUDIO_ROOT", DEFAULT_ROOT))
    payload, manifest = prepared(root, specs[model])
    command = [str(Path(binary).resolve()), str(payload / "model"),
               str(payload / manifest["input"]["file"]), manifest["input"]["transcript"]]
    os.execv(command[0], command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    main(**vars(parser.parse_args()))
