"""Inspect a bundled ZONOS3-Mini checkpoint and emit its compiler input manifest."""

import argparse
import json
from pathlib import Path

from sima_lmm.hf.zonos import ZonosCheckpoint
from sima_lmm.preproc.zonos import ZonosFrontend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot",
        type=Path,
        help="HF snapshot containing config.json and tokenizer.json",
    )
    parser.add_argument("manifest", type=Path, help="output JSON file")
    args = parser.parse_args()
    frontend = ZonosFrontend(ZonosCheckpoint(args.snapshot))
    manifest = frontend.manifest()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
