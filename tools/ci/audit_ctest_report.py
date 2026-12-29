"""Require named CTest cases to have actually run and passed; retain no generated outputs."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def audit(report: Path, index: Path):
    required = ["runtime.lfm_audio." + item["model"] for item in json.loads(index.read_text())["models"]]
    if not required:
        raise ValueError("Required audio test index is empty")
    cases = list(ET.parse(report).iter("testcase"))
    for name in required:
        matches = [case for case in cases if case.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one result for required test {name}")
        case = matches[0]
        if case.get("status") != "run" or any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            raise ValueError(f"Required test did not run and pass: {name}")
        print(f"Required CTest passed: {name} ({case.get('time', '?')} s)")
        for line in case.findtext("system-out", "").splitlines():
            if line.startswith(("S2S ", "Independent Whisper TTS check: ")):
                print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    audit(args.report, args.index)


if __name__ == "__main__":
    main()
