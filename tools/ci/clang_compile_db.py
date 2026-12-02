#!/usr/bin/env python3
"""Write the clang 18 compile database for clang-tidy from the SDK build's GCC database.

The SDK build compiles with aarch64-linux-gnu-g++. Clang guesses an x86 target from that driver
and rejects GCC-only flags, so clang-tidy gets entries with `clang++-18
--target=aarch64-linux-gnu`, narrowing as a warning like GCC, and without those flags. Every
requested source must have a compile entry.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

# GCC only warns about narrowing in braced initializers; clang makes it an error by default.
DRIVER = ["clang++-18", "--target=aarch64-linux-gnu", "-Wno-c++11-narrowing"]
DROPPED = {"-mabi=lp64", "-flto=auto", "-fno-fat-lto-objects"}


# Include directories are normalized (`host/../../../runtime/include` becomes `runtime/include`) so
# that every header has one spelling: tools that merge fixes from several translation units by path
# would otherwise apply a header's fix once per spelling.
INCLUDE_FLAGS = ("-I", "-isystem", "-iquote")


def _normalized(path: str) -> str:
    return os.path.normpath(path) if os.path.isabs(path) else path


def to_clang_entry(entry: dict) -> dict:
    args = entry.get("arguments") or shlex.split(entry["command"])
    kept = []
    rest = iter(args[1:])
    for arg in rest:
        if arg in DROPPED or arg.startswith("--param="):
            continue
        if arg == "--param":
            next(rest, None)
            continue
        if arg in INCLUDE_FLAGS:
            kept += [arg, _normalized(next(rest, ""))]
            continue
        flag = next((f for f in INCLUDE_FLAGS if arg.startswith(f) and len(arg) > len(f)), None)
        kept.append(flag + _normalized(arg[len(flag):]) if flag else arg)
    # Last, so it wins over the build's -DNDEBUG: names used only inside assert() are checked too.
    return {"directory": entry["directory"], "file": entry["file"], "arguments": DRIVER + kept + ["-UNDEBUG"]}


def select_entries(entries: list[dict], sources: set[Path]) -> tuple[list[dict], set[Path]]:
    """The clang entries for the given absolute sources, and the sources without an entry."""
    selected, found = [], set()
    for entry in entries:
        source = (Path(entry["directory"]) / entry["file"]).resolve()
        if source in sources:
            selected.append(to_clang_entry(entry))
            found.add(source)
    return selected, sources - found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="the build's compile_commands.json")
    parser.add_argument("output", type=Path, help="where to write the clang compile_commands.json")
    parser.add_argument("sources", nargs="*", type=Path, help="source files to keep")
    args = parser.parse_args()
    entries = json.loads(args.database.read_text(encoding="utf-8"))
    selected, missing = select_entries(entries, {source.resolve() for source in args.sources})
    if missing:
        for source in sorted(missing):
            print(f"Source missing from compile database: {source}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
