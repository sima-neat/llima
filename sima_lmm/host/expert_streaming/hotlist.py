"""Expert hot list for the streamed-MoE cache preload (expert_files/expert_hotlist.txt).

A hot list names experts most used first, one per line: "layer expert uses". The runtime fills its
cache from the top of the list before the first prompt, leaving preload.keep_free entries free.

Every supported model ships a fixed hot list (hotlists/<model>.txt.gz, gzip-compressed text),
counted from the routing of a fixed corpus of general prompts (chat, code, math, writing,
translation, reasoning, long context). It depends only on the checkpoint's routers, not on the
user's prompts, so no calibration is needed. llima-expert-records writes it, decompressed, into
the package.

The command line merges expert usage files written by the runtime (expert_streaming.debug
.usage_file, one line per expert: "layer expert uses cached last_use") into one hot list.
"""

import argparse
import gzip
from collections import Counter
from pathlib import Path

from sima_lmm.config.streamed_moe import supported_streamed_moe_model

HOT_LIST_FILE = "expert_hotlist.txt"


def shipped_hot_list(text_config: dict) -> Path | None:
    """The shipped hot list of a model (hotlists/<supported model name>.txt.gz), or None.

    Args:
        text_config: The checkpoint's language-model config (text_config of a VLM checkpoint).
    """
    name = supported_streamed_moe_model(text_config)
    path = Path(__file__).parent / "hotlists" / f"{name}.txt.gz"
    return path if name and path.is_file() else None


def install_hot_list(text_config: dict, records_dir: Path) -> Path | None:
    """Write the model's shipped hot list, decompressed, into the package's records directory.

    Args:
        text_config: The checkpoint's language-model config.
        records_dir: Package records directory (expert_files).

    Returns:
        The written hot list, or None if the model has none (the runtime then skips the preload).
    """
    source = shipped_hot_list(text_config)
    if source is None:
        return None
    target = Path(records_dir) / HOT_LIST_FILE
    target.write_bytes(gzip.decompress(source.read_bytes()))
    return target


def merge_usage(paths: list[Path]) -> list[tuple[int, int, int]]:
    """(layer, expert, uses) over all usage files, most used first (ties: lower layer, expert)."""
    uses: Counter[tuple[int, int]] = Counter()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            uses[(int(fields[0]), int(fields[1]))] += int(fields[2])
    return sorted(((layer, e, n) for (layer, e), n in uses.items() if n > 0), key=lambda r: (-r[2], r[0], r[1]))


def write_hot_list(rows: list[tuple[int, int, int]], path: Path) -> None:
    Path(path).write_text("".join(f"{layer} {e} {n}\n" for layer, e, n in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path, help="e.g. <package>/expert_files/expert_hotlist.txt")
    parser.add_argument("usage_files", type=Path, nargs="+")
    args = parser.parse_args()
    rows = merge_usage(args.usage_files)
    write_hot_list(rows, args.output)
    print(f"wrote {args.output}: {len(rows)} experts")


if __name__ == "__main__":
    main()
