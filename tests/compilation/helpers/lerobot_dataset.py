"""Tiny LeRobot datasets (16 x 16 videos at 10 fps) for fixture tests: v3 (many episodes per file)
or v2.1 (one data and one video file per episode)."""

import json
from pathlib import Path

import numpy as np


def _write_video(path: Path, images: list[np.ndarray]) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        for image in images:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_dataset(root: Path, cameras: tuple[str, ...] = ("observation.images.cam",), state: int = 2,
                  actions: int = 2, tasks: tuple[str, ...] = ("pick", "place"), lengths: tuple[int, ...] = (3, 4),
                  version: str = "v3.0", captions: tuple[str, ...] | None = None,
                  state_key: str = "observation.state", action_key: str = "action") -> Path:
    """Write the dataset under ``root``: episode i has lengths[i] frames and task tasks[i]; frame k
    of the whole dataset is grey level 30 * k (mod 256) in every camera. ``captions`` adds a per-frame
    text column "caption" (episode i's value captions[i]). ``version`` "v2.1" writes that layout.
    ``state_key`` and ``action_key`` name the state and action columns."""
    import pandas as pd

    (root / "meta").mkdir(parents=True)
    features = {key: {"dtype": "video", "shape": [16, 16, 3]} for key in cameras}
    features[state_key] = {"dtype": "float32", "shape": [state],
                                     "names": ["a", "b", "c", "d", "e", "f", "g", "h"][:state]}
    features[action_key] = {"dtype": "float32", "shape": [actions], "names": ["actions"]}
    if captions is not None:
        features["caption"] = {"dtype": "string", "shape": [1]}
    v21 = version.startswith("v2")
    info = {"codebase_version": version, "fps": 10, "robot_type": "toy", "features": features}
    if v21:
        info.update(chunks_size=1000,
                    data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                    video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    else:
        info.update(data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                    video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
    (root / "meta" / "info.json").write_text(json.dumps(info))
    episodes, rows, images, start = [], [], [], 0
    for episode, length in enumerate(lengths):
        entry = {"episode_index": episode, "length": length}
        if v21:
            entry["tasks"] = [tasks[episode]]
        else:
            entry.update({"data/chunk_index": 0, "data/file_index": 0})
            for key in cameras:
                entry.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                              f"videos/{key}/from_timestamp": start / 10,
                              f"videos/{key}/to_timestamp": (start + length) / 10})
        episodes.append(entry)
        for frame in range(length):
            values = [episode + frame / 10, 1.0 - frame] + [0.25 * i for i in range(state - 2)]
            row = {"episode_index": episode, "frame_index": frame, "timestamp": frame / 10,
                   "task_index": episode, state_key: values[:state],
                   action_key: [0.5 * frame + i for i in range(actions)]}
            if captions is not None:
                row["caption"] = captions[episode]
            rows.append(row)
            images.append(np.full((16, 16, 3), ((start + frame) * 30) % 256, np.uint8))
        start += length
    if v21:
        with open(root / "meta" / "tasks.jsonl", "w") as handle:
            for index, task in enumerate(tasks[:len(lengths)]):
                handle.write(json.dumps({"task_index": index, "task": task}) + "\n")
        with open(root / "meta" / "episodes.jsonl", "w") as handle:
            for entry in episodes:
                handle.write(json.dumps(entry) + "\n")
        offset = 0
        for episode, length in enumerate(lengths):
            mine = [row for row in rows if row["episode_index"] == episode]
            (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
            pd.DataFrame(mine).to_parquet(root / "data" / "chunk-000" / f"episode_{episode:06d}.parquet")
            for key in cameras:
                _write_video(root / "videos" / "chunk-000" / key / f"episode_{episode:06d}.mp4",
                             images[offset:offset + length])
            offset += length
        return root
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    pd.DataFrame({"task_index": list(range(len(tasks)))}, index=list(tasks)).to_parquet(root / "meta" / "tasks.parquet")
    pd.DataFrame(episodes).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    for key in cameras:
        _write_video(root / "videos" / key / "chunk-000" / "file-000.mp4", images)
    return root
