"""A tiny LeRobot v3 dataset (two episodes, 16 x 16 videos at 10 fps) for fixture tests."""

import json
from pathlib import Path

import numpy as np


def write_dataset(root: Path, cameras: tuple[str, ...] = ("observation.images.cam",), state: int = 2,
                  actions: int = 2) -> Path:
    """Write the dataset under ``root``; frame k of every video is grey level 30 * k."""
    import av
    import pandas as pd

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    features = {key: {"dtype": "video", "shape": [16, 16, 3]} for key in cameras}
    features["observation.state"] = {"dtype": "float32", "shape": [state],
                                     "names": ["a", "b", "c", "d", "e", "f", "g", "h"][:state]}
    features["action"] = {"dtype": "float32", "shape": [actions], "names": ["actions"]}
    info = {"codebase_version": "v3.0", "fps": 10, "robot_type": "toy",
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pd.DataFrame({"task_index": [0, 1]}, index=["pick", "place"]).to_parquet(root / "meta" / "tasks.parquet")
    lengths = [3, 4]
    episodes, rows, start = [], [], 0
    for episode, length in enumerate(lengths):
        entry = {"episode_index": episode, "length": length, "data/chunk_index": 0, "data/file_index": 0}
        for key in cameras:
            entry.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                          f"videos/{key}/from_timestamp": start / 10, f"videos/{key}/to_timestamp": (start + length) / 10})
        episodes.append(entry)
        for frame in range(length):
            values = [episode + frame / 10, 1.0 - frame] + [0.25 * i for i in range(state - 2)]
            rows.append({"episode_index": episode, "frame_index": frame, "timestamp": frame / 10,
                         "task_index": episode, "observation.state": values[:state]})
        start += length
    pd.DataFrame(episodes).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    for key in cameras:
        video_dir = root / "videos" / key / "chunk-000"
        video_dir.mkdir(parents=True)
        with av.open(str(video_dir / "file-000.mp4"), "w") as container:
            stream = container.add_stream("libx264", rate=10)
            stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
            for index in range(sum(lengths)):
                image = np.full((16, 16, 3), index * 30, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    return root
