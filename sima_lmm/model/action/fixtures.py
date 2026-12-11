"""Fixtures of a compiled action model, replayed from a LeRobot dataset (``llima-compile --data``).

Layout (read by the run-time engine's ActionModelTest), sima_files/fixtures/:

    fixtures.json                      dataset, reference and samples
    sNN/request/<camera key>.npy       uint8 HWC RGB (absent file = absent camera)
    sNN/request/state.npy              float32 [state size]
    sNN/request/instruction.txt
    sNN/model/tokens.npy               int32 valid instruction ids
    sNN/model/state_norm.npy           float32
    sNN/noise.npy                      float32 [horizon, action lanes]
    sNN/expected/actions.npy           float32 [horizon, action size], robot units
    sNN/expected/actions_norm.npy      float32 [horizon, action size], model coordinates

Policies with a flow source or a stop rule also record their discrete decisions (fixtures
written from episodes; fixtures.json then holds "episodes" and the envelope "decisions"):

    sNN/expected/template.npy          int32 [] the flow source's template
    sNN/expected/x0.npy                float32 [horizon, action lanes] the flow's start
    sNN/expected/stop.npy              uint8 [horizon] 1 = the stop rule holds the waypoint

With a template-mixture flow source, each fixtures.json sample also holds "template_margin", the
largest minus the second-largest shifted source logit of the reference (exact anchors), and, with
memory, "template_margin_request_frames", the same with the anchors snapped to the request frames.

Recorded episodes are consecutive requests of an episode from its first one; fixtures.json
"episodes" lists each one's steps in order. A policy with memory (a ``memory`` contract block)
reads what was executed before each request:

    sNN/request/history/actions.npy    float32 [n, action size] robot units, the actions executed
                                       since the previous request (none at the first)
    sNN/expected/segments.npy          int64 [m, 2] the request's events (executed steps, inclusive)
    sNN/expected/...                   anchors at the exact frames of the events' ends
    sNN/expected_request_frames/...    actions, actions_norm and decisions with the anchors snapped
                                       to the nearest request frame (what a request that carries no
                                       frames can compute)
    sNN/model/memory_<input>.npy       the memory encoder's inputs (request frames), without unit axes
    sNN/model/memory_rows.npy          float32 [slot rows, width] the rows it writes

LeRobot datasets, read by their meta/info.json codebase_version:

* v3: meta/episodes/*.parquet, meta/tasks.parquet, data and video files holding many episodes;
* v2.1: meta/episodes.jsonl, meta/tasks.jsonl, one data file and one video file per camera for
  each episode (an episode's video starts at its first frame).

Only episodes whose data and video files are present are used, so a partial download works.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action.host_engine import (
    assemble_prefix, camera_input, head_mask, image_processor_of, mrope_rows, prompt_text,
    transformed_camera_image,
)
from sima_lmm.logging import sima_log_warning
from sima_lmm.model.action.prefix_layout import SegmentKind, make_att_2d_masks, prefix_positions

FIXTURES_SCHEMA = 1
FIXTURES_FILE_NAME = "fixtures.json"


def dataset_camera_size(root: Path) -> tuple[int, int]:
    """(height, width) of a LeRobot dataset's cameras, from meta/info.json; all must match."""
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    sizes = {}
    for key, feature in info.get("features", {}).items():
        if feature.get("dtype") not in ("video", "image"):
            continue
        names, shape = list(feature.get("names") or []), list(feature["shape"])
        if "height" in names and "width" in names:
            sizes[key] = (int(shape[names.index("height")]), int(shape[names.index("width")]))
        else:  # LeRobot stores [height, width, channels]
            sizes[key] = (int(shape[0]), int(shape[1]))
    if not sizes:
        raise ValueError(f"{root}: meta/info.json describes no camera")
    if len(set(sizes.values())) != 1:
        raise ValueError(
            f"{root}: cameras have different sizes {sizes}; compile with ActionCompileOptions(camera_size=...) "
            "from LLiMa's Python API for a family that supports one camera size"
        )
    return next(iter(sizes.values()))


def value_names(feature: dict[str, Any]) -> list[str] | None:
    """A LeRobot feature's names with one entry per value, or None (LeRobot also stores a
    single axis label, or a dict of them)."""
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    size = int(np.prod(feature.get("shape", [0])))
    return [str(name) for name in names] if isinstance(names, list) and len(names) == size else None


def dataset_value_names(root: Path, key: str) -> list[str] | None:
    """value_names of a LeRobot dataset's feature, from meta/info.json; None without them."""
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    return value_names(info.get("features", {}).get(key, {}))


def _jsonl(path: Path):
    """The records of a JSON-lines file."""
    with open(path) as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass
class Frame:
    episode: int
    frame: int
    images: dict[str, np.ndarray]
    state: np.ndarray
    task: str


@dataclass
class Episode:
    """Consecutive requests of one episode from its first.

    Attributes:
        episode: The dataset's episode index.
        task: The instruction.
        images: Camera images of steps 0..T (the observation before action i); steps no request
            or exact anchor reads may be None.
        states: [T + 1, state size].
        actions: [T, action size] robot units, the action executed at each step.
        requests: Ascending steps of the requests, the first 0.
        environment: The environment's name, if the policy has one.
        expected: Per request, recorded expected values (actions, actions_norm, decisions,
            segments) that replace the host's exact-anchor run, or None.
        noise: Per request, the recorded standard-normal draws [horizon, lanes], or None (drawn
            from the seed).
    """
    episode: int
    task: str
    images: list[dict[str, np.ndarray] | None]
    states: np.ndarray
    actions: np.ndarray
    requests: list[int]
    environment: str | None = None
    expected: list[dict[str, np.ndarray]] | None = None
    noise: list[np.ndarray] | None = None


class LeRobotDataset:
    """The parts of a local LeRobot dataset (v3 or v2.1) that fixtures need (no LeRobot dependency)."""

    def __init__(self, root: Path):
        import pyarrow.parquet as pq

        self.root = Path(root)
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"{root} is not a LeRobot dataset: meta/info.json not found")
        self.info = json.loads(info_path.read_text())
        version = str(self.info.get("codebase_version", ""))
        if not (version.startswith("v3") or version.startswith("v2.1")):
            raise ValueError(f"{root}: LeRobot dataset {self.info.get('codebase_version')} is not supported; "
                             "convert it to v3 (v2.1 is read as well)")
        self.per_episode_files = version.startswith("v2")
        self.fps = float(self.info["fps"])
        self.features = self.info["features"]
        if self.per_episode_files:
            self.tasks = {int(row["task_index"]): str(row["task"])
                          for row in _jsonl(self.root / "meta" / "tasks.jsonl")}
            episodes = list(_jsonl(self.root / "meta" / "episodes.jsonl"))
        else:
            tasks = pq.read_table(self.root / "meta" / "tasks.parquet").to_pandas()
            self.tasks = {int(row["task_index"]): str(index) for index, row in tasks.iterrows()}
            episodes = []
            for path in sorted((self.root / "meta" / "episodes").rglob("*.parquet")):
                episodes += pq.read_table(path).to_pylist()
        self.episodes = [e for e in episodes if self._present(e)]
        self._tables: dict[tuple[Path, tuple[str, ...] | None], Any] = {}
        if not self.episodes:
            raise FileNotFoundError(f"{root}: no episode has its data and video files present")

    @property
    def video_keys(self) -> list[str]:
        return [key for key, feature in self.features.items() if feature.get("dtype") == "video"]

    def _chunk(self, episode: dict) -> int:
        """A v2.1 episode's chunk."""
        return int(episode["episode_index"]) // int(self.info.get("chunks_size", 1000))

    def _data_path(self, episode: dict) -> Path:
        if self.per_episode_files:
            return self.root / self.info["data_path"].format(
                episode_chunk=self._chunk(episode), episode_index=int(episode["episode_index"]))
        return self.root / self.info["data_path"].format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"])

    def _video_path(self, episode: dict, key: str) -> Path:
        if self.per_episode_files:
            return self.root / self.info["video_path"].format(
                episode_chunk=self._chunk(episode), video_key=key, episode_index=int(episode["episode_index"]))
        return self.root / self.info["video_path"].format(
            video_key=key, chunk_index=episode[f"videos/{key}/chunk_index"],
            file_index=episode[f"videos/{key}/file_index"])

    def _video_start(self, episode: dict, key: str) -> float:
        """Where the episode starts in its video file (0 in a v2.1 file of its own)."""
        return 0.0 if self.per_episode_files else float(episode[f"videos/{key}/from_timestamp"])

    def _present(self, episode: dict) -> bool:
        return self._data_path(episode).is_file() and all(
            self._video_path(episode, key).is_file() for key in self.video_keys)

    def _table(self, path: Path, columns: tuple[str, ...] | None = None):
        """A data file as a DataFrame, read once per (file, columns); LeRobot v3 packs many
        episodes into one file."""
        import pyarrow.parquet as pq

        key = (path, columns)
        if key not in self._tables:
            self._tables[key] = pq.read_table(path, columns=None if columns is None else list(columns)).to_pandas()
        return self._tables[key]

    def _rows(self, episode: dict, columns: tuple[str, ...] | None = None) -> list[dict]:
        table = self._table(self._data_path(episode), columns)
        rows = table[table["episode_index"] == episode["episode_index"]].sort_values("frame_index")
        return rows.to_dict("records")

    def _image(self, episode: dict, key: str, timestamp: float) -> np.ndarray:
        """The decoded video frame nearest to the episode's timestamp, uint8 HWC RGB."""
        # Frames are decoded with this code's own logic, not LeRobot's decoder. A fixture stays
        # valid whichever frame is picked: its expected actions are computed from these images.
        import av

        target = self._video_start(episode, key) + timestamp
        with av.open(str(self._video_path(episode, key))) as container:
            stream = container.streams.video[0]
            container.seek(max(0, int((target - 1.0) / stream.time_base)), stream=stream, backward=True)
            best, best_error = None, None
            for frame in container.decode(stream):
                error = abs(float(frame.pts * stream.time_base) - target)
                if best_error is None or error < best_error:
                    best, best_error = frame, error
                if float(frame.pts * stream.time_base) > target + 1.0 / self.fps:
                    break
        if best is None or best_error > 0.5 / self.fps:
            raise ValueError(f"No frame of {key} near t = {target:.3f} s")
        return best.to_ndarray(format="rgb24")

    def frames(self, count: int, state_key: str, cameras: dict[str, str]) -> list[Frame]:
        """``count`` frames spread over the present episodes.

        Args:
            cameras: model camera key -> dataset video key.
        """
        total = sum(int(e["length"]) for e in self.episodes)
        picks = sorted(set(np.linspace(0, total - 1, count).round().astype(int).tolist()))
        frames, offset = [], 0
        for episode in self.episodes:
            length = int(episode["length"])
            local = [p - offset for p in picks if offset <= p < offset + length]
            offset += length
            if not local:
                continue
            rows = self._rows(episode)
            for index in local:
                row = rows[index]
                frames.append(Frame(
                    episode=int(episode["episode_index"]), frame=int(row["frame_index"]),
                    images={key: self._image(episode, video, float(row["timestamp"]))
                            for key, video in cameras.items()},
                    state=np.asarray(row[state_key], np.float32),
                    task=self.tasks[int(row["task_index"])],
                ))
        return frames

    def episode_requests(self, count: int, requests: int, every: int, state_key: str, action_key: str,
                         cameras: dict[str, str], instructions: dict[int, str] | None = None,
                         instruction_column: str | None = None,
                         instruction: Callable[[dict[str, Any]], str] | None = None,
                         total: int | None = None) -> list[Episode]:
        """``count`` present episodes spread over them, each with ``requests`` consecutive requests
        ``every`` steps apart from its first frame (episodes too short are skipped and counted in
        the log); every frame up to the last request is decoded (exact anchors read them).

        Args:
            cameras: model camera key -> dataset video key.
            instructions: Episode index -> its instruction, instead of the dataset's.
            instruction_column: A per-frame text column holding the instruction (its value at the
                episode's first frame); None = the LeRobot task of that frame.
            instruction: Called with {"index", "dataset", "instruction" (as resolved above),
                "length"} for every picked episode before any frame is decoded; returns the
                instruction to record (it may raise to refuse the episode).
            total: Requests in all; the last episode keeps only the remainder (None: count x requests).
        """
        last = (requests - 1) * every
        candidates = [e for e in self.episodes if int(e["length"]) > last]
        if len(candidates) < len(self.episodes):
            sima_log_warning("Skipped %d of %d episodes shorter than %d frames (%d requests %d steps apart)",
                          len(self.episodes) - len(candidates), len(self.episodes), last + 1, requests, every)
        if len(candidates) < count:
            raise ValueError(f"{len(candidates)} episodes have {last + 1} frames for {requests} requests "
                             f"{every} steps apart; {count} asked")
        picks = sorted(set(np.linspace(0, len(candidates) - 1, count).round().astype(int).tolist()))
        chosen = []
        for pick in picks:
            entry = candidates[pick]
            rows = self._rows(entry)[:last + 1]
            index = int(entry["episode_index"])
            task = str(rows[0][instruction_column]) if instruction_column else self.tasks[int(rows[0]["task_index"])]
            task = (instructions or {}).get(index, task)
            if instruction is not None:
                task = instruction({"index": index, "dataset": self.root.name, "instruction": task,
                                    "length": int(entry["length"])})
            chosen.append((entry, rows, index, task))
        episodes = []
        for number, (entry, rows, index, task) in enumerate(chosen):
            steps = list(range(0, last + 1, every))
            if total is not None:
                steps = steps[:max(0, total - number * requests)]
            end = steps[-1] if steps else 0
            rows = rows[:end + 1]
            episodes.append(Episode(
                episode=index,
                task=task,
                images=[{key: self._image(entry, video, float(row["timestamp"])) for key, video in cameras.items()}
                        for row in rows],
                states=np.asarray([row[state_key] for row in rows], np.float32),
                actions=np.asarray([row[action_key] for row in rows[:end]], np.float32).reshape(
                    end, int(np.prod(self.features[action_key]["shape"]))),
                requests=steps,
            ))
        return [episode for episode in episodes if episode.requests]

    def rest_pose(self, state_key: str) -> list[float]:
        """Mean state at the start of the present episodes."""
        columns = ("episode_index", "frame_index", state_key)
        starts = []
        for path in sorted({self._data_path(e) for e in self.episodes}):
            table = self._table(path, columns)
            first = table.sort_values("frame_index").groupby("episode_index", sort=False).head(1)
            starts += [(int(row["episode_index"]), row[state_key]) for row in first.to_dict("records")]
        present = {int(e["episode_index"]) for e in self.episodes}
        starts = [np.asarray(state, np.float64) for episode, state in starts if episode in present]
        return np.mean(starts, axis=0).tolist()

    def fingerprint(self) -> str:
        digest = hashlib.sha256((self.root / "meta" / "info.json").read_bytes())
        for episode in self.episodes:
            digest.update(str(episode["episode_index"]).encode())
        return digest.hexdigest()


def dataset_key(available, key: str, rename: dict[str, str] | None = None) -> str | None:
    """The dataset key holding the model's ``key``: a key ``rename`` (dataset key -> model key) maps
    to it, else ``key`` itself; None when neither is ``available``."""
    sources = [source for source, model in (rename or {}).items() if model == key] + [key]
    return next((source for source in sources if source in available), None)


def robot_keys(dataset: LeRobotDataset, contract: dict[str, Any],
               rename: dict[str, str] | None = None) -> tuple[str, str]:
    """The dataset's state and action keys for the contract's (see dataset_key), refused when one is missing."""
    keys = []
    for key in (contract["state"]["key"], contract["actions"]["key"]):
        found = dataset_key(dataset.features, key, rename)
        if found is None:
            names = sorted({source for source, model in (rename or {}).items() if model == key} | {key})
            raise ValueError(f"The dataset has no {' or '.join(names)}; it has {sorted(dataset.features)}")
        keys.append(found)
    return keys[0], keys[1]


def robot_contract(dataset: LeRobotDataset, state_key: str, action_key: str) -> dict[str, Any]:
    """The policy contract's robot section from a dataset."""
    return {
        "joint_names": value_names(dataset.features.get(state_key, {})),
        "action_names": value_names(dataset.features.get(action_key, {})),
        "fps": dataset.fps,
        "rest_pose": dataset.rest_pose(state_key),
        "robot_type": dataset.info.get("robot_type"),
    }


def camera_map(dataset: LeRobotDataset, keys: list[str], rename: dict[str, str] | None = None) -> dict[str, str]:
    """Model camera key -> dataset video key (see dataset_key), refused when one is missing.

    Args:
        rename: Dataset key -> model key: the checkpoint's rename_observations_processor map and
            the family's dataset_rename. None or empty: same names.
    """
    cameras = {key: dataset_key(dataset.video_keys, key, rename) for key in keys}
    missing = [key for key, video in cameras.items() if video is None]
    if missing:
        raise ValueError(f"The dataset has no camera for {missing}; it has {dataset.video_keys}")
    return cameras


# The gate: per fixture, the cosine similarity and the mean absolute difference between the
# device's and the float reference's model-coordinate actions; their means over all fixtures
# must reach min_cosine and stay within max_mean_abs.
FLOAT_BAR = {"min_cosine": 0.999, "max_mean_abs": 0.01}
FIXED_POINT_BAR = {"min_cosine": 0.995, "max_mean_abs": 0.03}
# INT4 and INT8 weights share the fixed-point bar: which width holds it is the layer configuration's choice.
ENVELOPES = {"BF16": FLOAT_BAR, "A_BF16_W_INT8": FIXED_POINT_BAR, "A_BF16_W_INT4": FIXED_POINT_BAR}


def envelope_of(precisions: list[str]) -> dict[str, Any]:
    """The fidelity bar of a build: the float bar when every graph is BF16, else the fixed-point bar.
    "precision" names the loosest precision present (INT4, then INT8, then BF16). Fixtures written
    with "gate": false (earlier INT4 builds) stay report-only."""
    loosest = [p for p in ("A_BF16_W_INT4", "A_BF16_W_INT8") if p in precisions]
    precision = loosest[0] if loosest else "BF16"
    return {"precision": precision, "gate": True, "space": "model_coordinates", **ENVELOPES[precision]}


# Checks of a policy's discrete decisions, reported per fixture; "gate": false = report only.
TEMPLATE_CHECK = {"min_agreement": 1.0, "gate": False}
STOP_CHECK = {"tie_band": 0.02, "min_agreement": 1.0, "gate": False}
# The last waypoint's x, y, z distance in robot units.
ENDPOINT_CHECK = {"max_error": 0.5, "gate": False}


def decisions_of(contract: dict[str, Any], has_source: bool) -> dict[str, Any]:
    """The envelope's "decisions" for a policy: the template check with a flow source, the stop
    and endpoint checks with a stop rule; empty for other policies (no key is written)."""
    decisions: dict[str, Any] = {}
    if has_source:
        decisions["template"] = dict(TEMPLATE_CHECK)
    stop = contract.get("actions", {}).get("stop")
    if stop:
        decisions["stop"] = {**STOP_CHECK, "lane": int(stop["lane"]), "threshold": float(stop["threshold"])}
        decisions["endpoint"] = {**ENDPOINT_CHECK, "lanes": [d for d in range(int(contract["actions"]["size"]))
                                                             if d != int(stop["lane"])]}
    return decisions


def decision_values(result, cfg, contract: dict[str, Any]) -> dict[str, np.ndarray]:
    """A run's decisions as recorded in expected/: template and x0 with a flow source, stop with a
    stop rule. The template is the largest shifted logit, the lowest index on a tie."""
    from sima_lmm.model.action.conditioning import SOURCE_LOGITS
    from sima_lmm.model.action.host_engine import stop_mask

    values: dict[str, np.ndarray] = {}
    source = getattr(cfg, "flow_source", None)
    if source is not None and SOURCE_LOGITS in result.parts:
        logits = np.asarray(result.parts[SOURCE_LOGITS][0], np.float32).reshape(-1)
        values["template"] = np.asarray(np.argmax(logits + source.tables["logit_shift"]), np.int32)
        values["x0"] = np.asarray(result.parts["flow_source"][0], np.float32)
    stop = contract.get("actions", {}).get("stop")
    if stop:
        values["stop"] = stop_mask(result.actions, stop).astype(np.uint8)
    return values


def template_margin(result, cfg) -> float | None:
    """The gap between the largest and the second-largest shifted source logit of a run (how close
    the template check's pick was, see decision_values), or None without a template-mixture flow
    source (no source logits)."""
    from sima_lmm.model.action.conditioning import SOURCE_LOGITS

    source = getattr(cfg, "flow_source", None)
    if source is None or SOURCE_LOGITS not in result.parts:
        return None
    logits = np.asarray(result.parts[SOURCE_LOGITS][0], np.float32).reshape(-1)
    shifted = np.sort(logits + np.asarray(source.tables["logit_shift"], np.float32).reshape(-1))
    if shifted.size < 2:
        return None
    return float(shifted[-1] - shifted[-2])


def _without_unit_axes(x: np.ndarray) -> np.ndarray:
    """An array without its leading size-1 axes (a graph input's batch and frame axes)."""
    while x.ndim > 2 and x.shape[0] == 1:
        x = x[0]
    return x


def write_stage_values(model, policy, sample: Path, image_processor: Any = None,
                       embeds_valid: dict[str, int] | None = None) -> None:
    """The float host model's value at each host-side engine stage of one fixture, into
    ``sample/model/``, computed from ``sample/request/`` by the host's own preprocessing (no model
    run). Which files exist follows the contract, vla_config and the head's binds:

    * tokens.npy (int32 [n]), state_norm.npy (float32), prompt.txt: the instruction stage;
    * pixel_values/<camera key>.npy: each camera's encoder input, float32, without leading unit
      axes; transformed/<camera key>.npy (uint8 HWC) for cameras with an intermediate image;
    * valid.npy, image.npy, att.npy (uint8 [P]) and prefix_mask.npy (uint8 [P, P], 1 = visible);
    * mrope_real.npy and mrope_imag.npy (float32 [P, head_dim]) for an M-RoPE backbone, else
      positions.npy (int32 [P]);
    * mask_<m>.npy (float32 additive) for every mask:<m> a head port binds.

    ``embeds_valid`` gives the valid rows of each embeds segment in this request.
    """
    cfg, contract = model.cfg, policy.document
    request, out = sample / "request", sample / "model"
    out.mkdir(parents=True, exist_ok=True)
    instruction = (request / "instruction.txt").read_text()
    state = np.load(request / "state.npy").astype(np.float32)
    tokens, state_norm = policy.model_inputs(state, instruction)
    np.save(out / "tokens.npy", np.asarray(tokens, np.int32))
    np.save(out / "state_norm.npy", np.asarray(state_norm, np.float32))
    (out / "prompt.txt").write_text(prompt_text(instruction, state_norm, contract["instruction"]))

    present = set()
    for camera in contract["cameras"]:
        path = request / f"{camera['key']}.npy"
        if not path.is_file():
            continue
        present.add(camera["key"])
        image = np.load(path)
        (out / "pixel_values").mkdir(exist_ok=True)
        pixels = camera_input(image, camera, image_processor)
        np.save(out / "pixel_values" / f"{camera['key']}.npy", _without_unit_axes(pixels).astype(np.float32))
        if camera.get("resize") == "shortest_edge_crop":
            (out / "transformed").mkdir(exist_ok=True)
            np.save(out / "transformed" / f"{camera['key']}.npy", transformed_camera_image(image, camera))

    # The flags do not depend on the rows' values.
    width = cfg.backbone.lm_cfg.hidden_size
    rows = {segment.key: segment.rows for segment in cfg.prefix.segments}
    missing = {camera["key"] for camera in contract["cameras"]} - present
    starts = np.cumsum([0] + [segment.rows for segment in cfg.prefix.segments])
    written = {int(first): np.zeros((segment.rows, width), np.float32)
               for first, segment in zip(starts, cfg.prefix.segments)
               if segment.kind in (SegmentKind.STATE, SegmentKind.EMBEDS)}
    _, pad, att = assemble_prefix(
        cfg, missing, lambda key: np.zeros((rows[key], width), np.float32), np.zeros((len(tokens), width), np.float32),
        written, constant_rows=lambda ids: np.zeros((len(ids), width), np.float32), embeds_valid=embeds_valid,
    )
    image = np.concatenate([np.full(s.rows, s.kind == SegmentKind.IMAGE) for s in cfg.prefix.segments])
    image = np.pad(image, (0, pad.size - image.size)) & pad
    np.save(out / "valid.npy", pad.astype(np.uint8))
    np.save(out / "image.npy", image.astype(np.uint8))
    np.save(out / "att.npy", np.asarray(att).astype(np.uint8))
    np.save(out / "prefix_mask.npy", make_att_2d_masks(pad, att).astype(np.uint8))
    if cfg.backbone.lm_cfg.rope_cfg.rope_scaling.mrope_section:
        real, imag = mrope_rows(cfg, pad, tokens)
        np.save(out / "mrope_real.npy", real.astype(np.float32))
        np.save(out / "mrope_imag.npy", imag.astype(np.float32))
    else:
        np.save(out / "positions.npy", prefix_positions(pad))
    for part in model.head_parts():
        for shape, bind in part.inputs().values():
            if bind.startswith("mask:"):
                name = bind.removeprefix("mask:")
                mask = head_mask(cfg, pad, name).astype(np.float32)
                np.save(out / f"mask_{name}.npy", _without_unit_axes(mask.reshape(shape)))


def _instruction_limit(host) -> int | None:
    """The compiled instruction rows when the contract refuses longer prompts, else None."""
    spec = host.contract.get("instruction")
    if spec is None or spec.get("truncation", "right") != "none" or not hasattr(host, "policy"):
        return None
    return int(spec["max_tokens"])


def _prompt_tokens(host, text: str) -> int:
    """About how many prompt tokens an instruction needs (exact when it fits)."""
    state = np.zeros(int(host.contract["state"]["size"]), np.float32)
    try:
        return len(host.policy.model_inputs(state, text)[0])
    except ValueError:
        return len(host.policy.tokenizer(text, add_special_tokens=False)["input_ids"]) + \
            int(host.contract["instruction"]["max_tokens"])


def check_episode_instruction(host, episode: int, environment: str | None, text: str) -> None:
    """Refuse a recorded episode whose instruction needs more prompt tokens than the compiled
    instruction rows when the contract does not truncate, naming the episode and the remedies."""
    limit = _instruction_limit(host)
    if limit is None:
        return
    tokens = _prompt_tokens(host, text)
    if tokens > limit:
        where = f"episode {episode}" + (f" (environment {environment})" if environment else "")
        raise ValueError(f"{where}: its instruction needs about {tokens} prompt tokens; the model is compiled for "
                         f"{limit} ({text[:80]!r}). Compile with more instruction rows (llima-compile "
                         "--max_instruction_tokens, at most the trained length) or return a shorter instruction "
                         "for this episode from get_episode_instruction(model_properties, episode) in the -c "
                         "configuration file")


def check_instruction_room(host, dataset: LeRobotDataset) -> None:
    """Refuse a dataset with an instruction longer than the compiled instruction rows when the
    contract does not truncate (the engine would refuse that request)."""
    spec = host.contract.get("instruction")
    if _instruction_limit(host) is None:
        return
    longest, task = 0, ""
    for text in set(dataset.tasks.values()):
        tokens = _prompt_tokens(host, text)
        if tokens > longest:
            longest, task = tokens, text
    if longest > int(spec["max_tokens"]):
        raise ValueError(f"The dataset's longest instruction needs about {longest} prompt tokens; the model is "
                         f"compiled for {spec['max_tokens']} ({task[:80]!r}...). Compile with more instruction "
                         "rows (max_instruction_tokens, llima-compile --max_instruction_tokens) or a family "
                         "default that covers the dataset")


def write_fixtures(host, dataset: LeRobotDataset, out: Path, count: int, envelope: dict[str, Any],
                   seed: int = 0, rename: dict[str, str] | None = None, episodes: bool = False, requests: int = 1,
                   every: int | None = None, instructions: dict[tuple[str | None, int], str] | None = None,
                   instruction_column: str | None = None,
                   episode_instruction: Callable[[dict[str, Any]], str | None] | None = None,
                   total: int | None = None) -> list[dict]:
    """Replay ``count`` dataset frames through the host model and write the fixtures.

    Args:
        rename: Dataset key -> model key (the checkpoint's renames and the family's
            dataset_rename), see dataset_key.
        episodes: Record episodes: ``count`` episodes of ``requests`` consecutive requests from
            the first frame, ``every`` steps apart (default: the action horizon); the
            fixtures.json "episodes" index gives their order, and the policy's decisions are
            recorded (decisions_of, decision_values). See record_episodes.
        instructions: (environment, episode index) -> the instruction of a recorded episode,
            instead of the dataset's task.
        instruction_column: A per-frame text column holding a recorded episode's instruction;
            None = the LeRobot task.
        episode_instruction: Called once per recorded episode with {"index", "environment",
            "dataset", "instruction" (the dataset's), "length"}; returns the instruction to record,
            or None to keep the dataset's.
        total: Recorded requests in all: ``count`` episodes, the last one cut to the remainder.

    Recorded episodes are checked one by one (check_episode_instruction) before any request
    runs; single requests are checked over the dataset's tasks (check_instruction_room).
    """
    contract = host.contract
    if not episodes:
        check_instruction_room(host, dataset)
    keys = [camera["key"] for camera in contract["cameras"]]
    cameras = camera_map(dataset, keys, rename)
    state_key, action_key = robot_keys(dataset, contract, rename)
    document = {
        "schema": FIXTURES_SCHEMA,
        "dataset": {"name": dataset.root.name, "fingerprint": dataset.fingerprint(),
                    "episodes": len(dataset.episodes)},
        "reference": host.name,
    }
    if episodes:
        recorded = _recorded_episodes(
            dataset, contract, count, cameras, (state_key, action_key), requests, every or host.cfg.head.horizon,
            instructions, instruction_column, episode_instruction, total,
            check=lambda index, environment, text: check_episode_instruction(host, index, environment, text))
        return record_episodes(host, recorded, out, envelope, seed, document)
    frames = dataset.frames(count, state_key, cameras)
    lanes = host.cfg.head.horizon, host.cfg.head.action_lanes
    image_processor = image_processor_of(host.model, contract)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, frame in enumerate(frames):
        directory = out / f"s{index:02d}"
        for sub in ("request", "model", "expected"):
            (directory / sub).mkdir(parents=True, exist_ok=True)
        noise = rng.standard_normal(lanes).astype(np.float32)
        try:
            result = host.run(frame.images, frame.state, frame.task, noise)
        except ValueError as error:
            raise ValueError(f"fixture {directory.name} (episode {frame.episode}, frame {frame.frame}, "
                             f"instruction {frame.task!r}): {error}") from error
        _write_request(directory, frame.images, frame.state, frame.task)
        write_stage_values(host.model, host.policy, directory, image_processor)
        np.save(directory / "noise.npy", noise)
        np.save(directory / "expected" / "actions.npy", result.actions)
        np.save(directory / "expected" / "actions_norm.npy", result.actions_norm)
        entry = {"id": directory.name, "episode": frame.episode, "frame": frame.frame,
                 "instruction": frame.task, "tokens": int(len(result.tokens))}
        margin = template_margin(result, host.cfg)
        if margin is not None:
            entry["template_margin"] = margin
        samples.append(entry)
    document.update({"envelope": envelope, "noise": {"distribution": "standard_normal", "seed": seed},
                     "samples": samples})
    (out / FIXTURES_FILE_NAME).write_text(json.dumps(document, indent=2))
    return samples


def _recorded_episodes(dataset: LeRobotDataset, contract: dict[str, Any], count: int, cameras: dict[str, str],
                       keys: tuple[str, str], requests: int, every: int,
                       instructions: dict[tuple[str | None, int], str] | None, instruction_column: str | None,
                       episode_instruction: Callable[[dict[str, Any]], str | None] | None, total: int | None,
                       check: Callable[[int, str | None, str], None] | None = None) -> list[Episode]:
    """The episodes write_fixtures records (see its arguments); ``check`` is called with each
    episode's index, environment and instruction before any frame is decoded."""
    environment = contract.get("environment")
    own = {index: text for (name, index), text in (instructions or {}).items() if name == environment}

    def instruction(episode: dict[str, Any]) -> str:
        text = episode["instruction"]
        if episode_instruction is not None:
            given = episode_instruction({**episode, "environment": environment})
            if given is not None and not isinstance(given, str):
                raise ValueError(f"episode {episode['index']}: get_episode_instruction returned a "
                                 f"{type(given).__name__}; expected a str or None")
            text = text if given is None else given
        if check is not None:
            check(episode["index"], environment, text)
        return text

    recorded = dataset.episode_requests(count, requests, every, *keys, cameras, own, instruction_column,
                                        instruction, total)
    for episode in recorded:
        episode.environment = environment
    return recorded


def dataset_requests(dataset: LeRobotDataset, contract: dict[str, Any], horizon: int, count: int,
                     rename: dict[str, str] | None = None, episodes: bool = False, requests: int = 1,
                     every: int | None = None, instructions: dict[tuple[str | None, int], str] | None = None,
                     instruction_column: str | None = None,
                     episode_instruction: Callable[[dict[str, Any]], str | None] | None = None,
                     total: int | None = None) -> list[tuple]:
    """The requests write_fixtures records from ``dataset`` with the same arguments, without a
    model run: (episode, frame, images, state, instruction, the actions executed since the previous
    request of a recorded episode or None) per fixture, in order."""
    cameras = camera_map(dataset, [camera["key"] for camera in contract["cameras"]], rename)
    state_key, action_key = robot_keys(dataset, contract, rename)
    if not episodes:
        return [(f.episode, f.frame, f.images, f.state, f.task, None)
                for f in dataset.frames(count, state_key, cameras)]
    recorded = _recorded_episodes(dataset, contract, count, cameras, (state_key, action_key), requests,
                                  every or horizon, instructions, instruction_column, episode_instruction, total)
    return [(e.episode, step, e.images[step], e.states[step], e.task, e.actions[previous:step])
            for e in recorded for previous, step in zip([0, *e.requests], e.requests)]


def _write_request(directory: Path, images: dict[str, np.ndarray], state: np.ndarray, task: str) -> None:
    (directory / "request").mkdir(parents=True, exist_ok=True)
    for key, image in images.items():
        np.save(directory / "request" / f"{key}.npy", np.ascontiguousarray(image, np.uint8))
    np.save(directory / "request" / "state.npy", np.asarray(state, np.float32))
    (directory / "request" / "instruction.txt").write_text(task)


def _memory_writer(host):
    """(the memory encoder part, its spec, age table, prompt rows), or None without memory."""
    from sima_lmm.model.action.memory_encoder import (
        MEMORY_AGE_TABLE, MEMORY_PROMPT_TABLE, EventMemoryEncoderModel,
    )

    for part in host.model.head_parts():
        if isinstance(part, EventMemoryEncoderModel):
            tables = part.host_tables()
            return part, part.spec, tables[MEMORY_AGE_TABLE], tables.get(MEMORY_PROMPT_TABLE)
    return None


def record_episodes(host, episodes: list[Episode], out: Path, envelope: dict[str, Any], seed: int = 0,
                    document: dict[str, Any] | None = None) -> list[dict]:
    """Write each episode's requests as fixtures sNN in order, with the history each request
    carries (the actions executed since the previous one) and fixtures.json's "episodes" index.

    A policy with memory reads, at the request of step t, the events of the executed rows
    normalize(actions[:t]) (memory_encoder.episode_events). ``expected/`` holds the run with the
    events' anchors at their exact frames (or the episode's recorded expected values); the stage
    values and ``expected_request_frames/`` the run with the anchors snapped to the nearest request
    frame, which is what a request carrying no frames gives.
    """
    from sima_lmm.model.action.host_engine import normalize
    from sima_lmm.model.action.memory_encoder import (
        MemoryRule, episode_events, memory_events, memory_inputs,
    )

    contract = host.contract
    envelope = {**envelope, "decisions": decisions_of(contract, getattr(host.cfg, "flow_source", None) is not None)}
    lanes = host.cfg.head.horizon, host.cfg.head.action_lanes
    image_processor = image_processor_of(host.model, contract)
    memory = _memory_writer(host) if "memory" in contract else None
    if memory is not None:
        part, spec, ages, prompt = memory
        rule = MemoryRule.from_contract(contract["memory"])
        # The anchors are the vision rows of the one camera's frames (as the engine takes them).
        cameras = [segment.key for segment in host.cfg.prefix.segments if segment.kind == SegmentKind.IMAGE]
        if len(cameras) != 1:
            raise ValueError(f"memory anchors need exactly one camera in the prefix, found {len(cameras)}")
        camera = cameras[0]
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    samples, index_entries = [], []
    for number, episode in enumerate(episodes):
        steps, features = [], {}

        def anchor(step: int) -> np.ndarray:
            if step not in features:
                if episode.images[step] is None:
                    raise ValueError(f"episode {episode.episode}: no frame of step {step} for an anchor")
                features[step] = host.vision_rows(camera, episode.images[step][camera])
            return features[step]

        for position, step in enumerate(episode.requests):
            directory = out / f"s{len(samples):02d}"
            for sub in ("request", "model", "expected"):
                (directory / sub).mkdir(parents=True, exist_ok=True)
            noise = rng.standard_normal(lanes).astype(np.float32)
            if episode.noise is not None:
                noise = np.asarray(episode.noise[position], np.float32).reshape(lanes)
            images, state = episode.images[step], episode.states[step]
            previous = episode.requests[position - 1] if position else 0
            history = np.asarray(episode.actions[previous:step], np.float32).reshape(
                step - previous, int(contract["actions"]["size"]))
            runs = {"expected": {}, "expected_request_frames": {}}
            embeds_valid = None
            if memory is not None:
                rows = normalize(episode.actions[:step], contract["normalization"]["action"]).astype(np.float32)
                for name, anchors, frames in (("expected", "exact", range(step + 1)),
                                              ("expected_request_frames", "request", episode.requests[:position + 1])):
                    if name == "expected" and episode.expected is not None:
                        continue
                    events = episode_events(rows, frames, rule, anchors)
                    valid = spec.valid_rows(len(events))
                    inputs = memory_inputs(spec, memory_events(rows, events, anchor), ages, prompt)
                    runs[name] = {"events": events, "inputs": inputs, "valid": valid}
            try:
                results = {}
                for name, run in runs.items():
                    if memory is None and name != "expected":
                        continue
                    if name == "expected" and episode.expected is not None:
                        continue
                    extra = {} if memory is None else {"inputs": run["inputs"], "embeds_valid": {part.PART: run["valid"]}}
                    results[name] = host.run(images, state, episode.task, noise, **extra)
            except ValueError as error:
                raise ValueError(f"fixture {directory.name} (episode {episode.episode}, step {step}, "
                                 f"instruction {episode.task!r}): {error}") from error
            _write_request(directory, images, state, episode.task)
            (directory / "request" / "history").mkdir(exist_ok=True)
            np.save(directory / "request" / "history" / "actions.npy", history)
            staged = runs["expected_request_frames"] if memory is not None else {}
            write_stage_values(host.model, host.policy, directory, image_processor,
                               {part.PART: staged["valid"]} if memory is not None else None)
            np.save(directory / "noise.npy", noise)
            for name, result in results.items():
                (directory / name).mkdir(exist_ok=True)
                np.save(directory / name / "actions.npy", result.actions)
                np.save(directory / name / "actions_norm.npy", result.actions_norm)
                for key, value in decision_values(result, host.cfg, contract).items():
                    np.save(directory / name / f"{key}.npy", value)
            if episode.expected is not None:
                for key, value in episode.expected[position].items():
                    np.save(directory / "expected" / f"{key}.npy", value)
            tokens = int(len(next(iter(results.values())).tokens))
            entry = {"id": directory.name, "episode": episode.episode, "frame": step,
                     "instruction": episode.task, "tokens": tokens}
            # The reference's template margins: exact anchors, then request-frame anchors.
            for name, key in (("expected", "template_margin"),
                              ("expected_request_frames", "template_margin_request_frames")):
                margin = template_margin(results[name], host.cfg) if name in results else None
                if margin is not None:
                    entry[key] = margin
            if memory is not None:
                events = staged["events"]
                np.save(directory / "expected" / "segments.npy",
                        np.asarray([(e.start, e.end) for e in events], np.int64).reshape(-1, 2))
                for key, value in staged["inputs"].items():
                    np.save(directory / "model" / f"{key}.npy", _without_unit_axes(value))
                if events:
                    rows_written = results["expected_request_frames"].parts.get(f"embeds:{part.PART}") or \
                        results["expected_request_frames"].parts.get(part.model_name)
                    if rows_written is not None:
                        np.save(directory / "model" / "memory_rows.npy",
                                np.asarray(rows_written[0], np.float32).reshape(spec.rows, -1))
                entry.update({"events": len(events), "embeds_valid": staged["valid"]})
            samples.append(entry)
            steps.append(directory.name)
        index_entries.append({"id": f"e{number:02d}", "environment": episode.environment,
                              "episode": episode.episode, "steps": steps})
    document = dict(document or {"schema": FIXTURES_SCHEMA, "reference": host.name})
    document.update({"envelope": envelope, "noise": {"distribution": "standard_normal", "seed": seed},
                     "samples": samples, "episodes": index_entries})
    (out / FIXTURES_FILE_NAME).write_text(json.dumps(document, indent=2))
    return samples


def check_recorded_requests(out: Path, requests: list[tuple]) -> None:
    """Refuse the fixtures under ``out`` unless their requests are ``requests``, read again from the
    dataset given now (see dataset_requests)."""
    samples = json.loads((out / FIXTURES_FILE_NAME).read_text())["samples"]
    again = ". Pass the dataset the fixtures were recorded from, or rebuild without resume"
    if len(samples) != len(requests):
        raise ValueError(f"{out} holds {len(samples)} fixtures; the dataset given now gives {len(requests)} requests"
                         + again)
    for sample, (episode, frame, images, state, task, history) in zip(samples, requests):
        request = out / sample["id"] / "request"
        if (sample["episode"], sample["frame"]) != (episode, frame):
            differs = f"the dataset now gives episode {episode}, frame {frame}"
        elif (request / "instruction.txt").read_text() != task:
            differs = "its instruction differs"
        elif not np.array_equal(np.load(request / "state.npy"), np.asarray(state, np.float32)):
            differs = "its state differs"
        elif history is not None and not np.array_equal(np.load(request / "history" / "actions.npy").reshape(-1),
                                                         np.asarray(history, np.float32).reshape(-1)):
            differs = "the actions executed since the previous request differ"
        else:
            changed = [key for key, image in images.items() if not (request / f"{key}.npy").is_file()
                       or not np.array_equal(np.load(request / f"{key}.npy"), image)]
            differs = f"its {changed[0]} image differs" if changed else None
        if differs:
            raise ValueError(f"fixture {sample['id']} (episode {sample['episode']}, frame {sample['frame']}) was "
                             f"recorded from another dataset: {differs}" + again)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else float(np.array_equal(a, b))


def _switches(values: np.ndarray, jump: float) -> list[int]:
    """Steps whose value has the other sign than the step before, by more than ``jump``."""
    return [t for t in range(1, len(values))
            if np.sign(values[t]) != np.sign(values[t - 1]) and abs(values[t] - values[t - 1]) > jump]


def decision_report(decisions: dict[str, dict[str, tuple[Any, Any]]], spec: dict[str, Any]) -> dict[str, Any]:
    """The decision checks of the envelope's "decisions" over fixtures.

    Args:
        decisions: fixture id -> {"template": (tested, expected) ints, "actions": (tested,
            expected) robot-unit actions [horizon, dim]}; a check whose values are absent is skipped.
        spec: The envelope's "decisions" (decisions_of).

    Returns per check its agreement or worst error, the fixtures that miss, and "pass" for checks
    whose "gate" is true. Stop values within tie_band of the threshold are reported as ties, not
    misses.
    """
    ids = sorted(decisions)
    report: dict[str, Any] = {}
    if "template" in spec:
        pairs = {f: decisions[f]["template"] for f in ids if "template" in decisions[f]}
        if pairs:
            misses = [f for f, (got, want) in pairs.items() if int(got) != int(want)]
            entry = {"agreement": 1 - len(misses) / len(pairs), "misses": misses}
            if spec["template"].get("gate"):
                entry["pass"] = entry["agreement"] >= spec["template"]["min_agreement"]
            report["template"] = entry
    actions = {f: tuple(np.asarray(a, np.float64) for a in decisions[f]["actions"]) for f in ids
               if "actions" in decisions[f]}
    if "stop" in spec and actions:
        lane, threshold, band = spec["stop"]["lane"], spec["stop"]["threshold"], spec["stop"]["tie_band"]
        agree, total, misses, ties = 0, 0, [], []
        for f, (got, want) in actions.items():
            for step in range(want.shape[0]):
                if abs(want[step, lane] - threshold) <= band:
                    ties.append({"id": f, "step": step})
                    continue
                total += 1
                if (got[step, lane] > threshold) == (want[step, lane] > threshold):
                    agree += 1
                else:
                    misses.append({"id": f, "step": step})
        entry = {"agreement": agree / total if total else 1.0, "misses": misses, "ties": ties}
        if spec["stop"].get("gate"):
            entry["pass"] = entry["agreement"] >= spec["stop"]["min_agreement"]
        report["stop"] = entry
    if "endpoint" in spec and actions:
        lanes = spec["endpoint"]["lanes"]
        errors = {f: float(np.linalg.norm(got[-1, lanes] - want[-1, lanes])) for f, (got, want) in actions.items()}
        worst = max(errors, key=errors.get)
        entry = {"max_error": errors[worst], "worst": worst}
        if spec["endpoint"].get("gate"):
            entry["pass"] = errors[worst] <= spec["endpoint"]["max_error"]
        report["endpoint"] = entry
    return report


def fidelity_report(results: dict[str, tuple[np.ndarray, np.ndarray]], envelope: dict[str, Any],
                    decisions: dict[str, dict[str, tuple[Any, Any]]] | None = None) -> dict[str, Any]:
    """The gate over fixtures and its breakdown, in model coordinates.

    Args:
        results: fixture id -> (actions of the run under test, expected actions), [horizon, dim].
        envelope: The fixtures' envelope (envelope_of).
        decisions: Per fixture the decisions of the tested and the expected run (decision_report);
            reported only when the envelope has "decisions".

    Returns the gate (means of per-fixture cosine and mean absolute error against the
    envelope), per-dimension cosine and mean error, the worst element of each fixture, and for
    every dimension whose expected values change sign by more than half the dimension's range
    (a switch-like action), the steps of those changes in the expected and in the tested run.
    """
    ids = sorted(results)
    fixtures = []
    for fixture in ids:
        got, want = (np.asarray(a, np.float64) for a in results[fixture])
        diff = np.abs(got - want)
        step, dim = np.unravel_index(int(diff.argmax()), diff.shape)
        fixtures.append({"id": fixture, "cosine": _cosine(got, want), "mean_abs": float(diff.mean()),
                         "worst": {"abs": float(diff.max()), "step": int(step), "dim": int(dim)}})
    wants = np.stack([results[f][1] for f in ids])
    dims = []
    for d in range(wants.shape[-1]):
        jump = 0.5 * float(wants[..., d].max() - wants[..., d].min())
        entry = {"dim": d,
                 "cosine": float(np.mean([_cosine(results[f][0][:, d], results[f][1][:, d]) for f in ids])),
                 "mean_abs": float(np.mean([np.abs(results[f][0][:, d] - results[f][1][:, d]).mean() for f in ids]))}
        switches = {f: (_switches(results[f][1][:, d], jump), _switches(results[f][0][:, d], jump)) for f in ids}
        if jump > 0 and any(expected for expected, _ in switches.values()):
            entry["switches"] = {f: {"expected": e, "got": g} for f, (e, g) in switches.items()}
        dims.append(entry)
    cosine = float(np.mean([f["cosine"] for f in fixtures]))
    mean_abs = float(np.mean([f["mean_abs"] for f in fixtures]))
    gate = {"cosine": cosine, "mean_abs": mean_abs}
    if envelope.get("gate"):
        gate["pass"] = cosine >= envelope["min_cosine"] and mean_abs <= envelope["max_mean_abs"]
    report = {"gate": gate, "fixtures": fixtures, "dims": dims}
    if envelope.get("decisions") and decisions:
        report["decisions"] = decision_report(decisions, envelope["decisions"])
        if "pass" in gate:
            gate["pass"] = gate["pass"] and all(c.get("pass", True) for c in report["decisions"].values())
    return report


def format_fidelity(report: dict[str, Any]) -> str:
    """fidelity_report as text."""
    gate = report["gate"]
    verdict = "" if "pass" not in gate else (" PASS" if gate["pass"] else " MISS")
    lines = [f"gate: mean cosine {gate['cosine']:.6f}, mean |diff| {gate['mean_abs']:.4f}{verdict}"]
    for f in report["fixtures"]:
        w = f["worst"]
        lines.append(f"{f['id']}: cosine {f['cosine']:.6f} mean |diff| {f['mean_abs']:.4f} "
                     f"worst {w['abs']:.4f} at step {w['step']} dim {w['dim']}")
    for d in report["dims"]:
        line = f"dim {d['dim']}: cosine {d['cosine']:.6f} mean |diff| {d['mean_abs']:.4f}"
        if "switches" in d:
            line += "; switch steps (expected -> got): " + ", ".join(
                f"{f} {s['expected']} -> {s['got']}" for f, s in d["switches"].items())
        lines.append(line)
    for name, check in report.get("decisions", {}).items():
        verdict = "" if "pass" not in check else (" PASS" if check["pass"] else " MISS")
        if name == "endpoint":
            lines.append(f"decision endpoint: max error {check['max_error']:.4f} ({check['worst']}){verdict}")
        else:
            extra = f", {len(check['ties'])} ties" if check.get("ties") else ""
            lines.append(f"decision {name}: agreement {check['agreement']:.4f}, "
                         f"{len(check['misses'])} misses{extra}{verdict}")
    return "\n".join(lines)
