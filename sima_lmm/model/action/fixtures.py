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

LeRobot datasets v3: meta/info.json, meta/episodes/*.parquet, meta/tasks.parquet, data and
video files. Only episodes whose data and video files are present are used, so a partial
download works.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sima_lmm.model.action.host_engine import (
    assemble_prefix, camera_input, head_mask, image_processor_of, mrope_rows, prompt_text,
    transformed_camera_image,
)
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


@dataclass
class Frame:
    episode: int
    frame: int
    images: dict[str, np.ndarray]
    state: np.ndarray
    task: str


class LeRobotDataset:
    """The parts of a local LeRobot v3 dataset that fixtures need (no LeRobot dependency)."""

    def __init__(self, root: Path):
        import pyarrow.parquet as pq

        self.root = Path(root)
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"{root} is not a LeRobot dataset: meta/info.json not found")
        self.info = json.loads(info_path.read_text())
        if not str(self.info.get("codebase_version", "")).startswith("v3"):
            raise ValueError(f"{root}: LeRobot dataset {self.info.get('codebase_version')} is not supported; "
                             "convert it to v3")
        self.fps = float(self.info["fps"])
        self.features = self.info["features"]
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

    def _data_path(self, episode: dict) -> Path:
        return self.root / self.info["data_path"].format(
            chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"])

    def _video_path(self, episode: dict, key: str) -> Path:
        return self.root / self.info["video_path"].format(
            video_key=key, chunk_index=episode[f"videos/{key}/chunk_index"],
            file_index=episode[f"videos/{key}/file_index"])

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

        target = float(episode[f"videos/{key}/from_timestamp"]) + timestamp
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
    """Model camera key -> dataset video key, refused when one is missing.

    Args:
        rename: The checkpoint's rename_observations_processor map (dataset key -> model key);
            the dataset keys are found through its inverse. None or empty: same names.
    """
    inverse = {model: source for source, model in (rename or {}).items()}
    cameras = {key: inverse.get(key, key) for key in keys}
    missing = [video for video in cameras.values() if video not in dataset.video_keys]
    if missing:
        raise ValueError(f"The dataset has no camera {missing}; it has {dataset.video_keys}")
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


def _without_unit_axes(x: np.ndarray) -> np.ndarray:
    """An array without its leading size-1 axes (a graph input's batch and frame axes)."""
    while x.ndim > 2 and x.shape[0] == 1:
        x = x[0]
    return x


def write_stage_values(model, policy, sample: Path, image_processor: Any = None) -> None:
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
    _, pad, att = assemble_prefix(
        cfg, missing, lambda key: np.zeros((rows[key], width), np.float32), np.zeros((len(tokens), width), np.float32),
        np.zeros(width, np.float32) if cfg.prefix.has_state else None,
        constant_rows=lambda ids: np.zeros((len(ids), width), np.float32),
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


def write_fixtures(host, dataset: LeRobotDataset, out: Path, count: int, envelope: dict[str, Any],
                   seed: int = 0, rename: dict[str, str] | None = None) -> list[dict]:
    """Replay ``count`` dataset frames through the host model and write the fixtures.

    Args:
        rename: The checkpoint's camera renames (dataset key -> model key), see camera_map.
    """
    contract = host.contract
    keys = [camera["key"] for camera in contract["cameras"]]
    frames = dataset.frames(count, contract["state"]["key"], camera_map(dataset, keys, rename))
    lanes = host.cfg.head.action_lanes
    image_processor = image_processor_of(host.model, contract)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for index, frame in enumerate(frames):
        directory = out / f"s{index:02d}"
        for sub in ("request", "model", "expected"):
            (directory / sub).mkdir(parents=True, exist_ok=True)
        noise = rng.standard_normal((host.cfg.head.horizon, lanes)).astype(np.float32)
        try:
            result = host.run(frame.images, frame.state, frame.task, noise)
        except ValueError as error:
            raise ValueError(f"fixture {directory.name} (episode {frame.episode}, frame {frame.frame}, "
                             f"instruction {frame.task!r}): {error}") from error
        for key, image in frame.images.items():
            np.save(directory / "request" / f"{key}.npy", np.ascontiguousarray(image, np.uint8))
        np.save(directory / "request" / "state.npy", frame.state.astype(np.float32))
        (directory / "request" / "instruction.txt").write_text(frame.task)
        write_stage_values(host.model, host.policy, directory, image_processor)
        np.save(directory / "noise.npy", noise)
        np.save(directory / "expected" / "actions.npy", result.actions)
        np.save(directory / "expected" / "actions_norm.npy", result.actions_norm)
        samples.append({"id": directory.name, "episode": frame.episode, "frame": frame.frame,
                        "instruction": frame.task, "tokens": int(len(result.tokens))})
    document = {
        "schema": FIXTURES_SCHEMA,
        "dataset": {"name": dataset.root.name, "fingerprint": dataset.fingerprint(),
                    "episodes": len(dataset.episodes)},
        "reference": host.name,
        "envelope": envelope,
        "noise": {"distribution": "standard_normal", "seed": seed},
        "samples": samples,
    }
    (out / FIXTURES_FILE_NAME).write_text(json.dumps(document, indent=2))
    return samples


def check_recorded_requests(out: Path, requests: list[tuple[int, int, dict[str, np.ndarray], np.ndarray, str]]) -> None:
    """Refuse the fixtures under ``out`` unless their requests are ``requests``, read again from the
    dataset given now: (episode, frame, images, state, instruction) per fixture, in order."""
    samples = json.loads((out / FIXTURES_FILE_NAME).read_text())["samples"]
    again = ". Pass the dataset the fixtures were recorded from, or rebuild without resume"
    if len(samples) != len(requests):
        raise ValueError(f"{out} holds {len(samples)} fixtures; the dataset given now gives {len(requests)} requests"
                         + again)
    for sample, (episode, frame, images, state, task) in zip(samples, requests):
        request = out / sample["id"] / "request"
        if (sample["episode"], sample["frame"]) != (episode, frame):
            differs = f"the dataset now gives episode {episode}, frame {frame}"
        elif (request / "instruction.txt").read_text() != task:
            differs = "its instruction differs"
        elif not np.array_equal(np.load(request / "state.npy"), np.asarray(state, np.float32)):
            differs = "its state differs"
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


def fidelity_report(results: dict[str, tuple[np.ndarray, np.ndarray]], envelope: dict[str, Any]) -> dict[str, Any]:
    """The gate over fixtures and its breakdown, in model coordinates.

    Args:
        results: fixture id -> (actions of the run under test, expected actions), [horizon, dim].
        envelope: The fixtures' envelope (envelope_of).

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
    return {"gate": gate, "fixtures": fixtures, "dims": dims}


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
    return "\n".join(lines)
