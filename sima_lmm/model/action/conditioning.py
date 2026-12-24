"""Flow-matching schedule, flow source and timestep conditioning tables of action heads.

The denoising time of each step is a compile-time constant, so everything the head
computes from the time alone is folded into a per-step table (row k = step k) at
compile time, in FP64, and stored as FP32.

The flow starts at x0 = the request's standard-normal draws (source "normal"), or at a
point the host forms from those draws and the outputs of a request-phase graph (source
"template_mixture"); ``flow_start`` is the single statement of that math.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class Conditioning:
    """How the head is conditioned on the denoising time."""
    # Time MLP -> adaptive RMSNorm modulation in every expert layer (pi0.5).
    ADARMS = "adarms"
    # Linear([action_embedding ; time_embedding]) -> act -> Linear (pi0, SmolVLA).
    CONCAT_MLP = "concat_mlp"
    NONE = "none"

    ALL = (ADARMS, CONCAT_MLP, NONE)


def euler_times(num_steps: int, t_start: float, dt: float) -> np.ndarray:
    """Time of each Euler step, t_k = t_start + k * dt, as FP32 [num_steps].

    This is LeRobot ``euler_integrate``'s uniform schedule in either direction:
    noise at t = 1 (pi0.5, SmolVLA: t_start = 1, dt = -1/N) or noise at t = 0
    (GR00T: t_start = 0, dt = +1/N). The integration must stay inside [0, 1].
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if dt == 0:
        raise ValueError("The Euler step dt must not be zero")
    t_end = t_start + num_steps * dt
    tolerance = 1e-6
    if not (-tolerance <= min(t_start, t_end) and max(t_start, t_end) <= 1 + tolerance):
        raise ValueError(
            f"Euler schedule t_start = {t_start}, dt = {dt} over {num_steps} steps leaves [0, 1]"
        )
    return np.array([t_start + k * dt for k in range(num_steps)], np.float32)



@dataclass(frozen=True)
class EulerSchedule:
    """The Euler integrator's uniform schedule: num_steps steps of signed dt from t_start."""
    num_steps: int
    t_start: float
    dt: float

    def __post_init__(self):
        self.times()  # refuses a schedule outside [0, 1], no steps or dt = 0

    def times(self) -> np.ndarray:
        return euler_times(self.num_steps, self.t_start, self.dt)

    def to_json(self) -> dict[str, Any]:
        return {"method": "euler", "num_steps": self.num_steps, "t_start": self.t_start, "dt": self.dt}

def sinusoidal_embedding(
    times: np.ndarray, dimension: int, min_period: float, max_period: float
) -> np.ndarray:
    """LeRobot/openpi ``create_sinusoidal_pos_embedding`` in FP64: [len(times), dimension]."""
    if dimension % 2:
        raise ValueError(f"The time embedding dimension must be even, got {dimension}")
    fraction = np.linspace(0.0, 1.0, dimension // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    angle = np.asarray(times, np.float64)[:, None] * (2.0 * np.pi / period)[None, :]
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)


def concat_mlp_step_bias(
    mlp_in_weight: np.ndarray,
    mlp_in_bias: np.ndarray | None,
    times: np.ndarray,
    min_period: float,
    max_period: float,
) -> np.ndarray:
    """Per-step constant of a concat-MLP time conditioning, FP32 [N, W].

    ``mlp_in(cat[action_embedding, time_embedding])`` splits into
    ``W[:, :W] @ action_embedding + (W[:, W:] @ time_embedding(t_k) + b)``. The second
    term depends on the step only; the graph adds row k of this table instead.

    Args:
        mlp_in_weight: The time MLP's input weight [W, 2W] (action columns first).
        mlp_in_bias: Its bias [W], or None.
        times: Denoising time of each step [N].
    """
    width = mlp_in_weight.shape[0]
    if mlp_in_weight.shape != (width, 2 * width):
        raise ValueError(f"A concat-MLP input weight must be [W, 2W], got {list(mlp_in_weight.shape)}")
    embedding = sinusoidal_embedding(times, width, min_period, max_period)
    bias = embedding @ np.asarray(mlp_in_weight, np.float64)[:, width:].T
    if mlp_in_bias is not None:
        bias += np.asarray(mlp_in_bias, np.float64)[None, :]
    return bias.astype(np.float32)


def concat_mlp_fold(
    action_in_weight: np.ndarray,
    action_in_bias: np.ndarray | None,
    mlp_in_weight: np.ndarray,
    mlp_in_bias: np.ndarray | None,
    times: np.ndarray,
    min_period: float,
    max_period: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold the action embedding into a concat-MLP time conditioning.

    ``mlp_in(cat[action_in(x), time(t_k)])`` equals ``F @ x + B[k]`` with
    ``F = W[:, :W] @ A`` and ``B[k] = W[:, :W] @ a + W[:, W:] @ time(t_k) + b``, where
    ``action_in(x) = A @ x + a``. The graph compiles F as one linear and adds row k of B.

    Args:
        action_in_weight: The action embedding's weight [W, lanes].
        action_in_bias: Its bias [W], or None.
        mlp_in_weight: The time MLP's input weight [W, 2W] (action columns first).
        mlp_in_bias: Its bias [W], or None.
        times: Denoising time of each step [N].

    Returns:
        F [W, lanes] and B [N, W], FP32, computed in FP64.
    """
    width = mlp_in_weight.shape[0]
    if action_in_weight.shape[0] != width:
        raise ValueError(
            f"The action embedding has {action_in_weight.shape[0]} outputs; the time MLP expects {width}"
        )
    action_columns = np.asarray(mlp_in_weight, np.float64)[:, :width]
    fused = action_columns @ np.asarray(action_in_weight, np.float64)
    bias = concat_mlp_step_bias(mlp_in_weight, mlp_in_bias, times, min_period, max_period).astype(np.float64)
    if action_in_bias is not None:
        bias += (action_columns @ np.asarray(action_in_bias, np.float64))[None, :]
    return fused.astype(np.float32), bias.astype(np.float32)


class FlowSourceType:
    """Where the flow starts."""
    # x0 = the standard-normal draws.
    NORMAL = "normal"
    # One of K templates, picked by a graph's logits and shaped by its coefficients, plus a
    # Cholesky factor times the draws.
    TEMPLATE_MIXTURE = "template_mixture"

    ALL = (NORMAL, TEMPLATE_MIXTURE)


class TemplateMean:
    """How a template mixture forms the template's mean path."""
    # Per-step distance and yaw templates scaled by a predicted path length and bent toward a
    # predicted total yaw; per-step height template scaled by the length; MIN_MAX to [-1, 1].
    LENGTH_YAW = "length_yaw"

    ALL = (LENGTH_YAW,)


# Graph outputs a template mixture reads (buffer names of the prior unit's output ports).
SOURCE_LOGITS = "source_logits"
SOURCE_COEFFICIENTS = "source_coefficients"
# Coefficients per template of a length_yaw mean: (length, yaw).
LENGTH_YAW_COEFFICIENTS = 2
# Lanes a length_yaw mean shapes: x, y, z.
LENGTH_YAW_LANES = 3


def _length_yaw_table_shapes(components: int, horizon: int) -> dict[str, tuple[int, ...]]:
    lanes = LENGTH_YAW_LANES
    return {
        "logit_shift": (components,),
        "length_scale": (),
        "action_min": (lanes,),
        "action_max": (lanes,),
        "template_distance": (components, horizon),
        "template_yaw": (components, horizon),
        "template_z": (components, horizon),
        "noise_cholesky": (components, horizon * lanes, horizon * lanes),
    }


@dataclass(frozen=True)
class FlowSource:
    """A flow source other than plain standard-normal draws (``vla_config.json`` "flow_source").

    Attributes:
        type: One of FlowSourceType (not NORMAL: a normal source is no FlowSource).
        horizon: Action rows of x0.
        components: Number of templates K.
        noise_scale: Factor of the Cholesky residual.
        max_normalized_length: Upper clip of the predicted length coefficient.
        max_abs_yaw: Clip of the predicted total yaw (radians).
        tables: FP32 tables by name (see _length_yaw_table_shapes); the environment's rows only.
        mean: One of TemplateMean.
    """
    type: str
    horizon: int
    components: int
    noise_scale: float
    max_normalized_length: float
    max_abs_yaw: float
    tables: Mapping[str, np.ndarray] = field(repr=False)
    mean: str = TemplateMean.LENGTH_YAW

    def __post_init__(self):
        if self.type != FlowSourceType.TEMPLATE_MIXTURE:
            raise ValueError(f"Unknown flow source type {self.type!r}; expected {FlowSourceType.TEMPLATE_MIXTURE!r} "
                             "(a normal source is no FlowSource)")
        if self.mean not in TemplateMean.ALL:
            raise ValueError(f"Unknown template mean {self.mean!r}; expected one of {TemplateMean.ALL}")
        if self.components <= 0 or self.horizon <= 0:
            raise ValueError(f"A template mixture needs components > 0 and horizon > 0, got "
                             f"{self.components} and {self.horizon}")
        shapes = _length_yaw_table_shapes(self.components, self.horizon)
        if set(self.tables) != set(shapes):
            raise ValueError(f"A {self.mean} template mixture needs the tables {sorted(shapes)}, got "
                             f"{sorted(self.tables)}")
        tables = {}
        for name, shape in shapes.items():
            table = np.array(self.tables[name], np.float32, order="C")
            if table.shape != shape or not np.isfinite(table).all():
                raise ValueError(f"Flow source table {name} must be finite with shape {list(shape)}, "
                                 f"got {list(table.shape)}")
            tables[name] = table
        object.__setattr__(self, "tables", tables)

    @property
    def lanes(self) -> int:
        """Leading action lanes the template shapes; later lanes start at the draws."""
        return LENGTH_YAW_LANES

    @property
    def outputs(self) -> dict[str, int]:
        """Graph output (buffer name) -> its number of values."""
        return {SOURCE_LOGITS: self.components, SOURCE_COEFFICIENTS: self.components * LENGTH_YAW_COEFFICIENTS}

    @staticmethod
    def table_file(name: str) -> str:
        return f"npy_files/source_{name}.npy"

    def to_json(self, unit: str) -> dict[str, Any]:
        """The vla_config.json "flow_source" document; ``unit`` = the prior graph's model name."""
        return {
            "type": self.type, "unit": unit, "mean": self.mean, "components": self.components,
            "lanes": self.lanes, "noise_scale": self.noise_scale,
            "max_normalized_length": self.max_normalized_length, "max_abs_yaw": self.max_abs_yaw,
            "tables": {
                name: {"file": self.table_file(name), "shape": list(table.shape), "dtype": "float32"}
                for name, table in sorted(self.tables.items())
            },
        }

    @staticmethod
    def from_json(document: Mapping[str, Any], root, horizon: int) -> "FlowSource | None":
        """The source of a "flow_source" document (None for a normal one); tables load from
        ``root`` (the package's sima_files directory)."""
        if document.get("type", FlowSourceType.NORMAL) == FlowSourceType.NORMAL:
            return None
        tables = {name: np.load(Path(root) / entry["file"]) for name, entry in document["tables"].items()}
        return FlowSource(
            type=document["type"], horizon=horizon, components=int(document["components"]),
            noise_scale=float(document["noise_scale"]), max_normalized_length=float(document["max_normalized_length"]),
            max_abs_yaw=float(document["max_abs_yaw"]), tables=tables, mean=document["mean"],
        )


def softplus(x: np.ndarray) -> np.ndarray:
    """PyTorch ``softplus`` (beta 1, threshold 20) in FP32: x above 20, else log1p(exp(x))."""
    x = np.asarray(x, np.float32)
    return np.where(x > np.float32(20), x, np.log1p(np.exp(np.minimum(x, np.float32(20))))).astype(np.float32)


def flow_start(source: FlowSource | None, outputs: Mapping[str, np.ndarray], eps: np.ndarray) -> np.ndarray:
    """x0 of one request, FP32 [horizon, lanes].

    Normal (``source`` None): x0 = eps. Template mixture with a length_yaw mean, every
    operation in FP32 (T = tables, c = coefficients [K, 2], H = horizon, D = 3):

    1. m = argmax(logits + T.logit_shift), the lowest index on a tie.
    2. a = softplus(c[m, 0]); b = c[m, 1].
    3. length = clip(a, 0, max_normalized_length) * T.length_scale;
       phi = clip(b * pi, -max_abs_yaw, max_abs_yaw).
    4. yaw[h] = clip(T.template_yaw[m, h] + (phi - sum_h T.template_yaw[m, h]) / H,
       -(pi/2 - 1e-4), pi/2 - 1e-4); dist[h] = T.template_distance[m, h] * length.
    5. p[h] = (dist[h] cos yaw[h], dist[h] sin yaw[h], T.template_z[m, h] * length).
    6. mean[h, j] = (p[h, j] - lo[j]) / (hi[j] - lo[j] + 1e-8) * 2 - 1 where hi[j] > lo[j],
       else -1 (lo, hi = T.action_min, T.action_max).
    7. r = T.noise_cholesky[m] @ vec(eps[:, :3]) (row-major, index h * 3 + j);
       x0[h, j] = mean[h, j] + noise_scale * r[h, j] where hi[j] > lo[j], else mean[h, j];
       x0[:, j >= 3] = eps[:, j >= 3].

    Args:
        source: The flow source, or None for a normal one.
        outputs: The prior graph's outputs by buffer name (SOURCE_LOGITS [K],
            SOURCE_COEFFICIENTS [K * 2]); unused for a normal source.
        eps: The request's standard-normal draws [horizon, lanes].
    """
    eps = np.asarray(eps, np.float32)
    if source is None:
        return eps.copy()
    f32 = np.float32
    t = source.tables
    k, horizon, lanes = source.components, source.horizon, source.lanes
    if eps.ndim != 2 or eps.shape[0] != horizon or eps.shape[1] < lanes:
        raise ValueError(f"The draws must be [{horizon}, >= {lanes}], got {list(eps.shape)}")
    logits = np.asarray(outputs[SOURCE_LOGITS], np.float32).reshape(k)
    coefficients = np.asarray(outputs[SOURCE_COEFFICIENTS], np.float32).reshape(k, LENGTH_YAW_COEFFICIENTS)
    m = int(np.argmax(logits + t["logit_shift"]))  # first maximum
    a = softplus(coefficients[m, 0])
    b = coefficients[m, 1]
    length = np.clip(a, f32(0), f32(source.max_normalized_length)) * t["length_scale"]
    phi = np.clip(b * f32(math.pi), f32(-source.max_abs_yaw), f32(source.max_abs_yaw))
    template_yaw = t["template_yaw"][m]
    yaw = template_yaw + (phi - template_yaw.sum(dtype=np.float32)) / f32(horizon)
    limit = f32(math.pi / 2 - 1e-4)
    yaw = np.clip(yaw, -limit, limit)
    distance = t["template_distance"][m] * length
    physical = np.stack([distance * np.cos(yaw), distance * np.sin(yaw), t["template_z"][m] * length], axis=-1)
    lo, hi = t["action_min"][None, :], t["action_max"][None, :]
    movable = hi > lo
    mean = (physical - lo) / (hi - lo + f32(1e-8)) * f32(2) - f32(1)
    mean = np.where(movable, mean, f32(-1))
    residual = (t["noise_cholesky"][m] @ eps[:, :lanes].reshape(horizon * lanes)).reshape(horizon, lanes)
    x0 = eps.copy()
    x0[:, :lanes] = np.where(movable, mean + f32(source.noise_scale) * residual, mean)
    return x0.astype(np.float32)
