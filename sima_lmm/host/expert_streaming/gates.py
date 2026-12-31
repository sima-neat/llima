"""Router gates for the streamed-MoE runtime's expert read-ahead.

The runtime predicts a later layer's experts as the top-k of gates[L'] . x_L, where x_L is the
current layer's router input. Gate files are BF16 [num_layers][num_experts][hidden] in the
package's records directory: router_gates.bin (next layer) and, optionally, router_gates_far.bin
(the layer after next).

extract: the checkpoint's own router weights. Qwen3.5-MoE: mlp.gate. Gemma 4: router.proj with
    router.scale / sqrt(hidden) folded in, since the runtime predicts from the unit-RMS-normalized
    residual (the router input before its scale). Read through llima's checkpoint loader, so a
    pre-quantized checkpoint's gates are its own dequantized router weights.
fit: corrects the gates for predicting from an earlier layer's input. Each predicted layer gets
    M = G + W^T, with W the ridge fit (lambda) of the score residual G x_target - G x_source on
    x_source, from routing dumps of real prompts (expert_streaming.debug.route_dump). M has the
    gate file's shape, so the runtime needs no change. The fit changes only which records are read
    ahead, never the model's output. Leave-one-dump-out recall of the routed experts chooses
    lambda.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel


def _text_config(model: Path) -> dict:
    cfg = json.loads((model / "config.json").read_text())
    return cfg.get("text_config", cfg)


def extract_gates(model: Path) -> np.ndarray:
    """Router gates (num_layers, num_experts, hidden) float32 of a streamed-MoE checkpoint."""
    cfg = _text_config(model)
    hf = LocalHuggingFaceModel.create_from_directory(model)
    layers, experts, hidden = cfg["num_hidden_layers"], cfg["num_experts"], cfg["hidden_size"]
    gemma4 = cfg.get("model_type") == "gemma4_text"

    def load(suffix: str, layer: int) -> np.ndarray:
        # Text models use "model.layers", VLM checkpoints "model.language_model.layers".
        name = f"{hf.language_model_param_base_name}.layers.{layer}.{suffix}"
        weight = hf.load_np_param(name)
        if isinstance(weight, tuple):
            raise ValueError(f"{name} is pre-quantized; extract the gates of a floating-point or streamed-MoE checkpoint")
        return np.asarray(weight, np.float32)

    gates = np.empty((layers, experts, hidden), dtype=np.float32)
    for layer in range(layers):
        if gemma4:
            gate = load("router.proj.weight", layer) * (load("router.scale", layer) * hidden ** -0.5)[None, :]
        else:
            gate = load("mlp.gate.weight", layer)
        if gate.shape != (experts, hidden):
            raise ValueError(f"Router gate of layer {layer} has shape {gate.shape}, expected {(experts, hidden)}")
        gates[layer] = gate
    return gates


def save_gates(gates: np.ndarray, path: Path) -> None:
    gates.astype(bfloat16).tofile(path)


def load_gates(path: Path, num_layers: int, num_experts: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size % (num_layers * num_experts):
        raise ValueError(f"{path} does not hold {num_layers} x {num_experts} gate rows")
    raw = raw.reshape(num_layers, num_experts, -1)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def load_route_dump(path: Path, hidden: int) -> list[dict]:
    """Rows of a route dump: token, layer, routed [(expert, status)], and the predictor input."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        routed_at, near_at = parts.index("routed") + 1, parts.index("near")
        rows.append({
            "tok": int(parts[0]), "layer": int(parts[1]),
            "routed": [(int(x.split(":")[0]), x.split(":")[1]) for x in parts[routed_at:near_at]],
        })
    raw = np.fromfile(f"{path}.hidden", dtype=np.uint16)
    inputs = (raw.astype(np.uint32) << 16).view(np.float32).reshape(-1, hidden)
    if len(inputs) != len(rows):
        raise ValueError(f"{path}: {len(rows)} layer steps but {len(inputs)} predictor inputs")
    for row, x in zip(rows, inputs):
        row["x"] = x
    return rows


def layer_pairs(rows: list[dict], layer: int, step: int):
    """(x at layer, x at layer + step, routed at layer + step) for tokens that have both."""
    by_key = {(r["tok"], r["layer"]): r for r in rows}
    xs, ys, routed = [], [], []
    for (tok, l), row in by_key.items():
        target = by_key.get((tok, l + step))
        if l == layer and target is not None:
            xs.append(row["x"])
            ys.append(target["x"])
            routed.append([e for e, _ in target["routed"]])
    return np.array(xs).reshape(-1, rows[0]["x"].size), np.array(ys).reshape(-1, rows[0]["x"].size), routed


def fit_correction(gate: np.ndarray, xs: np.ndarray, ys: np.ndarray, lam: float) -> np.ndarray:
    """W (hidden x experts) with x @ W ~ gate . y - gate . x (ridge regression)."""
    residual = ys @ gate.T - xs @ gate.T
    hidden = xs.shape[1]
    return np.linalg.solve(xs.T @ xs + lam * np.eye(hidden), xs.T @ residual)


def _recall(gate: np.ndarray, w: np.ndarray | None, xs: np.ndarray, routed, k: int) -> tuple[int, int]:
    hit = total = 0
    for x, experts in zip(xs, routed):
        scores = gate @ x + (x @ w if w is not None else 0)
        top = set(np.argsort(-scores)[:k].tolist())
        hit += sum(e in top for e in experts)
        total += len(experts)
    return hit, total


def fit_gates(
    gates: np.ndarray, dumps: list[list[dict]], step: int = 1,
    lambdas: tuple[float, ...] = (300.0, 1000.0, 3000.0), k: int = 10, log=print,
) -> tuple[np.ndarray, float]:
    """Fitted gates for predicting layer L + step from layer L, and the chosen lambda."""
    num_layers = gates.shape[0]
    pairs = [[layer_pairs(d, layer, step) for layer in range(num_layers - step)] for d in dumps]
    best = None
    for lam in lambdas:
        if len(dumps) < 2:
            best = (lam, 0)
            break
        base = fitted = total = 0
        for test in range(len(dumps)):
            for layer in range(num_layers - step):
                train = [pairs[d][layer] for d in range(len(dumps)) if d != test]
                xtr = np.concatenate([p[0] for p in train])
                ytr = np.concatenate([p[1] for p in train])
                xte, _, routed = pairs[test][layer]
                if len(xte) == 0 or len(xtr) == 0:
                    continue
                gate = gates[layer + step]
                w = fit_correction(gate, xtr, ytr, lam)
                b, t = _recall(gate, None, xte, routed, k)
                f, _ = _recall(gate, w, xte, routed, k)
                base, fitted, total = base + b, fitted + f, total + t
        log(f"lambda {lam:g}: top-{k} recall {100 * base / max(total, 1):.1f}% -> "
            f"{100 * fitted / max(total, 1):.1f}% (leave-one-dump-out)")
        if best is None or fitted > best[1]:
            best = (lam, fitted)
    lam = best[0]
    fitted_gates = gates.copy()
    for layer in range(num_layers - step):
        xs = np.concatenate([pairs[d][layer][0] for d in range(len(dumps))])
        ys = np.concatenate([pairs[d][layer][1] for d in range(len(dumps))])
        if len(xs):
            fitted_gates[layer + step] = gates[layer + step] + fit_correction(gates[layer + step], xs, ys, lam).T
    return fitted_gates, lam


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Write the checkpoint's router gates")
    extract.add_argument("model_path", type=Path)
    extract.add_argument("output", type=Path, help="e.g. <package>/expert_files/router_gates.bin")
    fit = sub.add_parser("fit", help="Fit gates from route dumps")
    fit.add_argument("gates", type=Path, help="Gates extracted from the checkpoint")
    fit.add_argument("output", type=Path, help="router_gates.bin (--step 1) or router_gates_far.bin (--step 2)")
    fit.add_argument("dumps", type=Path, nargs="+", help="Route dumps (expert_streaming.debug.route_dump)")
    fit.add_argument("--num-layers", type=int, required=True)
    fit.add_argument("--num-experts", type=int, required=True)
    fit.add_argument("--step", type=int, default=1, choices=(1, 2))
    fit.add_argument("--lambdas", type=float, nargs="+", default=[300.0, 1000.0, 3000.0])
    args = parser.parse_args()
    if args.command == "extract":
        save_gates(extract_gates(args.model_path), args.output)
        print(f"wrote {args.output}")
        return
    gates = load_gates(args.gates, args.num_layers, args.num_experts)
    dumps = [load_route_dump(p, gates.shape[2]) for p in args.dumps]
    fitted, lam = fit_gates(gates, dumps, args.step, tuple(args.lambdas))
    save_gates(fitted, args.output)
    print(f"wrote {args.output} (lambda {lam:g})")


if __name__ == "__main__":
    main()
