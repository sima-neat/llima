"""Split INT4 projections shared by Qwen3.5 expert templates and offline packing."""

import ml_dtypes
import numpy as np


CHUNKS = ("gate_up_proj_chunk0", "gate_up_proj_chunk1", "down_proj_chunk0")


def split_projections(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Partition the fused gate/up projection along its input channels."""
    gate_up, down = weights["gate_up_proj"], weights["down_proj"]
    if gate_up.shape != (1024, 2048) or down.shape != (2048, 512):
        raise ValueError("Split Qwen3.5 INT4 experts require (1024, 2048) and (2048, 512) projections")
    return dict(zip(CHUNKS, (gate_up[:, :1024], gate_up[:, 1024:], down), strict=True))


def quantize_chunk(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One symmetric INT4 scale per output in a 1024- or 512-channel chunk."""
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite Qwen3.5 expert weights")
    scale = np.maximum(np.max(np.abs(matrix), axis=1) / 7, np.finfo(np.float32).tiny)
    return scale, np.clip(np.rint(matrix / scale[:, None]), -7, 7).astype(ml_dtypes.int4)


def split_mlp(graph, x, prefix, weights):
    """Compute one SwiGLU expert. Keep identical filter layouts for prefill and decode."""
    def project(name, node):
        matrix = weights[name] if graph.quantizable else quantize_chunk(weights[name])
        return graph.linear(
            prefix + name, node, relocatable=True,
            get_param_func=lambda _: matrix, check_param_func=lambda key: key.endswith(".weight"),
        )

    gate_up = graph.add(*[
        project(name, graph.slice(x, start=i * 1024, stop=(i + 1) * 1024, axis=3))
        for i, name in enumerate(CHUNKS[:2])
    ])
    gate = graph.slice(gate_up, start=0, stop=512, axis=3)
    up = graph.slice(gate_up, start=512, stop=1024, axis=3)
    hidden = graph.mul(graph.activation(gate, "silu"), up)
    return project(CHUNKS[2], hidden)
