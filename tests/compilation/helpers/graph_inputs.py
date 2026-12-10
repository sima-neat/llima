import numpy as np

from sima_lmm.utils import expand_rope_tables


def make_language_graph_inputs(
    component: str, sample_shapes: tuple[tuple[int, ...], ...]
) -> list[np.ndarray]:
    """Build seeded inputs for the Gemma and EAGLE3 graph comparisons."""
    rng = np.random.default_rng(1)
    inputs = [rng.uniform(-1.0, 1.0, shape).astype(np.float32) for shape in sample_shapes]
    if component == "pre":
        # Both pre graphs take cosine and sine last. Sample each channel pair once.
        cos, sin = inputs[-2:]
        inputs[-2:] = expand_rope_tables(cos, sin, head_dim=2 * cos.shape[-1])
    return inputs
