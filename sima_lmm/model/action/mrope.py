"""Multimodal RoPE (Qwen-VL) tables of an action model's prefix rows, for the host reference.

Mirrors calc_mrope_with_image in runtime/src/language/RopeUtils.cpp, which builds the same rows on the
DevKit. The tables come in the layout of ModelGraph.rope: head_dim-wide signed cos and sin
(sima_lmm.utils.expand_rope_tables).
"""
import numpy as np

from sima_lmm.utils import expand_rope_tables


def _positions(ids: list[int], grids: list, image_id: int, merge: int) -> tuple[np.ndarray, int]:
    """[3, len(ids)] temporal/height/width positions and the next position: a text row takes one
    position on all three axes, each image (one run of image_id rows per grid) its t/h/w grid."""
    chunks, position, start = [], 0, 0
    for t, h, w in grids:
        try:
            first = ids.index(image_id, start)
        except ValueError:
            raise RuntimeError("Mismatch between the image grids and the image rows of the sequence.") from None
        if first > start:
            chunks.append(np.tile(np.arange(position, position + first - start), (3, 1)))
            position += first - start
        gt, gh, gw = int(t), int(h) // merge, int(w) // merge
        grid = np.stack([np.repeat(np.arange(gt), gh * gw),
                         np.tile(np.repeat(np.arange(gh), gw), gt),
                         np.tile(np.arange(gw), gt * gh)]) + position
        chunks.append(grid)
        position = int(grid.max()) + 1
        start = first + gt * gh * gw
    if len(ids) > start:
        chunks.append(np.tile(np.arange(position, position + len(ids) - start), (3, 1)))
    return np.concatenate(chunks, axis=1), position + len(ids) - start


def mrope_tables(backbone, ids: list[int], grids: list, image_id: int) -> tuple[np.ndarray, np.ndarray, int]:
    """([len(ids), head_dim] cos, sin, next position) of a sequence whose image rows hold image_id.

    The rotated width is the full-attention RoPE width (a model may rotate only part of each head);
    the sections are interleaved (rope_scaling.mrope_interleaved, Qwen3-VL) or concatenated
    (Qwen2.5-VL).
    """
    lm = backbone.lm_cfg
    scaling = lm.rope_cfg.rope_scaling
    sections = list(getattr(scaling, "mrope_section", None) or [])
    head_dim = lm.attn_cfg.head_dim
    rotated = lm.rope_cfg.get_rope_dimension_count("full_attention") or head_dim
    positions, next_position = _positions(list(ids), grids, image_id, backbone.vm_cfg.spatial_merge_size)
    inv_freq = 1.0 / (lm.rope_cfg.rope_theta ** (np.arange(0, rotated, 2, dtype=np.float32) / rotated))
    freqs = np.einsum("ds,h->dsh", positions.astype(np.float32), inv_freq)  # [3, rows, rotated / 2]
    if bool(getattr(scaling, "mrope_interleaved", False)):
        angles = np.copy(freqs[0])
        if len(sections) >= 3:
            for axis in (1, 2):
                index = slice(axis, min(sections[axis] * 3, angles.shape[-1]), 3)
                angles[..., index] = freqs[axis, ..., index]
    elif sections:
        chunks = np.split(freqs, np.cumsum(sections)[:-1], axis=-1)
        angles = np.concatenate([chunks[i][i % 3] for i in range(len(sections))], axis=-1)
    else:
        angles = freqs[0]
    cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    cos, sin = expand_rope_tables(cos, sin, head_dim, rotated)
    return cos, sin, next_position
