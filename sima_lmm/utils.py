import numpy as np


mla_row_size: int = 16
mla_num_tiles: int = 100
mla_max_num_rows_per_tile: int = 4096
mla_max_num_rows: int = mla_max_num_rows_per_tile * mla_num_tiles


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def ceil_div_row(x: int) -> int:
    return ceil_div(x, mla_row_size)


def round_up_to(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def round_up_to_row(x: int) -> int:
    return ceil_div_row(x) * mla_row_size


def _rope_scaling_llama3(
    inv_freq: np.ndarray, factor: float, low_freq_factor: float, high_freq_factor: float,
    original_max_position_embeddings: int
) -> np.ndarray:
    """
    Computes LLAMA3 RoPE scaling, which is "llama3" for rope_type in HuggingFace.

    https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py#L385.

    Args:
        inv_freq: Precomputed RoPE inverse frequencies without scaling.
        factor: The scaling factor. The new context length is the original context length
            times the scaling factor.
        low_freq_factor: The scaling factor for low frequencies.
        high_freq_factor: The scaling factor for high frequencies.
        original_max_position_embeddings: The context length used in training.

    Returns:
        Scaled inverse frequencies for the RoPE embeddings.
    """
    low_freq_wavelen = original_max_position_embeddings / low_freq_factor
    high_freq_wavelen = original_max_position_embeddings / high_freq_factor

    wavelen = 2 * np.pi / inv_freq
    # wavelen < high_freq_wavelen: do nothing
    # wavelen > low_freq_wavelen: divide by factor
    inv_freq_llama = np.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    # otherwise: interpolate between the two, using a smooth factor
    smooth_factor = (
        original_max_position_embeddings / wavelen - low_freq_factor
    ) / (high_freq_factor - low_freq_factor)
    smoothed_inv_freq = (
        (1 - smooth_factor) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    )
    is_medium_freq = ~(wavelen < high_freq_wavelen) * ~(wavelen > low_freq_wavelen)
    inv_freq_llama = np.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
    return inv_freq_llama


def _rope_scaling_longrope(
    inv_freq: np.ndarray, long_factor: list[float], short_factor: list[float],
    max_position_embeddings: int, original_max_position_embeddings: int
) -> np.ndarray:
    """
    Computes "longrope" scaling for RoPE.

    Which factor applies is decided by "max_position_embeddings" in inference against
    "original_max_position_embeddings" in pretraining.

    https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py#L322.

    The cos/sin scale is rope_scaling.attention_factor, applied by calc_freq_real_imag.

    Args:
        inv_freq: Precomputed RoPE inverse frequencies without scaling.
        long_factor: The scaling factor for long context length.
        short_factor: The scaling factor for short context length.
        max_position_embeddings: The context length used in inferencing.
        original_max_position_embeddings: The context length used in training.

    Returns:
        Scaled inverse frequencies for the RoPE embeddings, the same length as long_factor
        or short_factor.
    """
    n_freqs = len(inv_freq)
    assert len(long_factor) <= n_freqs
    assert len(short_factor) <= n_freqs

    if max_position_embeddings > original_max_position_embeddings:
        ext_factors = np.array(long_factor, dtype=np.float32)
    else:
        ext_factors = np.array(short_factor, dtype=np.float32)
    return inv_freq[:len(ext_factors)] / ext_factors


def rope_channel_layout(
    rope_dimension_count: int, head_dim: int, proportional: bool = False
) -> tuple[int, int]:
    """
    Channel layout of a rotation over head_dim channels: (half_rope_dim, imag_start).

    Channel i pairs with imag_start + i for i < half_rope_dim; other channels are not rotated.
    Mirrors rope_channel_layout in runtime/src/language/RopeUtils.cpp.
    """
    if (
        rope_dimension_count <= 0 or rope_dimension_count > head_dim or rope_dimension_count % 2
        or (proportional and head_dim % 2)
    ):
        raise ValueError(
            f"RoPE dimension must be positive, even and <= {head_dim}; got {rope_dimension_count}"
        )
    half_rope_dim = rope_dimension_count // 2
    imag_start = head_dim // 2 if proportional else half_rope_dim
    return half_rope_dim, imag_start


def expand_rope_tables(
    cos: np.ndarray, sin: np.ndarray, head_dim: int, rope_dimension_count: int | None = None,
    proportional: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lay out (..., n) cos and sin tables as the head_dim-wide tables of ModelGraph.rope.

    Each of the n frequencies fills both channels of its pair, with the real channel's sin negated;
    every other channel holds cos 1 and sin 0. rope_dimension_count defaults to 2 * n.
    """
    num_freq = cos.shape[-1]
    if rope_dimension_count is None:
        rope_dimension_count = 2 * num_freq
    half_rope_dim, imag_start = rope_channel_layout(rope_dimension_count, head_dim, proportional)
    if sin.shape != cos.shape or num_freq > half_rope_dim:
        raise ValueError(
            f"RoPE tables must share a shape with at most {half_rope_dim} frequencies; "
            f"got {cos.shape} and {sin.shape}"
        )
    shape = (*cos.shape[:-1], head_dim)
    full_cos = np.ones(shape, dtype=cos.dtype)
    full_sin = np.zeros(shape, dtype=sin.dtype)
    for start, sign in ((0, -1), (imag_start, 1)):
        full_cos[..., start:start + num_freq] = cos
        full_sin[..., start:start + num_freq] = sign * sin
    return full_cos, full_sin


def _rope_scaling_yarn(inv_freq, factor, beta_fast, beta_slow,
                       original_max_position_embeddings, base, dim, truncate,
                       attention_factor=None):
    """YaRN: ramp inv_freq between extrapolation and interpolation; returns (inv_freq, mscale).

    attention_factor overrides the default mscale when the config declares one.
    """
    def find_correction_dim(num_rotations):
        return (dim * np.log(original_max_position_embeddings / (num_rotations * 2 * np.pi))) \
            / (2 * np.log(base))

    low = find_correction_dim(beta_fast)
    high = find_correction_dim(beta_slow)
    if truncate:
        low, high = np.floor(low), np.ceil(high)
    low = max(low, 0.0)
    high = min(high, dim - 1)
    if high == low:
        high += 0.001

    n = len(inv_freq)  # dim // 2
    ramp = np.clip((np.arange(n, dtype=np.float32) - low) / (high - low), 0.0, 1.0)
    extrapolation_factor = 1.0 - ramp
    interpolation = inv_freq / factor
    scaled = interpolation * (1.0 - extrapolation_factor) + inv_freq * extrapolation_factor

    if attention_factor is None:
        attention_factor = 1.0 if factor <= 1.0 else 0.1 * np.log(factor) + 1.0
    return scaled.astype(np.float32), attention_factor


def calc_freq_real_imag(
    max_num_tokens: int, rope_type: str, theta: float, rope_dimension_count: int,
    head_dim: int, scaling_cfg: dict, idx_base: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the (1, 1, max_num_tokens, head_dim) cos and sin tables of the language pre models.

    Mirrors calc_freq_real_imag in runtime/src/language/RopeUtils.cpp, which feeds the same
    inputs on the DevKit; both must accept the same rope types.
    """
    # Proportional RoPE spaces the frequencies over head_dim, the others over the rotary dim.
    proportional = rope_type == "proportional"
    frequency_denominator = head_dim if proportional else rope_dimension_count
    inv_freq = 1.0 / (
        theta ** (
            np.arange(0, rope_dimension_count, 2, dtype=np.float64) / frequency_denominator
        )
    )
    inv_freq = inv_freq.astype(np.float32)
    # LongRoPE and YaRN scale cos/sin; 1.0 for every other type.
    attention_factor = 1.0
    factor = scaling_cfg.get("factor")
    match rope_type:
        # No rescaling; the DevKit applies mRoPE's per-section positions (calc_mrope_with_image).
        case "" | "default" | "mrope" | "proportional":
            pass
        case "linear":
            inv_freq /= factor
        case "llama3":
            inv_freq = _rope_scaling_llama3(
                inv_freq, factor,
                scaling_cfg.get("low_freq_factor"),
                scaling_cfg.get("high_freq_factor"),
                scaling_cfg.get("original_max_position_embeddings")
            )
        case "longrope":
            inv_freq = _rope_scaling_longrope(
                inv_freq,
                scaling_cfg.get("long_factor"),
                scaling_cfg.get("short_factor"),
                max_num_tokens,
                scaling_cfg.get("original_max_position_embeddings")
            )
            attention_factor = scaling_cfg.get("attention_factor") or 1.0
        case "yarn":
            inv_freq, attention_factor = _rope_scaling_yarn(
                inv_freq, factor,
                scaling_cfg.get("beta_fast", 32.0),
                scaling_cfg.get("beta_slow", 1.0),
                scaling_cfg.get("original_max_position_embeddings"),
                theta, rope_dimension_count,
                scaling_cfg.get("truncate", True),
                scaling_cfg.get("attention_factor"),
            )
        case _:
            raise ValueError(f"{rope_type} rope type is not supported.")

    half_rope_dim, _ = rope_channel_layout(rope_dimension_count, head_dim, proportional)
    n_scaled_freq = min(len(inv_freq), half_rope_dim)
    t = np.arange(idx_base, max_num_tokens + idx_base, dtype=np.float32)
    angles = np.outer(inv_freq[:n_scaled_freq], t).reshape(n_scaled_freq, max_num_tokens)

    # Transpose to HWC layout, then copy so that the last dimension is contiguous.
    angles = np.expand_dims(angles.transpose(1, 0), axis=(0, 1)).copy()

    # float32, as in the runtime. The attention factor scales only the rotated channels.
    cos = np.cos(angles) * np.float32(attention_factor)
    sin = np.sin(angles) * np.float32(attention_factor)
    return expand_rope_tables(cos, sin, head_dim, rope_dimension_count, proportional)


def llima_versions() -> dict[str, str]:
    """Version of the LLiMa compiler that runs and the platform it targets.

    An installed package reads the VERSION file written at build time; a source tree reads
    deps/manifest.json, the file the build takes them from.
    """
    import json
    from pathlib import Path

    import yaml

    package = Path(__file__).parent
    version_file = package / "VERSION"
    if version_file.is_file():
        info = yaml.safe_load(version_file.read_text()) or {}
        version = ".".join(str(info[key]) for key in ("major", "minor", "patch"))
        if info.get("git_hash"):
            version += f"+{info['git_hash']}"
        return {"llima": version, "platform": str(info.get("platform", ""))}
    manifest = package.parent / "deps" / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Cannot determine the LLiMa version: neither {version_file} nor {manifest} exists")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {"llima": str(data["package-version"]), "platform": str(data["platform-version"])}
