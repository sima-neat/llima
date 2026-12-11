"""Decode audio files to mono PCM."""

from itertools import chain

import av
import numpy as np


def load_audio(file, sr: int = 16000, max_samples: int | None = None) -> np.ndarray:
    """Decode mono PCM, flushing delayed samples and preserving actual duration."""
    parts, count = [], 0
    with av.open(str(file)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in chain(container.decode(audio=0), (None,)):
            if frame is not None:
                frame.pts = None
            for resampled in resampler.resample(frame):
                values = resampled.to_ndarray().flatten()
                count += len(values)
                if max_samples is not None and count > max_samples:
                    raise ValueError("Audio exceeds the compiled token budget")
                parts.append(values)
    if not count:
        raise ValueError("Audio input is empty")
    return np.concatenate(parts).astype(np.float32) / 32768.0
