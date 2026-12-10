"""Streaming reconstruction from the two projected ZAC-1 log-magnitude/phase tensors."""

from copy import copy
import math

import numpy as np
from scipy.fft import irfft
from scipy.signal.windows import hann


class _CenteredISTFT:
    def __init__(self, size, hop):
        self.size, self.hop = size, hop
        self.window = hann(size, sym=False).astype(np.float32)
        self.power = self.window**2
        self.tail = np.zeros(size - hop, np.float32)
        self.envelope = np.zeros_like(self.tail)
        self.skip = size // 2

    def push(self, projection):
        magnitude, phase = np.split(projection, 2, axis=1)
        spectrum = np.exp(np.minimum(magnitude, np.float32(math.log(100.0)))) * (
            np.cos(phase) + 1j * np.sin(phase)
        )
        frames = irfft(spectrum, n=self.size, axis=-1) * self.window
        length = len(frames) * self.hop
        signal = np.zeros(length + len(self.tail), np.float32)
        envelope = np.zeros_like(signal)
        signal[: len(self.tail)] = self.tail
        envelope[: len(self.envelope)] = self.envelope
        for i, frame in enumerate(frames):
            span = slice(i * self.hop, i * self.hop + self.size)
            signal[span] += frame
            envelope[span] += self.power
        self.tail = signal[length:].copy()
        self.envelope = envelope[length:].copy()
        start = min(length, self.skip)
        self.skip -= start
        return signal[start:length] / envelope[start:length]

    def finish(self):
        # Retain exactly frames * hop after removing the centered left padding.
        stop = self.size // 2
        return self.tail[self.skip : stop] / self.envelope[self.skip : stop]


class _SincResampler:
    def __init__(self, kernel, stride, width):
        self.kernel = kernel
        self.stride = stride
        self.buffer = np.zeros(width, np.float32)
        self.input_samples = self.output_samples = 0

    def push(self, x, *, final=False):
        self.input_samples += len(x)
        self.buffer = np.concatenate((self.buffer, x))
        phases, window = self.kernel.shape
        remaining = (
            self.input_samples * phases + self.stride - 1
        ) // self.stride - self.output_samples
        if final and remaining:
            blocks = (remaining + phases - 1) // phases
            need = (blocks - 1) * self.stride + window
            if need > len(self.buffer):
                self.buffer = np.pad(self.buffer, (0, need - len(self.buffer)))
        if len(self.buffer) < window:
            return np.empty(0, np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(self.buffer, window)[
            :: self.stride
        ]
        result = (np.ascontiguousarray(windows) @ self.kernel.T).ravel()
        self.buffer = self.buffer[len(windows) * self.stride :].copy()
        if final:
            result = result[:remaining]
        self.output_samples += len(result)
        return result


class ZacWaveform:
    """One utterance's OLA, centered FIR and polyphase resampler state. Output is raw PCM-scale float32."""

    def __init__(self, n_ffts, hop, mixer, kernel, stride, width):
        self.n_ffts = tuple(n_ffts)
        self.mixer = np.asarray(mixer, dtype=np.float32)
        kernel = np.asarray(kernel, dtype=np.float32)
        if (
            len(self.n_ffts) != 2
            or any(n % 2 or n // 2 < hop for n in self.n_ffts)
            or hop <= 0
        ):
            raise ValueError(
                "Expected two even FFT sizes with at least two hops per window"
            )
        if (
            self.mixer.ndim != 2
            or self.mixer.shape[0] != 2
            or self.mixer.shape[1] % 2 != 1
        ):
            raise ValueError("Expected an odd-length two-branch FIR mixer")
        if (
            stride < 1
            or width < 0
            or kernel.ndim != 2
            or kernel.shape[0] < 1
            or kernel.shape[1] != stride + 2 * width
        ):
            raise ValueError("Unexpected polyphase kernel shape")
        self.istfts = [_CenteredISTFT(n, hop) for n in self.n_ffts]
        self.half = self.mixer.shape[1] // 2
        self.pending = [np.zeros(self.half, np.float32) for _ in self.n_ffts]
        self.resampler = _SincResampler(kernel, stride, width)
        self.done = False

    @classmethod
    def from_checkpoint(cls, source):
        c = source.config["codec"]
        return cls(
            c["n_ffts"],
            c["head_hop"],
            source.tensor("codec.head.mixer.weight").numpy()[0],
            source.tensor("codec.to_external_kernel").numpy()[:, 0],
            c["resample_orig"],
            c["resample_width"],
        )

    def fork(self):
        """Snapshot stream progress. Each push replaces buffers and only reads their old contents."""
        stream = copy(self)
        stream.istfts = [copy(branch) for branch in self.istfts]
        stream.pending = self.pending.copy()
        stream.resampler = copy(self.resampler)
        return stream

    def _mix(self, branches, *, final=False):
        for i, x in enumerate(branches):
            self.pending[i] = np.concatenate((self.pending[i], x))
            if final:
                self.pending[i] = np.pad(self.pending[i], (0, self.half))
        count = max(0, min(map(len, self.pending)) - self.mixer.shape[1] + 1)
        y = np.zeros(count, np.float32)
        if count:
            for i, weights in enumerate(self.mixer):
                y += np.correlate(
                    self.pending[i][: count + len(weights) - 1], weights, "valid"
                )
                self.pending[i] = self.pending[i][count:].copy()
        return self.resampler.push(y, final=final)

    def push(self, first, second):
        if self.done:
            raise RuntimeError("Start a new ZAC waveform stream after flush")
        projections = [np.asarray(p, dtype=np.float32) for p in (first, second)]
        rows = len(projections[0])
        for n, p in zip(self.n_ffts, projections, strict=True):
            if p.shape != (rows, n + 2) or not np.isfinite(p).all():
                raise ValueError(
                    "Expected finite, aligned [frames, n_fft+2] spectral projections"
                )
        result = []
        for start in range(0, rows, 64):
            result.append(
                self._mix(
                    [
                        branch.push(p[start : start + 64])
                        for branch, p in zip(self.istfts, projections, strict=True)
                    ]
                )
            )
        return np.concatenate(result) if result else np.empty(0, np.float32)

    def flush(self):
        if self.done:
            return np.empty(0, np.float32)
        self.done = True
        return self._mix([branch.finish() for branch in self.istfts], final=True)
