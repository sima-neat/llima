"""Host ModelGraph session for the streaming ZAC-1 decoder."""

import numpy as np

from sima_lmm.host.zac_waveform import ZacWaveform
from sima_lmm.model.zac_decoder import stage_positions


class ZacDecoderStream:
    """Accept undelayed integer codec frames and return finalized, raw 44.1 kHz float PCM."""

    def __init__(self, graphs, *, use_jax=False):
        self.graphs = graphs
        self.use_jax = use_jax
        self.reset()

    def reset(self):
        g = self.graphs
        c = g.config
        self.frames = 0
        self.waveform = ZacWaveform.from_checkpoint(g.source)
        self.semantic = [
            np.zeros((1, 1, g.history, c["semantic_width"]), g.dtype)
            for _ in range(c["semantic_depth"])
        ]
        self.kv = []
        for stage in c["stages"]:
            h = stage["num_heads"]
            shape = (1, h, stage["context_frames"] - 1, stage["d_model"] // h)
            self.kv.append(
                {
                    f"{v}{i}": np.zeros(shape, g.dtype)
                    for i in range(stage["num_layers"])
                    for v in ("k", "v")
                }
            )
        self.head_tails = g.head.empty_tails()

    def _group(self, codes, present, observe, valid=None):
        g = self.graphs
        n = len(codes)
        args = {
            f"book{i}": book[codes[:, i]][None, None].astype(g.dtype)
            for i, book in enumerate(g.books)
        }
        args.update(
            {
                f"present{i}": present[:, i - 1][None, None, :, None].astype(g.dtype)
                for i in range(1, len(g.books))
            }
        )
        args.update({f"tail{i}": t for i, t in enumerate(self.semantic)})
        x, *tails = g.run(-1, n, args, self.use_jax)
        if observe is not None:
            observe("latent", self.frames, x[0, 0])
        caches = []
        for i, stage in enumerate(g.config["stages"]):
            start, rows = self.frames << i, n << i
            dim = stage["d_model"] // stage["num_heads"]
            pos = stage_positions(start, rows, stage["context_frames"], dim, g.dtype)
            cache = self.kv[i]
            x, *updates = g.run(
                i,
                n,
                dict(x=x.astype(g.dtype, copy=False), **pos, **cache),
                self.use_jax,
            )
            next_cache = {}
            for name, new in zip(cache, updates, strict=True):
                old = cache[name]
                width = old.shape[2]
                next_cache[name] = np.concatenate(
                    (old[:, :, min(rows, width) :], new[:, :, -width:].astype(g.dtype)),
                    axis=2,
                )
            caches.append(next_cache)
            if observe is not None:
                observe(f"stage{i}", start, x[0, 0])
        spectra, head_tails = g.head.run(x[0, 0], self.head_tails, use_jax=self.use_jax)
        if valid is not None:
            spectra = [band[:len(band) * valid // n] for band in spectra]
        audio = self.waveform.push(*spectra)
        self.semantic = [t.astype(g.dtype, copy=False) for t in tails]
        self.kv, self.head_tails = caches, head_tails
        self.frames += n if valid is None else valid
        return audio

    def push(self, codes, residual_present=None, *, observe=None):
        return self._push(codes, residual_present, observe, final=False)

    def _push(self, codes, residual_present, observe, *, final):
        if self.waveform.done:
            raise RuntimeError("Reset the ZAC decoder before pushing after flush")
        codes = np.asarray(codes)
        if (
            codes.ndim != 2
            or codes.shape[1] != len(self.graphs.books)
            or codes.dtype.kind not in "iu"
        ):
            raise ValueError("Expected integer [frames, codebooks] codec IDs")
        if np.any(codes < 0) or np.any(codes >= self.graphs.books.shape[1]):
            raise ValueError("Codec index outside the codebook")
        shape = (len(codes), codes.shape[1] - 1)
        present = (
            np.ones(shape, bool)
            if residual_present is None
            else np.asarray(residual_present)
        )
        if present.shape != shape or present.dtype != np.bool_:
            raise ValueError(
                "Expected a boolean presence mask per frame and residual codebook"
            )
        if final and not 0 < len(codes) < 4:
            raise ValueError("A final partial ZAC chunk must contain one to three frames")
        if not len(codes):
            return np.empty(0, np.float32)
        saved = (
            self.frames,
            self.semantic,
            self.kv,
            self.head_tails,
            self.waveform.fork(),
        )
        chunks = []
        offset = 0
        try:
            if final:
                # Drop padded spectra before reconstructing the final waveform.
                valid = len(codes)
                indices = np.minimum(np.arange(4), valid - 1)
                pcm = self._group(codes[indices], present[indices], observe, valid=valid)
                return pcm, self.waveform.flush()
            for n in (4, 2, 1):
                while offset + n <= len(codes):
                    chunks.append(
                        self._group(
                            codes[offset : offset + n],
                            present[offset : offset + n],
                            observe,
                        )
                    )
                    offset += n
        except Exception:
            self.frames, self.semantic, self.kv, self.head_tails, self.waveform = saved
            raise
        return np.concatenate(chunks)

    def finish_partial(self, codes):
        """Decode the last 1–3 frames at N4 and return their PCM and the drained waveform tail."""
        return self._push(codes, None, None, final=True)

    def flush(self):
        return self.waveform.flush()
