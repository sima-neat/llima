"""Connect delayed ZONOS generation to the streaming ZAC-1 host session."""

from collections import deque
import numpy as np

from sima_lmm.host.zonos_generation import generate


class DelayedCodecFrames:
    """Finalize diagonals when all books have arrived and EOS can no longer shorten them."""

    def __init__(self, silence, lm, overlap):
        self.books = lm["n_codebooks"]
        self.stop = lm["eoa_id"]
        self.size = lm["codebook_size"]
        self.prefix = len(silence)
        self.start = max(0, self.prefix - overlap)
        self.rows = deque(
            np.asarray(silence[self.start :, : self.books], dtype=np.int64)
        )
        self.position = self.prefix
        self.end = None

    def push(self, row):
        row = np.asarray(row[: self.books], dtype=np.int64)
        if row.shape != (self.books,):
            raise ValueError("Expected one delayed row")
        hits = np.flatnonzero(row == self.stop)
        if len(hits):
            bound = self.position - int(hits[-1])
            self.end = bound if self.end is None else min(self.end, bound)
        self.position += 1
        self.rows.append(row)
        end = self.position - self.books + 1
        if self.end is not None:
            end = min(end, self.end)
        frames = []
        if end > self.prefix:
            while self.start < end:
                codes = np.array(
                    [self.rows[j][j] for j in range(self.books)], dtype=np.int64
                )
                if np.any(codes < 0) or np.any(codes >= self.size):
                    raise ValueError("Invalid undelayed codec frame")
                frames.append(codes)
                self.start += 1
                self.rows.popleft()
        return frames


def synthesize(backbone, codec, prompt, sampling, seed, max_frames, on_audio):
    """Stream raw float PCM during decode. Return the generation trace and per-push schedule."""
    codec.reset()
    delay = DelayedCodecFrames(
        prompt.silence_rows,
        backbone.c,
        backbone.source.config["generation"]["overlap_frames"],
    )
    pending = []
    delivered = []
    events = []
    sampled = 0

    def emit(n):
        frames = np.stack(pending[:n])
        audio = codec.push(frames)
        on_audio(audio)
        delivered.extend(frames)
        del pending[:n]
        events.append(dict(sampled_rows=sampled, codec_frames=n, samples=len(audio)))

    def on_row(row):
        nonlocal sampled
        sampled += 1
        pending.extend(delay.push(row))
        while True:
            width = 1 if not events else (2 if len(events) == 1 else 4)
            if len(pending) < width:
                return
            emit(width)

    rows, eos, codes, state = generate(
        backbone, prompt, sampling, seed, max_frames, on_row=on_row
    )
    for width in (2, 1):
        if len(pending) >= width:
            emit(width)
    actual = np.asarray(delivered, dtype=np.int64).reshape(
        -1, backbone.c["n_codebooks"]
    )
    if not np.array_equal(actual, codes.numpy()):
        raise RuntimeError("Incremental and whole-utterance code alignment disagree")
    tail = codec.flush()
    on_audio(tail)
    events.append(dict(sampled_rows=sampled, codec_frames=0, samples=len(tail)))
    return rows, eos, codes, state, events
