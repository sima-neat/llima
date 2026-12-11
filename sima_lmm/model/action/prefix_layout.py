"""Prefix segments of an action model, and the attention masks and positions they imply.

A prefix is a list of segments (camera images, instruction tokens, state, constant
token rows). Each segment carries the LeRobot/openpi ``att`` flag: tokens attend to
every valid token whose cumulative ``att`` is not larger than theirs, so ``att = 0``
everywhere is a bidirectional prefix and a trailing ``att = 1`` segment (a state
token) sees the whole prefix while nothing before it sees it. Padding rows (unused
instruction rows, missing or empty cameras) are masked and do not advance positions.

The functions here are the single description of that rule. The compiler uses them
for host reference runs and fixtures; the run-time engine implements the same rule.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import numpy as np


class SegmentKind:
    """Kinds of prefix segments."""
    IMAGE = "image"
    LANGUAGE = "language"
    STATE = "state"
    CONSTANT = "constant"

    ALL = (IMAGE, LANGUAGE, STATE, CONSTANT)


class SuffixAttention:
    """Attention between the action tokens of the head."""
    # Every action token sees every other one (pi0.5: att = [1, 0, 0, ...]).
    BIDIRECTIONAL = "bidirectional"
    # Action token i sees action tokens 0..i (pi0, SmolVLA: att = [1, 1, 1, ...]).
    CAUSAL = "causal"

    ALL = (BIDIRECTIONAL, CAUSAL)


class ExpertAttention:
    """How one expert layer attends to the prefix."""
    # Attends to [prefix K/V of its backbone layer ; its own K/V].
    JOINT = "joint"
    # Attends only to the prefix K/V, projected by the expert's own k/v projections.
    CROSS = "cross"

    ALL = (JOINT, CROSS)


class PrefixTokenMask:
    """Which prefix tokens a head's cross-attention may see (a DiT's alternating cross blocks)."""
    # Every valid prefix token.
    VALID = "valid"
    # Valid image tokens.
    IMAGE = "image"
    # Valid tokens that are not image tokens (instruction and chat markers).
    TEXT = "text"

    ALL = (VALID, IMAGE, TEXT)


@dataclass(frozen=True)
class PrefixSegment:
    """One segment of the prefix.

    Attributes:
        kind: One of SegmentKind.
        rows: Number of prefix rows.
        att: LeRobot/openpi attention flag of every row in the segment (0 or 1).
        key: Feature key (camera slot, "observation.language", "observation.state").
        tokens: CONSTANT only: the token ids whose embeddings fill the rows.
    """
    kind: str
    rows: int
    att: int = 0
    key: str | None = None
    tokens: tuple[int, ...] = ()

    def __post_init__(self):
        if self.kind not in SegmentKind.ALL:
            raise ValueError(f"Unknown prefix segment kind {self.kind!r}; expected one of {SegmentKind.ALL}")
        if self.rows <= 0:
            raise ValueError(f"Prefix segment {self.key or self.kind} must have rows > 0, got {self.rows}")
        if self.att not in (0, 1):
            raise ValueError(f"Prefix segment att must be 0 or 1, got {self.att}")
        if (self.kind == SegmentKind.CONSTANT) != bool(self.tokens):
            raise ValueError("Token ids are required for constant segments and only for them")
        if self.tokens and len(self.tokens) != self.rows:
            raise ValueError(f"Constant segment has {len(self.tokens)} token ids for {self.rows} rows")

    def to_json(self) -> dict:
        document = {"kind": self.kind, "rows": self.rows, "att": self.att}
        if self.key is not None:
            document["key"] = self.key
        if self.tokens:
            document["tokens"] = list(self.tokens)
        return document

    @staticmethod
    def from_json(document: dict) -> "PrefixSegment":
        return PrefixSegment(**{**document, "tokens": tuple(document.get("tokens", ()))})


def prefix_rows(segments: Sequence[PrefixSegment]) -> int:
    """Number of rows of the prefix."""
    return sum(segment.rows for segment in segments)


def prefix_att(segments: Sequence[PrefixSegment]) -> np.ndarray:
    """Per-row attention flags, int32 [P]."""
    return np.concatenate([np.full(s.rows, s.att, np.int32) for s in segments])


def prefix_pad(
    segments: Sequence[PrefixSegment],
    *,
    language_tokens: int,
    missing: Collection[str] = (),
) -> np.ndarray:
    """Per-row validity of one request, bool [P].

    Args:
        segments: The compiled prefix.
        language_tokens: Number of valid instruction tokens (after truncation).
        missing: Keys of image segments whose camera is absent in this request.
    """
    pad = []
    for segment in segments:
        valid = np.ones(segment.rows, bool)
        if segment.kind == SegmentKind.IMAGE and segment.key in missing:
            valid[:] = False
        elif segment.kind == SegmentKind.LANGUAGE:
            if not 0 < language_tokens <= segment.rows:
                raise ValueError(
                    f"The instruction has {language_tokens} tokens; the model was compiled for 1..{segment.rows}"
                )
            valid[language_tokens:] = False
        pad.append(valid)
    return np.concatenate(pad)


def make_att_2d_masks(pad: np.ndarray, att: np.ndarray) -> np.ndarray:
    """LeRobot/openpi ``make_att_2d_masks`` for one sequence: bool [N, N], [query, key]."""
    cumulative = np.cumsum(att)
    return (cumulative[None, :] <= cumulative[:, None]) & pad[None, :] & pad[:, None]


def prefix_mask(segments: Sequence[PrefixSegment], pad: np.ndarray) -> np.ndarray:
    """Attention mask of the prefix, bool [P, P]."""
    return make_att_2d_masks(pad, prefix_att(segments))


def prefix_positions(pad: np.ndarray) -> np.ndarray:
    """RoPE positions of the prefix rows: cumsum(pad) - 1, int32 [P]. Padding rows repeat
    their predecessor's position; they are masked, so the value does not matter."""
    return (np.cumsum(pad) - 1).astype(np.int32)


def prefix_token_mask(segments: Sequence[PrefixSegment], pad: np.ndarray, name: str) -> np.ndarray:
    """The prefix tokens a PrefixTokenMask lets a head attend to, bool [P]."""
    if name not in PrefixTokenMask.ALL:
        raise ValueError(f"Unknown prefix token mask {name!r}; expected one of {PrefixTokenMask.ALL}")
    image = np.concatenate([np.full(s.rows, s.kind == SegmentKind.IMAGE) for s in segments])
    image = np.pad(image, (0, pad.size - image.size))
    if name == PrefixTokenMask.IMAGE:
        return pad & image
    return pad & ~image if name == PrefixTokenMask.TEXT else pad.copy()


def suffix_mask(horizon: int, suffix_attention: str) -> np.ndarray:
    """Attention among the action tokens, bool [H, H]."""
    if suffix_attention not in SuffixAttention.ALL:
        raise ValueError(f"Unknown suffix attention {suffix_attention!r}; expected one of {SuffixAttention.ALL}")
    # LeRobot/openpi att flags: causal [1, 1, ...]; bidirectional [1, 0, 0, ...].
    att = np.ones(horizon, np.int32)
    if suffix_attention == SuffixAttention.BIDIRECTIONAL:
        att[1:] = 0
    return make_att_2d_masks(np.ones(horizon, bool), att)


def expert_mask(pad: np.ndarray, horizon: int, attention: str, suffix_attention: str) -> np.ndarray:
    """Attention mask of an expert layer, bool [H, P + H] (joint) or [H, P] (cross)."""
    prefix = np.broadcast_to(pad[None, :], (horizon, pad.size))
    if attention == ExpertAttention.CROSS:
        return prefix.copy()
    if attention != ExpertAttention.JOINT:
        raise ValueError(f"Unknown expert attention {attention!r}; expected one of {ExpertAttention.ALL}")
    return np.concatenate([prefix, suffix_mask(horizon, suffix_attention)], axis=1)


def expert_positions(pad: np.ndarray, horizon: int, attention: str) -> np.ndarray:
    """RoPE positions of the action tokens, int32 [H]: after the valid prefix for joint
    layers, from zero for cross layers (whose keys carry the backbone's positions)."""
    start = 0 if attention == ExpertAttention.CROSS else int(pad.sum())
    return np.arange(start, start + horizon, dtype=np.int32)


def additive_mask(mask: np.ndarray) -> np.ndarray:
    """Boolean mask -> the additive float32 form compiled graphs take (0 or float32 min)."""
    return np.where(mask, np.float32(0), np.finfo(np.float32).min).astype(np.float32)


def limit_instruction(segments: Sequence[PrefixSegment], limit: int | None) -> list[PrefixSegment]:
    """The segments with the instruction segment cut to ``limit`` rows (None: unchanged).

    The instruction segment's rows are the family's trained length T; rows past the prompt
    are masked padding, so fewer rows change no valid row's result. A limit above T, or a
    prefix without exactly one instruction segment, is refused.
    """
    if limit is None:
        return list(segments)
    language = [i for i, segment in enumerate(segments) if segment.kind == SegmentKind.LANGUAGE]
    if len(language) != 1:
        raise ValueError(f"max_instruction_tokens needs one instruction segment; the prefix has {len(language)}")
    index = language[0]
    trained = segments[index].rows
    if not 0 < limit <= trained:
        raise ValueError(f"max_instruction_tokens is {limit}; it must be 1..{trained}, the trained instruction length")
    return [replace(segment, rows=limit) if i == index else segment for i, segment in enumerate(segments)]


def instruction_rows(segments: Sequence[PrefixSegment]) -> int | None:
    """Rows of the instruction segment, or None without exactly one."""
    rows = [segment.rows for segment in segments if segment.kind == SegmentKind.LANGUAGE]
    return rows[0] if len(rows) == 1 else None
