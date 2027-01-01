"""A long recording in pieces cut at its pauses, for both runners (node.py, node_nemo.py).

Why pieces at all: Parakeet's encoder attends over all of what it is given, so one pass's memory grows with the square
of its length (an attention tensor is frames x (2 frames - 1) x 8 heads x 4 bytes: 68.79 GiB for 45 minutes, which a
24 GB card was asked for, run a0e870). And why short ones: the longer the pass, the more speech the model leaves out.
BENCHMARK below is the measurement the piece length comes from. It is not a memory setting and does not depend on
the machine, so the same recording is cut in the same places, and transcribed the same, everywhere.

Where the cuts fall: each piece ends at the quietest moment of its last quarter (cuts), so a cut falls in a pause
where there is one and no word is heard twice or joined from two hearings: the pieces' tokens are moved to the
recording's time and laid end to end (joined). The energy is summed in whole numbers, so the same samples give the same
cuts on every machine. A recording no longer than a piece is one pass.

Numpy only: no torch, no MLX.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

PIECE_S = 30.0      # the longest piece: the `piece_seconds` setting's default (BENCHMARK)
SEARCH = 0.25       # the share of a piece, at its end, in which its cut is looked for
FRAME_S = 0.02      # the energy is measured in frames this long
PAUSE_S = 0.3       # and a cut is the middle of the quietest stretch this long
LEAST_S = 1.0       # a last piece shorter than this stays with the one before it

# Word error rate against human transcripts (NeMo on an RTX PRO 6000, 2026-12-30; Whisper's English normaliser), on
# 11 TED talks (TED-LIUM long-form, 6 s to 25 min), 5 podcast episodes (Rev16, 36 min to 2.2 h) and 4 earnings calls
# (Earnings-21, 41 to 96 min). Pieces cut at pauses, by their longest length:
#     10 s  2.69 / 13.16 / 7.61      15 s  2.50 / 12.28 / 6.93      20 s  2.38 / 11.74 / 6.75
#     30 s  2.33 / 11.03 / 6.57      45 s  2.66 / 11.21 / 6.78      60 s  2.93 / 11.23 / 7.11
# against 300 s chunks overlapping by 15 s and joined as parakeet-mlx joins them, 3.16 / 11.19 / 7.68; NeMo's local
# attention over the whole recording, 2.78 / 11.26 / 8.32; and a whole talk in one pass, 2.89 (72 GB). What changes
# with length is the words left out: 0.57% of a TED talk's at 30 s, 1.33% at 60 s and in one pass.
BENCHMARK = {"ted": 2.33, "rev16": 11.03, "earnings21": 6.57}   # at PIECE_S, percent


def cuts(samples: np.ndarray, rate: int, piece_s: float = PIECE_S) -> list[tuple[int, int]]:
    """The (start, end) sample ranges to transcribe, end to end over the whole recording: one when it is no longer
    than piece_s, else pieces of at most piece_s, each ending in the middle of the quietest PAUSE_S of its last
    SEARCH (the middle of the first such stretch, where the quiet lasts)."""
    total = len(samples)
    if total <= int(piece_s * rate):
        return [(0, total)]
    hop = max(1, int(FRAME_S * rate))
    frames = total // hop
    # each frame's energy, exactly: int16 squared, summed in int64 (a frame of full-scale samples is 3.4e11)
    energy = (samples[:frames * hop].astype(np.int64).reshape(frames, hop) ** 2).sum(axis=1)
    width = max(1, round(PAUSE_S / FRAME_S))
    running = np.concatenate(([0], np.cumsum(energy)))
    stretch = running[width:] - running[:-width]          # stretch[k]: the energy of frames k .. k + width - 1
    step = int(piece_s / FRAME_S)                          # a piece's frames, at most
    out, at = [], 0                                        # `at`: the frame the next piece starts on
    while (frames - at) > step:
        first = at + int(step * (1 - SEARCH))
        last = min(at + step - width, len(stretch) - 1)    # the stretch ends inside the piece
        window = stretch[first:last + 1]
        k = int(np.argmin(window))
        run = 1                                            # as quiet for a while (digital silence): its middle
        while k + run < len(window) and window[k + run] == window[k]:
            run += 1
        cut = first + k + (run - 1) // 2 + width // 2
        out.append((at * hop, cut * hop))
        at = cut
    if out and total - at * hop < LEAST_S * rate:          # too little left to hear alone: with the last piece
        out[-1] = (out[-1][0], total)
    else:
        out.append((at * hop, total))
    return out


def shifted(tokens: list, offset_s: float) -> list:
    """A piece's tokens at the recording's time: each start moved by the piece's offset, its end start + duration."""
    return [replace(t, start=t.start + offset_s) for t in tokens] if offset_s else list(tokens)


def joined(heard: list[tuple[float, list]]) -> list:
    """Every piece's (offset in seconds, tokens at the piece's own time) -> the recording's tokens, in order. The
    pieces do not overlap, so nothing is merged; a token a piece timed past its own end starts no earlier than the
    token before it."""
    out: list = []
    for offset, tokens in heard:
        for t in shifted(tokens, offset):
            if out and t.start < out[-1].start:
                t = replace(t, start=out[-1].start)
            out.append(t)
    return out
