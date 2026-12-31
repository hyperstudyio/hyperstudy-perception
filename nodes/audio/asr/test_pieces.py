"""A long recording in pieces cut at its pauses (pieces.py). Run: uv run --no-project --with pytest --with numpy
--with av --with-editable ./sdk pytest nodes/audio/asr"""

import numpy as np

import pieces
from nemo_tokens import Token

RATE = 16000


def speech(seconds: float, pauses: list[tuple[float, float]], seed: int = 3) -> np.ndarray:
    """Noise as loud as speech, silent in each (start, end) of `pauses`."""
    rng = np.random.default_rng(seed)
    out = rng.integers(-8000, 8000, int(seconds * RATE)).astype(np.int16)
    for a, b in pauses:
        out[int(a * RATE):int(b * RATE)] = 0
    return out


def test_a_short_recording_is_one_pass():
    for seconds in (0.5, 12, 30):                                             # as long as a piece: still one
        samples = speech(seconds, [(5, 6)])
        assert pieces.cuts(samples, RATE) == [(0, len(samples))]


def test_a_long_recording_is_cut_in_its_pauses_end_to_end():
    samples = speech(100, [(25.0, 25.6), (51.0, 51.6), (79.0, 79.6)])
    got = pieces.cuts(samples, RATE)
    assert got[0][0] == 0 and got[-1][1] == len(samples)
    assert all(a[1] == b[0] for a, b in zip(got, got[1:]))                    # nothing heard twice, nothing left out
    assert [round(e / RATE, 1) for _, e in got[:-1]] == [25.3, 51.3, 79.3]    # each cut in the middle of a pause
    assert max(e - s for s, e in got) <= 30 * RATE


def test_with_no_pause_a_piece_still_ends_within_its_length():
    samples = speech(2718, [])                                                # the 45 minutes that ran out, no silence
    got = pieces.cuts(samples, RATE)
    assert got[0][0] == 0 and got[-1][1] == len(samples) and all(a[1] == b[0] for a, b in zip(got, got[1:]))
    lengths = [(e - s) / RATE for s, e in got]
    assert max(lengths) <= 30 and min(lengths[:-1]) >= 30 * (1 - pieces.SEARCH)
    assert 2718 / 30 <= len(got) <= 2718 / 22.5 + 1


def test_the_cuts_are_the_same_whatever_the_machine_and_follow_the_setting():
    samples = speech(200, [(40, 41), (118, 119)])
    assert pieces.cuts(samples, RATE) == pieces.cuts(samples.copy(), RATE)
    assert pieces.cuts(np.zeros(200 * RATE, np.int16), RATE)[0] == (0, (1125 + 180 + 7) * 320)   # all as quiet: the middle
    longer = pieces.cuts(samples, RATE, 60.0)
    assert len(longer) < len(pieces.cuts(samples, RATE)) and max(e - s for s, e in longer) <= 60 * RATE


def test_too_little_at_the_end_to_hear_alone_stays_with_the_piece_before():
    samples = speech(30.4, [(29.5, 30.0)])                                    # the cut falls 0.65 s before the end
    got = pieces.cuts(samples, RATE)
    assert got[-1][1] == len(samples) and all((e - s) >= RATE for s, e in got)
    assert all(a[1] == b[0] for a, b in zip(got, got[1:]))


def test_the_pieces_tokens_are_laid_end_to_end_at_the_recordings_time():
    a = [Token(1, " a", 0.5, 0.2, 0.9), Token(2, " b", 24.0, 0.3, 0.9)]
    b = [Token(3, " c", 0.1, 0.2, 0.9), Token(4, " d", 3.0, 0.2, 0.9)]
    got = pieces.joined([(0.0, a), (25.3, b)])
    assert [t.id for t in got] == [1, 2, 3, 4]
    assert [round(t.start, 3) for t in got] == [0.5, 24.0, 25.4, 28.3] and round(got[2].end, 3) == 25.6
    assert pieces.joined([(0.0, a), (25.3, [])]) == a and pieces.joined([]) == []
    late = [Token(5, " e", 25.5, 0.2, 0.9)]                                    # timed past its piece's end
    assert [round(t.start, 3) for t in pieces.joined([(0.0, late), (25.3, b)])] == [25.5, 25.5, 28.3]
