"""PE-A-Frame's codec runs over sections of a piece and gives one pass's frames: a convolution sees only nearby samples."""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

# this node's models.py under its own name: another node's tests import a `models` of their own in the same session
_spec = importlib.util.spec_from_file_location("sounds_models", Path(__file__).with_name("models.py"))
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)
CODEC_CONTEXT, CODEC_HOP, CODEC_SECTION = models.CODEC_CONTEXT, models.CODEC_HOP, models.CODEC_SECTION
codec_in_sections, sections = models.codec_in_sections, models.sections


def test_sections_tile_the_frames_with_context_inside_the_recording():
    assert sections(1) == [(0, 1, 0, 1)] and sections(CODEC_SECTION) == [(0, CODEC_SECTION, 0, CODEC_SECTION)]
    for frames in (CODEC_SECTION + 1, 3500, 3501, 7 * CODEC_SECTION):
        cut = sections(frames)
        assert cut[0][2] == 0 and cut[-1][3] == frames and all(a[3] == b[2] for a, b in zip(cut, cut[1:]))
        assert all(lo == max(0, a - CODEC_CONTEXT) and hi == min(frames, b + CODEC_CONTEXT) and b - a <= CODEC_SECTION
                   for lo, hi, a, b in cut)


class Local:
    """A stand-in codec: a frame is the sum of its own samples and of `reach` frames of samples on each side, with
    nothing past the ends (a convolution's zero padding); samples past the last whole frame make one more frame."""

    def __init__(self, reach):
        self.reach, self.longest = reach, 0

    def forward(self, x):
        self.longest = max(self.longest, x.shape[-1])
        frames = -(-x.shape[-1] // CODEC_HOP)
        padded = np.zeros(x.shape[:-1] + (frames * CODEC_HOP,), dtype=np.float64)
        padded[..., :x.shape[-1]] = x
        own = padded.reshape(x.shape[:-1] + (frames, CODEC_HOP)).sum(-1)
        wide = np.pad(own, [(0, 0)] * (own.ndim - 1) + [(self.reach, self.reach)])
        return sum(wide[..., k:k + frames] for k in range(2 * self.reach + 1))


def test_a_codec_in_sections_gives_one_passes_frames_and_is_never_given_the_whole_piece(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cat=lambda parts, dim: np.concatenate(parts, axis=dim)))
    rng = np.random.default_rng(0)
    for samples in (140 * 48000, 140 * 48000 + 777, CODEC_SECTION * CODEC_HOP, 12 * 48000):
        x = rng.integers(-100, 100, size=(1, 1, samples)).astype(np.float64)
        whole = Local(CODEC_CONTEXT).forward(x)
        codec = Local(CODEC_CONTEXT)                              # reaching as far as the context: still one pass's
        codec_in_sections(codec)
        assert np.array_equal(codec.forward(x), whole)
        if samples > CODEC_SECTION * CODEC_HOP:
            assert codec.longest <= (CODEC_SECTION + 2 * CODEC_CONTEXT) * CODEC_HOP + CODEC_HOP
    far = Local(CODEC_CONTEXT + 1)                                # and a codec that reaches further would not be
    x = rng.integers(-100, 100, size=(1, 1, 140 * 48000)).astype(np.float64)
    whole = far.forward(x)
    codec_in_sections(far)
    assert not np.array_equal(far.forward(x), whole)
