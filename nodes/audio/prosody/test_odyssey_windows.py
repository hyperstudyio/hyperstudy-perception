"""A long utterance is scored in equal windows, so the emotion model's memory does not grow with what was said."""
import sys
import types

import numpy as np

import odyssey
from odyssey import MAX_SAMPLES, MIN_SAMPLES, RATE, windows


def test_a_clip_no_longer_than_a_pass_is_one_pass_and_a_longer_one_the_fewest_equal_windows():
    assert windows(1) == [(0, 1)] and windows(MAX_SAMPLES) == [(0, MAX_SAMPLES)]
    assert windows(MAX_SAMPLES + 1) == [(0, MAX_SAMPLES // 2), (MAX_SAMPLES // 2, MAX_SAMPLES + 1)]
    for samples in (MAX_SAMPLES + 1, 75 * RATE, 3 * MAX_SAMPLES, 7_777_777):
        cut = windows(samples)
        assert cut[0][0] == 0 and cut[-1][1] == samples and all(a[1] == b[0] for a, b in zip(cut, cut[1:]))
        assert len(cut) == -(-samples // MAX_SAMPLES) and max(b - a for a, b in cut) <= MAX_SAMPLES
        assert max(b - a for a, b in cut) - min(b - a for a, b in cut) <= 1      # equal, to a sample


def test_a_long_clips_outputs_are_the_mean_of_its_windows_and_no_pass_is_longer_than_the_most(monkeypatch):
    """With a model whose output is its input's mean and length: a short clip is passed whole, as it always was."""
    seen = []

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def unsqueeze(self, _):
            return self

        def to(self, _):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class no_grad:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    torch = types.SimpleNamespace(tensor=lambda v, dtype=None: Tensor(v), float32=None, no_grad=no_grad,
                                  ones=lambda *shape, device=None: None)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def model(x, _mask):
        seen.append(len(x.values))
        return [Tensor([x.values.mean(), len(x.values), 1.0])]
    config = {"mean": 0.0, "std": 1.0}
    short, long = np.full(5 * RATE, 0.5, dtype=np.float32), np.concatenate([np.zeros(MAX_SAMPLES), np.ones(MAX_SAMPLES // 2)]).astype(np.float32)
    out = odyssey.run(model, config, [short, np.zeros(MIN_SAMPLES - 1, dtype=np.float32), long], None)
    assert seen == [5 * RATE, 3 * MAX_SAMPLES // 4, 3 * MAX_SAMPLES // 4] and out[1] is None
    assert abs(out[0][0] - 0.5) < 1e-5 and out[0][1] == 5 * RATE
    assert abs(out[2][0] - (0.0 + 2 / 3) / 2) < 1e-5 and out[2][1] == 3 * MAX_SAMPLES // 4 and out[2][2] == 1.0
