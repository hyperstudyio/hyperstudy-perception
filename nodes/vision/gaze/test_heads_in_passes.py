"""A frame's heads go through Gaze-LLE a bounded number at a time, so a crowd costs passes and not memory."""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

# this node's models.py under its own name: another node's tests import a `models` of their own in the same session
_spec = importlib.util.spec_from_file_location("gaze_models", Path(__file__).with_name("models.py"))
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)
MOST_HEADS, GazeModel = models.MOST_HEADS, models.GazeModel


def test_a_frames_heads_are_scored_in_passes_in_their_order(monkeypatch):
    passes = []

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)

        def unsqueeze(self, _): return self
        def to(self, _): return self
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.values

    class no_grad:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=no_grad))
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(cvtColor=lambda f, _: f, COLOR_BGR2RGB=0))

    def net(batch):                                   # a head's "heatmap" is its box's left edge, its score the right
        boxes = batch["bboxes"][0]
        passes.append(len(boxes))
        return {"heatmap": [Tensor([[[b[0]]] for b in boxes])], "inout": [Tensor([b[2] for b in boxes])]}
    gaze = GazeModel.__new__(GazeModel)
    gaze.device, gaze.model, gaze.transform = None, net, lambda image: Tensor([0])
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    for n in (1, MOST_HEADS, MOST_HEADS + 1, 3 * MOST_HEADS + 5):
        passes.clear()
        heads = [(f"face:{k}", (k, 0, k + 1, 10)) for k in range(n)]
        found = gaze.predict(frame, heads)
        assert passes == [MOST_HEADS] * (n // MOST_HEADS) + ([n % MOST_HEADS] if n % MOST_HEADS else [])
        assert len(found) == n and all(abs(heat[0, 0] - k / 200) < 1e-6 and abs(score - (k + 1) / 200) < 1e-6
                                       for k, (heat, score) in enumerate(found))
    assert gaze.predict(frame, []) == []
