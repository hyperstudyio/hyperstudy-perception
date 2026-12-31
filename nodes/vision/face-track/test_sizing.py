"""Face tracks' sizes from the GPU memory it was given (sizing.py). Run: uv run --no-project --with pytest --with numpy
--with av --with-editable ./sdk pytest nodes/vision/face-track/test_sizing.py"""

import sizing
from perception_node import GB, GPU_HEADROOM


def test_the_batch_is_the_setting_where_frames_fit_and_fewer_where_they_do_not():
    card = lambda gb: gb * GB * GPU_HEADROOM
    assert sizing.frames_that_fit(card(24), "cuda", 1920, 1080, 32) == 32        # 10.6 GB of 20.4
    assert sizing.frames_that_fit(card(8), "cuda", 1920, 1080, 32) == 19         # the least card the step takes
    assert sizing.frames_that_fit(card(24), "cuda", 3840, 2160, 32) == 15        # 4K: 41 GB at 32
    assert sizing.frames_that_fit(card(48), "cuda", 3840, 2160, 32) == 31
    assert sizing.frames_that_fit(card(2), "cuda", 3840, 2160, 32) == 1          # not one fits: one is tried
    assert sizing.frames_that_fit(card(24), "cuda", 1920, 1080, 8) == 8          # never above the setting
    # a 16 GB Mac (Metal recommends about 10.7): 24 GB at 32 before
    assert sizing.frames_that_fit(card(10.7), "mps", 1920, 1080, 32) == 12
    assert sizing.frames_that_fit(None, "cuda", 1920, 1080, 32) == 32 == sizing.frames_that_fit(card(1), "cpu", 1920, 1080, 32)
    assert sizing.faces_that_fit(card(24), "cuda") == 256 == sizing.faces_that_fit(None, "mps")
    assert sizing.faces_that_fit(card(4), "cuda") == 180 and sizing.faces_that_fit(card(6), "mps") == 119
    assert sizing.faces_that_fit(card(0.2), "cuda") == 1 and sizing.faces_that_fit(card(1), "cpu") == 256
    assert round(sizing.needs_gb("cuda", 1920, 1080), 2) == 0.76 and sizing.needs_gb("cpu", 1920, 1080) is None
    assert sizing.record(19, 256) == {"batch_size": 19, "faces_per_pass": 256}
