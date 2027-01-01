"""Face tracks' sizes from the frame's size and the kind of device (sizing.py). Run: uv run --no-project --with pytest
--with numpy --with av --with-editable ./sdk pytest nodes/vision/face-track/test_sizing.py"""

import sizing


def test_the_sizes_depend_on_the_frame_and_the_kind_of_device_alone():
    assert sizing.frames("cuda", 1920, 1080, 32) == 32        # 10.6 GB of a 24 GB card's 19.3
    assert sizing.frames("cuda", 3840, 2160, 32) == 14        # 4K: 41 GB at 32
    assert sizing.frames("cuda", 1920, 1080, 8) == 8          # never above the setting
    assert sizing.frames("mps", 1920, 1080, 32) == 8          # a 16 GB Mac: 16.3 GB at 32
    assert sizing.frames("mps", 7680, 4320, 32) == 1          # not one fits: one is tried, and the node says what it needs
    assert sizing.frames("cpu", 1920, 1080, 32) == 32
    assert sizing.faces("cuda") == 256 and sizing.faces("mps") == 174 and sizing.faces("cpu") == 256
    assert sizing.record(19, 256) == {"batch_size": 19, "faces_per_pass": 256}


def test_what_the_sizes_need_fits_the_device_they_are_chosen_for():
    from perception_node import GPU_HEADROOM
    for device, sizes in (("cuda", [(1280, 720), (1920, 1080), (3840, 2160)]), ("mps", [(1280, 720), (1920, 1080), (3840, 2160)])):
        for w, h in sizes:
            need = sizing.needs_gb(device, w, h, sizing.frames(device, w, h, 32), sizing.faces(device))
            assert need <= sizing.SIZED_FOR_GB[device] * GPU_HEADROOM
    assert round(sizing.needs_gb("cuda", 1920, 1080, 32, 256), 1) == 10.7 and sizing.needs_gb("cpu", 1920, 1080, 32, 256) is None


def test_the_least_card_of_a_pod_takes_a_4k_video():
    """An RTX PRO 4000 (23.43 GB, 0.7 of it the CUDA context): what Node.gpu_budget() gives there holds the sizes."""
    from perception_node import CUDA_OVERHEAD_GB, GPU_HEADROOM
    budget = (23.43 - CUDA_OVERHEAD_GB) * GPU_HEADROOM       # min(given, free + reserved) * GPU_HEADROOM, in GB
    for w, h in ((1920, 1080), (3840, 2160)):
        assert sizing.needs_gb("cuda", w, h, sizing.frames("cuda", w, h, 32), sizing.faces("cuda")) <= budget


def test_a_16_gb_mac_takes_the_sizes_chosen_for_it():
    """The sizes fit what Node.gpu_budget() gives of a 16 GB Mac, were Metal to recommend it only 0.55 of its memory
    (two thirds is what is said of one; a 128 GB Mac measures 0.84)."""
    from perception_node import GPU_HEADROOM
    budget = 16 * 0.55 * GPU_HEADROOM
    for w, h in ((1280, 720), (1920, 1080), (3840, 2160)):
        assert sizing.needs_gb("mps", w, h, sizing.frames("mps", w, h, 32), sizing.faces("mps")) <= budget
