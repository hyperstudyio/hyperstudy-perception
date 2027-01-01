"""How many frames py-feat takes in a batch, and how many faces its models take in a pass: from the frame's size and the
kind of device alone, sized for the least device the step is meant for (SIZED_FOR_GB). Pure Python: no torch here.

Not from the memory of the machine it runs on: py-feat's values differ a little between batch sizes (below), and a
result is cached for every machine of one platform and accelerator (Decisions, Cache identity), so two machines must
choose the same sizes. A device with less than those sizes need is refused, saying what to lower (needs_gb).

Detectorv2 holds two things that grow. Its detector (RetinaFace) takes a batch of whole frames, so its memory grows
with frames x pixels: the batch is sized to the frame (frames). Its multitask and identity models then take
the batch's faces (15 and 16 MB a face), and how many faces a batch holds is not known until they are detected: py-feat
runs them at most face_batch_size at a time, which faces sets. Until py-feat 2.1.6 nothing bounded the faces:
it also copied a whole frame for every face it cut out (23.7 MiB a face of 1080p), and 711 faces in 32 frames of a
crowd were the 16.48 GiB a 24 GB card was asked for in one piece (run a0e870; cosanlab/py-feat#384). From 2.1.6 each
frame's faces are sampled from that one frame.

Measured 2026-12-30, GB. CUDA (RTX PRO 6000, bf16 multitask, peak allocated): frames 0.71/0.95/1.46/2.48 at 480p,
1.71/2.99/5.54/10.63 at 1080p and 5.53/10.61/20.77/41.08 at 2160p for batches of 4/8/16/32, which is 0.44 + 0.154 a
megapixel a frame; faces 15.5 (multitask) and 16.4 (identity) for 1,024, linear. MPS (M5 Max, float32, what the driver
held after a pass, which keeps its cache): frames 9.6 at 720p, 16.3 at 1080p and 66.0 at 2160p for a batch of 32,
0.25 to 0.32 a megapixel a frame; faces 15.7 (multitask) and 8.7 (identity) for 512.

py-feat's values are the same for the same batch twice, and differ a little between batch sizes (32 against 8 on the
same 1080p frames: action units by 0.0006 at the median and 0.02 at the 99th percentile, landmarks by 0.004 px and
1.5 px), so the layer's producer records the batch and the pass used (record).
"""

from __future__ import annotations

from perception_node import CUDA_OVERHEAD_GB, GB, GPU_HEADROOM, fit

# per device: what the models hold with nothing in them, a megapixel of one frame in a batch, one face in a pass
COSTS_GB = {"cuda": {"fixed": 0.44, "megapixel": 0.154, "face": 0.0164},
            "mps": {"fixed": 1.4, "megapixel": 0.30, "face": 0.031}}
MOST_FACES = 256   # faces in one pass where memory allows: 4.2 GB on CUDA, 7.9 GB on MPS
# the least device the sizes are chosen for, GB it can give a process: the least card of a whole run's pod
# (pod_run.MIN_VRAM_GB: an RTX PRO 4000 reports 23.43, less its CUDA context, CUDA_OVERHEAD_GB), and half a 16 GB Mac's
# memory. Metal is said to recommend a process two thirds of that Mac's memory (10.67), which was not read on one: a
# 128 GB Mac gives 0.84 of its own, so the share is not one number, and the sizes keep well under it, as the node
# refuses a device whose own figure (Node.gpu_budget()) they do not fit.
SIZED_FOR_GB = {"cuda": 23.43 - CUDA_OVERHEAD_GB, "mps": 8.0}


def _budget(device: str) -> float | None:
    return SIZED_FOR_GB[device] * GB * GPU_HEADROOM if device in SIZED_FOR_GB else None


def frames(device: str, width: int, height: int, most: int) -> int:
    """Frames of width x height in a batch on `device`: the setting (`most`) where they fit the device the step is
    sized for, fewer where they do not, one at the least. The setting on a CPU."""
    cost = COSTS_GB.get(device)
    if cost is None:
        return most
    return fit(_budget(device), cost["fixed"] * GB, cost["megapixel"] * GB * width * height / 1e6, most)


def faces(device: str, most: int = MOST_FACES) -> int:
    """Faces in one pass of the multitask and identity models on `device`."""
    cost = COSTS_GB.get(device)
    if cost is None:
        return most
    return fit(_budget(device), cost["fixed"] * GB, cost["face"] * GB, most)


def needs_gb(device: str, width: int, height: int, batch: int, faces_a_pass: int) -> float | None:
    """What the step holds on `device` with these sizes: the larger of a batch of frames and a pass of faces."""
    cost = COSTS_GB.get(device)
    if cost is None:
        return None
    return cost["fixed"] + max(cost["megapixel"] * width * height / 1e6 * batch, cost["face"] * faces_a_pass)


def record(batch: int, faces: int) -> dict:
    """What the layer's producer says of the sizes used."""
    return {"batch_size": batch, "faces_per_pass": faces}
