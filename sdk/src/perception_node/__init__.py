"""The node side of the perception graph's file protocol. Standard library only: it is installed into every model
environment, which share nothing else.

The coordinator makes a fresh attempt directory, writes request.json into it and runs the node with
`--request PATH`. The node reads its inputs (paths), writes outputs under the request's out_dir, and finishes by
writing response.json next to the request. The coordinator then validates, hashes and publishes the outputs; a node
never writes into the artifact store, so a node that crashes or is orphaned cannot corrupt it.

    from perception_node import Node, NodeError

    with Node() as node:
        video = node.input("video")              # a Path
        shots = detect(video, node.config["threshold"])
        node.write_json("shots", "shots.json", shots)
        node.model("PySceneDetect AdaptiveDetector", licence_mode="commercial-ok", licence="BSD-3-Clause")

Errors: raise NodeError(code, message). Codes: transient (worth retrying: a network error, a busy device),
input (the inputs cannot be processed), schema, privacy, licence (terminal). Any other exception is reported as
`internal` with its traceback, and is terminal: retrying a bug does not fix it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

PROTOCOL = 1
# resources: the node ran out of memory (GPU or RAM). Terminal like the others: the same input on the same device would
# run out again, so the fix is a smaller memory setting in the graph's config, or another device.
ERROR_CODES = ("transient", "input", "schema", "privacy", "licence", "resources", "internal")
MEMORY_SETTINGS = ("batch_size",)   # config keys that trade memory for speed, named in the message


# The share of a GPU's memory budget a node plans to fill: the rest is for what its cost formula leaves out (the
# allocator's own blocks, a library's work buffers) and for the formula being a little off.
GPU_HEADROOM = 0.85
GB = 2**30
# What a process holds of a CUDA card outside PyTorch's allocator: the CUDA context and cuDNN's and cuBLAS's own buffers
# (0.64 to 0.68 GB for each of five nodes over a 45 minute video, an RTX PRO 6000, 2026-12-30)
CUDA_OVERHEAD_GB = 0.7


def fit(budget: float | None, fixed: float, each: float, most: int, least: int = 1) -> int:
    """How many items (frames of a batch, faces of a pass) fit in `budget` bytes of GPU memory, for a node whose
    forward pass costs `fixed` bytes (weights, what does not grow) and `each` bytes an item: at most `most` (the
    node's setting, which is as fast as it gets), at least `least` (which it then tries, and says so if that runs out).
    No budget (a CPU, a device that does not say): `most`."""
    if budget is None or each <= 0:
        return most
    return max(least, min(most, int((budget - fixed) // each)))


def _metal_working_set() -> int:
    """Bytes Metal recommends a process keeps to on this Mac, from the library the node's environment has."""
    try:
        import torch
        return int(torch.mps.recommended_max_memory())
    except ImportError:
        import mlx.core as mx
        return int(mx.device_info()["max_recommended_working_set_size"])


def _gpu_held_gb(pid: int) -> float | None:
    """GB of GPU memory the NVIDIA driver counts for process `pid` now, over every card; None when nvidia-smi is not
    here, does not answer, or does not list the process."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
        mib = [float(used) for line in out.splitlines() for p, _, used in [line.partition(",")] if p.strip() == str(pid)]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return round(sum(mib) / 1024, 2) if mib else None


def out_of_memory(exc: BaseException) -> bool:
    """PyTorch's OutOfMemoryError (CUDA), MPS's RuntimeError, and Python's MemoryError."""
    return (isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"
            or (isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()))


class NodeError(Exception):
    def __init__(self, code: str, message: str):
        if code not in ERROR_CODES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(message)
        self.code = code


class Node:
    def __init__(self, argv: list[str] | None = None):
        parser = argparse.ArgumentParser()
        parser.add_argument("--request", type=Path, required=True)
        args = parser.parse_args(argv)
        self.request_path: Path = args.request
        self.request: dict = json.loads(self.request_path.read_text())
        if self.request.get("protocol") != PROTOCOL:
            raise SystemExit(f"request protocol {self.request.get('protocol')} is not {PROTOCOL}")
        self.out_dir = Path(self.request["out_dir"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.config: dict = self.request.get("config", {})
        self.accelerator: str = self.request.get("accelerator", "cpu")   # cpu | mps | cuda: where placement put this run
        self._outputs: dict[str, dict] = {}
        self._models: list[dict] = []
        self._usage: dict = {}
        self._replies_from: set[str] = set()   # the machines whose kept replies this attempt used (kept)
        self._gpu_limit: float | None = None
        self._t0 = time.time()

    # --- inputs ---------------------------------------------------------------------------------------------

    def input(self, name: str) -> Path:
        try:
            return Path(self.request["inputs"][name]["path"])
        except KeyError:
            raise NodeError("input", f"no input {name!r} in the request") from None

    def input_json(self, name: str):
        return json.loads(self.input(name).read_text())

    def secret(self, name: str) -> str:
        """A secret the request names, from the environment the coordinator gave this process."""
        if name not in self.request.get("secrets", []):
            raise NodeError("input", f"secret {name} was not requested by this node's manifest")
        value = os.environ.get(name)
        if not value:
            raise NodeError("input", f"secret {name} is not set")
        return value

    # --- replies kept between attempts -------------------------------------------------------------------------

    @staticmethod
    def _kept_name(sent) -> str:
        return hashlib.sha256(json.dumps(sent, sort_keys=True, separators=(",", ":")).encode()).hexdigest() + ".json"

    @staticmethod
    def _kept_reply(path: Path):
        """The reply a kept file holds, or None: never read through a link, and not a reply if it does not parse."""
        if path.is_symlink() or not path.is_file():
            return None
        try:
            return json.loads(path.read_text())["reply"]
        except (ValueError, KeyError, TypeError):
            return None

    def kept(self, sent, holds=(), accept=None):
        """The reply kept for exactly `sent` (JSON: a paid call's whole request, its media as hashes), or None. A step
        that pays for each of many calls asks this first, so an attempt after a failure pays only for the calls the
        earlier ones did not finish. `holds`: keys a reply must have (its schema's required ones); one without them is
        not a reply to this; nor is one `accept` raises ValueError, KeyError or TypeError for. Its own attempts' replies first (the request's keep_dir: every attempt of the run's node
        has the same one); then those the run's step paid for on another machine, which came back with the run
        (kept_from). A reply of that machine's is its word: the response names the machine (usage.replies_from), so
        the coordinator records where the result came from and does not cache it as this machine's own."""
        name = self._kept_name(sent)
        places = [(None, self.request.get("keep_dir"))] + [(f.get("host"), f.get("dir")) for f in self.request.get("kept_from") or []]
        for host, folder in places:
            reply = self._kept_reply(Path(folder) / name) if folder else None
            if reply is None or (holds and not (isinstance(reply, dict) and all(k in reply for k in holds))):
                continue
            if accept is not None:   # the caller's own check of a reply (it raises): one it refuses was not used, so
                try:                 # the result is not its machine's word, and the next place is looked in
                    accept(reply)
                except (ValueError, KeyError, TypeError):
                    continue
            if host:
                self._replies_from.add(host)   # a set: a step's calls may be made on several threads
            return reply
        return None

    def keep(self, sent, reply) -> None:
        """Keep `reply` (JSON) as the answer to `sent`, as soon as it is paid for. Written beside its place and moved
        there, so a reply is whole or absent (the calls of one step may be made on several threads)."""
        if not self.request.get("keep_dir"):
            return
        path = Path(self.request["keep_dir"]) / self._kept_name(sent)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}")
        part.write_text(json.dumps({"reply": reply}, separators=(",", ":")))
        os.replace(part, path)

    # --- outputs ---------------------------------------------------------------------------------------------

    def path(self, name: str, relative: str) -> Path:
        """Where to write output `name` (a file, or a directory for tree outputs). Declares the output."""
        p = self.out_dir / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        self._outputs[name] = {"path": relative}
        return p

    def write_json(self, name: str, relative: str, doc) -> Path:
        p = self.path(name, relative)
        p.write_text(json.dumps(doc, separators=(",", ":")))
        return p

    def producer(self, timings: dict | None = None, device: str | None = None, sizing: dict | None = None) -> dict:
        """The bundle layer `producer` block: stage and models from the manifest, and the device. `sizing` is what the
        node chose from the device's memory where the choice changes the data (a batch size, how many items a pass): kept in
        the layer, and in the response's usage, so a result says how it was computed.

        Deliberately without the run time or timings: a stored layer must be the same bytes whenever the same inputs
        produce the same data, or every downstream node would miss the cache after an upstream rerun. Timings go to
        the response's usage; `perception export` writes run_at and timings into the bundle's copy of the layer."""
        if timings:
            self._usage.setdefault("timings", {}).update(timings)
        base = self.request.get("producer", {})
        if sizing:
            self._usage.setdefault("sizing", {}).update(sizing)
        return {**base, "models": self._models or base.get("models", []), "config": self.config,
                "device": device, **({"sizing": sizing} if sizing else {}), "run_at": None, "timings": {}}

    def model(self, id: str, licence_mode: str, source: str | None = None, revision: str | None = None, licence: str | None = None):
        """Record a model this run used (the coordinator checks it against the manifest's licence mode)."""
        self._models.append({"id": id, "source": source, "revision": revision, "licence": licence, "licence_mode": licence_mode})

    def gpu_budget(self) -> float | None:
        """Bytes of GPU memory this process may plan to hold in all (its weights included), or None where there is no
        figure (a CPU). The smaller of what the scheduler gave it (the request's gpu_budget_gb: the whole card for a
        node that has it alone, its runner's minimum_vram_gb for one that shares it) and what the device can give it
        now (CUDA: what is free and what this process already holds; Apple silicon: the working set Metal recommends,
        read through PyTorch or MLX, whichever the node has), less GPU_HEADROOM. A node sizes its batch from
        it (fit) and reports what it chose (usage)."""
        known = []
        given = self.request.get("gpu_budget_gb")
        if given:
            known.append(float(given) * GB)
        try:
            if self.accelerator == "cuda":
                import torch
                known.append(float(torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()))
            elif self.accelerator == "mps":
                known.append(float(_metal_working_set()))
        except Exception:   # no such library in this node's environment, or a device that does not answer: what was given
            pass
        return min(known) * GPU_HEADROOM if known else None

    def keep_to_gpu_booking(self) -> float | None:
        """Hold this process's PyTorch to the GPU memory the scheduler booked for it on a card it shares (the request's
        gpu_budget_gb, less CUDA_OVERHEAD_GB), and return that limit in bytes; None where there is nothing to hold it
        to (no booking, not CUDA). The nodes beside it were placed around its booking, and PyTorch keeps what it
        frees for itself: without a limit Gaze held 8.65 GB of a card with 2.5 GB in use (run 7dadb6). With one,
        PyTorch gives back what it kept before it takes more, and a node that needs more than it booked runs out
        itself, saying so, and takes nothing from a neighbour. A node with a card to itself is booked all of it."""
        given = self.request.get("gpu_budget_gb")
        if self.accelerator != "cuda" or not given:
            return None
        import torch
        total = torch.cuda.mem_get_info()[1]
        limit = min(float(total), max(0.0, float(given) - CUDA_OVERHEAD_GB) * GB)
        torch.cuda.set_per_process_memory_fraction(limit / total)
        self._gpu_limit = limit
        return limit

    def usage(self, **values):
        """Billable or measured usage: seconds, tokens_in, tokens_out, usd, device..."""
        self._usage.update(values)

    def _peak_gpu(self):
        """What this process took of the GPU, into usage, for every node on CUDA, failed or not: what a node's booking
        (its runner's minimum_vram_gb) and its cost formula are checked against (the scheduler says so when a node
        held more than it was booked). gpu_held_gb: what the driver counts for this process as it ends (nvidia-smi),
        which is everything, whichever library took it (PyTorch's blocks, ONNX Runtime's arena, the CUDA context);
        absent where the driver does not show this process (a container with its own process ids). For PyTorch also
        peak_gpu_gb, the most its allocator reserved, and peak_gpu_allocated_gb, the most its tensors filled."""
        if self.accelerator != "cuda":
            return
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_initialized():
                self._usage["peak_gpu_gb"] = round(torch.cuda.max_memory_reserved() / GB, 2)
                self._usage["peak_gpu_allocated_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
        except Exception:
            pass
        held = _gpu_held_gb(os.getpid())
        if held is not None:
            self._usage["gpu_held_gb"] = held
        if self.request.get("gpu_budget_gb"):
            self._usage["gpu_budget_gb"] = self.request["gpu_budget_gb"]

    # --- lifecycle -------------------------------------------------------------------------------------------

    def __enter__(self) -> "Node":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        error = None
        if exc is not None:
            if isinstance(exc, NodeError):
                error = {"code": exc.code, "message": str(exc)}
            elif isinstance(exc, KeyboardInterrupt):
                error = {"code": "transient", "message": "interrupted"}
            elif out_of_memory(exc):
                knobs = [f"{k} (now {self.config[k]})" for k in MEMORY_SETTINGS if k in self.config]
                hint = f"lower {' or '.join(knobs)} in the graph's config for this node" if knobs else "run it on a device with more memory"
                if self._gpu_limit is not None and self.request.get("gpu_budget_gb"):
                    # held to its booking on a shared card: the card may have had room, the booking did not
                    hint = (f"this input needs more than the {self.request['gpu_budget_gb']:g} GB of GPU memory the step is "
                            f"booked on a card it shares (its manifest's minimum_vram_gb): raise that, or {hint}")
                error = {"code": "resources", "message": f"out of memory on {self.accelerator}: {exc}. To fix: {hint}.",
                         "traceback": traceback.format_exc()}
            else:
                error = {"code": "internal", "message": f"{exc_type.__name__}: {exc}", "traceback": traceback.format_exc()}
        self._peak_gpu()
        response = {
            "protocol": PROTOCOL, "ok": error is None, "outputs": self._outputs if error is None else {},
            "models": self._models, "usage": {"seconds": round(time.time() - self._t0, 3), **self._usage,
                                               **({"replies_from": sorted(self._replies_from)} if self._replies_from else {})},
            "host": {"platform": sys.platform, "machine": platform.machine(), "python": platform.python_version()},
            "error": error,
        }
        tmp = self.request_path.with_name("response.json.tmp")
        tmp.write_text(json.dumps(response, indent=1))
        os.replace(tmp, self.request_path.with_name("response.json"))   # the coordinator never sees half a response
        if error:
            print(f"node failed ({error['code']}): {error['message']}", file=sys.stderr)
            sys.exit(1)
        return False
