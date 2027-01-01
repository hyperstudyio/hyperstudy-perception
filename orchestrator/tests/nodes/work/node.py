"""A test node: sums its inputs' `value`s plus config `add`, after `sleep` seconds. It records each execution (a file
in `record_dir`) and can fail on purpose: `fail` = transient | crash | schema | internal | input, for attempts up to
`fail_until` (so a retried transient failure can then succeed). `oom` raises an exception named like PyTorch's
(torch.OutOfMemoryError) without needing torch."""

import json
import os
import time
from pathlib import Path

from perception_node import Node, NodeError

with Node() as node:
    c = node.config
    record = Path(c["record_dir"])
    record.mkdir(parents=True, exist_ok=True)
    # the card it was given, if any (scheduler.card_for), and which SDK it imported (an environment shared by many
    # versions of the code must not hold its own: test_remote)
    (record / f"{node.request['node']}-{node.request['attempt']}-{os.getpid()}").write_text(json.dumps(
        {"start": time.time(), "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"), "order": os.environ.get("CUDA_DEVICE_ORDER"),
         "sdk": __import__("perception_node").__file__,
         # the key-like names its environment had (never values): a node that declares none gets none (test_remote_run)
         "keys": sorted(k for k in os.environ if k.endswith(("_KEY", "_TOKEN")))}))
    total = c["add"]
    for name in sorted(node.request["inputs"]):
        p = node.input(name)
        total += json.loads(p.read_text())["value"] if p.suffix == ".json" else 0
    if c.get("ask"):   # test.work alone has it (the other manifests share this file)
        reply = node.kept({"ask": c["ask"]}, ["value"])
        (record / f"{node.request['node']}-{node.request['attempt']}.asked").write_text(json.dumps(reply is None))
        if reply is None:
            reply = {"value": 100}
            node.keep({"ask": c["ask"]}, reply)
        total += reply["value"]
    if c.get("fail_unless") and not Path(c["fail_unless"]).exists():
        raise NodeError("input", "failing until told otherwise")
    time.sleep(c["sleep"])
    failing = node.request["attempt"] <= c["fail_until"]
    if failing and c["fail"] == "crash":
        os._exit(3)                                  # dies without a response, as an OOM kill would
    if failing and c["fail"] == "oom":
        class OutOfMemoryError(RuntimeError):
            pass
        raise OutOfMemoryError("CUDA out of memory. Tried to allocate 7.91 GiB.")
    if failing and c["fail"] in ("transient", "input", "internal"):
        if c["fail"] == "internal":
            raise ZeroDivisionError("a bug")
        raise NodeError(c["fail"], f"failing on purpose ({c['fail']})")
    if failing and c["fail"] == "schema":
        node.path("out", "out.json").write_text("{not json")   # violates json.v1: the coordinator must not publish it
    else:
        node.write_json("out", "out.json", {"value": total})
    node.model("test-model", licence_mode="commercial-ok")
    (record / f"{node.request['node']}-{node.request['attempt']}-{os.getpid()}.end").write_text(json.dumps({"end": time.time()}))
