"""The coordinator: one per run, state in SQLite, so a run survives the coordinator.

Task states: pending (waiting on inputs or a retry delay) -> ready (inputs committed) -> running (submitted, leased
to this coordinator) -> succeeded | cached | failed | canceled. (`leased` is the brief state between choosing a
backend and the submit returning.)

Guarantees (spec, "Scheduler and execution policy"):
- A node is scheduled only when every input is committed.
- At-least-once execution, effectively-once publication: outputs are validated, then published under their content
  hash, then the task row is updated, in that order. A crash between the steps leaves either nothing or an
  unreferenced object, never a half-written artifact.
- A restarted coordinator (resume) looks at every task the previous one left running: if its process is still
  alive it is adopted and waited for; if it finished, its response is collected; otherwise it is retried.
- Transient errors (and a process that died without a response) are retried with backoff, up to policy.retries.
  input / schema / privacy / licence / internal errors are terminal.
- Independent nodes run in parallel within CPU, memory and GPU budgets: on each GPU, one `gpu: exclusive` node at a
  time, or `gpu: shared` ones within its memory (card_for). A machine with several cards runs one on each, and the
  node sees only its own card (CUDA_VISIBLE_DEVICES). The card is also leased where the node runs (GPU_LEASES), which
  every coordinator there honours: this count covers only this run's nodes.
- A hard cost cap: a billable node is not submitted if its estimate would exceed what the run has left.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import os
import re
import stat
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePath

from . import artifacts
from .backends.base import Backend, Gpu, LeaseRefused, SubmitRefused, download_for, node_env
from .ir import CompiledNode, Graph, Policy, compile_graph
from .manifests import Manifest, Registry, Runner
from .store import Artifact, Store, dumps

TERMINAL = {"succeeded", "cached", "failed", "canceled"}
DONE = {"succeeded", "cached"}
LICENCE_ORDER = ["commercial-ok", "api-terms", "needs-review", "academic-only"]


def output_path(out_dir: Path, rel) -> tuple[Path | None, str]:
    """Where output `rel` is, checked without trusting anything the node could have changed: `rel` must be a plain
    relative path (checked before touching the disk), and no step from `out_dir` itself down to it may be a symlink.
    Nothing is resolved: a node (or a container) can replace any of these entries with a link to a host path."""
    parts = PurePath(rel).parts if isinstance(rel, str) and rel else ()
    if not parts or PurePath(rel).is_absolute() or PurePath(rel).drive or any(p in (".", "..") for p in rel.replace("\\", "/").split("/")):
        return None, f"{rel!r} is not a plain relative path"
    steps = [out_dir]
    for part in parts:
        steps.append(steps[-1] / part)
    for i, current in enumerate(steps):
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            return None, f"{rel} is missing"
        if stat.S_ISLNK(mode):
            return None, f"{current.name} is a symlink"
        if i < len(steps) - 1 and not stat.S_ISDIR(mode):
            return None, f"{current.name} is not a directory"
    return steps[-1], ""


def manifest_cost(m: Manifest, config: dict, inputs: dict[str, Artifact]) -> float:
    """A billable node's upper estimate: its manifest's price per unit (for this config) times the units in its input."""
    if m.cost is None:
        return 0.0
    if m.cost.per == "run":
        return m.cost.unit_usd(config)
    doc = json.loads(inputs[m.cost.input].path.read_text())
    units = {"shot": lambda: len(doc["shots"]), "utterance": lambda: len(doc["utterances"]),
             "minute": lambda: doc["duration"] / 60}[m.cost.per]()
    return round(m.cost.unit_usd(config) * units, 4)


def card_for(gpu: str, need_gb: float, cards: list[Gpu], taken: list[tuple[str, int | None, float]]) -> tuple[bool, Gpu | None]:
    """Whether a node that uses the GPU as `gpu` (none, shared, exclusive) fits on one of a machine's `cards` beside the
    nodes already there (`taken`: each one's use, the card it holds and the memory it was given), and on which.

    An exclusive node takes a card no other GPU node is on, at least as large as its runner's minimum (need_gb); the
    largest such card, which is the fastest one on the lab servers. A shared node goes on a card with no exclusive node,
    within the card's memory once the shared nodes already there have theirs (their runners' minimums), and beside other
    shared nodes before taking a free card (the smallest that fits), which leaves free cards for exclusive nodes. A node
    on an unknown card (None: started before the cards were known) counts as on every card. On the machine's GPU taken as
    one (Capabilities.devices: a Mac, a host probed before its cards were recorded) memory is not divided: one exclusive
    node, or any number of shared ones, as before."""
    if gpu == "none":
        return True, None
    fits = []
    for card in cards:
        there = [(use, gb) for use, index, gb in taken
                 if use != "none" and (index is None or card.index is None or index == card.index)]
        if gpu == "exclusive":
            ok = not there and (card.index is None or card.memory_gb >= need_gb)
        else:
            ok = (all(use != "exclusive" for use, _ in there)
                  and (card.index is None or sum(gb for _, gb in there) + need_gb <= card.memory_gb))
        if ok:
            fits.append((card, bool(there)))
    if not fits:
        return False, None
    if gpu == "exclusive":
        return True, max(fits, key=lambda f: (f[0].memory_gb, -(f[0].index or 0)))[0]
    return True, min(fits, key=lambda f: (not f[1], f[0].memory_gb, f[0].index or 0))[0]


def gpu_budget_gb(gpu: str, need_gb: float, card: Gpu | None) -> float | None:
    """The GPU memory a node may plan to fill on the card card_for gave it: all of an exclusive node's card, a shared
    node's booked memory (its runner's minimum, which is what the nodes beside it leave it). None for no GPU, and for
    the machine's GPU taken as one (a Mac, cards not recorded), where the node reads what is free itself."""
    if gpu == "none" or card is None or card.index is None:
        return None
    return card.memory_gb if gpu == "exclusive" else (need_gb or None)


def over_booking(gpu: str, booked_gb: float, usage: dict) -> str | None:
    """What to say of a node that shared a card and took more of it than it was booked (its runner's minimum_vram_gb,
    which is what the nodes beside it were placed around), from the usage it reported (perception_node's _peak_gpu):
    the figure its manifest needs. None when it kept to its booking, had the card alone, or reported nothing."""
    held = max((usage.get(k) or 0.0) for k in ("gpu_held_gb", "peak_gpu_gb"))
    if gpu != "shared" or not booked_gb or held <= booked_gb:
        return None
    return (f"held {held:g} GB of GPU memory, more than the {booked_gb:g} GB it was booked: "
            "its manifest's minimum_vram_gb is too low for this input")


class LeaseHeld(RuntimeError):
    pass


# what new_run_id makes; a run id another machine sends (remote_coordinator) must be one, since it names folders there
RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def new_run_id() -> str:
    """A run's id: when it was made, and six random hex digits (RUN_ID matches every one)."""
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


@dataclass
class Placement:
    backend: Backend
    runner: Runner

    @property
    def label(self) -> str:
        """Where it runs, as a graph's `place` and a task's runner name it: `native:mps`, `native:cpu`..."""
        return f"{self.backend.kind}:{self.runner.accelerator}"


class Coordinator:
    def __init__(self, store: Store, registry: Registry, backends: list[Backend], secrets: dict[str, str] | None = None,
                 lease_s: float = 30.0, tick_s: float = 0.2, backoff_s: float = 2.0):
        self.store, self.registry = store, registry
        self.backends = {b.kind: b for b in backends}
        self.secrets = secrets or {}
        self.lease_s, self.tick_s, self.backoff_s = lease_s, tick_s, backoff_s
        self.owner = uuid.uuid4().hex

    # --- runs -----------------------------------------------------------------------------------------------

    def create_run(self, graph: Graph, graph_doc: dict, allow_uploads: bool = False, run_id: str | None = None,
                   given: dict | None = None) -> str:
        """A run of `graph`. `allow_uploads`: its nodes may send data off the machine (within the graph's
        policy.allow_upload); without it a node that would is failed before it starts, whenever it comes to run.
        `run_id`: one chosen elsewhere (new_run_id), for a run another machine started here (remote_coordinator).
        `given`: steps the run is given as done (a run carried on here, remote_coordinator.seeded): node ->
        {outputs, usage, runner}. They are done from the moment the run exists, in the one transaction: a run whose
        start stopped short and is resumed never has one of them to run."""
        run_id = run_id or new_run_id()
        inputs = {name: self._graph_input(graph, name).to_json() for name in graph.spec.inputs}
        with self.store.tx() as db:
            db.execute("INSERT INTO runs (id, pipeline, graph, graph_path, inputs, status, created_at, max_cost_usd, allow_uploads) VALUES (?,?,?,?,?,?,?,?,?)",
                       (run_id, graph.spec.pipeline, dumps(graph_doc), str(graph.source) if graph.source else None,
                        dumps(inputs), "running", time.time(), graph.spec.policy.max_cost_usd, int(allow_uploads)))
            for node_id in graph.nodes:
                db.execute("INSERT INTO tasks (run_id, node_id, state) VALUES (?,?,?)", (run_id, node_id, "pending"))
            for node_id, seed in (given or {}).items():
                db.execute("UPDATE tasks SET state='succeeded', outputs=?, usage=?, runner=?, finished_at=? WHERE run_id=? AND node_id=?",
                           (dumps(seed["outputs"]), dumps(seed["usage"]), seed["runner"], time.time(), run_id, node_id))
        self.store.event(run_id, None, "run.created", f"{len(graph.nodes)} nodes")
        for node_id in given or {}:
            self.store.event(run_id, node_id, "task.given", "done in the run this one carries on")
        return run_id

    def allow_uploads(self, run_id: str):
        """Let the run's nodes send data off the machine from now on (resume or rerun --allow-uploads)."""
        with self.store.tx() as db:
            db.execute("UPDATE runs SET allow_uploads=1 WHERE id=?", (run_id,))

    def graph_of(self, run_id: str) -> Graph:
        row = self.store.db.execute("SELECT graph, graph_path FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id}")
        graph = compile_graph(json.loads(row["graph"]), self.registry)
        graph.source = Path(row["graph_path"]) if row["graph_path"] else None
        return graph

    def not_held(self, db, run_id: str) -> None:
        """LeaseHeld while a coordinator other than this one still holds a task of the run, or its loop is still
        going: one that has not yet seen the run was canceled would go on beside whatever carries the run on."""
        held = db.execute("SELECT node_id, lease_expires FROM tasks WHERE run_id=? AND lease_owner IS NOT NULL AND lease_owner!=? "
                          "AND lease_expires > ? ORDER BY lease_expires DESC", (run_id, self.owner, time.time())).fetchall()
        if held:
            raise LeaseHeld(f"run {run_id} is still held by the process that was running it (its lease on "
                            f"{held[0]['node_id']} runs {held[0]['lease_expires'] - time.time():.0f} s more): try again then")
        # nor while its loop is still going with nothing of the run held at the moment (steps waiting to be tried
        # again, or for GPU memory): a cancel does not wait for the loop to see it (review of #67)
        loop = db.execute("SELECT coordinator, coordinator_expires FROM runs WHERE id=?", (run_id,)).fetchone()
        if loop["coordinator"] not in (None, self.owner) and (loop["coordinator_expires"] or 0) > time.time():
            raise LeaseHeld(f"run {run_id} is still held by the process that was running it (for "
                            f"{loop['coordinator_expires'] - time.time():.0f} s more, unless it ends sooner): try again then")

    def carry_on(self, run_id: str) -> list[str]:
        """A run that failed or was canceled, set to go on from where it stopped: every step that did not finish is
        pending again (one that failed, one canceled, one that never started), and every step that finished keeps its
        result, wherever it ran (a run imported from a host or a pod is carried on here from the host's results). The
        run keeps its cap and what it has spent. Returns the steps set to run; ValueError for a run that has not
        stopped short."""
        if self.store.db.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone() is None:
            raise KeyError(f"no run {run_id}")
        self.graph_of(run_id)   # its graph still compiles here (a GraphError says why not)
        # decided and done in one transaction (review of #67): of two asked at once, one finds the run running and is
        # refused; and never while a coordinator still holds a task of the run (one that has not yet seen the run was
        # canceled would go on beside the one this starts: LeaseHeld, as a resume is refused)
        with self.store.tx() as db:
            self.not_held(db, run_id)
            by = db.execute("SELECT continued_by FROM runs WHERE id=?", (run_id,)).fetchone()["continued_by"]
            if by:   # carried on elsewhere already (`remote continue`): its steps left, and its cap, are that run's
                from . import remote_run
                if remote_run.stands(self.store, by):
                    raise ValueError(remote_run.carried_on_already(run_id, by))
                remote_run.release_lost(self.store, db, run_id, by)   # that run was lost: what it was given counts as spent
            # (continued_here: from here the run is this store's own, whatever a host it came from says of it:
            # remote_run.import_run leaves it as it is)
            if db.execute("UPDATE runs SET status='running', finished_at=NULL, continued_here=1 WHERE id=? AND status IN ('failed','canceled')",
                          (run_id,)).rowcount == 0:
                status = db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()["status"]
                raise ValueError(f"run {run_id} {'is still running' if status == 'running' else 'finished'}: nothing to continue")
            left = [t["node_id"] for t in db.execute(
                "SELECT node_id FROM tasks WHERE run_id=? AND state NOT IN ('succeeded','cached') ORDER BY node_id", (run_id,))]
            db.execute("""UPDATE tasks SET state='pending', first_attempt=attempt+1, cache_key=NULL, runner=NULL, lease_owner=NULL,
                          lease_expires=NULL, handle=NULL, not_before=NULL, started_at=NULL, finished_at=NULL,
                          error_code=NULL, error=NULL, cost_usd=0, usage=NULL, outputs=NULL, skip_cache=0
                          WHERE run_id=? AND state NOT IN ('succeeded','cached')""", (run_id,))
            self.store.event(run_id, None, "run.continued", ", ".join(left))
        return left

    def rerun(self, run_id: str, from_node: str, use_cache: bool = True):
        """Reset `from_node` and everything downstream of it. Without the cache (`use_cache=False`) only `from_node`
        is forced to run: downstream nodes run again only if its new outputs differ, and otherwise come from the
        cache (spec: rerun only nodes whose declared inputs change)."""
        graph = self.graph_of(run_id)
        if from_node not in graph.nodes:
            raise KeyError(f"run {run_id} has no node {from_node}")
        reset = {from_node} | graph.descendants(from_node)
        # carried on elsewhere (`remote continue`): its steps left, and what it had left of its cap, are that run's.
        # Run again here they would spend it twice (review of #68; as `continue` is refused)
        by = self.store.db.execute("SELECT continued_by FROM runs WHERE id=?", (run_id,)).fetchone()
        if by and by["continued_by"]:
            from . import remote_run
            if remote_run.stands(self.store, by["continued_by"]):
                raise ValueError(remote_run.carried_on_already(run_id, by["continued_by"]))
            with self.store.tx() as db:
                remote_run.release_lost(self.store, db, run_id, by["continued_by"])
        if not use_cache:
            # run whatever the cache holds: and whatever replies its earlier attempts (here, or on a host the run came
            # back from) kept, which would answer its calls as the cache would its whole (review of #66)
            # (never through a link: a folder of the store's own, or it is left)
            for kept in (self.store.root / "kept", *(self.store.root / "kept-from").glob("*")):
                folders = (kept, kept / run_id, kept / run_id / from_node)
                if all(f.is_dir() and not f.is_symlink() for f in folders):
                    shutil.rmtree(folders[-1], ignore_errors=True)
        with self.store.tx() as db:
            for node_id in reset:
                db.execute("""UPDATE tasks SET state='pending', first_attempt=attempt+1, cache_key=NULL, runner=NULL, lease_owner=NULL,
                              lease_expires=NULL, handle=NULL, not_before=NULL, started_at=NULL, finished_at=NULL,
                              error_code=NULL, error=NULL, cost_usd=0, usage=NULL, outputs=NULL, skip_cache=?
                              WHERE run_id=? AND node_id=?""", (0 if use_cache or node_id != from_node else 1, run_id, node_id))
            db.execute("UPDATE runs SET status='running', finished_at=NULL WHERE id=?", (run_id,))
        self.store.event(run_id, None, "run.rerun", f"from {from_node}: {', '.join(sorted(reset))}")

    def cancel(self, run_id: str):
        """Record the cancel first, then kill: once a task is canceled, a coordinator that sees its process die reports
        nothing (_attempt_failed ignores tasks no longer running), so the kill is charged once, here."""
        with self.store.tx() as db:
            running = []
            for t in self._tasks(run_id).values():
                if t["state"] == "leased" and t["runner"]:   # perhaps started before its coordinator recorded it running
                    handle = self.backends[t["runner"].split(":")[0]].recorded_handle(
                        self.store.root / "work" / run_id / t["node_id"] / str(t["attempt"]))
                    if handle:
                        t = {**t, "handle": json.dumps(handle)}
                if t["state"] in ("running", "leased") and t["handle"]:
                    running.append(t)
            # a killed attempt may have spent up to its reservation: it is charged that, as a crash is, and the
            # reservation is used up (cost_usd 0), so nothing else charges it again
            db.execute("UPDATE runs SET spent_usd = spent_usd + ? WHERE id=?", (sum(t["cost_usd"] or 0.0 for t in running), run_id))
            for t in running:
                db.execute("UPDATE tasks SET cost_usd=0 WHERE run_id=? AND node_id=?", (run_id, t["node_id"]))
            db.execute("UPDATE tasks SET state='canceled', finished_at=? WHERE run_id=? AND state NOT IN ('succeeded','cached','failed')",
                       (time.time(), run_id))
            db.execute("UPDATE runs SET status='canceled', finished_at=? WHERE id=?", (time.time(), run_id))
        for t in running:
            self.backends[t["runner"].split(":")[0]].cancel(json.loads(t["handle"]))
        self.store.event(run_id, None, "run.canceled")

    # --- the loop -------------------------------------------------------------------------------------------

    async def run(self, run_id: str) -> str:
        """Run RUN to its end. While this loop goes the run says it is this coordinator's (runs.coordinator, renewed
        with its tasks' leases), and no longer once it has ended, however it ended."""
        graph = self.graph_of(run_id)
        self._recover(run_id, graph)
        try:
            return await self._loop(run_id, graph)
        finally:
            self.store.db.execute("UPDATE runs SET coordinator=NULL, coordinator_expires=NULL WHERE id=? AND coordinator=?",
                                  (run_id, self.owner))

    async def _loop(self, run_id: str, graph: Graph) -> str:
        last_heartbeat = 0.0
        while True:
            if self._canceled(run_id):
                return self._stop_canceled(run_id)
            tasks = self._tasks(run_id)
            for t in tasks.values():
                if t["state"] == "running" and t["lease_owner"] == self.owner:
                    self._check_running(run_id, graph, t)
            tasks = self._tasks(run_id)
            self._promote(run_id, graph, tasks)
            tasks = self._tasks(run_id)
            for node_id in graph.nodes:          # topological order: upstream nodes are placed first
                if tasks[node_id]["state"] == "ready":
                    self._start(run_id, graph, graph.nodes[node_id], tasks)
                    tasks = self._tasks(run_id)
            if time.time() - last_heartbeat > self.lease_s / 3:
                self.store.db.execute("UPDATE tasks SET lease_expires=? WHERE run_id=? AND lease_owner=? AND state='running'",
                                      (time.time() + self.lease_s, run_id, self.owner))
                self.store.db.execute("UPDATE runs SET coordinator=?, coordinator_expires=? WHERE id=?",
                                      (self.owner, time.time() + self.lease_s, run_id))
                last_heartbeat = time.time()
            if all(t["state"] in TERMINAL for t in tasks.values()):
                if self._canceled(run_id):   # canceled since the top of this pass
                    return self._stop_canceled(run_id)
                status = "succeeded" if all(t["state"] in DONE for t in tasks.values()) else "failed"
                # only a run still running: one canceled since that look (by another process) stays canceled, as the
                # cancel said
                if not self.store.db.execute("UPDATE runs SET status=?, finished_at=? WHERE id=? AND status='running'",
                                             (status, time.time(), run_id)).rowcount:
                    return self._stop_canceled(run_id)
                self.store.event(run_id, None, f"run.{status}")
                return status
            await asyncio.sleep(self.tick_s)   # the loop's own pace: node processes run independently of it

    def _canceled(self, run_id: str) -> bool:
        return self.store.db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()["status"] == "canceled"

    def _stop_canceled(self, run_id: str) -> str:
        """The run was canceled, perhaps by another process (cancel() recorded it and said so). This coordinator works from
        snapshots, so it may have retried or started a node since: stop what it has running, and leave every unfinished
        task canceled."""
        killed = 0.0
        for t in self._tasks(run_id).values():
            if t["state"] in ("running", "leased") and t["lease_owner"] == self.owner and t["handle"]:
                self.backends[t["runner"].split(":")[0]].cancel(json.loads(t["handle"]))
                killed += t["cost_usd"] or 0.0   # charged as cancel() charges what it kills
        with self.store.tx():
            self.store.db.execute("UPDATE runs SET spent_usd = spent_usd + ? WHERE id=?", (killed, run_id))
            self.store.db.execute("UPDATE tasks SET state='canceled', finished_at=COALESCE(finished_at, ?) WHERE run_id=? AND state NOT IN ('succeeded','cached','failed','canceled')",
                                  (time.time(), run_id))
            # it holds nothing of the run from here: the run may be carried on at once (carry_on refuses while it does)
            self.store.db.execute("UPDATE tasks SET lease_owner=NULL, lease_expires=NULL WHERE run_id=? AND lease_owner=?",
                                  (run_id, self.owner))
        return "canceled"

    def _tasks(self, run_id: str) -> dict[str, dict]:
        return {r["node_id"]: dict(r) for r in self.store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}

    def _recover(self, run_id: str, graph: Graph):
        """Take over a run another coordinator left (it crashed, or was stopped). Only expired leases are taken: a
        coordinator that is still alive renews its leases every lease_s / 3."""
        tasks = self._tasks(run_id)
        live = [t for t in tasks.values() if t["state"] in ("leased", "running") and t["lease_owner"] not in (None, self.owner)
                and (t["lease_expires"] or 0) > time.time()]
        if live:
            wait = max(t["lease_expires"] for t in live) - time.time()
            raise LeaseHeld(f"run {run_id} is held by another coordinator (its lease on {live[0]['node_id']} runs "
                            f"{wait:.0f} s more); if that process is gone, resume after the lease expires")
        self.store.db.execute("UPDATE runs SET status='running', finished_at=NULL WHERE id=? AND status!='canceled'", (run_id,))
        for t in tasks.values():
            if t["state"] == "leased":
                # chosen; perhaps started (its process recorded a handle) before the coordinator could record it running
                handle = self.backends[t["runner"].split(":")[0]].recorded_handle(
                    self.store.root / "work" / run_id / t["node_id"] / str(t["attempt"])) if t["runner"] else None
                if handle is None:   # never submitted
                    self._set(run_id, t["node_id"], state="pending", lease_owner=None, lease_expires=None)
                    continue
                self._set(run_id, t["node_id"], state="running", handle=dumps(handle), started_at=time.time())
                t = self._tasks(run_id)[t["node_id"]]
            if t["state"] == "running" and t["lease_owner"] != self.owner:
                backend = self.backends[t["runner"].split(":")[0]]
                handle = json.loads(t["handle"])
                still = backend.poll(handle)
                self._set(run_id, t["node_id"], lease_owner=self.owner, lease_expires=time.time() + self.lease_s)
                self.store.event(run_id, t["node_id"], "task.adopted", f"attempt {t['attempt']} {'still running' if still == 'running' else 'finished while no coordinator watched'}")

    def _promote(self, run_id: str, graph: Graph, tasks: dict[str, dict]):
        now = time.time()
        for node_id, node in graph.nodes.items():
            t = tasks[node_id]
            if t["state"] != "pending" or (t["not_before"] and t["not_before"] > now):
                continue
            ups = [tasks[u]["state"] for u in node.upstream]
            if any(s in ("failed", "canceled") for s in ups):
                self._set(run_id, node_id, state="canceled", error_code="upstream", error="an upstream node failed", finished_at=now)
                self.store.event(run_id, node_id, "task.canceled", "upstream failed")
            elif all(s in DONE for s in ups):
                self._set(run_id, node_id, state="ready")

    # --- starting a task ------------------------------------------------------------------------------------

    def _inputs(self, run_id: str, graph: Graph, node: CompiledNode, tasks: dict[str, dict]) -> dict[str, Artifact]:
        run_inputs = json.loads(self.store.db.execute("SELECT inputs FROM runs WHERE id=?", (run_id,)).fetchone()["inputs"])
        out = {}
        for name, ref in node.inputs.items():
            if ref.node is None:
                out[name] = Artifact.from_json(run_inputs[ref.name])
            else:
                out[name] = Artifact.from_json(json.loads(tasks[ref.node]["outputs"])[ref.name])
        return out

    def placements(self, manifest: Manifest, wanted: str = "auto", policy: Policy | None = None) -> tuple[list[Placement], str]:
        """Every place this node can run, best first: this machine's (accelerated runners before CPU ones), then other
        machines' (lab servers, cloud), which a graph's policy must allow: they receive the node's inputs. Why none,
        when none."""
        options, reasons = self._placements(manifest, wanted, policy)
        return options, "" if options else "; ".join(f"{k}: {v}" for k, v in reasons.items()) or \
            f"no runner of kind {wanted if wanted != 'auto' else 'native or self'}"

    def _placements(self, manifest: Manifest, wanted: str, policy: Policy | None) -> tuple[list[Placement], dict[str, str]]:
        """The places, and why each backend that offers none cannot run it (backends without its kind of runner aside)."""
        local = [b for b in self.backends.values() if not b.remote]
        remote = [b for b in self.backends.values() if b.remote]
        chosen = [self.backends[wanted]] if wanted != "auto" and wanted in self.backends else local + remote if wanted == "auto" else []
        options, reasons = [], {}
        for backend in chosen:
            runners, why = backend.runners_for(manifest)
            # Apple silicon's memory is shared by CPU and GPU: a node that runs on the GPU there has no reason to be
            # offered the CPU too (a CUDA machine's CPU fallback stays a choice: its GPU memory is its own)
            if any(r.accelerator == "mps" for r in runners):
                runners = [r for r in runners if r.accelerator != "cpu"]
            if runners and backend.remote and (refusal := self.remote_policy(manifest, backend, policy)):
                runners, why = [], refusal
            options += [Placement(backend, r) for r in runners]
            if not runners and not why.startswith("no "):
                reasons[backend.kind] = why
        return options, reasons

    @staticmethod
    def remote_policy(manifest: Manifest, backend: Backend, policy: Policy | None) -> str:
        """Why the graph's policy keeps this node off another machine, or "". Without a graph (doctor, nodes), only
        what could run there is asked, not what may."""
        if policy is None:
            return ""
        if policy.placement == "local" or policy.privacy == "local-only":
            return "the graph keeps its nodes on this machine (policy.placement / policy.privacy)"
        if not_allowed := [k for k in backend.sends(manifest) if k not in policy.allow_upload]:
            return f"its inputs hold {', '.join(not_allowed)}, which policy.allow_upload does not let leave this machine"
        return ""

    def place(self, manifest: Manifest, wanted: str = "auto", choice: str | None = None,
              policy: Policy | None = None) -> tuple[Placement | None, str]:
        """Where this node runs: the graph's choice (`place`, as `native:cpu` or `ssh-gpu1:cuda`), else the best place
        on this machine. Another machine is only ever chosen, never a default: it receives the node's inputs."""
        options, reasons = self._placements(manifest, wanted, policy)
        why = "" if options else "; ".join(f"{k}: {v}" for k, v in reasons.items()) or f"no runner of kind {wanted}"
        if choice is None:
            here = [p for p in options if not p.backend.remote]
            if here:
                return here[0], ""
            if options:
                return None, f"it cannot run on this machine; it can run on {', '.join(p.label for p in options)} (choose one with --place)"
            return None, why
        chosen = next((p for p in options if p.label == choice), None)
        if chosen is None:
            listed = f" ({', '.join(p.label for p in options)})" if options else ""
            reason = reasons.get(choice.split(":")[0]) or (why if not options else "")
            return None, f"{choice} is not one of the places it can run{listed}" + (f": {reason}" if reason else "")
        return chosen, ""

    def uploads(self, manifest: Manifest, placement: Placement) -> tuple[list[str], str | None]:
        """The kinds of data that leave this machine when the node runs at `placement`, and where they go (None: nothing
        leaves): to the API it calls (its manifest's privacy), or with its inputs to the other machine it runs on. Running
        on another machine always sends something there, even inputs that hold none of the kinds."""
        if manifest.privacy.external_upload:
            return list(manifest.privacy.external_upload), manifest.service or "an API"
        if placement.backend.remote:
            return placement.backend.sends(manifest), placement.backend.title
        return [], None

    def cache_key(self, node: CompiledNode, placement: Placement, inputs: dict[str, Artifact]) -> str:
        m = node.manifest
        key = {
            "node": m.ref,
            "runner": placement.backend.identity(m, placement.runner),
            "config": node.config,
            "inputs": {name: [a.type, a.hash] for name, a in sorted(inputs.items())},
            "outputs": m.outputs,
            "partition": None,
        }
        return hashlib.sha256(artifacts.canonical(key).encode()).hexdigest()

    def _start(self, run_id: str, graph: Graph, node: CompiledNode, tasks: dict[str, dict]):
        t, m = tasks[node.id], node.manifest
        placement, why = self.place(m, node.spec.backend, node.spec.place, graph.spec.policy)
        if placement is None:
            self._fail(run_id, node.id, "input", f"no backend can run {m.ref}: {why}")
            return
        inputs = self._inputs(run_id, graph, node, tasks)
        key = self.cache_key(node, placement, inputs)

        if not t["skip_cache"]:
            hit = self.store.db.execute("SELECT outputs, usage FROM cache WHERE key=?", (key,)).fetchone()
            if hit:
                outs = {k: Artifact.from_json(v) for k, v in json.loads(hit["outputs"]).items()}
                if all(self.store.has(a) for a in outs.values()):
                    self._set(run_id, node.id, state="cached", cache_key=key, outputs=dumps({k: a.to_json() for k, a in outs.items()}),
                              usage=hit["usage"], finished_at=time.time())
                    self.store.event(run_id, node.id, "task.cached", key[:12])
                    return

        # consent to send data off is the run's (--allow-uploads), checked when the node is about to run: a resume or a
        # rerun, or a cache that is gone, cannot make a node upload in a run that was not allowed to
        sent, to = self.uploads(m, placement)
        if to and not self.store.db.execute("SELECT allow_uploads FROM runs WHERE id=?", (run_id,)).fetchone()[0]:
            self._fail(run_id, node.id, "policy", f"{m.ref} sends {', '.join(sent) or 'its inputs'} off this machine (to {to}), "
                                                  "and this run may not (--allow-uploads)")
            return
        fits, card = self._fits(run_id, graph, m, placement, tasks)
        if not fits:
            return   # stays ready; started when running nodes free their share
        if placement.runner.accelerator != "cuda":
            # a GPU node on the CPU: counted on every card in this run as before (no card recorded), but given none,
            # so it leases none and holds no card against other runs' nodes on the machine
            card = None
        estimate = placement.backend.estimate(m, placement.runner, inputs)
        estimate.cost_usd += manifest_cost(m, node.config, inputs)
        run = self.store.db.execute("SELECT max_cost_usd, spent_usd FROM runs WHERE id=?", (run_id,)).fetchone()
        reserved = sum(x["cost_usd"] or 0.0 for x in tasks.values() if x["state"] in ("leased", "running"))
        if estimate.cost_usd > 0 and run["spent_usd"] + reserved + estimate.cost_usd > run["max_cost_usd"]:
            self._fail(run_id, node.id, "budget", f"estimated ${estimate.cost_usd:.2f} would exceed the run's cap of ${run['max_cost_usd']:.2f}")
            return

        if self._canceled(run_id):   # the last moment before anything starts or is reserved
            return
        attempt = t["attempt"] + 1
        attempt_dir = self.store.root / "work" / run_id / node.id / str(attempt)
        attempt_dir.mkdir(parents=True, exist_ok=False)
        # reserved from the moment it is chosen: a coordinator that dies before recording it running leaves the
        # reservation with the task that the next one adopts
        # and the card it takes on its machine, held until it ends (what card_for counts)
        self._set(run_id, node.id, state="leased", attempt=attempt, cache_key=key, lease_owner=self.owner,
                  lease_expires=time.time() + self.lease_s, runner=placement.label,
                  cost_usd=estimate.cost_usd, gpu=card.index if card else None,
                  gpu_vram_gb=placement.runner.minimum_vram_gb if m.resources.gpu != "none" else 0)
        request = {
            "protocol": 1, "run": run_id, "node": node.id, "uses": m.ref, "attempt": attempt, "partition": None,
            "accelerator": placement.runner.accelerator,
            # the GPU memory it may plan to fill (GB; perception_node's gpu_budget): the whole card for a node that has
            # it alone, what was booked for one that shares it (card_for); none where the card is not known
            "gpu_budget_gb": gpu_budget_gb(m.resources.gpu, placement.runner.minimum_vram_gb, card),
            "inputs": placement.backend.stage_inputs(attempt_dir, inputs), "config": node.config,
            "out_dir": str(placement.backend.output_dir(attempt_dir)), "secrets": m.secrets,
            # the replies its attempts paid for, kept between them (a step of many paid calls: perception_node.keep)
            "keep_dir": (lambda d: str(d) if d else None)(placement.backend.keep_dir(self.store.root, run_id, node.id)),
            "kept_from": placement.backend.kept_from(self.store.root, run_id, node.id),
            "producer": {"stage": m.stage or m.id, "stage_version": m.version, "models": [x.model_dump(exclude={"size_gb", "gated", "envs"}) for x in m.models_for(placement.runner)]},
        }
        (attempt_dir / "request.json").write_text(json.dumps(request, indent=1))
        try:
            # the token a gated model is downloaded with goes to its prepare only (download_for), never to the node
            handle = placement.backend.submit(m, placement.runner, attempt_dir, node_env(m, self.secrets),
                                              gpu=card.index if card else None, prepare_secrets=download_for(m, self.secrets))
        except SubmitRefused as e:   # the same every time (a gated step on a host with no token to download with)
            self._attempt_failed(run_id, graph, node.id, attempt, e.code, f"submit refused: {e}")
            return
        except LeaseRefused as e:   # the machine's GPU lease folder is not the user's own: the same every time
            self._attempt_failed(run_id, graph, node.id, attempt, "internal", f"submit failed: {e}")
            return
        except Exception as e:   # could not even start (a missing tool): transient, the retry policy decides
            self._attempt_failed(run_id, graph, node.id, attempt, "transient", f"submit failed: {e}")
            return
        with self.store.tx():   # recorded running only if nothing (a cancel) changed the task while it was submitted
            now = self._tasks(run_id)[node.id]
            if now["state"] != "leased" or self._canceled(run_id):
                placement.backend.cancel(handle)   # canceled meanwhile: stop it now; it may have begun spending
                # charged what is left of its reservation (cancel() charges it, and uses it up, when it saw the process)
                self.store.db.execute("UPDATE runs SET spent_usd = spent_usd + ? WHERE id=?", (now["cost_usd"] or 0.0, run_id))
                self._set(run_id, node.id, handle=dumps(handle), cost_usd=0)
                return
            self._set(run_id, node.id, state="running", handle=dumps(handle), started_at=time.time(), cost_usd=estimate.cost_usd)
        on = f", GPU {card.index} ({card.name})" if card and card.index is not None else ""
        self.store.event(run_id, node.id, "task.started", f"attempt {attempt} on {placement.backend.kind} ({placement.runner.accelerator}{on})")

    def _fits(self, run_id: str, graph: Graph, m: Manifest, placement: Placement, tasks: dict[str, dict]) -> tuple[bool, Gpu | None]:
        """Within the CPU, memory and GPUs of the machine it would run on, beside the nodes already running there; and
        the card it takes there (card_for), if it uses the GPU."""
        machine = placement.backend.machine
        if machine is None:
            return True, None   # a machine of its own
        caps = placement.backend.probe_capabilities()
        here = [(graph.nodes[i].manifest.resources, x) for i, x in tasks.items() if x["state"] in ("running", "leased")
                and x["runner"] and self.backends[x["runner"].split(":")[0]].machine == machine]
        r = m.resources
        cards = caps.devices()
        fits, card = card_for(r.gpu, placement.runner.minimum_vram_gb, cards,
                              [(x.gpu, t["gpu"], t["gpu_vram_gb"] or 0.0) for x, t in here])
        if not here:   # a node bigger than the machine still runs, alone (on its largest card, if none is large enough)
            return True, card if fits else (max(cards, key=lambda c: c.memory_gb) if r.gpu != "none" else None)
        if not fits:
            return False, None
        cpu = sum(x.cpu_cores for x, _ in here) + r.cpu_cores
        mem = sum(x.memory_gb for x, _ in here) + r.memory_gb
        return cpu <= caps.cpu_cores and mem <= caps.memory_gb * 0.8, card

    # --- finishing a task -----------------------------------------------------------------------------------

    def _check_running(self, run_id: str, graph: Graph, t: dict):
        backend = self.backends[t["runner"].split(":")[0]]
        handle = json.loads(t["handle"])
        if backend.poll(handle) == "running":
            return
        attempt_dir = self.store.root / "work" / run_id / t["node_id"] / str(t["attempt"])
        response = backend.collect(attempt_dir)
        backend.cleanup(attempt_dir)
        node = graph.nodes[t["node_id"]]
        if response is None:
            # it reported nothing, so it may have spent up to what was reserved for it: charge that
            self._attempt_failed(run_id, graph, node.id, t["attempt"], "transient",
                                 f"the node exited without a response (crashed or killed); see {attempt_dir / 'log.txt'}",
                                 usd=t["cost_usd"] or 0.0)
            return
        spent = float(response.get("usage", {}).get("usd", 0.0))   # what a failed attempt spent is still spent
        if not response["ok"]:
            err = response["error"]
            self._attempt_failed(run_id, graph, node.id, t["attempt"], err["code"], err["message"], usd=spent)
            return
        problems, outs = self._publish(node, backend.output_dir(attempt_dir), response)
        if problems:
            self._attempt_failed(run_id, graph, node.id, t["attempt"], problems[0][0], "; ".join(p for _, p in problems), usd=spent)
            return
        # where it was made, with the result: its identity names no machine (Backend.identity), so a cache hit
        # elsewhere (the same lab server under another name, a pod) still says where it came from
        ran_on = {"place": t["runner"], "title": backend.title, "platform": backend.probe_capabilities().platform}
        # replies it used that another machine paid for (a run that failed there, carried on here): that machine's word,
        # so the result says so and is no cache entry of this machine's, which a later run would take as made here
        replies_from = [h for h in response.get("usage", {}).get("replies_from") or [] if isinstance(h, str)]
        if replies_from:
            ran_on["replies_from"] = replies_from
        usage = {**response.get("usage", {}), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()), "ran_on": ran_on}
        cost = float(usage.get("usd", 0.0))
        out_json = dumps({k: a.to_json() for k, a in outs.items()})
        with self.store.tx() as db:
            now = self._tasks(run_id)[node.id]
            if now["state"] != "running" or now["attempt"] != t["attempt"]:
                return   # canceled (and charged its reservation) while it finished: it stays canceled
            if not replies_from:
                db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)", (t["cache_key"], node.manifest.ref, out_json, dumps(usage), time.time()))
            db.execute("""UPDATE tasks SET state='succeeded', outputs=?, usage=?, cost_usd=?, finished_at=?, lease_owner=NULL,
                          lease_expires=NULL, error_code=NULL, error=NULL WHERE run_id=? AND node_id=?""",
                       (out_json, dumps(usage), cost, time.time(), run_id, node.id))
            db.execute("UPDATE runs SET spent_usd = spent_usd + ? WHERE id=?", (cost, run_id))
        over = over_booking(node.manifest.resources.gpu, t["gpu_vram_gb"] or 0.0, usage)
        if over:
            self.store.event(run_id, node.id, "task.memory", over)
        self.store.event(run_id, node.id, "task.succeeded", f"{usage.get('seconds', '?')} s")

    def _publish(self, node: CompiledNode, out_dir: Path, response: dict) -> tuple[list[tuple[str, str]], dict[str, Artifact]]:
        """Validate every declared output, check the models it reports, then publish. Nothing is published unless all
        of it is valid."""
        m, problems, ready = node.manifest, [], {}
        declared = {x.id: x.licence_mode for x in m.models}
        for used in response.get("models", []):
            if used["id"] not in declared:
                problems.append(("licence", f"the node used {used['id']}, which its manifest does not declare"))
            elif LICENCE_ORDER.index(used["licence_mode"]) > LICENCE_ORDER.index(declared[used["id"]]):
                problems.append(("licence", f"{used['id']} reported {used['licence_mode']}, stricter than the manifest's {declared[used['id']]}"))
        for name, type_id in m.outputs.items():
            entry = response["outputs"].get(name)
            if entry is None:
                problems.append(("schema", f"output {name} was not written"))
                continue
            path, why = output_path(out_dir, entry.get("path"))
            if path is None:
                problems.append(("schema", f"output {name}: {why}"))
                continue
            special = artifacts.special_files(path)
            if special:
                problems.append(("schema", f"output {name}: contains a symlink or special file: {', '.join(special[:5])}"))
                continue
            for p in artifacts.get(type_id).validate(path):
                problems.append(("schema", f"output {name} ({type_id}): {p}"))
            ready[name] = (path, type_id)
        if problems:
            return problems, {}
        return [], {name: self.store.publish(path, type_id) for name, (path, type_id) in ready.items()}

    def _attempt_failed(self, run_id: str, graph: Graph, node_id: str, attempt: int, code: str, message: str, usd: float = 0.0):
        """Retry a transient failure within the policy, else fail. `usd`, what the attempt spent, is charged in the same
        transaction: a coordinator that dies in between must not charge it again on resume."""
        retries = graph.spec.policy.retries
        with self.store.tx():
            now = self._tasks(run_id)[node_id]
            if now["state"] not in ("running", "leased") or now["attempt"] != attempt:
                return   # a stale report: the task was canceled (and charged) or has moved on since it was read
            first = now["first_attempt"]
            tried = attempt - first + 1
            if usd:
                self.store.db.execute("UPDATE runs SET spent_usd = spent_usd + ? WHERE id=?", (usd, run_id))
            if code == "transient" and tried <= retries:
                delay = self.backoff_s * 2 ** (tried - 1)
                self._set(run_id, node_id, state="pending", not_before=time.time() + delay, lease_owner=None, lease_expires=None,
                          handle=None, error_code=code, error=message)
                self.store.event(run_id, node_id, "task.retry", f"attempt {attempt} failed ({message}); retry in {delay:.0f} s")
            else:
                self._fail(run_id, node_id, code, message)

    def _fail(self, run_id: str, node_id: str, code: str, message: str):
        self._set(run_id, node_id, state="failed", error_code=code, error=message, finished_at=time.time(), lease_owner=None, lease_expires=None)
        self.store.event(run_id, node_id, "task.failed", f"{code}: {message}")

    def _set(self, run_id: str, node_id: str, **fields):
        cols = ", ".join(f"{k}=?" for k in fields)
        self.store.db.execute(f"UPDATE tasks SET {cols} WHERE run_id=? AND node_id=?", (*fields.values(), run_id, node_id))

    def _graph_input(self, graph: Graph, name: str) -> Artifact:
        spec = graph.spec.inputs[name]
        path = graph.input_path(name)
        if not path.exists():
            raise FileNotFoundError(f"graph input {name}: {path} does not exist")
        kind = artifacts.get(spec.type)
        return self.store.source(path, spec.type) if kind.shape == "source" else self.store.publish(path, spec.type)
