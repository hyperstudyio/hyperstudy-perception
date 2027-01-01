"""A whole run coordinated on a lab server (`perception remote run | status | attach | fetch | cancel`), for runs that go on with
this machine asleep or gone: run-anywhere phase 7. The other half, which runs there, is remote_coordinator.py.

    perception remote run HOST GRAPH --input video=PATH [--only ...] [--set ...] [--place ...] [--max-cost-usd N]
                          [--allow-uploads] [--allow-downloads] [--run-id ID] [--dry-run] [--detach]
    perception remote status HOST [RUN]
    perception remote attach HOST RUN
    perception remote fetch HOST RUN [--output DIR]
    perception remote cancel HOST RUN

What leaves this machine, and when. Nothing before the checks below pass, and then, in this order:

1. A listed copy of the pipeline, by content (<root>/pipelines/<hash>): the files git tracks for the pipeline (the
   folders the package carries: cloud, envs, graphs, nodes, schema, sdk; with the orchestrator's own source and its
   pinned requirements), or, from an installed package, the files its RELEASE.json lists. The copy gets a RELEASE.json
   of its own that lists them, as a package's does, so the coordinator there lists a node's code as this machine does
   (remote.code_files) and its cache keys are the ones this machine computes for the same node on that host
   (Backend.identity: the code, runner, accelerator and platform, never the machine). Results made there are then hits
   here once imported, and the same as a run coordinated here with its steps placed on that host. Sent once per
   content, from a snapshot checked against its hash (a file saved meanwhile is not filed under the old hash).
2. The orchestrator's environment there, once per set of requirements (<root>/envs/orchestrator-<key>).
3. Each graph input (the video), filed in the host's root by its sha256 (objects/<sha256>/data), as a step placed there
   is sent its inputs (remote_driver.send_inputs): once per host, checked there against its hash.
4. The run's spec on the SSH connection's stdin: the graph (with --only, --set, --place and --max-cost-usd applied, and
   each input named only by its sha256 and file name, not this machine's path), the run's consent, and the keys its steps
   declare (below). The coordinator there is started detached (remote_coordinator: setsid), so closing this machine
   ends nothing there.

The checks, before anything is sent:
- **The graph's privacy policy, with HOST as the destination.** With the coordinator on HOST every step is local to it,
  so a step's own `sends()` would see nothing leave; running there is consent for HOST itself (RUN_ANYWHERE_PLAN.md,
  "Privacy across routes"). The graph's `policy.allow_upload` must name every kind in the run's inputs (the video) and
  every kind its steps make (an output type that could hold anything counts as every kind), and the run needs
  `--allow-uploads`. A graph that keeps its nodes on this machine (`privacy: local-only`, `placement: local`) is
  refused.
- **Places.** Only HOST's own (native, self): `runpod:*` and `cloud:*` are refused (the RunPod key and AWS credentials
  never leave this machine), and so are other hosts (remote_coordinator.refused_places, checked there too).
- **Keys.** The keys the run's steps declare (and only those) go with it, if HOST has the user's consent for that:
  `perception hosts keys HOST on` (off by default). Without it a run whose steps need keys is refused, naming them.
  The keys go in the spec on stdin (never a command line, a file or a log, here or there), into the memory of the
  coordinator there, and from it only into the environment of the steps that declare them (child_env), as on this
  machine. `--dry-run` (the `remote_plan` object) says which keys go to which steps. A download secret (HF_TOKEN) goes
  with the run the same way, but there only to the prepare of the steps that declare it, which download into that
  Hugging Face account's cache in the host's root (hosts.hf_home: the spec names the account); the steps read it
  offline (run-anywhere phase 5).

The run's id is chosen here and said first (`run.created`), so a start whose answer is lost can be asked again with
`--run-id`: a run already being coordinated there is attached to, not started a second time, and one whose coordinator
is gone (the host restarted) is resumed.

`continue HOST RUN` starts a new run there that carries on one this store has (one that failed or was canceled, here
or on any host or pod): the graph RUN had, with RUN's finished steps given as done (finished_steps: the same step
reading the same things). Where a step ran does not matter to the run, as it does not to `perception continue`: a
result is the run's, while a cache entry is a machine's. So the host makes no cache entry for a step it was given, and
neither does the import: those steps are taken from this machine's record of what it gave (the run's record,
`seeded`), and a host that accounts for one as anything else is refused. Each result a step still to run reads is
sent as an input is (a folder as one, filed there under the hash the store there computes: remote_coordinator.
seeded); the others are only named. The replies kept for the steps still to run go in the start's spec: this
machine's own as the run's own there, those that came back from a machine under that machine's name, so a result
made from one still says whose word it is (`usage.replies_from`) and is cached nowhere.

`fetch` imports the run into this machine's store: its run,
task and event rows and every object its results name (copied, then checked against its hash here, as the store
publishes), and a cache row for each result whose key this machine computes itself for that step (its node's identity
on HOST, its config, its inputs' hashes). Nothing the host answers is trusted beyond what is checked (the host is
shared: root or another of the user's processes there could rewrite its store): the graph, nodes and inputs are this
machine's own record of the run (only runs it started are imported), every name must be a node of that graph and every
path one of the store's own layouts, and nothing comes back as a link. The bundle is exported here, from the run just
imported, never taken from the host. Imported tasks get attempt numbers of this
store's own (one past the last it has for that node), their attempt logs beside them, and where they ran says HOST
(`ran_on`); a cache row this store already has is never replaced. After a fetch, planning the same steps placed on HOST
here finds them cached.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import sys
import shutil
import subprocess
import time
import uuid
from functools import cached_property
from pathlib import Path

from . import artifacts
from .artifacts import sha256_file, sha256_tree, special_files
from .hosts import Host
from .ir import UPLOAD_KINDS, Graph
from .keycheck import hf_account
from .release import REPO, home, release
from .remote_coordinator import refused_places
from .remote_driver import PUBLISH, Unreachable
from .store import Artifact, Store, _read_only, dumps

# what the package carries (scripts/build-dist.sh), and what a copy for a coordinator elsewhere carries too
PIPELINE = ["cloud", "envs", "graphs", "nodes", "schema", "sdk"]
ORCHESTRATOR = ["orchestrator/src"]
REQUIREMENTS = "orchestrator/requirements.txt"
COPY_LAYOUT = "copy-1"   # how a copy is made (its RELEASE.json and requirements): a change gives every copy a new hash
POLL_S = 2.0


class RemoteError(RuntimeError):
    """The host refused, or could not answer as expected: said as an `error` (problems)."""
    def __init__(self, *problems: str):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


class CoordinatorGone(RemoteError):
    """The run's coordinator there is gone with the run still running (follow): it never ends there by itself."""


# --- the checks, before anything leaves -----------------------------------------------------------------------------

def made_kinds(graph: Graph) -> dict[str, list[str]]:
    """Each data kind the run would hold on the host -> what brings it there: a graph input, or the steps that make it
    (an output type that could hold anything, json.v1 or text.v1, counts as every kind)."""
    kinds: dict[str, list[str]] = {}
    for name, spec in graph.spec.inputs.items():
        held = artifacts.get(spec.type).kinds   # () holds none; None (json.v1, text.v1) could hold any (Backend.sends)
        for k in held if held is not None else UPLOAD_KINDS:
            kinds.setdefault(k, []).append(f"input {name}")
    for node in graph.nodes.values():
        for t in node.manifest.outputs.values():
            for k in artifacts.get(t).kinds if artifacts.get(t).kinds is not None else UPLOAD_KINDS:
                if node.id not in kinds.setdefault(k, []):
                    kinds[k].append(node.id)
    return {k: kinds[k] for k in sorted(kinds)}


def remote_plan(host: Host, graph: Graph, doc: dict, secrets: dict[str, str], allow_uploads: bool, done=()) -> dict:
    """What `remote run` would send HOST and why it would not start: the `remote_plan` object (docs/cli-json.md).
    `done`: the steps a run carried on there is given as done (`remote continue`): they do not run, so need no key."""
    policy = graph.spec.policy
    problems = []
    if policy.privacy == "local-only" or policy.placement == "local":
        problems.append("the graph keeps its nodes on this machine (policy.placement / policy.privacy): it cannot run on "
                        f"{host.name}")
    kinds = made_kinds(graph)
    if refused := {k: by for k, by in kinds.items() if k not in policy.allow_upload}:
        problems.append(f"{host.name} would hold " + "; ".join(f"{k} (from {', '.join(by)})" for k, by in refused.items())
                        + ", which policy.allow_upload does not let leave this machine")
    if not allow_uploads:
        problems.append(f"running on {host.name} sends it the video and what every step makes: run with --allow-uploads")
    problems += refused_places(doc)
    keys: dict[str, list[str]] = {}
    for node in graph.nodes.values():
        for s in (*node.manifest.secrets, *node.manifest.download_secrets) if node.id not in done else ():
            keys.setdefault(s, []).append(node.id)
    if keys and not host.keys:
        problems.append(f"{', '.join(sorted({n for ns in keys.values() for n in ns}))} need {', '.join(sorted(keys))}, and "
                        f"{host.name} may not hold your keys for its runs: `{host.keys_command}` lets it "
                        "(or leave those steps out with --only)")
    if missing := sorted(k for k in keys if k not in secrets):
        problems.append(f"{', '.join(missing)} not set here (perception keys set NAME): {', '.join(sorted({n for k in missing for n in keys[k]}))} need it")
    nodes = [{"id": n.id, "uses": n.manifest.ref, "secrets": list(n.manifest.secrets),
              "download_secrets": list(n.manifest.download_secrets), "service": n.manifest.service,
              "uploads": list(n.manifest.privacy.external_upload), "place": n.spec.place,
              **({"done": True} if n.id in done else {})} for n in graph.nodes.values()]
    return {"host": host.name, "ok": not problems, "problems": problems, "nodes": nodes, "uploads": list(kinds),
            "upload_to": f"{host.name} (SSH)", "keys": {k: keys[k] for k in sorted(keys)}, "keys_allowed": host.keys,
            "max_cost_usd": policy.max_cost_usd}


# --- the copy, and commands there -----------------------------------------------------------------------------------

def git_files(paths: list[str]) -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--cached", "--", *paths], capture_output=True, text=True)
    if out.returncode:
        raise RemoteError(f"{REPO} is not a git checkout: only files git tracks are sent ({out.stderr.strip()})")
    return sorted(f for f in out.stdout.split("\0") if f)


class Remote:
    """One host, as a coordinator for whole runs. `python`: an interpreter there that has the orchestrator's
    dependencies, used instead of the environment made from the copy's requirements (the tests' stand-in host)."""

    def __init__(self, host: Host, nodes: list[str] | None = None, python: str | None = None):
        self.host, self.python = host, python
        self.root = host.root
        self.home = f"{self.root}/coordinator"
        self.ssh = host.ssh()   # every command to a host goes through it (its overrides: hosts.Host.ssh)
        self.start_sent = False   # a run's start was sent: from then on it may be running there, answered or not
        self.said_starting = False   # this start has said it is under way (starting): it is the one to take that back
        # node folders given with --nodes, as the copy names them: only ones inside the pipeline's files are sent
        self.nodes = []
        for n in nodes or []:
            path = Path(n).resolve()
            if not path.is_relative_to(REPO):
                raise RemoteError(f"--nodes {n}: not in the pipeline's repository, so not sent to {host.name}")
            self.nodes.append(path.relative_to(REPO).as_posix())

    def sh(self, script: str, data: bytes | None = None, timeout: float = 600, check: bool = True) -> subprocess.CompletedProcess:
        out = subprocess.run([*self.ssh, self.host.dest, f"sh -c {shlex.quote(script)}"], input=data, capture_output=True,
                             timeout=timeout)
        if out.returncode == 255:
            raise Unreachable(out.stderr.decode(errors="replace").strip()[-300:])
        if check and out.returncode:
            raise RemoteError(f"on {self.host.name}: exit {out.returncode}: {out.stderr.decode(errors='replace').strip()[-500:]}")
        return out

    def rsync(self, *args: str, links: bool = True):
        """`links`: copy links as links (what this machine sends: the copy's files, never followed). Bringing anything
        back, none: a link there is skipped, never made here, where it could point at a file of this machine's."""
        shell = " ".join(shlex.quote(a) for a in self.ssh)
        out = subprocess.run(["rsync", "-rlt" if links else "-rt", "-e", shell, *args], capture_output=True, text=True,
                             timeout=24 * 3600)
        if out.returncode:
            raise RemoteError(f"rsync {' '.join(args[-2:])} failed ({out.returncode}): {out.stderr.strip()[-500:]}")

    # the copy ---------------------------------------------------------------------------------------------------

    @cached_property
    def files(self) -> dict[str, Path]:
        """What the copy holds (its path there -> this machine's file): module docstring, step 1."""
        if r := release():   # an installed package: its listed files, and its own source as the orchestrator's
            pkg = Path(__file__).resolve().parent
            out = {f: REPO / f for f in r["files"]}
            out |= {f"orchestrator/src/perception/{p.relative_to(pkg).as_posix()}": p for p in sorted(pkg.rglob("*.py"))
                    if "_pipeline" not in p.relative_to(pkg).parts and "__pycache__" not in p.parts}
            return out
        from .backends.remote import refuse_links
        listed = git_files([*PIPELINE, *ORCHESTRATOR, *self.nodes])
        refuse_links(listed)
        return {f: REPO / f for f in listed}

    @cached_property
    def requirements(self) -> str:
        """The orchestrator's dependencies, pinned: a checkout's lock (uv export), or the versions a package requires
        (scripts/build-dist.sh pins them exactly)."""
        if release():
            from importlib.metadata import requires
            return "".join(f"{r}\n" for r in requires("hyperstudy-perception") or [])
        uv = shutil.which("uv") or "uv"
        out = subprocess.run([uv, "export", "--project", str(REPO / "orchestrator"), "--frozen", "--no-dev", "--no-hashes",
                              "--no-emit-project", "--no-header", "--no-annotate"], capture_output=True, text=True)
        if out.returncode:
            raise RemoteError(f"could not list the orchestrator's requirements (uv export): {out.stderr.strip()[-300:]}")
        return out.stdout

    def commit(self) -> str:
        if r := release():
            return r["commit"]
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or "unknown"

    def copy_hash(self, files: dict[str, Path]) -> str:
        """The copy's content: every file by path and sha256, its requirements and its commit (what its RELEASE.json says)."""
        import hashlib
        h = hashlib.sha256(f"{COPY_LAYOUT} {self.commit()}\n".encode())
        for rel in sorted(files):
            h.update(rel.encode() + b"\0" + hashlib.sha256(files[rel].read_bytes()).digest())
        h.update(b"requirements\0" + self.requirements.encode())
        return h.hexdigest()[:20]

    @cached_property
    def private_root(self) -> str:
        """The host's root, checked to be still the user's own private folder (hosts.PRIVATE_ROOT) before anything is
        sent there or read from it: what is kept there (copies, inputs, the coordinator's store) is trusted for that."""
        from .hosts import private_root_script
        self.sh(private_root_script(self.root))
        return self.root

    @cached_property
    def copy(self) -> str:
        """The copy's folder there, sent first if it is not there yet (module docstring, step 1)."""
        q = shlex.quote
        h = self.copy_hash(self.files)
        target = f"{self.private_root}/pipelines/{h}"
        if self.sh(f"test -e {q(target)}/.complete", check=False).returncode == 0:
            return target
        stage = home() / "tmp" / f"{os.getpid()}-copy-{uuid.uuid4().hex}"   # named for this process (Store.__init__)
        try:
            for rel, src in self.files.items():
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, stage / rel)
            snapshot = {rel: stage / rel for rel in self.files}
            if self.copy_hash(snapshot) != h:
                raise RemoteError("the pipeline's files changed while they were being copied: try again")
            (stage / REQUIREMENTS).parent.mkdir(parents=True, exist_ok=True)
            (stage / REQUIREMENTS).write_text(self.requirements)
            (stage / "RELEASE.json").write_text(json.dumps({"commit": self.commit(), "copy": h, "files": sorted(self.files)}, indent=0))
            incoming = f"{self.root}/pipelines/.incoming-{uuid.uuid4().hex[:12]}"
            self.sh(f"mkdir -p {q(incoming)}")
            try:
                self.rsync(f"{stage}/", f"{self.host.dest}:{incoming}/")
                # read-only once published: its name is its content
                self.sh(f"{PUBLISH}\ntouch {q(incoming)}/.complete && publish {q(incoming)} {q(target)} && chmod -R a-w {q(target)}")
            finally:
                self.sh(f"[ -e {q(incoming)} ] && {{ chmod -R u+w {q(incoming)}; rm -rf {q(incoming)}; }}; true", check=False)
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return target

    @cached_property
    def interpreter(self) -> str:
        """The orchestrator's Python there: an environment made once per set of requirements (module docstring, step 2)."""
        if self.python:
            return self.python
        import hashlib
        q = shlex.quote
        uv = self.host.caps.tools.get("uv")
        if not uv:
            raise RemoteError(f"{self.host.name} has no uv (perception hosts check {self.host.name} after installing it)")
        # the host's rule for its Python (hosts.Host.orchestrator_python; a pod's is bounded), part of the
        # environment's name: one made under another rule is another environment
        python = self.host.orchestrator_python
        key = hashlib.sha256(f"{COPY_LAYOUT}\n{python}\n{self.requirements}".encode()).hexdigest()[:20]
        env = f"{self.root}/envs/orchestrator-{key}"
        if self.sh(f"test -e {q(env)}/.complete", check=False).returncode:
            done = self.sh(f"{q(uv)} venv --quiet --allow-existing --python {python} {q(env)} && "
                           f"{q(uv)} pip install --quiet --python {q(env)}/bin/python -r {q(self.copy + '/' + REQUIREMENTS)} && "
                           f"touch {q(env)}/.complete", check=False, timeout=1800)
            if done.returncode:
                raise RemoteError(f"could not make the orchestrator's environment on {self.host.name}: "
                                  f"{done.stderr.decode(errors='replace').strip()[-500:]}")
        return f"{env}/bin/python"

    def call(self, action: str, *args: str, data: bytes | None = None, timeout: float = 600) -> dict:
        """remote_coordinator ACTION there, from the copy, with the coordinator's store as PERCEPTION_HOME: its last
        JSON answer. Its refusal is a RemoteError with its problems."""
        q = shlex.quote
        path = ":".join([*sorted({str(Path(p).parent) for p in self.host.caps.tools.values() if p}), "$HOME/.local/bin"])
        extra = " ".join(f"--nodes {q(n)}" for n in self.nodes)
        script = (f"umask 077; mkdir -p {q(self.home)} && cd {q(self.home)} && "
                  f"PERCEPTION_HOME={q(self.home)} PERCEPTION_NO_KEYCHAIN=1 PYTHONPATH={q(self.copy + '/orchestrator/src')} "
                  f"PATH=\"{path}:$PATH\" exec {q(self.interpreter)} -m perception.remote_coordinator {action} "
                  + " ".join(q(a) for a in args) + (f" {extra}" if extra else ""))
        out = self.sh(script, data=data, timeout=timeout, check=False)
        lines = [line for line in out.stdout.decode(errors="replace").splitlines() if line.startswith("{")]
        try:
            last = json.loads(lines[-1])
        except (IndexError, ValueError):
            raise RemoteError(f"{self.host.name} did not answer {action} (exit {out.returncode}): "
                              f"{out.stderr.decode(errors='replace').strip()[-800:]}")
        if not last.get("ok"):
            e = RemoteError(*last.get("problems", [f"{action} failed"]))
            e.answer = last
            raise e
        return last

    def use_copy_of(self, run: str | None = None):
        """Call the host from the copy a run started with (its record here; without a run, the latest one this machine
        started there), if it is still there: reading a run sends nothing, whatever was edited here since (code review
        of #46). Only in a root that still passes the private-root check (private_root, as every other path to the
        host), and with the recorded interpreter only if it is one of that root's orchestrator environments
        (envs/orchestrator-<key>/bin/python, reached through no link) or the configured one: the record is this
        machine's file, but what runs there must be what perception made there (security review of #46). Otherwise
        this machine's own copy is sent first, as for a start."""
        import re as _re
        records = [record(run)] if run else sorted((home() / "remote").glob("*.json"), reverse=True)
        q = shlex.quote
        for path in records:
            try:
                mine = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if mine.get("host") != self.host.name or not isinstance(mine.get("copy"), str):
                continue
            root = self.private_root   # the check, first (a refusal is the command's error)
            copy, interpreter = mine["copy"], mine.get("interpreter")
            if not _re.fullmatch(_re.escape(root) + r"/pipelines/[0-9a-f]{20}", copy):
                return
            env = _re.fullmatch(_re.escape(root) + r"/envs/orchestrator-[0-9a-f]{20}/bin/python", interpreter or "")
            if interpreter != self.python and not env:
                return
            folder = interpreter.rsplit("/", 1)[0]
            # the copy there and complete, and the environment's folders no link (its python may be one, as uv makes it)
            check = (f"test -e {q(copy)}/.complete && [ ! -L {q(copy)} ] && test -x {q(interpreter)}"
                     + (f' && [ "$(cd {q(folder)} && pwd -P)" = {q(folder)} ]' if env else ""))
            if self.sh(check, check=False).returncode:
                return   # gone there (hosts clean), or not what perception made: this machine's copy then
            self.__dict__["copy"] = copy
            self.__dict__["interpreter"] = interpreter
            return

    def own_copy(self):
        """Call the host from this machine's copy (sent first, as for a start), not the one use_copy_of found."""
        self.__dict__.pop("copy", None)
        self.__dict__.pop("interpreter", None)

    def send_input(self, path: Path, sha: str, run: str, name: str, tree: bool = False):
        """A graph input as objects/<sha256>/data there, once per host, checked there against its hash and published in
        one step, read-only (remote_driver.send_inputs files a step's inputs so: the same folder serves both). Held for
        the run first, as a step's attempt holds its inputs (remote_driver.HOLD, under the objects' lock), so the host's
        retention cleanup never removes it while the run may read it: the hold names coordinator/remote/<run>/held, a
        folder the run's coordinator removes when the run ends (remote_coordinator.release), and the hold with it.
        `tree`: a folder of this store's (a result an earlier run made, given to a run carried on there), named by its
        tree hash: the coordinator there checks it against that when it files it in its store (remote_coordinator.
        seeded), as no one command there hashes a folder the way the store does."""
        from .remote_driver import HOLD, locked
        q = shlex.quote
        root = self.private_root
        folder = f"{root}/objects/{sha}"
        rel = f"coordinator/remote/{run}/held"
        held = self.sh(locked(root, f"{HOLD}\nhold {q(root)} {q(root + '/' + rel)} {q(rel)} {q(run + '-remote-' + name)} {q(sha)}"),
                       check=False)
        if held.returncode:
            raise RemoteError(f"could not hold {name} on {self.host.name} (is its disk full?): "
                              f"{held.stderr.decode(errors='replace').strip()[-300:]}")
        if f"there {sha}" in held.stdout.decode(errors="replace"):
            return
        tag = f"{run}-input-{name}"
        local = path.resolve()
        incoming = f"{self.root}/objects/.incoming-{tag}"
        self.sh(f"rm -rf {q(incoming)} && mkdir -p {q(incoming)}")
        try:
            if tree:
                self.rsync(f"{local}/", f"{self.host.dest}:{incoming}/data/", links=False)
                verify = ""
            else:
                self.rsync(str(local), f"{self.host.dest}:{incoming}/data")
                # its name is never part of the script: a file's name is whatever its maker called it (a result that
                # came from another host: its word), and is quoted as one argument here (security review)
                verify = (f"got=$( (sha256sum {q(incoming)}/data 2>/dev/null || shasum -a 256 {q(incoming)}/data) | cut -d' ' -f1)\n"
                          f"[ \"$got\" = {q(sha)} ] || {{ printf '%s arrived as %s, not %s: it changed since it was read\\n' "
                          f"{q(path.name)} \"$got\" {q(sha)} >&2; exit 5; }}\n")
            self.sh(f"{PUBLISH}\n{verify}"
                    f"touch {q(incoming)}/.complete && publish {q(incoming)} {q(folder)} && chmod -R a-w {q(folder)}")
        finally:
            self.sh(f"[ -e {q(incoming)} ] && {{ chmod -R u+w {q(incoming)}; rm -rf {q(incoming)}; }}; true", check=False)


# --- run, attach -----------------------------------------------------------------------------------------------------

def record(run: str) -> Path:
    """What this machine remembers of a run it started elsewhere: its host and its inputs' paths here (fetch puts them
    back in the imported run), and how far a fetch has imported its events."""
    return home() / "remote" / f"{run}.json"


def run_record(host: str, graph: Graph, doc: dict) -> dict:
    """The graph as this machine runs it there (its inputs at their paths here, and their hashes): what an import
    trusts, never the host's copy. Written once (start): a start under the same id with another graph (another --set
    or --only, other inputs, another host) is another run, refused before anything is sent (record_conflict), and never
    changes the record fetch checks the first one against. Each input by its hash too: one rewritten in place (the same
    path, other bytes) is another run's input, which a resumed run must never read under the first one's cache keys
    (re-review of #46)."""
    store = Store(home())
    here, sha = {}, {}
    for name in graph.spec.inputs:
        path = graph.input_path(name)
        if not path.exists():
            raise RemoteError(f"graph input {name}: {path} does not exist")
        sha[name] = store.source(path, graph.spec.inputs[name].type).hash
        here[name] = str(path)
    return {"host": host, "inputs": here, "input_sha256": sha, "graph": str(graph.source or ""), "graph_doc": doc}


def record_conflict(run: str, mine: dict) -> str | None:
    """Why a start under this id is another run than the one recorded (run_record), or None."""
    had = json.loads(record(run).read_text()) if record(run).exists() else {}
    if "host" in had and any(had.get(k) != mine[k] for k in ("host", "inputs", "input_sha256", "graph_doc")):
        return f"run {run} was started with another graph (or other inputs, or on another host): a run's id names one run"
    return None


def carried_on_by(store: Store, run_from: str, run: str) -> None:
    """Record that `run` carries `run_from` on, just before its start is sent, or refuse (RemoteError): a run is carried
    on once (review of #68). Its steps left are the new run's from here, and what it had left of its cap is the new
    run's cap; carried on a second time (here, or as another run) that money would be there to spend twice and its
    kept replies paid for again. Decided in one transaction with `continue` here, which finds it carried on (or this
    finds it running). The same run asked again (--run-id) is the one it was. What RUN_FROM had finished and had left
    was read before this, under its import lock, which `remote continue` holds until this start is sent
    (cli.cmd_remote): nothing of it ran here in between."""
    with store.tx() as db:
        row = db.execute("SELECT status, continued_by FROM runs WHERE id=?", (run_from,)).fetchone()
        if row is None:
            raise RemoteError(f"this machine's store has no run {run_from}")
        if row["continued_by"] not in (None, run) and stands(store, row["continued_by"]):
            raise RemoteError(carried_on_already(run_from, row["continued_by"]))
        if row["status"] == "running":
            raise RemoteError(f"run {run_from} is still running here")
        if row["continued_by"] not in (None, run):   # (charged already, where what it has left was read: cli.cmd_remote)
            release_lost(store, db, run_from, row["continued_by"])
        db.execute("UPDATE runs SET continued_by=? WHERE id=?", (run, run_from))


def stands(store: Store, by: str) -> bool:
    """Whether the run that carries another on is still one to continue in its place: it is in this store (fetched),
    or it may be on its host. Not one whose start was never sent, one whose pod was deleted with the run never
    fetched (evicted, or past its deadline), or one its host has said it no longer has (cli._run_lost): those are lost,
    and the run they were to carry on can be carried on again (review of #68: it could not, short of editing the
    store)."""
    if store.db.execute("SELECT 1 FROM runs WHERE id=?", (by,)).fetchone():
        return True
    try:
        had = json.loads(record(by).read_text())
    except (OSError, ValueError):
        return False
    return bool(had.get("start_sent")) and not (had.get("pod") or {}).get("deleted") and not had.get("lost")


def release_lost(store: Store, db, run_from: str, by: str) -> None:
    """The run that carried RUN_FROM on is lost (stands): RUN_FROM can be carried on again, and what the lost run was
    given counts as spent. What it spent there is not known here (it was never fetched), so all its API steps were
    given is taken as spent, with what its pod cost: carried on again with the same amount left, the two runs
    together could spend past the cap (review of #68). One whose start was never sent was given nothing. More
    money for the run is the user's to give (--max-cost-usd). `db`: the transaction this is decided in."""
    try:
        had = json.loads(record(by).read_text())
    except (OSError, ValueError):
        had = {}
    given = 0.0
    if had.get("start_sent"):
        api = ((had.get("graph_doc") or {}).get("policy") or {}).get("max_cost_usd")
        pod = (had.get("pod") or {}).get("cost_usd")
        given = sum(x for x in (api, pod) if type(x) in (int, float) and x > 0)
    if db.execute("UPDATE runs SET continued_by=NULL, spent_usd=spent_usd+? WHERE id=? AND continued_by=?",
                  (given, run_from, by)).rowcount:
        store.event(run_from, None, "run.charged", f"run {by}, which carried this one on, was lost: the ${given:.2f} it was given counts as spent")


def carried_on_already(run_from: str, by: str) -> str:
    try:
        host = json.loads(record(by).read_text()).get("host")
    except (OSError, ValueError):
        host = None
    return (f"run {run_from} was carried on as run {by}" + (f" on {host}" if host else "") + ": that is the run to continue"
            + (f" (perception remote fetch {host} {by} brings it here; asked for again: perception remote continue "
               f"{host} {run_from} --run-id {by})" if host else ""))


def finished_steps(store: Store, run_from: str, graph: Graph, registry) -> dict[str, dict]:
    """The steps of `graph` that a run of this store's has finished, for a run carried on elsewhere (`remote continue`):
    node -> {outputs (this store's artifacts), task (its row)}. A step is one only if it is the same step (its node and
    version, its settings, what it reads) reading the same things: the same graph inputs by their hashes, and steps that
    are themselves finished ones. Today `graph` is the run's own (cli._graph_to_continue), so its steps are the same
    by construction and what can differ is an input (its file changed since, or gone); the step comparison is kept for
    a graph given any other way. Where it ran does not matter: the run carried on keeps it as the run it came from
    had it."""
    from .ir import GraphError
    from .scheduler import Coordinator
    coord = Coordinator(store, registry, [])
    row = store.db.execute("SELECT inputs, status FROM runs WHERE id=?", (run_from,)).fetchone()
    if row is None:
        raise RemoteError(f"this machine's store has no run {run_from}")
    if row["status"] == "running":
        raise RemoteError(f"run {run_from} is still running here")
    # nor while the process that ran it still holds a step of it (a canceled run's loop may not have seen the cancel
    # yet): that step would run here and there (review of #68; as `continue` here is refused)
    from .scheduler import LeaseHeld
    try:
        coord.not_held(store.db, run_from)
    except LeaseHeld as e:
        raise RemoteError(str(e))
    try:
        was = coord.graph_of(run_from)
    except GraphError as e:
        raise RemoteError(f"run {run_from}'s graph no longer compiles here: {'; '.join(e.problems)}")
    had = json.loads(row["inputs"] or "{}")
    tasks = {t["node_id"]: dict(t) for t in store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_from,))}
    same: dict[str, bool] = {}

    def same_input(name: str) -> bool:
        if name not in same:
            try:
                a = coord._graph_input(graph, name)
            except FileNotFoundError as e:
                raise RemoteError(str(e))
            same[name] = isinstance(had.get(name), dict) and (had[name].get("hash"), had[name].get("type")) == (a.hash, a.type)
        return same[name]

    out: dict[str, dict] = {}
    for node_id, node in graph.nodes.items():   # in order: a step's inputs are its upstream's, decided first
        t, old = tasks.get(node_id), was.nodes.get(node_id)
        if t is None or old is None or t["state"] not in ("succeeded", "cached"):
            continue
        reads = {k: (r.node, r.name) for k, r in node.inputs.items()}
        if (old.manifest.ref, old.config, {k: (r.node, r.name) for k, r in old.inputs.items()}) != (node.manifest.ref, node.config, reads):
            continue
        if not all(same_input(name) if src is None else src in out for src, name in reads.values()):
            continue
        try:
            outs = {k: Artifact.from_json(v) for k, v in json.loads(t["outputs"] or "{}").items()}
        except (ValueError, KeyError, TypeError):
            continue
        if {k: a.type for k, a in outs.items()} != dict(node.manifest.outputs) or not all(store.has(a) for a in outs.values()):
            continue
        out[node_id] = {"outputs": outs, "task": t}
    return out


def kept_replies_of(store: Store, run: str, nodes) -> tuple[dict, dict]:
    """The replies kept for these steps of a run of this store's (perception_node.keep): those its own attempts paid for
    (node -> name -> text), and those that came back with it from the machines it ran on (machine -> node -> name ->
    text), which stay those machines' word wherever they go next."""
    def of(folder: Path) -> dict[str, str]:
        found = {}
        if folder.is_dir() and not folder.is_symlink():
            for f in sorted(folder.glob("*.json")):
                if KEPT.match(f.name) and f.is_file() and not f.is_symlink() and f.stat().st_size <= KEPT_BYTES:
                    text = f.read_text()
                    try:
                        json.loads(text)
                    except ValueError:
                        continue
                    found[f.name] = text
        return found

    own, others = {}, {}
    for node in nodes:
        if mine := of(store.root / "kept" / run / node):
            own[node] = mine
        for host in sorted(p for p in (store.root / "kept-from").glob("*") if p.is_dir() and not p.is_symlink()):
            if theirs := of(host / run / node):
                others.setdefault(host.name, {})[node] = theirs
    return own, others


def inherit_kept(store: Store, run_from: str, run: str, nodes):
    """The replies kept for these steps of `run_from`, for `run` too (the run that carries it on): carried on again, here
    or on another machine, it still pays for none of them."""
    for base in (store.root / "kept", *sorted(p for p in (store.root / "kept-from").glob("*") if p.is_dir() and not p.is_symlink())):
        for node in nodes:
            src = base / run_from / node
            if not src.is_dir() or src.is_symlink():
                continue
            for f in sorted(src.glob("*.json")):
                to = base / run / node / f.name
                if KEPT.match(f.name) and f.is_file() and not f.is_symlink() and not to.exists():
                    to.parent.mkdir(parents=True, exist_ok=True)
                    part = to.with_name(f".{to.name}.{os.getpid()}")
                    shutil.copyfile(f, part)
                    os.replace(part, to)


def start(remote: Remote, run: str, *args, **kwargs) -> dict:
    """_start, and a start that stops before anything of it reached the host's coordinator (the host out of reach, its
    copy or the video not sent) leaves the run as it was for `continue` here (starting: review of #67)."""
    try:
        return _start(remote, run, *args, **kwargs)
    except BaseException:
        # only what this start said itself: one that stopped before saying so (a record that is another graph's, a
        # token's account not found) leaves the record as an earlier start left it (review of #67)
        if remote.said_starting and not remote.start_sent:
            not_started(run)
        raise


def _start(remote: Remote, run: str, graph: Graph, doc: dict, secrets: dict[str, str], allow_uploads: bool,
           allow_downloads: bool, linger_s: float | None = None, continues: str | None = None,
           finished: dict[str, dict] | None = None) -> dict:
    """Send what the run needs (module docstring, steps 1-4) and start it there: the host's answer. `linger_s`: the
    host is a pod made for the run, removed this long after the run ends (pod_run.py). `continues`, `finished`: the
    run carries on one of this store's, whose finished steps (finished_steps) it is given as done: each result a step
    still to run reads is sent as the inputs are, and the replies kept for those steps go in the spec."""
    # only the keys of steps that run: a step given as done (finished) needs none
    declared = {s for n in graph.nodes.values() if n.id not in (finished or {})
                for s in (*n.manifest.secrets, *n.manifest.download_secrets)}
    keys = {k: v for k, v in secrets.items() if k in declared} if remote.host.keys else {}
    # whose cache there its gated weights go in (hosts.hf_home), found before anything is sent
    try:
        account = hf_account(keys["HF_TOKEN"]) if keys.get("HF_TOKEN") else None
    except RuntimeError as e:
        raise RemoteError(str(e)) from None
    mine = run_record(remote.host.name, graph, doc)
    inputs = {k: {"sha256": sha, "filename": Path(mine["inputs"][k]).name} for k, sha in mine["input_sha256"].items()}
    had = json.loads(record(run).read_text()) if record(run).exists() else {}
    if problem := record_conflict(run, mine):
        raise RemoteError(problem)
    finished = finished or {}
    if "host" not in had:   # never started (a record of only its pod: one made for it a moment ago, pod_run.launch)
        record(run).parent.mkdir(parents=True, exist_ok=True)
        # the steps it is given as done, as this machine has them: what an import takes them from, never the host's
        # account of them
        given = {n: {"outputs": {k: a.to_json() for k, a in f["outputs"].items()},
                     **{k: f["task"][k] for k in ("state", "runner", "cache_key", "usage", "started_at", "finished_at")}}
                 for n, f in finished.items()}
        record(run).write_text(json.dumps({**had, **mine, **({"continues": continues, "seeded": given} if continues else {})}))
        if continues:
            inherit_kept(Store(home()), continues, run, [n for n in graph.nodes if n not in finished])
    starting(run)
    remote.said_starting = True
    remote.copy, remote.interpreter   # the copy and its environment before the video: a host that cannot run it gets no clip
    had = json.loads(record(run).read_text())
    if "copy" not in had:   # the copy it started with: status, attach and fetch call it (Remote.use_copy_of)
        record(run).write_text(json.dumps({**had, "copy": remote.copy, "interpreter": remote.interpreter}))
    # nothing of this machine's paths: each input is named by its sha256 and file name (remote_coordinator.with_inputs)
    sent = {**doc, "inputs": {k: {**v, "uri": inputs[k]["filename"]} for k, v in doc["inputs"].items()}}
    if not had.get("start_sent"):   # a run not yet there: could it start? asked before the video is sent, not after
        # (`done`: the steps it is given as done do not run there, so they need no place and no key: review of #68)
        remote.call("check", data=json.dumps({"graph": sent, "allow_uploads": allow_uploads, "nodes": remote.nodes,
                                              "allow_downloads": allow_downloads, "keys": keys, "hf_account": account,
                                              "done": sorted(had.get("seeded") or {})}).encode())
    for name in graph.spec.inputs:
        remote.send_input(Path(mine["inputs"][name]), inputs[name]["sha256"], run, name)
    # a run that carries one on: the steps this record gives it as done (the first start's: a start asked again gives
    # the same), each result a step still to run reads sent as the inputs are, and the replies kept for those steps
    now = json.loads(record(run).read_text())
    seeded = now.get("seeded") or {}
    seeds, kept, kept_from = {}, {}, {}
    if now.get("continues"):
        store = Store(home())
        read = {(r.node, r.name) for n, node in graph.nodes.items() if n not in seeded for r in node.inputs.values() if r.node in seeded}
        for node_id, given in seeded.items():
            outs = {}
            for name, a in given["outputs"].items():
                art = Artifact.from_json(a)
                outs[name] = {"hash": art.hash, "shape": art.shape, "type": art.type, "filename": art.path.name if art.shape == "file" else None}
                if (node_id, name) in read:
                    if not store.has(art):
                        raise RemoteError(f"{node_id}.{name} of run {json.loads(record(run).read_text()).get('continues')} is no longer in this store")
                    remote.send_input(art.path, art.hash, run, f"{node_id}-{name}", tree=art.shape == "tree")
            seeds[node_id] = {"outputs": outs, "usage": _usage(given["usage"]), "runner": given["runner"]}
        # (whether or not any step had finished: a run whose first paid step stopped partway has replies and no
        # step done, and is the run this is for: review of #68)
        kept, kept_from = kept_replies_of(store, run, [n for n in graph.nodes if n not in seeded])
    spec = {"run": run, "graph": sent, "inputs": inputs, "allow_uploads": allow_uploads, "allow_downloads": allow_downloads,
            **({"seeds": seeds, "kept": kept, "kept_from": kept_from} if now.get("continues") else {}),
            "nodes": remote.nodes, "keys": keys, "hf_account": account,
            # the host's retention, for the runs coordinated there (remote_coordinator.prune)
            "keep_s": remote.host.keep_s, "min_free_gb": remote.host.min_free_gb,
            **({"linger_s": linger_s} if linger_s is not None else {})}
    data = json.dumps(spec).encode()
    del keys, spec
    if now.get("continues"):
        carried_on_by(Store(home()), now["continues"], run)
    remote.start_sent = True
    had = json.loads(record(run).read_text())
    # from here the run may be going there, answered or not (a pod's --run-id: review of #53); not answered yet, as a
    # resume's start may find the run gone from there and make it again (review of #55)
    # (started_before: sent, this start is no longer one to take back)
    record(run).write_text(json.dumps({**{k: v for k, v in had.items() if k not in ("start_answered", "started_before")},
                                       "start_sent": True}))
    try:
        got = remote.call("start", data=data)
    except RemoteError as e:
        # the coordinator there refused it, and the run was never there: the run it was to carry on is as it was. (An
        # answer lost on the way leaves it this run's: it may be going there, and --run-id asks again)
        if now.get("continues") and getattr(e, "answer", None) is not None and not had.get("start_answered"):
            with Store(home()).tx() as db:
                db.execute("UPDATE runs SET continued_by=NULL WHERE id=? AND continued_by=?", (now["continues"], run))
        raise
    had = json.loads(record(run).read_text())
    if not had.get("start_answered"):   # the run is there from now: one it then has no longer was lost (review of #55)
        record(run).write_text(json.dumps({**had, "start_answered": True}))
    return got


def follow(remote: Remote, run: str, on_event, after: int = 0) -> str:
    """Stream the run's events (on_event, as they come) until it ends there; its last status. A host that cannot be
    reached is waited for (this machine changed networks, or slept): the run goes on there regardless. A run whose
    coordinator is gone is said so (RemoteError): `remote run --run-id` resumes it."""
    waiting = False
    while True:
        try:
            got = remote.call("events", run, "--after", str(after))
        except Unreachable as e:
            if not waiting:
                print(f"perception: {remote.host.name} cannot be reached ({e}); waiting (the run goes on there)", file=sys.stderr)
                waiting = True
            time.sleep(POLL_S * 5)
            continue
        waiting = False
        if got.get("status") not in RUN_STATES | {"running"} or not isinstance(got.get("events"), list):
            raise RemoteError(f"{remote.host.name} did not answer as a run's events")
        for e in got["events"]:   # data from the host, said as it is (JSON-escaped under --json), never a path here
            if not isinstance(e, dict) or type(e.get("id")) is not int or e["id"] <= after:
                raise RemoteError(f"{remote.host.name} answered with an event that is not one")
            on_event({"node": _text(e.get("node"), "event node", 64), "kind": _text(e.get("kind"), "event kind", 64) or "",
                      "message": _text(e.get("message"), "event") or "", "at": _text(e.get("at"), "event time", 32)})
            after = e["id"]
        if got["status"] != "running":
            return got["status"]
        if got["coordinator"] == "gone":
            raise CoordinatorGone(f"run {run}'s coordinator on {remote.host.name} is gone (the host restarted?): "
                              f"`perception remote run {remote.host.name} GRAPH ... --run-id {run}` resumes it")
        time.sleep(POLL_S)


# --- fetch and import --------------------------------------------------------------------------------------------------
#
# Everything a host sends back is data that root or another process of the user's there could have rewritten (the host is
# shared). So an import trusts nothing of it but bytes it checks: the run's graph, its nodes and its inputs come from this
# machine's own record of the run it started (record); every name the dump gives is checked against them before it
# names a path here; each object is checked against its hash here; and a cache row is added only for a task of this run
# whose key this machine computes itself (cache_key: its node's identity on the host's platform and accelerator, its
# config, its inputs' hashes), so no host can plant a result under a key another step or other inputs would look up.

NODE_ID = re.compile(r"^[A-Za-z0-9_-]+$")           # as ir.NodeSpec.id
PLACE = re.compile(r"^[a-z][a-z0-9-]*:[a-z]+$")      # as ir.NodeSpec.place
HEX64 = re.compile(r"^[0-9a-f]{64}$")
OUTPUT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,254}$")   # a file a step writes as its output (no path, no space, no shell's)
KEPT = re.compile(r"^[0-9a-f]{64}\.json$")           # a kept reply's file: the hash of what was sent (perception_node)
MOST_KEPT, KEPT_BYTES = 200_000, 4 << 20             # a run's paid calls, and a reply's size, at the very most
KIND = re.compile(r"^[a-z][a-z._-]{0,40}$")
TASK_STATES = {"succeeded", "cached", "failed", "canceled"}
RUN_STATES = {"succeeded", "failed", "canceled"}
ERROR_CODES = {"transient", "input", "schema", "privacy", "licence", "resources", "internal", "budget", "upstream", "policy"}


def _number(x, what: str, none: bool = True) -> float | None:
    if x is None and none:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise RemoteError(f"the host's {what} is not a number")
    return x


def _text(x, what: str, limit: int = 4000) -> str | None:
    if x is None:
        return None
    if not isinstance(x, str):
        raise RemoteError(f"the host's {what} is not text")
    return x[:limit]


def _usage(x) -> dict:
    try:
        u = json.loads(x) if isinstance(x, str) else {}
    except ValueError:
        u = {}
    return u if isinstance(u, dict) else {}


def _within(got: Path, rel: str) -> Path:
    """A path the dump named, as it lies under what was brought back: never outside it (after links are resolved)."""
    path = (got / rel).resolve()
    if not path.is_relative_to(got.resolve()):
        raise RemoteError(f"{rel} is not where the host's store keeps it")
    return path


def checked(dump: dict, run: str, graph: Graph) -> dict:
    """The dump, checked against this machine's own record of the run (module comment above): the run it names, one task
    per node of the graph, each name and number of the kind it must be, each output a store object of the type its node
    makes, and every path one of the layouts the host's store has. A RemoteError names the first thing that is not."""
    if not isinstance(dump, dict) or not isinstance(dump.get("run"), dict) or dump["run"].get("id") != run:
        raise RemoteError(f"the host answered for another run than {run}: nothing imported")
    r = dump["run"]
    if r.get("status") not in RUN_STATES:
        raise RemoteError(f"run {run} has not ended there")
    nodes = graph.nodes
    tasks = {}
    for t in dump.get("tasks") or []:
        node = t.get("node_id") if isinstance(t, dict) else None
        if not isinstance(node, str) or not NODE_ID.match(node) or node not in nodes or node in tasks:
            raise RemoteError(f"the host's dump names {node!r}, not a node of the run (or twice)")
        attempt = t.get("attempt")
        if type(attempt) is not int or not 0 <= attempt < 10_000:
            raise RemoteError(f"{node}: the host's attempt {attempt!r} is not a number of one")
        if t.get("state") not in TASK_STATES:
            raise RemoteError(f"{node}: the host's state {t.get('state')!r} is not an ended task's")
        runner = t.get("runner")
        if runner is not None and not (isinstance(runner, str) and PLACE.match(runner)):
            raise RemoteError(f"{node}: the host's place {runner!r} is not one")
        key = t.get("cache_key")
        if key is not None and not (isinstance(key, str) and HEX64.match(key)):
            raise RemoteError(f"{node}: the host's cache key is not one")
        code = t.get("error_code")
        if code is not None and code not in ERROR_CODES:
            raise RemoteError(f"{node}: the host's error code {code!r} is not one")
        outputs = {}
        if t["state"] in ("succeeded", "cached"):
            m = nodes[node].manifest
            try:
                claimed = json.loads(t.get("outputs") or "")
            except ValueError:
                claimed = None
            if not isinstance(claimed, dict) or set(claimed) != set(m.outputs):
                raise RemoteError(f"{node}: the host's outputs are not what {m.ref} makes")
            for name, a in claimed.items():
                want = m.outputs[name]
                if not isinstance(a, dict) or a.get("type") != want or a.get("shape") != artifacts.get(want).shape:
                    if isinstance(a, dict) and a.get("shape") not in ("file", "tree"):
                        raise RemoteError(f"{node}.{name}: not a store object (a {a.get('shape')!r})")
                    raise RemoteError(f"{node}.{name}: not what {m.ref} makes ({want})")
                if a["shape"] not in ("file", "tree"):
                    raise RemoteError(f"{node}.{name}: not a store object (a {a['shape']!r})")
                if not isinstance(a.get("hash"), str) or not HEX64.match(a["hash"]):
                    raise RemoteError(f"{node}.{name}: its hash is not one")
                outputs[name] = {"hash": a["hash"], "shape": a["shape"], "type": want}
        gpu = t.get("gpu")
        if gpu is not None and type(gpu) is not int:
            raise RemoteError(f"{node}: the host's card is not a number")
        tasks[node] = {"node_id": node, "attempt": attempt, "state": t["state"], "runner": runner, "cache_key": key,
                       "outputs": outputs, "usage": _usage(t.get("usage")), "error_code": code,
                       "error": _text(t.get("error"), "error"), "gpu": gpu,
                       **{f: _number(t.get(f), f, none=f in ("started_at", "finished_at"))
                          for f in ("started_at", "finished_at", "cost_usd", "gpu_vram_gb")}}
    if set(tasks) != set(nodes):
        raise RemoteError(f"the host's dump does not have the run's nodes ({', '.join(sorted(nodes))})")
    logs = {}
    for entry in dump.get("logs") or []:
        node, attempt = entry.get("node") if isinstance(entry, dict) else None, entry.get("attempt") if isinstance(entry, dict) else None
        if node not in tasks or type(attempt) is not int or attempt != tasks[node]["attempt"] or attempt == 0 \
                or entry.get("path") != f"work/{run}/{node}/{attempt}/log.txt":
            raise RemoteError(f"a log the host named ({entry.get('path') if isinstance(entry, dict) else entry!r}) is not where its "
                              "store keeps an attempt's")
        logs[node] = entry["path"]
    events = []
    for e in dump.get("events") or []:
        node = e.get("node_id") if isinstance(e, dict) else "?"
        if node is not None and node not in nodes:
            raise RemoteError(f"an event names {node!r}, not a node of the run")
        if type(e.get("id")) is not int or not (isinstance(e.get("kind"), str) and KIND.match(e["kind"])):
            raise RemoteError("an event of the host's is not one")
        events.append({"id": e["id"], "node_id": node, "kind": e["kind"], "message": _text(e.get("message"), "event") or "",
                       "at": _number(e.get("at"), "event time", none=False)})
    kept = []
    for path in dump.get("kept") or []:   # absent from a host whose pipeline keeps none
        parts = path.split("/") if isinstance(path, str) else []
        if len(parts) != 4 or parts[:2] != ["kept", run] or parts[2] not in nodes or not KEPT.match(parts[3]):
            raise RemoteError(f"a kept reply the host named ({path!r}) is not where its store keeps one of this run's")
        kept.append(path)
    if len(kept) > MOST_KEPT:
        raise RemoteError(f"the host names {len(kept)} kept replies, more than a run's steps make")
    run_row = {f: _number(r.get(f), f, none=f == "finished_at") for f in ("created_at", "finished_at", "max_cost_usd", "spent_usd")}
    # what it says it spent counts against the run's cap when the run is carried on here: never less than nothing
    if not (0 <= run_row["spent_usd"] < float("inf")):
        raise RemoteError("the host's spent_usd is not an amount spent")
    return {"run": {**run_row, "status": r["status"]}, "tasks": tasks, "logs": logs, "events": events, "kept": kept}


_importing: set[str] = set()   # the runs this process holds `importing` for


def started_since_import(run: str) -> str | None:
    """The host a run was started on (or resumed: `remote run HOST GRAPH --run-id RUN`) since this store last imported
    it, if it was: what this store has of the run is then from before that start, and says nothing of whether it is
    going there now. None for a run of this machine's own, and for one imported since its last start."""
    try:
        had = json.loads(record(run).read_text())
    except (OSError, ValueError):
        return None
    if "started_since_import" in had:
        since = had["started_since_import"]
    else:
        # a record from before this was kept: a run whose start was sent may have been started again since its last
        # import, unless it has nowhere to run (its pod deleted). One fetch settles it (an import writes the answer)
        since = bool(had.get("start_sent")) and not (had.get("pod") or {}).get("deleted")
    return str(had.get("host") or "its host") if since else None


def starting(run: str) -> None:
    """A start of RUN on its host is under way, from before anything of it is sent (the copy, the video: minutes) until
    the next import of the run: `continue` here is refused meanwhile (started_since_import). And a run carried on here
    is not started there. Each is decided holding the run's import lock, as `continue` decides (cli.cmd_continue), so
    of a start and a continue asked at once one finds the other (review of #67)."""
    with importing(run):
        here = Store(home()).db.execute("SELECT continued_here FROM runs WHERE id=?", (run,)).fetchone()
        if here and here["continued_here"]:
            raise RemoteError(f"run {run} was carried on on this machine (perception continue): it is no longer its host's to resume")
        had = json.loads(record(run).read_text())
        # (what it said before: a start that sends nothing puts it back, not_started)
        record(run).write_text(json.dumps({**had, "started_since_import": True,
                                           "started_before": had.get("started_since_import")}))


def not_started(run: str) -> None:
    """The start under way sent nothing to the host's coordinator: the run stands there as it stood, and the record
    says of it what it said before (starting)."""
    with importing(run):
        try:
            had = json.loads(record(run).read_text())
        except (OSError, ValueError):
            return
        if "started_before" not in had:
            return
        before = had.pop("started_before")
        had.pop("started_since_import", None)
        record(run).write_text(json.dumps({**had, **({} if before is None else {"started_since_import": before})}))


@contextlib.contextmanager
def importing(run: str):
    """One command at a time imports a run, or ends its pod: an import reads this store and the run's record, fetches
    for minutes, then writes both, so two at once (`remote cancel` beside the `remote run` that follows it) each found
    no such run here and each inserted it. The second waits, and then reads what the first left. Held again by the
    command that holds it without waiting (a pod's import inside its cancel)."""
    try:
        import fcntl
    except ImportError:   # Windows: no flock; a single user's own commands
        fcntl = None
    if fcntl is None or run in _importing:
        yield
        return
    path = record(run).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _importing.add(run)
        yield
    finally:
        _importing.discard(run)
        os.close(fd)


def fetch(remote: Remote, run: str, output: Path) -> dict:
    """The run's bundle, exported there, into `output`, and the run imported into this machine's store (module
    docstring). What was imported. Only a run this machine started there: its record holds the graph and inputs that the
    host's answer is checked against. One import of a run at a time (importing)."""
    with importing(run):
        return _fetch(remote, run, output)


def keep_replies(store: Store, host: str, kept: list[str], got: Path) -> int:
    """The replies the run's steps paid for on the host, into this store's place for that host's (kept-from/HOST/RUN/
    NODE), apart from the replies its own attempts keep (kept/): the run carried on here (rerun) asks for none of them
    again, and a step that uses one says so, so its result is recorded as from the host and is not cached as this
    machine's (scheduler, replies_from). Each is a regular file of JSON no larger than a reply, at a path `checked`
    passed; one already here is left as it is. Returns how many were added."""
    added = 0
    for rel in kept:
        to = store.root / "kept-from" / host / Path(rel).relative_to("kept")
        if to.exists() or to.is_symlink():
            continue
        # never through a link, at the file or above it (looked at before anything is resolved: rsync made none here,
        # and one found is left, as the rest of what came back is not its to decide)
        src = got / rel
        if any(p.is_symlink() for p in (src, *src.parents) if p.is_relative_to(got)) or not src.is_file() \
                or src.stat().st_size > KEPT_BYTES:
            continue
        try:
            json.loads(src.read_text())
        except ValueError:
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_name(f".{to.name}.{os.getpid()}")
        shutil.copyfile(src, part)
        os.replace(part, to)
        added += 1
    return added


def _fetch(remote: Remote, run: str, output: Path) -> dict:
    from .manifests import Registry
    from .ir import GraphError, compile_graph
    mine = json.loads(record(run).read_text()) if record(run).exists() else {}
    if mine.get("host") != remote.host.name or not isinstance(mine.get("graph_doc"), dict):
        raise RemoteError(f"this machine did not start run {run} on {remote.host.name}: only runs it started there are "
                          "imported (their graph and inputs are its own record)")
    registry = Registry.load(*[r for r in [REPO / "nodes", *(REPO / n for n in remote.nodes)] if r.exists()])
    # each input at the absolute path the run was started with (a URI relative to the graph file would otherwise be
    # read relative to wherever fetch runs: code review of #46)
    doc = json.loads(json.dumps(mine["graph_doc"]))
    for name, path in (mine.get("inputs") or {}).items():
        if name in doc.get("inputs", {}):
            doc["inputs"][name]["uri"] = Path(path).as_uri()
    mine = {**mine, "graph_doc": doc}
    try:
        graph = compile_graph(mine["graph_doc"], registry)
    except GraphError as e:
        raise RemoteError(f"run {run}'s graph no longer compiles here: {'; '.join(e.problems)}")
    dump = checked(remote.call("dump", run, timeout=3600), run, graph)
    store = Store(home())
    stage = store.root / "tmp" / f"{os.getpid()}-fetch-{uuid.uuid4().hex}"   # named for this process (Store.__init__)
    stage.mkdir(parents=True)
    got = stage / "got"
    try:
        # every type claimed for each object (each the graph's for its output: checked), so an object two outputs name
        # is checked against both, never only the one claimed last (security review of #46)
        objects: dict[str, set[str]] = {}
        for t in dump["tasks"].values():
            for a in t["outputs"].values():
                objects.setdefault(store.object_dir(a["shape"], a["hash"]).relative_to(store.root).as_posix(), set()).add(a["type"])
        wanted = ([o for o in objects if not (store.root / o).exists()] + list(dump["logs"].values())
                  + [k for k in dump["kept"]
                     if not (store.root / "kept-from" / remote.host.name / Path(k).relative_to("kept")).exists()])
        if dump["run"]["status"] == "succeeded" and (output / "manifest.json").exists() and not own_bundle(output, run):
            raise RemoteError(f"{output} already holds a bundle (of another run)")
        got.mkdir()
        if wanted:
            listing = stage / "files.txt"
            listing.write_text("".join(f"{w}\n" for w in wanted))
            remote.rsync("--files-from", str(listing), f"{remote.host.dest}:{remote.home}/", f"{got}/", links=False)
            for d in [got, *(p for p in got.rglob("*") if p.is_dir() and not p.is_symlink())]:
                d.chmod(0o700)   # rsync keeps the host's read-only folders so: they are checked, moved and removed here
        imported = import_run(store, remote.host, run, graph, mine, dump, got, objects)
        keep_replies(store, remote.host.name, dump["kept"], got)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    # the bundle, exported here from the run just imported (its objects checked against their hashes), never one the host
    # kept: that could have been rewritten there after the run (a layer, a licence mode), and is what the annotator reads
    bundle, problem = None, None
    if dump["run"]["status"] == "succeeded":
        from . import export as export_mod
        from .scheduler import Coordinator
        # exported beside it, then put in its place: a fetch again to the same folder (bundles/RUN by default) replaces
        # the bundle an earlier fetch of this run wrote there (code review of #46)
        fresh = output.parent / f".{output.name}.{os.getpid()}"
        shutil.rmtree(fresh, ignore_errors=True)
        try:
            export_mod.bundle(Coordinator(store, registry, []), run, fresh)
            if own_bundle(output, run):
                shutil.rmtree(output)
            os.replace(fresh, output)
            bundle = str(output)
        except SystemExit as e:   # export's own refusals (unrelated writers of a layer, no decode node)
            problem = str(e)
        finally:
            shutil.rmtree(fresh, ignore_errors=True)
    return {"run": run, "host": remote.host.name, "path": bundle, "bundle_problem": problem, **imported}


def own_bundle(folder: Path, run: str) -> bool:
    """Whether `folder` holds a bundle exported from this run (by an earlier fetch): one a fetch may replace."""
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and isinstance(manifest.get("pipeline"), dict) \
        and manifest["pipeline"].get("source") == f"perception run {run}"


def _objects(store: Store, objects: dict[str, set[str]], got: Path) -> int:
    """Each object the run's outputs name (its folder in the store -> every artifact type claimed for it), checked
    against its hash here (as Store.publish computes it) and against each type claimed for it (as every commit checks an
    output: scheduler._publish), one this store has already too, and moved into the store unless it is there already. One that is missing, does not hash to its name, or is not what its
    type says refuses the import."""
    brought = 0
    for rel in objects:
        final = store.root / rel
        shape, h = ("tree" if rel.startswith("trees/") else "file"), Path(rel).name
        if final.exists():   # this store's own (checked against its hash when published here): its type still checked
            src = final
        else:
            src = _within(got, rel)
        if not src.is_dir() or special_files(src):
            raise RemoteError(f"{rel}: missing there, or holds a link or a special file")
        if shape == "file":
            files = list(src.iterdir())
            if len(files) != 1 or not files[0].is_file() or sha256_file(files[0]) != h:
                raise RemoteError(f"{rel} is not the file its hash names")
            # named as a step names a file it writes: the name is the host's word, and goes wherever the result does
            # (to the step that reads it, to another machine the run is carried on at)
            if src is not final and not OUTPUT_NAME.match(files[0].name):
                raise RemoteError(f"{rel} holds a file whose name is not one a step gives its output")
        elif sha256_tree(src) != h:
            raise RemoteError(f"{rel} is not the folder its hash names")
        readable = src if shape == "tree" else next(src.iterdir())
        for type_id in sorted(objects[rel]):
            if artifacts.get(type_id).shape != shape:
                raise RemoteError(f"{rel} is not a {type_id} (a {shape})")
            if problems := artifacts.get(type_id).validate(readable):
                raise RemoteError(f"{rel} is not a {type_id}: {'; '.join(problems[:3])}")
    for rel in objects:   # only once every one has been checked: a refused import leaves this store as it was
        final = store.root / rel
        if final.exists():
            continue
        src = _within(got, rel)
        final.parent.mkdir(parents=True, exist_ok=True)
        _read_only(src)
        os.replace(src, final)
        brought += 1
    return brought


def _artifact(store: Store, a: dict) -> Artifact:
    folder = store.object_dir(a["shape"], a["hash"])
    return Artifact(a["hash"], a["shape"], a["type"], folder if a["shape"] == "tree" else next(folder.iterdir()))


def _here(usage: dict, host: Host) -> str:
    """Where a result was made, as this machine names it: a step the coordinator there ran on its own machine (native,
    self) ran on HOST, which is `ssh-HOST:...` here; the run says it was coordinated there too."""
    ran = usage.get("ran_on")
    if isinstance(ran, dict) and isinstance(ran.get("place"), str) and PLACE.match(ran["place"]) \
            and ran["place"].split(":")[0] in ("native", "self"):
        usage = {**usage, "ran_on": {**ran, "place": f"ssh-{host.name}:{ran['place'].split(':', 1)[1]}",
                                     "title": f"{host.name} (SSH)", "coordinator": host.name}}
    return dumps(usage)


def expected_keys(coord, host: Host, node, inputs: dict[str, Artifact]) -> set[str]:
    """The cache keys this machine computes for the node run on HOST with these inputs: one per runner of its that the
    coordinator there could have used (its own machine's: native or self), each with the node's identity on HOST's
    platform (Backend.identity, as SshBackend gives it: the code this machine sent, never the machine)."""
    from .backends.remote import SshBackend
    from .scheduler import Placement
    keys = set()
    for r in node.manifest.runners:
        if r.kind in ("native", "self"):
            keys.add(coord.cache_key(node, Placement(SshBackend(host, runner_kind=r.kind), r), inputs))
    return keys


def import_run(store: Store, host: Host, run_id: str, graph: Graph, mine: dict, dump: dict, got: Path,
               objects: dict[str, set[str]]) -> dict:
    """The run, its tasks and events, and the cache rows of the results whose keys this machine computes, into this
    store (the comment above). A run of this id that this store has and did not import from HOST is another run:
    refused."""
    from .scheduler import Coordinator
    local = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    imported_from = store.db.execute("SELECT 1 FROM events WHERE run_id=? AND kind='run.imported' AND message LIKE ?",
                                     (run_id, f"from {host.name}:%")).fetchone()
    if local and not imported_from:
        raise RemoteError(f"this machine's store has another run {run_id}: not imported over it")
    coord = Coordinator(store, graph_registry(graph), [])
    # the graph's inputs as this machine has them: the run's input rows, and what each node's key is computed from;
    # checked before anything moves into this store, so a refused import changes nothing (code review of #46). Hashed,
    # not published: a json.v1 input is published below only once the import goes ahead
    for name in graph.spec.inputs:
        path = graph.input_path(name)
        if not path.exists() or artifacts.sha256_file(path) != (mine.get("input_sha256") or {}).get(name):
            raise RemoteError(f"run {run_id}'s inputs here are not the ones it was started with (changed since?): not imported")
    brought = _objects(store, objects, got)
    sources = {name: coord._graph_input(graph, name) for name in graph.spec.inputs}
    made: dict[str, dict[str, Artifact]] = {}
    verified: dict[str, str] = {}
    refused = 0
    # the steps the run was given as done (a run carried on there): this machine's own results, from its record. The
    # host must account for each as it was given, and no more is taken from it for them: not where they ran, not a key
    seeded = mine.get("seeded") or {}
    for node_id, given in seeded.items():
        t = dump["tasks"].get(node_id) or {}
        want = {k: {f: a[f] for f in ("hash", "shape", "type")} for k, a in given["outputs"].items()}
        if t.get("state") != "succeeded" or t["outputs"] != want:
            raise RemoteError(f"{node_id}: the host's account of a step run {run_id} was given as done is not what it was given")
    for node_id, node in graph.nodes.items():   # in order: a node's inputs are its upstream's outputs, checked first
        t = dump["tasks"][node_id]
        if t["state"] not in ("succeeded", "cached"):
            continue
        made[node_id] = {k: _artifact(store, a) for k, a in t["outputs"].items()}
        if node_id in seeded:
            continue
        inputs = {}
        for name, ref in node.inputs.items():
            if ref.node is None:
                inputs[name] = sources[ref.name]
            elif ref.node in made:
                inputs[name] = made[ref.node][ref.name]
        # never a result it says holds another machine's replies (a step carried on from replies that came back with an
        # earlier run: usage.replies_from): that machine's word, no cache entry here, as the scheduler makes none
        if len(inputs) == len(node.inputs) and not t["usage"].get("replies_from") \
                and t["cache_key"] in expected_keys(coord, host, node, inputs):
            verified[node_id] = t["cache_key"]
        else:
            refused += 1
    r = dump["run"]
    tasks_in, kept, added = 0, 0, 0
    # the attempt each task had when an import last wrote it: one this store has moved on from since (a rerun here) is
    # this store's own result, and a later fetch leaves it, and the run's status and spend, as they are (review of #46)
    last = mine.get("imported_attempts") or {}
    rerun_here = {n for n, t in ((n, store.db.execute("SELECT attempt FROM tasks WHERE run_id=? AND node_id=?", (run_id, n)).fetchone())
                                 for n in dump["tasks"]) if t is not None and local and last.get(n) != t["attempt"]}
    imported_attempts = dict(last)
    with store.tx() as db:
        # a run carried on here (`continue`) is this store's own from then on: its steps not yet started still have
        # the attempt an import gave them, and a fetch of the run as it ended on the host would end them, and the run,
        # again (review of #67). Read in the transaction that writes: a continue beside this is before it or after.
        # (The run's own column, which only `continue` here sets: never an event, which a host's run brings its own of)
        own = bool(local and db.execute("SELECT continued_here FROM runs WHERE id=?", (run_id,)).fetchone()["continued_here"])
        if own:
            rerun_here = set(dump["tasks"])
        if not local:
            db.execute("INSERT INTO runs (id, pipeline, graph, graph_path, inputs, status, created_at, finished_at, max_cost_usd, spent_usd, allow_uploads) "
                       "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (run_id, graph.spec.pipeline, dumps(mine["graph_doc"]), mine.get("graph") or None,
                        dumps({k: a.to_json() for k, a in sources.items()}), r["status"], r["created_at"], r["finished_at"],
                        # the cap this machine gave the run (its record's graph), never the host's word for it: the
                        # run carried on here (continue, rerun) spends under it
                        graph.spec.policy.max_cost_usd, r["spent_usd"], 1))
        elif not rerun_here:
            db.execute("UPDATE runs SET status=?, finished_at=?, spent_usd=? WHERE id=?", (r["status"], r["finished_at"], r["spent_usd"], run_id))
        for node_id, t in dump["tasks"].items():
            if node_id in rerun_here:
                continue
            now = db.execute("SELECT * FROM tasks WHERE run_id=? AND node_id=?", (run_id, node_id)).fetchone()
            outputs = dumps({k: a.to_json() for k, a in made[node_id].items()}) if node_id in made else None
            key = verified.get(node_id)
            if now and (now["state"], now["cache_key"], now["outputs"]) == (t["state"], key, outputs):
                imported_attempts[node_id] = now["attempt"]
                continue   # imported before, unchanged
            # an attempt number of this store's own: one past the last it has for this node (none: the first)
            attempt = (now["attempt"] if now else 0) + 1 if t["attempt"] else (now["attempt"] if now else 0)
            imported_attempts[node_id] = attempt
            runner = t["runner"]
            if runner and runner.split(":")[0] in ("native", "self"):
                runner = f"ssh-{host.name}:{runner.split(':', 1)[1]}"
            row = (t["state"], attempt, attempt or 1, key, runner, t["started_at"], t["finished_at"], t["error_code"],
                   t["error"], t["cost_usd"], _here(t["usage"], host), outputs, t["gpu"], t["gpu_vram_gb"])
            if node_id in seeded:   # as the run it carries on had it: where it ran, when, and its key there; no charge
                g = seeded[node_id]
                row = (g["state"], attempt, attempt or 1, g["cache_key"], g["runner"], g["started_at"], g["finished_at"], None,
                       None, 0.0, g["usage"], outputs, None, 0)
            if now:
                db.execute("UPDATE tasks SET state=?, attempt=?, first_attempt=?, cache_key=?, runner=?, started_at=?, finished_at=?, "
                           "error_code=?, error=?, cost_usd=?, usage=?, outputs=?, gpu=?, gpu_vram_gb=?, lease_owner=NULL, "
                           "lease_expires=NULL, handle=NULL, not_before=NULL WHERE run_id=? AND node_id=?", (*row, run_id, node_id))
            else:
                db.execute("INSERT INTO tasks (state, attempt, first_attempt, cache_key, runner, started_at, finished_at, error_code, "
                           "error, cost_usd, usage, outputs, gpu, gpu_vram_gb, run_id, node_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (*row, run_id, node_id))
            tasks_in += 1
            log = dump["logs"].get(node_id)
            if attempt and log:
                src = _within(got, log)
                if src.is_file() and not src.is_symlink():
                    folder = store.root / "work" / run_id / node_id / str(attempt)
                    folder.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, folder / "log.txt")
        # a cache row for each result whose key this machine computed, never over this store's own
        for node_id, key in verified.items():
            if db.execute("SELECT 1 FROM cache WHERE key=?", (key,)).fetchone():
                kept += 1
                continue
            t = dump["tasks"][node_id]
            db.execute("INSERT INTO cache VALUES (?,?,?,?,?)", (key, graph.nodes[node_id].manifest.ref,
                                                                 dumps({k: a.to_json() for k, a in made[node_id].items()}),
                                                                 _here(t["usage"], host), time.time()))
            added += 1
        for a in (a for outs in made.values() for a in outs.values()):
            size = sum(p.stat().st_size for p in store.object_dir(a.shape, a.hash).rglob("*") if p.is_file())
            db.execute("INSERT OR IGNORE INTO artifacts VALUES (?,?,?,?,?)", (a.hash, a.shape, a.type, size, time.time()))
        after = mine.get("imported_events", 0)
        for e in dump["events"]:
            # (nor its events, once the run is this store's own: what the host did with it since is another
            # execution's, and a `continue` still following the run here would say it as this one's)
            if e["id"] > after and not own:
                db.execute("INSERT INTO events (run_id, node_id, at, kind, message) VALUES (?,?,?,?,?)",
                           (run_id, e["node_id"], e["at"], e["kind"], e["message"]))
                after = e["id"]
        db.execute("INSERT INTO events (run_id, node_id, at, kind, message) VALUES (?,?,?,?,?)",
                   (run_id, None, time.time(), "run.imported",
                    f"from {host.name}: {tasks_in} tasks, {added} cache rows ({kept} this machine had kept, {refused} refused: "
                    f"keys this machine does not compute), {brought} objects"))
    # the record as it was written at the start (its graph as started: what a later start is compared with), and how far
    # imports have gone
    kept_record = json.loads(record(run_id).read_text())
    record(run_id).write_text(json.dumps({**kept_record, "imported_events": after, "imported_attempts": imported_attempts,
                                          "started_since_import": False}))
    return {"tasks": tasks_in, "tasks_kept": len(rerun_here), "cache_added": added, "cache_kept": kept,
            "cache_refused": refused, "objects": brought}


def graph_registry(graph: Graph):
    """A registry of the graph's own manifests (what cache_key and _graph_input need of one)."""
    class Of:
        def get(self, ref):
            return next(n.manifest for n in graph.nodes.values() if n.manifest.ref == ref)
    return Of()
