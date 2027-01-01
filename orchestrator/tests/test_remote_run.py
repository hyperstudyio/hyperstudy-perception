"""A whole run coordinated on another machine (remote_run.py, remote_coordinator.py), against a stand-in for ssh that
runs each command on this machine, in a separate home (the "host") and with an empty environment, as ssh gives a remote
command: nothing of this process's environment (its keys above all) reaches the host but what is sent. Everything else
is real: the listed copy of the pipeline, rsync, the orchestrator run from that copy there, the detached coordinator, the
nodes it runs, and the import here."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from perception import cli, remote_run
from perception.backends.base import Capabilities, this_platform
from perception.backends.native import SelfBackend
from perception.backends.remote import SshBackend
from perception.hosts import Host, Hosts
from perception.ir import compile_graph
from perception.manifests import Registry
from perception.plan import plan as make_plan
from perception.scheduler import Coordinator
from perception.store import Store

NODES = Path(__file__).parent / "nodes"
KEY = "sk-test-" + "9f3c1d7e" * 4   # a stand-in key: what must never be found where it does not belong
ALL_KINDS = ["video", "audio", "frames", "faces", "transcript", "embeddings"]

# ssh [-o OPTION]... DEST COMMAND, run here in the host's home with nothing of this environment but PATH. Each command
# line is recorded (argv.log); stdin is recorded only for a start (start.stdin, outside the folders searched for the key)
FAKE_SSH = r"""#!/bin/sh
while [ $# -gt 0 ]; do case "$1" in -o|-l|-p|-i) shift 2;; -*) shift;; *) break;; esac; done
shift
printf '%s\n' "$*" >> "$FAKE_HOST/argv.log"
if [ -e "$FAKE_HOST/unreachable" ]; then echo "ssh: connect to host lab: Network is unreachable" >&2; exit 255; fi
case "$*" in
  *"remote_coordinator start"*)
    tee -a "$FAKE_RECORD/start.stdin" | env -i HOME="$FAKE_HOST/home" PATH="$PATH" /bin/sh -c "cd \"\$HOME\" && $*"; exit $?;;
esac
cd "$FAKE_HOST/home" && exec env -i HOME="$FAKE_HOST/home" PATH="$PATH" /bin/sh -c "$*"
"""


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A host `lab` (its home is tmp_path/host/home), this machine's store in tmp_path/mac, and TEST_API_KEY set here."""
    fake = tmp_path / "host"
    (fake / "home").mkdir(parents=True)
    record = tmp_path.parent / f"{tmp_path.name}-record"   # outside tmp_path: the searches for the key skip it
    record.mkdir()
    ssh = tmp_path / "ssh"
    ssh.write_text(FAKE_SSH)
    ssh.chmod(0o755)
    monkeypatch.setenv("PERCEPTION_SSH", str(ssh))
    monkeypatch.setenv("FAKE_HOST", str(fake))
    monkeypatch.setenv("FAKE_RECORD", str(record))
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "mac"))
    monkeypatch.setenv("TEST_API_KEY", KEY)
    # the host's Python: this interpreter (it has the orchestrator's dependencies), not an environment made there
    monkeypatch.setattr(remote_run.Remote, "interpreter", property(lambda self: sys.executable))
    real_init = remote_run.Remote.__init__
    monkeypatch.setattr(remote_run.Remote, "__init__",
                        lambda self, host, nodes=None, python=sys.executable: real_init(self, host, nodes, python))
    caps = Capabilities(platform=this_platform(), cpu_cores=8, memory_gb=32, accelerators={"cpu"}, vram_gb=0,
                        tools={"uv": None, "ffmpeg": None, "ffprobe": None})
    host = Host("lab", "lab", str(fake / "home" / ".cache" / "hp"), caps, time.time())
    Hosts(tmp_path / "mac").save({"lab": host})
    return fake


def keys_on(tmp_path):
    Hosts(tmp_path / "mac").allow_keys("lab", True)


def graph_file(tmp_path, nodes, **policy) -> Path:
    seed = tmp_path / "seed.json"
    seed.write_text('{"value": 0}')
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"seed": {"type": "json.v1", "uri": str(seed)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ALL_KINDS, "retries": 1, **policy},
           "nodes": nodes}
    path = tmp_path / "graph.yaml"
    path.write_text(json.dumps(doc))
    return path


def work(node_id, a="$inputs.seed", **config):
    return {"id": node_id, "uses": "test.work@1.0.0", "inputs": {"a": a}, "config": config}


def keyed(node_id, a, rec):
    return {"id": node_id, "uses": "test.keyed@1.0.0", "inputs": {"a": a}, "config": {"record_dir": rec}}


def perception(capsys, *argv) -> tuple[int, list[dict]]:
    """The CLI with --json and this repository's test nodes: its exit code and what it printed."""
    code = cli.main(["--json", "--nodes", str(NODES), *argv])
    return code, [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def of(lines, type_):
    return [x for x in lines if x["type"] == type_]


def host_root(fake) -> Path:
    return fake / "home" / ".cache" / "hp"


def executions(rec: Path, node: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(rec.glob(f"{node}-*")) if not p.name.endswith(".end")]


def wait_for(check, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.1)
    return False


def starts(tmp_path) -> list[dict]:
    """What each start was sent on stdin, in order (the stand-in records them one after another)."""
    text, out, at = (tmp_path.parent / f"{tmp_path.name}-record" / "start.stdin").read_text(), [], 0
    while at < len(text):
        doc, at = json.JSONDecoder().raw_decode(text, at)
        out.append(doc)
    return out


def files_holding(folder: Path, text: str) -> list[Path]:
    needle = text.encode()
    return [p for p in folder.rglob("*") if p.is_file() and not p.is_symlink() and needle in p.read_bytes()]


# --- a run there ---------------------------------------------------------------------------------------------------

def test_a_run_coordinated_on_a_host_runs_there_detached_and_is_fetched_into_this_store(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, add=10)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    assert of(out, "remote_started")[0]["started"] is True
    assert of(out, "run.finished")[0]["status"] == "succeeded"
    kinds = [e["kind"] for e in of(out, "event")]
    assert kinds[0] == "run.created" and kinds[-1] == "run.succeeded" and kinds.count("task.succeeded") == 2

    root = host_root(lab)
    copies = list((root / "pipelines").iterdir())
    assert len(copies) == 1 and (copies[0] / ".complete").exists()
    listed = json.loads((copies[0] / "RELEASE.json").read_text())
    assert "nodes/core/decode/manifest.yaml" in listed["files"] and "orchestrator/tests/nodes/work/node.py" in listed["files"]
    assert not any(f.startswith(("pipeline/", "docs/", "orchestrator/tests/test_")) for f in listed["files"])
    assert not (Path(tmp_path / "mac") / "work" / run_id).exists()   # nothing ran here

    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0, out
    fetched = of(out, "fetched")[0]
    assert (fetched["tasks"], fetched["cache_added"], fetched["cache_kept"]) == (2, 2, 0)
    store = Store(tmp_path / "mac")
    tasks = {t["node_id"]: t for t in store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    assert {n: (t["state"], t["attempt"], t["runner"]) for n, t in tasks.items()} == \
        {"a": ("succeeded", 1, "ssh-lab:cpu"), "b": ("succeeded", 1, "ssh-lab:cpu")}
    b = json.loads(tasks["b"]["outputs"])["out"]
    assert json.loads(Path(b["path"]).read_text()) == {"value": 11}
    assert Path(b["path"]).is_relative_to(store.root)                 # this store's object, checked against its hash
    ran_on = json.loads(tasks["a"]["usage"])["ran_on"]
    assert (ran_on["place"], ran_on["title"], ran_on["coordinator"]) == ("ssh-lab:cpu", "lab (SSH)", "lab")
    assert (store.root / "work" / run_id / "a" / "1" / "log.txt").exists()
    run = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    assert run["status"] == "succeeded"
    assert json.loads(run["inputs"])["seed"]["hash"] == hashlib.sha256(b'{"value": 0}').hexdigest()
    # the status and logs commands read it as one of this store's runs
    code, out = perception(capsys, "status", run_id)
    assert code == 0 and of(out, "status")[0]["tasks"][0]["ran_on"]["place"] == "ssh-lab:cpu"
    code, out = perception(capsys, "artifacts", run_id)
    assert {a["node"]: a["hash"] for a in of(out, "artifacts")[0]["artifacts"]}["b"] == b["hash"]


def test_the_replies_a_runs_steps_kept_there_come_back_with_it_even_when_it_failed(tmp_path, lab, capsys):
    """A step keeps each reply it paid for in its run's folder of the store it runs beside (its request's keep_dir). A
    run that failed there is imported with them, apart from this store's own (kept-from/HOST), and carried on here its
    step asks for none again. Its result then says whose replies it holds, and is no cache entry of this machine's.
    Only a reply's own file is brought: a name that is not one, a link, a folder of another run or of no node of this
    one stay there."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec),
                                  work("b", "$nodes.a.out", record_dir=rec, ask="q", fail="input", fail_until=1)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    root = host_root(lab) / "coordinator"   # the store its coordinator keeps there
    [request] = [json.loads(p.read_text()) for p in lab.rglob("request.json") if p.parent.parent.name == "b"]
    assert request["keep_dir"] == str(root / "kept" / run_id / "b") and request["kept_from"] == []
    folder = root / "kept" / run_id / "b"
    [paid] = [p.name for p in folder.iterdir()]
    assert json.loads((folder / paid).read_text()) == {"reply": {"value": 100}}
    assert json.loads((Path(rec) / "b-1.asked").read_text()) is True
    other = "cd" * 32 + ".json"
    (folder / "notes.json").write_text("{}")
    (folder / other).symlink_to(folder / paid)
    for elsewhere in (root / "kept" / run_id / "nobody", root / "kept" / "another-run" / "b"):
        elsewhere.mkdir(parents=True)
        (elsewhere / paid).write_text('{"reply":1}')
    # the host's word for the run's cap is not taken: carried on here, the run spends under the cap it was given here
    given = Store(root).db.execute("SELECT max_cost_usd FROM runs WHERE id=?", (run_id,)).fetchone()[0]
    Store(root).db.execute("UPDATE runs SET max_cost_usd=9999 WHERE id=?", (run_id,))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert not of(out, "error"), out
    mac = tmp_path / "mac"
    assert Store(mac).db.execute("SELECT max_cost_usd FROM runs WHERE id=?", (run_id,)).fetchone()[0] == given != 9999
    assert not (mac / "kept").exists()
    assert sorted(p.relative_to(mac / "kept-from").as_posix() for p in (mac / "kept-from").rglob("*") if not p.is_dir()) == \
        [f"lab/{run_id}/b/{paid}"]
    store = Store(mac)
    assert store.db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()["status"] == "failed"

    # carried on here: b alone runs (a's result came with the run), and uses the reply the host paid for
    code, out = perception(capsys, "rerun", run_id, "--from", "b")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    assert json.loads((Path(rec) / "b-2.asked").read_text()) is False and len(executions(Path(rec), "a")) == 1
    tasks = {t["node_id"]: t for t in Store(mac).db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    assert json.loads(Path(json.loads(tasks["b"]["outputs"])["out"]["path"]).read_text()) == {"value": 102}
    usage = json.loads(tasks["b"]["usage"])
    assert usage["replies_from"] == ["lab"] and usage["ran_on"]["replies_from"] == ["lab"]
    assert Store(mac).db.execute("SELECT 1 FROM cache WHERE key=?", (tasks["b"]["cache_key"],)).fetchone() is None
    assert not list((mac / "kept" / run_id / "b").glob("*.json"))   # nothing of its own was paid for

    # run again whatever is cached: whatever was kept too, so it asks (and keeps its own reply, for its own attempts)
    code, out = perception(capsys, "rerun", run_id, "--from", "b", "--no-cache")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    assert json.loads((Path(rec) / "b-3.asked").read_text()) is True
    assert not (mac / "kept-from" / "lab" / run_id / "b").exists() and len(list((mac / "kept" / run_id / "b").glob("*.json"))) == 1
    task = Store(mac).db.execute("SELECT usage, cache_key FROM tasks WHERE run_id=? AND node_id='b'", (run_id,)).fetchone()
    assert "replies_from" not in json.loads(task["usage"])
    assert Store(mac).db.execute("SELECT 1 FROM cache WHERE key=?", (task["cache_key"],)).fetchone()   # this machine's own


def test_a_kept_reply_that_came_back_as_a_link_is_left_and_the_rest_are_kept(tmp_path):
    """Review of #66: looked at before anything is resolved, so a link (rsync makes none here) is skipped, at the file
    or above it, and neither fails the import nor is read through."""
    store, got = Store(tmp_path / "mac"), tmp_path / "got"
    names = [c * 64 + ".json" for c in "abcd"]
    (got / "kept" / "r" / "a").mkdir(parents=True)
    (tmp_path / "outside.json").write_text('{"reply":"outside"}')
    (got / "kept" / "r" / "a" / names[0]).write_text('{"reply":1}')
    (got / "kept" / "r" / "a" / names[1]).symlink_to(tmp_path / "outside.json")
    (got / "kept" / "r" / "a" / names[2]).symlink_to(got / "kept" / "r" / "a" / names[0])
    (got / "kept" / "r" / "b").symlink_to(got / "kept" / "r" / "a")
    rels = [f"kept/r/a/{n}" for n in names[:3]] + [f"kept/r/b/{names[0]}", f"kept/r/a/{names[3]}"]
    assert remote_run.keep_replies(store, "lab", rels, got) == 1
    assert [p.name for p in (tmp_path / "mac" / "kept-from").rglob("*.json")] == [names[0]]


def test_a_run_that_failed_there_is_carried_on_there_in_a_new_run_given_its_finished_steps(tmp_path, lab, capsys):
    """`remote continue HOST RUN`: a new run there of the graph RUN had, given RUN's finished steps as done. Only the
    results a step still to run reads are sent; the replies kept for those steps go too, so nothing is paid for again.
    Imported, the finished steps are this machine's own record of them, never the host's account."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("side", record_dir=rec, add=7),
                                  work("b", "$nodes.a.out", record_dir=rec, ask="q", fail_unless=str(tmp_path / "mended")),
                                  work("c", "$nodes.b.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    first = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    code, out = perception(capsys, "remote", "fetch", "lab", first)
    assert not of(out, "error"), out
    mac = tmp_path / "mac"
    was = {t["node_id"]: dict(t) for t in Store(mac).db.execute("SELECT * FROM tasks WHERE run_id=?", (first,))}
    assert {n: t["state"] for n, t in was.items()} == {"a": "succeeded", "side": "succeeded", "b": "failed", "c": "canceled"}

    (tmp_path / "mended").write_text("")   # what failed it is put right
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads", "--dry-run")
    [plan] = of(out, "remote_plan")
    assert code == 0 and plan["continues"] == first and {n["id"] for n in plan["nodes"] if n.get("done")} == {"a", "side"}
    assert not list((host_root(lab) / "coordinator" / "remote").glob(f"{plan['run']}*"))   # nothing sent

    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    run = of(out, "run.created")[0]["run"]
    assert run != first
    # the finished steps did not run again, and b asked for nothing: the reply its first run kept there was given it
    assert len(executions(Path(rec), "a")) == 1 and len(executions(Path(rec), "side")) == 1
    assert json.loads((Path(rec) / "b-1.asked").read_text()) is False
    there = Store(host_root(lab) / "coordinator")
    rows = {t["node_id"]: dict(t) for t in there.db.execute("SELECT * FROM tasks WHERE run_id=?", (run,))}
    assert {n: t["state"] for n, t in rows.items()} == dict.fromkeys(["a", "side", "b", "c"], "succeeded")
    assert rows["a"]["attempt"] == 0 and rows["b"]["attempt"] == 1
    # only what a step still to run reads was sent: a's result, not side's
    sent = (lab / "argv.log").read_text()
    a_hash, side_hash = (json.loads(was[n]["outputs"])["out"]["hash"] for n in ("a", "side"))
    assert f"{run}-remote-a-out" in sent and f"{run}-remote-side-out" not in sent
    # the reply came back with the first run, so it is the host's word there too: b's result says so, cached nowhere
    assert json.loads(rows["b"]["usage"])["replies_from"] == ["lab"]
    assert there.db.execute("SELECT 1 FROM cache WHERE key=?", (rows["b"]["cache_key"],)).fetchone() is None

    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert code == 0 and not of(out, "error"), out
    got = {t["node_id"]: dict(t) for t in Store(mac).db.execute("SELECT * FROM tasks WHERE run_id=?", (run,))}
    assert {n: t["state"] for n, t in got.items()} == dict.fromkeys(["a", "side", "b", "c"], "succeeded")
    for n in ("a", "side"):   # as the first run had them: where and when they ran, their key, and no charge here
        assert {k: got[n][k] for k in ("runner", "usage", "outputs", "cache_key", "started_at", "finished_at")} == \
               {k: was[n][k] for k in ("runner", "usage", "outputs", "cache_key", "started_at", "finished_at")}
        assert got[n]["cost_usd"] == 0
    assert json.loads(Path(json.loads(got["c"]["outputs"])["out"]["path"]).read_text()) == {"value": 103}
    assert Store(mac).db.execute("SELECT 1 FROM cache WHERE key=?", (got["b"]["cache_key"],)).fetchone() is None
    assert Store(mac).db.execute("SELECT 1 FROM cache WHERE key=?", (got["c"]["cache_key"],)).fetchone()
    assert Store(mac).db.execute("SELECT status FROM runs WHERE id=?", (first,)).fetchone()[0] == "failed"   # as it was

    # a host that accounts for a step it was given as another result is refused
    there.db.execute("UPDATE tasks SET outputs=? WHERE run_id=? AND node_id='a'", (rows["side"]["outputs"], run))
    there.db.commit()
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert code == 1 and "given as done" in of(out, "error")[0]["problems"][0]
    # and a run that finished has nothing to continue
    code, out = perception(capsys, "remote", "continue", "lab", run, "--allow-uploads")
    assert code == 1 and "nothing to continue" in of(out, "error")[0]["problems"][0]


def test_a_host_refuses_steps_given_as_done_that_are_not_the_runs(tmp_path, monkeypatch):
    """The coordinator there checks what a run carried on is given: a step of the graph with what its node makes, every
    step it reads given too, every result a step still to run reads sent, and kept replies only for steps it will run."""
    from perception import remote_coordinator as rc
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "hp" / "coordinator"))
    store = Store(tmp_path / "hp" / "coordinator")
    (tmp_path / "seed.json").write_text("{}")
    doc = {"schema_version": 1, "pipeline": "t", "inputs": {"seed": {"type": "json.v1", "uri": str(tmp_path / "seed.json")}},
           "nodes": [work("a"), work("b", "$nodes.a.out"), work("c", "$nodes.b.out")]}
    graph = compile_graph(doc, Registry.load(NODES))
    out = {"out": {"hash": "ab" * 32, "shape": "file", "type": "json.v1", "filename": "out.json"}}
    for seeds, why in (({"zz": {"outputs": out}}, "not steps of the run"),
                       ({"b": {"outputs": out}}, "not the steps it reads"),
                       ({"a": {"outputs": {}}}, "without what"),
                       ({"a": {"outputs": {"out": {**out["out"], "filename": "../x"}}}}, "not a json.v1"),
                       ({"a": {"outputs": {"out": {**out["out"], "type": "assets.v1"}}}}, "not a json.v1"),
                       ({"a": {"outputs": out}}, "not sent here")):
        with pytest.raises(rc.Refusal, match=why):
            rc.seeded({"seeds": seeds}, graph, store)
    assert rc.seeded({}, graph, store) == {}
    hex64 = "cd" * 32 + ".json"
    for spec, why in (({"kept": {"a": {hex64: "{}"}}}, "not a step this run has to run"),        # given as done
                      ({"kept": {"b": {"notes.json": "{}"}}}, "not one"),
                      ({"kept": {"b": {hex64: "{not json"}}}, "not JSON"),
                      ({"kept_from": {"../x": {"b": {hex64: "{}"}}}}, "not a machine's name")):
        with pytest.raises(rc.Refusal, match=why):
            rc.given_replies(spec, graph, {"a": {}}, store, "r")
    rc.given_replies({"kept": {"b": {hex64: '{"reply":1}'}}, "kept_from": {"lab": {"c": {hex64: '{"reply":2}'}}}}, graph, {"a": {}}, store, "r")
    assert sorted(p.relative_to(store.root).as_posix() for p in store.root.rglob(hex64)) == \
        [f"kept-from/lab/r/c/{hex64}", f"kept/r/b/{hex64}"]


def test_a_run_given_steps_as_done_exists_with_them_done_or_not_at_all(tmp_path):
    """Review of #68: the host made the run, every step pending, and marked the given steps done afterwards: a start
    that stopped in between left a run that, resumed, ran them again (without their keys) and could never be imported.
    The run is made with its given steps done, in the one transaction."""
    reg = Registry.load(NODES)
    coord = Coordinator(Store(tmp_path / "store"), reg, [SelfBackend()])
    doc = json.loads(graph_file(tmp_path, [work("a"), work("b", "$nodes.a.out")]).read_text())
    graph = compile_graph(doc, reg)
    out = {"out": {"hash": "ab" * 32, "shape": "file", "type": "json.v1", "filename": "out.json"}}
    with pytest.raises(TypeError):   # a given step that cannot be recorded: no run is left behind, half made
        coord.create_run(graph, doc, run_id="20270101-000000-aaaaaa", given={"a": {"outputs": object(), "usage": {}, "runner": "x"}})
    assert coord.store.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
    assert coord.store.db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 0
    run = coord.create_run(graph, doc, run_id="20270101-000000-aaaaaa", given={"a": {"outputs": out, "usage": {}, "runner": "lab:cuda"}})
    tasks = {t["node_id"]: t for t in coord.store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run,))}
    assert (tasks["a"]["state"], json.loads(tasks["a"]["outputs"]), tasks["b"]["state"]) == ("succeeded", out, "pending")
    assert [(e["node_id"], e["kind"]) for e in coord.store.events(run)] == [(None, "run.created"), ("a", "task.given")]


def test_a_result_file_with_a_name_no_step_gives_is_not_imported_and_no_name_is_run_as_a_command(tmp_path, lab, capsys, monkeypatch):
    """Security review of `remote continue`: a result's file name is the host's word, and went into the command that
    checks an object sent on to another host. A name that is not one a step gives its output is refused at import; and
    the command quotes whatever name it is given."""
    graph = graph_file(tmp_path, [work("a", record_dir=str(tmp_path / "rec"))])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run = of(out, "run.created")[0]["run"]
    there = Store(host_root(lab) / "coordinator")
    a = json.loads(there.db.execute("SELECT outputs FROM tasks WHERE run_id=?", (run,)).fetchone()[0])["out"]
    obj = Path(a["path"])
    obj.parent.chmod(0o700)
    obj.rename(obj.parent / "$(touch pwned).json")
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert code == 1 and "not one a step gives" in of(out, "error")[0]["problems"][0]
    # and the check there of a file sent: its name is an argument, never part of the script
    scripts = []
    remote = remote_run.Remote(Hosts(tmp_path / "mac").load()["lab"])
    real = remote.sh
    monkeypatch.setattr(remote, "sh", lambda script, *a, **k: (scripts.append(script), real(script, *a, **k))[1])
    odd = tmp_path / '$(touch pwned) "x".json'
    odd.write_text("{}")
    with pytest.raises(remote_run.RemoteError):   # sent under another hash than its own: the check there refuses it
        remote.send_input(odd, "ab" * 32, run, "odd")
    assert not list(tmp_path.rglob("pwned")) and not list(lab.rglob("pwned"))
    assert any("'$(touch pwned) \"x\".json'" in s for s in scripts)


def test_a_folder_a_finished_step_made_is_sent_to_the_run_that_carries_it_on(tmp_path, lab, capsys):
    """A result that is a folder (frames, crops) goes as one, and is filed there under the hash the store there computes
    for it: the step that reads it finds every file."""
    graph = graph_file(tmp_path, [{"id": "t", "uses": "test.tree@1.0.0", "inputs": {"a": "$inputs.seed"}},
                                  {"id": "r", "uses": "test.reads-tree@1.0.0", "inputs": {"assets": "$nodes.t.assets"},
                                   "config": {"fail_unless": str(tmp_path / "mended")}}])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    run = of(out, "run.created")[0]["run"]
    there = Store(host_root(lab) / "coordinator")
    rows = {t["node_id"]: dict(t) for t in there.db.execute("SELECT * FROM tasks WHERE run_id=?", (run,))}
    assert rows["t"]["attempt"] == 0 and rows["r"]["attempt"] == 1
    assert json.loads(Path(json.loads(rows["r"]["outputs"])["out"]["path"]).read_text()) == {"value": 1}
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert code == 0 and not of(out, "error"), out


def test_a_run_that_failed_here_is_carried_on_there(tmp_path, lab, capsys):
    """Mix and match: the finished steps of a run of this machine's own are given to a run on a host, and the reply
    this machine paid for goes with them as its own."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec),
                                  work("b", "$nodes.a.out", record_dir=rec, ask="q", fail_unless=str(tmp_path / "mended")),
                                  work("c", "$nodes.b.out", record_dir=rec)])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    run = of(out, "run.created")[0]["run"]
    assert len(executions(Path(rec), "a")) == 1 and json.loads((Path(rec) / "b-1.asked").read_text()) is False
    there = Store(host_root(lab) / "coordinator")
    b = dict(there.db.execute("SELECT * FROM tasks WHERE run_id=? AND node_id='b'", (run,)).fetchone())
    assert "replies_from" not in json.loads(b["usage"])   # this machine's own reply: the run's own there
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert code == 0 and not of(out, "error"), out
    mac = tmp_path / "mac"
    got = {t["node_id"]: dict(t) for t in Store(mac).db.execute("SELECT * FROM tasks WHERE run_id=?", (run,))}
    assert {n: t["state"] for n, t in got.items()} == dict.fromkeys("abc", "succeeded")
    assert got["a"]["runner"].split(":")[0] in ("native", "self")   # it ran here, and the run says so
    assert json.loads(Path(json.loads(got["c"]["outputs"])["out"]["path"]).read_text()) == {"value": 103}


def test_a_run_with_no_step_finished_is_carried_on_there_with_the_replies_it_paid_for(tmp_path, lab, capsys):
    """Review of #68: the replies went only with a run that had a finished step to give, so a run whose first paid
    step stopped partway (the case this is for) paid for every call again on the host."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("b", record_dir=rec, ask="q", fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed" and json.loads((Path(rec) / "b-1.asked").read_text()) is True
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    assert json.loads((Path(rec) / "b-1.asked").read_text()) is False      # not asked again there


def test_a_finished_step_that_needs_a_key_does_not_stop_the_run_from_going_there(tmp_path, lab, capsys, monkeypatch):
    """Review of #68: the host's check before anything is sent planned every step, and refused the run for the key of
    a step that had finished (its key, rightly, is not sent): the case this is for, a paid step done and a later one
    failed."""
    rec = str(tmp_path / "rec")
    monkeypatch.setenv("TEST_API_KEY", KEY)
    graph = graph_file(tmp_path, [keyed("k", "$inputs.seed", rec), work("b", "$nodes.k.out", record_dir=rec, fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    assert all(s["keys"] == {} for s in starts(tmp_path))       # the finished step's key went nowhere
    assert [e["node"] for e in out if e["type"] == "event" and e["kind"] == "task.started"] == ["b"]


def test_a_run_is_carried_on_once(tmp_path, lab, capsys):
    """Review of #68: nothing said a run had been carried on, so it could be again (there as another run, or here),
    each time with what it had left of its cap to spend and its replies to pay for."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")    # fails there too
    run = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    ran, sent = len(executions(Path(rec), "b")), len(starts(tmp_path))
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 1 and f"was carried on as run {run} on lab" in str(of(out, "error")[0]["problems"]), out
    code, out = perception(capsys, "continue", first)
    assert code == 1 and f"was carried on as run {run}" in str(of(out, "error")[0]["problems"]), out
    code, out = perception(capsys, "rerun", first, "--from", "b")       # nor run again here from a step of it
    assert code == 1 and f"was carried on as run {run}" in str(of(out, "error")[0]["problems"]), out
    code, out = perception(capsys, "continue", first, "--dry-run")
    [plan] = of(out, "plan")
    assert code == 1 and plan["ok"] is False and plan["continued_by"] == run
    assert (len(executions(Path(rec), "b")), len(starts(tmp_path))) == (ran, sent)
    # lost (its pod deleted with it never fetched, or its host says it has no such run): the first is as it was
    mac = Store(tmp_path / "mac")
    path = remote_run.record(run)
    had = json.loads(path.read_text())
    assert remote_run.stands(mac, run)
    for lost in ({"pod": {"deleted": True}}, {"lost": True}):
        path.write_text(json.dumps({**had, **lost}))
        assert not remote_run.stands(mac, run)
        code, out = perception(capsys, "continue", first, "--dry-run")
        assert "continued_by" not in of(out, "plan")[0]
    # and what the lost run was given counts as spent: what it spent there is not known here
    spent = lambda: mac.db.execute("SELECT spent_usd, continued_by FROM runs WHERE id=?", (first,)).fetchone()[:]
    before = spent()
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads", "--dry-run")
    assert spent() == before                                   # a dry run charges nothing
    path.write_text(json.dumps({**had, "lost": True, "graph_doc": {**had["graph_doc"], "policy": {**had["graph_doc"]["policy"], "max_cost_usd": 2.5}},
                                "pod": {"deleted": True, "cost_usd": 0.25}}))
    with mac.tx() as db:
        remote_run.release_lost(mac, db, first, run)
    assert spent() == (pytest.approx(before[0] + 2.75), None)
    assert [e["message"] for e in mac.events(first) if e["kind"] == "run.charged"] == [f"run {run}, which carried this one on, was lost: the $2.75 it was given counts as spent"]
    with mac.tx() as db:
        remote_run.release_lost(mac, db, first, run)           # once
        db.execute("UPDATE runs SET spent_usd=?, continued_by=? WHERE id=?", (before[0], run, first))
    assert spent() == before
    path.write_text(json.dumps(had))
    # the run that carried it on is the one to continue: fetched, and finished here
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert remote_run.stands(mac, run)
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "continue", run)
    assert code == 0 and of(out, "run.finished")[-1]["status"] == "succeeded", out
    assert len(executions(Path(rec), "a")) == 1


def test_a_run_being_carried_on_elsewhere_is_not_carried_on_here_meanwhile(tmp_path, lab, capsys, monkeypatch):
    """Review of #68: the steps and the cap the new run is given are worked out at the start of `remote continue`,
    and that the run is carried on was recorded only once its start was sent (after the video, and a pod). A
    `continue` here in between ran the steps, and the host ran them again under a cap from before that spend."""
    import subprocess
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    (tmp_path / "mended").write_text("")
    real, seen = remote_run.Remote.send_input, {}

    def send_input(self, *args, **kw):
        if "here" not in seen:   # while the new run's inputs are on their way: a continue here, in another process
            asked = subprocess.Popen([sys.executable, "-m", "perception.cli", "--json", "--nodes", str(NODES), "continue", first],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                asked.wait(timeout=3)
                seen["early"] = asked.stdout.read()
            except subprocess.TimeoutExpired:
                pass                # it waits for the start
            seen["here"] = asked
        return real(self, *args, **kw)
    monkeypatch.setattr(remote_run.Remote, "send_input", send_input)
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    run = of(out, "run.created")[0]["run"]
    said, _ = seen["here"].communicate(timeout=60)
    assert "early" not in seen and seen["here"].returncode == 1 and f"was carried on as run {run}" in said, (seen, said)
    assert len(executions(Path(rec), "b")) == 2      # once where it failed, once on the host: never here again


def test_a_run_the_host_refuses_to_start_leaves_the_run_it_was_to_carry_on_as_it_was(tmp_path, lab, capsys, monkeypatch):
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    real = remote_run.Remote.call

    def call(self, action, *args, **kw):
        if action == "start":
            e = remote_run.RemoteError("the host will not start it")
            e.answer = {"ok": False}
            raise e
        return real(self, action, *args, **kw)
    monkeypatch.setattr(remote_run.Remote, "call", call)
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 1 and "will not start it" in str(of(out, "error")[0]["problems"]), out
    mac = Store(tmp_path / "mac")
    assert mac.db.execute("SELECT continued_by FROM runs WHERE id=?", (first,)).fetchone()[0] is None
    monkeypatch.setattr(remote_run.Remote, "call", real)
    (tmp_path / "mended").write_text("")
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out


def test_a_run_whose_step_is_still_held_here_is_not_carried_on_elsewhere(tmp_path, lab, capsys):
    """Review of #68: a canceled run's loop may still hold a step (it has not seen the cancel yet). `continue` here
    is refused then; `remote continue` was not, and the step ran here and there."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail_unless=str(tmp_path / "mended"))])
    code, out = perception(capsys, "run", str(graph))
    first = of(out, "run.created")[0]["run"]
    mac = Store(tmp_path / "mac")
    mac.db.execute("UPDATE tasks SET lease_owner='another', lease_expires=? WHERE run_id=? AND node_id='b'", (time.time() + 60, first))
    mac.db.commit()
    sent = len(starts(tmp_path)) if (tmp_path.parent / f"{tmp_path.name}-record" / "start.stdin").exists() else 0
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 1 and "still held by the process that was running it" in str(of(out, "error")[0]["problems"]), out
    assert not (tmp_path.parent / f"{tmp_path.name}-record" / "start.stdin").exists() or len(starts(tmp_path)) == sent
    mac.db.execute("UPDATE tasks SET lease_owner=NULL, lease_expires=NULL WHERE run_id=?", (first,))
    mac.db.execute("UPDATE runs SET coordinator='another', coordinator_expires=? WHERE id=?", (time.time() + 60, first))
    mac.db.commit()
    code, out = perception(capsys, "remote", "continue", "lab", first, "--allow-uploads")
    assert code == 1 and "still held by the process that was running it" in str(of(out, "error")[0]["problems"]), out


def test_a_kept_reply_the_host_names_anywhere_but_its_runs_folder_is_refused():

    hex64 = "ab" * 32
    graph = SimpleNamespace(nodes={"a": None})
    dump = {"run": {"id": "r", "status": "failed", "created_at": 1.0, "finished_at": 2.0, "max_cost_usd": 0.0, "spent_usd": 0.0},
            "tasks": [{"node_id": "a", "attempt": 1, "state": "failed", "cost_usd": 0.0, "gpu_vram_gb": 0.0}]}
    assert remote_run.checked({**dump, "kept": [f"kept/r/a/{hex64}.json"]}, "r", graph)["kept"] == [f"kept/r/a/{hex64}.json"]
    assert remote_run.checked(dump, "r", graph)["kept"] == []   # a host whose pipeline keeps none
    for spent in (-5.0, float("inf"), float("nan")):   # what it spent counts against the cap when carried on here
        with pytest.raises(remote_run.RemoteError, match="spent_usd"):
            remote_run.checked({**dump, "run": {**dump["run"], "spent_usd": spent}}, "r", graph)
    for bad in (f"kept/other/a/{hex64}.json", f"kept/r/b/{hex64}.json", f"kept/r/a/../a/{hex64}.json", "kept/r/a/notes.json",
                f"objects/{hex64}.json", f"/etc/{hex64}.json", 7):
        with pytest.raises(remote_run.RemoteError, match="kept reply"):
            remote_run.checked({**dump, "kept": [bad]}, "r", graph)


def test_a_fetched_runs_bundle_is_the_one_exported_there_and_this_store_exports_the_same_layers(tmp_path, lab, capsys):
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"not really a video")
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"video": {"type": "video.v1", "uri": str(video)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video", "transcript", "faces"]},
           "nodes": [{"id": "shots", "uses": "test.layer@1.0.0", "inputs": {"video": "$inputs.video"}}]}
    graph = tmp_path / "graph.yaml"
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "bundle"))
    assert code == 0 and of(out, "fetched")[0]["path"] == str(tmp_path / "bundle"), out
    there = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    assert there["video"]["filename"] == "my clip.mp4"                  # the name it has here, not the host's object's
    code, out = perception(capsys, "export", run_id, "--output", str(tmp_path / "here"))
    assert code == 0, out
    here = json.loads((tmp_path / "here" / "manifest.json").read_text())
    assert {k: v["sha256"] for k, v in here["layers"].items()} == {k: v["sha256"] for k, v in there["layers"].items()}
    store = Store(tmp_path / "mac")
    run = store.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    assert json.loads(run["inputs"])["video"]["path"] == str(video)    # the input where it is here


def test_a_run_survives_the_machine_that_started_it_going_away(tmp_path, lab, capsys):
    """--detach returns once it has started; the host is then unreachable from here for a while, and the run ends there
    anyway. `attach` afterwards shows it finished."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec, sleep=2)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    # its input is held there for the run (the host's retention cleanup leaves it), and released when the run ends
    sha = hashlib.sha256(b'{"value": 0}').hexdigest()
    hold = host_root(lab) / "holds" / sha / f"{run_id}-remote-seed"
    assert hold.read_text().strip() == f"coordinator/remote/{run_id}/held"
    assert (host_root(lab) / "coordinator" / "remote" / run_id / "held").is_dir()
    (lab / "unreachable").write_text("")                              # this machine is gone
    assert wait_for(lambda: len(list(Path(rec).glob("a-*.end"))) == 1)  # the node ends there regardless
    time.sleep(1)
    (lab / "unreachable").unlink()
    code, out = perception(capsys, "remote", "attach", "lab", run_id)
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    code, out = perception(capsys, "remote", "status", "lab", run_id)
    assert of(out, "status")[0]["status"] == "succeeded" and of(out, "status")[0]["coordinator"] == "finished"
    assert not (host_root(lab) / "coordinator" / "remote" / run_id / "held").exists()   # the hold is stale now


def test_starting_a_run_again_attaches_to_it_instead_of_starting_a_second_coordinator(tmp_path, lab, capsys):
    """The run's id is said first, so a start whose answer was lost can be asked again with --run-id."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec, sleep=3)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert of(out, "remote_started")[0]["started"] is True
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach", "--run-id", run_id)
    assert code == 0, out
    again = of(out, "remote_started")[0]
    assert (again["started"], again["status"]) == (False, "running")
    code, out = perception(capsys, "remote", "attach", "lab", run_id)
    assert of(out, "run.finished")[0]["status"] == "succeeded"
    assert len(executions(Path(rec), "a")) == 1                       # one coordinator, one execution
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach", "--run-id", run_id)
    assert (of(out, "remote_started")[0]["started"], of(out, "remote_started")[0]["status"]) == (False, "succeeded")
    # the same id with another graph is another run: refused there
    other = graph_file(tmp_path, [work("a", record_dir=rec, add=5)])
    code, out = perception(capsys, "remote", "run", "lab", str(other), "--allow-uploads", "--detach", "--run-id", run_id)
    assert code == 1 and "with another graph" in of(out, "error")[0]["problems"][0]


def test_a_run_whose_coordinator_is_gone_is_resumed_by_starting_it_again(tmp_path, lab, capsys):
    """The host restarted (here: the coordinator is killed while its node runs): attach says so, and the same start
    resumes it. The node the dead coordinator started is adopted, not run a second time."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec, sleep=4)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: executions(Path(rec), "a"))
    pidfile = host_root(lab) / "coordinator" / "remote" / run_id / "coordinator.pid"
    os.kill(int(pidfile.read_text()), 9)
    time.sleep(0.5)
    code, out = perception(capsys, "hosts", "clean", "lab")   # its node goes on: the host is not cleaned under it
    assert code == 1 and "a node is running there" in of(out, "error")[0]["problems"][0], out
    code, out = perception(capsys, "remote", "attach", "lab", run_id)
    assert code == 1 and "is gone" in of(out, "error")[0]["problems"][0]
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run_id)
    assert code == 0, out
    assert of(out, "remote_started")[0]["resumed"] is True and of(out, "run.finished")[0]["status"] == "succeeded"
    assert len(executions(Path(rec), "a")) == 1


def node_pids(rec: Path, node: str) -> list[int]:
    """The process of each execution of the node (the test node names its record by its pid)."""
    return [int(p.name.rsplit("-", 1)[1]) for p in sorted(rec.glob(f"{node}-*")) if not p.name.endswith(".end")]


def gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    # a zombie (its parent, the coordinator there, has not reaped it yet) has ended
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip().startswith("Z")


def test_a_run_there_is_canceled_from_here_and_its_running_step_stopped(tmp_path, lab, capsys):
    """`remote cancel` records the run canceled there and stops the step running: its coordinator starts nothing more and
    ends, the run's inputs are no longer held, and the run can be fetched (canceled, with no bundle). A second cancel
    changes nothing."""
    rec = tmp_path / "rec"
    graph = graph_file(tmp_path, [work("a", record_dir=str(rec), sleep=60), work("b", "$nodes.a.out", record_dir=str(rec))])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: node_pids(rec, "a"))
    code, out = perception(capsys, "remote", "cancel", "lab", run_id)
    assert code == 0, out
    assert of(out, "canceled")[0] == {"type": "canceled", "v": 1, "run": run_id, "host": "lab", "canceled": True, "status": "canceled"}
    assert wait_for(lambda: gone(node_pids(rec, "a")[0]), timeout=10)          # stopped now, not in 60 s
    pidfile = host_root(lab) / "coordinator" / "remote" / run_id / "coordinator.pid"
    assert wait_for(lambda: not pidfile.exists(), timeout=15)                 # its coordinator ended
    code, out = perception(capsys, "remote", "status", "lab", run_id)
    status = of(out, "status")[0]
    assert (status["status"], status["coordinator"]) == ("canceled", "finished")
    assert {t["node"]: t["state"] for t in status["tasks"]} == {"a": "canceled", "b": "canceled"}
    assert not node_pids(rec, "b")                                           # nothing more started
    assert not (host_root(lab) / "coordinator" / "remote" / run_id / "held").exists()
    code, out = perception(capsys, "remote", "cancel", "lab", run_id)       # once is enough
    assert code == 0 and of(out, "canceled")[0]["canceled"] is False and of(out, "canceled")[0]["status"] == "canceled"
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0, out
    assert of(out, "fetched")[0]["path"] is None
    assert Store(tmp_path / "mac").db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()["status"] == "canceled"


def test_a_run_whose_coordinator_is_gone_is_canceled_and_not_resumed(tmp_path, lab, capsys):
    """The host restarted (the coordinator is killed while its step runs): a cancel then stops the step it left
    running, releases the run's inputs (no coordinator will), and a start under its id finds it ended."""
    rec = tmp_path / "rec"
    graph = graph_file(tmp_path, [work("a", record_dir=str(rec), sleep=60)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: node_pids(rec, "a"))
    folder = host_root(lab) / "coordinator" / "remote" / run_id
    assert wait_for(lambda: Store(host_root(lab) / "coordinator").db.execute(
        "SELECT handle FROM tasks WHERE run_id=? AND node_id='a'", (run_id,)).fetchone()["handle"])
    os.kill(int((folder / "coordinator.pid").read_text()), 9)
    time.sleep(0.5)
    code, out = perception(capsys, "remote", "cancel", "lab", run_id)
    assert code == 0 and of(out, "canceled")[0]["canceled"] is True, out
    assert wait_for(lambda: gone(node_pids(rec, "a")[0]), timeout=10)
    assert not (folder / "held").exists()
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach", "--run-id", run_id)
    assert code == 0 and (of(out, "remote_started")[0]["started"], of(out, "remote_started")[0]["status"]) == (False, "canceled")
    assert len(node_pids(rec, "a")) == 1


def test_a_run_started_by_a_pipeline_from_before_remote_cancel_is_canceled_with_this_ones_copy(tmp_path, lab, capsys):
    """The copy a run started with answers its status, attach and fetch; one from before `remote cancel` has no cancel,
    so this machine's copy cancels it (sent as for a start: a cancel changes the run, it is not a read)."""
    import shutil
    rec = tmp_path / "rec"
    graph = graph_file(tmp_path, [work("a", record_dir=str(rec), sleep=60)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: node_pids(rec, "a"))
    # the run's record names an older copy there: this one's, without the cancel action
    mine = json.loads(remote_run.record(run_id).read_text())
    old = mine["copy"][:-20] + "0" * 20
    shutil.copytree(mine["copy"], old, symlinks=True)
    module = Path(old) / "orchestrator/src/perception/remote_coordinator.py"
    module.chmod(0o644)
    module.write_text(module.read_text().replace('("cancel", cmd_cancel)', ""))
    remote_run.record(run_id).write_text(json.dumps({**mine, "copy": old}))
    code, out = perception(capsys, "remote", "status", "lab", run_id)       # read with the run's own copy
    assert code == 0 and of(out, "status")[0]["status"] == "running"
    code, out = perception(capsys, "remote", "cancel", "lab", run_id)
    assert code == 0 and of(out, "canceled")[0]["canceled"] is True, out
    assert wait_for(lambda: gone(node_pids(rec, "a")[0]), timeout=10)


def test_a_run_the_host_does_not_have_is_not_canceled(tmp_path, lab, capsys):
    graph = graph_file(tmp_path, [work("a", record_dir=str(tmp_path / "rec"))])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    code, out = perception(capsys, "remote", "cancel", "lab", "20260101-000000-abcdef")
    assert code == 1 and "no run 20260101-000000-abcdef" in of(out, "error")[0]["problems"][0], out
    code, out = perception(capsys, "remote", "cancel", "lab", "../x")
    assert code == 1 and "not a run id" in of(out, "error")[0]["problems"][0], out


# --- what may go there --------------------------------------------------------------------------------------------

def nothing_sent(fake) -> bool:
    return not (fake / "home" / ".cache").exists()


def test_a_graph_that_keeps_its_nodes_here_is_refused_before_anything_is_sent(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    for policy in ({"privacy": "local-only"}, {"placement": "local"}):
        code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec)], **policy)),
                               "--allow-uploads")
        assert code == 1
        plan = of(out, "remote_plan")[0]
        assert not plan["ok"] and any("keeps its nodes on this machine" in p for p in plan["problems"])
    assert nothing_sent(lab)


def test_a_run_is_refused_when_the_host_would_hold_a_kind_the_policy_does_not_let_leave(tmp_path, lab, capsys):
    """Every kind in the inputs and every kind the steps make, with the host as the destination: here a json.v1
    output could hold anything, so only every kind allowed lets it go."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec)], allow_upload=["video", "transcript"])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    plan = of(out, "remote_plan")[0]
    assert code == 1 and not plan["ok"]
    assert any("would hold audio (from input seed, a)" in p and "embeddings" in p for p in plan["problems"]), plan["problems"]
    # and without the run's consent, even a policy that allows it all
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec)])))
    assert code == 1 and any("--allow-uploads" in p for p in of(out, "remote_plan")[0]["problems"])
    assert nothing_sent(lab)


def test_cloud_and_other_hosts_places_are_refused_here_and_there(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    for place, why in (("runpod:cuda", "RunPod key and AWS credentials never leave"), ("cloud:cuda", "never leave"),
                       ("ssh-other:cuda", "runs every step there")):
        node = {**work("a", record_dir=rec), "place": place}
        code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [node])), "--allow-uploads")
        assert code == 1 and any(why in p for p in of(out, "remote_plan")[0]["problems"]), out
    assert nothing_sent(lab)
    # the coordinator there refuses them too, whatever it is sent
    remote = remote_run.Remote(Hosts(tmp_path / "mac").load()["lab"], nodes=[str(NODES)])
    seed = tmp_path / "seed.json"
    sha = Store(tmp_path / "mac").source(seed, "json.v1").hash
    remote.send_input(seed, sha, "20261029-120000-abcdef", "seed")
    doc = json.loads(graph_file(tmp_path, [{**work("a", record_dir=rec), "place": "runpod:cuda"}]).read_text())
    doc["inputs"]["seed"]["uri"] = "seed.json"
    spec = {"run": "20261029-120000-abcdef", "graph": doc, "inputs": {"seed": {"sha256": sha, "filename": "seed.json"}},
            "allow_uploads": True, "nodes": remote.nodes, "keys": {}}
    with pytest.raises(remote_run.RemoteError, match="never leave the machine that starts the run"):
        remote.call("start", data=json.dumps(spec).encode())


# --- keys ----------------------------------------------------------------------------------------------------------

def test_a_host_holds_no_keys_until_the_user_says_it_may(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    assert Hosts(tmp_path / "mac").load()["lab"].keys is False                  # off by default
    old = json.loads((tmp_path / "mac" / "hosts.json").read_text())
    del old["lab"]["keys"]                                                       # a hosts.json from before it was recorded
    (tmp_path / "mac" / "hosts.json").write_text(json.dumps(old))
    assert Hosts(tmp_path / "mac").load()["lab"].keys is False
    graph = graph_file(tmp_path, [work("a", record_dir=rec), keyed("k", "$nodes.a.out", rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    plan = of(out, "remote_plan")[0]
    assert code == 1 and plan["keys"] == {"TEST_API_KEY": ["k"]} and plan["keys_allowed"] is False
    assert any("k need TEST_API_KEY" in p and "hosts keys lab on" in p for p in plan["problems"])
    assert nothing_sent(lab)
    code, out = perception(capsys, "hosts", "keys", "lab", "on")
    assert code == 0 and of(out, "hosts")[0]["hosts"][0]["keys"] is True
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--dry-run")
    assert code == 0 and of(out, "remote_plan")[0]["ok"] and nothing_sent(lab)
    code, out = perception(capsys, "hosts", "keys", "lab", "off")
    assert of(out, "hosts")[0]["hosts"][0]["keys"] is False


def test_keys_reach_only_the_steps_that_declare_them_and_no_file_command_line_or_log(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    keys_on(tmp_path)
    graph = graph_file(tmp_path, [work("a", record_dir=rec), keyed("k", "$nodes.a.out", rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    run_id = of(out, "run.created")[0]["run"]
    (k,), (a,) = executions(Path(rec), "k"), executions(Path(rec), "a")
    assert k["sha256"] == hashlib.sha256(KEY.encode()).hexdigest() and k["keys"] == ["TEST_API_KEY"]   # given to k
    assert a["keys"] == []                                            # not to a, which does not declare it
    argv = (lab / "argv.log").read_text()
    assert KEY not in argv and KEY[8:] not in argv                     # no command line carried it
    started = (tmp_path.parent / f"{tmp_path.name}-record" / "start.stdin").read_text()
    assert KEY in started                                              # the start's stdin did, and only it
    assert files_holding(tmp_path, KEY[8:]) == []                      # no file here or there: stores, logs, requests
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0 and files_holding(tmp_path, KEY[8:]) == []


def test_only_the_keys_the_steps_declare_are_sent(tmp_path, lab, capsys, monkeypatch):
    rec = str(tmp_path / "rec")
    keys_on(tmp_path)
    monkeypatch.setenv("OTHER_API_KEY", "sk-other-" + "5a" * 16)
    graph = graph_file(tmp_path, [work("a", record_dir=rec), keyed("k", "$nodes.a.out", rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    assert starts(tmp_path)[0]["keys"] == {"TEST_API_KEY": KEY}
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("b", record_dir=rec)])), "--allow-uploads")
    assert code == 0
    assert starts(tmp_path)[1]["keys"] == {}                          # no step declares one: none goes


def test_a_download_secret_goes_with_the_run_to_its_steps_prepare_alone_and_the_steps_read_the_accounts_cache(tmp_path, lab, capsys, monkeypatch):
    rec = str(tmp_path / "rec")
    token = "hf_" + "7e1d" * 8   # made up
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(remote_run, "hf_account", lambda t: "tester" if t == token else pytest.fail("another token"))
    graph = graph_file(tmp_path, [work("a", record_dir=rec),
                                  {"id": "g", "uses": "test.gated@1.0.0", "inputs": {"a": "$nodes.a.out"}, "config": {"record_dir": rec}}])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--allow-downloads", "--dry-run")
    plan = of(out, "remote_plan")[0]
    assert code == 1 and plan["keys"] == {"HF_TOKEN": ["g"]} and any("hosts keys lab on" in p for p in plan["problems"])
    assert [n["download_secrets"] for n in plan["nodes"]] == [[], ["HF_TOKEN"]]
    keys_on(tmp_path)
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--allow-downloads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out
    assert starts(tmp_path)[0]["keys"] == {"HF_TOKEN": token} and starts(tmp_path)[0]["hf_account"] == "tester"
    cache = str((host_root(lab) / "hf" / "tester").resolve())
    (prepare,), (node,) = executions(Path(rec), "prepare"), executions(Path(rec), "node")
    assert prepare["sha256"] == hashlib.sha256(token.encode()).hexdigest() and prepare["hf_home"] == cache
    assert prepare["implicit_token"] is True   # its HF_TOKEN, the token it was sent (above), never the host's own login
    assert node == {"keys": [], "sha256": None, "hf_home": cache, "hub_cache": cache + "/hub", "offline": "1",
                    "implicit_token": False, "weights": True}
    assert executions(Path(rec), "a")[0]["keys"] == []
    assert token not in (lab / "argv.log").read_text() and files_holding(tmp_path, token[3:]) == []


# --- import -------------------------------------------------------------------------------------------------------

def test_imported_attempts_get_this_stores_numbers_and_never_replace_its_cache_rows(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    # a retried on the host (its second attempt succeeds there): here it is this store's first attempt of a
    graph = graph_file(tmp_path, [work("a", record_dir=rec, fail="transient", fail_until=1), work("b", "$nodes.a.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    host_store = Store(host_root(lab) / "coordinator")
    host_tasks = {t["node_id"]: t for t in host_store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    assert host_tasks["a"]["attempt"] == 2
    # this store already has b's result under its key, from a run of its own: kept as it is
    store = Store(tmp_path / "mac")
    store.db.execute("INSERT INTO cache VALUES (?,?,?,?,?)", (host_tasks["b"]["cache_key"], "test.work@1.0.0", "{}", '{"mine": 1}', 1.0))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    fetched = of(out, "fetched")[0]
    assert (fetched["tasks"], fetched["cache_added"], fetched["cache_kept"]) == (2, 1, 1)
    assert store.db.execute("SELECT usage FROM cache WHERE key=?", (host_tasks["b"]["cache_key"],)).fetchone()["usage"] == '{"mine": 1}'
    tasks = {t["node_id"]: t for t in store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    assert (tasks["a"]["attempt"], tasks["b"]["attempt"]) == (1, 1)
    assert (store.root / "work" / run_id / "a" / "1" / "log.txt").exists()   # the attempt that succeeded there: its log
    # fetched again: nothing new, nothing renumbered
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "again"))
    assert of(out, "fetched")[0]["tasks"] == 0
    assert store.db.execute("SELECT attempt FROM tasks WHERE run_id=? AND node_id='a'", (run_id,)).fetchone()[0] == 1
    # a run of this store's own under the same id is never imported over
    store.db.execute("DELETE FROM events WHERE run_id=? AND kind='run.imported'", (run_id,))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "third"))
    assert code == 1 and "another run" in of(out, "error")[0]["problems"][0]


def test_a_running_run_is_not_fetched(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec, sleep=3)])),
                           "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "still running" in of(out, "error")[0]["problems"][0]
    perception(capsys, "remote", "attach", "lab", run_id)


def test_the_coordinator_there_computes_the_cache_keys_this_machine_does_and_imported_results_are_hits(tmp_path, lab, capsys):
    """The copy lists its files (RELEASE.json) as this checkout's git does, so a node's identity there (native: the
    host runs it itself) is the one this machine computes for it placed on that host (ssh-lab): after a fetch, a plan
    here with the nodes placed on the host finds every one cached."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    perception(capsys, "remote", "fetch", "lab", run_id)
    host = Hosts(tmp_path / "mac").load()["lab"]
    coord = Coordinator(Store(tmp_path / "mac"), Registry.load(NODES),
                        [SelfBackend(), SshBackend(host, runner_kind="self", python=sys.executable)])
    doc = json.loads(graph.read_text())
    for n in doc["nodes"]:
        n["place"] = "ssh-lab:cpu"
    p = make_plan(coord, compile_graph(doc, coord.registry))
    assert [(n.id, n.cached) for n in p.nodes] == [("a", True), ("b", True)]
    host_keys = {t["node_id"]: t["cache_key"] for t in Store(host_root(lab) / "coordinator").db.execute(
        "SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    local_keys = {t["node_id"]: t["cache_key"] for t in coord.store.db.execute("SELECT * FROM tasks WHERE run_id=?", (run_id,))}
    assert host_keys == local_keys


def test_a_host_is_not_cleaned_while_a_run_is_coordinated_there_and_then_its_copies_and_store_go(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec, sleep=3)])),
                           "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "hosts", "clean", "lab")
    assert code == 1 and f"a run is being coordinated there (run {run_id})" in of(out, "error")[0]["problems"][0]
    perception(capsys, "remote", "attach", "lab", run_id)
    root = host_root(lab)
    assert (root / "pipelines").exists() and (root / "coordinator").exists()
    (root / "hf" / "someone" / "hub").mkdir(parents=True)   # an account's gated weights (hosts.hf_home)
    code, out = perception(capsys, "hosts", "clean", "lab")
    assert code == 0, out
    assert not any((root / d).exists() for d in ("pipelines", "coordinator", "objects", "envs", "hf"))


# --- what a host sends back is not trusted ---------------------------------------------------------------------------

def tampered(monkeypatch, change):
    """The host's dump, changed by `change` before this machine reads it: a host where root or another of the user's
    processes rewrote the coordinator's store."""
    real = remote_run.Remote.call

    def call(self, action, *args, **kw):
        got = real(self, action, *args, **kw)
        if action == "dump":
            change(got)
        return got
    monkeypatch.setattr(remote_run.Remote, "call", call)


def finished_run(tmp_path, capsys, rec) -> str:
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    return of(out, "run.created")[0]["run"]


def nothing_imported(tmp_path, run_id) -> bool:
    store = Store(tmp_path / "mac")
    return (not store.db.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone()
            and not store.db.execute("SELECT 1 FROM cache").fetchone() and not (store.root / "work" / run_id).exists())


@pytest.mark.parametrize("change, why", [
    (lambda d: d["run"].update(id="20261029-000000-000000"), "another run"),
    (lambda d: d["tasks"][0].update(node_id="../../../../escaped"), "not a node of the run"),
    (lambda d: d["tasks"][0].update(node_id="c"), "not a node of the run"),
    (lambda d: d["tasks"].pop(), "the run's nodes"),
    (lambda d: d["tasks"][0].update(attempt="1/../../../escaped"), "attempt"),
    (lambda d: d["events"].append({**d["events"][0], "node_id": "../escaped"}), "not a node of the run"),
])
def test_a_dump_naming_another_run_or_nodes_outside_the_run_is_refused(tmp_path, lab, capsys, monkeypatch, change, why):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and why in of(out, "error")[0]["problems"][0], out
    assert nothing_imported(tmp_path, run_id)
    assert not list(tmp_path.parent.rglob("escaped"))


def test_a_bundle_path_the_host_names_is_never_read(tmp_path, lab, capsys, monkeypatch):
    """The bundle is exported here from the checked run: a path the host's answer names for one is not used."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    tampered(monkeypatch, lambda d: d.update(bundle="../../../../.."))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "bundle"))
    assert code == 0 and of(out, "fetched")[0]["path"] is None   # test.work makes no media: no bundle, and nothing read


@pytest.mark.parametrize("change", [
    lambda d: d["logs"][0].update(path="../../../../../etc/hosts"),
    lambda d: d["logs"][0].update(path=f"work/{d['run']['id']}/a/1/../../../../../escaped"),
])
def test_bundle_and_log_paths_outside_their_layouts_are_refused(tmp_path, lab, capsys, monkeypatch, change):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "bundle"))
    assert code == 1 and "not where" in of(out, "error")[0]["problems"][0], out
    assert nothing_imported(tmp_path, run_id) and not (tmp_path / "bundle").exists()


def test_a_link_the_host_planted_in_what_comes_back_is_not_followed(tmp_path, lab, capsys):
    """rsync brings back no links: a log or a bundle file replaced there by a link to a file of this machine's comes
    back as nothing, and is refused."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    secret = tmp_path / "secret.txt"
    secret.write_text("this machine's own file")
    log = host_root(lab) / "coordinator" / "work" / run_id / "a" / "1" / "log.txt"
    log.unlink()
    log.symlink_to(secret)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    store = Store(tmp_path / "mac")
    copied = store.root / "work" / run_id / "a" / "1" / "log.txt"
    assert not copied.exists() or "this machine's own file" not in copied.read_text()


def test_cache_rows_come_only_from_this_runs_tasks_under_keys_this_machine_computes(tmp_path, lab, capsys, monkeypatch):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    planted = "ab" * 32

    def change(d):
        # a row for a key no task of the run has (what another step, or other inputs, would look up): an import makes
        # rows from the run's tasks alone, so a dump's own rows are never read
        b = next(t for t in d["tasks"] if t["node_id"] == "b")
        d["cache"] = [{"key": planted, "node": "test.work@1.0.0", "outputs": b["outputs"], "usage": "{}", "created_at": 1.0}]
        # and b's result under a key that is not the one its node, config and inputs give
        b["cache_key"] = "cd" * 32
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0, out
    fetched = of(out, "fetched")[0]
    assert (fetched["cache_added"], fetched["cache_refused"]) == (1, 1)
    store = Store(tmp_path / "mac")
    keys = {r["key"] for r in store.db.execute("SELECT key FROM cache")}
    assert planted not in keys and "cd" * 32 not in keys and len(keys) == 1
    a = store.db.execute("SELECT cache_key FROM tasks WHERE run_id=? AND node_id='a'", (run_id,)).fetchone()["cache_key"]
    assert keys == {a}


@pytest.mark.parametrize("change, why", [
    # an output claimed to be a source: a path on this machine, never an object brought back
    (lambda d: next(t for t in d["tasks"] if t["node_id"] == "a").update(
        outputs=json.dumps({"out": {"hash": "ef" * 32, "shape": "source", "type": "json.v1", "path": "/etc/hosts"}})), "not a store object"),
    # an output under another type than its node makes, or one it does not make
    (lambda d: next(t for t in d["tasks"] if t["node_id"] == "a").update(
        outputs=json.dumps({"out": {**json.loads(next(t for t in d["tasks"] if t["node_id"] == "a")["outputs"])["out"], "type": "media.v1"}})), "not what"),
    # an object the host does not have
    (lambda d: next(t for t in d["tasks"] if t["node_id"] == "a").update(
        outputs=json.dumps({"out": {**json.loads(next(t for t in d["tasks"] if t["node_id"] == "a")["outputs"])["out"], "hash": "ef" * 32}})), "objects/ef/"),
])
def test_outputs_are_only_store_objects_of_their_nodes_types_whose_bytes_match(tmp_path, lab, capsys, monkeypatch, change, why):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and any(why in p for p in of(out, "error")[0]["problems"]), out
    assert nothing_imported(tmp_path, run_id)


def test_an_object_whose_bytes_are_not_its_hash_is_refused(tmp_path, lab, capsys):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    host_store = Store(host_root(lab) / "coordinator")
    a = json.loads(host_store.db.execute("SELECT outputs FROM tasks WHERE run_id=? AND node_id='a'", (run_id,)).fetchone()[0])["out"]
    obj = Path(a["path"])
    obj.chmod(0o644)
    obj.write_text('{"value": 999}')                                 # rewritten there, under its old hash
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "is not the file its hash names" in of(out, "error")[0]["problems"][0], out
    assert nothing_imported(tmp_path, run_id)


def test_a_run_id_given_here_must_be_one(tmp_path, lab, capsys):
    for action in ("attach", "fetch", "status"):
        code, out = perception(capsys, "remote", action, "lab", "../../etc")
        assert code == 1 and "not a run id" in of(out, "error")[0]["problems"][0]
    assert not (lab / "argv.log").exists()                             # nothing was asked of the host


def test_events_that_are_not_events_end_an_attach(tmp_path, lab, capsys, monkeypatch):
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    real = remote_run.Remote.call
    monkeypatch.setattr(remote_run.Remote, "call", lambda self, action, *a, **k: (
        {**real(self, action, *a, **k), "events": [{"id": "x"}]} if action == "events" else real(self, action, *a, **k)))
    code, out = perception(capsys, "remote", "attach", "lab", run_id)
    assert code == 1 and "not one" in of(out, "error")[0]["problems"][0]


def test_the_fetched_bundle_is_exported_here_from_the_checked_run_not_taken_from_the_host(tmp_path, lab, capsys):
    """Review of #46: a bundle the host kept could have been rewritten there after the run (a layer, a licence mode);
    the one fetch writes is exported here, from the objects it checked against their hashes."""
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"not really a video")
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"video": {"type": "video.v1", "uri": str(video)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video", "transcript", "faces"]},
           "nodes": [{"id": "shots", "uses": "test.layer@1.0.0", "inputs": {"video": "$inputs.video"}}]}
    graph = tmp_path / "graph.yaml"
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "first"))
    assert code == 0, out
    # a bundle the host has (one an earlier fetch had it export, or one written there), rewritten there
    there = host_root(lab) / "coordinator" / "remote" / run_id / "bundle"
    there.mkdir(parents=True, exist_ok=True)
    (there / "layers").mkdir(exist_ok=True)
    if (there / "layers" / "shots.json").exists():
        (there / "layers" / "shots.json").chmod(0o644)
    (there / "layers" / "shots.json").write_text('{"tampered": true}')
    (there / "manifest.json").write_text('{"tampered": true}')
    code, out = perception(capsys, "remote", "fetch", "lab", run_id, "--output", str(tmp_path / "bundle"))
    assert code == 0, out
    assert "tampered" not in (tmp_path / "bundle" / "layers" / "shots.json").read_text()
    code, out = perception(capsys, "export", run_id, "--output", str(tmp_path / "here"))
    assert (tmp_path / "bundle" / "layers" / "shots.json").read_bytes() == (tmp_path / "here" / "layers" / "shots.json").read_bytes()


def test_starting_a_run_again_differently_leaves_this_machines_record_of_it(tmp_path, lab, capsys):
    """Review of #46: `remote run --run-id X` with another --set (or --only) is another run under X's id: refused
    before anything is sent, and X's record (what fetch checks the host's answer against) is left as it was."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    before = remote_run.record(run_id).read_text()
    sent = (lab / "argv.log").read_text()
    for change in (["--set", "b.add=5"], ["--only", "a"]):
        code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run_id, *change)
        assert code == 1 and "another graph" in of(out, "error")[0]["problems"][0], out
    assert remote_run.record(run_id).read_text() == before
    assert (lab / "argv.log").read_text() == sent                       # nothing was asked of the host
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0 and of(out, "fetched")[0]["cache_refused"] == 0, out
    # and the same start again is still an attach, which keeps what fetch recorded
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run_id, "--detach")
    assert code == 0 and of(out, "remote_started")[0]["started"] is False
    assert json.loads(remote_run.record(run_id).read_text()).get("imported_events")


def holds_naming(lab, run_id) -> list[Path]:
    return [h for h in (host_root(lab) / "holds").glob(f"*/{run_id}-remote-*")
            if (host_root(lab) / h.read_text().strip()).is_dir()]   # a hold whose folder is gone is stale


def test_a_start_that_starts_no_coordinator_leaves_no_hold_on_its_inputs(tmp_path, lab, capsys):
    """Review of #46: the input is held before it is sent; a start that ends with no coordinator running for the run
    (the host's plan refuses it, the run has ended already) must release it, or the host's retention would never remove
    the clip."""
    rec = str(tmp_path / "rec")
    # the host's own plan refuses it: a place the host does not have (here, no CUDA)
    node = {**work("a", record_dir=rec), "place": "native:cuda"}
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [node])), "--allow-uploads")
    assert code == 1 and of(out, "plan") and not of(out, "plan")[0]["ok"], out
    run_id = of(out, "run.created")[0]["run"]
    assert holds_naming(lab, run_id) == []
    # started again after it ended: nothing starts, and nothing stays held
    graph = graph_file(tmp_path, [work("b", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    assert code == 0 and holds_naming(lab, run_id) == []
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run_id, "--detach")
    assert of(out, "remote_started")[0]["started"] is False
    assert holds_naming(lab, run_id) == []


def test_a_second_fetch_leaves_what_this_store_reran_since(tmp_path, lab, capsys):
    """Review of #46: a task rerun here after the first import is this store's own result: a later fetch keeps it."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    perception(capsys, "remote", "fetch", "lab", run_id)
    store = Store(tmp_path / "mac")
    store.db.execute("UPDATE tasks SET attempt=2, outputs='{}', cache_key=NULL, state='failed' WHERE run_id=? AND node_id='b'", (run_id,))
    store.db.execute("UPDATE runs SET status='failed' WHERE id=?", (run_id,))   # as a rerun here that failed leaves it
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0, out
    b = store.db.execute("SELECT attempt, state FROM tasks WHERE run_id=? AND node_id='b'", (run_id,)).fetchone()
    assert tuple(b) == (2, "failed")
    assert store.db.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()[0] == "failed"


def test_a_run_id_of_a_run_made_here_is_refused_before_anything_is_sent(tmp_path, lab, capsys):
    """Review of #46: a --run-id naming one of this store's own runs would run there, spend, and never be imported."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec)])
    coord = Coordinator(Store(tmp_path / "mac"), Registry.load(NODES), [SelfBackend()])
    doc = json.loads(graph.read_text())
    mine = coord.create_run(compile_graph(doc, coord.registry), doc)
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", mine)
    assert code == 1 and "a run of this machine's" in of(out, "error")[0]["problems"][0], out
    assert nothing_sent(lab) and not (lab / "argv.log").exists()


def test_a_run_is_resumed_only_with_the_inputs_it_started_with(tmp_path, lab, capsys):
    """Re-review of #46 (MAJOR): an input rewritten in place (the same path and name, other bytes) is another run's
    input. A start of the run again with it is refused here, before anything is sent, and there (a host told otherwise
    would decode the new clip under the old one's cache key); a fetch refuses a run whose input here changed."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec, sleep=4)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: executions(Path(rec), "a"))
    os.kill(int((host_root(lab) / "coordinator" / "remote" / run_id / "coordinator.pid").read_text()), 9)
    (tmp_path / "seed.json").write_text('{"value": 5}')                # re-exported in place
    sent = (lab / "argv.log").read_text()
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run_id)
    assert code == 1 and "other inputs" in of(out, "error")[0]["problems"][0], out
    assert (lab / "argv.log").read_text() == sent
    # the host refuses it too, told the new input's hash for the old run
    remote = remote_run.Remote(Hosts(tmp_path / "mac").load()["lab"], nodes=[str(NODES)])
    sha = Store(tmp_path / "mac").source(tmp_path / "seed.json", "json.v1").hash
    remote.send_input(tmp_path / "seed.json", sha, run_id, "seed")
    doc = json.loads(remote_run.record(run_id).read_text())["graph_doc"]
    doc["inputs"]["seed"]["uri"] = "seed.json"
    spec = {"run": run_id, "graph": doc, "inputs": {"seed": {"sha256": sha, "filename": "seed.json"}},
            "allow_uploads": True, "nodes": remote.nodes, "keys": {}}
    with pytest.raises(remote_run.RemoteError, match="other inputs"):
        remote.call("start", data=json.dumps(spec).encode())


def test_runs_that_ended_there_go_after_the_hosts_keep_days(tmp_path, lab, capsys, monkeypatch):
    """Re-review of #46 (MEDIUM): what a run coordinated on a host made (face crops, transcripts, embeddings) stays in
    the coordinator's store there only for the host's keep days, as what the host keeps for steps run there does."""
    rec = str(tmp_path / "rec")
    old = finished_run(tmp_path, capsys, rec)
    store = Store(host_root(lab) / "coordinator")
    made = [Path(a["path"]) for t in store.db.execute("SELECT outputs FROM tasks WHERE run_id=?", (old,))
            for a in json.loads(t["outputs"]).values()]
    assert all(p.exists() for p in made)
    store.db.execute("UPDATE runs SET finished_at = finished_at - 8 * 86400 WHERE id=?", (old,))   # ended 8 days ago
    graph = graph_file(tmp_path, [work("c", record_dir=rec, add=50)])   # outputs of its own: none shared with the old run
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")   # the next run there removes it
    new = of(out, "run.created")[0]["run"]
    assert not store.db.execute("SELECT 1 FROM runs WHERE id=?", (old,)).fetchone()
    assert not store.db.execute("SELECT 1 FROM tasks WHERE run_id=?", (old,)).fetchone()
    assert not any(p.exists() for p in made)
    assert not (host_root(lab) / "coordinator" / "work" / old).exists()
    assert not (host_root(lab) / "coordinator" / "remote" / old).exists()
    code, out = perception(capsys, "remote", "fetch", "lab", new)      # the run that is still within its days
    assert code == 0, out


def test_a_host_used_once_is_swept_too(tmp_path, lab, capsys):
    """The coordinator starts the host's sweeper for these runs as it ends: an ended run past the keep period goes with
    no other start there."""
    rec = str(tmp_path / "rec")
    Hosts(tmp_path / "mac").set("lab", keep_days=3 / 86400)            # three seconds
    run_id = finished_run(tmp_path, capsys, rec)
    store = Store(host_root(lab) / "coordinator")
    time.sleep(2)
    assert store.db.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone()   # within the grace after its end
    import perception.remote_coordinator as rc
    # the replies its steps kept go with it (study data, as its work is), and those of a run no row names
    for run in (run_id, "20200101-000000-abcdef"):
        (host_root(lab) / "coordinator" / "kept" / run / "a").mkdir(parents=True)
        (host_root(lab) / "coordinator" / "kept" / run / "a" / ("ab" * 32 + ".json")).write_text('{"reply":1}')
    store.db.execute("UPDATE runs SET finished_at = finished_at - ? WHERE id=?", (rc.PRUNE_GRACE_S + 60, run_id))
    assert wait_for(lambda: not store.db.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone(), timeout=20)
    assert not (host_root(lab) / "coordinator" / "work" / run_id).exists()
    assert not list((host_root(lab) / "coordinator" / "kept").iterdir())


def test_a_run_whose_coordinator_died_goes_after_the_keep_days_too(tmp_path, lab, capsys):
    """Re-review of #46: a run left `running` by a coordinator that died (the host restarted) and never resumed is kept
    no longer than an ended one, and the hold on its input goes with it."""
    rec = str(tmp_path / "rec")
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec, sleep=3)])),
                           "--allow-uploads", "--detach")
    run_id = of(out, "run.created")[0]["run"]
    assert wait_for(lambda: executions(Path(rec), "a"))
    os.kill(int((host_root(lab) / "coordinator" / "remote" / run_id / "coordinator.pid").read_text()), 9)
    assert wait_for(lambda: list(Path(rec).glob("a-*.end")))            # its node ends; nothing records it
    store = Store(host_root(lab) / "coordinator")
    week = 8 * 86400
    store.db.execute("UPDATE runs SET created_at = created_at - ? WHERE id=?", (week, run_id))
    store.db.execute("UPDATE tasks SET started_at = started_at - ? WHERE run_id=?", (week, run_id))
    store.db.execute("UPDATE events SET at = at - ? WHERE run_id=?", (week, run_id))
    assert holds_naming(lab, run_id)
    graph = graph_file(tmp_path, [work("c", record_dir=rec, add=50)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    assert not store.db.execute("SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone()
    assert holds_naming(lab, run_id) == []


def test_a_start_waits_for_a_prune_that_is_removing_objects(tmp_path, lab, capsys):
    """Re-review of #46: prune decides what no run reads, then removes it; a run starting meanwhile could have its cache
    hits or new outputs removed under it. Both take the store's prune lock: a start waits for a prune holding it."""
    import fcntl
    import threading
    rec = str(tmp_path / "rec")
    finished_run(tmp_path, capsys, rec)                                  # the store there exists
    fd = os.open(host_root(lab) / "coordinator" / ".prune", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)                                       # a prune at work
    graph = graph_file(tmp_path, [work("c", record_dir=rec, add=50)])
    done = []
    t = threading.Thread(target=lambda: done.append(cli.main(["--json", "--nodes", str(NODES), "remote", "run", "lab", str(graph),
                                                              "--allow-uploads", "--detach"])))
    t.start()
    time.sleep(4)
    store = Store(host_root(lab) / "coordinator")
    assert not store.db.execute("SELECT 1 FROM tasks WHERE node_id='c'").fetchone()   # not created while it is held
    os.close(fd)                                                         # the prune ends
    t.join(60)
    assert done == [0]
    assert store.db.execute("SELECT 1 FROM tasks WHERE node_id='c'").fetchone()


def test_a_hosts_node_environments_are_kept_by_lock_whatever_copy_runs_them(tmp_path, monkeypatch):
    """Re-review of #46 (MEDIUM): a coordinator on a host runs from a copy named by its whole content, and its node
    environments were keyed by that copy, so every edit to any pipeline file built a new set there. They are kept by
    lock, as a host keeps them for steps placed there (#41): the SDK left out and imported from the copy (PYTHONPATH)."""
    import subprocess as sp
    import perception.backends.native as native
    import perception.release as release
    import perception.remote_coordinator as rc
    from perception.backends.remote import code_files, env_key
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "home"))
    m = Registry.load(release.REPO / "nodes").get("core.decode@1.1.0")
    runner = m.runners[0]
    files = code_files(m, runner)
    seen = []

    class Proc:
        pid = 4242

    monkeypatch.setattr(native.subprocess, "Popen", lambda cmd, **kw: seen.append((cmd, kw["env"])) or Proc())
    for copy in ("aaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbb"):   # two copies: an edit elsewhere in the pipeline
        (tmp_path / "RELEASE.json").write_text(json.dumps({"commit": "c" * 40, "copy": copy, "files": files}))
        monkeypatch.setattr(release, "RELEASE", tmp_path / "RELEASE.json")
        release.release.cache_clear()
        attempt = tmp_path / copy / "1"
        attempt.mkdir(parents=True)
        (attempt / "request.json").write_text(json.dumps({"run": "r", "node": "decode", "attempt": 1}))
        rc.backends()[0].submit(m, runner, attempt, {"PATH": os.environ["PATH"]})
    release.release.cache_clear()
    (a, env_a), (b, env_b) = seen
    assert a[:-1] == b[:-1]                                              # the same environment, whichever copy (its own request)
    project = str(tmp_path / "home" / "envs" / env_key(files, runner.env) / runner.env)
    assert project in " ".join(a) and "--no-install-package" in " ".join(a) and "--no-sync" in " ".join(a)
    assert "UV_PROJECT_ENVIRONMENT" not in env_a and env_a["PYTHONPATH"] == str(release.REPO / "sdk" / "src")
    assert (Path(project) / "uv.lock").read_bytes() == (release.REPO / runner.env / "uv.lock").read_bytes()


def test_a_gated_step_on_a_hosts_coordinator_prepares_in_its_lock_kept_environment_then_runs_with_its_request_last(tmp_path, monkeypatch):
    """Found on liquidswords2: a host's coordinator runs a node through sh, its request the last argument, in an
    environment kept by lock without the SDK. The launcher's sync and prepare are that environment's, and it finds the
    request at the end of the node's command."""
    import perception.backends.native as native
    import perception.release as release
    import perception.remote_coordinator as rc
    from perception import prepare_first
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "home"))
    m = Registry.load(release.REPO / "nodes").get("audio.diarize@1.1.0")
    runner = [r for r in m.runners if r.accelerator == "cpu"][0]
    seen = []

    class Proc:
        pid = 4242

    popen = native.subprocess.Popen   # git's, for the node's files, runs as it is
    monkeypatch.setattr(native.subprocess, "Popen",
                        lambda cmd, **kw: seen.append(cmd) or Proc() if cmd[0] == sys.executable else popen(cmd, **kw))
    backend = rc.backends()[0]
    monkeypatch.setattr(backend, "downloads", lambda m, r: True)
    attempt = tmp_path / "1"
    attempt.mkdir()
    (attempt / "request.json").write_text(json.dumps({"run": "r", "node": "diarize", "attempt": 1, "config": {}}))
    backend.submit(m, runner, attempt, {"PATH": os.environ["PATH"]}, prepare_secrets={"HF_TOKEN": "hf_x"})
    [cmd] = seen
    assert cmd[1:3] == ["-I", prepare_first.__file__] and cmd[-1] == str(attempt / "request.json")
    opts = dict(zip(cmd[3:cmd.index("--"):2], cmd[4:cmd.index("--"):2]))
    project = str(backend.env_project(m, runner))
    sync, prepare = json.loads(opts["--sync"]), json.loads(opts["--prepare"])
    assert project in sync and "--no-install-package" in sync                  # the SDK stays out of the shared environment
    assert project in prepare and "--no-sync" in prepare


def test_an_imported_output_is_checked_against_its_type(tmp_path, lab, capsys):
    """Re-review of #46: a layer rewritten in the host's store (and its hash there with it) is still refused here if it
    is not what its type says, as every commit checks (scheduler._publish)."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    host = Store(host_root(lab) / "coordinator")
    t = host.db.execute("SELECT outputs FROM tasks WHERE run_id=? AND node_id='b'", (run_id,)).fetchone()
    bad = tmp_path / "bad" / "out.json"
    bad.parent.mkdir()
    bad.write_text("{not json")
    a = host.publish(bad, "json.v1")                                       # filed there under its own (true) hash
    outs = json.loads(t["outputs"])
    outs["out"] = a.to_json()
    host.db.execute("UPDATE tasks SET outputs=? WHERE run_id=? AND node_id='b'", (json.dumps(outs), run_id))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "json.v1" in of(out, "error")[0]["problems"][0], out
    assert nothing_imported(tmp_path, run_id)


def test_an_object_claimed_under_two_types_is_checked_against_both(tmp_path, lab, capsys, monkeypatch):
    """Security review: a dump naming one object for two outputs of different types must not have it checked against
    only one of them (the last claimed) and imported under the other."""
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"not really a video")
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"video": {"type": "video.v1", "uri": str(video)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video", "transcript", "faces"]},
           "nodes": [{"id": "shots", "uses": "test.layer@1.0.0", "inputs": {"video": "$inputs.video"}}]}
    graph = tmp_path / "graph.yaml"
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]

    def change(d):
        t = d["tasks"][0]
        outs = json.loads(t["outputs"])
        outs["media"] = {**outs["media"], "hash": outs["shots"]["hash"]}   # media.v1 claims the shots layer's bytes
        t["outputs"] = json.dumps(outs)
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "media.v1" in of(out, "error")[0]["problems"][0], out
    assert nothing_imported(tmp_path, run_id)



def test_an_object_this_store_has_is_checked_against_the_type_it_is_claimed_as(tmp_path, lab, capsys, monkeypatch):
    """An object already here was checked under its own type when it was published; claimed under another, it is
    checked against that one too."""
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"not really a video")
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"video": {"type": "video.v1", "uri": str(video)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video", "transcript", "faces"]},
           "nodes": [{"id": "shots", "uses": "test.layer@1.0.0", "inputs": {"video": "$inputs.video"}}]}
    graph = tmp_path / "graph.yaml"
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    host = Store(host_root(lab) / "coordinator")
    outs = json.loads(host.db.execute("SELECT outputs FROM tasks WHERE run_id=?", (run_id,)).fetchone()[0])
    Store(tmp_path / "mac").publish(Path(outs["shots"]["path"]), "bundle.shots@0.1")   # this store has the shots bytes

    def change(d):
        t = d["tasks"][0]
        o = json.loads(t["outputs"])
        o["media"] = {**o["media"], "hash": o["shots"]["hash"]}
        t["outputs"] = json.dumps(o)
    tampered(monkeypatch, change)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "media.v1" in of(out, "error")[0]["problems"][0], out


# --- code review of #46 (independent) -------------------------------------------------------------------------------

def test_a_run_with_an_input_relative_to_its_graph_is_fetched_from_anywhere(tmp_path, lab, capsys, monkeypatch):
    """1: fetch compiled the recorded graph with no source, so an input named relative to the graph file (as
    graphs/full.yaml names ../data/video.mp4, run without --input) was looked for relative to the folder fetch ran in."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec)])
    doc = json.loads(graph.read_text())
    doc["inputs"]["seed"]["uri"] = "seed.json"                       # relative to the graph file
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    assert code == 0, out
    run_id = of(out, "run.created")[0]["run"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 0, out


def test_a_coordinator_that_ends_between_the_two_reads_is_not_called_gone(tmp_path, monkeypatch, capsys):
    """2: events read the run's status, then whether its coordinator was alive: one that finished in between was
    reported `running` with its coordinator `gone`, and attach failed a run that had succeeded."""
    import perception.remote_coordinator as rc
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "coordinator"))
    store = Store(tmp_path / "coordinator")
    run = "20261029-120000-abcdef"
    store.db.execute("INSERT INTO runs (id, pipeline, graph, inputs, status, created_at, max_cost_usd) VALUES (?,?,?,?,?,?,?)",
                     (run, "t", "{}", "{}", "running", 1.0, 0.0))

    def ends_now(r):   # it finishes the moment it is looked at
        store.db.execute("UPDATE runs SET status='succeeded', finished_at=2.0 WHERE id=?", (r,))
        return False
    monkeypatch.setattr(rc, "alive", ends_now)
    assert rc.main(["events", run]) == 0
    got = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not (got["status"] == "running" and got["coordinator"] == "gone"), got


def test_a_prune_keeps_the_inputs_a_run_it_keeps_was_given(tmp_path, lab, capsys):
    """3: prune kept only objects named by tasks' outputs; a graph input published into the store (json.v1) is named by
    its run's inputs alone, and went when another run that had it was pruned: the run that kept it could not resume."""
    rec = str(tmp_path / "rec")
    old = finished_run(tmp_path, capsys, rec)                         # ended: pruned below
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("x", record_dir=rec, sleep=4)])),
                           "--allow-uploads", "--detach")
    gone_run = of(out, "run.created")[0]["run"]                        # the same seed input
    assert wait_for(lambda: executions(Path(rec), "x"))
    os.kill(int((host_root(lab) / "coordinator" / "remote" / gone_run / "coordinator.pid").read_text()), 9)
    store = Store(host_root(lab) / "coordinator")
    store.db.execute("UPDATE runs SET finished_at = finished_at - 8 * 86400 WHERE id=?", (old,))
    seed = Path(json.loads(store.db.execute("SELECT inputs FROM runs WHERE id=?", (gone_run,)).fetchone()[0])["seed"]["path"])
    other = tmp_path / "other.json"
    other.write_text('{"value": 7}')
    g = json.loads(graph_file(tmp_path, [work("c", record_dir=rec, add=50)]).read_text())
    g["inputs"]["seed"]["uri"] = str(other)
    (tmp_path / "other.yaml").write_text(json.dumps(g))
    code, out = perception(capsys, "remote", "run", "lab", str(tmp_path / "other.yaml"), "--allow-uploads")
    assert code == 0 and not store.db.execute("SELECT 1 FROM runs WHERE id=?", (old,)).fetchone()   # pruned
    assert seed.exists()                                               # the kept run's input, still there
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("x", record_dir=rec, sleep=4)])),
                           "--allow-uploads", "--run-id", gone_run)
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded", out


def test_a_refused_import_leaves_this_store_as_it_was(tmp_path, lab, capsys):
    """4: the objects were moved into this store before the inputs' hashes were checked: a refused import changed it."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    (tmp_path / "seed.json").write_text('{"value": 9}')               # the input here is no longer the run's
    before = sorted(p for p in (tmp_path / "mac" / "objects").rglob("*"))
    code, out = perception(capsys, "remote", "fetch", "lab", run_id)
    assert code == 1 and "inputs here" in of(out, "error")[0]["problems"][0], out
    assert sorted(p for p in (tmp_path / "mac" / "objects").rglob("*")) == before


def test_a_run_carried_on_here_is_left_as_it_is_by_a_later_fetch(tmp_path, lab, capsys):
    """Review of #67: `continue` leaves the steps not yet started with the attempt an import gave them, so a second
    fetch of the run as it ended on the host ended them again (and the run with them, its spend the host's)."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail="input", fail_until=1),
                                  work("c", "$nodes.b.out", record_dir=rec)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run = of(out, "run.created")[0]["run"]
    assert of(out, "run.finished")[0]["status"] == "failed", out
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert not of(out, "error"), out
    store = Store(tmp_path / "mac")
    coord = Coordinator(store, Registry.load(NODES), [SelfBackend()])
    assert coord.carry_on(run) == ["b", "c"]
    store.db.execute("UPDATE runs SET spent_usd=1.5 WHERE id=?", (run,))      # what it has spent here since
    store.db.commit()
    look = lambda: ({t["node_id"]: t["state"] for t in store.db.execute("SELECT node_id, state FROM tasks WHERE run_id=?", (run,))},
                    tuple(store.db.execute("SELECT status, spent_usd FROM runs WHERE id=?", (run,)).fetchone()))
    before = look()
    assert before == ({"a": "succeeded", "b": "pending", "c": "pending"}, ("running", 1.5))
    continued = store.events(run)[-1]["id"]
    there = Store(host_root(lab) / "coordinator")                            # and what the host says of it since
    there.db.execute("INSERT INTO events (run_id, node_id, at, kind, message) VALUES (?,?,?,?,?)", (run, None, time.time(), "run.failed", "there"))
    there.db.commit()
    code, out = perception(capsys, "remote", "fetch", "lab", run)            # the app's listing, or the user, again
    assert not of(out, "error"), out
    assert look() == before
    assert [e["kind"] for e in store.events(run) if e["id"] > continued] == ["run.imported"]   # this store's own word
    # nor is it the host's to resume: it would spend there too, under the whole cap, and nothing of it be imported
    sent = len(starts(tmp_path))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run)
    assert code == 1 and "carried on on this machine" in str(of(out, "error")[0]["problems"]) and len(starts(tmp_path)) == sent, out
    assert look() == before
    assert asyncio.run(coord.run(run)) == "succeeded"


def test_a_run_started_again_on_its_host_is_not_carried_on_here_until_it_is_fetched(tmp_path, lab, capsys):
    """Review of #67: `continue` went by how the run stood here, which is how it stood at the last fetch. Resumed on
    its host since, it ran in both places."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec), work("b", "$nodes.a.out", record_dir=rec, fail="input", fail_until=2)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert not of(out, "error"), out
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run)   # resumed there: fails again
    assert of(out, "run.finished")[-1]["status"] == "failed", out
    ran = len(executions(Path(rec), "b"))
    for more in ([], ["--dry-run"]):
        code, out = perception(capsys, "continue", run, *more)
        assert code == 1 and "since it was last fetched" in str(of(out, "error")[0]["problems"]), out
    assert len(executions(Path(rec), "b")) == ran
    assert Store(tmp_path / "mac").db.execute("SELECT status, continued_here FROM runs WHERE id=?", (run,)).fetchone()[:] == ("failed", 0)
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    code, out = perception(capsys, "continue", run)           # fetched: carried on here (where b runs once more)
    assert of(out, "run.finished") and len(executions(Path(rec), "b")) == ran + 1, out


def test_a_start_under_way_and_a_continue_here_find_each_other(tmp_path, lab, capsys):
    """Review of #67: the start said so only once its copy and video were there (minutes), and a continue here in
    that time went ahead beside it. Now it says so before anything is sent, holding the lock the continue holds."""
    rec = str(tmp_path / "rec")
    graph = graph_file(tmp_path, [work("a", record_dir=rec, fail="input", fail_until=1)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run = of(out, "run.created")[0]["run"]
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert remote_run.started_since_import(run) is None
    remote_run.starting(run)                                   # as a start does first
    assert remote_run.started_since_import(run) == "lab"
    code, out = perception(capsys, "continue", run)
    assert code == 1 and "since it was last fetched" in str(of(out, "error")[0]["problems"]), out
    # a start that sent nothing (the host out of reach) leaves it as it was: fetched, and to be carried on here
    remote_run.not_started(run)
    assert remote_run.started_since_import(run) is None and "started_before" not in json.loads(remote_run.record(run).read_text())
    hosts = tmp_path / "mac" / "hosts.json"
    kept = hosts.read_text() if hosts.exists() else None
    real = remote_run.Remote.copy
    try:
        remote_run.Remote.copy = property(lambda self: (_ for _ in ()).throw(remote_run.RemoteError("lab cannot be reached")))
        code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads", "--run-id", run)
    finally:
        remote_run.Remote.copy = real
    assert code == 1 and remote_run.started_since_import(run) is None, out
    # a start that stops before it says it is under way takes nothing back: the run, started there since (and its
    # start sent), is still not carried on here
    remote_run.starting(run)
    path = remote_run.record(run)
    sent = {k: v for k, v in json.loads(path.read_text()).items() if k != "started_before"}
    path.write_text(json.dumps({**sent, "started_before": False}))          # (as a start from before this fix left it)
    other = graph_file(tmp_path, [work("a", record_dir=rec, add=5)])        # another graph under its id: refused first
    code, out = perception(capsys, "remote", "run", "lab", str(other), "--allow-uploads", "--run-id", run)
    assert code == 1 and remote_run.started_since_import(run) == "lab", out
    remote_run.not_started(run)
    # one that was sent and never fetched, on a host gone for good: said so, it is carried on as it is here
    remote_run.starting(run)
    code, out = perception(capsys, "continue", run, "--not-fetched", "--dry-run")
    assert of(out, "plan") and not of(out, "error"), out
    remote_run.not_started(run)
    remote_run.starting(run)
    # a record from before this was kept says nothing: a run that may be going there is fetched first, and one with
    # nowhere to run (its pod deleted) is not held up
    path = remote_run.record(run)
    had = {k: v for k, v in json.loads(path.read_text()).items() if k != "started_since_import"}
    path.write_text(json.dumps(had))
    assert remote_run.started_since_import(run) == "lab"
    path.write_text(json.dumps({**had, "pod": {"deleted": True}}))
    assert remote_run.started_since_import(run) is None
    path.write_text(json.dumps({**had, "started_since_import": False}))
    # and the other way: carried on here, a start of it there stops before anything is sent
    Store(tmp_path / "mac").db.execute("UPDATE runs SET continued_here=1 WHERE id=?", (run,)).connection.commit()
    with pytest.raises(remote_run.RemoteError, match="carried on on this machine"):
        remote_run.starting(run)
    assert remote_run.started_since_import(run) is None


def test_a_hosts_events_do_not_make_a_run_this_stores_own(tmp_path, lab, capsys):
    """Security review of #67: what says a run was carried on here is the run's own column, which only `continue`
    here sets. A host's events come with its run: one named as this store's own event would have had every later
    fetch leave the run as it was."""
    graph = graph_file(tmp_path, [work("a", record_dir=str(tmp_path / "rec"), fail="input", fail_until=1)])
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run = of(out, "run.created")[0]["run"]
    there = Store(host_root(lab) / "coordinator")
    there.db.execute("INSERT INTO events (run_id, node_id, at, kind, message) VALUES (?,?,?,?,?)", (run, None, time.time(), "run.continued", "a"))
    there.db.commit()
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert not of(out, "error"), out
    mac = Store(tmp_path / "mac")
    assert "run.continued" in [e["kind"] for e in mac.events(run)]           # the host's word, imported as its events are
    assert mac.db.execute("SELECT continued_here FROM runs WHERE id=?", (run,)).fetchone()[0] == 0
    there.db.execute("UPDATE runs SET spent_usd=2.0 WHERE id=?", (run,))      # what a later fetch would bring
    there.db.commit()
    code, out = perception(capsys, "remote", "fetch", "lab", run)
    assert not of(out, "error"), out
    assert mac.db.execute("SELECT spent_usd FROM runs WHERE id=?", (run,)).fetchone()[0] == 2.0   # not left as it was


def test_a_run_is_fetched_again_to_its_default_folder(tmp_path, lab, capsys):
    """5: a second fetch to the default bundles/RUN always failed (the folder holds the first one's bundle), though the
    import is made to be repeated."""
    video = tmp_path / "my clip.mp4"
    video.write_bytes(b"not really a video")
    doc = {"schema_version": 1, "pipeline": "test", "inputs": {"video": {"type": "video.v1", "uri": str(video)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video", "transcript", "faces"]},
           "nodes": [{"id": "shots", "uses": "test.layer@1.0.0", "inputs": {"video": "$inputs.video"}}]}
    graph = tmp_path / "graph.yaml"
    graph.write_text(json.dumps(doc))
    code, out = perception(capsys, "remote", "run", "lab", str(graph), "--allow-uploads")
    run_id = of(out, "run.created")[0]["run"]
    for _ in range(2):
        code, out = perception(capsys, "remote", "fetch", "lab", run_id)
        assert code == 0 and of(out, "fetched")[0]["path"], out


def test_an_input_that_holds_no_kind_is_no_reason_to_refuse(tmp_path, lab):
    """6: made_kinds counted an input type that holds none of the kinds (media.v1: kinds ()) as holding every kind."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    media = tmp_path / "media.json"
    media.write_text("{}")
    doc = {"schema_version": 1, "pipeline": "test",
           "inputs": {"video": {"type": "video.v1", "uri": str(video)}, "m": {"type": "media.v1", "uri": str(media)}},
           "policy": {"placement": "hybrid", "privacy": "local-preferred", "allow_upload": ["video"]},
           "nodes": [{"id": "meta", "uses": "test.meta@1.0.0", "inputs": {"m": "$inputs.m"}}]}
    graph = compile_graph(doc, Registry.load(NODES))
    kinds = remote_run.made_kinds(graph)
    assert "input m" not in [by for bys in kinds.values() for by in bys]


def test_a_remote_runs_events_name_the_host(tmp_path, lab, capsys):
    """7: docs/cli-json.md says a remote run's events carry `host`."""
    rec = str(tmp_path / "rec")
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [work("a", record_dir=rec)])), "--allow-uploads")
    assert code == 0 and of(out, "event") and all(e.get("host") == "lab" for e in of(out, "event"))


def test_a_bad_nodes_folder_is_an_error_not_a_traceback(tmp_path, lab, capsys):
    """8: Remote(...) was made outside the command's try: its refusal (and others: a tracked file deleted, a timeout)
    escaped as a traceback in text mode."""
    outside = tmp_path / "outside-nodes"
    outside.mkdir()
    code = cli.main(["--nodes", str(outside), "remote", "status", "lab"])
    assert code == 1
    assert "not in the pipeline's repository" in capsys.readouterr().err


def test_reading_a_run_there_sends_no_new_copy_after_an_edit_here(tmp_path, lab, capsys, monkeypatch):
    """9: status, attach and fetch sent this machine's current copy (hashing every file, uv export) before each call,
    so any edit here meant a new copy there just to read a run. They use the copy the run started with."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    copies = sorted((host_root(lab) / "pipelines").iterdir())
    monkeypatch.setattr(remote_run.Remote, "copy_hash", lambda self, files: "f" * 20)   # as after an edit here
    for argv in (["status", "lab", run_id], ["attach", "lab", run_id], ["fetch", "lab", run_id]):
        code, out = perception(capsys, "remote", *argv)
        assert code == 0, out
    assert sorted((host_root(lab) / "pipelines").iterdir()) == copies


def test_text_output_shows_no_control_characters_a_host_sent(tmp_path, lab, capsys, monkeypatch):
    """10: text mode printed what the host answers as it came: a tampered host could send terminal escapes (OSC 52 sets
    the clipboard)."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    real = remote_run.Remote.call

    def call(self, action, *a, **k):
        got = real(self, action, *a, **k)
        if action == "events":
            for e in got["events"]:
                e["message"] = "\x1b]52;c;ZXZpbA==\x07 and \x1b[2J"
        return got
    monkeypatch.setattr(remote_run.Remote, "call", call)
    code = cli.main(["--nodes", str(NODES), "remote", "attach", "lab", run_id])
    printed = capsys.readouterr().out
    assert code == 0 and "\x1b" not in printed and "\x07" not in printed


def test_a_recorded_copy_is_used_only_in_a_root_that_is_still_private(tmp_path, lab, capsys):
    """Security review of use_copy_of: the copy a run started with is run again only after the host's root passes the
    private-root check (hosts.PRIVATE_ROOT), as every other path to the host does."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    (host_root(lab) / ".hyperstudy-perception").unlink()              # no longer marked as perception's: refused
    code, out = perception(capsys, "remote", "status", "lab", run_id)
    assert code == 1 and "already holds other files" in of(out, "error")[0]["problems"][0], out


def test_a_recorded_interpreter_is_used_only_from_the_roots_own_environments(tmp_path, lab, capsys):
    """Security review of use_copy_of: the interpreter is taken from this machine's record only if it is one of the
    root's orchestrator environments (envs/orchestrator-<key>/bin/python, reached through no link)."""
    rec = str(tmp_path / "rec")
    run_id = finished_run(tmp_path, capsys, rec)
    mine = json.loads(remote_run.record(run_id).read_text())
    remote = remote_run.Remote(Hosts(tmp_path / "mac").load()["lab"], nodes=[str(NODES)])
    for interpreter in ("/usr/bin/python3", f"{host_root(lab)}/envs/../../../../bin/python",
                        f"{host_root(lab)}/pipelines/x/bin/python"):
        remote_run.record(run_id).write_text(json.dumps({**mine, "interpreter": interpreter}))
        r = remote_run.Remote(Hosts(tmp_path / "mac").load()["lab"], nodes=[str(NODES)])
        r.use_copy_of(run_id)
        assert "interpreter" not in r.__dict__ and "copy" not in r.__dict__, interpreter
    envs = host_root(lab) / "envs" / ("orchestrator-" + "a" * 20) / "bin"
    envs.mkdir(parents=True)
    os.symlink(sys.executable, envs / "python")
    remote_run.record(run_id).write_text(json.dumps({**mine, "interpreter": str(envs / "python")}))
    remote.use_copy_of(run_id)
    assert remote.__dict__.get("interpreter") == str(envs / "python") and remote.__dict__.get("copy") == mine["copy"]


# --- lab check (d): the sweeper's retention -------------------------------------------------------------------------

def ended_run(store: Store, run: str, ago_s: float):
    store.db.execute("INSERT INTO runs (id, pipeline, graph, inputs, status, created_at, finished_at, max_cost_usd) "
                     "VALUES (?,?,?,?,?,?,?,?)", (run, "t", "{}", "{}", "succeeded", time.time() - ago_s - 60,
                                                  time.time() - ago_s, 0.0))


def test_a_running_sweeper_takes_a_retention_changed_after_it_started(tmp_path):
    """Lab check (d): a sweeper started under 7 days kept them, holding the one-sweeper lock, so a host set to keep
    nothing longer kept ended runs for up to a week. It reads the host's retention (holds/.retention, as `hosts set`
    and every start write it) on every pass."""
    root = tmp_path / "root"
    home = root / "coordinator"
    store = Store(home)
    ended_run(store, "20261029-120000-abcdef", ago_s=3 * 3600)        # ended three hours ago
    env = {**os.environ, "PERCEPTION_HOME": str(home)}
    sweeper = subprocess.Popen([sys.executable, "-m", "perception.remote_coordinator", "sweep", "--keep-s", str(7 * 86400)],
                               env=env, cwd=home)
    try:
        time.sleep(3)
        assert store.db.execute("SELECT 1 FROM runs").fetchone()       # within 7 days: kept
        (root / "holds").mkdir()
        (root / "holds" / ".retention").write_text("0 -1\n")          # `hosts set NAME --keep-days 0`
        assert wait_for(lambda: not store.db.execute("SELECT 1 FROM runs").fetchone(), timeout=15)
        assert sweeper.wait(timeout=15) == 0                           # nothing left: it ends
    finally:
        sweeper.kill()


def test_an_ended_run_is_kept_a_while_whatever_the_retention(tmp_path, monkeypatch):
    """Lab check (d): with nothing kept, a run's own sweeper removed it before its attach read its end ("no run on this
    host"). A run is never pruned within PRUNE_GRACE_S of its end (or of its last activity, for one whose coordinator
    died), so an attach or a fetch right after it ends finds it."""
    import perception.remote_coordinator as rc
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "root" / "coordinator"))
    store = Store(tmp_path / "root" / "coordinator")
    ended_run(store, "20261029-120000-aaaaaa", ago_s=5)
    ended_run(store, "20261029-120000-bbbbbb", ago_s=rc.PRUNE_GRACE_S + 60)
    assert rc.prune(store, 0, None) == ["20261029-120000-bbbbbb"]


def test_a_forced_rerun_clears_kept_replies_only_in_the_stores_own_folders(tmp_path):
    """Review of #66: `rerun --no-cache` walked kept-from/* through links, so a linked machine folder had the replies
    of another place deleted."""
    reg = Registry.load(NODES)
    coord = Coordinator(Store(tmp_path / "store"), reg, [SelfBackend()])
    doc = json.loads(graph_file(tmp_path, [work("b")]).read_text())
    run = coord.create_run(compile_graph(doc, reg), doc)
    elsewhere = tmp_path / "elsewhere" / run / "b"
    elsewhere.mkdir(parents=True)
    (elsewhere / ("a" * 64 + ".json")).write_text("{}")
    own = coord.store.root / "kept-from" / "lab" / run / "b"
    own.mkdir(parents=True)
    (own / ("b" * 64 + ".json")).write_text("{}")
    (coord.store.root / "kept-from" / "linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    coord.rerun(run, "b", use_cache=False)
    assert not own.exists() and list(elsewhere.iterdir())


def test_kept_replies_no_run_names_go_whenever_a_prune_looks(tmp_path, monkeypatch):
    """Review of #66: the replies of a run no row names any more (a prune stopped after its rows went) are removed by
    the next prune, whether or not it removes a run, from the store's own (kept/) and from each machine's
    (kept-from/MACHINE/). A run's own go with the run."""
    import perception.remote_coordinator as rc
    monkeypatch.setenv("PERCEPTION_HOME", str(tmp_path / "root" / "coordinator"))
    store = Store(tmp_path / "root" / "coordinator")
    here, gone = "20261029-120000-aaaaaa", "20261029-120000-cccccc"
    ended_run(store, here, ago_s=5)
    for base in ("kept", "kept-from/lab"):
        for run in (here, gone):
            (store.root / base / run / "a").mkdir(parents=True)
            (store.root / base / run / "a" / ("ab" * 32 + ".json")).write_text('{"reply":1}')
    left = lambda: sorted(p.relative_to(store.root).as_posix() for p in store.root.glob("kept*/**/*.json"))   # noqa: E731
    assert rc.prune(store, 7 * 86400, None) == []   # no run to remove: the replies no run names go all the same
    assert left() == [f"kept-from/lab/{here}/a/{'ab' * 32}.json", f"kept/{here}/a/{'ab' * 32}.json"]
    store.db.execute("UPDATE runs SET finished_at = finished_at - ? WHERE id=?", (rc.PRUNE_GRACE_S + 60, here))
    assert rc.prune(store, 0, None) == [here] and left() == []


def test_the_orchestrators_environment_on_a_pod_has_a_python_no_newer_than_this_machines(tmp_path, monkeypatch):
    """On a pod made for the run, a Python from the package's oldest to this machine's minor version, whose wheels its
    requirements have: a pod has no Python of its own, and uv downloaded the newest it knew, for which av had no wheel
    (2026-10-31). A lab server keeps any it has from 3.12 on: it may have no internet, and only a newer one (review of
    #53)."""
    from perception.pod_run import PodHost
    import subprocess as sp
    caps = Capabilities(platform=this_platform(), cpu_cores=8, memory_gb=32, accelerators={"cpu"}, vram_gb=0,
                        tools={"uv": "/opt/uv/uv", "ffmpeg": None, "ffprobe": None})
    def venv(host) -> str:
        remote = remote_run.Remote(host)
        remote.__dict__.update(requirements="anyio==4\n", copy="/srv/hp/pipelines/abc")   # cached properties, as if sent
        sent = []

        def sh(script, data=None, timeout=600, check=True):
            sent.append(script)
            return sp.CompletedProcess(script, 1 if script.startswith("test -e") else 0, b"", b"")
        monkeypatch.setattr(remote, "sh", sh)
        assert remote.interpreter.endswith("/bin/python")
        return sent[-1]
    pod = venv(PodHost("runpod", "root@pod", "/srv/hp", caps, time.time(), port=22, pod_keys=str(tmp_path)))
    assert f"--python '>=3.12,<{sys.version_info.major}.{sys.version_info.minor + 1}' " in pod
    assert "--python '>=3.12' " in venv(Host("lab", "lab", "/srv/hp", caps, time.time()))


def test_a_host_that_could_not_start_a_run_is_asked_before_its_inputs_are_sent(tmp_path, lab, capsys, monkeypatch):
    """A 45 minute video took a pod half an hour to receive before the pod's plan refused the run (no --allow-downloads,
    2026-12-31). The host is asked first, with the graph and no inputs: a node with no place there, and weights a run
    may not fetch, are refused with nothing of the run's sent, in words that say which it was."""
    rec = str(tmp_path / "rec")
    sent = lambda: sorted(p.name for p in (host_root(lab) / "objects").glob("*")) if (host_root(lab) / "objects").exists() else []
    node = {**work("a", record_dir=rec), "place": "native:cuda"}
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, [node])), "--allow-uploads")
    assert code == 1 and not of(out, "plan")[0]["ok"] and sent() == [], out
    assert "remote_coordinator check" in (lab / "argv.log").read_text() and "remote_coordinator start" not in (lab / "argv.log").read_text()

    token = "hf_" + "7e1d" * 8   # made up
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(remote_run, "hf_account", lambda t: "tester")
    keys_on(tmp_path)
    gated = [work("a", record_dir=rec), {"id": "g", "uses": "test.gated@1.0.0", "inputs": {"a": "$nodes.a.out"}, "config": {"record_dir": rec}}]
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, gated)), "--allow-uploads")
    problems = of(out, "error")[0]["problems"]
    assert code == 1 and sent() == [] and len(problems) == 1, out
    assert problems[0].startswith("g: its weights are not on this machine (test-gated-weights)") and "--allow-downloads" in problems[0]
    assert token not in (lab / "argv.log").read_text() and "remote_coordinator start" not in (lab / "argv.log").read_text()
    # allowed to fetch them: the same graph runs, the inputs sent after the host said it could
    code, out = perception(capsys, "remote", "run", "lab", str(graph_file(tmp_path, gated)), "--allow-uploads", "--allow-downloads")
    assert code == 0 and of(out, "run.finished")[0]["status"] == "succeeded" and len(sent()) >= 1, out
    log = (lab / "argv.log").read_text()
    assert log.rindex("remote_coordinator check") < log.rindex("remote_coordinator start")
