"""What the object node checks before it spends: the memory a shot's SAM 3 session needs, the room the name
classification's reply has, and replies cut short (budget.py, haiku.py). Without the models or the API.
Run: uv run --no-project --with pytest --with numpy --with av==17.1.0 --with pillow --with-editable ./sdk pytest -q nodes/vision/objects"""

import json
from types import SimpleNamespace

import av
import numpy as np
import pytest

from budget import GB, segment_bytes, shot_frame_count, too_long
from conftest import level
from haiku import (MAX_OBJECTS, PRICE_PER_MTOK, NAME_TOKENS, NAMES_A_CALL, NAMES_ASKS, NAMES_INSTRUCTIONS, Haiku, name_batches, name_classes_max_tokens,
                   reply_json)
from perception_node import NodeError
from shot_frames import shot_frames


def reply(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, stop_details=None, content=[SimpleNamespace(type="text", text=text)])


def test_a_reply_is_its_json():
    assert reply_json(reply('{"objects": ["bicycle"]}')) == {"objects": ["bicycle"]}


def test_a_reply_cut_short_says_so():
    """A reply that reached max_tokens holds cut-off JSON: say so, not a JSON error."""
    with pytest.raises(NodeError, match="max_tokens") as e:
        reply_json(reply('{"names": [{"name": "yellow card', stop_reason="max_tokens"))
    assert e.value.code == "internal"


def test_a_refusal_is_the_inputs():
    with pytest.raises(NodeError) as e:
        reply_json(reply("", stop_reason="refusal"))
    assert e.value.code == "input"


def test_the_name_classification_has_room_for_every_name_and_for_thinking():
    """The bake-off's 4000 tokens and 100 a name: an entry is ~25, and the rest is the thinking Haiku 5.5 does by
    default, which max_tokens counts (40 a name, the answer's alone, cut off a 45-minute video's names)."""
    assert name_classes_max_tokens(0) == 4000
    for n in (27, 150, NAMES_A_CALL):
        assert name_classes_max_tokens(n) == 4000 + 100 * n
    assert name_classes_max_tokens(NAMES_A_CALL) <= 128000   # what the model can return at all
    entry = json.dumps({"name": "yellow cardigan", "family": "upper-body clothing", "kind": "individual", "worn": True})
    assert len(entry) / 3 < 40   # well under 40 tokens, at ~3 characters a token


def test_a_reply_is_kept_only_once_its_caller_accepts_it(tmp_path, monkeypatch):
    """Review of #66: a crop check that answers the wrong views is refused by its caller. Were it kept, every later
    attempt would be given it again and fail the same way; it is not, so the next attempt asks. And a kept reply the
    caller refuses (kept before this) is asked for again, the new one replacing it."""
    import json
    import sys
    import types
    from types import SimpleNamespace
    import pytest
    from perception_node import Node
    sdk = types.ModuleType("anthropic")   # the SDK's errors, as ask names them: the step tests run without it
    for name in ("RateLimitError", "InternalServerError", "APIConnectionError", "AuthenticationError"):
        setattr(sdk, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    replies = [[1, 2], [1, 2, 3]]   # the views each call answers, for 3 asked
    calls = []

    def create(**request):
        views = replies[len(calls)]
        calls.append(request)
        return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               content=[SimpleNamespace(type="text", text=json.dumps({"views": [{"view": v, "verdict": "yes"} for v in views]}))])

    node = Node.__new__(Node)
    node.request, node._replies_from = {"keep_dir": str(tmp_path / "kept")}, set()
    haiku = Haiku.__new__(Haiku)
    haiku.keeper, haiku.spend = node, lambda *a: None
    haiku.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    strips = [b"a", b"b", b"c"]
    with pytest.raises(ValueError, match="expected 1..3"):
        haiku.check_crops("chair", strips)
    assert not list((tmp_path / "kept").glob("*.json")) if (tmp_path / "kept").exists() else True   # refused: not kept
    assert [v["view"] for v in haiku.check_crops("chair", strips)] == [1, 2, 3] and len(calls) == 2
    [kept] = (tmp_path / "kept").glob("*.json")
    assert [v["view"] for v in haiku.check_crops("chair", strips)] == [1, 2, 3] and len(calls) == 2   # kept: not asked
    # one kept that its caller refuses is asked for again
    kept.write_text(json.dumps({"reply": {"views": [{"view": 1, "verdict": "yes"}]}}))
    replies.append([1, 2, 3])
    assert [v["view"] for v in haiku.check_crops("chair", strips)] == [1, 2, 3] and len(calls) == 3
    assert len(json.loads(kept.read_text())["reply"]["views"]) == 3
    # a reply of another machine's that the caller refuses was not used: the result is not that machine's word
    there = tmp_path / "from-lab"
    there.mkdir()
    (there / kept.name).write_text(json.dumps({"reply": {"views": [{"view": 1, "verdict": "yes"}]}}))
    kept.unlink()
    node.request["kept_from"] = [{"host": "lab", "dir": str(there)}]
    replies.append([1, 2, 3])
    assert [v["view"] for v in haiku.check_crops("chair", strips)] == [1, 2, 3] and len(calls) == 4
    assert node._replies_from == set()
    kept.unlink()
    (there / kept.name).write_text(json.dumps({"reply": {"views": [{"view": v, "verdict": "yes"} for v in (1, 2, 3)]}}))
    assert [v["view"] for v in haiku.check_crops("chair", strips)] == [1, 2, 3] and len(calls) == 4   # used: lab's word
    assert node._replies_from == {"lab"}


def test_the_steps_estimates_reserve_what_the_name_calls_can_cost():
    """A call's ceiling is the most it can cost, and a step's estimate is what the run's cap is checked against before
    it starts: the two are kept together. Shot captions with objects: a shot's caption (under $0.003 on Haiku at its
    4000 tokens) and its 8 names at most, under the $0.004 a shot its manifest reserves (each call's first 4000
    tokens, one call for 400 names, are within what is left: a shot's share is 4000 * 8 / 400 tokens)."""
    import re
    from pathlib import Path
    manifest = (Path(__file__).resolve().parents[2] / "vlm" / "shot-captions-objects" / "manifest.yaml").read_text()
    # a shot's names at most and its share of each call's first 4000 tokens, unrounded (review of #65: spent rounds
    # to 4 places, which the share alone is under)
    # NAMES_ASKS times: names a reply leaves out are asked for again, each call under the ceiling of the names it asks
    # (review of #69). A full batch's: a short clip's calls each have 4000 tokens no shot's share covers
    a_shot = NAMES_ASKS * (MAX_OBJECTS * NAME_TOKENS + 4000 * MAX_OBJECTS / NAMES_A_CALL) * PRICE_PER_MTOK[1] / 1e6
    captions = float(re.search(r"^cost: \{usd: \{claude-haiku-5-5: ([0-9.]+),", manifest, re.M).group(1))
    assert 0.003 + a_shot <= captions
    assert name_classes_max_tokens(NAMES_A_CALL) >= 2 * 19127   # twice what a call of 400 names was measured to take


def test_a_long_vocabulary_is_classed_in_calls_of_a_fixed_size_that_share_their_families():
    """A reply's length does not grow with the video: the names go NAMES_A_CALL at a time, and a later call is told the
    families the earlier ones used, as a family groups names across the whole video. A clip's vocabulary is one call,
    with the prompt it always had."""
    asked = []

    class Stub(Haiku):
        def __init__(self):
            pass

        def ask(self, content, schema, max_tokens=0, accept=None):
            text = content[0]["text"]
            names = text.split("\n\nNames:\n")[1].split("\n")
            asked.append((text, max_tokens, names))
            # "Chair ": a family is listed to later calls as it is compared (lower case, no space around it)
            return {"names": [{"name": n, "family": "Chair " if n.startswith("chair") else f"family of call {len(asked)}",
                               "kind": "individual", "worn": False} for n in names]}

    few = ["necklace", "pearl necklace"]
    assert [e["name"] for e in Stub().name_classes(few)] == few
    assert asked[0][0] == NAMES_INSTRUCTIONS + "\n\nNames:\n" + "\n".join(few) and len(asked) == 1
    asked.clear()
    many = sorted(f"chair {i}" for i in range(NAMES_A_CALL)) + sorted(f"thing {i}" for i in range(NAMES_A_CALL + 5))
    answer = Stub().name_classes(many)
    assert [e["name"] for e in answer] == many and [len(a[2]) for a in asked] == [NAMES_A_CALL, NAMES_A_CALL, 5]
    assert name_batches(many) == [a[2] for a in asked]
    assert "Families already used" not in asked[0][0]
    assert asked[1][0].split("\n\nNames:\n")[0].endswith("\nchair")                       # the first call's one family
    assert asked[2][0].split("\n\nNames:\n")[0].endswith("\nchair\nfamily of call 2")     # each once, in order
    assert all(limit == name_classes_max_tokens(len(names)) for _, limit, names in asked)


def test_a_shots_frames_are_counted_as_shot_frames_counts_them(clip):
    with av.open(str(clip.path)) as c:
        for start, end in ((0.5, 1.5), (0.2, 0.55), (1.5, 2.0)):
            assert shot_frame_count(start, end, 6) >= len(shot_frames(c, start, end, 6)[1])
    assert shot_frame_count(0.0, 600.0, 6) == 3600


def test_a_sam3_session_holds_every_frame_of_its_shot():
    """Per 1080p frame: the RGB frame and the processor's stacked copy (6.2 MB each), its 1008x1008 float32 resize
    (12.2 MB), and the session's bfloat16 store (6.1 MB)."""
    per_frame = segment_bytes(1, 1920, 1080, 2)
    assert per_frame == 2 * 1920 * 1080 * 3 + 1008 * 1008 * 3 * 4 + 1008 * 1008 * 3 * 2
    assert segment_bytes(3600, 1920, 1080, 2) / GB == pytest.approx(3600 * per_frame / GB)   # a 10-minute take: ~110 GB


def test_a_shot_too_long_for_this_machine_is_named_before_anything_runs():
    shots = [{"index": 0, "start": 0.0, "end": 5.0}, {"index": 1, "start": 5.0, "end": 605.0}, {"index": 2, "start": 605.0, "end": 610.0}]
    long = too_long(shots, 6, 1920, 1080, 2, memory=64 * GB)
    assert long is not None and long["index"] == 1 and long["frames"] == 3600 and long["gb"] > 64
    assert too_long(shots[:1] + shots[2:], 6, 1920, 1080, 2, memory=64 * GB) is None
    assert too_long(shots, 1, 1920, 1080, 2, memory=64 * GB) is None   # at 1 fps the long take fits


def test_only_the_frames_asked_for_are_kept(clip):
    """The embedding pass needs a few frames per track, not the shot: the others are not converted or held."""
    with av.open(str(clip.path)) as c:
        frames, times = shot_frames(c, 0.5, 1.5, 6, wanted={0.667, 1.333})
    assert times == [0.5, 0.667, 0.833, 1.0, 1.167, 1.333]
    assert [f is None for f in frames] == [True, False, True, True, True, False]
    assert int(np.argmin([abs(float(frames[1].mean()) - level(i)) for i in range(20)])) == 7


def test_names_a_reply_leaves_out_are_asked_for_again_and_what_it_answered_stands(tmp_path, monkeypatch):
    """A 45-minute video's names came back without one of them ("paper bag"), which failed the whole captions step
    after every shot was captioned and paid for. Made-up names; the real ask and keeper, a stand-in client."""
    import sys
    import types
    from perception_node import Node
    sdk = types.ModuleType("anthropic")   # the SDK's errors, as ask names them: the step tests run without it
    for name in ("RateLimitError", "InternalServerError", "APIConnectionError", "AuthenticationError"):
        setattr(sdk, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    node = Node.__new__(Node)
    node.request, node._replies_from = {"keep_dir": str(tmp_path / "kept")}, set()
    sent = []

    def client(skips):
        def create(**request):
            names = request["messages"][0]["content"][0]["text"].split("\n\nNames:\n")[1].split("\n")
            sent.append(names)
            entry = lambda n, family="things": {"name": f" {n.title()} ", "family": family, "kind": "individual", "worn": False}
            skip = skips.pop(0) if skips else []
            if skip == "not json":
                return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason="end_turn",
                                             content=[types.SimpleNamespace(type="text", text="{")])
            # also an entry nobody asked for, and a second one for a name: neither is used
            reply = [entry(n) for n in names if n not in skip] + [entry("unasked")] + [entry(n, "second") for n in names[:1] if n not in skip]
            return types.SimpleNamespace(usage=types.SimpleNamespace(input_tokens=1, output_tokens=1), stop_reason="end_turn",
                                         content=[types.SimpleNamespace(type="text", text=json.dumps({"names": reply}))])
        return types.SimpleNamespace(messages=types.SimpleNamespace(create=create))

    def haiku(skips):
        h = Haiku.__new__(Haiku)
        h.keeper, h.spend, h.client = node, lambda i, o: None, client(skips)
        return h

    names = ["mug", "paper bag", "ramp"]
    # it never answers "paper bag": the step fails saying what the second reply answered instead, having kept only
    # the reply that answered something
    with pytest.raises(ValueError, match=r"answered none of \['paper bag'\]: it answered \['unasked'\]"):
        haiku([["paper bag"]] * NAMES_ASKS).name_classes(names)
    assert sent == [names, ["paper bag"]] and len(list((tmp_path / "kept").glob("*.json"))) == 1
    # a second reply that answers some of what was left, but not all: the batch's calls are spent, and that reply is
    # not kept either, so the next attempt asks its question again
    sent.clear()
    before = len(list((tmp_path / "kept").glob("*.json")))
    with pytest.raises(ValueError, match=r"missing \['lamp'\] after 2 calls"):
        haiku([["kettle", "lamp"], ["lamp"]]).name_classes(["jug", "kettle", "lamp"])
    assert sent == [["jug", "kettle", "lamp"], ["kettle", "lamp"]]
    assert len(list((tmp_path / "kept").glob("*.json"))) == before + 1   # the first reply only
    sent.clear()
    assert len(haiku([]).name_classes(["jug", "kettle", "lamp"])) == 3 and sent == [["kettle", "lamp"]]
    sent.clear()
    # the next attempt: the first reply is the one kept (no call), and the name left out is asked for in a new call
    sent.clear()
    answer = haiku([]).name_classes(names)
    assert sent == [["paper bag"]]
    assert [e["name"].strip().lower() for e in answer] == names and [e["family"] for e in answer] == ["things"] * 3
    assert len(list((tmp_path / "kept").glob("*.json"))) == 4   # two replies a batch of names, this one's and jug's
    # a reply that is not JSON is not a reply that left names out: the step fails on it, once, saying so (review of #69)
    sent.clear()
    with pytest.raises(json.JSONDecodeError):
        haiku(["not json"]).name_classes(["kettle", "lamp"])
    assert len(sent) == 1
