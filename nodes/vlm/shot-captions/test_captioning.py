"""The captions call (captioning.caption) with Claude stood in for: a reply cut off at max_tokens is said so, not
parsed (its JSON is incomplete), and is still billed.
Run: uv run --no-project --with pytest --with-editable ./sdk pytest -q nodes/vlm/shot-captions"""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def anthropic(monkeypatch):
    m = types.ModuleType("anthropic")
    for name in ("RateLimitError", "InternalServerError", "APIConnectionError", "AuthenticationError"):
        setattr(m, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", m)


def client(stop_reason: str, text: str):
    reply = SimpleNamespace(stop_reason=stop_reason, stop_details=None, content=[SimpleNamespace(type="text", text=text)],
                            usage=SimpleNamespace(input_tokens=1000, output_tokens=4000))
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **request: reply))


def test_a_reply_cut_off_at_max_tokens_is_said_so_and_billed(anthropic):
    import captioning
    from perception_node import NodeError
    billed = []
    with pytest.raises(NodeError, match="max_tokens") as e:
        captioning.caption(client("max_tokens", '{"description": "Two people'), "claude-haiku-5-5", "low", "prompt", [],
                           lambda n_in, n_out: billed.append((n_in, n_out)))
    assert e.value.code == "internal" and billed == [(1000, 4000)]
    assert captioning.caption(client("end_turn", '{"description": "x"}'), "claude-haiku-5-5", "low", "prompt", [],
                              lambda *_: None) == {"description": "x"}


def node_keeping(tmp_path, keep: bool = True):
    from perception_node import Node
    request = {"protocol": 1, "run": "r", "node": "captions", "attempt": 1, "inputs": {}, "config": {},
               "out_dir": str(tmp_path / "out"), "keep_dir": str(tmp_path / "kept") if keep else None}
    (tmp_path / "request.json").write_text(json.dumps(request))
    return Node(["--request", str(tmp_path / "request.json")])


def test_a_caption_paid_for_is_kept_and_not_asked_for_again(anthropic, tmp_path):
    """A step that failed after its captions were paid for (a later call cut off, its pod lost) pays for none of them
    again: each reply is kept under what was sent, and another attempt of the run's step finds it. Anything else sent
    (another prompt, image, model, effort or schema) is another question."""
    import captioning
    asked, billed = [], []
    whole = lambda text: {**{k: [] for k in captioning.SCHEMA["required"]}, "description": text}   # noqa: E731

    def create(**request):
        asked.append(request)
        return SimpleNamespace(stop_reason="end_turn", stop_details=None, usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                               content=[SimpleNamespace(type="text", text=json.dumps(whole(f"reply {len(asked)}")))])
    ai = SimpleNamespace(messages=SimpleNamespace(create=create))
    spend = lambda n_in, n_out: billed.append((n_in, n_out))   # noqa: E731
    first = node_keeping(tmp_path)
    assert captioning.caption(ai, "claude-haiku-5-5", "low", "prompt", [b"jpeg"], spend, None, first) == whole("reply 1")
    again = node_keeping(tmp_path)   # the next attempt: another process, the same folder
    assert captioning.caption(ai, "claude-haiku-5-5", "low", "prompt", [b"jpeg"], spend, None, again) == whole("reply 1")
    assert len(asked) == 1 and billed == [(10, 5)]
    for changed in (dict(prompt="another"), dict(images=[b"other"]), dict(model="claude-opus-5-5"), dict(effort="high")):
        args = {"model": "claude-haiku-5-5", "effort": "low", "prompt": "prompt", "images": [b"jpeg"], **changed}
        captioning.caption(ai, args["model"], args["effort"], args["prompt"], args["images"], spend, None, again)
    assert len(asked) == 5
    assert [p.name for p in (tmp_path / "kept").iterdir() if p.name.startswith(".")] == []   # each moved into place whole
    # a kept file without what the schema requires is no reply to this: asked again
    [first_file] = [p for p in (tmp_path / "kept").iterdir() if "reply 1" in p.read_text()]
    first_file.write_text(json.dumps({"reply": {"description": "half"}}))
    assert captioning.caption(ai, "claude-haiku-5-5", "low", "prompt", [b"jpeg"], spend, None, again) == whole("reply 6")
    # a reply cut off is paid for and not kept; with no folder from the coordinator nothing is kept, and it is asked
    cut = SimpleNamespace(messages=SimpleNamespace(create=lambda **r: SimpleNamespace(
        stop_reason="max_tokens", stop_details=None, usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        content=[SimpleNamespace(type="text", text='{"description": "cu')])))
    with pytest.raises(Exception, match="max_tokens"):
        captioning.caption(cut, "claude-haiku-5-5", "low", "cut off", [], spend, None, again)
    assert again.kept({"call": "caption", "model": "claude-haiku-5-5", "effort": "low", "prompt": "cut off",
                       "schema": captioning.SCHEMA, "images": []}) is None
    (tmp_path / "other").mkdir()
    none = node_keeping(tmp_path / "other", keep=False)
    captioning.caption(ai, "claude-haiku-5-5", "low", "prompt", [b"jpeg"], spend, None, none)
    assert len(asked) == 7


def test_a_kept_file_that_is_not_a_reply_is_asked_for_again(tmp_path):
    node = node_keeping(tmp_path)
    node.keep({"q": 1}, {"a": 1})
    [path] = (tmp_path / "kept").iterdir()
    assert node.kept({"q": 1}) == {"a": 1} and node.kept({"q": 2}) is None
    path.write_text("{not json")
    assert node.kept({"q": 1}) is None
    path.unlink()
    path.symlink_to(tmp_path / "request.json")   # never read through a link
    assert node.kept({"q": 1}) is None
