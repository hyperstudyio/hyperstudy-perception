"""The objects steps' three Claude Haiku 5.5 calls, with the bake-off's prompts and schemas (objects.py), the
vocabulary's rules changed (below). The names step (names.py) makes the first two, the link step (link.py) the third:

1. vocabulary: per shot, in order, its three keyframes and the names used in earlier shots (never later ones) -> up to
   MAX_OBJECTS concrete, trackable object names (no people or background). The bake-off ran this separately from the
   captions; PLAN.md §4 says the two passes over the same keyframes are to fold into one (RUN_ANYWHERE_PLAN.md 1b
   measures whether they should).
   Its rules differ from the bake-off's on what SAM 3 could not use. Clothing is no longer the vocabulary's: the
   bake-off's "only if notable; not ordinary shirts or pants" made clothing depend on the sample (14 clothing prompts in
   one OOO run, 57 in the next, on the same inputs) and never named a plain t-shirt; the body pass (garments.py) now asks
   for clothing on every person, so the vocabulary is told not to name what that finds. Names are generic detector
   nouns, as SAM 3 grounds them: "track jacket" found nothing in 10 shots of two runs, "full-face helmet" nothing in
   16 and 15, "yellow overshirt" nothing in 9. Patterns, prints, hair and wigs are not objects ("daisy pattern" gave
   10 one-track objects, each a daisy on a cardigan; a man's curly hair became a "curly wig").
2. name classes: the clip's whole name list, NAMES_A_CALL names a call (one call for a clip) -> each name's family, kind
   (individual / lookalike) and whether it is worn. A later call is given the families of the earlier ones.
3. crop check: per label, VERIFY_BATCH tracks a call, each track as three outlined moments side by side ->
   object / graphic / absent.

What leaves the machine: keyframes and crops of video frames, which show the people on screen (frames and faces, the
manifests' privacy.external_upload), and the names themselves. The vocabulary's calls go one at a time, as the bake-off
made them: each is told the names the shots before it used. The crop check's calls are independent of each other (each
judges its own tracks), so they go WORKERS at a time (fan_out), and their answers are put back in the calls' order.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json

from perception_node import NodeError


def check_classes(names: list[str], answer: list[dict]) -> dict[str, dict]:
    """The name classification's answer as {name: {family, kind, worn}}; ValueError unless it covers exactly these
    names. Families are compared in lower case."""
    classes = {c["name"].strip().lower(): {k: c[k] for k in ("family", "kind", "worn")} for c in answer}
    missing, extra = set(names) - set(classes), set(classes) - set(names)
    if missing or extra:
        raise ValueError(f"name classification does not match the vocabulary: missing {sorted(missing)}, "
                         f"unexpected {sorted(extra)}")
    for c in classes.values():
        c["family"] = c["family"].strip().lower()
    return classes


class NoneAnswered(ValueError):
    """A name classification's reply that answers none of the names it was asked."""


def answered(names: list[str], answer: list[dict], none_is_an_error: bool = False) -> dict[str, dict]:
    """The entries of a name classification's answer that are for these names, by name, the first for each (compared as
    check_classes compares them). ValueError, if asked for, when it answers none of them."""
    out = {}
    for e in answer:
        name = e["name"].strip().lower()
        if name in names and name not in out:
            out[name] = e
    if none_is_an_error and not out:
        raise NoneAnswered(f"the name classification answered none of {sorted(names)}: it answered "
                           f"{sorted({e['name'].strip().lower() for e in answer})}")
    return out


def check_views(answer: list[dict], n: int) -> dict[int, str]:
    """A crop check's verdict per view (1..n); ValueError unless it answers every view once."""
    verdicts = {a["view"]: a["verdict"] for a in answer}
    if sorted(verdicts) != list(range(1, n + 1)) or len(answer) != n:
        raise ValueError(f"the crop check answered views {sorted(a['view'] for a in answer)}, expected 1..{n}")
    return verdicts

MODEL = "claude-haiku-5-5"
PRICE_PER_MTOK = (0.10, 0.50)   # input, output (USD), prompts up to 100K tokens
MAX_OBJECTS = 8                 # names per shot; each is a separate SAM 3 text prompt on every frame
VERIFY_BATCH = 16               # tracks per crop-check call
WORKERS = 8                     # crop-check calls at once (prosody-captions makes its calls 8 at a time)

VOCAB_SCHEMA = {
    "type": "object",
    "properties": {"objects": {"type": "array", "items": {"type": "string"}}},
    "required": ["objects"],
    "additionalProperties": False,
}

VOCAB_RULES = """- Generic nouns a detector would understand: 1-2 words, singular, lower case, the plain name of \
the kind of thing (e.g. "bicycle", "ramp", "mug", "car", "helmet", "chair"), not a description of \
this one ("helmet", not "full-face helmet"; "cup", not "white paper cup").
- Never people, faces, hands or other body parts, and never hair, wigs or beards.
- Never patterns, prints, textures or decorations on something: name the thing they are on.
- Never generic background or scenery: wall, floor, ground, sky, grass, trees, forest, fog, \
road, water, light, shadow.
- Not clothing, shoes, hats, glasses or necklaces worn by people: those are found on every person \
separately. Other things worn or held are objects (e.g. "helmet", "glove", "earring", "ring", \
"watch", "bag", "microphone").
- On-screen text and logos are not objects.
- If an object of the same kind was named in an earlier shot, reuse exactly that phrase.
- Most prominent first. Return an empty list if there is nothing that fits."""   # also given to the captions call that names the objects (vlm.shot-captions-objects)

VOCAB_INSTRUCTIONS = f"""These are three frames from one shot of a video. List up to {MAX_OBJECTS} concrete \
physical objects that are clearly visible in the frames and could be outlined and tracked with a \
segmentation mask.

Rules:
{VOCAB_RULES}"""

NAMES_SCHEMA = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "family": {"type": "string"},
                       "kind": {"type": "string", "enum": ["individual", "lookalike"]}, "worn": {"type": "boolean"}},
        "required": ["name", "family", "kind", "worn"], "additionalProperties": False}}},
    "required": ["names"],
    "additionalProperties": False,
}

NAMES_INSTRUCTIONS = """These noun phrases were used to name objects in the shots of one video. Different \
shots sometimes name the same physical object differently ("pearl necklace" and "necklace"), and a \
detector sometimes attaches a name loosely ("white top" on a yellow jacket). Classify every name:

- family: a short common noun shared by all names that could refer to the same physical object. Group \
coarsely by what the thing is: everything worn on the upper body (shirt, t-shirt, top, tank top, cardigan, \
jacket, sweater) is one family, "upper-body clothing"; all necklaces are "necklace"; all chairs are "chair". \
Names that can never be the same object (a ring and a necklace, a car and a bicycle) get different families.
- kind: "individual" if a particular instance could be recognised again in another shot by its appearance \
(a specific bicycle, car, poster, laptop, or a person's jacket, hat or necklace); "lookalike" if it is \
scenery or usually comes in many near-identical copies that cannot be told apart (trees, bushes, posts, \
poles, pillars, street lamps, rocks, dirt mounds, power lines, ceiling lights).
- worn: true if it is worn or carried on a person's body (clothing, jewellery, glasses, hats, held bags).

Return every input name exactly once, spelled exactly as given."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"views": {"type": "array", "items": {
        "type": "object",
        "properties": {"view": {"type": "integer"},
                       "verdict": {"type": "string", "enum": ["object", "graphic", "absent"]}},
        "required": ["view", "verdict"], "additionalProperties": False}}},
    "required": ["views"],
    "additionalProperties": False,
}


def verify_instructions(label: str, n: int) -> str:
    return f"""Each of the {n} numbered images (view 1 to view {n}, in order) shows one tracked region of a \
video at three moments, left to right, with a yellow outline drawn around what a segmentation model labelled \
"{label}". For each view, judge what the outline mostly covers across the three moments:

- "object": a real physical {label}, or part of one, or the same broad kind of thing under a slightly \
different name (a jacket called a cardigan, trousers called jeans, a case called a box all count). Small items \
such as jewellery count when the outline sits where they are worn.
- "graphic": a digital graphic, animation, caption or picture added to the video in editing (overlaid \
images, icons, animated scenes), or something only depicted inside such a graphic. Physical things filmed by \
the camera are never "graphic".
- "absent": something else physical: a different kind of object, a body part, empty floor, wall, stage or \
lighting, or an unrecognisable blur.

Answer every view."""


def jpeg_block(data: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(data).decode()}}


def jpeg(rgb) -> bytes:
    """An RGB array as the bake-off encoded crop-check strips: PIL JPEG, quality 90. The track step encodes each strip
    once, and the link step sends those bytes."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def spent(tokens_in: int, tokens_out: int) -> float:
    return round((tokens_in * PRICE_PER_MTOK[0] + tokens_out * PRICE_PER_MTOK[1]) / 1e6, 4)


NAMES_A_CALL = 400   # names classed in one call: a reply's length is bounded, whatever the video's length
NAMES_ASKS = 2       # calls for one batch of names: the first, and one for the names its reply left out. Each has
                     # name_classes_max_tokens of the names it asks as its ceiling, so a batch costs NAMES_ASKS times
                     # its first call's ceiling at most. vlm.shot-captions-objects' estimate reserves that for a
                     # full batch (test_object_budget); a short clip's calls each have 4000 tokens that no shot's
                     # share covers, as before, and vision.objects-names' estimate is a flat rate a minute
NAME_TOKENS = 100    # a name's share of its call's ceiling: its entry (~25 tokens) and the thinking spent on it


def name_classes_max_tokens(n_names: int) -> int:
    """The ceiling on one name classification call: the bake-off's 4000 tokens and NAME_TOKENS a name. Haiku 5.5 thinks
    by default and max_tokens counts it, so a ceiling for the answer alone (40 a name) cut off a 45-minute video's
    names after every shot was captioned. Measured (2027-01-01, made-up names, effort medium, one call each): an
    entry is 30 tokens, and a call took 1928 tokens for 27 names, 5854 for 100 and 19127 for 400 (48 to 71 a name; the
    old ceiling was 18000 for 400); 400 more given the first call's 45 families took 18838 and made no new family. The ceiling is also the most the call can cost, which the captions step's
    estimate reserves NAMES_ASKS times over (vlm.shot-captions-objects' cost: NAME_TOKENS a name, 8 names a shot at
    most; a name a reply leaves out is asked for again)."""
    return 4000 + NAME_TOKENS * n_names


def name_batches(names: list[str]) -> list[list[str]]:
    """The names in calls of NAMES_A_CALL at most, so a reply's length does not grow with the video."""
    return [names[i:i + NAMES_A_CALL] for i in range(0, len(names), NAMES_A_CALL)]


def names_prompt(names: list[str], families: list[str]) -> str:
    """One call's prompt: a later call of a long vocabulary is told the families the earlier ones used, since a family
    groups names across the whole video."""
    earlier = ("\n\nFamilies already used for this video's other names (use one of these where it fits, exactly as "
               "written; make a new family only when none does):\n" + "\n".join(families)) if families else ""
    return NAMES_INSTRUCTIONS + earlier + "\n\nNames:\n" + "\n".join(names)


def reply_json(response):
    """The JSON a structured reply holds, or NodeError: refused, cut off at max_tokens, or with no text."""
    if response.stop_reason == "refusal":
        raise NodeError("input", f"refusal: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise NodeError("internal", "Haiku's reply reached max_tokens: its JSON is cut off")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise NodeError("internal", f"no text block in the response (stop_reason {response.stop_reason})")
    return json.loads(text)


def fan_out(fn, items, workers: int | None = None) -> list:
    """[fn(x) for x in items] on `workers` threads (WORKERS when not given), in order, raising the first failure:
    prosody-captions' style_captions.fan_out (a copy: that node's runner does not share this folder, Runner.shares). At
    most `workers` calls are submitted at a time, the next only once one has finished, so after a failure no call
    starts: those running finish (each billed call reports its spend itself) and the failure is raised. The results are
    in the items' order whatever order the calls finish in."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    items, workers = list(items), workers or WORKERS
    out, running, nxt = [None] * len(items), {}, 0
    with ThreadPoolExecutor(workers) as pool:   # on a failure, leaving it waits only for the calls already running
        while nxt < len(items) or running:
            while nxt < len(items) and len(running) < workers:
                running[pool.submit(fn, items[nxt])] = nxt
                nxt += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                out[running.pop(f)] = f.result()
    return out


class Haiku:
    """Structured Haiku calls, each billed through spend(tokens_in, tokens_out) as soon as it returns. The client is
    shared by fan_out's threads (the SDK's client is safe to share); spend must be too."""

    STREAM_FROM = 16000   # the SDK wants a long reply streamed (a non-streaming request could time out)

    def __init__(self, api_key: str, spend, keeper=None):
        """`keeper` (the node: kept, keep): each reply is kept as soon as it is paid for, and one kept for the same
        request is returned without a call (an attempt after a failure pays only for the calls not yet answered)."""
        import anthropic
        self.keeper = keeper
        self.client = anthropic.Anthropic(api_key=api_key)
        self.spend = spend

    def ask(self, content: list, schema: dict, max_tokens: int = 1000, accept=None):
        """`accept(reply)`: the caller's own check that the reply answers what was asked (every view, exactly these
        names), raising ValueError if not. A reply is kept only once it passes: one kept and then refused would be
        given again to every later attempt, which would fail the same way (review of #66). A kept reply that does not
        pass (kept by an earlier version) is asked for again."""
        import anthropic
        request = dict(model=MODEL, max_tokens=max_tokens, messages=[{"role": "user", "content": content}],
                       output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}})
        # what the reply answers: everything sent but the ceiling (the same question under a higher one)
        sent = {"call": "haiku", "model": MODEL, "output_config": request["output_config"],
                "content": hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()}
        # (one its caller does not accept is not an answer to this: asked again, and the new reply replaces it)
        if self.keeper is not None and (reply := self.keeper.kept(sent, schema["required"], accept)) is not None:
            return reply
        try:
            if max_tokens >= self.STREAM_FROM:
                with self.client.messages.stream(**request) as stream:
                    response = stream.get_final_message()
            else:
                response = self.client.messages.create(**request)
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            raise NodeError("transient", f"{type(e).__name__}: {e}") from None   # the SDK already retried twice
        except anthropic.AuthenticationError:
            raise NodeError("input", "the Anthropic API rejected the key (ANTHROPIC_API_KEY)") from None
        self.spend(response.usage.input_tokens, response.usage.output_tokens)   # billed even if the reply is then rejected
        reply = reply_json(response)
        if accept is not None:
            accept(reply)
        if self.keeper is not None:
            self.keeper.keep(sent, reply)
        return reply

    def vocabulary(self, images: list[bytes], earlier: set[str]) -> list[str]:
        prompt = f"{VOCAB_INSTRUCTIONS}\n\nNames used in earlier shots: {', '.join(sorted(earlier)) or '(none yet)'}"
        return self.ask([jpeg_block(b) for b in images] + [{"type": "text", "text": prompt}], VOCAB_SCHEMA)["objects"]

    def name_classes(self, names: list[str]) -> list[dict]:
        """Each name's entry, in the names' order. A reply may leave names out (one of a 45-minute video's, "paper
        bag", 2027-01-02: the whole step failed on it, after every shot was captioned): what it did answer stands, and
        the names it left out are asked for again, NAMES_ASKS calls a batch at most, each told the families so far. An
        entry for a name that was not asked for, or a second one for the same name, is not used.
        A reply that answers none of the names it was asked, or the batch's last that still leaves names out, fails
        the step and is not kept (Haiku.ask)."""
        answer, families = [], []
        for batch in name_batches(names):
            got, left = {}, batch
            for ask in range(1, NAMES_ASKS + 1):
                # a reply is kept only if it is an answer: to some of the names (what is left is then a smaller
                # question), and the batch's last call to all of them. One kept that left names out would be given
                # again to every later attempt, which would fail here without a call (review of #69)
                def accept(reply, left=left, last=ask == NAMES_ASKS):
                    new = answered(left, reply["names"], none_is_an_error=True)
                    if last and len(new) < len(left):
                        raise ValueError(f"name classification does not match the vocabulary: missing "
                                         f"{sorted(set(left) - set(new))} after {NAMES_ASKS} calls")
                reply = self.ask([{"type": "text", "text": names_prompt(left, families)}], NAMES_SCHEMA,
                                 max_tokens=name_classes_max_tokens(len(left)), accept=accept)
                new = answered(left, reply["names"])
                got.update(new)
                families += [f for f in dict.fromkeys(e["family"].strip().lower() for e in new.values()) if f not in families]
                left = [n for n in left if n not in got]
                if not left:
                    break
            answer += [got[n] for n in batch]
        return answer

    def check_crops(self, label: str, strips: list[bytes]) -> list[dict]:
        """strips: each track's crop-check image as JPEG (jpeg(), made by the track step)."""
        content = []
        for k, strip in enumerate(strips, 1):
            content += [{"type": "text", "text": f"view {k}"}, jpeg_block(strip)]
        content.append({"type": "text", "text": verify_instructions(label, len(strips))})
        return self.ask(content, VERIFY_SCHEMA, max_tokens=4000,
                        accept=lambda reply: check_views(reply["views"], len(strips)))["views"]
