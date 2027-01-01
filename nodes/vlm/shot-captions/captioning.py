"""The shot captions' code (vlm.shot-captions, node.py), shared with the step that also names the things on screen in the
same call (vlm.shot-captions-objects, which imports it: its runner shares this folder). Ported from
pipeline/bakeoff/caption.py (Claude Haiku 5.5 with the face roster: 126 of 135 boxed people named on OOO, about $0.04 a
clip). Each shot sees its three keyframes, with tracked faces boxed and labelled, the speech that starts inside it, the
people seen so far and the previous shot's description; never anything from later shots. That chaining is why the calls
run in order rather than as a Message Batch.

run() writes the shots layer with captions (it refines the decode node's shots layer) and the on-screen text layer.
Another step adds to each call with `more` (text after the prompt, and properties in the reply's schema) and reads each
reply with `each`.
"""

import base64
import hashlib
import io
import json
import time

from perception_node import NodeError

PRICE_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.00, 20.00)}   # input, output (USD)

SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "setting": {"type": "string"},
        "people": {"type": "array", "items": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "appearance": {"type": "string"}, "action": {"type": "string"},
                           "speaking": {"type": "boolean"}},
            "required": ["label", "appearance", "action", "speaking"], "additionalProperties": False}},
        "onscreen_text": {"type": "array", "items": {"type": "string"}},
        "mood": {"type": "string"},
    },
    "required": ["description", "setting", "people", "onscreen_text", "mood"],
    "additionalProperties": False,
}

INSTRUCTIONS = """You are writing one entry of a time-coded description track for a short film. \
An AI participant will read these entries while watching alongside people, so each entry must \
say what someone watching would see and hear during THIS shot only.

Rules:
- Describe only what is visible in the keyframes or audible in the transcript lines for this shot. \
Do not guess what happens later or why, and do not describe earlier shots again.
- people: everyone visible. Reuse a label from the roster when it is clearly the same person; \
otherwise use the next unused letter ("Person A", "Person B", ...). Never use a real name unless \
the name is spoken in the transcript or written on screen.
- onscreen_text: legible text in the frames, verbatim; [] if none.
- description: 1-3 plain present-tense sentences. setting and mood: a short phrase each.
Return only the JSON object."""

FACES_INSTRUCTIONS = """Face tracking has already identified people. Labelled boxes are drawn on the \
keyframes. Use exactly these labels for the boxed people and the roster below; do not invent new \
labels for them. Someone visible but not boxed (back turned, too small) may be described without a \
label, or as "Unlabelled person" in people. The boxes and labels were added for you; they are not \
part of the film, so never describe or mention them."""

BOX_COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45"]
MAX_WORD_SECONDS = 2.0   # a longer "word" is an alignment failure that absorbed preceding silence or music


def label(person_id: str) -> str:
    return person_id.split(":", 1)[1]


def shot_speech(shot, words) -> str:
    lines = []
    for w in words:
        onset = w["end"] - 0.4 if w["end"] - w["start"] > MAX_WORD_SECONDS else w["start"]
        if not shot["start"] <= onset < shot["end"]:
            continue
        speaker = label(w["voice"]) if w.get("voice") else "SPEAKER"
        if lines and lines[-1]["speaker"] == speaker:
            lines[-1]["words"].append(w["w"])
        else:
            lines.append({"t": onset, "speaker": speaker, "words": [w["w"]]})
    return "\n".join(f"[{l['t']:.1f}s {l['speaker']}] {' '.join(l['words'])}" for l in lines) or "(no speech)"


def labelled_keyframes(shot, keyframes_dir, faces, width) -> list[bytes]:
    """Each keyframe with every tracked, assigned face within 0.2 s of it boxed and labelled."""
    from PIL import Image, ImageDraw

    people = [p["id"] for p in faces["people"]]
    colour = {p: BOX_COLOURS[i % len(BOX_COLOURS)] for i, p in enumerate(people)}
    out = []
    root = keyframes_dir.resolve()
    for kf in shot["keyframes"]:
        path = (keyframes_dir / kf["file"].removeprefix("assets/")).resolve()   # follows links: one out is caught too
        if not path.is_relative_to(root):
            raise NodeError("input", f"keyframe {kf['file']} is outside the keyframes input; only those images are sent")
        image = Image.open(path).convert("RGB")
        scale = image.width / width
        draw = ImageDraw.Draw(image)
        for track in faces["tracks"]:
            if track["person"] is None:   # unattributed faces are not labelled for the model
                continue
            near = [s for s in track["samples"] if abs(s["t"] - kf["t"]) <= 0.2]
            if not near:
                continue
            x, y, w, h = (v * scale for v in min(near, key=lambda s: abs(s["t"] - kf["t"]))["box"])
            name, c = label(track["person"]), colour[track["person"]]
            draw.rectangle([x, y, x + w, y + h], outline=c, width=3)
            top = max(0, y - 18)
            draw.rectangle([x, top, x + 8 * len(name) + 6, top + 18], fill=c)
            draw.text((x + 3, top + 2), name, fill="white")
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        out.append(buf.getvalue())
    return out


def caption(client, model, effort, prompt, images, spend, schema=None, keeper=None):
    """One shot's caption. `keeper` (the node: kept, keep): a reply is kept as soon as it is paid for, and a reply kept
    for the same model, effort, prompt, images and schema is returned without a call (an attempt after a failure)."""
    import anthropic

    sent = {"call": "caption", "model": model, "effort": effort, "prompt": prompt, "schema": schema or SCHEMA,
            "images": [hashlib.sha256(b).hexdigest() for b in images]}
    if keeper is not None and (reply := keeper.kept(sent, sent["schema"]["required"])) is not None:
        return reply
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(b).decode()}}
               for b in images] + [{"type": "text", "text": prompt}]
    try:
        response = client.messages.create(model=model, max_tokens=4000, messages=[{"role": "user", "content": content}],
                                          output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema or SCHEMA}})
    except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
        raise NodeError("transient", f"{type(e).__name__}: {e}") from None   # the SDK already retried twice
    except anthropic.AuthenticationError:
        raise NodeError("input", "the Anthropic API rejected the key (ANTHROPIC_API_KEY)") from None
    spend(response.usage.input_tokens, response.usage.output_tokens)   # billed even if the reply is then rejected
    if response.stop_reason == "refusal":
        raise NodeError("input", f"refusal: {response.stop_details}")
    if response.stop_reason == "max_tokens":   # as haiku.reply_json: the JSON is cut off
        raise NodeError("internal", f"{model}'s caption reached max_tokens: its JSON is cut off")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise NodeError("internal", f"no text block in the response (stop_reason {response.stop_reason})")
    reply = json.loads(text)
    if keeper is not None:
        keeper.keep(sent, reply)
    return reply


def spent(model, tokens_in, tokens_out):
    price = PRICE_PER_MTOK[model]
    return round((tokens_in * price[0] + tokens_out * price[1]) / 1e6, 4)


def run(node, more=None, each=None, schema_more=None):
    """Caption every shot and write the shots and text layers. `more(shot)`: text added at the end of the shot's prompt;
    `schema_more`: properties added to the reply's schema (each required); `each(shot, reply)`: called with every
    reply, in order. Returns the captions' spend: USD and tokens (usd, tokens_in, tokens_out), which is what the step
    reports; a step that makes other calls adds its own to them."""
    schema = SCHEMA if not schema_more else {**SCHEMA, "properties": {**SCHEMA["properties"], **schema_more},
                                            "required": SCHEMA["required"] + list(schema_more)}
    import anthropic

    c = node.config
    model, effort = c["model"], c["effort"]
    client = anthropic.Anthropic(api_key=node.secret("ANTHROPIC_API_KEY"))
    shots_doc = node.input_json("shots")
    words = node.input_json("transcript")["words"]
    faces = node.input_json("faces")
    width = node.input_json("media")["width"]
    keyframes_dir = node.input("keyframes")
    first_seen = {p["id"]: p["first_seen"] for p in faces["people"]}

    roster, previous, t0 = {}, None, time.time()
    shots, texts, totals = [], [], {"in": 0, "out": 0, "calls": 0}

    def spend(n_in, n_out):
        """The running total after every billed call: if a later shot fails, the response still reports it."""
        totals.update({"in": totals["in"] + n_in, "out": totals["out"] + n_out, "calls": totals["calls"] + 1})
        node.usage(usd=spent(model, totals["in"], totals["out"]), tokens_in=totals["in"], tokens_out=totals["out"], calls=totals["calls"])

    for shot in shots_doc["shots"]:
        seen = [label(p) for p, t in first_seen.items() if t is not None and t < shot["end"]]   # never people who appear later
        roster_text = "\n".join(f"- {k}: {v}" for k, v in roster.items()) or "(nobody yet)"
        prompt = (f"{INSTRUCTIONS}\n\nShot {shot['index']} runs {shot['start']:.1f}s to {shot['end']:.1f}s. "
                  f"Keyframes are at {', '.join(str(k['t']) + 's' for k in shot['keyframes'])}.\n\n"
                  f"Speech during this shot:\n{shot_speech(shot, words)}\n\nPeople seen in earlier shots:\n{roster_text}\n\n"
                  f"Previous shot: {previous or '(this is the first shot)'}\n\n{FACES_INSTRUCTIONS}\n\nFace roster so far:\n"
                  + ("\n".join(f"- {s}" for s in seen) or "(nobody yet)")) + (more(shot) if more else "")
        cap = caption(client, model, effort, prompt, labelled_keyframes(shot, keyframes_dir, faces, width), spend, schema, node)
        if each:
            each(shot, cap)
        for person in cap["people"]:
            roster.setdefault(person["label"], person["appearance"])
        previous = cap["description"]
        shots.append({**shot, "caption": {"description": cap["description"], "setting": cap["setting"], "mood": cap["mood"],
                                          "people": cap["people"], "model": model}})
        for string in cap["onscreen_text"]:   # the same string in consecutive shots is one item
            same = next((t for t in reversed(texts) if t["text"] == string and t["end"] == shot["start"]), None)
            if same:
                same["end"] = shot["end"]
            else:
                texts.append({"id": f"text:{len(texts)}", "text": string, "start": shot["start"], "end": shot["end"], "box": None})

    node.model(model, licence_mode="api-terms", licence="Anthropic API terms")
    node.model("PySceneDetect AdaptiveDetector", licence_mode="commercial-ok", licence="BSD-3-Clause")   # the shots it refines
    timings = {"captions_s": round(time.time() - t0, 1)}
    node.write_json("shots", "shots.json", {**shots_doc, "producer": node.producer(timings=timings, device="Anthropic API"), "shots": shots})
    node.write_json("text", "text.json", {"layer": "text", "schema_version": "0.1.0",
                                          "producer": node.producer(timings=timings, device="Anthropic API"), "items": texts})
    return {"usd": spent(model, totals["in"], totals["out"]), "tokens_in": totals["in"], "tokens_out": totals["out"]}
