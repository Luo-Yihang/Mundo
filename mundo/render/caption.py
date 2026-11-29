"""Scene descriptions written by a vision-language model (Qwen3-VL-8B-Instruct).

Two things are written: a description of the place from its photos (once per scene), and for every chunk a timeline of
what the camera does and what it passes or reveals. The camera's moves and the objects in frame come from geometry
(the path and the proxy), so the model only has to say how those things really look.
"""

from __future__ import annotations

import json
import re

import numpy as np
from PIL import Image

from .. import CHUNK, FPS, STEP
from .contexts import STRUCTURE

SYSTEM = (
    "Describe only supplied visible evidence. Do not invent people, animals, vehicles, objects, text or sounds that the pictures do not show. "
    "Return JSON only, without markdown."
)
SCENE = """These photographs show ONE part of a static place: what one camera move of a video passes through. Write a factual appearance description of THIS PART ONLY, used to condition a video model that re-renders it: name only what these photographs show; the rest of the place is out of view and must not be mentioned. Return JSON only, in English, with exactly these keys:
- "scene": one noun phrase starting with "the same", 25-60 words: the kind of place, its layout, distinctive architecture, main furniture or landmarks, notable colors and materials, and the light.
- "short": a 2-6 word noun phrase naming the place, starting with "this".
- "subjects": 1-3 sentences defining the 3-6 most recognisable objects or architectural features with their colors and materials, and any people, animals or vehicles that are visible.
- "counts": one sentence fixing counts of what is visible, e.g. "There are no people, animals or vehicles in the scene."
- "materials": one or two sentences about the materials, colors and lighting to keep, starting with "Preserve".
Objects that the 3D layout puts in view here (labels may be imprecise): """
SCENE_KEYS = ("scene", "short", "subjects", "counts", "materials")


def parse_json(text):
    """The first JSON object in a model reply (tolerating a markdown fence or trailing prose)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]


class Captioner:
    """Qwen3-VL-8B-Instruct, which describes the scene and each chunk of the camera path from pictures."""

    def __init__(self, model, device="cuda:0"):
        """model: folder of Qwen3-VL-8B-Instruct."""
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.processor.image_processor.size = {
            "shortest_edge": 65536,
            "longest_edge": 110592,
        }  # pixel budget per picture
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", local_files_only=True
        ).eval()

    def generate(self, requests, max_tokens=420):
        """requests: [(content list in chat-template form, [PIL images])] -> one reply each (greedy decoding)."""
        texts, images = [], []
        for content, ims in requests:
            texts.append(
                self.processor.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            images += ims
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
        return self.processor.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)

    def ask(self, requests, validate, max_tokens=420, retries=2, strict=True):
        """Replies parsed as JSON and checked by `validate` (one callable, or one per request; it returns the cleaned
        value or raises); a reply that fails is asked again with the reason, and after `retries` the failure is raised
        (`strict`) or returned as None."""
        results, pending, notes = [None] * len(requests), list(range(len(requests))), {}
        validators = validate if isinstance(validate, list) else [validate] * len(requests)
        for _ in range(retries + 1):
            batch = []
            for i in pending:
                content, ims = requests[i]
                if i in notes:
                    content = content[:-1] + [
                        {
                            "type": "text",
                            "text": content[-1]["text"]
                            + f"\nYour previous reply was rejected: {notes[i]}. Reply again with valid JSON only.",
                        }
                    ]
                batch.append((content, ims))
            failed = []
            for i, reply in zip(pending, self.generate(batch, max_tokens)):
                try:
                    results[i] = validators[i](parse_json(reply))
                except (ValueError, KeyError, TypeError, AssertionError) as e:
                    notes[i] = str(e)[:200] or type(e).__name__
                    failed.append(i)
            pending = failed
            if not pending:
                return results
        if strict:
            raise ValueError(
                f"the captioner did not return valid JSON for requests {pending}: {[notes[i] for i in pending]}"
            )
        return results

    def describe_parts(self, scene, photo_lists, label_lists):
        """One {'scene', 'short', 'subjects', 'counts', 'materials', 'views'} per chunk, each written from that chunk's
        own context photographs and the labels of the objects its layout frames contain: a chunk's prompt may only
        name what the chunk can see."""
        requests = []
        for photos, labels in zip(photo_lists, label_lists):
            picks = list(photos) or [0]
            content = [{"type": "image"} for _ in picks] + [{"type": "text", "text": SCENE + "; ".join(labels[:40])}]
            requests.append((content, [_small(scene.context_image(i)) for i in picks]))

        def validate(value):
            out = {k: " ".join(str(value[k]).split()) for k in SCENE_KEYS}
            assert all(len(v.split()) >= 2 for v in out.values()), "every key needs a real phrase"
            assert out["scene"].lower().startswith("the same"), '"scene" must start with "the same"'
            out["scene"] = out["scene"].rstrip(".")
            out["short"] = out["short"].rstrip(".")
            return out

        return [dict(d, views=list(photos)) for d, photos in zip(self.ask(requests, validate), photo_lists)]

    def describe_chunks(self, scene, c2w, K, selections, frames, total_chunks=None):
        """Per chunk: the appearance description of the part of the place the chunk passes through (describe_parts,
        from the chunk's own context photographs) and {'timeline': [{'start', 'end', 'text'}], 'details': str}: what the
        camera does and what it passes. `selections` are the chunk records of contexts.Selector.select; `frames` the
        (n, H, W, 3) proxy frames. Returns (descriptions, texts)."""
        contents = [chunk_contents(scene, c2w, K, w) for w in range(len(selections))]
        descriptions = self.describe_parts(
            scene, [sel.get("core") or sel["context_index"] for sel in selections], [seen for _, _, seen in contents]
        )
        requests, spans = [], []
        for w, (sel, description, (samples, comp, _)) in enumerate(zip(selections, descriptions, contents)):
            s0 = STEP * w
            beats = camera_beats(c2w[s0 : s0 + CHUNK])
            spans.append(beats)
            ask = (
                "You write the camera-timeline part of a prompt for a video model that re-renders a real place along a planned camera path. "
                f"Place: {description['scene']}. Subjects: {description['subjects']}\n"
                f"This is part {w + 1} of {total_chunks or len(selections)} (local time 0.00-{CHUNK / FPS:.2f} s, {FPS} fps). "
                f"Planned camera moves: {json.dumps([f'{a:.2f}-{b:.2f}s: {t}' for a, b, t in beats])}.\n"
                f"What the camera frame contains at local times (from the 3D layout; labels may be imprecise): {json.dumps(comp)}.\n"
                "The attached pictures show the real appearance of this part of the place (the first pictures) and the coarse layout frames "
                "of the planned view at the start, one third, two thirds and the end (the last four; flat colours = layout only).\n"
                f'Return JSON {{"timeline": [{{"start": seconds, "end": seconds, "text": "..."}}], "details": "..."}}: timeline = {len(beats)} consecutive '
                f"segments with exactly the start and end times of the planned camera moves, each one or two sentences naming what the camera "
                "does and the specific real objects it passes or reveals, where they sit in frame, and their real materials and colours as seen in "
                "the pictures; details = one sentence about the light and atmosphere in this part. Everything is perfectly still; never mention "
                "the layout colours, boxes or proxies; never invent objects that are not in the pictures or the layout list."
            )
            pictures = [_small(scene.context_image(i)) for i in (sel.get("core") or sel["context_index"])[:3]] + [
                _small(Image.fromarray(frames[t])) for t in samples
            ]
            requests.append(([{"type": "image"} for _ in pictures] + [{"type": "text", "text": ask}], pictures))

        def validator(beats):
            def validate(value):
                timeline = value["timeline"]
                assert isinstance(timeline, list) and len(timeline) == len(beats), (
                    f"timeline needs exactly {len(beats)} segments"
                )
                out = []
                for (a, b, _), seg in zip(beats, timeline):
                    text = " ".join(str(seg["text"]).split())
                    assert len(text.split()) >= 6, "every segment needs a full sentence"
                    assert not re.search(
                        r"\b(prox(y|ies)|layout colou?rs?|coarse box(es)?|bounding box(es)?|placeholders?|flat colou?rs?)\b",
                        text,
                        re.I,
                    ), "do not mention proxies, placeholders or layout colours"
                    out.append(dict(start=round(a, 3), end=round(b, 3), text=text))
                details = " ".join(str(value.get("details", "")).split())
                assert len(details.split()) >= 4, "details needs one sentence"
                return dict(timeline=out, details=details)

            return validate

        results = self.ask(requests, [validator(b) for b in spans], max_tokens=520, strict=False)
        for w, (result, beats) in enumerate(zip(results, spans)):
            if (
                result is None
            ):  # the model never produced a usable timeline for this chunk: the geometric one, unadorned
                results[w] = dict(
                    timeline=[
                        dict(start=round(a, 3), end=round(b, 3), text=t[0].upper() + t[1:] + ".") for a, b, t in beats
                    ],
                    details="",
                    fallback=True,
                )
        return descriptions, results


def chunk_contents(scene, c2w, K, w):
    """What the layout puts in view in chunk w: the four sample frames, the composition of each ('label (side, size)')
    and the labels of every object that is visible in one of them."""
    from ..proxy.video import render_depth

    labels = {o["id"]: o.get("label", o["id"]) for o in scene.proxy["objects"]}
    cats = {o["id"]: o.get("category") for o in scene.proxy["objects"]}
    s0 = STEP * w
    samples = [s0 + round(f * (CHUNK - 1)) for f in (0, 1 / 3, 2 / 3, 1)]
    _, instance, ids = render_depth(scene.proxy, c2w[samples], K[samples] if K.ndim == 3 else K)
    comp = {f"{(t - s0) / FPS:.2f}s": _composition(inst, ids, labels, cats) for t, inst in zip(samples, instance)}
    seen = []
    for inst in instance:
        counts = np.bincount(inst.ravel(), minlength=len(ids) + 1)[1:]
        for k in np.argsort(-counts):
            if counts[k] >= 0.01 * inst.size and cats.get(ids[k]) not in STRUCTURE and labels[ids[k]] not in seen:
                seen.append(labels[ids[k]])
    return samples, comp, seen


def _small(image, size=(448, 336)):
    return image.convert("RGB").resize(size, Image.LANCZOS)


def _composition(inst, ids, labels, cats):
    """Up to seven objects in a rendered instance map, largest first: 'label (side, size)'."""
    h, w = inst.shape
    out = []
    for k, oid in enumerate(ids, 1):
        if cats.get(oid) in STRUCTURE:
            continue
        ys, xs = np.nonzero(inst == k)
        share = len(xs) / inst.size
        if share < 0.01:
            continue
        x = xs.mean() / w
        side = "left" if x < 0.36 else "right" if x > 0.64 else "centre"
        out.append(
            (
                share,
                f"{labels[oid]} ({side}, {'close and large' if share > 0.2 else 'mid' if share > 0.05 else 'small/far'})",
            )
        )
    return [t for _, t in sorted(out, reverse=True)[:7]]


def camera_beats(c2w, max_beats=4):
    """What a chunk's camera does, as [(start s, end s, text)] over consecutive spans: the path is cut where its
    motion changes character, and each span is named by its dominant moves in the camera's own frame."""
    n = len(c2w)
    pos, fwd = c2w[:, :3, 3], c2w[:, :3, 2]
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
    # signature per frame: velocity in the camera frame (right, up, forward) and turning rates
    vel = np.gradient(pos, axis=0) * FPS
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-9)
    sig = np.stack(
        [
            (vel * right).sum(1),
            vel[:, 2],
            (vel * fwd).sum(1),
            np.gradient(yaw) * FPS / 30,
            np.gradient(pitch) * FPS / 30,
        ],
        1,
    )
    # cut where the smoothed signature changes most, keeping spans of at least a second
    k = np.ones(13) / 13
    smooth = np.stack([np.convolve(np.pad(s, 6, mode="edge"), k, mode="valid") for s in sig.T], 1)
    change = np.linalg.norm(smooth[12:] - smooth[:-12], axis=1)
    cuts, candidates = [0, n - 1], list(np.argsort(-change) + 6)
    for c in candidates:
        if len(cuts) - 1 >= max_beats:
            break
        if change[c - 6] < 0.35 or min(abs(c - x) for x in cuts) < FPS:
            continue
        cuts.append(int(c))
    cuts = sorted(cuts)
    beats = []
    for a, b in zip(cuts, cuts[1:]):
        d = pos[b] - pos[a]
        f0 = fwd[(a + b) // 2]
        r0 = right[(a + b) // 2]
        moves = [
            (abs(d @ f0), f"{'glides forward' if d @ f0 > 0 else 'pulls back'} {abs(d @ f0):.1f} m"),
            (abs(d @ r0), f"slides {'right' if d @ r0 > 0 else 'left'} {abs(d @ r0):.1f} m"),
            (abs(d[2]), f"{'rises' if d[2] > 0 else 'sinks'} {abs(d[2]):.1f} m"),
        ]
        turns = [
            (
                abs(yaw[b] - yaw[a]),
                f"turns {'left' if yaw[b] > yaw[a] else 'right'} {abs(yaw[b] - yaw[a]):.0f} degrees",
            ),
            (
                abs(pitch[b] - pitch[a]),
                f"tilts {'up' if pitch[b] > pitch[a] else 'down'} {abs(pitch[b] - pitch[a]):.0f} degrees",
            ),
        ]
        parts = [t for v, t in sorted(moves, reverse=True) if v >= 0.15][:2] + [
            t for v, t in sorted(turns, reverse=True) if v >= 8
        ][:2]
        beats.append(
            (
                a / FPS,
                (b + 1) / FPS if b == n - 1 else b / FPS,
                "the camera " + (" and ".join(parts) if parts else "holds almost still"),
            )
        )
    return beats
