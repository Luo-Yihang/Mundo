"""Physical interaction from a text instruction.

  actions    the agent reads the instruction, the context views and the objects of the scene program and writes the
             actions: which objects are set free, their mass, friction and restitution, the velocities that set them
             in motion, gravity and its changes
  shapes     every object that is set free, and every fixture it may touch, is upgraded from its box to finer geometry
             (shapes.py)
  execute    MuJoCo runs the program (dynamics.py); a fixed camera is placed to watch the action (camera.py); the
             agent sees what happened, as numbers and as proxy frames, and accepts it or revises its actions
  describe   the timeline of the simulation in words: the prompts of the renderer

Every object collides as the shape that is drawn, and no collision is switched off.
"""

from __future__ import annotations

import json
import re

import numpy as np

from mundo import FPS, H, W
from mundo.render.prompt import moving_prompt
from mundo.simulate import dynamics

from . import camera, shapes

ROUNDS = 3  # executions the agent may ask for
VIEWS = 8  # context views the agent sees
INSIDE = 0.03  # metres: deeper than this, two shapes are inside each other rather than touching
SLACK = 0.05  # versions of a shape whose agreement with the views differs by less agree equally well
SHOT = (
    "[Shot 1] One uninterrupted view, completely rendered from the opening frame. The intervals are observation checkpoints within the "
    "same shot, not exact event onsets or cuts."
)
NO_ACTOR = "No visible hand, person or robot performs the interaction."
ACTIONS = """These views show one real place. Its reconstruction is a scene program: every object below is a box with a pose and a size. A rigid-body physics engine executes the program, and a video model renders the result as seen by a fixed camera that is placed to watch the action.

Instruction: {instruction}

Write the actions that carry out the instruction, as JSON:
{{"plan": "one or two sentences: what should happen",
 "objects": [{{"id": "...", "concept": "the one or two everyday words a segmentation model finds it by ('chair', 'traffic cone')",
              "appearance": "a noun phrase that picks it out in the views by colour, material and place",
              "mass": kilograms, "friction": against what it stands on, "restitution": 0 to 1,
              "velocity": [x, y, z] metres per second at the start, "spin": [x, y, z] radians per second at the start}}],
 "fixtures": [{{"id": "...", "concept": "..."}}],
 "gravity": [x, y, z] metres per second squared at the start,
 "gravity_events": [{{"t": seconds, "g": [x, y, z]}}],
 "scene": "one or two sentences on the kind of place, its main furniture, floor and light",
 "materials": "one sentence starting with 'Preserve' on the materials and colours to keep"}}

- "objects" are set free: rigid, free-standing things that keep their shape when they move. List the object the instruction acts on with the velocity and spin that set it in motion, and every object it will hit or push, with zero velocity and spin. Everything that is not listed stays fixed where it is.
- "fixtures" stay fixed but may be touched: furniture or structure-like objects that a moving object bumps into, lands on or passes under. Floors and walls need no entry.
- A moving object may not touch anything else: its box is not its shape. Choose directions that keep clear of unlisted objects.
- Velocities are in the world frame of the table below: z is up, metres. The axes of every view on the ground are listed, so "to the left" or "away from the camera" as seen from a view is a world direction.
- The video lasts {duration:.1f} seconds and starts with the action. Choose magnitudes that make the event readable in that time and keep the action within a few metres, in the sight of one camera: an object sliding with friction f from speed v stops after v^2 / (2 f g) metres; tipping needs spin about a horizontal axis; a throw needs an upward component.
- Mass, friction and restitution are your estimates from what the object is: 0.1 for wheels or casters, 0.3 smooth plastic or metal on a hard floor, 0.5 wood or rubber feet, 0.7 on carpet; restitution 0 dead, 0.2 typical furniture, 0.5 a hollow plastic bin, 0.7 a ball.
- Standard gravity is [0, 0, -9.81]. Change it, at the start or with "gravity_events", only when the instruction asks for it.

Objects (id | label | category | width x depth x height | centre x, y, z | underside above the floor | rests on):
{objects}

Views (index | camera position | "right" on the ground | "away from the camera" on the ground):
{views}
The first {n} pictures are these views in order, each with the boxes of the objects outlined and labelled with their ids."""
REVIEW = """{asked}

You wrote these actions:
{actions}

The physics engine executed them for {duration:.1f} seconds. What happened:
{report}
{pictures}
Decide whether this carries out the instruction, physically plausibly and readably for the camera. Return JSON {{"accept": true}} to use it, or {{"accept": false, "reason": "...", "actions": {{...}}}} with the complete actions written again in the form above.{problems}"""
WRITE = """You write the event timeline of a prompt for a video model that re-renders a real place while objects in it move.
Place: {scene}
The first {photos} pictures are views of the place before anything moves. The next {frames} pictures are coarse layout frames of the target view at {times} seconds: flat colours and simple shapes that show where everything is at those moments, not how it looks.
A physics simulation fixed what happens. Its facts per interval (exact: keep every time, direction, contact and outcome):
{facts}
Return JSON {{"segments": ["...", ...]}} with exactly {n} texts, one per interval in order. Each is one or two present-tense sentences that name the objects by their real appearance in the views (colour, material), say what they do, what they touch and how they end. {gravity}Do not mention the layout frames, the simulation, boxes or anything the facts do not state."""


# ------------------------------------------------------------------ the scene as the agent reads it


def frame(o):
    from mundo.program.mesh import rotation_matrix

    return np.asarray(o["translation"], float), np.array(rotation_matrix(o["rotation"])), np.asarray(o["scale"], float)


def reach(o, d):
    """Half the object's extent along the world direction d."""
    _, R, s = frame(o)
    return float(np.abs(R.T @ np.asarray(d, float)) @ s / 2)


def is_structure(o):
    return (
        o["id"].startswith("architecture")
        or o.get("representation") == "layout_surface"
        or o.get("category") in ("floor", "wall", "ceiling")
    )


def stands_on(o, other):
    """Whether the object stands on the other one as reconstructed (a road, a rug, a table top): the other's top is at
    the object's base, so its box is all the geometry the contact needs."""
    base = o["translation"][2] - o["scale"][2] / 2
    top = other["translation"][2] + other["scale"][2] / 2
    return abs(top - base) < 0.1 * o["scale"][2] + 0.02


def floor_height(scene):
    return -float((scene.proxy.get("scene_frame", {}).get("floor_plane") or {}).get("offset", 0.0))


def underside(scene):
    """{id: height of the underside of an object's box above the floor}."""
    floor = floor_height(scene)
    return {o["id"]: float(o["translation"][2] - reach(o, [0, 0, 1]) - floor) for o in scene.proxy["objects"]}


def object_rows(scene):
    under, rows = underside(scene), []
    for o in scene.proxy["objects"]:
        if is_structure(o):
            continue
        t, _, s = frame(o)
        rows.append(
            f"{o['id']} | {o.get('label', '')} | {o.get('category', '')} | {s[0]:.2f} x {s[1]:.2f} x {s[2]:.2f} | "
            f"{t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f} | {under[o['id']]:.2f} | {(o.get('support') or {}).get('target') or 'floor'}"
        )
    return rows


def horizontal(v):
    v = np.array([v[0], v[1], 0.0], float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def screen_directions(c2w):
    """World directions of 'right', 'left', 'toward' (the camera) and 'away' along the ground, for the camera c2w."""
    right, away = horizontal(c2w[:3, 0]), horizontal(c2w[:3, 2])
    if away is None:  # a camera looking straight down: its image-up is the ground direction away from the viewer
        away = horizontal(-c2w[:3, 1])
    if right is None:
        right = np.cross(away, [0, 0, 1.0])
    return dict(right=right, left=-right, toward=-away, away=away)


def labelled(scene, views):
    """The views with the box of every object outlined and labelled with its id."""
    import cv2

    ids = [o["id"] for o in scene.proxy["objects"] if not is_structure(o)]
    outlines, pictures = shapes.box_outlines(scene, ids), []
    for i in views:
        image = np.array(scene.context_image(i))
        for k, (oid, mask) in enumerate(sorted(outlines[i].items())):
            if mask.sum() < shapes.MIN_PIXELS:
                continue
            colour = [int(c) for c in cv2.cvtColor(np.uint8([[[(k * 47) % 180, 220, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]]
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, colour, 2)
            v, u = np.nonzero(mask)
            (w, h), _ = cv2.getTextSize(oid, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            x, y = int(np.clip(u.mean() - w / 2, 2, W - w - 2)), int(np.clip(v.mean() + h / 2, h + 2, H - 4))
            cv2.rectangle(image, (x - 2, y - h - 3), (x + w + 2, y + 3), (0, 0, 0), -1)
            cv2.putText(image, oid, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        from PIL import Image

        pictures.append(Image.fromarray(image))
    return pictures


# ------------------------------------------------------------------ the actions


def _vector(value, name):
    v = [float(x) for x in (value or (0, 0, 0))]
    assert len(v) == 3 and all(np.isfinite(v)), f'"{name}" is three numbers'
    return v


def cleaned(value, scene):
    """The agent's actions, checked against the scene."""
    objects = {o["id"]: o for o in scene.proxy["objects"] if not is_structure(o)}
    text = lambda v: " ".join(str(v).split())
    moving = []
    for row in value["objects"]:
        oid = str(row["id"])
        assert oid in objects, f"{oid} is not an object of the scene"
        moving.append(
            dict(
                id=oid,
                concept=text(row["concept"]),
                appearance=text(row["appearance"]).rstrip("."),
                mass=float(np.clip(float(row["mass"]), 0.05, 500.0)),
                friction=float(np.clip(float(row["friction"]), 0.02, 1.5)),
                restitution=float(np.clip(float(row["restitution"]), 0.0, 0.95)),
                v0=_vector(row.get("velocity"), "velocity"),
                w0=_vector(row.get("spin"), "spin"),
            )
        )
    assert moving and len({m["id"] for m in moving}) == len(moving), (
        '"objects" lists every object that is set free once'
    )
    free = {m["id"] for m in moving}
    fixtures = [
        dict(id=str(row["id"]), concept=text(row["concept"]))
        for row in value.get("fixtures") or []
        if str(row["id"]) in objects and str(row["id"]) not in free
    ]
    gravity = _vector(value.get("gravity") or (0, 0, -9.81), "gravity")
    events = sorted(
        (dict(t=float(e["t"]), g=_vector(e["g"], "g")) for e in value.get("gravity_events") or []), key=lambda e: e["t"]
    )
    started = any(np.linalg.norm(m["v0"]) > 1e-3 or np.linalg.norm(m["w0"]) > 1e-3 for m in moving)
    assert started or events or abs(np.linalg.norm(gravity) - 9.81) > 0.5, (
        "nothing is set in motion: give a velocity, a spin or a change of gravity"
    )
    scene_text, materials = text(value["scene"]), text(value["materials"])
    assert len(scene_text.split()) >= 5 and materials.lower().startswith("preserve"), (
        '"scene" is a sentence and "materials" starts with "Preserve"'
    )
    return dict(
        plan=text(value.get("plan", "")),
        objects=moving,
        fixtures=fixtures,
        gravity=gravity,
        gravity_events=events,
        scene=scene_text,
        materials=materials,
    )


def proxy_areas(scene):
    """{object id: the pixels it covers in the proxy of every context view}, for the objects that are not structure."""
    from mundo.proxy.video import render_depth

    K = np.stack([scene.context_K(i) for i in range(len(scene))])
    _, instance, ids = render_depth(scene.proxy, scene.c2w, K)
    structure = {o["id"] for o in scene.proxy["objects"] if is_structure(o)}
    return {oid: (instance == k + 1).sum((1, 2)) for k, oid in enumerate(ids) if oid not in structure}


def informative_views(areas, count=VIEWS):
    """The context views the agent sees, taken one at a time: each is the view that adds most to how well the objects
    are shown so far, an object being shown as well as the largest area it covers in the proxy of the views taken."""
    area = np.stack(list(areas.values()), 1)
    area = area / np.maximum(area.max(0), 1)
    shown, views = np.zeros(area.shape[1]), []
    while len(views) < min(count, len(area)):
        gain = np.maximum(area - shown, 0).sum(1)
        gain[views] = -1
        views.append(int(gain.argmax()))
        shown = np.maximum(shown, area[views[-1]])
    return sorted(views)


def asked(scene, instruction, views, duration):
    rows = []
    for i in views:
        d, p = screen_directions(scene.c2w[i]), scene.c2w[i][:3, 3]
        rows.append(
            f"{i} | {p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f} | {d['right'][0]:+.2f}, {d['right'][1]:+.2f}, 0 | {d['away'][0]:+.2f}, {d['away'][1]:+.2f}, 0"
        )
    return ACTIONS.format(
        instruction=instruction,
        duration=duration,
        objects="\n".join(object_rows(scene)),
        views="\n".join(rows),
        n=len(views),
    )


def write_actions(scene, writer, instruction, views, duration):
    """The agent's actions for the instruction."""
    return writer.ask(
        [(asked(scene, instruction, views, duration), labelled(scene, views))],
        lambda value: cleaned(value, scene),
    )[0]


# ------------------------------------------------------------------ finer geometry for what takes part


def model_shapes(scene, writer, wanted, sam3, device="cuda:0", log=print):
    """Finer geometry for the objects `wanted` {id: (concept, what it does in the simulation)}: the agent composes each
    from primitives, a fitting tool places the parts on the object's outlines in the views, and the agent corrects its
    parts against the views once. Of the versions of an object, the one the agent names is kept when it agrees with the
    views as well as the best one. Returns {id: {'parts': [...]}} for the objects that got a shape."""
    states = {oid: state for oid, (_, state) in wanted.items()}
    masks = shapes.outlines(scene, {oid: concept for oid, (concept, _) in wanted.items()}, sam3, device)
    under, depth = underside(scene), shapes.recorded(scene)
    points = {oid: shapes.surface(scene, oid, masks.get(oid, {}), depth) for oid in wanted}
    written = shapes.model(scene, writer, states, masks, under, points, log=log)
    versions = {
        oid: [dict(use="written", solid=solid, parts=parts, values=None)] for oid, (solid, parts) in written.items()
    }

    def fitted(new, use):
        """The versions of `new` {id: (solids, parts)} that the fitting tool placed on the outlines."""
        jobs = [(oid, solid, masks[oid]) for oid, (solid, _) in new.items() if masks.get(oid)]
        others = {oid: dict(parts=shapes.placed(best(oid)["solid"])) for oid in versions if "found" in versions[oid][0]}
        return {
            oid: dict(use=use, solid=shapes.moved(new[oid][0], r["values"]), parts=new[oid][1], values=r["values"])
            for oid, r in (shapes.fit_many(scene, jobs, others) if jobs else {}).items()
        }

    def compare(them):
        found = shapes.compare(scene, dict(enumerate((oid, v["solid"]) for oid, v in them)), masks, depth)
        for (_, v), f in zip(them, found.values()):
            v["found"] = f

    agreement = lambda v: v["found"]["agreement"]
    best = lambda oid: max(versions[oid], key=agreement)
    for oid, v in fitted(written, "fitted").items():
        versions[oid].append(v)
    compare([(oid, v) for oid in versions for v in versions[oid]])
    reply = shapes.review(
        scene, writer, states, masks, under, {oid: [(v["use"], v) for v in versions[oid]] for oid in versions}, log=log
    )
    chosen = {oid: next(v for v in versions[oid] if v["use"] == r[1]) for oid, r in reply.items() if r[0] == "use"}
    rewritten = {oid: (r[1], r[2]) for oid, r in reply.items() if r[0] == "parts"}
    corrected = {
        oid: [dict(use="corrected", solid=solid, parts=parts, values=None)] for oid, (solid, parts) in rewritten.items()
    }
    for oid, v in fitted(rewritten, "corrected").items():
        corrected[oid].append(v)
    compare([(oid, v) for oid in corrected for v in corrected[oid]])
    for oid, new in corrected.items():
        versions[oid] += new
        chosen[oid] = max(new, key=agreement)
    refined = {}
    for oid in versions:
        v = chosen.get(oid) or best(oid)
        v = v if agreement(v) >= agreement(best(oid)) - SLACK else best(oid)
        refined[oid] = dict(parts=shapes.placed(v["solid"]))
        log(
            f"[interact] {oid}: {v['use']} shape of {len(v['parts'])} parts, agreement with the views {agreement(v):.2f}"
        )
    return refined


# ------------------------------------------------------------------ execution and its check


def execute(scene, actions, refined, duration):
    """The actions executed: (sim, problems). Problems name what makes the result unusable: a moving object that touches
    something without finer geometry, shapes inside each other, an object that leaves the scene."""
    objects = {o["id"]: o for o in scene.proxy["objects"]}
    spec = dict(
        moving=[
            {k: m[k] for k in ("id", "mass", "friction", "restitution", "v0", "w0")}
            for m in actions["objects"]
            if m["id"] in refined
        ],
        gravity=actions["gravity"],
        gravity_events=actions["gravity_events"],
        refined=refined,
    )
    sim = dict(dynamics.simulate(scene.proxy, spec, duration), spec=spec)
    moving, summary, problems = {m["id"] for m in spec["moving"]}, sim["summary"], []
    for m in actions["objects"]:
        if m["id"] not in refined:
            problems.append(f"{m['id']} got no shape (too little of it is visible) and stays fixed")
    for key, t in sorted(summary["first_contacts"].items(), key=lambda kv: kv[1]):
        mover, other = key.split("|")
        own = (objects[mover].get("support") or {}).get("target")
        if (
            other in objects
            and other not in moving
            and other not in refined
            and other != own
            and not is_structure(objects[other])
            and not stands_on(objects[mover], objects[other])
        ):
            problems.append(f"{mover} touches {other} at {t:.2f} s, which is neither set free nor a fixture")
    for key, depth in summary["penetration"].items():
        if depth > INSIDE:
            problems.append(f"{key.split('|')[0]} sinks {100 * depth:.0f} cm into {key.split('|')[1]}")
    for oid, shift in summary["moved_apart_at_start"].items():
        if shift > 2 * INSIDE:
            problems.append(f"{oid} starts {100 * shift:.0f} cm inside its neighbours")
    lowest = min(float(o["translation"][2]) - reach(o, [0, 0, 1]) for o in objects.values())
    for oid, row in summary["objects"].items():
        if row["end"][2] < lowest - 0.5 or row["displacement"] > 15:
            problems.append(f"{oid} leaves the reconstructed scene")
    return sim, problems


def in_view(sim, oid, c2w, K, margin=0.1):
    """The share of the time that the object's centre is inside the camera's frame."""
    p = sim["pos"][oid][:: max(1, sim["hz"] // 6)]
    cam = (p - c2w[:3, 3]) @ c2w[:3, :3]
    uv = cam @ np.asarray(K).T
    u, v = uv[:, 0] / np.maximum(cam[:, 2], 1e-6), uv[:, 1] / np.maximum(cam[:, 2], 1e-6)
    return float(
        np.mean(
            (cam[:, 2] > 0.1) & (u > margin * W) & (u < (1 - margin) * W) & (v > margin * H) & (v < (1 - margin) * H)
        )
    )


def report(sim, scene, c2w, K):
    """What the simulation did, for the agent: per object its motion as the camera sees it, then the contacts."""
    rows = []
    for oid, row in sim["summary"]["objects"].items():
        moved = side(np.asarray(row["end"]) - np.asarray(row["start"]), c2w) or "nowhere"
        rows.append(
            f"- {oid}: ends {moved} ({row['displacement']:.2f} m from its start, path {row['path']:.2f} m), highest {row['max_height_gain']:.2f} m above its start, "
            f"ends tilted {row['tilt_deg']:.0f} degrees, at rest after {row['stop_time']:.1f} s, in the view {100 * in_view(sim, oid, c2w, K):.0f}% of the time"
        )
    for key, t in sorted(sim["summary"]["first_contacts"].items(), key=lambda kv: kv[1]):
        if t > 0.05:
            rows.append(f"- at {t:.2f} s {key.split('|')[0]} first touches {key.split('|')[1]}")
    return "\n".join(rows)


def sheet(frames, count=6):
    """`count` proxy frames, evenly spaced in time, side by side in two rows."""
    from PIL import Image

    picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
    tiles = [frames[i][::2, ::2] for i in picks]
    return Image.fromarray(
        np.concatenate([np.concatenate(tiles[: count // 2], 1), np.concatenate(tiles[count // 2 :], 1)], 0)
    ), picks


def run(scene, instruction, writer, sam3, duration, cameras=None, device="cuda:0", log=print):
    """Carry out the instruction: (sim, actions, cameras, record), the cameras as (c2w, K). The agent writes the
    actions, sees each execution and revises until it accepts one that has no problems; a result that still has problems
    after ROUNDS is refused. cameras: your own (c2w, K) instead of a camera placed for the action."""
    views = informative_views(proxy_areas(scene))
    frames = int(round(duration * FPS))
    question = asked(scene, instruction, views, duration)
    actions = write_actions(scene, writer, instruction, views, duration)
    refined, rounds = {}, []
    for attempt in range(ROUNDS):
        role = {
            m["id"]: (m["concept"], "is set free: it is pushed, tipped or thrown, or other objects bump into it")
            for m in actions["objects"]
        }
        role.update(
            {
                f["id"]: (f["concept"], "stays where it is; moving objects bump into it, land on it or pass under it")
                for f in actions["fixtures"]
            }
        )
        new = {oid: r for oid, r in role.items() if oid not in refined}
        if new:
            refined.update(model_shapes(scene, writer, new, sam3, device, log))
        used = {oid: refined[oid] for oid in role if oid in refined}
        sim, problems = execute(scene, actions, used, duration)
        movers = [m["id"] for m in actions["objects"] if m["id"] in used]
        others = [o["id"] for o in scene.proxy["objects"] if o["id"] not in movers and not is_structure(o)]
        c2w, K, shown = (*cameras, {}) if cameras else camera.watch(scene, sim, movers, others, frames)
        proxy = render(sim, c2w, K)
        problems += [
            f"{oid} is hidden in the proxy frames: name what stands in front of it as a fixture"
            for oid in movers
            if shown.get(oid, 1.0) < 0.5
        ]
        log(f"[interact] execution {attempt + 1}: " + ("; ".join(problems) if problems else "no problems"))
        picture, picks = sheet(proxy)
        pictures = (
            "The picture shows the proxy frames of the camera at "
            + ", ".join(f"{i / FPS:.1f}" for i in picks)
            + " seconds, in reading order."
        )
        found = (
            ("\nThe result cannot be used as it is, so the actions must change: " + "; ".join(problems) + ".")
            if problems
            else ""
        )
        text = REVIEW.format(
            asked=question,
            actions=json.dumps(actions),
            duration=duration,
            report=report(sim, scene, c2w[0], K),
            pictures=pictures,
            problems=found,
        )
        rounds.append(dict(actions=actions, problems=problems, summary=sim["summary"]))
        if attempt == ROUNDS - 1:
            break

        def verdict(value):
            if value.get("accept") and not problems:
                return None
            assert value.get("actions"), (
                "the result has problems: write the actions again" if problems else '"accept": true or new "actions"'
            )
            return cleaned(value["actions"], scene)

        revised = writer.ask([(text, [picture])], verdict)[0]
        if revised is None:
            break
        actions = revised
    if problems:
        raise RuntimeError("the instruction could not be simulated: " + "; ".join(problems))
    return sim, actions, (c2w, K), dict(instruction=instruction, rounds=rounds)


# ------------------------------------------------------------------ what happens, in words


def side(v, c2w, least=0.15):
    """A world displacement as the camera sees it: 'to the right and toward the camera'."""
    d = screen_directions(c2w)
    x, y = float(v @ d["right"]), float(v @ d["toward"])
    parts = [f"{abs(x):.1f} m to the {'right' if x > 0 else 'left'}"] if abs(x) >= least else []
    parts += [f"{abs(y):.1f} m {'toward the camera' if y > 0 else 'away from the camera'}"] if abs(y) >= least else []
    return " and ".join(parts)


def timeline(sim, scene, c2w, duration, max_events=3):
    """[(start, end, facts)]: the simulation cut at its contacts between moving objects, at landings and where
    everything has come to rest; facts are sentences with ids in <angle brackets>."""
    from scipy.spatial.transform import Rotation

    spec, summary, hz = sim["spec"], sim["summary"], sim["hz"]
    floors = {o["id"] for o in scene.proxy["objects"] if o.get("category") == "floor"}
    moving = [m["id"] for m in spec["moving"]]
    stop = min(max(row["stop_time"] for row in summary["objects"].values()), duration)
    events = [
        (e["t"], f"gravity changes to {np.linalg.norm(e['g']):.1f} m/s^2") for e in spec.get("gravity_events", [])
    ]
    for key, t in summary["first_contacts"].items():
        a, b = key.split("|")
        if b in moving and a < b:
            events.append((t, f"<{a}> and <{b}> meet"))
        elif b not in moving and t > 0.05:  # earlier ones are what it stands on or leans against
            events.append((t, f"<{a}> comes down on the floor" if b in floors else f"<{a}> hits <{b}>"))
    cuts = [0.0]
    for t, _ in sorted(events):
        if t - cuts[-1] >= 0.4 and stop - t >= 0.4 and len(cuts) <= max_events:
            cuts.append(round(t, 3))
    cuts += [round(stop, 3)] if stop - cuts[-1] >= 0.2 and duration - stop >= 0.3 else []
    cuts.append(round(duration, 3))
    cam = lambda t: c2w[min(int(round(t * FPS)), len(c2w) - 1)]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        i, j = int(round(a * hz)), min(int(round(b * hz)), len(sim["pos"][moving[0]]) - 1)
        facts = []
        for oid in moving:
            p, q = sim["pos"][oid][i : j + 1], sim["quat"][oid][i : j + 1]
            travelled = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            tilt = lambda k: float(
                np.degrees(np.arccos(np.clip(Rotation.from_quat(q[k][[1, 2, 3, 0]]).as_matrix()[2, 2], -1, 1)))
            )
            if travelled < 0.03 and abs(tilt(-1) - tilt(0)) < 3:
                continue
            how = side(p[-1] - p[0], cam(a)) or f"{travelled:.1f} m"
            rise, fall = float(p[:, 2].max() - p[0, 2]), float(p[0, 2] - p[-1, 2])
            fact = f"<{oid}> moves {how}"
            fact += f", rising {rise:.1f} m" if rise >= 0.15 else ""
            fact += f", ending {fall:.1f} m lower" if fall >= 0.15 else ""
            fact += (
                (
                    ", and ends lying on its side"
                    if tilt(-1) > 60
                    else ", and ends tilted"
                    if tilt(-1) > 15
                    else ", staying upright"
                )
                if b >= stop - 1e-3 or tilt(-1) > 15
                else ""
            )
            facts.append(fact)
        facts += [text for t, text in sorted(events) if a <= t < b]
        if a < 1e-6 and np.linalg.norm(spec["gravity"]) < 5:
            facts.insert(0, "gravity is weak: everything moves slowly and floats")
        out.append((a, b, facts or ["nothing moves"]))
    return out


def named(text, actions, scene):
    """Facts with the ids replaced by what the objects are called."""
    labels = {o["id"]: o.get("label") or o.get("category") or "object" for o in scene.proxy["objects"]}
    appearance = {m["id"]: m["appearance"] for m in actions["objects"]}
    return re.sub(
        r"<([^>]+)>",
        lambda match: appearance.get(match.group(1)) or f"the {labels.get(match.group(1), 'object').lower()}",
        text,
    )


def plain_texts(segments, actions, scene):
    """The timeline as sentences made from the facts alone."""
    out = []
    for _, _, facts in segments:
        text = "; ".join(named(f, actions, scene) for f in facts)
        out.append("Everything is still." if facts == ["nothing moves"] else text[0].upper() + text[1:] + ".")
    return out


def written_texts(writer, scene, actions, segments, frames, views):
    """The timeline written by the agent from the views, the proxy frames and the facts; the plain sentences when it
    gives nothing usable."""
    from PIL import Image

    from mundo.render.caption import _small

    times = sorted(
        {round(t, 2) for a, b, _ in segments for t in (a, (a + b) / 2)} | {round(segments[-1][1] - 1 / FPS, 2)}
    )
    images = [_small(scene.context_image(i)) for i in views[:3]] + [
        _small(Image.fromarray(frames[min(int(round(t * FPS)), len(frames) - 1)])) for t in times
    ]
    facts = "\n".join(f"{a:.2f}-{b:.2f} s: " + "; ".join(named(f, actions, scene) for f in fs) for a, b, fs in segments)
    gravity = (
        'Begin the first text with "In weak gravity". '
        if any("gravity is weak" in f for _, _, fs in segments for f in fs)
        else ""
    )
    ask = WRITE.format(
        scene=actions["scene"],
        photos=min(3, len(views)),
        frames=len(times),
        times=", ".join(f"{t:.2f}" for t in times),
        facts=facts,
        n=len(segments),
        gravity=gravity,
    )

    def validate(value):
        texts = [" ".join(str(t).split()) for t in value["segments"]]
        assert len(texts) == len(segments), f"exactly {len(segments)} texts are needed"
        for text in texts:
            assert len(text.split()) >= 3, "every interval needs a sentence"
            assert not re.search(r"\b(prox(y|ies)|layout|placeholders?|simulat\w+|bounding box(es)?)\b", text, re.I), (
                "do not mention the layout, proxies or the simulation"
            )
        return texts

    return writer.ask([(ask, images)], validate, strict=False)[0] or plain_texts(segments, actions, scene)


def prompts(actions, segments, texts, selections, static=True):
    """The prompt of every chunk."""
    primary = actions["objects"][0]["appearance"]
    scene = f"{actions['scene']} The interacting primary object is {primary}. {actions['materials']}"
    camera = "The camera is static." if static else "The camera moves smoothly along its planned path."
    timed = [(a, b, f"{text} {camera} {NO_ACTOR}") for (a, b, _), text in zip(segments, texts)]
    return [moving_prompt(len(sel["context_index"]), scene, SHOT, timed, chunk=w) for w, sel in enumerate(selections)]


def render(sim, c2w, K):
    """Proxy frames of the simulation along the cameras."""
    poses = dynamics.poses_at(sim, dynamics.frame_times(len(c2w)))
    return dynamics.render(sim["scene"], poses, c2w, K)[0]
