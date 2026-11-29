"""Detailed shapes for the objects that take part in an interaction.

The reconstruction gives every object a box. A box slides, tips and collides like a box, the box of a table fills the
space under it, and some boxes cover only a part of the thing (a table top without its legs). So every object that
moves, is hit or stands in the way is modelled by the agent, one object at a time, the way a person would do it:

  evidence  what the photographs show of the object: its outline from a segmentation model and, with the photographs'
            depth, the points of its visible surface (surface()). What is visible is binding; what is hidden is the
            agent's to complete.
  model     the agent sees the photographs around the object, with its box, the axes of its frame, its outline and
            the measured surface points, and writes it as a few boxes, cylinders and cones. Nothing here knows kinds
            of objects.
  fit       a tool: where there is an outline, the parts are moved as one body (shift, turn, size along the three
            axes) to cover it.
  compare   every version of an object's parts is laid over the photographs: where a part covers the outline, where a
            part stands in space that a photograph's depth shows to be empty, where the outline has no part. A part
            that is hidden behind something is not an error.
  review    the agent sees these comparisons of its parts as written and as moved by the tool and corrects what they show
            to be wrong, or names the version that needs no correction; it then sees the comparison of its correction
            once more. A rewrite is kept only when it agrees with the photographs as well as what it replaces.

Object-local frame = the reconstructed box frame: origin at the box centre, the box axes, metres. Parts carry
`mass_fraction` (dynamics.py spreads the object's mass with it).
"""

from __future__ import annotations

import json

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from mundo import H, W

SHAPES = ("box", "cylinder", "cone")
MAX_PARTS = 14
MIN_PIXELS = 400  # a view counts when the object's box covers at least this many pixels of it
FIT_VIEWS = 4
SHOWN = 3  # photographs of an object the agent models it from
STILL = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)  # placed(): the parts as written
BEYOND = 0.1  # metres a photograph's depth must reach past a part for the part to stand in space seen to be empty
OBJECT = """Object: {label}. It {state}.
Its reconstructed box is {w:.2f} x {d:.2f} x {h:.2f} m along its own x, y and z axes; z is up; the origin is the centre of the box. The floor is at z = {ground:.2f}{raised}.
The box is only an estimate: it can be too large or too small, and it can cover only a part of the object (the top of a table without its legs)."""
FORM = """- {"shape": "box", "size": [x, y, z], "center": [x, y, z], "euler": [rx, ry, rz]}
- {"shape": "cylinder", "radius": r, "height": h, "center": [x, y, z], "euler": [rx, ry, rz]}: its axis is z before the rotation
- {"shape": "cone", "radius_bottom": r, "radius_top": r, "height": h, "center": [x, y, z], "euler": [rx, ry, rz]}: a tapered cylinder, axis z before the rotation
"euler" (degrees, about x, then y, then z) is optional. Give every part "name" (a word) and "share" (its share of the object's mass, the shares adding up to 1)."""
MODEL = """You model one object of a real place as a few simple solid parts, for a rigid-body physics simulation. The parts decide how it collides: what can stand under it, what it catches on, how it tips. Model the whole real object where the photographs show it, not its box.

{object}
{pictures}{measured}
Write the object as 1 to {most} convex solid parts in the object's own frame, in metres:
{form}
Rules: one part per real solid piece that matters for contact (a top, a seat, a back, each leg, a column, a foot, a side panel, a drawer unit, a rail, a body); leave open what is open in reality (the space under a table, between legs, inside a frame); no decoration and nothing smaller than 2 cm; neighbouring parts touch or overlap so that it is one rigid body; a thing that stands on the floor reaches down to z = {ground:.2f}. What the photographs show is binding: a visible piece is where the photograph has it, in the state it is in there (folded, turned, pushed in) and at its measured size. What you cannot see, because it is hidden or outside the photographs, you complete the way such an object is usually built: there is always an answer, but not in space that a photograph shows to be empty. Use the arrows for which way the object faces.
Return JSON {{"parts": [...]}}."""
REVIEW = """You modelled one object of a real place as simple solid parts for a rigid-body physics simulation. Now correct the result against the photographs, as a careful modeller does with their own work.

{object}
Versions of your parts:
{versions}
{pictures}
{compared}
{binding}
A red area means that a piece is too large, misplaced, turned the wrong way or in another state than in the photograph; a blue area means that a piece is missing, too small or misplaced. Slivers along the edges do not matter.
When a version needs no correction, return JSON {{"use": "<its name>"}} ({choices}). Otherwise return {{"parts": [...]}}: the parts written again with the corrections, in this form, used exactly as you write them:
{form}"""
FIX = """You modelled one object of a real place as simple solid parts for a rigid-body physics simulation. A check of the result found a problem.

{object}
Your parts: {parts}{tool}
{pictures}
{compared}
Found: {facts}.
{binding}
Write the parts again so that what the photographs show stays where it is and the problem is gone: change the pieces that are wrong or hidden, not the ones the photographs confirm. Real solid things do not pass through each other: a chair pushed under a table has its seat below the top and its back in front of the edge. The parts are used exactly as you write them:
{form}
Return JSON {{"parts": [...]}}."""
COMPARED = (
    "In a comparison picture the photograph is dimmed and your parts are laid over it: white where a part covers the outline of the object; red where a part "
    "stands in space that the photograph shows to be empty (its depth sees more than 10 cm past the part); blue where the outline shows the object and no "
    "part covers it; grey where a part is hidden behind something else or lies beside the outline without contradicting the photograph. Without an outline "
    "there is no white and no blue."
)
BINDING = (
    "What the photographs show is binding: a visible piece is where the photograph has it, in the state it is in there and at its measured size. Red and blue "
    "are errors, unless the outline itself is wrong there (it can miss a piece or include a neighbour; the photograph decides). Grey is your completion of "
    "what is hidden: it is yours to place, but not in space that a photograph shows to be empty and, like the real thing, not inside a neighbour."
)
MEASURED = (
    "\nThe last picture shows the points of its visible surface, measured from the outline and the depth of the photographs, in its own frame, in three panels: "
    "from above (x to the right, y up), from the front (x to the right, z up) and from the side (y to the right, z up). Grid lines every {step} m, the box "
    "in white, the floor in yellow, the points in green. They span x {x[0]:+.2f} to {x[1]:+.2f}, y {y[0]:+.2f} to {y[1]:+.2f} and z {z[0]:+.2f} to {z[1]:+.2f} m. "
    "They are only the surfaces a camera saw, with noise at the edges."
)
OUTLINED = (
    "photographs of it. In each, its outline is drawn in green, its reconstructed box in thin white lines, and two arrows start at the centre of the box: "
    "the red arrow points along +x and the blue arrow along +y of its frame. The outline comes from a segmentation model: it can miss parts of the "
    "object or include a neighbour, so trust the photograph over it."
)
BOXED = (
    "photographs that look toward it. In each, its reconstructed box is drawn in thin white lines, and two arrows start at the centre of the box: the red "
    "arrow points along +x and the blue arrow along +y of its frame. No outline was found for it; it may be largely hidden."
)


# ------------------------------------------------------------------ parts (object-local, metres)


def quat(euler_deg=(0, 0, 0)):
    return Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()[[3, 0, 1, 2]].round(6).tolist()


def lathe(profile, segments=20):
    """Closed solid of revolution about +z from [(z, r), ...] bottom to top: vertices, faces."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings = [np.c_[r * np.cos(a), r * np.sin(a), np.full(segments, z)] for z, r in profile]
    V = np.concatenate(rings + [[[0, 0, profile[0][0]]], [[0, 0, profile[-1][0]]]])
    F, n = [], segments
    for i in range(len(profile) - 1):
        for j in range(n):
            a0, a1, b0, b1 = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            F += [[a0, a1, b1], [a0, b1, b0]]
    bottom, top = len(V) - 2, len(V) - 1
    for j in range(n):
        F += [[bottom, (j + 1) % n, j], [top, (len(profile) - 1) * n + j, (len(profile) - 1) * n + (j + 1) % n]]
    return V, np.array(F)


def mesh(pid, V, F, **kw):
    """Mesh part in the object frame; MuJoCo collides with its convex hull, so every part here is convex."""
    return dict(
        id=pid,
        shape="mesh",
        vertices=np.round(np.asarray(V, float), 5).tolist(),
        faces=np.asarray(F, int).tolist(),
        translation=[0.0, 0.0, 0.0],
        rotation=[1.0, 0.0, 0.0, 0.0],
        body="base",
        **kw,
    )


def solids(parts, scale, under=0.0):
    """The agent's parts as convex solids in the object frame: [{'id', 'vertices' (n, 3), 'faces', 'share'}]. `under`:
    height of the box's underside above the floor; the solids are set down on the floor or on the box's underside,
    whichever their lowest point is nearer to (a table reaches the floor, a crate on a table rests where its box does).
    Raises AssertionError with what is wrong (the agent is asked again with it)."""
    from mundo.program.mesh import BOX_FACES, BOX_VERTICES

    assert isinstance(parts, list) and 1 <= len(parts) <= MAX_PARTS, f'"parts" is a list of 1 to {MAX_PARTS} parts'
    half, out = np.asarray(scale, float) / 2, []
    ground = -half[2] - max(float(under), 0.0)
    number = lambda p, key: float(p[key])
    for k, p in enumerate(parts):
        assert isinstance(p, dict) and p.get("shape") in SHAPES, f'part {k}: "shape" is one of {SHAPES}'
        center, euler = np.asarray(p["center"], float), np.asarray(p.get("euler") or [0, 0, 0], float)
        assert center.shape == (3,) and euler.shape == (3,), f'part {k}: "center" and "euler" have three numbers'
        if p["shape"] == "box":
            size = np.asarray(p["size"], float)
            assert size.shape == (3,) and (size >= 0.01).all(), f'part {k}: "size" has three lengths of at least 0.01 m'
            V, F = BOX_VERTICES * size, BOX_FACES
        else:
            h = number(p, "height")
            r0, r1 = (
                (number(p, "radius"),) * 2
                if p["shape"] == "cylinder"
                else (number(p, "radius_bottom"), number(p, "radius_top"))
            )
            assert h >= 0.01 and max(r0, r1) >= 0.005 and min(r0, r1) >= 0, (
                f"part {k}: height of at least 0.01 m and radii of at least 0.005 m"
            )
            V, F = lathe([(-h / 2, max(r0, 0.003)), (h / 2, max(r1, 0.003))])
        V = Rotation.from_euler("xyz", euler, degrees=True).apply(V) + center
        assert (
            np.isfinite(V).all()
            and (np.abs(V[:, :2]) <= 2 * half[:2] + 0.5).all()
            and V[:, 2].min() >= ground - 0.3
            and V[:, 2].max() <= 2 * half[2] + 0.5
        ), f"part {k} lies far outside the object (box half sizes {half.round(2).tolist()}, floor at z = {ground:.2f})"
        out.append(
            dict(
                id=f"{k:02d}_{''.join(c for c in str(p.get('name', p['shape'])) if c.isalnum() or c == '_')[:20]}",
                vertices=V,
                faces=np.asarray(F),
                share=max(float(p.get("share") or 0), 0.01),
            )
        )
    lowest = min(o["vertices"][:, 2].min() for o in out)
    rest = min((ground, -half[2]), key=lambda z: abs(lowest - z))
    for o in out:
        o["vertices"] = o["vertices"] + [0, 0, rest - lowest]
    return out


def moved(solid, x):
    """The solids moved as one body: x = (shift x, shift y, turn about z in degrees, size factors along x, y, z);
    heights are scaled from the lowest point up, so the object keeps standing where it stands."""
    base, S = min(o["vertices"][:, 2].min() for o in solid), np.clip(np.asarray(x[3:6], float), 0.4, 2.5)
    turn, out = Rotation.from_euler("z", float(x[2]), degrees=True), []
    for o in solid:
        V = o["vertices"] * [S[0], S[1], 1.0]
        V[:, 2] = base + (o["vertices"][:, 2] - base) * S[2]
        out.append(dict(o, vertices=turn.apply(V) + [float(x[0]), float(x[1]), 0.0]))
    return out


def placed(solid, x=STILL):
    """The solids, moved as in moved(), as the parts of the object."""
    return [mesh(o["id"], o["vertices"], o["faces"], mass_fraction=o["share"]) for o in moved(solid, x)]


# ------------------------------------------------------------------ outlines in the photographs


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def box_outlines(scene, ids):
    """Per photo, {id: (H, W) bool}: the whole silhouette of each object's reconstructed box, whatever stands in front
    of it (a chair behind a table still has one). An object with a corner behind the camera has none in that photo."""
    from PIL import Image, ImageDraw

    from mundo.program.mesh import BOX_VERTICES, rotation_matrix

    objects = {o["id"]: o for o in scene.proxy["objects"]}
    out = []
    for i in range(len(scene)):
        c2w, K, row = scene.c2w[i], scene.context_K(i), {}
        for oid in ids:
            o = objects[oid]
            corners = (BOX_VERTICES * np.asarray(o["scale"], float)) @ np.array(
                rotation_matrix(o["rotation"])
            ).T + np.asarray(o["translation"], float)
            cam = (corners - c2w[:3, 3]) @ c2w[:3, :3]
            if cam[:, 2].min() < 0.05:
                continue
            uv = (cam @ np.asarray(K).T)[:, :2] / cam[:, 2:3]
            image = Image.new("1", (W, H))
            ImageDraw.Draw(image).polygon([tuple(q) for q in uv[ConvexHull(uv).vertices].tolist()], fill=1)
            row[oid] = np.asarray(image, bool)
        out.append(row)
    return out


def outlines(scene, concepts, checkpoint, device="cuda:0", threshold=0.35, max_views=16):
    """{id: {photo index: (H, W) bool}}: the SAM3 instance of each object in every photo that shows it. `concepts` maps
    an object id to the short noun phrase it is segmented by ('waste bin'); its last word alone ('bin') is tried as well.
    In a photo the instances go to the objects by overlap with their box outlines, largest first, one each; an instance
    counts when at least 60 % of it lies inside the box outline. An object may have no outline in any photo."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    concepts = {o: {c, c.split()[-1]} for o, c in concepts.items()}
    boxes = box_outlines(scene, list(concepts))
    seen = [(sum(int(m.sum()) for m in b.values() if m.sum() >= MIN_PIXELS), i) for i, b in enumerate(boxes)]
    views = sorted(i for area, i in sorted(seen, reverse=True)[:max_views] if area)
    model = Sam3Model.from_pretrained(checkpoint, local_files_only=True).eval().to(device)
    processor = Sam3Processor.from_pretrained(checkpoint, local_files_only=True)
    found = {o: {} for o in concepts}
    for i in views:
        image = scene.context_image(i)
        wanted = {o: c for o, c in concepts.items() if o in boxes[i] and boxes[i][o].sum() >= MIN_PIXELS}
        inputs = processor(images=image, return_tensors="pt").to(device)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")),
        ):
            features = model.get_vision_features(inputs.pixel_values)
        candidates = []
        for concept in sorted(set().union(*wanted.values())):
            text = processor(text=concept, return_tensors="pt").to(device)
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")),
            ):
                prediction = model(vision_embeds=features, **text)
            result = processor.post_process_instance_segmentation(
                prediction, threshold=threshold, mask_threshold=0.5, target_sizes=[(H, W)]
            )[0]
            for k, m in enumerate(result["masks"].cpu().numpy().astype(bool)):
                if m.sum() < 64:
                    continue
                for o, c in wanted.items():
                    inside = int((m & boxes[i][o]).sum())
                    if concept in c and inside / m.sum() >= 0.6:
                        candidates.append((inside, o, (concept, k), m))
        used_objects, used_masks = set(), set()
        for inside, o, key, m in sorted(candidates, key=lambda c: -c[0]):
            if key in used_masks or o in used_objects:
                continue
            used_masks.add(key)
            used_objects.add(o)
            found[o][i] = m
    del model
    torch.cuda.empty_cache()
    return found


def recorded(scene):
    """(n, H, W) the depth each photograph recorded at the pixels of its model image (inf where unknown); None when the
    scene comes without depth."""
    if scene.depth is None:
        return None
    from mundo.render.contexts import _crop_matrix

    hd, wd = scene.depth.shape[1:]
    v, u = np.mgrid[0:H, 0:W]
    out = np.full((len(scene), H, W), np.inf, np.float32)
    for j in range(len(scene)):
        A = (
            scene.depth_K[j] @ np.linalg.inv(scene.K[j]) @ np.linalg.inv(_crop_matrix(scene, j))
        )  # model-image pixel -> pixel of the depth map
        x, y = (
            (A[0, 0] * u + A[0, 1] * v + A[0, 2]).round().astype(int),
            (A[1, 0] * u + A[1, 1] * v + A[1, 2]).round().astype(int),
        )
        ok = (x >= 0) & (x < wd) & (y >= 0) & (y < hd)
        d = scene.depth[j][y[ok], x[ok]]
        out[j][ok] = np.where(np.isfinite(d) & (d > 0.05), d, np.inf)
    return out


def surface(scene, oid, masks, depth, most=20000):
    """(n, 3) points of the object's visible surface in its own frame: the pixels of its outlines `masks` {photo: (H, W)
    bool}, lifted with the photographs' depth. Points far outside the box (depth edges) are dropped."""
    from scipy.ndimage import binary_erosion

    from mundo.program.mesh import rotation_matrix

    if depth is None or not masks:
        return np.zeros((0, 3))
    o = next(x for x in scene.proxy["objects"] if x["id"] == oid)
    R, t, half = (
        np.array(rotation_matrix(o["rotation"])),
        np.asarray(o["translation"], float),
        np.asarray(o["scale"], float) / 2,
    )
    out = []
    for i, m in masks.items():
        v, u = np.nonzero(binary_erosion(m, iterations=2) & np.isfinite(depth[i]))
        z, K, c2w = depth[i][v, u], np.asarray(scene.context_K(i)), scene.c2w[i]
        world = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1) @ c2w[:3, :3].T + c2w[:3, 3]
        out.append((world - t) @ R)
    P = np.concatenate(out)
    P = P[(np.abs(P) <= 2 * half + 0.5).all(1)]
    return P[:: max(1, len(P) // most)]


def _measured(points, scale, ground, size=448):
    """(picture, the sentence that explains it) of the measured surface points in the object's frame."""
    from PIL import Image, ImageDraw

    half = np.asarray(scale, float) / 2
    lo, hi = np.minimum(np.r_[-half[:2], ground], points.min(0)), np.maximum(half, points.max(0))
    mid, span = (lo + hi) / 2, float((hi - lo).max()) * 1.15
    step, s = (0.1 if span <= 2.5 else 0.5), size / span
    image = Image.new("RGB", (3 * size, size), (24, 24, 24))
    draw = ImageDraw.Draw(image)
    for k, (a, b, name) in enumerate(
        (
            (0, 1, "from above: x right, y up"),
            (0, 2, "from the front: x right, z up"),
            (1, 2, "from the side: y right, z up"),
        )
    ):
        px = lambda va, vb: (k * size + size / 2 + (va - mid[a]) * s, size / 2 - (vb - mid[b]) * s)
        for axis, other in ((a, b), (b, a)):
            for g in np.arange(np.ceil((mid[axis] - span / 2) / step) * step, mid[axis] + span / 2, step):
                ends = [(g, mid[other] - span / 2), (g, mid[other] + span / 2)]
                draw.line(
                    [px(*e) if axis == a else px(*e[::-1]) for e in ends],
                    fill=(90, 90, 90) if abs(g) < 1e-6 else (52, 52, 52),
                    width=1,
                )
        if b == 2:
            draw.line([px(mid[a] - span / 2, ground), px(mid[a] + span / 2, ground)], fill=(230, 200, 40), width=2)
        draw.rectangle([px(-half[a], half[b]), px(half[a], -half[b])], outline=(255, 255, 255), width=1)
        draw.point([px(p[a], p[b]) for p in points[:: max(1, len(points) // 6000)]], fill=(60, 230, 80))
        draw.text((k * size + 6, 4), name, fill=(255, 255, 255))
        draw.line([(k * size, 0), (k * size, size)], fill=(0, 0, 0), width=2)
    low, high = np.percentile(points, 1, 0), np.percentile(points, 99, 0)
    return image, MEASURED.format(step=step, x=(low[0], high[0]), y=(low[1], high[1]), z=(low[2], high[2]))


def compare(scene, versions, masks, depth):
    """How versions of objects' parts agree with what the photographs show of the objects. `versions` {key: (id, solids)}
    -> {key: {'agreement', 'white', 'red', 'blue', 'offset', 'maps'}}. In each of the photos that show most of the
    object, its parts are drawn alone and every pixel is one of: 1 white, a part on the outline; 2 red, a part beside the
    outline where the photograph's depth reaches more than BEYOND past it (space seen to be empty); 3 blue, outline
    without a part; 4 grey, a part that is hidden or beside the outline at the depth the photograph has there. agreement
    = white / (white + red + blue) over those photos (without an outline: the share of the part pixels that are not red);
    'white', 'red', 'blue' are the shares; 'offset' the median metres the parts lie behind the measured surface on the
    white pixels; 'maps' {photo: (H, W) uint8}. Without depth every part pixel beside the outline is red."""
    from mundo.proxy.renderer import ProxyRenderer, scene_background
    from mundo.simulate.dynamics import edited_scene

    base = edited_scene(scene.proxy, dict(refined={}, moving=[]))
    objects = {o["id"]: o for o in base["objects"]}
    boxes, out = box_outlines(scene, sorted({oid for oid, _ in versions.values()})), {}
    with ProxyRenderer(W, H, background=scene_background(base)) as renderer:
        for key, (oid, solid) in versions.items():
            mine = masks.get(oid) or {}
            area = {i: int(m.sum()) for i, m in mine.items()} or {
                i: int(b[oid].sum()) for i, b in enumerate(boxes) if oid in b and b[oid].sum() >= MIN_PIXELS
            }
            target = dict(objects[oid], representation="parts", parts=placed(solid))
            target.pop("coarse_boxes", None)
            alone, maps, count, offsets = dict(base, objects=[target]), {}, np.zeros(5, int), []
            for i in sorted(sorted(area, key=lambda k: -area[k])[:FIT_VIEWS]):
                r = renderer.render(alone, scene.c2w[i], scene.context_K(i), draw_edges=False)
                S, M = r.instance > 0, mine.get(i, np.zeros((H, W), bool))
                empty = (
                    np.isfinite(depth[i]) & (depth[i] > r.depth + BEYOND)
                    if depth is not None
                    else np.ones((H, W), bool)
                )
                kind = np.zeros((H, W), np.uint8)
                kind[S], kind[M & ~S] = 4, 3
                kind[S & M], kind[S & ~M & empty] = 1, 2
                maps[i], count = kind, count + np.bincount(kind.ravel(), minlength=5)
                if depth is not None:
                    offsets.append((r.depth - depth[i])[(kind == 1) & np.isfinite(depth[i])])
            white, red, blue, grey = (int(c) for c in count[1:])
            total = white + red + blue if mine else white + red + grey
            share = lambda n: round(n / max(total, 1), 3)
            offsets = np.concatenate(offsets) if offsets else np.zeros(0)
            out[key] = dict(
                agreement=share(white if mine else grey + white),
                white=share(white),
                red=share(red),
                blue=share(blue),
                offset=round(float(np.median(offsets)), 3) if len(offsets) else 0.0,
                maps=maps,
            )
    return out


def _compared(scene, i, kind, window):
    """The comparison picture of photo i: the photograph dimmed, the part pixels in the colours of compare()."""
    from PIL import Image

    rgb = np.asarray(scene.context_image(i).convert("RGB").resize((W, H))) // 3
    for k, colour in ((1, (255, 255, 255)), (2, (235, 40, 40)), (3, (50, 90, 255)), (4, (140, 140, 140))):
        rgb[kind == k] = colour
    return Image.fromarray(rgb.astype(np.uint8)).crop(window).resize((448, 448), Image.LANCZOS)


def numbers(f):
    """A compare() finding in words."""
    text = (
        f"{f['white']:.0%} white, {f['red']:.0%} red, {f['blue']:.0%} blue"
        if f["white"] + f["blue"]
        else f"{f['red']:.0%} of the parts red"
    )
    return text + (
        f"; where white, the parts lie {abs(f['offset']):.2f} m {'behind' if f['offset'] > 0 else 'in front of'} the measured surface"
        if abs(f["offset"]) > 0.05
        else ""
    )


# ------------------------------------------------------------------ the agent's parts


def _window(mask, pad=0.35, least=120):
    """A padded window (u0, v0, u1, v1) around a mask."""
    v, u = np.nonzero(mask)
    cu, cv, half = (
        (u.min() + u.max()) / 2,
        (v.min() + v.max()) / 2,
        max(u.max() - u.min(), v.max() - v.min(), least) * (1 + pad) / 2,
    )
    return int(max(cu - half, 0)), int(max(cv - half, 0)), int(min(cu + half, W)), int(min(cv + half, H))


def _shown(scene, oid, masks, boxes):
    """Per chosen photo (index, window, picture): the photograph around the object with its box and axes drawn in and,
    where it has one, its outline. The photos with the largest outlines; without outlines, with the largest boxes."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation, binary_erosion

    from mundo.program.mesh import BOX_VERTICES, rotation_matrix

    o = next(x for x in scene.proxy["objects"] if x["id"] == oid)
    R, t, size = (
        np.array(rotation_matrix(o["rotation"])),
        np.asarray(o["translation"], float),
        np.asarray(o["scale"], float),
    )
    area = {i: int(m.sum()) for i, m in masks.items()} or {
        i: int(b[oid].sum()) for i, b in enumerate(boxes) if oid in b and b[oid].sum() >= MIN_PIXELS
    }
    out = []
    for i in sorted(sorted(area, key=lambda k: -area[k])[:SHOWN]):
        c2w, K = scene.c2w[i], np.asarray(scene.context_K(i))

        def pixel(local):
            cam = (np.atleast_2d(local) @ R.T + t - c2w[:3, 3]) @ c2w[:3, :3]
            return (cam @ K.T)[:, :2] / np.maximum(cam[:, 2:3], 1e-3)

        rgb = np.asarray(scene.context_image(i).convert("RGB").resize((W, H))).copy()
        if i in masks:
            rgb[binary_dilation(masks[i], iterations=2) & ~binary_erosion(masks[i])] = (40, 230, 60)
        image = Image.fromarray(rgb)
        draw, corners = ImageDraw.Draw(image), pixel(BOX_VERTICES * size)
        for a in range(8):
            for b in range(a + 1, 8):
                if (BOX_VERTICES[a] != BOX_VERTICES[b]).sum() == 1:
                    draw.line([tuple(corners[a]), tuple(corners[b])], fill=(255, 255, 255), width=1)
        for axis, colour in ((0, (235, 40, 40)), (1, (50, 90, 255))):
            a, b = pixel(np.zeros(3))[0], pixel(np.eye(3)[axis] * size[axis] * 0.6)[0]
            side = np.array([-(b - a)[1], (b - a)[0]]) / max(np.linalg.norm(b - a), 1e-6) * 6
            draw.line([tuple(a), tuple(b)], fill=colour, width=4)
            draw.polygon([tuple(b + (b - a) * 0.18), tuple(b + side), tuple(b - side)], fill=colour)
        seen = masks.get(i, np.zeros((H, W), bool)) | boxes[i].get(oid, np.zeros((H, W), bool))
        window = _window(seen)
        out.append((i, window, image.crop(window).resize((448, 448), Image.LANCZOS)))
    return out


def _described(o, state, under):
    w, d, h = (float(v) for v in o["scale"])
    raised = f", {under:.2f} m below the underside of the box (z = {-h / 2:.2f})" if under > 0.05 else ""
    return OBJECT.format(
        label=o.get("label", o["id"]), state=state, w=w, d=d, h=h, ground=-h / 2 - max(under, 0.0), raised=raised
    )


def model(scene, writer, wanted, masks, under, points, log=print):
    """The agent's parts for the objects `wanted` {id: 'what it does in the simulation'}: {id: (solids, the agent's
    parts)}. `masks` {id: {photo: outline}} (an object may have none), `under` {id: height of its box above the floor},
    `points` {id: surface()}.
    An object is missing from the result only when the agent gave no usable reply at all."""
    objects = {o["id"]: o for o in scene.proxy["objects"]}
    boxes, requests, checks = box_outlines(scene, list(wanted)), [], []
    for oid, state in wanted.items():
        o, shown = objects[oid], _shown(scene, oid, masks.get(oid, {}), boxes)
        pictures = (
            (f"The {len(shown)} pictures are " + (OUTLINED if masks.get(oid) else BOXED))
            if shown
            else "No photograph shows it."
        )
        ground = -float(o["scale"][2]) / 2 - max(under[oid], 0.0)
        picture, measured = _measured(points[oid], o["scale"], ground) if len(points[oid]) >= 50 else (None, "")
        text = MODEL.format(
            object=_described(o, state, under[oid]),
            pictures=pictures,
            measured=measured,
            most=MAX_PARTS,
            form=FORM,
            ground=ground,
        )
        images = [im for _, _, im in shown] + ([picture] if picture else [])
        requests.append((text, images))
        checks.append(lambda value, scale=o["scale"], u=under[oid]: (solids(value["parts"], scale, u), value["parts"]))
    replies = writer.ask(requests, checks, strict=False) if requests else []
    for oid, reply in zip(wanted, replies):
        log(
            f"[interactions] {oid}: "
            + (f"{len(reply[1])} parts from the agent" if reply else "the agent gave no usable reply")
        )
    return {oid: reply for oid, reply in zip(wanted, replies) if reply}


def _rendered(scene, shapes, views):
    """{photo index: render} of the scene with the objects in `shapes` {id: {'parts'}} drawn as their parts."""
    from mundo.proxy.renderer import ProxyRenderer, scene_background
    from mundo.simulate.dynamics import edited_scene

    base = edited_scene(scene.proxy, dict(refined=shapes, moving=[]))
    with ProxyRenderer(W, H, background=scene_background(base)) as renderer:
        return {i: renderer.render(base, scene.c2w[i], scene.context_K(i)) for i in views}


def _white(render, oid, window):
    """The window of a render with object `oid` in white and everything else dark."""
    from PIL import Image

    mine = render.instance == render.object_ids.index(oid) + 1 if oid in render.object_ids else np.zeros((H, W), bool)
    return (
        Image.fromarray(np.where(mine[..., None], 255, render.rgb // 3).astype(np.uint8))
        .crop(window)
        .resize((448, 448), Image.LANCZOS)
    )


def _tool(x):
    return (
        f" A fitting tool then shifted them by ({x[0]:+.2f}, {x[1]:+.2f}) m along x and y, turned them by {x[2]:.0f} degrees about z and resized them by the "
        f"factors ({x[3]:.2f}, {x[4]:.2f}, {x[5]:.2f}) along x, y and z, to cover the green outline."
    )


def review(scene, writer, wanted, masks, under, offered, log=print):
    """The agent corrects its parts against the photographs. `offered` {id: [(name, version)]}: the versions of the
    object it is shown, a version being {'parts': the agent's parts, 'values': how the fitting tool moved them or None,
    'found': its compare() finding}. Returns {id: ('use', name) | ('parts', solids, the agent's parts)}: the version
    that needs no correction, or the parts written again; an object without a usable reply is missing."""
    objects = {o["id"]: o for o in scene.proxy["objects"]}
    boxes = box_outlines(scene, list(offered))
    requests, checks, ids = [], [], []
    for oid, versions in offered.items():
        rows = _shown(scene, oid, masks.get(oid, {}), boxes)
        if not rows:
            continue
        n, o, names = len(rows), objects[oid], [name for name, _ in versions]
        images = [im for _, _, im in rows] + [
            _compared(scene, i, v["found"]["maps"][i], w) for _, v in versions for i, w, _ in rows
        ]
        pictures = (
            f"The first {n} pictures are "
            + (OUTLINED if masks.get(oid) else BOXED)
            + f" Then follow {n} comparison pictures for each version, in the order "
            f"of the versions, from the same {n} viewpoints, in order."
        )
        listed = "\n".join(
            f'- "{name}": {json.dumps(v["parts"])}.{_tool(v["values"]) if v["values"] else ""} Compared with the photographs: {numbers(v["found"])}.'
            for name, v in versions
        )
        text = REVIEW.format(
            object=_described(o, wanted[oid], under[oid]),
            versions=listed,
            pictures=pictures,
            compared=COMPARED,
            binding=BINDING,
            form=FORM,
            choices=" or ".join(f'"{name}"' for name in names),
        )

        def check(value, scale=o["scale"], u=under[oid], names=names):
            if value.get("parts"):
                return "parts", solids(value["parts"], scale, u), value["parts"]
            assert value.get("use") in names, '"use" or "parts" is needed'
            return "use", value["use"]

        requests.append((text, images))
        checks.append(check)
        ids.append(oid)
    replies = dict(zip(ids, writer.ask(requests, checks, strict=False) if requests else []))
    for oid in offered:
        r = replies.get(oid)
        log(
            f"[interactions] {oid}: "
            + (
                "no reply to the check"
                if not r
                else f"the agent takes its parts as {r[1]}"
                if r[0] == "use"
                else f"the agent corrects its parts ({len(r[2])} parts)"
            )
        )
    return {oid: r for oid, r in replies.items() if r}


def fix(scene, writer, wanted, masks, under, cases, found, shapes=None, log=print):
    """The agent rewrites objects a check found a problem with: {id: (solids, the agent's parts)} for those it rewrote.
    `cases` {id: (the agent's parts, how the fitting tool moved them or None, 'what the check found')}; `found` {id:
    compare() finding of the object as it stands}; `shapes` {id: {'parts'}}: every object as it is modelled now, given
    when a neighbour is part of the problem (the agent then also sees the object among its neighbours)."""
    objects = {o["id"]: o for o in scene.proxy["objects"]}
    boxes = box_outlines(scene, list(cases))
    shown = {oid: _shown(scene, oid, masks.get(oid, {}), boxes) for oid in cases}
    renders = _rendered(scene, shapes, sorted({i for rows in shown.values() for i, _, _ in rows})) if shapes else None
    requests, checks = [], []
    for oid, (parts, x, facts) in cases.items():
        rows, o, n = shown[oid], objects[oid], len(shown[oid])
        images = (
            [im for _, _, im in rows]
            + [_compared(scene, i, found[oid]["maps"][i], w) for i, w, _ in rows]
            + ([_white(renders[i], oid, w) for i, w, _ in rows] if renders else [])
        )
        pictures = (
            (
                f"The first {n} pictures are "
                + (OUTLINED if masks.get(oid) else BOXED)
                + f" The next {n} are comparison pictures of your parts as they stand now, "
                f"from the same {n} viewpoints, in order ({numbers(found[oid])})."
                + (
                    f" The last {n} pictures show the modelled scene from the same viewpoints: "
                    "your parts in white, everything else dark, other objects as their own parts where they are modelled, else as their boxes."
                    if renders
                    else ""
                )
            )
            if rows
            else "No photograph shows it."
        )
        tool = "" if x is None else _tool(x) + " The pictures and the check are of that result."
        text = FIX.format(
            object=_described(o, wanted[oid], under[oid]),
            parts=json.dumps(parts),
            tool=tool,
            pictures=pictures,
            compared=COMPARED,
            binding=BINDING,
            facts=facts,
            form=FORM,
        )
        requests.append((text, images))
        checks.append(lambda value, scale=o["scale"], u=under[oid]: (solids(value["parts"], scale, u), value["parts"]))
    replies = writer.ask(requests, checks, strict=False) if requests else []
    for oid, reply in zip(cases, replies):
        log(
            f"[interactions] {oid}: "
            + (f"the agent writes {len(reply[1])} parts again" if reply else "no usable reply to the check")
        )
    return {oid: reply for oid, reply in zip(cases, replies) if reply}


# ------------------------------------------------------------------ placing the parts on the outlines


def fit(scene, oid, solid, masks, refined=None, evaluations=140):
    """Place the solids of object `oid` on its outlines `masks` {photo index: (H, W) bool}: Nelder-Mead over placed()'s
    six numbers on the IoU of the rendered parts with the outlines, in the photos that show most of the object,
    started from the four quarter turns. The IoU is taken over the pixels of all those photos together, so a photo
    in which the object is mostly hidden weighs as little as it shows. `refined` {id: {'parts'}}: objects already
    modelled, drawn as their parts. Returns {'parts', 'iou', 'box_iou', 'views': {photo: iou}, 'values': the six numbers}."""
    from scipy.optimize import minimize

    from mundo.proxy.renderer import ProxyRenderer, scene_background
    from mundo.simulate.dynamics import edited_scene

    views = sorted(sorted(masks, key=lambda i: -int(masks[i].sum()))[:FIT_VIEWS])
    if not views:
        raise ValueError(f"{oid}: no outline to fit")
    base = edited_scene(scene.proxy, dict(refined={k: v for k, v in (refined or {}).items() if k != oid}, moving=[]))
    target = next(o for o in base["objects"] if o["id"] == oid)
    scale = [float(v) for v in target["scale"]]
    cams = {i: (scene.c2w[i], scene.context_K(i)) for i in views}
    with ProxyRenderer(W, H, background=scene_background(base)) as renderer:

        def score(parts=None):
            """(IoU over all views together, {view: IoU}) of the object as drawn: its box, or `parts`."""
            if parts is not None:
                target["representation"], target["parts"] = "parts", parts
                target.pop("coarse_boxes", None)
            both = union = 0
            per_view = {}
            for i in views:
                r = renderer.render(base, *cams[i], draw_edges=False)
                mine = r.instance == r.object_ids.index(oid) + 1 if oid in r.object_ids else np.zeros((H, W), bool)
                both, union, per_view[i] = (
                    both + int((mine & masks[i]).sum()),
                    union + int((mine | masks[i]).sum()),
                    iou(mine, masks[i]),
                )
            return both / max(union, 1), per_view

        box_iou = score()[0]
        start = lambda turn: np.array([0.0, 0.0, turn, 1.0, 1.0, 1.0])
        turn = max((0.0, 90.0, 180.0, 270.0), key=lambda a: score(placed(solid, start(a)))[0] - 1e-3 * (a > 0))
        x0, step, best = start(turn), np.array([0.06 * scale[0], 0.06 * scale[1], 10.0, 0.1, 0.1, 0.08]), {}

        def loss(x):
            value, per_view = score(placed(solid, x))
            if value > best.get("iou", -1):
                best.update(iou=value, x=np.array(x), views=per_view)
            return -value

        simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[k] * step[k] for k in range(len(x0))])
        minimize(
            loss,
            x0,
            method="Nelder-Mead",
            options=dict(maxfev=evaluations, initial_simplex=simplex, xatol=1e-3, fatol=1e-4),
        )
    parts = placed(solid, best["x"])
    from mundo.program.mesh import local_mesh

    for p in parts:
        local_mesh(p)  # refused here, not in the simulation, when a part is not a valid shape
    return dict(
        parts=parts,
        iou=round(best["iou"], 3),
        box_iou=round(box_iou, 3),
        views={int(i): round(v, 3) for i, v in best["views"].items()},
        values=[round(float(v), 4) for v in best["x"]],
    )


def _fit_job(job):
    scene, refined, oid, solid, masks = job
    return fit(scene, oid, solid, masks, refined)


def fit_many(scene, jobs, refined=None, workers=None):
    """fit() for several objects at once: jobs [(id, solids, masks)] -> {id: result}, each object against the boxes of
    the others and the parts of the objects in `refined`."""
    import os
    from multiprocessing import get_context

    workers = max(1, min(workers or max(1, (os.cpu_count() or 2) // 4), len(jobs), 12))
    with get_context("spawn").Pool(workers) as pool:
        return dict(zip([j[0] for j in jobs], pool.map(_fit_job, [(scene, refined, *j) for j in jobs], chunksize=1)))
