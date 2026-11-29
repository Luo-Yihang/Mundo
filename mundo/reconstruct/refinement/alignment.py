"""Numerical checks of the object boxes against the views.

Mask check: in every view that has an instance mask of an object, the box is projected and its silhouette compared
with the mask. Two numbers come out: how much of the mask the box covers (coverage) and how much of the box
silhouette lies on the object (tightness). Pixels where something nearer than the box is observed are left out, so
an occluder does not count against the box.

Free-space check: a camera stood in free space and its depth map shows the nearest surface along every ray, so a box
that holds a camera, or that the views look through, fills space that was empty.

The numbers are shown to the agent and flag objects for its attention. They are hypotheses: a box around a chair is
expected to be loose, and a mask or a depth map can be wrong.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, QhullError
from shapely.geometry import MultiPoint

from ..geometry.transforms import box_corners, box_rotation, project_points
from ..proposals.lifting import lift_mask, quaternion_rotation, reliable_depth, unpack_masks

# mask check
MAX_MASKS = 12  # masks of an object that are scored, the highest-scoring ones
MIN_MASK_PIXELS = 64  # a smaller mask is not scored
MIN_VISIBLE_PIXELS = 32  # a box silhouette with less left after occlusion is not scored
OCCLUSION_MARGIN = 0.06  # a surface this much nearer than the box (relative depth) hides it
MIN_COVERAGE, MIN_TIGHTNESS, MIN_POINTS_INSIDE = 0.7, 0.2, 0.3  # an object below one of these is flagged

# free-space check
DEPTH_MARGIN = 0.08  # relative depth within which an observed surface lies at a point
FAR_RATIO = 1.5  # one view that sees this many times as deep as a point makes it free space
MIN_THROUGH_VIEWS = 2  # otherwise this many views have to see past the point
CARVE_GRID = 8  # cells per box axis when a box is cut back
UNSEEN_WEIGHT = 0.5  # worth of a cell no view observes, against 1 for a cell with observed surface
CARVE_SHARE, CARVE_FOLIAGE_SHARE = 0.25, 0.15  # share of a box seen through from which it is cut back
MOST_THROUGH = 0.5  # a left-out body seen through by this share is no obstacle

VIEW_SAMPLES, BLOCKING_SAMPLES = 5, 7  # points per box axis that stand for the box in a view
HIDDEN_MARGIN = 0.15  # a surface this much nearer than a box point (relative depth) hides it
PAST_RATIO = 1.3  # a view sees past a box point when the observed depth is this many times its depth
OVERLAP_SHARE = 0.25  # share of the smaller footprint that two boxes of one kind may not share

GROUND_PATCHES = ("water", "terrain", "road_paved")
# Solid bodies are checked against free space: no camera sees through them, so a box of theirs that cameras look
# through is too large or displaced. These are the open-air classes, in scenes with open sky, and structural members
# (columns, pillars, piers) in every scene. Furniture is not checked: a box around a chair holds air by design.
OPEN_AIR_BODIES = ("building_structure", "vegetation", "infrastructure")
STRUCTURAL = ("column", "pillar", "pier", "pilaster")


def _category(obj):
    return str(obj.get("category", "")).lower()


def _inside(points, box):
    """Which of the points lie inside a box."""
    local = (np.asarray(points, float) - np.asarray(box["translation"], float)) @ box_rotation(box)
    return (np.abs(local) <= np.asarray(box["scale"], float) / 2).all(-1)


def _in_view(points, geometry, frame):
    """Points in a view: their pixels, their depth, which of them fall in the image, and for those whether the depth
    map is valid at their pixel and the depth it observes there."""
    pixels, depth = project_points(points, geometry["K"][frame], geometry["c2w"][frame])
    h, w = geometry["depth"].shape[1:]
    front = depth > 1e-3
    u, v = np.zeros(len(points), int), np.zeros(len(points), int)
    u[front], v[front] = np.rint(pixels[front, 0]).astype(int), np.rint(pixels[front, 1]).astype(int)
    shown = front & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u[shown], v[shown]
    return pixels, depth, shown, geometry["valid"][frame][v, u], geometry["depth"][frame][v, u]


# ---- mask check


def silhouette(box, K, c2w, shape):
    """Filled convex outline of a projected box and its nearest depth, or (None, None) when the box is not in front
    of the camera or outside the image."""
    pixels, depth = project_points(box_corners(box), K, c2w)
    if np.any(depth <= 1e-3) or not np.isfinite(pixels).all():
        return None, None
    h, w = shape
    if pixels[:, 0].max() < 0 or pixels[:, 1].max() < 0 or pixels[:, 0].min() >= w or pixels[:, 1].min() >= h:
        return None, None
    try:
        hull = ConvexHull(pixels)
    except QhullError:  # the box is seen edge-on
        return None, None
    canvas = Image.new("L", (w, h), 0)
    ImageDraw.Draw(canvas).polygon([tuple(pixels[i]) for i in hull.vertices], fill=1)
    return np.asarray(canvas, bool), float(depth.min())


def _masks_by_frame(rows, masks, shape):
    """The mask of an object in each frame. An object built from several proposals can own several masks in one
    frame: its mask is their union."""
    parts = {}
    for row, mask in zip(rows, unpack_masks(masks["masks"][rows], shape) if rows else []):
        parts.setdefault(int(masks["frames"][row]), []).append(mask)
    return {frame: p[0] if len(p) == 1 else np.logical_or.reduce(p) for frame, p in parts.items()}


def _view_score(obj, mask, frame, geometry):
    """(coverage, tightness) of a box against the mask of its object in one frame, or None when the view cannot say."""
    outline, near = silhouette(obj, geometry["K"][frame], geometry["c2w"][frame], mask.shape)
    if outline is None or mask.sum() < MIN_MASK_PIXELS:
        return None
    depth = geometry["depth"][frame]
    occluded = geometry["valid"][frame] & (depth < near * (1 - OCCLUSION_MARGIN)) & ~mask
    visible = outline & ~occluded
    if visible.sum() < MIN_VISIBLE_PIXELS:
        return None
    inter = (visible & mask).sum()
    return inter / mask.sum(), inter / visible.sum()


def object_points(rows, masks, geometry, *, max_masks=12, cap=800):
    """World points of an object from its best-scoring masks."""
    rows = sorted(dict.fromkeys(rows), key=lambda r: -float(masks["scores"][r]))[:max_masks]
    shape = tuple(int(v) for v in masks["shape"])
    cache, clouds = {}, []
    for row in rows:
        frame = int(masks["frames"][row])
        if frame not in cache:
            cache[frame] = reliable_depth(geometry, frame)
        cloud = lift_mask(unpack_masks(masks["masks"][[row]], shape)[0], geometry, frame, cache[frame], cap=cap)
        if len(cloud):
            clouds.append(cloud)
    return np.vstack(clouds) if clouds else np.zeros((0, 3))


def inside_share(box, points, slack=1.08):
    """Share of the points that the box, enlarged by `slack`, holds; None without points."""
    if not len(points):
        return None
    local = (points - np.asarray(box["translation"], float)) @ quaternion_rotation(box["rotation"])
    return float(np.all(np.abs(local) <= np.asarray(box["scale"], float) / 2 * slack, axis=1).mean())


def score_objects(objects, mask_rows, masks, geometry, *, points=False):
    """objects: scene boxes; mask_rows: object id -> rows of the mask archive; masks: loaded mask archive.

    Returns object id -> dict(views, frames, coverage, tightness, points_inside): medians over the scored views (None
    without one) and, with `points`, the share of the object's own surface points that the box holds.
    """
    shape = tuple(int(v) for v in masks["shape"])
    result = {}
    for obj in objects:
        rows = list(dict.fromkeys(mask_rows.get(obj["id"], [])))
        if len(rows) > MAX_MASKS:
            rows = sorted(rows, key=lambda r: -float(masks["scores"][r]))[:MAX_MASKS]
        coverage, tightness, frames = [], [], []
        for frame, mask in _masks_by_frame(rows, masks, shape).items():
            score = _view_score(obj, mask, frame, geometry)
            if score is not None:
                coverage.append(score[0])
                tightness.append(score[1])
                frames.append(frame)
        inside = None
        if points and rows:
            inside = inside_share(obj, object_points(rows, masks, geometry, max_masks=6, cap=400))
        result[obj["id"]] = dict(
            views=len(frames),
            frames=frames,
            points_inside=None if inside is None else round(inside, 3),
            coverage=round(float(np.median(coverage)), 3) if frames else None,
            tightness=round(float(np.median(tightness)), 3) if frames else None,
        )
    return result


def triage(scores):
    """Objects worth an agent's attention, each with the reason in words."""
    flagged = []
    for oid, s in scores.items():
        if not s["views"]:
            flagged.append(
                dict(object_id=oid, reason="no instance mask supports this box; check it against the photographs")
            )
            continue
        if s["coverage"] < MIN_COVERAGE:
            reason = f"the box covers only {round(100 * s['coverage'])}% of the object's mask: part of the body lies outside it"
        elif s.get("points_inside") is not None and s["points_inside"] < MIN_POINTS_INSIDE:
            reason = f"only {round(100 * s['points_inside'])}% of the object's 3D points lie inside the box: it is displaced in depth or too small"
        elif s["tightness"] < MIN_TIGHTNESS:
            reason = f"only {round(100 * s['tightness'])}% of the box silhouette lies on the object: the box is too large or displaced"
        else:
            continue
        flagged.append(dict(object_id=oid, frames=s["frames"][:4], reason=reason))
    return flagged


def checkable(objects, mask_rows):
    """Mask rows per object for the check. A flat ground patch (water, terrain, pavement) that no instance mask names
    is left out: it has no body of its own to compare with, and flagging it only costs editing time."""
    mine = {o["id"]: [r for s in o["source_ids"] for r in mask_rows.get(s, [])] for o in objects}
    category = {o["id"]: _category(o) for o in objects}
    return {k: v for k, v in mine.items() if v or category[k] not in GROUND_PATCHES}


# ---- free-space check


def solid_body(obj, open_air):
    """True for an object whose box is checked against free space (see OPEN_AIR_BODIES)."""
    category = _category(obj)
    return (open_air and category in OPEN_AIR_BODIES) or any(
        word in category.replace("_", " ").split() for word in STRUCTURAL
    )


def cameras_inside(objects, geometry):
    """Input frames whose camera stands inside an object box, per object. A camera stood in free space, so a box
    around it fills space that was empty (a row box across a passage, a solid box for an open structure)."""
    centres = np.asarray(geometry["c2w"], float)[:, :3, 3]
    found = {}
    for o in objects:
        hit = np.nonzero(_inside(centres, o))[0]
        if len(hit):
            found[o["id"]] = hit.tolist()
    return found


def depth_evidence(points, geometry, *, margin=DEPTH_MARGIN):
    """What the depth maps say about points: `through` [frames, points] where the observed surface of a frame lies
    behind the point (the camera saw past it), `free` [points] where that makes the point free space (two frames see
    past it, or one frame sees more than FAR_RATIO times as deep), and `surface` [points] where some frame observes a
    surface at the point. A nearer surface (an occluder) or a pixel without valid depth (sky, low confidence) says
    nothing about the point."""
    points = np.asarray(points, float)
    frames = len(geometry["c2w"])
    through, surface, beyond = (np.zeros((frames, len(points)), bool) for _ in range(3))
    for frame in range(frames):
        _, depth, shown, valid, observed = _in_view(points, geometry, frame)
        ok = shown.copy()
        ok[shown] = valid
        ratio = observed[valid] / depth[ok]
        through[frame, ok] = ratio > 1 + margin
        surface[frame, ok] = np.abs(ratio - 1) <= margin
        beyond[frame, ok] = ratio > FAR_RATIO
    free = (through.sum(0) >= MIN_THROUGH_VIEWS) | beyond.any(0)
    return through, free, surface.any(0) & ~free


def box_samples(obj, grid):
    """Centres of the grid x grid x grid cells of a box, world frame, in C order of the box axes."""
    t = (np.arange(grid) + 0.5) / grid - 0.5
    local = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * np.asarray(obj["scale"], float)
    return local @ box_rotation(obj).T + np.asarray(obj["translation"], float)


def seen_through(objects, geometry, *, grid=6):
    """Share of each box that the input views look through, with the frames that do, per object.

    A cell of the box is free space when depth maps lie clearly behind it (depth_evidence). A solid body is never
    looked through, so a large share means that the box is too large, is displaced, or fills an opening."""
    found = {}
    for o in objects:
        through, free, _ = depth_evidence(box_samples(o, grid), geometry)
        frames = (
            [int(f) for f in np.argsort(-through[:, free].sum(1))[:4] if through[f, free].any()] if free.any() else []
        )
        found[o["id"]] = dict(share=round(float(free.mean()), 3), frames=frames)
    return found


def carved(obj, geometry, up, *, free_cost=0.3):
    """The part of a box that the input views do not look through, as a box of the same orientation, or None when
    the box stays as it is.

    Every cell of the box is free space (depth maps lie behind it), observed surface, or unseen. The result is the
    block of cells with the largest balance of surface and unseen cells against free cells. Free cells cost little, so
    the block still bounds the body (the air inside the outline of a stepped building or a tree stays in) and only
    margins with no observed surface beyond them are cut; unseen cells count for less than observed surface, so the
    hidden side of a body is kept. The block starts at the side the box rests on, so the box stays on its support.
    A box with no observed surface left is displaced rather than too large and is left for the editor."""
    grid = CARVE_GRID
    scale = np.asarray(obj["scale"], float)
    R = box_rotation(obj)
    _, free, solid = depth_evidence(box_samples(obj, grid), geometry)
    weight = np.where(free, -free_cost, np.where(solid, 1.0, UNSEEN_WEIGHT)).reshape(grid, grid, grid)
    along = R.T @ np.asarray(up, float)
    vertical = int(np.argmax(np.abs(along)))
    upside_down = along[vertical] < 0
    if upside_down:  # cell 0 of the vertical axis is the bottom
        weight = np.flip(weight, vertical)

    # the weight of every block of cells [lo, hi) from a summed-volume table; on the vertical axis lo is the bottom
    total = np.zeros((grid + 1,) * 3)
    total[1:, 1:, 1:] = weight.cumsum(0).cumsum(1).cumsum(2)
    lo, hi = np.array([(a, b) for a in range(grid) for b in range(a + 1, grid + 1)]).T
    spans = [(np.zeros(grid, int), np.arange(1, grid + 1)) if axis == vertical else (lo, hi) for axis in range(3)]
    (a0, a1), (b0, b1), (c0, c1) = [
        (l[s], h[s]) for (l, h), s in zip(spans, np.ix_(*[np.arange(len(l)) for l, _ in spans]))
    ]
    sums = (
        total[a1, b1, c1]
        - total[a0, b1, c1]
        - total[a1, b0, c1]
        - total[a1, b1, c0]
        + total[a0, b0, c1]
        + total[a0, b1, c0]
        + total[a1, b0, c0]
        - total[a0, b0, c0]
    )
    best = np.unravel_index(int(np.argmax(sums)), sums.shape)
    lo = np.array([spans[axis][0][n] for axis, n in enumerate(best)])
    hi = np.array([spans[axis][1][n] for axis, n in enumerate(best)])
    block = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    if (hi - lo == grid).all() or not (weight[block] == 1).any():
        return None
    if upside_down:
        lo[vertical], hi[vertical] = grid - hi[vertical], grid - lo[vertical]
    centre = ((lo + hi) / 2 / grid - 0.5) * scale
    return dict(
        translation=(np.asarray(obj["translation"], float) + centre @ R.T).tolist(),
        rotation=list(obj["rotation"]),
        scale=((hi - lo) / grid * scale).tolist(),
    )


def carve_objects(state, scene, geometry, up, *, open_air=True):
    """Candidate state in which boxes that input views look through are cut back to their solid part, and a report.
    Only boxes of solid bodies are touched (solid_body; `open_air` says whether the scene has open sky). Vegetation is
    cut harder (from a smaller share, and free cells cost as much as surface cells earn): a tree is irregular, and a
    box that bounds all of it hides what the cameras see past it, while a smaller box loses nothing the views depend
    on. So is a box that blots out a view that sees past it."""
    actual = {o["id"]: o for o in scene["objects"]}
    candidate = deepcopy(state)
    report = []
    for target in candidate["program"]["objects"]:
        obj = actual.get(target["id"])
        if obj is None or not solid_body(obj, open_air):
            continue
        foliage = _category(obj) == "vegetation"
        before = seen_through([obj], geometry)[obj["id"]]
        blot = bool(blocking_views([obj], geometry, min_share=0.5))
        if before["share"] < (CARVE_FOLIAGE_SHARE if foliage else CARVE_SHARE) and not blot:
            continue
        box = carved(obj, geometry, up, free_cost=1.0) if foliage or blot else carved(obj, geometry, up)
        if box is None:
            continue
        after = seen_through([dict(box, id=obj["id"])], geometry)[obj["id"]]
        target["box"] = box
        report.append(
            dict(
                object_id=obj["id"],
                seen_through=[before["share"], after["share"]],
                frames=before["frames"],
                volume_ratio=round(float(np.prod(box["scale"]) / max(float(np.prod(obj["scale"])), 1e-9)), 3),
                box_before={k: obj[k] for k in ("translation", "rotation", "scale")},
                box_after=box,
            )
        )
    return candidate, dict(
        objects=report,
        note="Outer layers of boxes that at least two input views look through were removed; "
        "the evidence is predicted depth, which can be wrong on glass, water and thin parts.",
    )


def hidden_obstacles(seeds, geometry, up, *, drawn=()):
    """Bodies that the proxy does not draw, as boxes a camera path keeps out of: what was left out still stands there.
    A seed box is cut back to its solid part; one that the views mostly see past, that holds an input camera or that
    lies inside a drawn box adds nothing and is dropped."""
    centres = np.asarray(geometry["c2w"], float)[:, :3, 3]
    out = []
    for seed in seeds:
        box = dict(
            id=seed["id"],
            translation=list(seed["translation"]),
            rotation=list(seed["rotation"]),
            scale=list(seed["scale"]),
        )
        share = seen_through([box], geometry, grid=4)[seed["id"]]["share"]
        if share >= CARVE_SHARE:
            cut = carved(box, geometry, up)
            if cut is not None:
                box.update(cut)
                share = seen_through([box], geometry, grid=4)[seed["id"]]["share"]
        if share >= MOST_THROUGH or _inside(centres, box).any():
            continue
        if any(_inside(box["translation"], other) for other in drawn):
            continue
        out.append(
            dict(
                box,
                id="hidden_" + seed["id"],
                label=seed.get("label", "hidden body"),
                category=seed.get("category", "object"),
                source_ids=[seed["id"]],
                representation="box",
                physics={"static": True},
                confidence=1.0,
            )
        )
    return out


# ---- boxes in the views, and against each other


def _spread_points(obj, samples):
    """samples x samples x samples points spread evenly through a box, its faces included, world frame."""
    t = np.linspace(-0.5, 0.5, samples)
    grid = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    return grid * np.asarray(obj["scale"], float) @ box_rotation(obj).T + np.asarray(obj["translation"], float)


def view_shares(objects, geometry):
    """The largest share of an input view each box fills, counting only what no nearer surface hides. This says how
    much a body matters at the scale of the scene, in any units: in a large place a chair fills little of any view."""
    h, w = geometry["depth"].shape[1:]
    found = {}
    for o in objects:
        points = _spread_points(o, VIEW_SAMPLES)
        best = 0.0
        for frame in range(len(geometry["c2w"])):
            pixels, depth, ok, valid, observed = _in_view(points, geometry, frame)
            if ok.sum() < 3:
                continue
            seen = np.where(valid, observed >= depth[ok] * (1 - HIDDEN_MARGIN), True)
            shown = pixels[ok][seen]
            if len(shown) < 3 or float(np.prod(np.ptp(shown, axis=0))) / (w * h) <= best:
                continue
            try:
                best = max(best, float(ConvexHull(shown).volume) / (w * h))
            except QhullError:
                pass
        found[o["id"]] = round(best, 4)
    return found


def blocking_views(objects, geometry, *, min_share=0.25):
    """Views in which a box stands in front of what the view really sees, over at least `min_share` of the image, per
    object as (frame, share). No body hides what a photograph shows, so such a box is wrong whatever it is."""
    h, w = geometry["depth"].shape[1:]
    found = {}
    for o in objects:
        points = _spread_points(o, BLOCKING_SAMPLES)
        best = (None, 0.0)
        for frame in range(len(geometry["c2w"])):
            pixels, depth, ok, valid, observed = _in_view(points, geometry, frame)
            if ok.sum() < 8:
                continue
            past = valid & (observed > depth[ok] * PAST_RATIO)
            if not past.any() or float(np.prod(np.ptp(pixels[ok], axis=0))) / (w * h) * past.mean() <= max(
                best[1], min_share
            ):
                continue
            try:
                area = float(ConvexHull(pixels[ok]).volume) / (w * h)
            except QhullError:
                continue
            if area * past.mean() > max(best[1], min_share):
                best = (frame, round(area * float(past.mean()), 3))
        if best[0] is not None:
            found[o["id"]] = best
    return found


def overlapping_kinds(objects):
    """Boxes of one category at one height whose footprints overlap by more than OVERLAP_SHARE of the smaller, as
    (id, id, share). Things of one kind do not stand inside each other, so this is a group box that swallowed its
    neighbour or a body boxed twice. Building masses and trees are left out: they are drawn as adjoining or stacked
    boxes that may overlap."""
    groups = defaultdict(list)
    for o in objects:
        if _category(o) not in OPEN_AIR_BODIES:
            groups[_category(o)].append(o)
    found = []
    for group in groups.values():
        rows = [(o, MultiPoint(box_corners(o)[:, :2]).convex_hull, box_corners(o)[:, 2]) for o in group]
        for i, (a, pa, za) in enumerate(rows):
            for b, pb, zb in rows[:i]:
                if min(za.max(), zb.max()) <= max(za.min(), zb.min()):
                    continue
                area = pa.intersection(pb).area
                if area > OVERLAP_SHARE * max(min(pa.area, pb.area), 1e-9):
                    found.append((a["id"], b["id"], round(float(area / min(pa.area, pb.area)), 2)))
    return found
