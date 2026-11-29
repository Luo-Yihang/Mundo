"""Masks lifted to 3D: the instance masks of the views become upright boxes in the scene frame (Z up, ground at z = 0).

A mask is lifted to the surface points it covers, masks of different views are linked when the surface of one
lands inside the other, and each group of linked masks gets one box fitted to its points. A body seen in two views
is as valid a proposal as one seen in twenty.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

MIN_VIEWS = 2  # views that must show a body (all views, when the scene has fewer)
MIN_POINTS = 60  # lifted points a body needs


def pack_masks(masks):
    """Boolean masks (n, H, W) as one row of bits per mask."""
    masks = np.asarray(masks, bool)
    return np.packbits(masks.reshape(len(masks), -1), axis=1) if len(masks) else np.zeros((0, 1), np.uint8)


def unpack_masks(packed, shape):
    """Rows of pack_masks back as boolean masks (n, H, W)."""
    h, w = int(shape[0]), int(shape[1])
    if not len(packed):
        return np.zeros((0, h, w), bool)
    return np.unpackbits(packed, axis=1)[:, : h * w].reshape(-1, h, w).astype(bool)


def reliable_depth(geometry, frame, relative_step=0.04):
    """Valid depth away from depth discontinuities, where predicted depth smears foreground into background."""
    z = geometry["depth"][frame]
    ok = geometry["valid"][frame] & np.isfinite(z) & (z > 0)
    return ok & ((ndimage.maximum_filter(z, 3) - ndimage.minimum_filter(z, 3)) < relative_step * z)


def lift_mask(mask, geometry, frame, ok, *, cap=1500, rng=None):
    """World points on the surface a mask covers, eroded so the silhouette edge does not leak background."""
    m = ndimage.binary_erosion(mask, iterations=2) & ok
    if m.sum() < 30:
        m = mask & ok
    ys, xs = np.nonzero(m)
    if len(ys) > cap:
        pick = (rng or np.random.default_rng(0)).choice(len(ys), cap, replace=False)
        ys, xs = ys[pick], xs[pick]
    z = geometry["depth"][frame][ys, xs]
    K, pose = geometry["K"][frame], geometry["c2w"][frame]
    camera = np.c_[(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z]
    return camera @ pose[:3, :3].T + pose[:3, 3]


def project(points, geometry, frame):
    """World points in a view: pixel coordinates u, v and depth z."""
    pose, K = geometry["c2w"][frame], geometry["K"][frame]
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = camera[:, 0] / z * K[0, 0] + K[0, 2]
        v = camera[:, 1] / z * K[1, 1] + K[1, 2]
    return u, v, z


def suppress_duplicates(frames, scores, masks, *, iou=0.7, containment=0.9):
    """Within one frame the same body often answers several prompts; keep its best-scoring mask."""
    keep = np.ones(len(frames), bool)
    for frame in np.unique(frames):
        index = np.nonzero(frames == frame)[0]
        index = index[np.argsort(-scores[index])]
        area = masks[index].reshape(len(index), -1).sum(1)
        for a in range(len(index)):
            if not keep[index[a]]:
                continue
            for b in range(a + 1, len(index)):
                if not keep[index[b]]:
                    continue
                inter = (masks[index[a]] & masks[index[b]]).sum()
                if (
                    inter / max(area[a] + area[b] - inter, 1) > iou
                    or inter / max(min(area[a], area[b]), 1) > containment
                ):
                    keep[index[b]] = False
    return keep


def associate(frames, masks, points, geometry, *, depth_tolerance=0.08, accept=0.5, veto=0.25):
    """Group detections of different frames that show the same surface.

    score[a, b] is the share of a's surface, among the part visible in b's frame, that falls inside b's mask.
    Pairs are merged best-first; two disjoint masks of one frame never end up in the same group.
    """
    n, frame_count = len(points), len(geometry["depth"])
    h, w = geometry["depth"].shape[1:]
    by_frame = {f: np.nonzero(frames == f)[0] for f in range(frame_count)}
    score = np.full((n, n), np.nan, np.float32)
    for a in range(n):
        P = points[a]
        if len(P) < 30:
            continue
        for f in range(frame_count):
            if f == frames[a] or not len(by_frame[f]):
                continue
            u, v, z = project(P, geometry, f)
            ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
            inside = (z > 1e-3) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            if inside.sum() < 0.2 * len(P):
                continue
            ui, vi, zi = ui[inside], vi[inside], z[inside]
            seen = geometry["valid"][f][vi, ui] & (np.abs(geometry["depth"][f][vi, ui] - zi) < depth_tolerance * zi)
            if seen.sum() < 0.15 * len(P):
                continue
            score[a, by_frame[f]] = masks[by_frame[f]][:, vi[seen], ui[seen]].mean(1)
    high, low = np.fmax(score, score.T), np.fmin(score, score.T)
    edges = sorted(
        (
            (float(high[a, b]), a, b)
            for a in range(n)
            for b in range(a + 1, n)
            if high[a, b] >= accept and not low[a, b] < veto
        ),
        reverse=True,
    )
    parent = list(range(n))
    members = {i: {int(frames[i]): [i]} for i in range(n)}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        clash = any(
            f in members[rb]
            and not any(
                (masks[i] & masks[j]).sum() > 0.3 * min(masks[i].sum(), masks[j].sum())
                for i in members[ra][f]
                for j in members[rb][f]
            )
            for f in members[ra]
        )
        if clash:
            continue
        parent[rb] = ra
        for f, ids in members.pop(rb).items():
            members[ra].setdefault(f, []).extend(ids)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _footprint(xy, theta, low=1.5, high=98.5):
    """Percentile extent of ground-plane points along the axes of a rectangle turned by theta."""
    c, s = np.cos(theta), np.sin(theta)
    q = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(q, [low, high], axis=0)
    return lo, hi


def fit_box(points, *, floor_contact=0.06):
    """Upright box around a point set: the yaw with the smallest robust footprint, percentile extents,
    and a bottom snapped to the floor when the body reaches it."""
    P = np.asarray(points, float)
    if len(P) > 200:  # drop isolated points before taking extents
        distance, _ = cKDTree(P).query(P, k=min(9, len(P)))
        mean = distance[:, 1:].mean(1)
        P = P[mean < mean.mean() + 2.5 * mean.std()]
    centre = P[:, :2].mean(0)
    xy = P[:, :2] - centre
    best = None
    for theta in np.deg2rad(np.arange(0, 90, 2.0)):
        lo, hi = _footprint(xy, theta)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, theta)
    for theta in best[1] + np.deg2rad(np.arange(-2, 2.01, 0.25)):
        lo, hi = _footprint(xy, theta)
        area = float(np.prod(hi - lo))
        if area < best[0]:
            best = (area, theta)
    theta = best[1]
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    lo, hi = _footprint(xy, theta, 1, 99)
    z_low, z_high = np.percentile(P[:, 2], [1, 99])
    if z_low < floor_contact * max(z_high - z_low, 0.5) + 0.03:
        z_low = 0.0
    xy_centre = ((lo + hi) / 2) @ rotation.T + centre
    return dict(
        translation=[float(xy_centre[0]), float(xy_centre[1]), float((z_low + z_high) / 2)],
        scale=[float(max(hi[0] - lo[0], 0.02)), float(max(hi[1] - lo[1], 0.02)), float(max(z_high - z_low, 0.02))],
        rotation=[float(np.cos(theta / 2)), 0.0, 0.0, float(np.sin(theta / 2))],
    )


def propose(frames, label_ids, scores, masks, labels, geometry):
    """Boxes from the instance masks of all views.

    frames, label_ids, scores: (n,) view, index into `labels` and score of each mask; masks: (n, H, W) bool.
    Returns (objects, groups); groups[i] lists the masks behind objects[i].
    """
    kept = np.nonzero(suppress_duplicates(frames, scores, masks))[0]
    frames, scores, masks, label_ids = frames[kept], scores[kept], masks[kept], label_ids[kept]
    ok = [reliable_depth(geometry, f) for f in range(len(geometry["depth"]))]
    rng = np.random.default_rng(0)
    points = [lift_mask(masks[i], geometry, int(frames[i]), ok[int(frames[i])], rng=rng) for i in range(len(kept))]
    objects, groups = [], []
    for members in sorted(associate(frames, masks, points, geometry), key=lambda m: -len(m)):
        views = sorted({int(frames[i]) for i in members})
        P = np.vstack([points[i] for i in members])
        if len(views) < min(MIN_VIEWS, len(geometry["depth"])) or len(P) < MIN_POINTS:
            continue
        votes = np.bincount(label_ids[members], weights=scores[members], minlength=len(labels))
        label = labels[int(votes.argmax())]
        objects.append(
            dict(
                id=f"seed_{len(objects):04d}",
                **fit_box(P),
                confidence=float(scores[members].mean()),
                category=label,
                label=label,
                representation="box",
                orientation_mode="upright",
                views=views,
            )
        )
        groups.append([int(kept[i]) for i in members])
    return objects, groups


def quaternion_rotation(q):
    """Rotation matrix of a wxyz quaternion."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _contains(box, point, slack=1.1):
    """Whether a point lies in a box enlarged by `slack`."""
    local = (np.asarray(point, float) - box["translation"]) @ quaternion_rotation(box["rotation"])
    return bool(np.all(np.abs(local) <= np.asarray(box["scale"], float) / 2 * slack))


def merge_boxes(detected, lifted, lifted_rows):
    """The boxes of the 3D detector and the lifted masks as one list of proposals.

    The detector gives tight boxes of whole bodies with few false alarms; the masks see more objects. Every detected
    box is kept, the lifted boxes that none of them covers are added, and every proposal remembers the masks that
    belong to it. Returns (objects, rows of the mask archive by proposal id).
    """
    objects = [dict(o, source="detector") for o in detected]
    rows = {o["id"]: [] for o in objects}
    for box, masks in zip(lifted, lifted_rows):
        # Same body: each centre inside the other box, or one centre inside the other box of comparable size.
        # A laptop on a table has its centre inside the table's box but is not the table.
        def same(o):
            a, b = _contains(o, box["translation"]), _contains(box, o["translation"])
            ratio = float(np.prod(box["scale"]) / max(np.prod(o["scale"]), 1e-9))
            return (a and b) or ((a or b) and 0.25 <= ratio <= 4.0)

        owner = next((o for o in objects[: len(detected)] if same(o)), None)
        if owner is None:
            objects.append(dict(box, source="masks"))
            rows[box["id"]] = list(masks)
        else:
            rows[owner["id"]].extend(masks)
            owner["views"] = sorted(set(owner.get("views", [])) | set(box.get("views", [])))
    return objects, rows
