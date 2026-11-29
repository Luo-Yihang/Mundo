"""Automatic camera trajectories, designed from the proxy world and its context views alone.

With one context view, design() starts on that view and pushes into what it shows (from_view). Otherwise it picks a few stations (position + view direction) in free space and hands them to trajectory.plan_path
as timed keyframes:
  1. candidates: voxel centres of the planner's free-space grid in the largest connected region, at eye-ish
     heights above the ground under them, well clear of everything and never on a photo's pose;
  2. support: how well the photos back a view from a candidate in a direction: a kernel over the photo poses
     (near positions, similar forward directions; "near" scales with the scene depth, the parallax that matters) -
     the video model renders what the photos show, so the flight leans towards the views the photos took (support
     weighs more than interest and openness) without stepping from photo camera to photo camera;
  3. interest: the objects (not walls or floors) inside the view cone at a useful distance, big and near first;
  4. stations: the best supported start with room to go on; then, about a chunk's travel away, the candidate that
     keeps the heading from turning more than ~70 degrees, has a free straight line to it, stays off the earlier
     path, and shows the most supported, interesting and so far unseen view, the view direction panning at most
     ~75 degrees per leg; legs shrink and the turn limit relaxes only when a scene leaves no other way on;
     heights vary within the band so the flight rises and dives;
  5. tempo: legs that end on views with more to see get more time (the camera slows into them), transits are
     faster, with the planner's ease at both ends: the speed rises and falls instead of staying constant.
"""

from __future__ import annotations

import numpy as np

from .. import FPS, frames_for
from ..render.contexts import STRUCTURE
from .plan import _forward, geometry, plan_path

INDOOR_HEIGHTS, OUTDOOR_HEIGHTS = (1.0, 1.9), (1.4, 3.0)  # metres above the ground under the camera
MIN_PHOTO_DIST = 0.2  # candidates this close to a photo's pose are never stations
SUPPORT_POWER = 1.5  # how much more the photos' support counts than interest and openness
YAWS = 24  # view directions scored per candidate
MAX_TURN, MAX_PAN = 70.0, 75.0  # degrees per leg: heading of the travel, direction of the view
CONE = np.cos(np.radians(35.0))  # half-angle of the view cone that counts objects
# (leg length factor, heading limit) tried in order when choosing the next station
LADDER = [
    (1.0, MAX_TURN),
    (0.7, MAX_TURN),
    (0.45, MAX_TURN),
    (1.0, 110.0),
    (0.7, 110.0),
    (0.45, 110.0),
    (0.45, 150.0),
    (0.3, 180.0),
]
PAN_RATE = 25.0  # degrees per second the view may pan between stations at most
SKIP = STRUCTURE | {
    "ceiling",
    "door",
    "window",
    "floor_slab",
    "railing",
    "column",
    "pillar",
    "beam",
}  # not worth looking at


def candidates(geom, clearance, heights, around, margin):
    """Free, eye-height voxel centres of the largest connected region within `margin` of the points `around`
    -> (points, ground height, grid)."""
    lo, hi = geom.lo, geom.hi + (0 if geom.ceiling else 1.0) * np.array([0, 0, 1.0])
    lo, hi = np.maximum(lo, around.min(0) - margin), np.minimum(hi, around.max(0) + margin)
    grid = geom.grid(lo, hi, clearance, lo, hi)
    free = grid.dist >= clearance + 0.1
    from scipy.ndimage import label

    labels = label(free, structure=np.ones((3, 3, 3)))[0]
    idx = np.argwhere(free)
    P = grid.centre(idx)
    ground = geom.ground(P)
    if geom.gtree is None:  # a scene without ground (no photo shows it): eye height is where the photos were taken
        ground = np.full(len(P), np.median(around[:, 2]) - np.mean(heights))
    band = np.isfinite(ground) & (P[:, 2] >= ground + heights[0]) & (P[:, 2] <= ground + heights[1])
    P, idx, ground = P[band], idx[band], ground[band]
    lab = labels[tuple(idx.T)]
    keep = lab == (np.bincount(lab).argmax() if len(lab) else 0)
    return P[keep], ground[keep], grid


def _depth(scene):
    """Median metric depth of the photos (metres); the extent of the photo cloud when there are no depth maps."""
    if scene.depth is not None:
        d = scene.depth[:, ::8, ::8]
        d = d[np.isfinite(d) & (d > 0)]
        if len(d):
            return float(np.median(d))
    pos = scene.c2w[:, :3, 3]
    return max(2 * float(np.median(np.linalg.norm(pos - pos.mean(0), axis=1))), 1.0) if len(scene) else 3.0


def _support(scene, P, dirs, sigma):
    """(candidates, directions) kernel over the photo poses: near positions, similar forward directions; 0..1."""
    if not len(scene):
        return np.ones((len(P), len(dirs)))
    pos, fwd = scene.c2w[:, :3, 3], scene.c2w[:, :3, 2]
    wp = np.exp(-0.5 * (np.linalg.norm(P[:, None] - pos[None], axis=2) / sigma) ** 2)  # (c, photos)
    wd = np.clip(dirs @ fwd.T, 0, None) ** 3  # (dirs, photos)
    s = wp @ wd.T
    return s / (s.max() + 1e-9)


def _objects(proxy):
    """Centres and sizes of the objects worth looking at (not walls, floors, ceilings, sky)."""
    objs = [o for o in proxy["objects"] if o.get("category") not in SKIP]
    centre = np.array([o["translation"] for o in objs], float).reshape(-1, 3)
    size = np.array([np.prod(np.maximum(o["scale"], 0.05)) ** (1 / 3) for o in objs], float)
    return centre, size


def _in_cone(p, dirs, centre, reach):
    """(directions, objects) which objects lie inside the view cone from p, within reach."""
    rel = centre - p
    d = np.linalg.norm(rel, axis=1)
    cosine = dirs @ (rel / np.maximum(d[:, None], 1e-9)).T
    return (cosine > CONE) & (d > 0.8) & (d < reach)


def _interest(P, dirs, centre, size, reach):
    """(candidates, directions) how much there is to see in the view cone within `reach` metres; 0..1.
    An object counts by its angular size, best around half a frame: one that fills the frame counts less."""
    if not len(centre):
        return np.zeros((len(P), len(dirs)))
    v = []
    for p in P:
        a = size / np.maximum(np.linalg.norm(centre - p, axis=1), 1e-6)
        w = np.where(a < 0.6, a, 0.36 / np.maximum(a, 0.36))
        v.append((_in_cone(p, dirs, centre, reach) * w).sum(1))
    v = np.stack(v)
    return v / (v.max() + 1e-9)


def _open(grid, P, dirs, reach):
    """(candidates, directions) free distance ahead of each view: rays through the grid up to `reach`, averaged
    over the centre of the view and its left and right thirds."""
    t = np.arange(0.25, reach + 0.01, 0.25)
    out = np.zeros((len(P), len(dirs)))
    for turn in (-22.0, 0.0, 22.0):
        yaw = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) + turn
        d = _forward(yaw, np.zeros(len(dirs)))
        Q = P[:, None, None] + t[None, None, :, None] * d[None, :, None]  # (c, dirs, t, 3)
        hit = grid.at(Q.reshape(-1, 3)).reshape(len(P), len(dirs), len(t)) < 0.15
        first = np.where(hit.any(2), hit.argmax(2), len(t) - 1)
        out += t[first] / 3
    return out


def _straight_free(grid, a, B, clearance):
    """Which of the straight segments a -> B[j] keep the clearance."""
    B = np.atleast_2d(B)
    if not len(B):
        return np.zeros(0, bool)
    n = 2 + int(np.linalg.norm(B - a, axis=1).max() / 0.1)
    s = np.linspace(0, 1, n)[None, :, None]
    Q = a + s * (B - a)[:, None]
    return (grid.at(Q.reshape(-1, 3)).reshape(len(B), n) >= clearance).all(1)


def from_view(scene, chunks, geom, clearance=0.25):
    """Keyframes for a scene with one context view: the camera starts on that view, pushes in along its axis and
    drifts to the more open side, its eye on a point at the depth of the scene, so the parallax unfolds around it."""
    pose, depth = scene.c2w[0], _depth(scene)
    eye, aside, forward = pose[:3, 3], pose[:3, 0], pose[:3, 2]
    corners = np.array(
        [eye, eye + depth * forward, eye + 0.5 * depth * (forward + aside), eye + 0.5 * depth * (forward - aside)]
    )
    lo, hi = corners.min(0) - 1.0, corners.max(0) + 1.0
    grid = geom.grid(lo, hi, clearance, lo, hi)

    def free(origin, direction):
        """Free distance from origin along direction, up to the depth of the scene. A context view often stands
        against a wall or a piece of furniture: what is too close at the start is left behind, not an obstacle."""
        t = np.arange(0.05, depth, 0.05)
        blocked = grid.at(origin + t[:, None] * direction) < clearance
        blocked[: (~blocked).argmax()] = False
        return float(t[blocked.argmax()] if blocked.any() else depth)

    travel = min(0.35 * depth * np.sqrt(chunks), 0.7 * free(eye, forward))
    middle = eye + 0.5 * travel * forward
    side = 1.0 if free(middle, aside) >= free(middle, -aside) else -1.0
    end = eye + travel * forward + side * min(0.35 * travel, 0.7 * free(middle, side * aside)) * aside
    target = (eye + depth * forward).round(3).tolist()
    seconds = (frames_for(chunks) - 1) / FPS
    return dict(
        keyframes=[
            dict(position=eye.round(3).tolist(), look_at=target, t=0.0),
            dict(position=end.round(3).tolist(), look_at=target, t=round(seconds, 3)),
        ],
        depth_m=round(depth, 2),
        travel_m=round(float(travel), 2),
    )


def design(scene, chunks, *, seed=0, clearance=0.4, heights=None, speed=None):
    """Timed keyframes of an automatic flight, with the diagnostics the choice was made with.
    speed: mean metres per second (default: the supported space is covered in the flight's time)."""
    rng = np.random.default_rng(seed)
    geom = geometry(scene.proxy)
    if len(scene) == 1:
        return from_view(scene, chunks, geom)
    heights = heights or (INDOOR_HEIGHTS if geom.ceiling else OUTDOOR_HEIGHTS)
    depth = _depth(scene)
    sigma = float(
        np.clip(0.3 * depth, 0.8, 4.0)
    )  # a view keeps its support while the camera moves a fraction of the depth
    around = scene.c2w[:, :3, 3] if len(scene) else np.array([geom.lo, geom.hi])
    P, ground, grid = candidates(geom, clearance, heights, around, max(4.0, 3 * sigma + 2 * depth))
    if len(P) < 4:
        raise ValueError("not enough free space at camera height for an automatic path")
    yaws = np.arange(YAWS) * 360.0 / YAWS
    dirs = _forward(yaws, np.zeros(YAWS))
    centre, size = _objects(scene.proxy)
    reach = max(6.0, 2.0 * depth)
    support = _support(scene, P, dirs, sigma)
    interest = _interest(P, dirs, centre, size, reach)
    # views into a near wall are poor: open means free space ahead comparable to what the photos see
    low, high = max(1.0, 0.25 * depth), max(2.5, 0.6 * depth)
    openness = np.clip((_open(grid, P, dirs, max(8.0, high)) - low) / (high - low), 0, 1)
    score = support**SUPPORT_POWER * (0.4 + interest) * (0.15 + 0.85 * openness)
    if len(scene):  # never a station on a photo's pose (in plan: the heights are varied afterwards)
        photos = scene.c2w[:, :3, 3]
        score[np.linalg.norm(P[:, None, :2] - photos[None, :, :2], axis=2).min(1) <= MIN_PHOTO_DIST] = 0
    best_score = score.max(1)
    backed = P[support.max(1) > 0.3]
    spread = 2 * float(np.median(np.linalg.norm(backed - backed.mean(0), axis=1))) if len(backed) > 1 else 3.0
    speed = speed or float(np.clip(max(spread, 3.0) / 8, 0.4, 2.0))  # the flight covers the supported space in its time
    n_frames = frames_for(chunks)
    n_legs = chunks + 1
    leg = speed * n_frames / FPS / n_legs

    def ahead(i, heading, shrink, turn):
        """Candidates a leg on from station i within `turn` degrees of the heading (None: any), straight line free."""
        rel = P - P[i]
        d = np.linalg.norm(rel, axis=1)
        ok = (d > 0.6 * leg * shrink) & (d < 1.3 * leg * shrink) & (best_score > 0)
        if heading is not None:
            ok &= (rel @ heading) / (np.maximum(d, 1e-9) * np.linalg.norm(heading)) > np.cos(np.radians(turn))
        j = np.flatnonzero(ok)
        return j[_straight_free(grid, P[i], P[j], clearance)]

    def room(i, heading):
        """How far on the flight can continue from i: 1 for a full leg within the heading limit, less when relaxed."""
        for level, (shrink, turn) in enumerate(LADDER):
            if len(ahead(i, heading, shrink, turn)):
                return 1.0 - level / len(LADDER)
        return 0.0

    order = [int(i) for i in np.argsort(-best_score)[:300] if best_score[i] > 0]
    first = max(order, key=lambda i: best_score[i] * (0.3 + room(i, None)))
    stations, views = [first], [int(np.argmax(score[first]))]
    seen = _in_cone(P[first], dirs[views[0]][None], centre, reach)[0] if len(centre) else np.zeros(0, bool)
    for k in range(n_legs):
        prev, pyaw = stations[-1], yaws[views[-1]]
        heading = (P[prev] - P[stations[-2]]) if len(stations) > 1 else None
        pan_ok = np.cos(np.radians(yaws - pyaw)) >= np.cos(np.radians(MAX_PAN))
        pick = None
        for shrink, turn in LADDER:
            off_path = np.linalg.norm(P[:, None] - P[stations][None], axis=2).min(1) > 0.5 * leg * shrink
            cands = [i for i in ahead(prev, heading, shrink, turn) if off_path[i]]
            if not cands:
                continue
            gains = []
            for i in cands:
                s = score[i] * pan_ok
                if len(centre):
                    new = (_in_cone(P[i], dirs, centre, reach) & ~seen).sum(1)
                    s = s * (1 + np.minimum(new / max(1.0, seen.sum() + 1), 0.5))
                y = int(np.argmax(s))
                gains.append((s[y] * (1 + 0.05 * rng.random()), int(i), y))
            gains.sort(reverse=True)
            if k < n_legs - 1:  # among the best few, prefer the ones the flight can go on from
                gains = sorted(((g * (0.3 + room(i, P[i] - P[prev])), i, y) for g, i, y in gains[:24]), reverse=True)
            pick = gains[0][1:]
            break
        if pick is None:
            break
        stations.append(pick[0])
        views.append(pick[1])
        if len(centre):
            seen |= _in_cone(P[pick[0]], dirs[pick[1]][None], centre, reach)[0]
    S = P[stations].copy()
    band = heights[1] - heights[0]
    phase = rng.random() * 6.28
    for k in range(len(S)):
        S[k, 2] = ground[stations[k]] + heights[0] + band * (0.45 + 0.4 * np.sin(k * 1.7 + phase))
    keys = []
    for k, (p, y) in enumerate(zip(S, views)):
        up = (p[2] - ground[stations[k]] - heights[0]) / band  # higher = looks down more
        pitch = -(4.0 + 10.0 * up) if geom.ceiling else -(2.0 + 6.0 * up)
        if geom.gtree is None and len(scene):  # no ground to look down on: look up or down as the photos do
            pitch = float(np.degrees(np.arcsin(np.median(scene.c2w[:, 2, 2]))))
        keys.append(dict(position=p.round(3).tolist(), yaw_pitch=[round(float(yaws[y]), 2), round(float(pitch), 2)]))
    # tempo: slower into views with more to see, faster through transits; the planner eases both ends
    legs = np.linalg.norm(np.diff(S, axis=0), axis=1)
    view_interest = np.array([interest[i, y] for i, y in zip(stations, views)])
    dwell = 0.5 + 1.0 * (view_interest[:-1] + view_interest[1:]) / 2
    pans = np.abs((np.diff([k["yaw_pitch"][0] for k in keys]) + 180) % 360 - 180)
    seconds = np.maximum(legs / speed * dwell / dwell.mean(), pans / PAN_RATE)
    t = np.r_[0, np.cumsum(seconds)]
    t = t / t[-1] * (n_frames - 1) / FPS
    for k, key in enumerate(keys):
        key["t"] = round(float(t[k]), 3)
    stations_out = [
        dict(index=int(i), support=round(float(support[i, y]), 3), interest=round(float(interest[i, y]), 3))
        for i, y in zip(stations, views)
    ]
    return dict(
        keyframes=keys,
        stations=stations_out,
        speed_mps=round(speed, 2),
        leg_m=round(float(leg), 2),
        sigma_m=round(sigma, 2),
        depth_m=round(depth, 2),
        candidates=int(len(P)),
    )


def generate(scene, chunks, *, seed=0, hfov=70.0, clearance=0.4, **kw):
    """design() + plan_path() -> (planned path, design)."""
    d = design(scene, chunks, seed=seed, clearance=clearance, **kw)
    return plan_path(scene.proxy, d["keyframes"], frames_for(chunks), hfov=hfov, clearance=min(clearance, 0.3)), d
