"""The layout fit: walls, floors and ceilings moved onto points the agent marked on them.

The agent marks pixels on an opaque surface of a room in at least three views. Their predicted depth gives 3D points,
and the corners of the room outlines and the floor and ceiling heights move by a small step so that the surfaces pass
through them. Corners and heights that coincide stay shared between rooms, so the topology and the openings do not
change. Of every surface, the marks in the view with the highest index are held out of the fit to judge the result.
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from ..composition.program import array_of, record_of, world_basis

PIXEL = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2}
LAYOUT_VIEW = record_of(dict(frame={"type": "integer"}, pixels=array_of(PIXEL)))
LAYOUT_OBSERVATIONS = array_of(
    record_of(
        dict(
            room_id={"type": "string"},
            surface={"type": "string", "enum": ["wall", "floor", "ceiling"]},
            edge={"type": "integer"},
            views=array_of(LAYOUT_VIEW),
        )
    )
)


def shared_variables(rooms):
    """The unknowns of the fit: one per coordinate of every outline corner and one per floor and ceiling height,
    shared by the rooms in which they coincide. Returns their values, and per room the indices of its corners
    ([x, y] per corner) and of its heights."""
    index, values = {}, []

    def variable(key, value):
        if key not in index:
            index[key] = len(values)
            values.append(value)
        return index[key]

    corners, heights = {}, {}
    for rid, room in rooms.items():
        corners[rid] = [[variable(("xy", *np.round(xy, 6), axis), xy[axis]) for axis in (0, 1)] for xy in room["outer"]]
        heights[rid] = {
            name: variable((name, round(room[name], 6)), room[name]) for name in ("floor_height", "ceiling_height")
        }
    return np.array(values), corners, heights


def marked_point(geometry, frame, uv):
    """The world point of a marked pixel, or None where the depth around it is missing or not that of one surface."""
    h, w = geometry["depth"].shape[1:]
    x, y = np.clip(np.rint(np.array(uv) * [w, h]).astype(int), [0, 0], [w - 1, h - 1])
    d = geometry["depth"][frame, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
    good = geometry["valid"][frame, max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] & np.isfinite(d) & (d > 0)
    ds = d[good]
    if len(ds) < 5 or np.ptp(ds) > np.median(ds) * 0.05:
        return None
    ray = np.linalg.solve(geometry["K"][frame], [x, y, 1])
    return geometry["c2w"][frame, :3, :3] @ (ray * np.median(ds)) + geometry["c2w"][frame, :3, 3]


def surface_observations(annotation, rooms, geometry, basis):
    """The marks of one annotated surface as points in the scene frame: (room, surface, edge, point, held out)."""
    rid, kind, edge = annotation["room_id"], annotation["surface"], annotation["edge"]
    if rid not in rooms or (kind == "wall" and not 0 <= edge < len(rooms[rid]["outer"])):
        raise ValueError("Unknown architectural surface")
    frames = [v["frame"] for v in annotation["views"]]
    if len(set(frames)) < 3 or len(frames) != len(set(frames)):
        raise ValueError("Plane fit needs at least three distinct original views")
    records = []
    for view in annotation["views"]:
        frame = view["frame"]
        if not 0 <= frame < len(geometry["depth"]):
            raise ValueError("Invalid view")
        for uv in view["pixels"]:
            point = marked_point(geometry, frame, uv)
            if point is not None:
                records.append((rid, kind, edge, point @ basis, frame == max(frames)))
    if sum(not r[-1] for r in records) < 3 or sum(r[-1] for r in records) < 2:
        raise ValueError("Insufficient reliable train/heldout depth samples")
    return records


def optimize_layout(state, geometry, compile_state, annotations):
    """Fit the annotated surfaces. Returns the state to continue with (the fitted state when the fit is accepted, the
    given one otherwise) and the report of the fit. The fit is accepted when it lowers the error on the fitted points,
    does not raise the error on the held-out ones, and the fitted rooms still compile."""
    rooms = {r["id"]: r for r in state["program"]["rooms"]}
    basis = world_basis(compile_state(state)["scene_frame"])
    base, corners, heights = shared_variables(rooms)
    observations = []
    for annotation in annotations:
        observations += surface_observations(annotation, rooms, geometry, basis)
    if not observations:
        raise ValueError("Supply observed architecture pixels; no inferred/glass surfaces")
    active = set()  # the variables of the annotated surfaces; the others stay
    for rid, kind, edge, _, _ in observations:
        if kind == "wall":
            active.update(corners[rid][edge] + corners[rid][(edge + 1) % len(corners[rid])])
        else:
            active.add(heights[rid][kind + "_height"])
    active = sorted(active)
    span = max(np.ptp(base), 0.1)
    limit = min(span * 0.03, 0.25)  # the largest step of a variable

    def unpack(x):
        v = base.copy()
        v[active] += x
        return v

    def residual(x, heldout):
        """Distances of the fitted, or of the held-out, points from their surfaces."""
        v = unpack(x)
        out = []
        for rid, kind, edge, p, hold in observations:
            if hold != heldout:
                continue
            if kind == "wall":
                a = v[corners[rid][edge]]
                b = v[corners[rid][(edge + 1) % len(corners[rid])]]
                delta, q = b - a, p[:2] - a
                out.append(float(delta[0] * q[1] - delta[1] * q[0]) / max(np.linalg.norm(delta), 1e-8))
            else:
                out.append(p[2] - v[heights[rid][kind + "_height"]])
        return np.asarray(out)

    def errors(x):
        """Root mean square distance on the fitted and on the held-out points."""
        return {k: float(np.sqrt(np.mean(residual(x, hold) ** 2))) for k, hold in (("train", False), ("heldout", True))}

    zero = np.zeros(len(active))
    fit = least_squares(
        lambda x: np.r_[residual(x, False), 0.02 * x],
        zero,
        bounds=(-limit, limit),
        loss="soft_l1",
        f_scale=max(0.005, span * 0.001),
        max_nfev=60,
    )
    before, after = errors(zero), errors(fit.x)
    accepted = bool(after["train"] < before["train"] - 1e-8 and after["heldout"] <= before["heldout"] + span * 0.001)
    proposed = deepcopy(state)
    v = unpack(fit.x)
    for room in proposed["program"]["rooms"]:
        room["outer"] = [v[indices].tolist() for indices in corners[room["id"]]]
        for name, index in heights[room["id"]].items():
            room[name] = float(v[index])
    error = None
    try:
        compile_state(proposed)
    except ValueError as exc:
        accepted = False
        error = str(exc)
    report = dict(
        accepted=accepted,
        before=before,
        after=after,
        valid_observations=len(observations),
        evaluations=fit.nfev,
        maximum_step=limit,
        compile_error=error,
        note="Predicted-depth fit with heldout views; inspect RGB renders. Fixed topology, no furniture overlap penalty.",
    )
    return proposed if accepted else deepcopy(state), report
