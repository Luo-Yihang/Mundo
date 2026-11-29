"""The point fit: object boxes refitted to the 3D points of their own instance masks.

The points of an object are the pixels of its masks in the views that support it, lifted through the predicted depth.
They are dense and need no annotation and no straight edge, so chairs, plants and vessels can be fitted. A fit is kept
per object only when the box clearly misses its own points; the agent then judges the views before and after.
"""

from copy import deepcopy

import numpy as np

from ..proposals.lifting import fit_box, quaternion_rotation
from .alignment import inside_share, object_points, score_objects

MIN_POINTS = 80  # points an object needs to be fitted
# A box is refitted only when it fails on its own object: it holds less than this share of the object's points, or
# covers less than this share of the object's masks.
MAX_INSIDE_BEFORE = 0.6
MIN_COVERAGE_BEFORE = 0.7
MIN_GAIN = 0.2  # what the fit has to add to one of the two shares
VOLUME_RANGE = (0.4, 2.5)  # ratio of the fitted to the current volume outside which the points are not trusted


def grown_box(box, points):
    """The box in its orientation, enlarged just enough to hold the points (all but 1% at either end of an axis)."""
    R = quaternion_rotation(box["rotation"])
    local = (points - np.asarray(box["translation"], float)) @ R
    half = np.asarray(box["scale"], float) / 2
    lo = np.minimum(-half, np.percentile(local, 1.0, axis=0))
    hi = np.maximum(half, np.percentile(local, 99.0, axis=0))
    return dict(
        translation=(np.asarray(box["translation"], float) + ((lo + hi) / 2) @ R.T).tolist(),
        rotation=list(box["rotation"]),
        scale=(hi - lo).tolist(),
    )


def fit_verdict(before, after, inside, volume):
    """The verdict on the fit of an object: "kept", or the reason it is not kept. `before` and `after` are the scores
    of the current and of the fitted box against the masks, `inside` the shares of the points the two boxes hold,
    `volume` the ratio of their volumes.

    Visible points do not bound the unseen side of a body, and depth bleeds at the border of a mask: a box that
    already holds most of its points is as likely made worse as better by a fit. So a fit is kept only when the
    current box fails on its own object and the fit agrees clearly better, and not when the volume changes so much
    that the points more likely include something else than that the box is wrong."""
    covered = after["coverage"] is not None and (
        before["coverage"] is None or after["coverage"] >= before["coverage"] - 0.03
    )
    coverage = (
        before["coverage"] if before["coverage"] is not None else 0.0,
        after["coverage"] if after["coverage"] is not None else 0.0,
    )
    if not covered:
        return "mask coverage would drop"
    if inside[0] >= MAX_INSIDE_BEFORE and coverage[0] >= MIN_COVERAGE_BEFORE:
        return "box already covers its masks and holds most of its points; visible points cannot bound the unseen side"
    if inside[1] < inside[0] + MIN_GAIN and coverage[1] < coverage[0] + MIN_GAIN:
        return "the fit does not agree clearly better with the masks or the points"
    if inside[1] < inside[0] - 0.02:
        return "the fit would hold fewer of the points"
    if not VOLUME_RANGE[0] <= volume <= VOLUME_RANGE[1]:
        return f"volume would change x{volume:.2f}: the points probably include a neighbour or background"
    return "kept"


def fit_objects(state, scene, mask_rows, masks, geometry, object_ids, mode):
    """Fit the boxes of `object_ids`: mode "tight" replaces a box by the upright box of its points, "contain" grows it
    until it holds them. Returns the state with the fits that are kept, and the report with the verdict per object;
    an object without enough points is reported, not fitted."""
    if not object_ids or len(set(object_ids)) != len(object_ids):
        raise ValueError("Name each object to fit once")
    programs = {o["id"]: o for o in state["program"]["objects"]}
    actual = {o["id"]: o for o in scene["objects"]}
    missing = [oid for oid in object_ids if oid not in programs]
    if missing:
        raise ValueError("Unknown objects: " + str(missing))
    candidate = deepcopy(state)
    targets = {o["id"]: o for o in candidate["program"]["objects"]}
    report, frames = [], []
    for oid in object_ids:
        rows = [r for s in programs[oid]["source_ids"] for r in mask_rows.get(s, [])]
        points = object_points(rows, masks, geometry)
        if len(points) < MIN_POINTS:
            report.append(
                dict(object_id=oid, accepted=False, reason="no instance masks with reliable depth for this object")
            )
            continue
        current = {k: actual[oid][k] for k in ("translation", "rotation", "scale")}
        proposal = fit_box(points) if mode == "tight" else grown_box(current, points)
        before = score_objects([dict(current, id=oid)], {oid: rows}, masks, geometry)[oid]
        after = score_objects([dict(proposal, id=oid)], {oid: rows}, masks, geometry)[oid]
        inside = (inside_share(current, points), inside_share(proposal, points))
        volume = float(np.prod(proposal["scale"]) / max(float(np.prod(current["scale"])), 1e-9))
        verdict = fit_verdict(before, after, inside, volume)
        accepted = verdict == "kept"
        if accepted:
            targets[oid]["box"] = proposal
            if mode == "tight":
                targets[oid]["orientation_mode"] = "upright"
        frames = list(dict.fromkeys(frames + after["frames"][:2]))
        report.append(
            dict(
                object_id=oid,
                accepted=accepted,
                points=int(len(points)),
                views=after["views"],
                points_inside_box=[round(inside[0], 3), round(inside[1], 3)],
                mask_coverage=[before["coverage"], after["coverage"]],
                silhouette_on_object=[before["tightness"], after["tightness"]],
                volume_ratio=round(volume, 2),
                verdict=verdict,
                box_before=current,
                box_after=proposal if accepted else None,
            )
        )
    return candidate, dict(
        mode=mode,
        objects=report,
        accepted=any(r["accepted"] for r in report),
        frames=frames[:8],
        note="Dense 3D fit on predicted depth; depth can be wrong on glass, mirrors and thin parts. Judge the before/after views.",
    )
