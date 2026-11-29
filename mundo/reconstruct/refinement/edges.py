"""Box edges matched to image edges: the observations of the edge fit, and the corner numbers the agent matches with.

The agent pairs an edge of an object's box (two of its eight corners) with the line segment of a view in which that
edge of the body is visible. Only these visible segments are compared with the box: neither hidden edges nor the
outline of the whole box are fitted to anything.
"""

import numpy as np

from ..composition.program import array_of, record_of
from ..geometry.transforms import EDGES, SIGNS, box_corners, project_points

PIXEL = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2}
EDGE_SCHEMA = array_of(
    record_of(
        {
            "object_id": {"type": "string"},
            "reason": {"type": "string"},
            "views": array_of(
                record_of(
                    {
                        "frame": {"type": "integer"},
                        "segments": array_of(
                            record_of(
                                {
                                    "corners": {
                                        "type": "array",
                                        "items": {"type": "integer", "minimum": 0, "maximum": 7},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                    "points": {"type": "array", "items": PIXEL, "minItems": 2, "maxItems": 2},
                                }
                            )
                        ),
                    }
                )
            ),
        }
    )
)
UNPROJECTED = 1000.0  # error in pixels given to a box edge that does not project into its view


def edge_observations(program, geometry, annotations):
    """The annotated segments as observations of the fit, and a summary per object.

    An edge counts only when it is annotated in at least two views. Its observation in the last of these views is
    held out of the fit, to judge the result."""
    ids = {o["id"] for o in program["objects"]}
    box_edges = {tuple(edge) for edge in EDGES.tolist()}
    h, w = geometry["depth"].shape[1:]
    observations, summary, seen = [], [], set()
    for item in annotations:
        oid = item["object_id"]
        if oid not in ids or oid in seen:
            raise ValueError("Edge annotation has unknown or duplicate object identity")
        seen.add(oid)
        frames = [v["frame"] for v in item["views"]]
        if len(set(frames)) != len(frames) or any(f < 0 or f >= len(geometry["depth"]) for f in frames):
            raise ValueError("Edge annotation has duplicate or invalid frames")
        entries, frames_of = [], {}
        for view in item["views"]:
            for segment in view["segments"]:
                edge = tuple(sorted(segment["corners"]))
                xy = np.asarray(segment["points"], float) * [w, h]
                if edge not in box_edges or np.linalg.norm(xy[1] - xy[0]) < 2:
                    raise ValueError(
                        "Edge annotation must identify an actual box edge and a nondegenerate visible line"
                    )
                entries.append(
                    dict(
                        object_id=oid,
                        frame=view["frame"],
                        corners=list(edge),
                        xy=xy,
                        K=geometry["K"][view["frame"]],
                        c2w=geometry["c2w"][view["frame"]],
                    )
                )
                frames_of.setdefault(edge, set()).add(view["frame"])
        supported = {edge for edge, views in frames_of.items() if len(views) >= 2}
        for entry in entries:
            edge = tuple(entry["corners"])
            if edge in supported:
                entry["heldout"] = entry["frame"] == max(frames_of[edge])
                observations.append(entry)
        summary.append(
            dict(
                object_id=oid,
                frames=sorted({e["frame"] for e in entries}),
                supported_edges=[list(e) for e in sorted(supported)],
                status="usable" if supported else "abstained_insufficient_multiview_edges",
            )
        )
    return observations, summary


def edge_offsets(box, entry):
    """How far the two annotated points lie from the projected box edge, in pixels: across the edge, and along it
    beyond its ends (a segment may show only part of an edge, but not more than the edge). None when the edge does
    not project into the view."""
    pixels, z = project_points(box_corners(box)[entry["corners"]], entry["K"], entry["c2w"])
    direction = pixels[1] - pixels[0]
    length = np.linalg.norm(direction)
    if np.any(z <= 1e-6) or length < 1e-6 or not np.isfinite(pixels).all():
        return None
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]])
    offset = entry["xy"] - pixels[0]
    along = offset @ tangent
    return offset @ normal, np.maximum(-along, 0) + np.maximum(along - length, 0)


def edge_error(scene, entries, heldout):
    """The error of the boxes of `scene` on the held-out, or on the fitted, observations."""
    boxes = {o["id"]: o for o in scene["objects"]}
    values = []
    for entry in entries:
        if entry["heldout"] != heldout:
            continue
        offsets = edge_offsets(boxes[entry["object_id"]], entry)
        values.extend([UNPROJECTED] * 2 if offsets is None else np.hypot(*offsets).tolist())
    errors = np.asarray(values)
    return dict(
        rms_pixels=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        loss=float(np.mean(np.sqrt(1 + (errors / 3.0) ** 2) - 1)) if len(errors) else None,
        count=len(errors),
    )


def corner_guides(scene, geometry, frames):
    """Where the numbered corners of every box project in the views `frames`: what the agent reads to say which box
    edge an image edge belongs to. These are predictions of the current scene, not observations."""
    result = []
    h, w = geometry["depth"].shape[1:]
    for obj in scene["objects"]:
        if obj.get("geometry_role") == "layout_surface":
            continue
        views = []
        for frame in frames:
            xy, z = project_points(box_corners(obj), geometry["K"][frame], geometry["c2w"][frame])
            if np.any(z <= 1e-6) or not np.any((xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)):
                continue
            views.append(dict(frame=frame, corners_xy_normalized=(xy / [w, h]).round(4).tolist()))
        if views:
            result.append(dict(object_id=obj["id"], label=obj.get("label"), views=views))
    return dict(local_corner_signs=SIGNS.tolist(), valid_corner_pairs=EDGES.tolist(), objects=result)
