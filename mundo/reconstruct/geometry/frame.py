"""The scene frame: Z up, the ground at z = 0, estimated from the pixels the agent marks on the ground.

The plane through the marked pixels gives the up direction and the height of the ground. When no view shows the
ground, up comes from another flat surface the agent marks, or from how the cameras were held, and no floor is built.
The geometry of the views is rewritten in this frame; its scale stays that of the input geometry.
"""

from pathlib import Path

import numpy as np

from ..io import save_arrays, write_json
from .store import load_geometry
from .transforms import backproject, estimate_scene_frame, observed_points, upright_basis


def _marked_points(geometry, pixels):
    """World points of the 7x7 pixel patch around each marked pixel; a patch without valid depth gives none."""
    h, w = geometry["depth"].shape[1:]
    points = []
    for pixel in pixels:
        f = pixel["frame"]
        if not 0 <= f < len(geometry["depth"]):
            raise ValueError("Floor probe frame out of range")
        x, y = np.clip(np.rint(np.asarray(pixel["uv"]) * [w, h]).astype(int), [0, 0], [w - 1, h - 1])
        mask = np.zeros((h, w), bool)
        mask[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = True
        p = backproject(
            geometry["depth"][f], geometry["K"][f], geometry["c2w"][f], mask, valid=geometry["valid"][f], max_points=49
        )
        if len(p):
            points.append(p)
    return points


def _marked_plane(geometry, pixels):
    """The plane through the marked pixels (see estimate_scene_frame), or None: it takes three pixels with depth."""
    points = _marked_points(geometry, pixels)
    if len(points) < 3:
        return None
    return estimate_scene_frame(np.concatenate(points), geometry["c2w"][:, :3, 3])


def frame_without_floor(geometry, plan):
    """Scene frame when no view shows the floor (or its pixels give no plane). Up comes from another flat surface the
    plan marks (a level ceiling seen from below, a table top seen from above, an upright wall), else from how the
    cameras were held: the mean image-up direction. No floor is measured: z = 0 is put at the lowest observed point,
    and floor_observed=False makes the export leave the rooms' floors out."""
    up, source, confidence = None, "camera_orientation", 0.5
    kind = plan.get("level_surface")
    marked = (
        [q for q in plan.get("level_pixels", []) if 0 <= q["frame"] < len(geometry["depth"])]
        if kind in ("ceiling", "top", "wall")
        else []
    )
    fit = _marked_plane(geometry, marked)  # its normal faces the cameras
    if fit:
        if kind == "wall":
            # A wall is upright and a photo is held without roll:
            # up is square to the wall's normal and to the image's right.
            pose = geometry["c2w"][marked[0]["frame"]]
            up = np.cross(np.asarray(fit["up"]), pose[:3, 0])
            up = (
                up / np.linalg.norm(up) * (1 if up @ pose[:3, 1] < 0 else -1) if np.linalg.norm(up) > 0.5 else None
            )  # None: the view runs along the wall
        else:
            up = np.asarray(fit["up"]) * (-1 if kind == "ceiling" else 1)
        if up is not None:
            source, confidence = kind + "_depth_fit", fit["confidence"]
    if up is None:
        up = -geometry["c2w"][:, :3, 1].sum(0)  # OpenCV cameras: image up is -Y
        if np.linalg.norm(up) < 1e-6:
            up = -geometry["c2w"][0, :3, 1]
        up = up / np.linalg.norm(up)
    heights = observed_points(geometry) @ up
    offset = -np.percentile(heights, 1) if len(heights) else -(geometry["c2w"][:, :3, 3] @ up).min()
    return dict(
        up=up.tolist(),
        confidence=float(confidence),
        source=source,
        floor_observed=False,
        floor_plane=dict(normal=up.tolist(), offset=float(offset)),
    )


def canonical_geometry(geometry_path, plan, output):
    """Write the geometry of the views in the scene frame to output/geometry.npz.

    Returns its path and the scene frame as the scene records it: up, the ground plane, how sure the estimate is and
    where it comes from, and floor_observed=False when no view shows the floor."""
    geometry = load_geometry(geometry_path)
    frame = _marked_plane(geometry, plan["floor_pixels"])
    if frame is None:
        frame = frame_without_floor(geometry, plan)
        print(f"[coordinates] no floor in view: up from {frame['source']}, no floor is built", flush=True)
    R = upright_basis(frame["up"]).T
    M = np.eye(4)  # from the frame of the input geometry to the scene frame
    M[:3, :3] = R
    M[:3, 3] = [0, 0, frame["floor_plane"]["offset"]]
    geometry["c2w"] = geometry["c2w"].copy()
    geometry["c2w"][:, :3, 3] = geometry["c2w"][:, :3, 3] @ M[:3, :3].T + M[:3, 3]
    geometry["c2w"][:, :3, :3] = R @ geometry["c2w"][:, :3, :3]
    path = save_arrays(Path(output) / "geometry.npz", geometry)
    scene_frame = dict(
        up=[0.0, 0.0, 1.0],
        floor_plane=dict(normal=[0.0, 0.0, 1.0], offset=0.0),
        confidence=frame.get("confidence", 0),
        source="RGB_identified_floor_depth_fit",
    )
    if frame.get("floor_observed") is False:
        scene_frame.update(source=frame["source"], floor_observed=False)
    write_json(
        Path(output) / "scene_frame.json",
        dict(scene_frame=scene_frame, transform=M.tolist(), estimate=frame, floor_pixels=plan["floor_pixels"]),
    )
    return path, scene_frame
