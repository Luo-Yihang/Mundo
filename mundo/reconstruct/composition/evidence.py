"""The evidence the agent composes the scene from, and the depth check of a composed scene.

The evidence is contact sheets of all views, a drawing of the observed points from above and from the sides, the
scene frame, the extent of the observed points, and anchors: world positions of a grid of pixels in a few views, which
tie positions in the images to coordinates. The depth check compares the depth maps with the depth of the scene along
a fixed sample of rays of every view.
"""

import numpy as np

from ..geometry.transforms import upright_basis
from ..io import read_json
from ..views import contact_sheets, image_paths
from .evidence_views import draw_points, scene_points, spread_views, summarize_points, view_keys
from .rays import ray_depth

ANCHOR_VIEWS = 12  # views that carry anchors
ANCHOR_GRID = (4, 6)  # rows and columns of anchor pixels in a view
MIN_CONFIDENCE = 0.1  # depth below this confidence is not used, where the geometry has a confidence
DEPTH_TOLERANCE = 0.025  # relative depth difference that counts as one unit of error
MAX_ERROR = 3.0  # error of a ray in tolerance units is clipped here; a ray that misses the scene costs this much


def _usable_depth(geometry, frame):
    """Pixels of a view whose depth can be trusted."""
    depth = geometry["depth"][frame]
    good = geometry["valid"][frame] & np.isfinite(depth) & (depth > 0)
    if "confidence" in geometry:
        good &= geometry["confidence"][frame] > MIN_CONFIDENCE
    return good


def _pixel_rays(geometry, frame, xs, ys):
    """Rays through pixels of a view, in camera coordinates with z = 1."""
    rays = np.column_stack([xs, ys, np.ones(len(xs))]) @ np.linalg.inv(geometry["K"][frame]).T
    return rays / rays[:, 2, None]


def anchors(geometry, frames):
    """World positions of a grid of pixels in each of the given views, where their depth is usable. Every sample is
    [x / width, y / height, world x, world y, world z]."""
    h, w = geometry["depth"].shape[1:]
    rows, columns = ANCHOR_GRID
    grid_y, grid_x = np.meshgrid(
        np.linspace(0.12 * h, 0.88 * h, rows).astype(int),
        np.linspace(0.08 * w, 0.92 * w, columns).astype(int),
        indexing="ij",
    )
    result = []
    for frame in frames:
        ys, xs = grid_y.ravel(), grid_x.ravel()
        good = _usable_depth(geometry, frame)[ys, xs]
        ys, xs = ys[good], xs[good]
        z = geometry["depth"][frame, ys, xs]
        pose = geometry["c2w"][frame]
        xyz = (_pixel_rays(geometry, frame, xs, ys) * z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        result.append(
            {
                "frame": frame,
                "samples_xy_normalized_world_xyz": np.column_stack([xs / w, ys / h, xyz]).round(5).tolist(),
            }
        )
    return result


def build_evidence(manifest, geometry, output, *, scene_frame):
    """The evidence of a capture: (measurements, pictures). The pictures are the contact sheets of all views followed
    by the drawing of the observed points; they are written to `output`."""
    paths = image_paths(manifest)
    keys = view_keys(paths, geometry)
    basis = upright_basis(scene_frame["up"])
    points = scene_points(geometry, keys)
    output.mkdir(parents=True, exist_ok=True)
    by_image = sorted(range(len(paths)), key=lambda i: keys[i][0])
    sheets = contact_sheets(manifest, output / "direct_rgb", frame_ids=by_image, tile_width=480)
    drawing = draw_points(points, geometry["c2w"][:, :3, 3], basis, output / "world_points.png")
    measurements = dict(
        scene_id=read_json(manifest).get("scene_id"),
        scene_frame=scene_frame,
        world_basis=basis.tolist(),
        full_scene_observed_surfaces=summarize_points(points, basis),
        direct_rgbd_anchors=anchors(geometry, spread_views(keys, geometry, ANCHOR_VIEWS)),
    )
    return measurements, [*sheets, drawing]


def depth_check(scene, geometry, *, per_frame=192):
    """Depth of the scene against the depth maps, on up to `per_frame` evenly chosen usable pixels of every view.

    robust_depth_loss is the mean relative depth error in tolerance units, clipped, a ray that misses the scene
    counting as the clip value; free_space_fraction is the share of rays the scene blocks in front of the observed
    surface; coverage is the share of rays that meet the scene. A diagnostic of the geometry only."""
    losses, free, coverage = [], [], []
    for frame, depth in enumerate(geometry["depth"]):
        ys, xs = np.nonzero(_usable_depth(geometry, frame))
        if not len(xs):
            continue
        chosen = np.linspace(0, len(xs) - 1, min(per_frame, len(xs)), dtype=int)
        ys, xs = ys[chosen], xs[chosen]
        pose = geometry["c2w"][frame]
        directions = _pixel_rays(geometry, frame, xs, ys) @ pose[:3, :3].T
        observed = depth[ys, xs]
        predicted = np.full(len(xs), np.inf)
        for obj in scene["objects"]:
            predicted = np.minimum(predicted, ray_depth(pose[:3, 3], directions, obj))
        hit = np.isfinite(predicted)
        tolerance = np.maximum(observed * DEPTH_TOLERANCE, 1e-8)
        error = np.full(len(xs), MAX_ERROR)
        error[hit] = np.minimum(np.abs(predicted[hit] - observed[hit]) / tolerance[hit], MAX_ERROR)
        intrusion = hit & (predicted < observed - tolerance)
        losses.append(float(error.mean()))
        free.append(float(intrusion.mean()))
        coverage.append(float(hit.mean()))
    return dict(
        robust_depth_loss=float(np.mean(losses)) if losses else None,
        free_space_fraction=float(np.mean(free)) if free else None,
        coverage=float(np.mean(coverage)) if coverage else None,
        frames=len(losses),
        per_frame_max_samples=per_frame,
        scope="all_valid_depth_rays",
    )
