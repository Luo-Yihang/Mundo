"""Views and points of the evidence shown to the agent: the order of the views, a few views spread over the capture,
the observed points of the whole scene, and their drawing from above and from the sides.

The method does not rely on the order of the input images. Views are ordered by the content of their image files, so
the same images give the same evidence however the files are named or listed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..geometry.transforms import backproject
from ..io import fingerprint, sha256

POINTS_PER_VIEW = 2000  # depth pixels of each view that enter the points of the scene
DRAWN_POINTS = 5000  # about how many points one panel of the drawing shows


def view_keys(paths, geometry):
    """The key that orders each view: the hash of its image file, then the hash of its camera pose."""
    return [(sha256(path), fingerprint(geometry["c2w"][i])) for i, path in enumerate(paths)]


def spread_views(keys, geometry, maximum):
    """At most `maximum` views that cover the camera positions and viewing directions of the capture: the first view
    in key order, then each time the view farthest from those already chosen."""
    ordered = sorted(range(len(keys)), key=lambda i: keys[i])
    if len(ordered) <= maximum:
        return ordered
    poses = np.asarray(geometry["c2w"], float)[ordered]
    centers, directions = poses[:, :3, 3], poses[:, :3, 2]
    diameter = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-8)
    features = np.concatenate((centers / diameter, directions * 0.5), axis=1)
    selected, distances = [0], np.full(len(ordered), np.inf)
    for _ in range(1, maximum):
        distances = np.minimum(distances, np.linalg.norm(features - features[selected[-1]], axis=1))
        distances[selected] = -1
        selected.append(int(np.argmax(distances)))
    return [ordered[i] for i in selected]


def scene_points(geometry, keys):
    """Observed points of the whole scene: a sample of the depth pixels of every view, in key order of the views."""
    return np.concatenate(
        [
            backproject(
                geometry["depth"][i],
                geometry["K"][i],
                geometry["c2w"][i],
                valid=geometry["valid"][i],
                max_points=POINTS_PER_VIEW,
            )
            for i in sorted(range(len(keys)), key=lambda i: keys[i])
        ]
    )


def summarize_points(points, basis):
    """Extent of a set of points: bounds and 2 / 50 / 98 % quantiles, in world axes and in the upright frame of
    `basis` (columns u, v, up)."""
    points = np.asarray(points).reshape(-1, 3)
    return {
        "sample_count": len(points),
        "bounds_world_xyz": [points.min(0).tolist(), points.max(0).tolist()],
        "quantiles_02_50_98_world_xyz": np.quantile(points, [0.02, 0.5, 0.98], axis=0).tolist(),
        "quantiles_02_50_98_gravity_uvh": np.quantile(points @ basis, [0.02, 0.5, 0.98], axis=0).tolist(),
    }


def draw_points(points, cameras, basis, target):
    """Draw the points of the scene and the camera positions in three panels of equal scale with labelled axes: from
    above (u, v) and from two sides (u, h and v, h). Returns the path of the picture."""
    image = Image.new("RGB", (1200, 495), "white")
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), "Whole scene: top-down u/v and gravity elevations", fill="black")
    draw.text(
        (12, 28),
        "Observed surfaces; hidden extent unknown. Cyan crosses=cameras. Units retain input scale.",
        fill="black",
    )
    uvh = np.asarray(points) @ basis
    camera = np.asarray(cameras).reshape(-1, 3) @ basis
    total = np.concatenate([uvh, camera])
    low, high = total.min(0), total.max(0)
    center = (low + high) / 2
    extent = max(float(np.max(high - low)) * 1.1, 1e-4)
    for panel, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        x0, y0, size = panel * 400 + 65, 80, 300
        origin = center[[a, b]] - extent / 2
        for tick in range(5):
            fraction = tick / 4
            x, y = x0 + size * fraction, y0 + size * (1 - fraction)
            draw.line((x, y0, x, y0 + size), fill="#dddddd")
            draw.line((x0, y, x0 + size, y), fill="#dddddd")
            draw.text((x - 20, y0 + size + 8), f"{origin[0] + extent * fraction:.3g}", fill="black")
            draw.text((x0 - 60, y - 5), f"{origin[1] + extent * fraction:.3g}", fill="black")
        stride = max(1, int(np.ceil(len(uvh) / DRAWN_POINTS)))
        for x, y in (uvh[::stride, [a, b]] - origin) * size / extent:
            draw.point((x0 + x, y0 + size - y), fill="#777777")
        for x, y in (camera[:, [a, b]] - origin) * size / extent:
            x, y = x0 + x, y0 + size - y
            draw.line((x - 3, y, x + 3, y), fill="#00aacc", width=2)
            draw.line((x, y - 3, x, y + 3), fill="#00aacc", width=2)
        draw.rectangle((x0, y0, x0 + size, y0 + size), outline="black")
        draw.text((x0, y0 - 22), "uvh"[b] + " vertical", fill="black")
        draw.text((x0 + 100, y0 + size + 30), "uvh"[a] + " horizontal", fill="black")
    draw.text((12, 452), f"all scene surfaces: {len(uvh)} surface samples", fill="#777777")
    image.save(target)
    return Path(target)
