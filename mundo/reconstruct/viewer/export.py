"""The interactive 3D viewer of a reconstruction: one self-contained web page that opens from disk.

The page (assets/) shows the proxy world in 3D over a coloured point cloud of the context views: the objects as boxes,
and the walls, floor and ceiling as layers to switch on; a click on a context view looks from its camera. This module
writes the page with its data: the triangles of the scene, the images, the calibrated cameras and the points.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ...program.mesh import scene_geometry
from ...proxy.renderer import PLAIN_SURFACES, category_color, presentation_opacity
from ..io import read_json

MAX_POINTS = 180000  # points of the cloud, over all views
MAX_POINT_VIEWS = 24  # views the cloud is taken from
DEPTH_STEP = 0.08  # relative depth step to the next pixel above which a point is left out


def viewer_geometry(scene):
    """The parts of a scene as world-space triangles with their identity, layer and colour."""
    objects = {obj["id"]: obj for obj in scene["objects"]}
    result = []
    for part in scene_geometry(scene):
        obj = objects[part.object_id]
        category = str(obj.get("category", "object")).lower()
        # ground and water patches belong to the ground: they are not boxes to list or select
        layer = (
            category
            if category in {"floor", "wall", "ceiling"}
            else "floor"
            if category in PLAIN_SURFACES
            else "objects"
        )
        result.append(
            {
                "name": f"{part.object_id}/{part.part_id}",
                "object_id": part.object_id,
                "part_id": part.part_id,
                "label": obj.get("label", part.object_id),
                "category": category,
                "semantic_id": obj["id"],
                "semantic_label": obj.get("label", obj["id"]),
                "parent_id": obj.get("parent_id"),
                "layer": layer,
                "visible": True,
                "vertices": part.vertices.tolist(),
                "faces": part.faces.tolist(),
                "color": category_color(category).tolist(),
                "opacity": presentation_opacity(category),
            }
        )
    return result


def camera_projection(K, width, height, near=0.01, far=1000.0):
    """OpenGL projection matrix of an OpenCV intrinsic matrix, with its skew and principal point.

    K has pixel centres at integer coordinates, so the image spans -0.5 .. width - 0.5. The change of camera axes is
    separate: c2w @ diag(1, -1, -1, 1)."""
    K = np.asarray(K, dtype=float)
    return [
        [2 * K[0, 0] / width, -2 * K[0, 1] / width, 1 - 2 * (K[0, 2] + 0.5) / width, 0],
        [0, 2 * K[1, 1] / height, 2 * (K[1, 2] + 0.5) / height - 1, 0],
        [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, -1, 0],
    ]


def viewer_points(paths, geometry):
    """A coloured point cloud of the views for display: pixels on a regular grid, lifted through their depth."""
    indices = np.linspace(0, len(paths) - 1, min(len(paths), MAX_POINT_VIEWS), dtype=int)
    height, width = geometry["depth"].shape[1:]
    stride = max(1, int(np.ceil(np.sqrt(len(indices) * height * width / MAX_POINTS))))
    positions = []
    colors = []
    for f in indices:
        rgb = np.asarray(Image.open(paths[f]).convert("RGB"))
        yy, xx = np.mgrid[stride // 2 : height : stride, stride // 2 : width : stride]
        z = geometry["depth"][f, yy, xx]
        good = np.isfinite(z) & (z > 0) & geometry["valid"][f, yy, xx].astype(bool)
        # a depth step would be stretched into a bright surface floating between foreground and background
        right = geometry["depth"][f, yy, np.minimum(xx + 1, width - 1)]
        down = geometry["depth"][f, np.minimum(yy + 1, height - 1), xx]
        good &= np.isfinite(right) & np.isfinite(down)
        good &= (np.abs(right - z) < DEPTH_STEP * z) & (np.abs(down - z) < DEPTH_STEP * z)
        x, y, z = xx[good], yy[good], z[good]
        rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(geometry["K"][f]).T
        pose = geometry["c2w"][f]
        xyz = (rays * (z / rays[:, 2])[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        positions.extend(np.round(xyz, 5).ravel().tolist())
        colors.extend(np.round(rgb[y, x] / 255.0, 4).ravel().tolist())
    return dict(positions=positions, colors=colors)


def _frames(paths, geometry):
    """The viewer's record of every view: its image and its camera, for OpenCV and for OpenGL."""
    frames = []
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            width, height = im.size
        K, pose = np.asarray(geometry["K"])[i], np.asarray(geometry["c2w"])[i]
        frames.append(
            {
                "frame": i,
                "image": f"images/{i:04d}{path.suffix.lower()}",
                "width": width,
                "height": height,
                "K": K.tolist(),
                "c2w": pose.tolist(),
                "camera_matrix": (pose @ np.diag([1, -1, -1, 1])).tolist(),
                "projection": camera_projection(K, width, height),
            }
        )
    return frames


def export_viewer(scene, manifest, geometry, output):
    """Write the viewer of a scene as the single page `output` and return the record of its frames.

    manifest: path of the input manifest (the context views); geometry: path of the .npz with K, c2w, depth and valid
    of the views. The page holds the scene, the views, their point cloud and the three.js modules, so it opens from
    disk; the depth maps themselves are not written."""
    base = Path(manifest).resolve().parent
    paths = [base / p for p in read_json(manifest)["image_paths"]]
    with np.load(geometry, allow_pickle=False) as data:
        geometry = {k: data[k] for k in ("K", "c2w", "depth", "valid")}
    frames, images = _frames(paths, geometry), []
    for path in paths:
        buffer = io.BytesIO()
        Image.open(path).convert("RGB").save(buffer, "JPEG", quality=88)
        images.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode())
    assets = Path(__file__).with_name("assets")
    bundle = {
        "viewer": {
            "scene_id": scene["scene_id"],
            "units": scene.get("units", "estimated"),
            "up": scene.get("scene_frame", {}).get("up", [0, 0, 1]),
            "frames": [{**frame, "image": image} for frame, image in zip(frames, images)],
            # a scene with ground under the open sky starts without the cutaway that hides ceilings indoors
            "open_air": any(r.get("open_sky") for r in scene.get("world_program", {}).get("rooms", [])),
        },
        "geometry": viewer_geometry(scene),
        "points": viewer_points(paths, geometry),
        "three": (assets / "vendor/three.module.js").read_text(),
        "orbit": (assets / "vendor/OrbitControls.js").read_text(),
    }
    data = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = (assets / "index.html").read_text()
    for link, inline in (
        ('<link rel="stylesheet" href="viewer.css">', f"<style>{(assets / 'viewer.css').read_text()}</style>"),
        (
            '<script type="module" src="viewer.js"></script>',
            f'<script type="application/json" id="bundle">{data}</script>'
            f'<script type="module">{(assets / "viewer.js").read_text()}</script>',
        ),
    ):
        head, tail = page.split(link)
        page = head + inline + tail
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(page)
    return frames
