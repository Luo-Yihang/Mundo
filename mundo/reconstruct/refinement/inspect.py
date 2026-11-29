"""Close-up of one object for the inspect_object tool: the overlay cropped around the object, its outline marked."""

import numpy as np
from PIL import Image, ImageDraw

from ..geometry.transforms import box_corners, project_points
from ..views import image_paths
from .overlays import OVERLAY_OPACITY, mask_boundary


def crop_bounds(obj, evidence, geometry, frame, width, height):
    """Pixel rectangle around the projected box and the evidence boxes of the object in this view, with a margin."""
    uv, z = project_points(box_corners(obj), geometry["K"][frame], geometry["c2w"][frame])
    points = uv[(z > 0.01) & np.isfinite(uv).all(axis=1)]
    for view in evidence:
        if view["frame"] == frame:
            b = np.asarray(view["bbox"]) * [width, height, width, height]
            points = np.vstack([points, b.reshape(2, 2)])
    if not len(points):
        return (0, 0, width, height)
    lo = np.clip(points.min(0), [0, 0], [width - 1, height - 1])
    hi = np.clip(points.max(0), [0, 0], [width - 1, height - 1])
    margin = np.maximum((hi - lo) * 0.35, 24)
    lo = np.maximum(0, np.floor(lo - margin)).astype(int)
    hi = np.minimum([width, height], np.ceil(hi + margin)).astype(int)
    return (*lo, *hi)


def inspect_object(editor, object_id, frames):
    """Enlarged overlay crops of one object in `frames`, which the editor has rendered for its current revision:
    the visible outline of the object in yellow, its neighbours kept. Returns the tool result and the crop paths."""
    program = next((o for o in editor.state["program"]["objects"] if o["id"] == object_id), None)
    if program is None:
        raise ValueError("inspect_object needs a current program object ID")
    obj = next(o for o in editor.scene["objects"] if o["id"] == object_id)
    paths = image_paths(editor.manifest)
    renders = editor.folder / "renders"
    images, bounds = [], []
    for frame in frames:
        rgb = Image.open(paths[frame]).convert("RGB")
        pixels = np.asarray(Image.open(renders / f"{frame:04d}_instances.png").convert("RGB")).copy()
        with np.load(renders / f"{frame:04d}_instances.npz") as identities:
            ids = identities["object_ids"].tolist()
            mask = (
                identities["instance"] == (ids.index(object_id) + 1)
                if object_id in ids
                else np.zeros((rgb.height, rgb.width), dtype=bool)
            )
        pixels[mask_boundary(mask)] = [255, 245, 70]
        box = crop_bounds(obj, program["evidence_views"], editor.geometry, frame, *rgb.size)
        panel = Image.blend(rgb, Image.fromarray(pixels), OVERLAY_OPACITY).crop(box)
        scale = min(3.0, 960 / max(panel.size))
        size = tuple(max(1, round(v * scale)) for v in panel.size)
        sheet = Image.new("RGB", (size[0], size[1] + 30), "#202630")
        sheet.paste(panel.resize(size), (0, 30))
        ImageDraw.Draw(sheet).text((6, 8), f"{object_id} frame {frame}: overlay; target outline yellow", fill="white")
        path = renders / f"{frame:04d}_{object_id}_detail.jpg"
        sheet.save(path, quality=95)
        images.append(path)
        bounds.append(dict(frame=frame, pixels=list(map(int, box))))
    return dict(
        revision=editor.revision,
        object_id=object_id,
        crops=bounds,
        note="Calibrated overlay crop with neighboring instances retained. Use inspect_rgb if physical edges are obscured. Crop bounds are not physical observations.",
    ), images
