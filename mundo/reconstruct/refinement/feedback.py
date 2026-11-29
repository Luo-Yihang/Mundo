"""Renders of the scene over the context views, the pictures in which the agent compares the scene with the capture.

Every view gets the proxy render, the same render coloured by instance, and the overlay of the instance colours on
the photograph with the object ids written on it. The overlays are what the editing tools and the review attach.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from ...proxy.renderer import ProxyRenderer
from ..views import image_paths
from .overlays import instance_review, overlay_sheet


def render_feedback(scene, manifest, geometry, frame_ids, output):
    """Render `scene` at the cameras of the views `frame_ids`, at the resolution of the views.

    Writes NNNN_proxy.png (the proxy render), NNNN_instances.png and .npz (the render coloured by instance, and the
    instance of every pixel) and NNNN_overlay.jpg into `output`."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = image_paths(manifest)
    for frame in frame_ids:
        with Image.open(paths[frame]) as source:
            rgb = source.convert("RGB")
        with ProxyRenderer(*rgb.size) as renderer:
            result = renderer.render(scene, geometry["c2w"][frame], geometry["K"][frame])
        Image.fromarray(result.rgb).save(output / f"{frame:04d}_proxy.png")
        review_rgb = instance_review(result)
        Image.fromarray(review_rgb).save(output / f"{frame:04d}_instances.png")
        np.savez_compressed(
            output / f"{frame:04d}_instances.npz", instance=result.instance, object_ids=np.asarray(result.object_ids)
        )
        overlay_sheet(rgb, review_rgb, result, frame).save(output / f"{frame:04d}_overlay.jpg", quality=95)
