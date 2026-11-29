"""The geometry of the views as arrays: K (N, 3, 3) intrinsics in view pixels, c2w (N, 4, 4) OpenCV camera-to-world
poses, depth (N, H, W) along the camera's z axis, valid (N, H, W), and the depth confidence when the model gives one."""

import numpy as np

from ...program.schema import validate_geometry


def load_geometry(path):
    """The arrays of a geometry archive, checked: rigid cameras and positive depth where valid."""
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("K", "c2w", "depth", "valid")}
        if "confidence" in archive:
            data["confidence"] = archive["confidence"]
    data["valid"] = data["valid"].astype(bool)
    validate_geometry(data)
    return data
