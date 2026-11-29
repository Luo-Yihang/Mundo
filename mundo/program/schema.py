"""Validate physical conventions at stage boundaries, before rendering/physics."""

from __future__ import annotations

import re
import numpy as np


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
        raise ValueError(f"Invalid artifact identifier: {value!r}")
    return value


def _vector(value, size, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return a


def validate_coarse_boxes(box: dict) -> None:
    """Validate a small compound proxy inside one logical detection envelope.

    Child coordinates use actual scene units in the root object's rigid frame.
    They are not normalized to root scale: finish fitting the root envelope
    before decomposition, and remove/recompute this field after a bbox edit.
    """
    if "coarse_boxes" not in box:
        return
    if box.get("representation", "box") != "box":
        raise ValueError("coarse_boxes requires representation=box")
    if box.get("geometry_role") == "observed_layout":
        raise ValueError("observed_layout cannot use coarse_boxes")
    if "parts" in box or "mesh" in box or box.get("joints"):
        raise ValueError("coarse_boxes cannot contain fine parts, mesh or joints")
    children = box["coarse_boxes"]
    if not isinstance(children, list) or not 2 <= len(children) <= 8:
        raise ValueError("coarse_boxes must contain 2 to 8 boxes")
    envelope = _vector(box["scale"], 3, "envelope full side lengths")
    if (envelope <= 0).any():
        raise ValueError("envelope side lengths must be positive")
    required = {"id", "translation", "rotation", "scale"}
    ids = set()
    # Roundoff tolerance only; no clipping or silent envelope expansion.
    tolerance = 1e-8 * max(1.0, float(envelope.max()))
    for child in children:
        if not isinstance(child, dict) or not required <= child.keys() or child.keys() - (required | {"label"}):
            raise ValueError("coarse box fields are id, translation, rotation, scale and optional label")
        cid = safe_id(child["id"])
        if cid in ids:
            raise ValueError("coarse box identifiers must be unique within an object")
        ids.add(cid)
        if "label" in child and (not isinstance(child["label"], str) or not 1 <= len(child["label"]) <= 256):
            raise ValueError("coarse box label must be nonempty text of at most 256 characters")
        center = _vector(child["translation"], 3, "coarse box local translation")
        size = _vector(child["scale"], 3, "coarse box full side lengths")
        q = _vector(child["rotation"], 4, "coarse box wxyz rotation")
        norm = np.linalg.norm(q)
        if (size <= 0).any() or not np.isclose(norm, 1, atol=1e-4):
            raise ValueError("coarse box scale must be positive and quaternion must have unit norm")
        w, x, y, z = q / norm
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        # Exact extrema of all eight rotated corners along each parent axis.
        corner_extent = np.abs(center) + np.abs(rotation) @ (size / 2)
        if np.any(corner_extent > envelope / 2 + tolerance):
            raise ValueError(f"coarse box {cid!r} extends outside the root envelope")


def validate_box(box: dict) -> None:
    safe_id(box["id"])
    _vector(box["translation"], 3, "translation")
    size = _vector(box["scale"], 3, "full side lengths")
    q = _vector(box["rotation"], 4, "wxyz rotation")
    if (size <= 0).any() or not np.isclose(np.linalg.norm(q), 1, atol=1e-4):
        raise ValueError("Scale must be positive and quaternion must have unit norm")
    if box.get("representation", "box") not in {"box", "parts", "mesh", "layout_surface", "layout_shell"}:
        raise ValueError("Unknown representation")
    if box.get("orientation_mode", "uncertain") not in {"upright", "free", "uncertain"}:
        raise ValueError("Unknown orientation mode")
    confidence = float(box.get("confidence", 0))
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0, 1]")
    validate_coarse_boxes(box)
    if box.get("representation") == "layout_surface":
        from .surface import validate_layout_surface

        validate_layout_surface(box)
    if box.get("representation") == "layout_shell":
        from .shell import validate_layout_shell

        validate_layout_shell(box)


def validate_scene(scene: dict, *, require_refinement_request=True) -> None:
    if scene.get("schema_version") != 1 or scene.get("units") not in {"metres", "estimated"}:
        raise ValueError("Expected schema_version=1 and explicit scene units")
    safe_id(scene["scene_id"])
    ids = set()
    for box in scene["objects"]:
        validate_box(box)
        if box["id"] in ids:
            raise ValueError("Object identifiers must be unique")
        ids.add(box["id"])
        if (
            require_refinement_request
            and box.get("representation", "box") not in {"box", "layout_surface", "layout_shell"}
            and not box.get("user_request", "").strip()
        ):
            raise ValueError("Fine geometry requires an explicit user modeling/interaction request")
    frame = scene.get("scene_frame", {})
    if frame.get("up") is not None:
        up = _vector(frame["up"], 3, "scene up")
        if not np.isclose(np.linalg.norm(up), 1, atol=1e-4):
            raise ValueError("Scene up must have unit norm")


def validate_geometry(data: dict, image_shapes=None) -> None:
    c2w, K, depth, valid = [np.asarray(data[k]) for k in ("c2w", "K", "depth", "valid")]
    n = len(c2w)
    if c2w.shape != (n, 4, 4) or K.shape != (n, 3, 3) or depth.ndim != 3:
        raise ValueError("Geometry requires c2w[N,4,4], K[N,3,3], depth[N,H,W]")
    if depth.shape[0] != n or valid.shape != depth.shape or n < 1:
        raise ValueError("Geometry array lengths/shapes disagree")
    if not np.isfinite(c2w).all() or not np.isfinite(K).all():
        raise ValueError("Camera matrices contain nonfinite values")
    rot = c2w[:, :3, :3]
    if not (
        np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(rot), 1, atol=1e-3)
        and np.allclose(c2w[:, 3], [0, 0, 0, 1], atol=1e-6)
    ):
        raise ValueError("Expected proper camera-to-world rigid transforms")
    if (K[:, (0, 1), (0, 1)] <= 0).any() or not np.allclose(K[:, 2], [0, 0, 1]):
        raise ValueError("Invalid intrinsics")
    if np.any(valid & (~np.isfinite(depth) | (depth <= 0))):
        raise ValueError("Valid depth must be finite positive optical Z")
    if image_shapes is not None and (
        len(image_shapes) != n or any(tuple(shape[:2]) != depth.shape[1:] for shape in image_shapes)
    ):
        raise ValueError("Geometry and input images must have identical pixel coordinates")
