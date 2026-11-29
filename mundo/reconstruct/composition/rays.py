"""Depth at which camera rays meet the scene: a box, or an enclosing surface as the polygon with holes that it is,
so that a ray through a doorway or a stairwell passes.
"""

from __future__ import annotations

import numpy as np

from ..geometry.transforms import box_rotation


def ray_box_depth(origin, directions, box):
    """Depth of the first intersection of rays with a box, inf where they miss. Directions have camera z = 1, so the
    result is a z-depth."""
    rotation = box_rotation(box)
    local_origin = (np.asarray(origin) - box["translation"]) @ rotation
    local_directions = np.asarray(directions) @ rotation
    half = np.asarray(box["scale"]) / 2
    parallel = np.abs(local_directions) < 1e-12
    safe = np.where(parallel, 1.0, local_directions)
    first = (-half - local_origin) / safe
    second = (half - local_origin) / safe
    low = np.where(parallel, -np.inf, np.minimum(first, second))
    high = np.where(parallel, np.inf, np.maximum(first, second))
    enter, leave = low.max(axis=1), high.min(axis=1)
    outside = np.any(parallel & (np.abs(local_origin) > half), axis=1)
    hit = (~outside) & (leave >= np.maximum(enter, 0)) & (leave > 1e-8)
    return np.where(hit, np.where(enter > 1e-8, enter, leave), np.inf)


def _inside_ring(points, ring):
    """Which 2D points lie inside a closed ring (even-odd rule)."""
    ring = np.asarray(ring, float)
    inside = np.zeros(len(points), bool)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        crossing = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
        if abs(b[1] - a[1]) > 1e-12:
            inside ^= crossing & (points[:, 0] < (b[0] - a[0]) * (points[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return inside


def ray_surface_depth(origin, directions, obj):
    """Depth of the first intersection of rays with an enclosing surface: a polygon with holes, extruded to the
    surface's thickness. The rays are tested against its two faces and against the rims of its outline and holes."""
    surface = obj["layout_surface"]
    rotation = box_rotation(obj)
    origin = (np.asarray(origin) - obj["translation"]) @ rotation
    rays = directions @ rotation
    half = surface["thickness"] / 2
    result = np.full(len(rays), np.inf)
    for z in (-half, half):
        t = np.divide(z - origin[2], rays[:, 2], out=np.full(len(rays), np.inf), where=np.abs(rays[:, 2]) > 1e-12)
        finite = np.isfinite(t) & (t > 1e-8)
        ids = np.flatnonzero(finite)
        points = origin[None, :2] + t[ids, None] * rays[ids, :2]
        inside = _inside_ring(points, surface["outer"])
        for hole in surface["holes"]:
            inside &= ~_inside_ring(points, hole)
        result[ids[inside]] = np.minimum(result[ids[inside]], t[ids[inside]])
    for ring in [surface["outer"], *surface["holes"]]:
        ring = np.asarray(ring, float)
        for a, b in zip(ring, np.roll(ring, -1, axis=0)):
            edge = b - a
            normal = np.array([-edge[1], edge[0]])
            denominator = rays[:, :2] @ normal
            t = np.divide(
                (a - origin[:2]) @ normal,
                denominator,
                out=np.full(len(rays), np.inf),
                where=np.abs(denominator) > 1e-12,
            )
            ids = np.flatnonzero(np.isfinite(t) & (t > 1e-8))
            points = origin + t[ids, None] * rays[ids]
            along = (points[:, :2] - a) @ edge / (edge @ edge)
            keep = (along >= 0) & (along <= 1) & (np.abs(points[:, 2]) <= half)
            result[ids[keep]] = np.minimum(result[ids[keep]], t[ids[keep]])
    return result


def ray_depth(origin, directions, obj):
    """Depth of the first intersection of rays with an object of the scene, inf where they miss."""
    if "layout_surface" in obj:
        return ray_surface_depth(origin, directions, obj)
    return ray_box_depth(origin, directions, obj)
