"""Objects against walls: how deep the box of an object reaches into a wall.

A wall keeps its openings. It is tested as the convex pieces of its polygon, the partition that rendering and physics
use, never as its bounding box, so an object standing in a doorway does not collide. Two convex pieces are tested with
the separating-axis theorem. Nothing is moved here: the result is a diagnostic for the agent and for the review.
Depths are in scene units; a violation is judged relative to the smallest side of the object.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ...program.mesh import local_mesh, object_parts
from ..geometry.transforms import box_rotation

ABSOLUTE_TOLERANCE = 1e-7  # scene units: pieces that overlap by no more than this only touch
RELATIVE_TOLERANCE = 0.02  # share of the object's smallest side: a deeper penetration is a violation


@dataclass(frozen=True)
class ConvexPiece:
    """A convex solid in the world: its vertices, the directions of its faces and edges, and its bounds."""

    vertices: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    low: np.ndarray
    high: np.ndarray


def _directions(values):
    """Unit directions without repeats; a direction and its opposite count as one."""
    values = np.asarray(values, float).reshape(-1, 3)
    lengths = np.linalg.norm(values, axis=1)
    values = values[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    unique = {}
    for value in values:
        first = np.flatnonzero(np.abs(value) > 1e-10)[0]
        if value[first] < 0:
            value = -value
        unique.setdefault(tuple(np.round(value, 10)), value)
    return np.array(list(unique.values()), float).reshape(-1, 3)


def convex_piece(vertices):
    """The convex hull of points as a piece that can be tested."""
    vertices = np.asarray(vertices, float)
    hull = ConvexHull(vertices)
    normals = _directions(hull.equations[:, :3])
    edge_faces = {}
    for face_index, triangle in enumerate(hull.simplices):
        for first, second in combinations(triangle, 2):
            edge_faces.setdefault(tuple(sorted((int(first), int(second)))), []).append(face_index)
    edges = []
    for (first, second), faces in edge_faces.items():
        # the hull is triangulated: a diagonal across a flat face is not an edge of the solid
        if len(faces) == 2 and abs(hull.equations[faces[0], :3] @ hull.equations[faces[1], :3]) > 1 - 1e-9:
            continue
        edges.append(vertices[second] - vertices[first])
    return ConvexPiece(vertices, normals, _directions(edges), vertices.min(0), vertices.max(0))


def _world_piece(obj, part):
    vertices, _ = local_mesh(part)
    world = vertices @ box_rotation(obj).T + np.asarray(obj["translation"])
    return convex_piece(world)


def convex_pieces(obj):
    """The convex pieces of an object in the world: its box, or the convex partition of an enclosing surface. Any
    other mesh has no convex pieces to test and is an error, since its hull would fill its cavities."""
    pieces = []
    for part in object_parts(obj):
        if part.get("shape", "box") == "box":
            pieces.append(_world_piece(obj, part))
        elif part.get("collision_parts"):  # in the frame of the object, like the part itself
            for convex in part["collision_parts"]:
                pieces.append(_world_piece(obj, convex))
        else:
            raise ValueError(f"{obj['id']}: explicit convex collision_parts required")
    if not pieces:
        raise ValueError(f"{obj['id']}: no collision geometry")
    return tuple(pieces)


def penetration(moving, fixed, tolerance):
    """Whether two convex pieces intersect by more than `tolerance`: None, or (depth, direction), the shortest
    translation of `moving` that separates them.

    The depth along an axis is the smaller of the two distances to leave on either side, not the width of the
    overlap of the two intervals, which is wrong when one piece contains the other."""
    if np.any(np.minimum(moving.high, fixed.high) - np.maximum(moving.low, fixed.low) <= tolerance):
        return None
    crossed = np.cross(moving.edges[:, None, :], fixed.edges[None, :, :]).reshape(-1, 3)
    axes = _directions(np.vstack([moving.normals, fixed.normals, crossed]))
    a = moving.vertices @ axes.T
    b = fixed.vertices @ axes.T
    positive = b.max(0) - a.min(0)
    negative = a.max(0) - b.min(0)
    if np.any(positive <= tolerance) or np.any(negative <= tolerance):
        return None
    distances = np.minimum(positive, negative)
    index = int(np.argmin(distances))
    direction = axes[index] if positive[index] <= negative[index] else -axes[index]
    return float(distances[index]), direction


def _deepest_penetration(moving, fixed):
    """The deepest penetration between the pieces of an object and the pieces of a wall: depth, direction (None when
    they do not intersect), the indices of the two pieces, and how many pairs of pieces intersect."""
    deepest, direction, index_pair, count = 0.0, None, None, 0
    for ai, first in enumerate(moving):
        for bi, second in enumerate(fixed):
            result = penetration(first, second, ABSOLUTE_TOLERANCE)
            if result is not None:
                count += 1
                if result[0] > deepest:
                    deepest, direction = result
                    index_pair = [ai, bi]
    return deepest, direction, index_pair, count


def _clearing_translation(moving, fixed, normal):
    """The shorter translation along the normal of a wall that takes an object clear of the whole wall, all pieces
    included. It can be more than is needed where the object could move into an opening instead."""
    a = np.concatenate([p.vertices for p in moving]) @ normal
    b = np.concatenate([p.vertices for p in fixed]) @ normal
    positive, negative = float(b.max() - a.min()), float(a.max() - b.min())
    return normal * positive if positive <= negative else -normal * negative


def wall_penetrations(scene):
    """Penetrations of the objects of the scene program into the walls.

    For each object and wall that intersect: `depth`, the deepest penetration between one piece of each (not a
    volume, and not the translation that frees the whole object), its direction, and `normalized_depth`, the depth
    over the smallest side of the object. A penetration deeper than both tolerances is a violation; faces that touch
    do not count. An object or wall without convex pieces is listed as unsupported and the scene does not pass."""
    program_ids = {o["id"] for o in scene["world_program"]["objects"]}
    walls = [o for o in scene["objects"] if o.get("category") == "wall" and o["id"] not in program_ids]
    subjects = [o for o in scene["objects"] if o["id"] in program_ids]
    wall_pieces, wall_normals, unsupported_walls = {}, {}, []
    for wall in walls:
        try:
            wall_pieces[wall["id"]] = convex_pieces(wall)
        except (ValueError, KeyError, QhullError):
            unsupported_walls.append(wall["id"])
            continue
        wall_normals[wall["id"]] = box_rotation(wall)[:, 2] if wall.get("representation") == "layout_surface" else None
    hits, unsupported = [], []
    for obj in subjects:
        smallest_side = float(np.asarray(obj["scale"], float).min())
        try:
            moving = convex_pieces(obj)
        except (ValueError, KeyError, QhullError):
            unsupported.append(obj["id"])
            continue
        for wall_id, fixed in wall_pieces.items():
            deepest, direction, index_pair, count = _deepest_penetration(moving, fixed)
            if direction is None:
                continue
            normalized = deepest / smallest_side
            item = {
                "object_id": obj["id"],
                "wall_id": wall_id,
                "depth": deepest,
                "normalized_depth": normalized,
                "normalizing_object_min_side": smallest_side,
                "separation_direction_world": direction.tolist(),
                "convex_piece_indices": index_pair,
                "colliding_piece_pairs": count,
                "violates_tolerance": bool(deepest > ABSOLUTE_TOLERANCE and normalized > RELATIVE_TOLERANCE),
            }
            if wall_normals[wall_id] is not None:
                item["wall_normal_clearance_translation_world"] = _clearing_translation(
                    moving, fixed, wall_normals[wall_id]
                ).tolist()
            hits.append(item)
    hits.sort(key=lambda h: (-h["normalized_depth"], h["object_id"], h["wall_id"]))
    violations = [h for h in hits if h["violates_tolerance"]]
    assessed = not unsupported and not unsupported_walls
    return {
        "method": "exact_convex_partition_SAT",
        "units": scene.get("units", "unspecified"),
        "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "relative_tolerance": RELATIVE_TOLERANCE,
        "wall_count": len(walls),
        "semantic_object_count": len(subjects),
        "assessed": assessed,
        "unsupported_object_ids": unsupported,
        "unsupported_wall_ids": unsupported_walls,
        "penetrations": hits,
        "violations": violations,
        "max_depth": max((h["depth"] for h in hits), default=0.0),
        "max_normalized_depth": max((h["normalized_depth"] for h in hits), default=0.0),
        "passed": bool(assessed and not violations),
        "total_normalized_penetration": float(sum(h["normalized_depth"] for h in hits)),
        "scope": "wall versus semantic collision proxies; not physical-mesh or visual-quality validation",
    }
