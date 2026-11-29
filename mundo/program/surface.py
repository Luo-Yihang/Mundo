"""Coarse planar structure with one shared visual and collision topology.

Rings are object-local XY in scene units; thickness is centred on local Z=0.
Vertical strip decomposition supports concavity and explicit holes without a
triangulation dependency or a convex hull over openings. Inference is opt-in
through evidenced room footprints; depth noise never creates opening rings.
"""

from __future__ import annotations

from collections import defaultdict
import numpy as np


def _area(ring):
    return float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - ring[:, 1] * np.roll(ring[:, 0], -1)) / 2)


def _cross(a, b, c):
    u, v = b - a, c - a
    return float(u[0] * v[1] - u[1] * v[0])


def _on_segment(p, a, b, eps):
    return abs(_cross(a, b, p)) <= eps and np.all(p >= np.minimum(a, b) - eps) and np.all(p <= np.maximum(a, b) + eps)


def _intersects(a, b, c, d, eps):
    c1, c2, c3, c4 = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if ((c1 > eps and c2 < -eps) or (c1 < -eps and c2 > eps)) and (
        (c3 > eps and c4 < -eps) or (c3 < -eps and c4 > eps)
    ):
        return True
    return any(
        [_on_segment(c, a, b, eps), _on_segment(d, a, b, eps), _on_segment(a, c, d, eps), _on_segment(b, c, d, eps)]
    )


def _inside(point, ring, *, boundary=False):
    eps = 1e-10 * max(1.0, float(np.max(np.abs(ring))))
    result = False
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        if _on_segment(point, a, b, eps):
            return boundary
        if (a[1] > point[1]) != (b[1] > point[1]) and point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[
            0
        ]:
            result = not result
    return result


def _ring(value, *, clockwise=False):
    ring = np.asarray(value, dtype=float)
    if ring.ndim != 2 or ring.shape[1:] != (2,) or not 3 <= len(ring) <= 512 or not np.isfinite(ring).all():
        raise ValueError("layout_surface rings require 3 to 512 finite XY vertices")
    if np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    eps = 1e-10 * max(1.0, float(np.max(np.abs(ring))))
    if (
        len(ring) < 3
        or np.any(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) <= eps)
        or abs(_area(ring)) <= eps
    ):
        raise ValueError("layout_surface ring is degenerate")
    for a, b, c in zip(np.roll(ring, 1, axis=0), ring, np.roll(ring, -1, axis=0)):
        if abs(_cross(a, b, c)) <= eps and float((b - a) @ (c - b)) < 0:
            raise ValueError("layout_surface ring contains a retraced edge")
    for i in range(len(ring)):
        for j in range(i + 1, len(ring)):
            if j == i + 1 or (i == 0 and j == len(ring) - 1):
                continue
            if _intersects(ring[i], ring[(i + 1) % len(ring)], ring[j], ring[(j + 1) % len(ring)], eps):
                raise ValueError("layout_surface ring self-intersects")
    return ring[::-1].copy() if (_area(ring) < 0) != clockwise else ring.copy()


def validate_layout_surface(obj):
    """Return canonical (outer, holes, thickness); reject ambiguous topology."""
    if obj.get("representation") != "layout_surface" or obj.get("category") not in {"floor", "wall", "ceiling"}:
        raise ValueError("layout_surface is restricted to coarse structural roles")
    if obj.get("geometry_role") != "layout_surface":
        raise ValueError("layout_surface requires explicit geometry_role=layout_surface")
    if any(key in obj for key in ("mesh", "parts", "coarse_boxes")) or obj.get("joints"):
        raise ValueError("layout_surface cannot contain fine geometry or joints")
    if obj.get("physics", {}).get("static") is not True or obj.get("physics", {}).get("dynamic", False):
        raise ValueError("layout_surface is static structure")
    value = obj.get("layout_surface", {})
    if not isinstance(value, dict) or set(value) - {"outer", "holes", "thickness", "provenance"}:
        raise ValueError("Unknown layout_surface fields")
    outer = _ring(value.get("outer"))
    if not isinstance(value.get("holes", []), list):
        raise ValueError("layout_surface holes must be a list of rings")
    holes = [_ring(r, clockwise=True) for r in value.get("holes", [])]
    if len(holes) > 32 or sum(map(len, [outer, *holes])) > 512:
        raise ValueError("layout_surface topology budget exceeded")
    thickness = float(value.get("thickness", 0))
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError("layout_surface thickness must be positive")
    eps = 1e-10 * max(1.0, float(np.max(np.abs(outer))))
    # Drop invalid openings (outside the ring, touching it, or overlapping another hole) instead of
    # failing the whole compile; the slab simply stays closed there.
    kept, raw = [], []
    for hole, src in zip(holes, value.get("holes", [])):
        bad = not all(_inside(v, outer) for v in hole)
        for other in [outer, *kept]:
            bad = bad or any(
                _intersects(a, b, c, d, eps)
                for a, b in zip(hole, np.roll(hole, -1, axis=0))
                for c, d in zip(other, np.roll(other, -1, axis=0))
            )
        bad = bad or any(_inside(hole[0], h) or _inside(h[0], hole) for h in kept)
        if not bad:
            kept.append(hole)
            raw.append(src)
    if len(kept) != len(holes):
        value["holes"] = raw
        holes = kept
    for i, hole in enumerate(holes):
        if not _inside(hole[0], outer):
            raise ValueError("layout_surface hole must be strictly inside outer ring")
        for other in [outer, *holes[:i]]:
            if any(
                _intersects(a, b, c, d, eps)
                for a, b in zip(hole, np.roll(hole, -1, axis=0))
                for c, d in zip(other, np.roll(other, -1, axis=0))
            ):
                raise ValueError("layout_surface rings touch or intersect")
        if any(_inside(hole[0], h) or _inside(h[0], hole) for h in holes[:i]):
            raise ValueError("layout_surface holes overlap or nest")
    size = np.asarray(obj.get("scale"), float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("layout_surface needs a positive envelope")
    if np.any(np.abs(outer) > size[:2] / 2 + eps) or thickness > size[2] + eps:
        raise ValueError("layout_surface extends outside its rigid envelope")
    provenance = value.get("provenance", {})
    if not isinstance(provenance, dict) or provenance.get("coverage") not in {"observed", "inferred", "mixed"}:
        raise ValueError("layout_surface requires observed/inferred/mixed provenance")
    sources = provenance.get("source_ids")
    if not isinstance(sources, list) or not sources or any(not isinstance(s, str) or not s.strip() for s in sources):
        raise ValueError("layout_surface requires nonempty source_ids")
    if provenance["coverage"] != "observed" and (
        not isinstance(provenance.get("assumption"), str) or not provenance["assumption"].strip()
    ):
        raise ValueError("Inferred layout_surface requires an explicit assumption")
    return outer, holes, thickness


def _strips(rings):
    # Keep a shared scanline for coordinates separated only by transform
    # roundoff. Simply skipping an ULP-wide strip leaves mismatched cap edges.
    rings = [np.array(ring, dtype=float, copy=True) for ring in rings]
    values = np.unique(np.concatenate(rings)[:, 0])
    tolerance = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
    representative = values[0]
    snapped = {float(representative): float(representative)}
    for value in values[1:]:
        if value - representative > tolerance:
            representative = value
        snapped[float(value)] = float(representative)
    for ring in rings:
        ring[:, 0] = [snapped[float(x)] for x in ring[:, 0]]
    edges = [(a, b) for ring in rings for a, b in zip(ring, np.roll(ring, -1, axis=0))]
    xs = np.unique(np.concatenate(rings)[:, 0])
    cells = []
    for left, right in zip(xs, xs[1:]):
        mid = (left + right) / 2
        # A rigid transform can split one shared X into adjacent float values.
        # No representable interior scanline exists in that interval; evaluating
        # its endpoint would incorrectly count an odd number of edge crossings.
        if not left < mid < right:
            continue
        crossing = [(a, b) for a, b in edges if min(a[0], b[0]) < mid < max(a[0], b[0])]

        def y(edge, x):
            a, b = edge
            return float(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))

        crossing.sort(key=lambda e: y(e, mid))
        if len(crossing) % 2:
            raise ValueError("Invalid polygon scanline parity")
        for low, high in zip(crossing[::2], crossing[1::2]):
            cells.append(
                np.array([[left, y(low, left)], [right, y(low, right)], [right, y(high, right)], [left, y(high, left)]])
            )
            if len(cells) > 4096:
                raise ValueError("layout_surface decomposition exceeds 4096 cells")
    return cells


def _prism(triangle, thickness):
    v = np.vstack([np.c_[triangle, np.full(3, -thickness / 2)], np.c_[triangle, np.full(3, thickness / 2)]])
    f = [[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]]
    return {"shape": "mesh", "vertices": v.tolist(), "faces": f}


def compile_layout_surface(obj):
    """One welded visual prism plus exact convex pieces, all object-local."""
    outer, holes, thickness = validate_layout_surface(obj)
    cells = _strips([outer, *holes])
    ys = defaultdict(list)
    for cell in cells:
        for x, y in cell:
            ys[float(x)].append(float(y))
    ys = {x: sorted(set(values)) for x, values in ys.items()}
    vertices = []
    faces = []
    indices = {}
    top = []
    scale = max(1.0, float(np.max(np.abs(outer))))
    eps = 1e-10 * scale

    def vertex(x, y, z):
        key = tuple(np.round(np.array([x, y, z]) / scale, 12))
        if key not in indices:
            indices[key] = len(vertices)
            vertices.append([float(x), float(y), float(z)])
        return indices[key]

    for cell in cells:
        a, b, c, d = cell
        loop = [a, b]
        loop.extend(np.array([b[0], y]) for y in ys[float(b[0])] if b[1] + eps < y < c[1] - eps)
        loop.extend([c, d])
        loop.extend(np.array([a[0], y]) for y in reversed(ys[float(a[0])]) if a[1] + eps < y < d[1] - eps)
        clean = []
        for p in loop:
            if not clean or np.linalg.norm(p - clean[-1]) > eps:
                clean.append(p)
        if np.linalg.norm(clean[0] - clean[-1]) <= eps:
            clean.pop()
        center = np.mean(clean, axis=0)
        ci = vertex(*center, thickness / 2)
        ids = [vertex(*p, thickness / 2) for p in clean]
        for i, j in zip(ids, ids[1:] + ids[:1]):
            top.append([ci, i, j])
    # Side walls are derived from the same cap topology, including hole walls.
    counts = defaultdict(list)
    for tri in top:
        for i, j in zip(tri, tri[1:] + tri[:1]):
            counts[tuple(sorted((i, j)))].append((i, j))
    bottom = {i: vertex(v[0], v[1], -thickness / 2) for i, v in enumerate(list(vertices))}
    faces.extend(top)
    faces.extend([[bottom[c], bottom[b], bottom[a]] for a, b, c in top])
    for occurrences in counts.values():
        if len(occurrences) == 1:
            i, j = occurrences[0]
            faces.extend([[i, bottom[i], bottom[j]], [i, bottom[j], j]])
        elif len(occurrences) != 2:
            raise ValueError("Nonmanifold layout_surface triangulation")
    rectangles = []
    collision = []
    for cell in cells:
        a, b, c, d = cell
        if abs(a[1] - b[1]) <= eps and abs(c[1] - d[1]) <= eps:
            rectangles.append([float(a[0]), float(b[0]), float(a[1]), float(d[1])])
        else:
            for triangle in (cell[[0, 1, 2]], cell[[0, 2, 3]]):
                if abs(_area(triangle)) > eps:
                    collision.append(_prism(triangle, thickness))
    # Merge adjacent full rectangles deterministically, without crossing holes.
    rectangles.sort(key=lambda r: (r[2], r[3], r[0]))
    merged = []
    for r in rectangles:
        if merged and np.allclose(merged[-1][2:], r[2:], atol=eps, rtol=0) and abs(merged[-1][1] - r[0]) <= eps:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    for x0, x1, y0, y1 in merged:
        collision.append(
            {
                "shape": "box",
                "scale": [x1 - x0, y1 - y0, thickness],
                "translation": [(x0 + x1) / 2, (y0 + y1) / 2, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        )
    area = _area(outer) + sum(_area(h) for h in holes)
    v = np.asarray(vertices)
    f = np.asarray(faces, np.int32)
    cap_area = sum(abs(_cross(v[a, :2], v[b, :2], v[c, :2])) / 2 for a, b, c in top)
    if not np.isclose(cap_area, area, rtol=1e-9, atol=eps):
        raise ValueError("layout_surface triangulation lost polygon area")
    return {
        "vertices": v,
        "faces": f,
        "collision_parts": collision,
        "area": area,
        "volume": area * thickness,
        "topology": {
            "outer_vertices": len(outer),
            "hole_count": len(holes),
            "strip_cells": len(cells),
            "collision_parts": len(collision),
            "internal_coplanar_edges_visible": False,
        },
    }


def _simplify_collinear(ring):
    ring = np.asarray(ring, float)
    # Boolean intersections can create two representations of the same corner
    # separated by roundoff. Remove tiny edges BEFORE testing turns; an absolute
    # cross-product test otherwise deletes both genuine corners and cuts a large
    # diagonal across the floor.
    eps = 1e-10 * max(1.0, float(np.max(np.abs(ring))))
    clean = []
    for point in ring:
        if not clean or np.linalg.norm(point - clean[-1]) > eps:
            clean.append(point)
    if len(clean) > 1 and np.linalg.norm(clean[0] - clean[-1]) <= eps:
        clean.pop()
    ring = np.asarray(clean)
    if len(ring) < 3:
        return ring
    keep = []
    for i in range(len(ring)):
        a, b, c = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
        product = np.linalg.norm(b - a) * np.linalg.norm(c - b)
        if abs(_cross(a, b, c)) > 1e-10 * product or (b - a) @ (c - b) < 0:
            keep.append(i)
    return ring[keep]


def _polygon_union(domains, openings=()):
    """Exact polygon union with globally protected evidenced opening regions.

    Shapely is used only for completion; observed-only rectangle behavior stays
    unchanged. Invalid topology is rejected, never silently repaired/buffered.
    """
    from shapely.geometry import Polygon
    from shapely.errors import GEOSException
    from shapely.ops import unary_union
    from shapely.validation import explain_validity

    polygons = [Polygon(outer, holes) for outer, holes in domains]
    protected = [Polygon(hole) for hole in openings]
    for polygon in [*polygons, *protected]:
        if not polygon.is_valid:
            raise ValueError("Invalid room union input: " + explain_validity(polygon))
    try:
        merged = unary_union(polygons)
        if protected:
            merged = merged.difference(unary_union(protected))
        merged = merged.normalize()
    except GEOSException as error:
        raise ValueError("Room union failed: " + str(error)) from error
    if not merged.is_valid:
        raise ValueError("Invalid room union result: " + explain_validity(merged))
    if merged.is_empty:
        raise ValueError("Room union is empty")
    if merged.geom_type == "Polygon":
        parts = [merged]
    elif merged.geom_type == "MultiPolygon":
        parts = list(merged.geoms)
    else:
        raise ValueError("Room union has unsupported non-polygon topology")
    # Stable ordering keeps object IDs reproducible across proposal order.
    parts.sort(key=lambda p: (p.bounds, p.area, p.wkt))
    result = []
    for polygon in parts:
        outer = _ring(_simplify_collinear(np.asarray(polygon.exterior.coords)[:-1]))
        holes = [_ring(_simplify_collinear(np.asarray(h.coords)[:-1]), clockwise=True) for h in polygon.interiors]
        holes.sort(key=lambda h: tuple(h.min(axis=0)))
        result.append((outer, holes))
    # Simplification is numerical cleanup, never permission to remove support.
    reconstructed = unary_union([Polygon(outer, holes) for outer, holes in result])
    if reconstructed.symmetric_difference(merged).area > 1e-8 * max(1.0, merged.area):
        raise ValueError("Numerical contour cleanup changed the polygon union")
    return result
