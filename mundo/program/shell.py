"""Continuous coarse ceiling solids with piecewise planar underside heights.

The unobserved upper surface is an explicit common-top assumption. Regions form
an exact, nonoverlapping XY partition; openings are never convex-hull filled.
"""

from collections import defaultdict
from copy import deepcopy
import numpy as np

from .surface import _area, _strips, compile_layout_surface, validate_layout_surface


def _surface(obj, region, top):
    bottom = float(region["bottom"])
    return {
        "representation": "layout_surface",
        "geometry_role": "layout_surface",
        "category": "ceiling",
        "physics": {"static": True},
        "scale": [obj["scale"][0], obj["scale"][1], top - bottom],
        "layout_surface": {
            "outer": region["outer"],
            "holes": region.get("holes", []),
            "thickness": top - bottom,
            "provenance": obj["layout_shell"]["provenance"],
        },
    }


def validate_layout_shell(obj):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    if (
        obj.get("representation") != "layout_shell"
        or obj.get("geometry_role") != "layout_shell"
        or obj.get("category") != "ceiling"
    ):
        raise ValueError("layout_shell requires coarse ceiling structure")
    if obj.get("physics", {}).get("static") is not True or obj.get("physics", {}).get("dynamic", False):
        raise ValueError("layout_shell must be static")
    if any(k in obj for k in ("mesh", "parts", "coarse_boxes", "layout_surface")) or obj.get("joints"):
        raise ValueError("layout_shell cannot contain fine geometry or joints")
    value = obj.get("layout_shell", {})
    if not isinstance(value, dict) or set(value) - {"regions", "top", "provenance", "protected_openings"}:
        raise ValueError("Unknown layout_shell fields")
    top = float(value.get("top", np.nan))
    regions = value.get("regions")
    if not np.isfinite(top) or not isinstance(regions, list) or not 1 <= len(regions) <= 128:
        raise ValueError("layout_shell requires finite top and 1 to 128 regions")
    provenance = value.get("provenance", {})
    if not isinstance(provenance.get("assumption"), str) or not provenance["assumption"].strip():
        raise ValueError("layout_shell requires explicit unobserved upper volume assumption")
    size = np.asarray(obj.get("scale"), float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("layout_shell requires positive rigid envelope")
    canonical = []
    polygons = []
    for region in regions:
        if not isinstance(region, dict) or set(region) - {"outer", "holes", "bottom", "source_ids"}:
            raise ValueError("Unknown layout_shell region fields")
        bottom = float(region.get("bottom", np.nan))
        if not np.isfinite(bottom) or bottom >= top or bottom < -size[2] / 2 - 1e-9 or top > size[2] / 2 + 1e-9:
            raise ValueError("layout_shell region height must be positive and within envelope")
        outer, holes, _ = validate_layout_surface(_surface(obj, region, top))
        canonical.append((outer, holes, bottom))
        polygons.append(Polygon(outer, holes))
    tolerance = 1e-10 * max(1.0, sum(p.area for p in polygons))
    for i, p in enumerate(polygons):
        if any(p.intersection(q).area > tolerance for q in polygons[:i]):
            raise ValueError("layout_shell regions overlap")
    domain = unary_union(polygons)
    if domain.geom_type != "Polygon" or not domain.is_valid:
        raise ValueError("layout_shell partition must form one connected room solid")
    # Region holes may contain another height region (a dropped central panel).
    # Protected architectural openings are separately explicit and stay empty.
    if not isinstance(value.get("protected_openings", []), list):
        raise ValueError("layout_shell protected_openings must be a list")
    for hole in value.get("protected_openings", []):
        from .surface import _ring

        opening = Polygon(_ring(hole))
        if domain.intersection(opening).area > tolerance:
            raise ValueError("layout_shell regions seal an explicit hole")
    return canonical, top, domain


def compile_layout_shell(obj):
    """One manifold visual mesh and exact convex collision partition."""
    regions, top, domain = validate_layout_shell(obj)
    cells = []
    collision = []
    for region, (outer, holes, bottom) in zip(obj["layout_shell"]["regions"], regions):
        cells.extend((cell, bottom) for cell in _strips([outer, *holes]))
        compiled = compile_layout_surface(_surface(obj, region, top))
        for part in compiled["collision_parts"]:
            part = deepcopy(part)
            shift = (top + bottom) / 2
            if part["shape"] == "box":
                part["translation"][2] += shift
            else:
                v = np.asarray(part["vertices"])
                v[:, 2] += shift
                part["vertices"] = v.tolist()
            collision.append(part)
    if len(cells) > 8192:
        raise ValueError("layout_shell exceeds 8192 strip cells")
    scale = max(1.0, float(np.max(np.abs(np.concatenate([c for c, _ in cells])))))
    eps = 1e-10 * scale
    points = np.unique(np.round(np.concatenate([c for c, _ in cells]) / scale, 12), axis=0) * scale
    vertices = []
    faces = []
    indices = {}
    edges = defaultdict(list)
    heights = sorted(set([top, *[r[2] for r in regions]]))

    def vertex(point):
        key = tuple(np.round(np.asarray(point) / scale, 12))
        if key not in indices:
            indices[key] = len(vertices)
            vertices.append(list(map(float, point)))
        return indices[key]

    def fan(loop):
        center = vertex(np.mean(loop, axis=0))
        ids = [vertex(p) for p in loop]
        faces.extend([center, a, b] for a, b in zip(ids, ids[1:] + ids[:1]))

    for cell, bottom in cells:
        loop = []
        for a, b in zip(cell, np.roll(cell, -1, axis=0)):
            delta = b - a
            length2 = float(delta @ delta)
            if length2 <= eps**2:
                continue
            offsets = points - a
            cross = delta[0] * offsets[:, 1] - delta[1] * offsets[:, 0]
            mask = (
                (np.abs(cross) <= eps)
                & np.all(points >= np.minimum(a, b) - eps, axis=1)
                & np.all(points <= np.maximum(a, b) + eps, axis=1)
            )
            candidates = points[mask]
            candidates = candidates[np.argsort((candidates - a) @ delta / length2)]
            loop.extend(candidates[:-1])
        if len(loop) < 3 or abs(_area(np.asarray(loop))) <= eps**2:
            continue
        fan([[*p, top] for p in loop])
        fan([[*p, bottom] for p in reversed(loop)])
        for a, b in zip(loop, loop[1:] + loop[:1]):
            ka = tuple(np.round(a / scale, 12))
            kb = tuple(np.round(b / scale, 12))
            edges[tuple(sorted((ka, kb)))].append((a, b, bottom))
    for occurrences in edges.values():
        if len(occurrences) == 1:
            a, b, low = occurrences[0]
            high = top
        elif len(occurrences) == 2:
            a, b, low = min(occurrences, key=lambda e: e[2])
            high = max(e[2] for e in occurrences)
            if abs(high - low) <= eps:
                continue
        else:
            raise ValueError("Nonmanifold layout_shell partition")
        # Split vertical edges at all underside levels: three-height junctions
        # otherwise produce unmatched edges even with perfect XY welding.
        levels = [z for z in heights if low - eps <= z <= high + eps]
        loop = [[*a, low], *[[*b, z] for z in levels], *[[*a, z] for z in reversed(levels[1:])]]
        fan(loop)
    v = np.asarray(vertices)
    f = np.asarray(faces, np.int32)
    mesh_edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    if not np.all(np.unique(mesh_edges, axis=0, return_counts=True)[1] == 2):
        raise ValueError("Nonmanifold layout_shell mesh")
    volume = sum((_area(o) + sum(_area(h) for h in hs)) * (top - bottom) for o, hs, bottom in regions)
    return {
        "vertices": v,
        "faces": f,
        "collision_parts": collision,
        "area": float(domain.area),
        "volume": float(volume),
        "topology": {
            "region_count": len(regions),
            "hole_count": len(domain.interiors),
            "connected_solid": True,
            "step_risers": True,
            "collision_parts": len(collision),
            "internal_coplanar_edges_visible": False,
        },
    }
