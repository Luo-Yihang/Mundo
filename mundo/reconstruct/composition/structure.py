"""The enclosing surfaces against the depth maps.

The agent draws the outlines of the rooms from the views, so a wall, a floor or a ceiling can stand a little off the
surface it stands for. What the depth maps measure is corrected here without asking the agent: floors and ceilings
move to their observed levels, walls onto their observed surfaces, a wall opens where a passage of the room layout
crosses it, and a building part that the views see through is cut back. A change of the topology is only proposed,
for the agent to judge from the views: a wall or a floor that the views seem to see through, floor observed beyond the
rooms. Predicted depth is wrong on glass and mirrors and in dark or textureless images, which is where such proposals
come from.

Rooms live in the upright frame of the scene: outlines in (u, v), heights along up.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import LineString, Polygon, box as rectangle
from shapely.ops import unary_union

from ...program.mesh import matrix_quaternion
from ..geometry.transforms import box_corners, box_rotation, footprint_yaw, observed_points
from ..refinement.alignment import blocking_views, carved, depth_evidence, seen_through
from .program import structure_plane, world_basis
from .spaces import floor_polygon


def _upright(points, basis):
    """World points in the upright frame: (u, v, height)."""
    return np.column_stack([points @ basis[:, :2], points @ basis[:, 2]])


def _world(uvh, basis):
    """Points of the upright frame as world points."""
    return uvh[:, 0, None] * basis[:, 0] + uvh[:, 1, None] * basis[:, 1] + uvh[:, 2, None] * basis[:, 2]


def _signed_area(ring):
    x, y = np.asarray(ring, float).T
    return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def _edge(ring, e):
    """Start, unit tangent, length and unit outward normal of edge e of a ring."""
    a, b = np.asarray(ring[e], float), np.asarray(ring[(e + 1) % len(ring)], float)
    length = float(np.linalg.norm(b - a))
    t = (b - a) / max(length, 1e-9)
    n = np.array([t[1], -t[0]]) * (1 if _signed_area(ring) > 0 else -1)
    return a, t, length, n


def _solid_edges(layout):
    """The (room, edge) pairs that the room layout holds to be solid walls."""
    return {(b["room_id"], b["edge"]) for b in layout["boundaries"] if b["kind"] == "solid"}


def _simple_ring(polygon, *, tolerance=0.1, most=16):
    """Outline of a polygon as a counter-clockwise ring of few vertices, or None when it does not simplify."""
    outline = Polygon(polygon.exterior)
    for _ in range(6):
        simple = outline.simplify(tolerance)
        if simple.geom_type == "Polygon" and simple.is_valid and len(simple.exterior.coords) - 1 <= most:
            break
        tolerance *= 1.5
    else:
        return None
    ring = np.asarray(simple.exterior.coords[:-1], float)
    return ring if _signed_area(ring) > 0 else ring[::-1]


def _cells_polygon(cells, lo, cell):
    """The cells [i, j] of a grid with corner `lo` and spacing `cell`, as one shape."""
    return unary_union(
        [
            rectangle(lo[0] + i * cell, lo[1] + j * cell, lo[0] + (i + 1) * cell, lo[1] + (j + 1) * cell)
            for i, j in cells
        ]
    ).buffer(0.01)


# Floors and ceilings


def fit_levels(program, uvh, *, bin_size=0.02, min_cover=0.2):
    """Copy of the program with floors and ceilings at the heights the depth maps observe, with a report. Inside each
    room the observed points near its floor (or ceiling) form a level; the room moves to it when that level covers a
    fair part of the room. Ground under the open sky is fitted too, a ceiling only where a room has one."""
    uv, h = uvh[:, :2], uvh[:, 2]
    result = deepcopy(program)
    report = []
    for room in result["rooms"]:
        outline = Polygon(room["outer"])
        if not outline.is_valid or outline.area < 0.5:
            continue
        inside = contains_xy(outline, uv[:, 0], uv[:, 1])
        if inside.sum() < 50:
            continue
        floor, ceiling = room["floor_height"], room["ceiling_height"]
        span = ceiling - floor
        reach = float(np.clip(0.15 * span, 0.1, 0.4))
        cells = max(int(outline.area / 0.25), 1)
        for key, side in (("floor_height", 1), ("ceiling_height", -1)):
            if key == "ceiling_height" and room.get("open_sky"):
                continue
            level = room[key]
            near = inside & (np.abs(h - level) < reach)
            if near.sum() < 30:
                continue
            edges = np.arange(level - reach, level + reach + bin_size, bin_size)
            count = np.convolve(np.histogram(h[near], edges)[0].astype(float), np.ones(3) / 3, "same")
            # the floor is the lowest well-populated layer and the ceiling the highest: seats, tables and lamps make
            # layers inside the room
            layers = np.flatnonzero(
                (count >= 0.4 * count.max()) & (count >= np.roll(count, 1)) & (count >= np.roll(count, -1))
            )
            if not len(layers):
                continue
            found = float(edges[layers[0] if side > 0 else layers[-1]] + bin_size / 2)
            on = near & (np.abs(h - found) < 1.5 * bin_size)
            covered = len({(int(a // 0.5), int(b // 0.5)) for a, b in uv[on]})
            if covered < min_cover * cells or abs(found - level) < 0.03:
                continue
            room[key] = found
            report.append(dict(room=room["id"], level=key, moved=round(found - level, 3)))
        if room["ceiling_height"] - room["floor_height"] < 0.5 * span:  # a fit that squeezes the room is not believed
            room["floor_height"], room["ceiling_height"] = floor, ceiling
        height = room["ceiling_height"] - room["floor_height"]
        for wall in room["walls"]:  # openings stay inside the wall, in their places
            for o in wall["openings"]:
                o["top"] = min(o["top"], height)
                if o["bottom"] > o["top"] - 0.05:
                    o["bottom"] = max(0.0, o["top"] - 0.05)
    return result, report


# Walls


def wall_offset(points_uvh, a, t, length, n, floor, ceiling, reach, *, bin_size=0.02, min_cover=0.25):
    """How far along its outward normal a wall should move to stand on the surface the depth maps observe, or None.

    Points near the wall are binned by their distance from it. The wall is the outermost well-populated layer: things
    that stand in front of a wall (furniture, columns) make layers on the room side, the wall is behind them. It has to
    cover `min_cover` of the wall's length and height, or it is not a wall."""
    q = points_uvh[:, :2] - a
    along, off, height = q @ t, q @ n, points_uvh[:, 2]
    near = (along > 0) & (along < length) & (np.abs(off) < reach) & (height > floor) & (height < ceiling)
    if near.sum() < 30:
        return None
    edges = np.arange(-reach, reach + bin_size, bin_size)
    count = np.histogram(off[near], edges)[0].astype(float)
    smooth = np.convolve(count, np.ones(5) / 5, "same")
    top = smooth.max()
    if top <= 0:
        return None
    layers = np.flatnonzero((smooth >= 0.4 * top) & (smooth >= np.roll(smooth, 1)) & (smooth >= np.roll(smooth, -1)))
    if not len(layers):
        return None
    centre = edges[layers[-1]] + bin_size / 2
    on = near & (np.abs(off - centre) < 2.5 * bin_size)
    cells = max(int(length / 0.25), 1), max(int((ceiling - floor) / 0.25), 1)
    grid = np.zeros(cells, bool)
    grid[
        np.clip((along[on] / length * cells[0]).astype(int), 0, cells[0] - 1),
        np.clip(((height[on] - floor) / (ceiling - floor) * cells[1]).astype(int), 0, cells[1] - 1),
    ] = True
    if grid.mean() < min_cover:
        return None
    # the wall cannot stand here if the views see well past this layer: then this is something in front of the wall
    span = (along > 0) & (along < length) & (height > floor) & (height < ceiling)
    beyond = span & (off > centre + 3 * bin_size) & (off < centre + 3 * reach)
    return None if beyond.sum() > 0.25 * on.sum() else float(centre)


def _measured_walls(program, solid, uvh):
    """The solid walls of the rooms, each with its line (tangent, outward normal, distance from the origin), its
    length and `move`, the measured distance to its observed surface (None when the depth maps show no wall)."""
    walls = []
    for room in program["rooms"]:
        if room.get("open_sky"):
            continue
        ring = room["outer"]
        spread = float(np.ptp(np.asarray(ring, float), axis=0).max())
        reach = float(np.clip(0.12 * spread, 0.25, 0.8))
        for e in range(len(ring)):
            if (room["id"], e) not in solid:
                continue
            a, t, length, n = _edge(ring, e)
            if length < 0.3:
                continue
            found = wall_offset(uvh, a, t, length, n, room["floor_height"] + 0.1, room["ceiling_height"] - 0.1, reach)
            walls.append(dict(room=room["id"], edge=e, t=t, n=n, offset=float(a @ n), length=length, move=found))
    return walls


def _wall_moves(walls):
    """Moves of the edges of each room, {room: {edge: distance along its outward normal}}. Walls that lie on one line
    move together, by the measurement of the longest of them, so a wall shared by two rooms stays shared."""
    moves = {}
    for wall in walls:
        if wall["move"] is None or abs(wall["move"]) < 0.03:
            continue
        twins = [
            q
            for q in walls
            if abs(abs(q["t"] @ wall["t"]) - 1) < 1e-6
            and abs(abs(q["offset"]) - abs(wall["offset"])) < 1e-4
            and abs(abs(q["n"] @ wall["n"]) - 1) < 1e-6
        ]
        longest = max(twins, key=lambda q: q["length"])
        if longest is not wall and len(twins) > 1:
            continue
        for q in twins:
            moves.setdefault(q["room"], {})[q["edge"]] = wall["move"] * float(q["n"] @ wall["n"])
    return moves


def _rebuild_ring(ring, moved):
    """Ring whose edges moved along their outward normals by `moved` [edge -> distance]. A vertex is the crossing of
    its two edges, and nearly parallel neighbours share the average of their moves."""
    ring = np.asarray(ring, float)
    count = len(ring)
    out = ring.copy()
    for i in range(count):
        before, after = (i - 1) % count, i
        a0, t0, _, n0 = _edge(ring, before)
        a1, t1, _, n1 = _edge(ring, after)
        d0, d1 = moved.get(before, 0.0), moved.get(after, 0.0)
        cross = t0[0] * t1[1] - t0[1] * t1[0]
        if abs(cross) < 0.17:  # within ten degrees: the corner just follows
            out[i] = ring[i] + (n0 + n1) / max(np.linalg.norm(n0 + n1), 1e-9) * (d0 + d1) / 2
            continue
        p0, p1 = a0 + n0 * d0, a1 + n1 * d1
        s = ((p1 - p0)[0] * t1[1] - (p1 - p0)[1] * t1[0]) / cross
        out[i] = p0 + t0 * s
    return out


def fit_walls(program, layout, uvh):
    """Copy of the program whose solid walls stand on the surfaces the depth maps observe, with a report. A room whose
    moved outline is no longer a clean polygon keeps its outline. Rooms under the open sky have no walls to fit."""
    moves = _wall_moves(_measured_walls(program, _solid_edges(layout), uvh))
    result = deepcopy(program)
    report = []
    for room in result["rooms"]:
        moved = moves.get(room["id"])
        if not moved:
            continue
        ring = _rebuild_ring(room["outer"], moved)
        original = np.asarray(room["outer"], float)
        shift = np.linalg.norm(ring - original, axis=1).max()
        limit = 2.5 * max(abs(v) for v in moved.values()) + 1e-6
        polygon = Polygon(ring, room.get("holes") or [])
        if shift > limit or not polygon.is_valid or polygon.area < 0.5 * Polygon(original).area:
            report.append(dict(room=room["id"], skipped="the moved outline is not a clean polygon", moves=moved))
            continue
        room["outer"] = ring.tolist()
        report.append(dict(room=room["id"], moves={int(k): round(v, 3) for k, v in moved.items()}))
    return result, report


# Openings


def _merge_opening(openings, new, height):
    """Add an opening to a wall, as the parts of it that no opening of the wall covers yet: existing openings keep
    their place in the list, which measurements refer to."""
    pieces = [(new["start"], new["end"])]
    for old in openings:
        if old["top"] <= new["bottom"] or new["top"] <= old["bottom"]:  # one above the other: both can stay
            continue
        rest = []
        for start, end in pieces:
            if old["end"] <= start or end <= old["start"]:
                rest.append((start, end))
                continue
            if start < old["start"]:
                rest.append((start, old["start"] - 1e-6))
            if old["end"] < end:
                rest.append((old["end"] + 1e-6, end))
        pieces = rest
    for start, end in pieces:
        if end - start > 1e-3:
            openings.append(dict(new, start=start, end=end, top=min(height, new["top"])))


def _wall_observed(a, b, start, end, top, floor, geometry, basis):
    """Whether the depth maps observe a surface over most of the stretch [start, end] of the wall from a to b, up to
    `top` above the floor."""
    probe = a + (b - a) * np.linspace(start, end, 5)[:, None]
    levels = np.linspace(0.1, max(top - 0.1, 0.2), 5)
    samples = np.array([[*p, floor + z] for p in probe for z in levels])
    _, _, surface = depth_evidence(_world(samples, basis), geometry)
    return surface.mean() > 0.5


def open_passages(program, layout, geometry, basis):
    """Copy of the program with an opening where a passage of the room layout crosses a solid wall, with a report.
    Where the depth maps observe the wall right there, the passage is wrong, not the wall, and the wall stays."""
    result = deepcopy(program)
    report = []
    solid = _solid_edges(layout)
    for room in result["rooms"]:
        if room.get("open_sky"):
            continue
        height = room["ceiling_height"] - room["floor_height"]
        by_edge = {w["edge"]: w for w in room["walls"]}
        for e in range(len(room["outer"])):
            if (room["id"], e) not in solid:
                continue
            wall = by_edge.get(e)
            if wall is None:
                wall = dict(edge=e, openings=[])
                room["walls"].append(wall)
            a, b = np.asarray(room["outer"][e], float), np.asarray(room["outer"][(e + 1) % len(room["outer"])], float)
            line = LineString([a, b])
            length = max(line.length, 1e-9)
            for passage in layout["passages"]:
                path = LineString((np.asarray(passage["path"], float) @ basis[:, :2]).tolist())
                crossing = line.intersection(path)
                if crossing.is_empty:
                    continue
                centre = line.project(crossing.representative_point()) / length
                half = passage["width"] / 2 / length
                top = min(height, passage["height"])
                start, end = max(0.0, centre - half), min(1.0, centre + half)
                if _wall_observed(a, b, start, end, top, room["floor_height"], geometry, basis):
                    report.append(
                        dict(
                            room=room["id"],
                            edge=e,
                            why="passage crosses a wall that the views observe",
                            passage=passage["id"],
                        )
                    )
                    continue
                _merge_opening(
                    wall["openings"],
                    dict(
                        start=start,
                        end=end,
                        bottom=0.0,
                        top=top,
                        reason=f"Passage {passage['id']} runs through here.",
                        evidence_frames=passage["evidence_frames"][:3],
                    ),
                    height,
                )
                report.append(
                    dict(
                        room=room["id"],
                        edge=e,
                        why="passage",
                        passage=passage["id"],
                        start=round(start, 3),
                        end=round(end, 3),
                    )
                )
    return result, report


def looked_through(room, edge, geometry, basis, *, cell=0.2, margin=0.12, min_width=0.5, min_height=0.5, min_fill=0.55):
    """Openings [start, end, bottom, top, frames] in wall `edge`: stretches of the wall that at least two views see
    past, wherever they are. `start`/`end` are fractions along the edge, `bottom`/`top` heights above the floor, and
    `frames` the views that see most through the opening."""
    a, t, length, _ = _edge(room["outer"], edge)
    floor, ceiling = room["floor_height"], room["ceiling_height"]
    height = ceiling - floor
    columns = max(int(round(length / cell)), 1)
    rows = max(int(round(height / cell)), 1)
    s = (np.arange(columns) + 0.5) / columns
    h = (np.arange(rows) + 0.5) / rows * height
    S, H = np.meshgrid(s, h, indexing="ij")
    samples = np.column_stack([(a + np.outer(S.ravel() * length, t)), floor + H.ravel()])
    through, free, surface = depth_evidence(_world(samples, basis), geometry, margin=margin)
    free = free.reshape(columns, rows)
    surface = surface.reshape(columns, rows)
    labels, count = ndimage.label(free, structure=np.ones((3, 3), bool))
    found = []
    for box in ndimage.find_objects(labels):
        c0, c1, r0, r1 = box[0].start, box[0].stop, box[1].start, box[1].stop
        width, tall = (c1 - c0) / columns * length, (r1 - r0) / rows * height
        if width < min_width or tall < min_height:
            continue
        if free[box].mean() + 0.5 * (~free[box] & ~surface[box]).mean() < min_fill:
            continue
        if r0 <= 1:
            r0 = 0  # it reaches the floor
        if rows - r1 <= 1:
            r1 = rows  # it reaches the ceiling
        seen = through.reshape(len(through), columns, rows)[:, c0:c1, r0:r1].sum((1, 2))
        found.append(
            dict(
                start=c0 / columns,
                end=c1 / columns,
                bottom=r0 / rows * height,
                top=r1 / rows * height,
                frames=[int(f) for f in np.argsort(-seen)[:3] if seen[f] > 0],
            )
        )
    return found


def walls_seen_through(program, layout, geometry, basis):
    """Proposals to open the solid walls where the views see past them."""
    solid = _solid_edges(layout)
    proposals = []
    for room in program["rooms"]:
        if room.get("open_sky"):
            continue
        for e in range(len(room["outer"])):
            if (room["id"], e) not in solid:
                continue
            for found in looked_through(room, e, geometry, basis):
                proposals.append(
                    dict(
                        kind="wall seen through",
                        room=room["id"],
                        edge=e,
                        start=round(found["start"], 3),
                        end=round(found["end"], 3),
                        bottom=round(found["bottom"], 2),
                        top=round(found["top"], 2),
                        frames=found["frames"] or room["evidence_frames"][:1],
                    )
                )
    return proposals


# Building parts


def _upright_box(points, up, height):
    """A level polygon as the upright box around it (world frame), `height` tall."""
    basis = np.column_stack([np.array([1.0, 0, 0]) - up * up[0], np.cross(up, np.array([1.0, 0, 0]) - up * up[0]), up])
    basis[:, 0] /= np.linalg.norm(basis[:, 0])
    basis[:, 1] /= np.linalg.norm(basis[:, 1])
    xy = np.asarray(points, float) @ basis[:, :2]
    yaw = footprint_yaw(xy) or 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    R = basis @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    local = np.asarray(points, float) @ R
    lo, hi = local.min(0), local.max(0)
    bottom = float(hi[2]) if hi[2] - lo[2] < 1e-6 else float(lo[2])
    centre = R @ np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, bottom + height / 2])
    return dict(
        translation=centre.tolist(),
        rotation=matrix_quaternion(R),
        scale=[float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(height)],
    )


def _surface_seen_through(structure, geometry):
    """Whether the views see through a surface given by its corner points: it hangs in free space and no view observes
    a surface there."""
    s = np.linspace(0.1, 0.9, 4)
    corners = np.asarray(structure["points"], float)
    samples = np.array(
        [corners[0] + (corners[1] - corners[0]) * a + (corners[-1] - corners[0]) * b for a in s for b in s]
    )
    _, free, surface = depth_evidence(samples, geometry)
    return free.mean() > 0.6 and surface.mean() < 0.1


def _fit_solid_part(structure, u, v, up, geometry):
    """A column or a pier against the views. Returns (verdict, share of it that the views see through): "kept" as it
    is, "cut back" to its solid part (the structure is changed in place), or "dropped" because even the solid part
    holds an input camera or is seen through."""
    centres = np.asarray(geometry["c2w"], float)[:, :3, 3]
    box = dict(id=structure["id"], **_upright_box(structure["points"], up, structure["depth"]))
    share = seen_through([box], geometry)[structure["id"]]["share"]
    local = (centres - np.asarray(box["translation"], float)) @ box_rotation(box)
    holds = (np.abs(local) <= np.asarray(box["scale"], float) / 2).all(1)
    blot = bool(blocking_views([box], geometry, min_share=0.5))
    if share < 0.25 and not holds.any() and not blot:
        return "kept", share
    cut = carved(box, geometry, up, free_cost=1.0) if blot else carved(box, geometry, up)
    if cut is not None:
        local = (centres - np.asarray(cut["translation"], float)) @ box_rotation(cut)
        box.update(cut)
        holds = (np.abs(local) <= np.asarray(box["scale"], float) / 2).all(1)
        share = seen_through([box], geometry)[structure["id"]]["share"]
    if holds.any() or share >= 0.6:
        return "dropped", share
    if cut is None:
        return "kept", share
    corners = box_corners(box)
    bottom = corners[np.argsort(corners @ up)[:4]]
    middle = bottom.mean(0)
    angle = np.arctan2((bottom - middle) @ v, (bottom - middle) @ u)
    structure.update(points=bottom[np.argsort(angle)].tolist(), depth=float(np.ptp(corners @ up)))
    return "cut back", share


def fit_structures(program, geometry, basis):
    """Copy of the program whose building parts agree with the depth maps, with a report. A column or a pier that the
    views see past, or that holds an input camera, is cut back to its solid part or dropped; a sloping surface that
    hangs in space the views see through is dropped. What is dropped is recorded with the omissions of the program."""
    up = basis[:, 2]
    result = deepcopy(program)
    keep = []
    report = []

    def drop(structure, why, **measured):
        report.append(dict(structure=structure["id"], action="dropped", why=why, **measured))
        result["omissions"].append(dict(source_ids=structure["source_ids"], reason=why[0].upper() + why[1:] + "."))

    for structure in result.get("structures", []):
        _, u, v, normal, _, _ = structure_plane(structure, up)
        if abs(normal @ up) <= 0.999:  # not level: a surface, upright or sloping
            if _surface_seen_through(structure, geometry) and abs(normal @ up) > 0.2:
                drop(structure, "the views see through this surface")
            else:
                keep.append(structure)
            continue
        verdict, share = _fit_solid_part(structure, u, v, up, geometry)
        if verdict == "dropped":
            drop(structure, "it holds an input camera or the views see through it", seen_through=round(share, 2))
            continue
        if verdict == "cut back":
            report.append(dict(structure=structure["id"], action="cut back", seen_through=round(share, 2)))
        keep.append(structure)
    if "structures" in result:
        result["structures"] = keep
    return result, report


# Proposals about floors


def _free_regions(room, height, holes, geometry, basis, cell, min_area):
    """Connected regions of a room's floor or ceiling (the outline without `holes`, at `height`) that the views see
    through and where no view observes a surface, each at least `min_area` large."""
    outline = Polygon(room["outer"], holes)
    if not outline.is_valid or outline.is_empty:
        return []
    lo, hi = np.asarray(outline.bounds[:2]), np.asarray(outline.bounds[2:])
    shape = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    if shape.max() > 200:
        return []
    X, Y = np.meshgrid(
        lo[0] + (np.arange(shape[0]) + 0.5) * cell, lo[1] + (np.arange(shape[1]) + 0.5) * cell, indexing="ij"
    )
    inside = contains_xy(outline, X.ravel(), Y.ravel())
    if not inside.any():
        return []
    world = np.column_stack([X.ravel()[inside], Y.ravel()[inside]]) @ basis[:, :2].T + basis[:, 2] * height
    _, free, surface = depth_evidence(world, geometry)
    mask = np.zeros(X.size, bool)
    mask[np.flatnonzero(inside)[free & ~surface]] = True
    labels, count = ndimage.label(mask.reshape(shape))
    regions = []
    for k in range(1, count + 1):
        cells = np.argwhere(labels == k)
        if len(cells) * cell**2 < min_area:
            continue
        regions.append(_cells_polygon(cells, lo, cell))
    return regions


def floors_seen_through(program, geometry, basis, *, cell=0.25, min_area=0.5):
    """Proposals of holes in floors and ceilings that the views see through: the well of a gallery, a stairwell, a
    dome above a ceiling. A floor at the lowest level of the scene has nothing below it and stays whole."""
    rooms = [r for r in program["rooms"] if not r.get("open_sky")]
    if not rooms:
        return []
    lowest = min(r["floor_height"] for r in rooms)
    proposals = []
    for room in rooms:
        for key, height, name in (
            ("holes", room["floor_height"], "floor"),
            ("ceiling_holes", room["ceiling_height"], "ceiling"),
        ):
            if name == "floor" and room["floor_height"] <= lowest + 0.1:
                continue
            holes = list(room[key])  # the proposed holes join them, so that two proposals do not overlap
            for region in _free_regions(room, height, holes, geometry, basis, cell, min_area):
                inner = region.intersection(Polygon(room["outer"]).buffer(-0.08))
                inner = inner.difference(unary_union([Polygon(h).buffer(0.08) for h in holes])) if holes else inner
                if inner.is_empty:
                    continue
                if inner.geom_type != "Polygon":
                    inner = max(inner.geoms, key=lambda g: g.area)
                if inner.area < min_area:
                    continue
                ring = _simple_ring(inner, most=12)
                if ring is None:
                    continue
                holes.append(ring.tolist())
                proposals.append(
                    dict(
                        kind="floor or ceiling seen through",
                        room=room["id"],
                        surface=name,
                        area=round(float(inner.area), 1),
                    )
                )
    return proposals


def _observed_floor_regions(floor, known, cell, min_area):
    """Connected regions of observed floor points (u, v) outside the `known` floors, each at least `min_area` large."""
    lo = floor.min(0) - cell
    shape = tuple(np.ceil((floor.max(0) + cell - lo) / cell).astype(int))
    if max(shape) > 600:
        return []
    counts = np.zeros(shape, int)
    np.add.at(counts, tuple(((floor - lo) / cell).astype(int).T), 1)
    x = lo[0] + (np.arange(shape[0]) + 0.5) * cell
    y = lo[1] + (np.arange(shape[1]) + 0.5) * cell
    X, Y = np.meshgrid(x, y, indexing="ij")
    inside = contains_xy(known.buffer(cell / 2), X.ravel(), Y.ravel()).reshape(shape)
    labels, count = ndimage.label(
        ndimage.binary_closing(counts >= 2, iterations=1) & ~inside, structure=np.ones((3, 3), bool)
    )
    regions = []
    for k in range(1, count + 1):
        cells = np.argwhere(labels == k)
        if len(cells) * cell**2 < min_area:
            continue
        region = _cells_polygon(cells, lo, cell)
        if region.geom_type != "Polygon":
            region = max(region.geoms, key=lambda g: g.area)
        regions.append(region)
    return regions


def _room_opening_onto(rooms, region, reach):
    """The first of `rooms` (nearest first) within `reach` of a region that has an opening down to the floor within
    `reach` of it, or None."""
    for room in rooms:
        if floor_polygon(room).distance(region) > reach:
            return None
        ring = np.asarray(room["outer"], float)
        for wall in room["walls"]:
            a, b = ring[wall["edge"]], ring[(wall["edge"] + 1) % len(ring)]
            for o in wall["openings"]:
                if (
                    o["bottom"] < 0.3
                    and LineString([a + (b - a) * o["start"], a + (b - a) * o["end"]]).distance(region) < reach
                ):
                    return room
    return None


def floor_beyond_rooms(state, geometry, basis, *, cell=0.25, tolerance=0.12, min_area=1.0):
    """Proposals where floor is observed outside the rooms: next to a room that is only partly known, which could
    reach that far, or through an opening of a room, where another space begins.

    The regions are taken one after the other as if each proposal were accepted: an extended room has its new
    outline, and a new space is a partly known room that later regions can extend. Scenes under the open sky have no
    rooms to extend."""
    program = state["program"]
    rooms = [deepcopy(r) for r in program["rooms"] if not r.get("open_sky")]
    if not rooms:
        return []
    coverage = {s["id"]: s.get("coverage") for s in state["understanding"]["spaces"]}
    taken = {x["id"] for key in ("rooms", "objects", "structures") for x in program.get(key, [])}
    uvh = _upright(observed_points(geometry, stride=4), basis)
    proposals = []
    added = 0
    for level in sorted({round(float(r["floor_height"]), 2) for r in rooms}):
        here = [r for r in rooms if abs(r["floor_height"] - level) < 0.02]
        floor = uvh[np.abs(uvh[:, 2] - level) < tolerance][:, :2]
        if len(floor) < 50:
            continue
        known = unary_union([floor_polygon(r) for r in here])
        for region in _observed_floor_regions(floor, known, cell, min_area):
            near = sorted(here, key=lambda r: floor_polygon(r).distance(region))
            partial = next(
                (
                    r
                    for r in near
                    if coverage.get(r["id"]) == "partial" and floor_polygon(r).distance(region) < 2 * cell
                ),
                None,
            )
            if partial is not None:
                joined = unary_union([floor_polygon(partial), region]).buffer(cell).buffer(-cell)
                if joined.geom_type != "Polygon":
                    joined = max(joined.geoms, key=lambda g: g.intersection(floor_polygon(partial)).area)
                ring = _simple_ring(joined)
                if ring is None or not Polygon(ring).is_valid:
                    continue
                partial.update(outer=ring.tolist(), walls=[])  # the openings of the old outline go with it
                proposals.append(
                    dict(kind="floor observed beyond the room", room=partial["id"], area=round(float(region.area), 1))
                )
                continue
            door = _room_opening_onto(near, region, 2 * cell)
            if door is None:
                continue
            ring = _simple_ring(region.buffer(cell).buffer(-cell))
            if ring is None:
                continue
            added += 1
            while f"annex_{added}" in taken:
                added += 1
            annex = dict(
                id=f"annex_{added}", floor_height=door["floor_height"], outer=ring.tolist(), holes=[], walls=[]
            )
            rooms.append(annex)
            here.append(annex)
            coverage[annex["id"]] = "partial"
            proposals.append(
                dict(kind="floor observed through an opening", room=door["id"], area=round(float(region.area), 1))
            )
    return proposals


def fit_to_depth(state, geometry, scene_frame):
    """The enclosing surfaces against the depth maps. Measured corrections are applied: floors and ceilings at their
    observed levels, walls on their surfaces, openings where a passage of the room layout crosses a wall, building
    parts cut back. Changes of the topology are only proposed, for the agent to judge from the views: walls and floors
    the views seem to see through, and floor observed beyond the rooms. Returns the new state and a report with the
    proposals."""
    basis = world_basis(scene_frame)
    uvh = _upright(observed_points(geometry), basis)
    layout = state["contract"]
    program, levels = fit_levels(state["program"], uvh)
    program, moved = fit_walls(program, layout, uvh)
    program, openings = open_passages(program, layout, geometry, basis)
    program, parts = fit_structures(program, geometry, basis)
    fitted = {**state, "program": program}
    proposals = (
        walls_seen_through(program, layout, geometry, basis)
        + floors_seen_through(program, geometry, basis)
        + floor_beyond_rooms(fitted, geometry, basis)
    )
    return fitted, dict(
        levels=levels,
        moved=moved,
        openings=openings,
        structures=parts,
        proposals=proposals,
        note="Measured corrections applied; proposals are for the agent to judge from the photographs.",
    )
