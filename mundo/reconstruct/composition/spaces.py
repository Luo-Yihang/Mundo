"""The agent's description of the spaces of a scene, and the checks of a scene against it.

The understanding names the spaces of the scene (rooms, corridors, open ground) and the connections between them. The
room layout (the `spatial_contract` of an answer) says of every room edge whether it is a solid wall, open, glass or
unknown, gives a walkable path for every connection, and may mark corners of wall openings in the views. This module
holds both schemas and validates the answers, measures the 3D point behind a pixel the agent asks about, and checks a
compiled scene: a passage lies on a floor and is free of geometry, marked opening corners project onto their opening,
and a glass edge has a glass object. Nothing is fitted here.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from ..io import read_json, write_json
from .collision import convex_piece, convex_pieces, penetration
from .program import array_of, check_schema, record_of, world_basis

APERTURE_PIXEL_TOLERANCE = 12.0  # a marked opening corner may lie this far from the projected corner, in pixels
CONTACT_TOLERANCE = 0.001  # a passage may enter geometry by this fraction of its smaller clearance: contact, not a hit
DEPTH_TOLERANCE = 0.08  # two depths agree when they differ by less than this fraction

TEXT = {"type": "string"}
NUM = {"type": "number"}
FRAMES = array_of({"type": "integer"})
XY = {"type": "array", "items": NUM, "minItems": 2, "maxItems": 2}
XYZ = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}
# Pixels whose 3D point the agent asks for.
QUERIES = array_of(
    record_of(
        dict(
            id=TEXT,
            frame={"type": "integer"},
            uv={
                **XY,
                "items": {"type": "number", "minimum": 0, "maximum": 1},
                "description": "Normalized original image coordinates, not integer pixel indices.",
            },
            purpose=TEXT,
        )
    )
)
UNDERSTANDING_SCHEMA = record_of(
    dict(
        scene_summary=TEXT,
        spaces=array_of(
            record_of(
                dict(
                    id=TEXT,
                    function=TEXT,
                    coverage={
                        "type": "string",
                        "enum": ["bounded", "partial"],
                        "description": "bounded: room extent is broadly known; partial: only a visible fragment, unknown continuation must remain open.",
                    },
                    evidence_frames=FRAMES,
                    reason=TEXT,
                )
            )
        ),
        connections=array_of(
            record_of(dict(id=TEXT, from_space=TEXT, to_space=TEXT, evidence_frames=FRAMES, reason=TEXT))
        ),
        distinctions=array_of(TEXT),
        uncertainties=array_of(TEXT),
        geometry_queries=QUERIES,
    )
)
# The room layout: one boundary per room edge, one passage per connection of the understanding, and corners of wall
# openings marked in the views.
LAYOUT_SCHEMA = record_of(
    dict(
        boundaries=array_of(
            record_of(
                dict(
                    room_id=TEXT,
                    edge={"type": "integer"},
                    kind={"type": "string", "enum": ["solid", "open", "unknown", "glass"]},
                    evidence={"type": "string", "enum": ["observed", "inferred"]},
                    evidence_frames=FRAMES,
                    reason=TEXT,
                )
            )
        ),
        passages=array_of(
            record_of(
                dict(
                    id=TEXT,
                    from_space=TEXT,
                    to_space=TEXT,
                    path=array_of(XYZ),
                    width=NUM,
                    height=NUM,
                    evidence_frames=FRAMES,
                    reason=TEXT,
                )
            )
        ),
        apertures=array_of(
            record_of(
                dict(
                    id=TEXT,
                    room_id=TEXT,
                    edge={"type": "integer"},
                    opening_index={"type": "integer"},
                    observations=array_of(
                        record_of(
                            dict(
                                frame={"type": "integer"},
                                corner={
                                    "type": "string",
                                    "enum": ["start_bottom", "end_bottom", "start_top", "end_top"],
                                },
                                uv=XY,
                            )
                        )
                    ),
                    reason=TEXT,
                )
            )
        ),
    )
)


def _frames(values, n, *, allow_empty=False):
    """ValueError unless `values` are indices of the `n` views (and there is at least one)."""
    if (not values and not allow_empty) or any(type(f) is not int or not 0 <= f < n for f in values):
        raise ValueError("Spatial evidence needs valid input frame indices")


def validate_understanding(understanding, n):
    """Check the agent's understanding of a scene with `n` views: at least one space, unique space IDs, and
    connections that join two different spaces."""
    check_schema(understanding, UNDERSTANDING_SCHEMA)
    ids = [s["id"] for s in understanding["spaces"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(
            "Unique semantic space IDs required: describe at least one space (open ground is a space too) and give each space one room with the same ID"
        )
    connections = set()
    for s in understanding["spaces"]:
        _frames(s["evidence_frames"], n)
    for c in understanding["connections"]:
        _frames(c["evidence_frames"], n)
        if (
            c["id"] in connections
            or c["from_space"] not in ids
            or c["to_space"] not in ids
            or c["from_space"] == c["to_space"]
        ):
            raise ValueError("Invalid semantic connection")
        connections.add(c["id"])


def apply_layout(program, layout, n, understanding):
    """The program with walls only on the room edges that the room layout declares solid, after checking the layout
    against the program and the understanding of a scene with `n` views.

    An unknown edge stays without a wall: a floor that is completed is no evidence of a wall around it. Glass is not a
    wall either, it needs an object of its own.
    """
    check_schema(layout, LAYOUT_SCHEMA)
    rooms = {r["id"] for r in program["rooms"]}
    if rooms != {s["id"] for s in understanding["spaces"]}:
        raise ValueError(
            "Room IDs must equal understood physical/functional space IDs; revise understanding explicitly for topology changes"
            f" (rooms {sorted(rooms)}, spaces {sorted(s['id'] for s in understanding['spaces'])}: every space needs one room with the same ID)"
        )
    result = _with_solid_walls(program, layout["boundaries"], n)
    _validate_partial_spaces(understanding["spaces"], layout["boundaries"])
    _validate_passages(layout["passages"], understanding["connections"], n)
    _validate_apertures(layout["apertures"], result["rooms"], n)
    return result


def _with_solid_walls(program, boundaries, n):
    """A copy of the program whose rooms keep the walls of their solid edges only. Every room edge needs exactly one
    boundary; a solid edge without a wall in the program gets one without openings."""
    rooms = {r["id"]: r for r in program["rooms"]}
    expected = {(r["id"], e) for r in rooms.values() for e in range(len(r["outer"]))}
    seen = set()
    result = deepcopy(program)
    walls = {r["id"]: r for r in result["rooms"]}
    for r in walls.values():
        r["walls"] = []
    for b in boundaries:
        key = (b["room_id"], b["edge"])
        _frames(b["evidence_frames"], n, allow_empty=b["evidence"] == "inferred")
        if key not in expected or key in seen or not b["reason"].strip():
            raise ValueError(
                f"Every room edge needs exactly one justified boundary classification; invalid/duplicate edge: {key}"
            )
        seen.add(key)
        if b["kind"] == "solid":
            wall = next((w for w in rooms[b["room_id"]]["walls"] if w["edge"] == b["edge"]), None)
            walls[b["room_id"]]["walls"].append(deepcopy(wall or dict(edge=b["edge"], openings=[])))
    if seen != expected:
        raise ValueError("Missing explicit boundary classifications: " + str(sorted(expected - seen)))
    return result


def _validate_partial_spaces(spaces, boundaries):
    """A space seen only in part keeps an unknown edge and gets no solid edge that no view shows."""
    for space in spaces:
        if space.get("coverage") != "partial":
            continue
        own = [b for b in boundaries if b["room_id"] == space["id"]]
        if not any(b["kind"] == "unknown" for b in own):
            raise ValueError(f"Partial space {space['id']} must retain an unknown frontier, not a fabricated enclosure")
        if any(b["kind"] == "solid" and b["evidence"] == "inferred" for b in own):
            raise ValueError(
                f"Partial space {space['id']}: do not invent solid end caps; retain observed wall planes and unknown continuation"
            )


def _validate_passages(passages, connections, n):
    """Exactly one passage per connection of the understanding, between the same spaces, with a path and a clearance.
    Whether its ends lie in those spaces is checked on the compiled scene."""
    required = {c["id"]: c for c in connections}
    if len({p["id"] for p in passages}) != len(passages) or {p["id"] for p in passages} != set(required):
        raise ValueError(
            "Every understood connection must retain a protected passage; cannot delete failed constraints"
        )
    for p in passages:
        c = required[p["id"]]
        _frames(p["evidence_frames"], n)
        if (p["from_space"], p["to_space"]) != (c["from_space"], c["to_space"]):
            raise ValueError("Connection identity changed")
        if len(p["path"]) < 2 or any(len(v) != 3 for v in p["path"]) or p["width"] <= 0 or p["height"] <= 0:
            raise ValueError("Passage requires finite positive clearance and at least two XYZ points")


def _validate_apertures(apertures, rooms, n):
    """Every aperture names a different opening of a solid wall, and marks its corners in the views."""
    rooms = {r["id"]: r for r in rooms}
    seen = set()
    for a in apertures:
        key = (a["room_id"], a["edge"], a["opening_index"])
        if key in seen:
            raise ValueError("Duplicate aperture measurement")
        seen.add(key)
        r = rooms.get(a["room_id"])
        w = next((w for w in r["walls"] if w["edge"] == a["edge"]), None) if r else None
        if w is None or not 0 <= a["opening_index"] < len(w["openings"]):
            raise ValueError("Aperture points at absent solid-wall opening")
        for obs in a["observations"]:
            _frames([obs["frame"]], n)
            if len(obs["uv"]) != 2 or not all(0 <= v <= 1 for v in obs["uv"]):
                raise ValueError("Aperture observations are normalized original-image pixels")


def measure_pixels(queries, geometry, manifest, output):
    """Answer the agent's pixel queries: for each, the 3D point behind the pixel, its projection into every view, and
    a crop of the view around the pixel. Returns (records, crop image paths)."""
    check_schema(queries, QUERIES)
    if len(queries) > 32 or len({q["id"] for q in queries}) != len(queries):
        raise ValueError("At most 32 uniquely named queries per call")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    image_paths = read_json(manifest)["image_paths"]
    results, images = [], []
    for index, q in enumerate(queries):
        _frames([q["frame"]], len(geometry["depth"]))
        if len(q["uv"]) != 2 or not all(0 <= v <= 1 for v in q["uv"]):
            raise ValueError("Probe uv must be normalized original RGB coordinates")
        results.append(_measure_pixel(q, geometry))
        images.append(
            _pixel_crop(q, Path(manifest).parent / image_paths[q["frame"]], output / f"probe_{index:02d}.jpg")
        )
    write_json(output / "results.json", results)
    return results, images


def _measure_pixel(query, geometry):
    """The 3D point behind a pixel, from the median depth of the 5 x 5 patch around it, and where the other views see
    that point. A patch without valid depth gives no point; a patch across a depth edge gives one marked unreliable."""
    f = query["frame"]
    d = geometry["depth"][f]
    h, w = d.shape
    u, v = query["uv"]
    x, y = int(round(u * (w - 1))), int(round(v * (h - 1)))
    y0, y1 = max(0, y - 2), min(h, y + 3)
    x0, x1 = max(0, x - 2), min(w, x + 3)
    patch = d[y0:y1, x0:x1]
    valid = geometry["valid"][f, y0:y1, x0:x1] & np.isfinite(patch) & (patch > 0)
    values = patch[valid]
    record = dict(query=query, valid_count=int(valid.sum()), xyz=None, reprojections=[])
    if not len(values):
        record["reliable"] = False
        return record
    z = float(np.median(values))
    spread = float(np.ptp(np.percentile(values, [10, 90])))
    ray = np.linalg.inv(geometry["K"][f]) @ np.array([x, y, 1.0])
    xyz = geometry["c2w"][f, :3, :3] @ (ray * (z / ray[2])) + geometry["c2w"][f, :3, 3]
    record.update(
        depth=z,
        depth_spread=spread,
        reliable=bool(valid.sum() >= 9 and spread < DEPTH_TOLERANCE * z),
        xyz=xyz.tolist(),
    )
    for j, pose in enumerate(geometry["c2w"]):
        cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
        if cam[2] <= 0:
            continue
        pixel = geometry["K"][j] @ cam
        pixel = pixel[:2] / pixel[2]
        if 0 <= pixel[0] < w and 0 <= pixel[1] < h:
            xx, yy = np.rint(pixel).astype(int)
            xx = min(w - 1, xx)
            yy = min(h - 1, yy)
            observed = float(geometry["depth"][j, yy, xx])
            ok = bool(geometry["valid"][j, yy, xx] and np.isfinite(observed) and observed > 0)
            record["reprojections"].append(
                dict(
                    frame=j,
                    uv=(pixel / [w - 1, h - 1]).tolist(),
                    predicted_depth=float(cam[2]),
                    observed_depth=observed if ok else None,
                    visible_depth_consistent=bool(ok and abs(cam[2] - observed) < DEPTH_TOLERANCE * observed),
                )
            )
    return record


def _pixel_crop(query, image_path, path):
    """Save the surroundings of a queried pixel, enlarged, with the pixel circled and the query named above."""
    u, v = query["uv"]
    im = Image.open(image_path).convert("RGB")
    px = int(u * (im.width - 1))
    py = int(v * (im.height - 1))
    draw = ImageDraw.Draw(im)
    draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline="#ff2255", width=2)
    crop = im.crop((max(0, px - 100), max(0, py - 90), min(im.width, px + 101), min(im.height, py + 91)))
    canvas = Image.new("RGB", (410, 390), "white")
    crop.thumbnail((400, 350))
    canvas.paste(
        crop.resize((crop.width * min(2, 400 // crop.width), crop.height * min(2, 350 // crop.height))), (5, 30)
    )
    ImageDraw.Draw(canvas).text((5, 5), f"{query['id']} frame {query['frame']} uv {u:.3f},{v:.3f}", fill="black")
    canvas.save(path)
    return path


def floor_polygon(room):
    """Floor of a room as a polygon that unions can take: a ring that is not valid as given (a hole touching or crossing
    the outline, a repeated vertex) is repaired and snapped to a fine grid instead of breaking the diagnostics."""
    polygon = Polygon(room["outer"], room["holes"])
    return polygon if polygon.is_valid else shapely.set_precision(shapely.make_valid(polygon), 1e-6)


def check_layout(scene, layout, geometry):
    """Check a compiled scene against its room layout: every passage lies on a floor, ends in its spaces and is free of
    geometry; the marked corners of an opening project near the corners of the opening; a glass edge has a glass
    object."""
    basis = world_basis(scene["scene_frame"])
    rooms = {r["id"]: r for r in scene["world_program"]["rooms"]}
    blockers = [
        (o["id"], convex_pieces(o))
        for o in scene["objects"]
        if o["category"] not in ("floor", "ceiling", "window", "mirror")
    ]
    passage_failures, segments = _check_passages(scene, layout["passages"], rooms, basis, blockers)
    apertures, unmeasured, aperture_failures = _check_apertures(layout["apertures"], rooms, basis, geometry)
    failures = [*passage_failures, *aperture_failures, *_missing_glass(scene, layout["boundaries"], rooms, basis)]
    return dict(
        passed=not failures,
        failures=failures,
        passages=segments,
        apertures=apertures,
        unmeasured_apertures=unmeasured,
        pixel_tolerance=APERTURE_PIXEL_TOLERANCE,
        clearance_relative_contact_tolerance=CONTACT_TOLERANCE,
        limitations="agent annotations and estimated poses/depth are fallible; not ground-truth accuracy. Glass silhouette and semantics still require visual review.",
    )


def _check_passages(scene, passages, rooms, basis, blockers):
    """(failures, checked segments) of the passages: the swept footprint lies on the floors, both ends lie in their
    spaces, and no segment of the path runs into geometry."""
    if not passages:
        return [], []
    up = basis[:, 2]
    by_id = {o["id"]: o for o in scene["objects"]}
    floors = unary_union([floor_polygon(r) for r in rooms.values()])
    failures, segments = [], []
    for p in passages:
        footprint = LineString(np.asarray(p["path"]) @ basis[:, :2]).buffer(p["width"] / 2, cap_style=2)
        if not floors.buffer(1e-6).covers(footprint):
            failures.append(dict(kind="passage_without_floor", id=p["id"]))
        for end, rid in ((p["path"][0], p["from_space"]), (p["path"][-1], p["to_space"])):
            uv = np.asarray(end) @ basis[:, :2]
            if not floor_polygon(rooms[rid]).buffer(1e-6).covers(Point(uv)):
                failures.append(dict(kind="passage_endpoint_outside_space", id=p["id"], space=rid))
        for a, b in zip(p["path"], p["path"][1:]):
            hits = _segment_blockers(a, b, p["width"], p["height"], up, blockers)
            if hits:
                failures.append(
                    dict(
                        kind="blocked_passage",
                        id=p["id"],
                        blocking_objects=hits,
                        blocking_details=[
                            dict(
                                object_id=oid,
                                category=by_id[oid]["category"],
                                center=by_id[oid]["translation"],
                                source_edges=by_id[oid]
                                .get("layout_surface", {})
                                .get("provenance", {})
                                .get("source_edges", []),
                            )
                            for oid in hits
                        ],
                    )
                )
            segments.append(dict(id=p["id"], start=a, end=b, width=p["width"], height=p["height"], blockers=hits))
    return failures, segments


def _segment_blockers(a, b, width, height, up, blockers):
    """IDs of the objects that the volume swept along a path segment runs into: a box `width` wide and `height` high
    standing on the segment from a to b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    delta = b - a
    horizontal = delta - up * (delta @ up)
    length = np.linalg.norm(horizontal)
    if length < 1e-8:
        return []
    side = np.cross(up, horizontal / length) * width / 2
    vertices = np.array([p + s * side + t * up * height for p in (a, b) for s in (-1, 1) for t in (0, 1)])
    volume = convex_piece(vertices)
    # A passage through an opening touches the faces of the opening: only a deeper overlap blocks it.
    tolerance = max(1e-8, CONTACT_TOLERANCE * min(width, height))
    return [oid for oid, pieces in blockers if any(penetration(volume, part, tolerance) for part in pieces)]


def _check_apertures(apertures, rooms, basis, geometry):
    """(per-aperture results, openings without enough marked corners, failures). An opening counts as measured when
    its corners are marked in two views or more, three corners or more, on both sides, at the bottom and at the top."""
    up = basis[:, 2]
    h, w = geometry["depth"].shape[1:]
    results, unmeasured, failures = [], [], []
    measured = set()
    for a in apertures:
        r = rooms[a["room_id"]]
        wall = next(v for v in r["walls"] if v["edge"] == a["edge"])
        o = wall["openings"][a["opening_index"]]
        start = np.array(r["outer"][a["edge"]])
        end = np.array(r["outer"][(a["edge"] + 1) % len(r["outer"])])
        errors = []
        views = set()
        corners = set()
        for obs in a["observations"]:
            side, level = obs["corner"].split("_")
            uv = start + (end - start) * o[side]
            xyz = basis[:, :2] @ uv + up * (r["floor_height"] + o[level])
            f = obs["frame"]
            pose = geometry["c2w"][f]
            cam = (xyz - pose[:3, 3]) @ pose[:3, :3]
            pix = geometry["K"][f] @ cam
            error = (
                float(np.linalg.norm(pix[:2] / pix[2] - np.array(obs["uv"]) * [w - 1, h - 1])) if cam[2] > 0 else None
            )
            errors.append(dict(frame=f, corner=obs["corner"], pixel_error=error))
            views.add(f)
            corners.add(obs["corner"])
        supported = (
            len(views) >= 2
            and len(corners) >= 3
            and any(c.startswith("start") for c in corners)
            and any(c.startswith("end") for c in corners)
            and any(c.endswith("bottom") for c in corners)
            and any(c.endswith("top") for c in corners)
        )
        good = supported and all(
            e["pixel_error"] is not None and e["pixel_error"] <= APERTURE_PIXEL_TOLERANCE for e in errors
        )
        results.append(dict(id=a["id"], passed=good, sufficient_evidence=supported, errors=errors))
        if supported and not good:
            failures.append(dict(kind="aperture_alignment", id=a["id"]))
        if not supported:
            unmeasured.append(a["id"])
        measured.add((a["room_id"], a["edge"], a["opening_index"]))
    for r in rooms.values():
        for wall in r["walls"]:
            for i, o in enumerate(wall["openings"]):
                if (r["id"], wall["edge"], i) not in measured:
                    unmeasured.append(dict(room_id=r["id"], edge=wall["edge"], opening_index=i))
    return results, unmeasured, failures


def _missing_glass(scene, boundaries, rooms, basis):
    """Failures for glass edges without a glass panel or glass door within a wall thickness of the edge."""
    failures = []
    for boundary in boundaries:
        if boundary["kind"] != "glass":
            continue
        r = rooms[boundary["room_id"]]
        e = boundary["edge"]
        a = np.array(r["outer"][e])
        b = np.array(r["outer"][(e + 1) % len(r["outer"])])
        line = LineString([a, b])
        glass = [
            o
            for o in scene["objects"]
            if o["category"] in ("glass_panel", "glass_door")
            and line.distance(Point(np.asarray(o["translation"]) @ basis[:, :2])) < r["thickness"]
        ]
        if not glass:
            failures.append(dict(kind="missing_glass_geometry", room_id=r["id"], edge=e))
    return failures
