"""The scene the agent writes, and its compilation into the scene program.

The agent describes a scene as rooms (a floor outline with heights, walls on its edges, openings in the walls), objects
(one oriented box each, optionally resting on a support or turned parallel to another object) and structures (flat
polygons with a depth, for building parts that a room outline does not describe). This module holds the JSON schema of
that description, validates an answer against it, and compiles it: a box per object, and for the rooms the enclosing
surfaces (floor, ceiling or open ground, walls with their openings).

Room outlines are XY in the first two columns of `world_basis`, heights are measured along its third column (up). The
start and end of a wall opening are fractions along its room edge, its bottom and top are heights above the room floor.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ...program.mesh import matrix_quaternion, rotation_matrix
from ...program.schema import safe_id, validate_box, validate_scene
from ...program.surface import _polygon_union
from ..geometry.transforms import upright_basis


def record_of(properties):
    """Schema of an object with exactly these properties, all required."""
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def array_of(items):
    """Schema of a list of `items`."""
    return {"type": "array", "items": items}


_NUMBER = {"type": "number"}
_TEXT = {"type": "string"}
_VECTOR = array_of(_NUMBER)
_XYZ = {"type": "array", "items": _NUMBER, "minItems": 3, "maxItems": 3}
_QUAT = {
    "type": "array",
    "items": _NUMBER,
    "minItems": 4,
    "maxItems": 4,
    "description": "Unit quaternion in wxyz order.",
}
_RING = array_of(_VECTOR)
_FRAMES = array_of({"type": "integer"})
_NULL_TEXT = {"type": ["string", "null"]}
_OPENING = record_of(
    dict(start=_NUMBER, end=_NUMBER, bottom=_NUMBER, top=_NUMBER, reason=_TEXT, evidence_frames=_FRAMES)
)
_ROOM = record_of(
    dict(
        id=_TEXT,
        label=_TEXT,
        floor_height=_NUMBER,
        ceiling_height=_NUMBER,
        outer=_RING,
        holes=array_of(_RING),
        ceiling_holes=array_of(_RING),
        thickness=_NUMBER,
        walls=array_of(record_of(dict(edge={"type": "integer"}, openings=array_of(_OPENING)))),
        evidence_frames=_FRAMES,
        reason=_TEXT,
    )
)
_OBJECT = record_of(
    dict(
        id=_TEXT,
        label=_TEXT,
        category=_TEXT,
        source_ids={
            "type": "array",
            "items": _TEXT,
            "minItems": 1,
            "description": "Nonempty for EVERY object, including child components. Children can repeat parent source IDs when parent_id explicitly links their identity.",
        },
        extent_scope={"type": "string", "enum": ["whole", "main_body", "clutter_group"]},
        box=record_of(dict(translation=_XYZ, rotation=_QUAT, scale=_XYZ)),
        orientation_mode={"type": "string", "enum": ["upright", "free"]},
        parent_id=_NULL_TEXT,
        evidence_views=array_of(
            record_of(
                dict(
                    frame={"type": "integer"},
                    bbox={
                        "type": "array",
                        "items": {"type": "number", "minimum": 0, "maximum": 1},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Normalized xyxy [xmin,ymin,xmax,ymax] in [0,1] relative to original input frame, NOT pixels or contact sheet.",
                    },
                )
            )
        ),
        support=record_of(dict(target=_NULL_TEXT)),
        yaw_relation={"anyOf": [record_of(dict(target=_TEXT, offset=_NUMBER)), {"type": "null"}]},
        reason=_TEXT,
    )
)
# A part of the building that a room outline does not describe: a column, a pier, a stair flight, a sloping surface.
_STRUCTURE = record_of(
    dict(
        id=_TEXT,
        label=_TEXT,
        surface={"type": "string", "enum": ["wall", "floor", "ceiling"]},
        source_ids=array_of(_TEXT),
        points={
            "type": "array",
            "items": _XYZ,
            "minItems": 3,
            "description": "One flat polygon in world XYZ. Level: the footprint at the bottom of the part. Sloping: the surface itself (for a stair flight, the plane through its step edges).",
        },
        depth={
            "type": "number",
            "description": "A level polygon rises by this much (the height of a column). A sloping polygon has this thickness below its surface; an upright one is this thick.",
        },
        evidence_frames=_FRAMES,
        reason=_TEXT,
    )
)
PROGRAM_SCHEMA = record_of(
    dict(
        schema_version={"type": "integer", "enum": [1]},
        rooms=array_of(_ROOM),
        objects=array_of(_OBJECT),
        structures=array_of(_STRUCTURE),
        omissions=array_of(record_of(dict(source_ids=array_of(_TEXT), reason=_TEXT))),
        unresolved=array_of(_TEXT),
    )
)

# Room fields outside the record. The agent is asked for open_sky and ground only when views show the open sky.
OPEN_SKY = {"type": "boolean", "description": "true for ground under the open sky: no ceiling is built."}
GROUND = {
    "type": "string",
    "enum": ["terrain", "road_paved", "water"],
    "description": "Surface of open ground: terrain (soil, sand, grass, rock), road_paved or water. Use terrain for an enclosed interior room.",
}
# Each optional room field with the test of its value and the words for a value that fails it. horizon_height is set
# by the pipeline, not by the agent: the level of the ground beyond the observed extent when an input camera is lower
# than the rooms' own ground.
ROOM_EXTRAS = {
    "open_sky": (lambda v: type(v) is bool, "true or false"),
    "ground": (lambda v: v in GROUND["enum"], "one of " + ", ".join(GROUND["enum"])),
    "horizon_height": (lambda v: type(v) in (int, float) and np.isfinite(v), "a number"),
}


def without_room_extras(container):
    """A program without the optional room fields, after checking their values."""
    rooms = container.get("rooms") if isinstance(container, dict) else None
    if not isinstance(rooms, list) or not any(isinstance(r, dict) and ROOM_EXTRAS.keys() & r.keys() for r in rooms):
        return container
    for r in rooms:
        for key, (valid, expected) in ROOM_EXTRAS.items():
            if isinstance(r, dict) and key in r and not valid(r[key]):
                raise ValueError(f"room {key} must be {expected}")
    return {
        **container,
        "rooms": [{k: v for k, v in r.items() if k not in ROOM_EXTRAS} if isinstance(r, dict) else r for r in rooms],
    }


def check_schema(value, schema, path="program"):
    """Check a value against a schema: types, enums and exact record fields. ValueError names the path that fails."""
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                check_schema(value, option, path)
                return
            except ValueError:
                pass
        raise ValueError(f"{path}: invalid union value")
    types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    valid = any(
        (t == "null" and value is None)
        or (t == "object" and isinstance(value, dict))
        or (t == "array" and isinstance(value, list))
        or (t == "string" and isinstance(value, str))
        or (t == "integer" and type(value) is int)
        or (t == "boolean" and type(value) is bool)
        or (t == "number" and type(value) in (int, float) and np.isfinite(value))
        for t in types
    )
    if not valid or ("enum" in schema and value not in schema["enum"]):
        raise ValueError(f"{path}: invalid type/value")
    if isinstance(value, dict):
        if set(value) != set(schema["properties"]):
            raise ValueError(
                f"{path}: expected fields {list(schema['properties'])}; missing={sorted(set(schema['properties']) - set(value))}; unexpected={sorted(set(value) - set(schema['properties']))}"
            )
        for key, item in value.items():
            check_schema(item, schema["properties"][key], f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_schema(item, schema["items"], f"{path}[{index}]")


def check_arguments(value, schema, path):
    """Check what the agent passed to a tool against the schema of the tool: objects, arrays with their sizes, strings
    and numbers with their ranges. ValueError names the first field that does not fit.

    The answers of the agent are checked with check_schema instead, which knows unions and null but leaves sizes and
    ranges to the checks of each answer; the two also word their errors differently, and the agent reads both."""
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or set(value) != set(schema["properties"]):
            raise ValueError(f"{path}: invalid fields")
        for key, child in schema["properties"].items():
            check_arguments(value[key], child, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list) or not schema.get("minItems", 0) <= len(value) <= schema.get(
            "maxItems", float("inf")
        ):
            raise ValueError(f"{path}: invalid array")
        for index, item in enumerate(value):
            check_arguments(item, schema["items"], f"{path}[{index}]")
    elif kind == "string":
        if not isinstance(value, str) or ("enum" in schema and value not in schema["enum"]):
            raise ValueError(f"{path}: invalid string")
    elif kind in ("integer", "number"):
        if (
            type(value) not in ((int,) if kind == "integer" else (int, float))
            or not np.isfinite(value)
            or not schema.get("minimum", -float("inf")) <= value <= schema.get("maximum", float("inf"))
        ):
            raise ValueError(f"{path}: invalid number")


def world_basis(scene_frame):
    """Orthonormal columns [u, v, up] of the scene frame; the origin stays the world origin."""
    return upright_basis(np.asarray(scene_frame.get("up", [0, 0, 1]), float))


def _require_frames(frames):
    if not frames or any(f < 0 for f in frames):
        raise ValueError("evidence_frames must contain nonnegative frame indices")


def _require_text(value):
    if not value.strip():
        raise ValueError("labels, reasons and source IDs must be nonempty")


def _dependency_order(objects):
    """The objects with each one after those it depends on: its parent, the object it is turned parallel to and the
    object it rests on. ValueError on a cycle or an unknown target."""
    by_id = {o["id"]: o for o in objects}
    done, active, result = set(), set(), []

    def visit(oid):
        if oid in active:
            raise ValueError("cyclic support/yaw/parent dependency")
        if oid in done:
            return
        active.add(oid)
        obj = by_id[oid]
        support = obj["support"]["target"]
        dependencies = [
            obj["parent_id"],
            obj["yaw_relation"]["target"] if obj["yaw_relation"] else None,
            support if support and not support.startswith("floor:") else None,
        ]
        for target in dependencies:
            if target is not None:
                if target not in by_id:
                    raise ValueError(f"unknown object dependency {target}")
                visit(target)
        active.remove(oid)
        done.add(oid)
        result.append(obj)

    for oid in by_id:
        visit(oid)
    return result


def _surface(identifier, category, outer, holes, thickness, origin, basis, provenance):
    """A flat polygon with a thickness as a scene object. `outer` and `holes` are rings in the plane of the first two
    columns of `basis` through `origin`; the surface is `thickness` thick around that plane."""
    outer = np.asarray(outer, float)
    if outer.ndim != 2 or outer.shape[1:] != (2,) or not len(outer):
        raise ValueError("room rings must contain XY vertices")
    middle = (outer.min(0) + outer.max(0)) / 2
    obj = {
        "id": identifier,
        "label": category,
        "category": category,
        "translation": (np.asarray(origin) + basis[:, :2] @ middle).tolist(),
        "rotation": matrix_quaternion(basis),
        "scale": [*np.ptp(outer, axis=0).tolist(), thickness],
        "representation": "layout_surface",
        "geometry_role": "layout_surface",
        "orientation_mode": "free",
        "confidence": 1.0,
        "physics": {"static": True},
        "layout_surface": {
            "outer": (outer - middle).tolist(),
            "holes": [(np.asarray(h) - middle).tolist() for h in holes],
            "thickness": thickness,
            "provenance": provenance,
        },
    }
    validate_box(obj)
    return obj


def validate_program(program):
    """Reject a program that is malformed, has a dependency cycle, or accounts for a proposal twice.

    Two objects may share a proposal (source ID) only inside one parent tree, and a proposal is either represented by
    an object or omitted. The boxes of the program are normalised in place first.
    """
    _normalise_boxes(program)
    check_schema(without_room_extras(program), PROGRAM_SCHEMA)
    rooms = {r["id"]: r for r in program["rooms"]}
    objects = {o["id"]: o for o in program["objects"]}
    if len(rooms) != len(program["rooms"]) or len(objects) != len(program["objects"]) or rooms.keys() & objects.keys():
        raise ValueError("room and object IDs must be unique")
    parts = [s["id"] for s in program["structures"]]
    if len(set(parts)) != len(parts) or set(parts) & (rooms.keys() | objects.keys()):
        raise ValueError("structure IDs must be unique among rooms, objects and structures")
    for structure in program["structures"]:
        safe_id(structure["id"])
        _require_text(structure["label"])
        _require_text(structure["reason"])
        _require_frames(structure["evidence_frames"])
    for room in program["rooms"]:
        _validate_room(room)
    represented = _validate_objects(program["objects"], rooms)
    _validate_omissions(program["omissions"], represented)


def _normalise_boxes(program):
    """Widen box sides thinner than 1 cm to 1 cm and bring quaternions to unit length, in place: the agent sometimes
    gives a side of zero thickness or a quaternion slightly off unit length, which should not refuse the program."""
    for item in program.get("objects", []):
        box = item.get("box", {})
        if isinstance(box.get("scale"), list):
            box["scale"] = [max(float(v), 0.01) for v in box["scale"]]
        if isinstance(box.get("rotation"), list) and len(box["rotation"]) == 4:
            q = np.asarray(box["rotation"], float)
            norm = np.linalg.norm(q)
            box["rotation"] = (q / norm).tolist() if norm > 1e-8 else [1.0, 0.0, 0.0, 0.0]


def _validate_room(room):
    """Outline, heights, walls and openings of one room."""
    safe_id(room["id"])
    _require_text(room["label"])
    _require_text(room["reason"])
    _require_frames(room["evidence_frames"])
    height = room["ceiling_height"] - room["floor_height"]
    # An opening of the full height, written in decimals, can exceed ceiling - floor by the roundoff of the subtraction.
    height_roundoff = 8 * np.finfo(float).eps * max(1.0, abs(room["ceiling_height"]), abs(room["floor_height"]))
    if height <= 0 or room["thickness"] <= 0:
        raise ValueError("room height and thickness must be positive")
    for holes in (room["holes"], room["ceiling_holes"]):  # the floor and the ceiling must be buildable polygons
        _surface(
            "validation",
            "floor",
            room["outer"],
            holes,
            room["thickness"],
            np.zeros(3),
            np.eye(3),
            {"coverage": "inferred", "source_ids": [room["id"]], "assumption": room["reason"]},
        )
    # Edge i runs from vertex i to vertex i + 1: a repeated closing vertex would add an edge of zero length.
    if room["outer"][0] == room["outer"][-1]:
        raise ValueError("room outer must not repeat its first vertex")
    seen = set()
    for wall in room["walls"]:
        edge = wall["edge"]
        if not 0 <= edge < len(room["outer"]) or edge in seen:
            raise ValueError("invalid or duplicate wall edge")
        seen.add(edge)
        openings = wall["openings"]
        for opening in openings:
            _require_text(opening["reason"])
            _require_frames(opening["evidence_frames"])
            if not (
                0 <= opening["start"] < opening["end"] <= 1
                and 0 <= opening["bottom"] < opening["top"] <= height + height_roundoff
            ):
                raise ValueError(
                    f"opening lies outside its wall: room={room['id']}, edge={edge}, height={height}, opening={opening}"
                )
        for i, a in enumerate(openings):
            for b in openings[:i]:
                if min(a["end"], b["end"]) > max(a["start"], b["start"]) and min(a["top"], b["top"]) > max(
                    a["bottom"], b["bottom"]
                ):
                    raise ValueError("wall openings overlap")


def _validate_objects(objects, rooms):
    """Check every object; returns {source ID: root object of the parent tree that represents it}."""
    roots, represented = {}, {}
    for obj in _dependency_order(objects):
        safe_id(obj["id"])
        _require_text(obj["label"])
        _require_text(obj["category"])
        _require_text(obj["reason"])
        validate_box({"id": obj["id"], **obj["box"]})
        roots[obj["id"]] = roots[obj["parent_id"]] if obj["parent_id"] else obj["id"]
        if not obj["source_ids"] or len(set(obj["source_ids"])) != len(obj["source_ids"]):
            raise ValueError("object source_ids must be nonempty and unique")
        for sid in obj["source_ids"]:
            _require_text(sid)
            if sid in represented and represented[sid] != roots[obj["id"]]:
                raise ValueError("shared source requires an explicit parent relation")
            represented[sid] = roots[obj["id"]]
        target = obj["support"]["target"]
        if target and target.startswith("floor:") and target[6:] not in rooms:
            raise ValueError("unknown supporting room")
        if obj["yaw_relation"] and obj["orientation_mode"] != "upright":
            raise ValueError("yaw_relation requires upright orientation")
        for view in obj["evidence_views"]:
            bbox = view["bbox"]
            if view["frame"] < 0 or len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
                raise ValueError("evidence view requires frame and normalized xyxy bbox")
    return represented


def _validate_omissions(omissions, represented):
    """Every omission names proposals, and none that an object represents or another omission names."""
    omitted = set()
    for omission in omissions:
        _require_text(omission["reason"])
        if not omission["source_ids"]:
            raise ValueError("omission requires source IDs")
        for sid in omission["source_ids"]:
            _require_text(sid)
            if sid in omitted or sid in represented:
                raise ValueError("source cannot be both represented and omitted or omitted twice")
            omitted.add(sid)


def structure_plane(structure, up):
    """(centre, u, v, normal, offset along the normal to the middle of the body, ring in plane coordinates) of a
    building part, or ValueError when its points do not form one flat polygon. The normal points up or sideways."""
    points = np.asarray(structure["points"], float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError(f"structure {structure['id']}: points must be at least three XYZ vertices")
    depth = structure["depth"]
    if not depth > 0:
        raise ValueError(f"structure {structure['id']}: depth must be positive")
    centre = points.mean(0)
    spread = np.linalg.svd(points - centre)
    normal = spread[2][2]
    if spread[1][1] < 1e-6:
        raise ValueError(f"structure {structure['id']}: points lie on a line")
    # Slightly bent points are taken as the plane through them.
    if np.abs((points - centre) @ normal).max() > max(0.05, 0.15 * spread[1][0] / np.sqrt(len(points))):
        raise ValueError(
            f"structure {structure['id']}: points must lie in one plane; use several structures for a bent surface"
        )
    normal = -normal if normal @ up < 0 else normal
    tilt = float(np.degrees(np.arccos(np.clip(normal @ up, -1, 1))))
    if tilt < 2:  # level: the body rises from the polygon
        normal, offset = np.asarray(up, float), depth / 2
    elif tilt > 88:  # upright: the body is centred on the polygon
        offset = 0.0
    else:  # sloping: the body lies below the polygon
        offset = -depth / 2
    across = np.cross(up, normal)
    if np.linalg.norm(across) < 1e-6:
        across = np.eye(3)[int(np.argmin(np.abs(normal)))]
        across = across - normal * (across @ normal)
    u = across / np.linalg.norm(across)
    v = np.cross(normal, u)
    return centre, u, v, normal, offset, np.column_stack([(points - centre) @ u, (points - centre) @ v])


def _compile_structures(structures, up):
    """Building parts as surfaces of any orientation: they draw and collide like the walls and floors."""
    result = []
    for s in structures:
        centre, u, v, normal, offset, ring = structure_plane(s, up)
        provenance = {
            "coverage": "observed",
            "source_ids": list(s["source_ids"]) or [s["id"]],
            "assumption": s["reason"],
            "evidence_frames": s["evidence_frames"],
            "structure": s["id"],
        }
        obj = _surface(
            s["id"],
            s["surface"],
            ring,
            [],
            s["depth"],
            centre + normal * offset,
            np.column_stack([u, v, normal]),
            provenance,
        )
        obj["label"] = s["label"]
        result.append(obj)
    return result


def _compile_objects(program, basis):
    """One box per object, in dependency order. An upright object keeps only the heading of its rotation, a yaw
    relation replaces that heading by the target's plus an offset, and an object with a support is moved along up
    until its lowest point is at the highest point of the support."""
    up = basis[:, 2]
    rooms = {r["id"]: r for r in program["rooms"]}
    result, by_id, headings = [], {}, {}
    for item in _dependency_order(program["objects"]):
        obj = deepcopy(item["box"])
        obj.update(
            {
                k: deepcopy(item[k])
                for k in (
                    "id",
                    "label",
                    "category",
                    "source_ids",
                    "extent_scope",
                    "parent_id",
                    "support",
                    "yaw_relation",
                    "evidence_views",
                    "reason",
                    "orientation_mode",
                )
            }
        )
        rotation = rotation_matrix(obj["rotation"])
        heading = basis[:, :2].T @ rotation[:, 0]
        if np.linalg.norm(heading) < 1e-8:  # the box x axis is vertical: take the heading from its y axis
            heading = basis[:, :2].T @ rotation[:, 1]
            yaw = np.arctan2(heading[1], heading[0]) - np.pi / 2
        else:
            yaw = np.arctan2(heading[1], heading[0])
        if item["yaw_relation"]:
            yaw = headings[item["yaw_relation"]["target"]] + item["yaw_relation"]["offset"]
        if item["orientation_mode"] == "upright":
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = basis @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            obj["rotation"] = matrix_quaternion(rotation)
        headings[item["id"]] = yaw
        target = item["support"]["target"]
        if target:
            if target.startswith("floor:"):
                height = rooms[target[6:]]["floor_height"]
            else:
                base = by_id[target]
                height = np.dot(base["translation"], up) + np.abs(up @ rotation_matrix(base["rotation"])) @ (
                    np.asarray(base["scale"]) / 2
                )
            half = np.abs(up @ rotation) @ (np.asarray(obj["scale"]) / 2)
            center = np.asarray(obj["translation"])
            obj["translation"] = (center + up * (height + half - center @ up)).tolist()
        obj.update(representation="box", physics={"static": True}, confidence=1.0)
        by_id[obj["id"]] = obj
        result.append(obj)
    return result


def _room_surfaces(room, prefix, basis):
    """Floor and ceiling of a room. Ground under the open sky has no ceiling and carries the kind of ground it is,
    which the proxy draws."""
    up = basis[:, 2]
    thickness = room["thickness"]
    provenance = {
        "coverage": "inferred",
        "source_ids": [room["id"]],
        "assumption": room["reason"],
        "evidence_frames": room["evidence_frames"],
        "room_id": room["id"],
    }
    # A floor is a thin slab under its surface: a thicker one would flicker against the ceiling of a room below.
    slab = min(thickness * 0.96, 0.04)
    floor = _surface(
        f"{prefix}_floor",
        "floor",
        room["outer"],
        room["holes"],
        slab,
        up * (room["floor_height"] - slab / 2),
        basis,
        deepcopy(provenance),
    )
    if room.get("open_sky"):
        floor["ground"] = room.get("ground", "terrain")
        return [floor]
    ceiling = _surface(
        f"{prefix}_ceiling",
        "ceiling",
        room["outer"],
        room["ceiling_holes"],
        thickness,
        up * (room["ceiling_height"] + thickness / 2),
        basis,
        deepcopy(provenance),
    )
    return [floor, ceiling]


def _horizon_ground(rooms, basis):
    """Ground of a scene that is entirely outdoors, continued to the horizon: one slab of 12 times the observed extent
    (at most 900 units) to each side, 1.5 thicknesses below the lowest room so that the rooms' own ground stays in
    front of it."""
    rings = np.concatenate([np.asarray(r["outer"], float) for r in rooms])
    middle = (rings.min(0) + rings.max(0)) / 2
    half = min(12 * float(np.ptp(rings, axis=0).max()), 900.0)
    thickness = max(r["thickness"] for r in rooms)
    far = [(middle + half * np.array(c)).tolist() for c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    level = min(min(r["floor_height"], r.get("horizon_height", r["floor_height"])) for r in rooms)
    ground = _surface(
        "architecture_horizon_floor",
        "floor",
        far,
        [],
        thickness,
        basis[:, 2] * (level - 1.5 * thickness),
        basis,
        {
            "coverage": "inferred",
            "source_ids": [r["id"] for r in rooms],
            "assumption": "Open ground continues to the horizon around the observed extent.",
            "evidence_frames": rooms[0]["evidence_frames"],
            "room_id": rooms[0]["id"],
        },
    )
    ground["ground"] = rooms[0].get("ground", "terrain")
    return ground


def _snap_to_ends(value, first, last):
    """`value`, or the end of [first, last] that it equals up to roundoff: floor + (ceiling - floor) can miss the
    ceiling by one unit of roundoff, which would leave a wall strip of zero height above an opening."""
    epsilon = 8 * np.finfo(float).eps * max(1.0, abs(first), abs(last), abs(value))
    for endpoint in (first, last):
        if abs(value - endpoint) <= epsilon:
            return endpoint
    return value


def _wall_planes(rooms):
    """The walls of all rooms, grouped by the vertical plane they stand in. A plane is its direction along the floor
    (tangent), its normal and its distance from the origin; each of its entries is one wall with its rectangle and the
    rectangles of its openings in (distance along the tangent, height). Only the edges a room lists in `walls` are
    walls. Planes are the same only up to numerical roundoff: nearby parallel walls are not snapped together."""
    planes = []
    for room in rooms:
        outer = np.asarray(room["outer"], float)
        openings = {w["edge"]: w["openings"] for w in room["walls"]}
        for edge, (a, b) in enumerate(zip(outer, np.roll(outer, -1, axis=0))):
            if edge not in openings:
                continue
            tangent = (b - a) / np.linalg.norm(b - a)
            # One sign for both directions, so that an edge shared by two rooms and run in opposite directions agrees.
            if tangent[int(np.argmax(np.abs(tangent)))] < 0:
                tangent = -tangent
            normal = np.array([-tangent[1], tangent[0]])
            offset = float(a @ normal)
            plane = next(
                (
                    p
                    for p in planes
                    if np.allclose(p["tangent"], tangent, atol=1e-10, rtol=0)
                    and np.isclose(p["offset"], offset, atol=1e-9, rtol=0)
                ),
                None,
            )
            if plane is None:
                plane = dict(tangent=tangent, normal=normal, offset=offset, entries=[])
                planes.append(plane)
            xa, xb = float(a @ tangent), float(b @ tangent)
            floor, ceiling = room["floor_height"], room["ceiling_height"]
            ring = [[min(xa, xb), floor], [max(xa, xb), floor], [max(xa, xb), ceiling], [min(xa, xb), ceiling]]
            cut = []
            for opening in openings[edge]:
                oa, ob = xa + (xb - xa) * opening["start"], xa + (xb - xa) * opening["end"]
                low, high = floor + opening["bottom"], floor + opening["top"]
                oa, ob = _snap_to_ends(oa, xa, xb), _snap_to_ends(ob, xa, xb)
                low, high = _snap_to_ends(low, floor, ceiling), _snap_to_ends(high, floor, ceiling)
                cut.append([[min(oa, ob), low], [max(oa, ob), low], [max(oa, ob), high], [min(oa, ob), high]])
            plane["entries"].append(dict(room=room, edge=edge, ring=ring, openings=cut))
    return planes


def _compile_walls(rooms, basis):
    """The walls of all rooms as surfaces. Walls in one plane are united, so a wall between two rooms is built once,
    and an opening declared from either side cuts through it."""
    # imported here: the model stages import this module through the package, with a Python that may lack shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    result = []
    for plane_index, plane in enumerate(_wall_planes(rooms)):
        entries = plane["entries"]
        for i, entry in enumerate(entries):
            for previous in entries[:i]:
                if (
                    not np.isclose(entry["room"]["thickness"], previous["room"]["thickness"], rtol=0, atol=1e-10)
                    and Polygon(entry["ring"]).intersection(Polygon(previous["ring"])).area > 1e-10
                ):
                    raise ValueError("shared overlapping walls require consistent thickness")
        # Walls of different thickness may share a plane where they do not overlap: one union per thickness.
        thicknesses = sorted(set(e["room"]["thickness"] for e in entries))
        openings = [opening for e in entries for opening in e["openings"]]
        for thickness_index, thickness in enumerate(thicknesses):
            selected = [e for e in entries if e["room"]["thickness"] == thickness]
            domains = [(e["ring"], []) for e in selected]
            occupied = unary_union([Polygon(ring) for ring, _ in domains])
            if openings:
                occupied = occupied.difference(unary_union([Polygon(p) for p in openings]))
            if occupied.is_empty:  # the openings take the whole wall
                continue
            contours = _polygon_union(domains, openings)
            provenance = {
                "coverage": "inferred",
                "source_ids": list(dict.fromkeys(e["room"]["id"] for e in selected)),
                "assumption": "; ".join(dict.fromkeys(e["room"]["reason"] for e in selected)),
                "source_edges": [{"room_id": e["room"]["id"], "edge": e["edge"]} for e in selected],
                "evidence_frames": sorted({f for e in selected for f in e["room"]["evidence_frames"]}),
            }
            tangent = basis[:, :2] @ plane["tangent"]
            up = basis[:, 2]
            wall_basis = np.column_stack([tangent, up, np.cross(tangent, up)])
            origin = basis[:, :2] @ (plane["normal"] * plane["offset"])
            for contour_index, (outer, holes) in enumerate(contours):
                result.append(
                    _surface(
                        f"architecture_wall_{plane_index}_{thickness_index}_{contour_index}",
                        "wall",
                        outer,
                        holes,
                        thickness,
                        origin,
                        wall_basis,
                        deepcopy(provenance),
                    )
                )
    return result


def compile_program(program, scene_frame, units, scene_id):
    """Validate a program and compile it into a scene: the object boxes, then the floor and ceiling of every room, the
    ground to the horizon when the whole scene is outdoors, the walls and the building parts. Only the room edges
    listed in `walls` become walls."""
    validate_program(program)
    basis = world_basis(scene_frame)
    rooms = program["rooms"]
    objects = _compile_objects(program, basis)
    for index, room in enumerate(rooms):
        objects.extend(_room_surfaces(room, f"architecture_{index}", basis))
    if rooms and all(r.get("open_sky") for r in rooms):
        objects.append(_horizon_ground(rooms, basis))
    objects.extend(_compile_walls(rooms, basis))
    objects.extend(_compile_structures(program["structures"], basis[:, 2]))
    scene = {
        "schema_version": 1,
        "scene_id": scene_id,
        "units": units,
        "scene_frame": deepcopy(scene_frame),
        "objects": objects,
        "world_program": deepcopy(program),
        "quality": {"status": "unverified", "unresolved": deepcopy(program["unresolved"])},
    }
    validate_scene(scene)
    return scene
