"""Composition: the agent composes the proposals into one scene, which the refinement session then corrects.

The agent is given the proposals (the "seeds") with contact sheets of the views, the observed points and a top view.
It answers with the initial scene: the objects it keeps, merges, removes and adds, the rooms with their surfaces, and
how the spaces connect. The answer is checked and compiled; one that does not compile is repaired once by the agent.
The scene then goes through the refinement session and is exported for the viewer and the later stages.
"""

from copy import deepcopy
from pathlib import Path
import json
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from shapely.geometry import Point

from ... import agents
from ...program.mesh import export_bundle, matrix_quaternion, scene_geometry
from ..geometry.store import load_geometry
from ..geometry.transforms import box_corners, box_rotation, footprint_yaw, project_points
from ..io import json_text, link_or_copy, read_json, write_json
from ..refinement.alignment import seen_through, view_shares
from ..viewer.export import export_viewer
from .evidence import build_evidence
from .program import GROUND, OPEN_SKY, PROGRAM_SCHEMA, array_of, check_schema, compile_program, record_of
from .program import validate_program, world_basis
from .spaces import LAYOUT_SCHEMA, UNDERSTANDING_SCHEMA, apply_layout, floor_polygon, validate_understanding

# a seed that fills a smaller share of its best view is too small to matter at the scale of the scene
MIN_VIEW_SHARE = 0.003

TEXT = {"type": "string"}
FRAMES = array_of({"type": "integer"})
DOOR_BINDINGS = array_of(
    record_of(
        dict(
            object_id=TEXT,
            room_id=TEXT,
            edge={"type": "integer"},
            opening_index={"type": "integer"},
            hinge_side={"type": "string", "enum": ["start", "end"]},
            evidence_frames=FRAMES,
            reason=TEXT,
        )
    )
)
REPAIR_SCHEMA = record_of(dict(edits=array_of(record_of(dict(path=TEXT, value_json=TEXT))), reason=TEXT))

# The prompt of the initial scene (composition_prompt) is the rules, the user request, the texts below and the evidence.
# How the answer is written: boxes, rooms, source IDs, seed references and the room layout.
SCHEMA_HELP = """
SCHEMA: object box translation=world XYZ center, rotation=unit wxyz, scale=FULL local edge lengths.
Room outer uses world_basis u/v (canonical X/Y); heights are dot(world,up). Only solid edges generate walls. Close locally occluded boundaries only within broadly known bounded rooms. Partial adjacent spaces retain observed wall fragments and unknown frontiers; never fabricate an end cap. Preserve actual passages. Represent windows/panels to fill their wall openings.
Opening start/end are fractions along the directed edge; bottom/top are relative to floor.
Support target null, object ID, or floor:room_id. The pipeline places the actual proxy bottom on that support; a tabletop with omitted legs must keep support=null.
Evidence bbox is normalized original RGB xyxy, used only as an identity hint, NEVER a numerical fitting target.
Use English labels and concise reasons. Main body scope must preserve a recognizable complete object. Do not infer extra doors from object detection labels.
The requested_instances inventory is an RGB hypothesis, not ground truth. Give every confirmed requested physical unit one main-body box,
including separate adjacent/stacked units. Preserve its rgb_ ID in source_ids along with any matching seed ID.
Split a merged seed or add a missed unit using RGB/depth evidence; never hardcode counts or duplicate one unit across views.
When splitting a seed, place that merged seed ID in omissions with a reason naming its replacement IDs, and give each replacement a unique rgb_ source ID. Never share one source ID across independent objects.
Check the inventory against all RGB, correct mistaken identities with evidence, and include additional visible requested units.
Only supplied seed IDs and explicit rgb_ new visible identities in source_ids; account for all supplied seed IDs, including omissions.
seed_candidates are boxes fitted to 3D points of detected instances; `views` lists frames that show each one. They are hypotheses:
one physical object may arrive as several fragments (name all their IDs in the source_ids of the single object), and a seed can be spurious (omit it with a reason).
Start every kept object from its seed box and change only what the RGB contradicts.
Rooms, object dimensions, cameras and all views share the supplied coordinates. Do not rescale the scene.

Box defaults are inserted by the pipeline: one main-body object, parent/support/yaw_relation null; orientation inferred from quaternion. Do not emit these omitted fields. Keep reasons short and use two representative evidence views per object.
SEED REFERENCES: for an object whose seed box you accept, set box to null and evidence_views to []; the pipeline copies the seed box (the enclosure of all seeds you list in source_ids) and derives the evidence views. Most seeds are already well placed. Write an explicit box only to correct a seed or to add an object that has no seed, and then give its evidence views.

SPATIAL CONTRACT: every room edge requires one boundary classification. rooms must use understanding.spaces IDs.
Functional zones may share a floor without any wall. Mark spaces coverage=bounded only if their extent is broadly known. For coverage=partial, require at least one unknown edge and no inferred solid end caps. Limit floor/ceiling patches to supported local extents. A partial fragment is not a complete guessed room. Close wall/floor/ceiling junctions within known rooms, respecting real apertures.
Every understanding.connection requires a protected passage with the SAME ID and endpoints. path is world XYZ on the walking floor,
width is observed free clearance, height is observed walking clearance; do not shrink these to evade collisions.
For actual wall openings, annotate only identifiable ORIGINAL RGB jamb/lintel corners; use >=2 views and >=3 corners when visible. Leave observations empty with a concrete reason when unsupported, never guess corners to satisfy diagnostics. uv are normalized original RGB pixels. Never annotate proxy edges as evidence.
Use glass_panel semantic boxes only for observed glass partitions. All proxy rendering is opaque; transparency is not a modeling goal. Uncertain boundaries remain flagged.
Use category window for windows; glass_panel denotes a partition. Glass has no special transparent visualization.
Do not change already aligned objects or broaden inferred room bounds just to improve depth coverage.
Spatial interpretations are hypotheses. In interactive editing, correct mistaken topology or clearance with explicit RGB evidence; do not preserve an incorrect prior merely to satisfy diagnostics.
"""

# What the proxy is made of, and which bodies get a box.
PROXY_HELP = """
WHAT THE PROXY IS: a coarse model of the space, the building and the things in it, drawn in flat colours and read at the scale of the whole scene.

THE BUILDING is everything built as one with the construction: walls, floors, ceilings and what belongs to them, such as columns, pilasters,
piers, beams, arches, steps, stairs, ramps, platforms, vaults, domes. It never gets object boxes. It is described in its rough real shape, which need not be a box, by rooms and by `structures`:
- A curved or bent wall is a room outline with enough vertices to follow it.
- What stands out only a little from a wall is part of the wall: run the wall along its face and add nothing.
- What stands out clearly or stands free (a column, a pier, a beam, a platform) is a level structure: points = its footprint at its bottom, depth = its height, surface = wall.
- A surface that is not level (a stair flight, a ramp, sloping ground, a sloping ceiling, a vault) is a sloping structure: points = its corners in XYZ, surface = floor or ceiling, depth about 0.2.
  A stair flight is one plane through its step edges, and its balustrade belongs to it.
Use as few structures as describe the shape, at the positions the depth gives. Seeds of building parts go in the source_ids of the room-level structure or in an omission.

OBJECTS exist apart from the construction, even when fixed to it: furniture, appliances, a whiteboard, a framed painting, a statue, a vehicle, a plant. What is painted on or carved into a surface is that surface.
An object that earns its place has one box. Every seed candidate carries view_percent (how much of its best view it fills), looked_through_percent
(how much of its box the views see past) and crowd (how many other candidates stand close around it). Decide by what it is, using these numbers:
- A thing that stands on its own and that you can make out in the views keeps its own box, however small it is: a picture on a wall, a lamp, a fan, a chair by a desk.
- Things that are small and crowded together (books on a shelf, objects on a table, rows of seats, a wall covered with frames) become one box for the group,
  or are left out when the group does not matter at the scale of the place. The larger the place, the more of its contents form such groups.
- Thin soft things that hang close to a wall, a window or a ceiling (curtains, blinds, hangings) are left out unless they stand clear of the wall and fill a large part of the views.
- A body that nobody would name and whose box the views mostly see past (an open or thin run such as a railing or a fence) is left out.
  A body that would be named keeps one box around its whole extent even when the views see through much of it.
Things of one kind standing together form groups in the way they are arranged. A group box follows the outline of its group, and boxes of one kind do not overlap.
ORIENTATION. Things arranged in rows or a grid, and furniture standing along the same wall, share one direction: judge it from the photographs and state it with
yaw_relation. Every member except one reference names that reference as target, with offset 0 (or 1.5708 radians when it is turned by a right angle), and the pipeline
keeps them exactly parallel. Leave yaw_relation null for things that stand on their own at their own angle.
A box holds the whole body, from what it stands on to its top, legs and stand included; a seed box often holds only the part that its detector saw.
Leaving something out costs nothing: name its seeds in an omission. The pipeline keeps omitted bodies as invisible obstacles for the camera.
The user request overrides these rules only for what it names; everything it does not mention follows them as before.

THE SPACE CONNECTS AS IN THE PHOTOGRAPHS. Where the views see or could walk past, the proxy is open: a wall stands only where a surface is observed. Every space the views look into is a room whose outline reaches as far as its floor is observed, joined to its neighbours by openings.
The pipeline compares walls and floors with the depth maps and lists where the views seem to see through them; decide from the photographs whether there is an opening there.
"""

# Added when the plan saw views under the open sky (environment outdoor or mixed).
OPEN_AIR_HELP = """
OPEN-AIR SPACES: this scene has views under the open sky. Ground under the sky is a space like any other: list it in understanding.spaces
(coverage partial unless its whole extent is seen) and give it one room with the same ID and open_sky=true. Its outer ring covers the ground
that is actually observed and ceiling_height is above the tallest structure standing on it. floor_height is the LOWEST ground or water level
in view, below every camera; ground that stands clearly higher (a terrace, a bank, a hill) is a terrain or road_paved box rising from it.
No ceiling is built for an open_sky room; classify its edges open or unknown (keep at least one unknown) unless a real wall bounds the ground.
Set ground to the land surface around the site: terrain (soil, sand, grass, rock) or road_paved; water only for a scene that stands in open
water. When every room is under the open sky the pipeline continues that ground to the horizon, so do not enlarge the ring to reach it.
A scene entirely outdoors is usually ONE such room: never return an empty rooms list. Enclosed interior rooms set open_sky=false and
ground=terrain (ignored there) and are modelled as usual; a doorway or gate between an interior and the open ground is a connection.
GROUND AND WATER ARE FLAT AREAS, NOT BODIES; they are drawn as plain colour. Ground that visibly differs from the room's ground is a flat
patch: an object of category water, road_paved or terrain, an upright box as wide as the area and only as thick as the room slab, lying on
the ground. A patch that no seed covers is a new identity: give it an rgb_ source ID, an explicit box and two evidence views. Use one patch
per water body, road, plaza, lawn or beach: a few large ones, not a mosaic, and none for small differences in paving or planting. Water that
reaches the horizon (the sea, a wide lake or river) is one water patch extended far beyond the observed extent on that side.
WHAT TO BOX. First the structures that dominate the views, also where no seed covers them: buildings, towers, ramparts, bridges, large free-standing
walls. Seen from outside they are objects (boxes), not rooms. A building whose outline clearly steps (a nave and its tower, terraces up a slope, a dome on a
drum) is two to four stacked or adjoining boxes that follow the silhouette, not one enclosing box: split its seed as described above. An
open structure (a pavilion, a rotunda, an arcade, a canopy, a bridge) is its solid parts: the piers or columns, each box no wider than the
pier itself so that the openings between them stay empty, and the roof, dome or beam they carry. Do this for the structure the cameras
stand in, pass through or look through; a row of columns that is only seen from outside is one box for the whole row with its beam.
Other buildings are one box each; houses standing wall to wall are one box per block. Trees and other tall vegetation that shape the views are
one vegetation box per tree, or per clump of trees whose crowns touch, no larger than the foliage. Separate trees with open air between them are never one box.
Everything else follows the general rule above. What lies on the faces of a building belongs to the building; merge the most distant and the smallest parts first.
No box may fill space that a person or a camera passes through or that the views look through. The pipeline measures on the depth maps how much
of each box the cameras look through and cuts such boxes back, so put every box on the body itself, not around the space it stands in.
Use these categories where they apply: building_structure, vegetation, terrain (raised ground and ground patches), road_paved, water,
vehicle, infrastructure (poles, fences, railings, signs); other things keep ordinary categories.
"""

# What ends the prompt, what is added after an empty answer, and the request to repair an answer that does not compile.
JOINT_ANSWER = "\nReturn understanding and program together. First identify spaces and coverage, then construct geometry from that understanding. Use the same space IDs. geometry_queries=[] here; query uncertain depth through editor tools later. Keep reasons short. Do not invent hidden rooms.\n"
BUILD_REQUEST = (
    "\nUnderstand the whole scene and construct the initial complete program. Keep per-item reasons concise."
)
EMPTY_ANSWER = (
    "\nYour previous answer returned an empty program. That is never acceptable: this call has no tools by design, the attached sheets and "
    "the seed list are the complete input for the initial program, and inspection and editing tools follow in a later session. Return "
    "the full program now: every room, the main objects, and one omission for the seeds you leave out."
)
REPAIR_REQUEST = (
    "Repair only the compilation error in this proposal. Return small JSON-pointer field replacements "
    "(path such as /spatial_contract/boundaries/0/evidence_frames, value_json containing serialized JSON). "
    "Preserve geometry and unrelated fields. Do not regenerate the full scene.\n"
)
# the reason of the room that stands in for an answer without room geometry; drop_unseen_surfaces recognises it
OBSERVED_EXTENT = (
    "The observed extent, standing in for room geometry the proposal did not give; it continues beyond every edge."
)


def load_inputs(config, output):
    """The proposals with the scene frame (the seed scene) and the geometry of the views; both are kept in the run
    folder, where the viewer and the later stages read them."""
    seed = read_json(config["seed_scene"])
    seed["scene_frame"] = config["scene_frame"]
    write_json(output / "seed_scene.json", seed)
    link_or_copy(config["geometry"], output / "geometry.npz")
    return seed, load_geometry(config["geometry"])


def measured_seeds(seed, geometry, keep_all):
    """The seeds with the measures the agent decides by: how much of its best view a seed fills, how much of its box
    the views see past, and how many other seeds stand close around it. Returns the seed scene and, apart, the seeds
    too small to matter at the scale of the scene; `keep_all` keeps those too (a user request may name them)."""
    boxes = [o for o in seed["objects"] if all(k in o for k in ("translation", "rotation", "scale"))]
    shares = view_shares(boxes, geometry)
    through = seen_through(boxes, geometry, grid=4)
    centres = {o["id"]: np.asarray(o["translation"], float) for o in boxes}
    reach = {o["id"]: max(0.5, 1.5 * max(o["scale"])) for o in boxes}
    crowd = {
        k: int(sum(np.linalg.norm(c - centres[j]) < reach[k] for j in centres if j != k)) for k, c in centres.items()
    }
    objects = [
        {
            **o,
            "view_percent": round(100 * shares[o["id"]], 1),
            "looked_through_percent": round(100 * through[o["id"]]["share"]),
            "crowd": crowd[o["id"]],
        }
        if o["id"] in shares
        else o
        for o in seed["objects"]
    ]
    if keep_all:
        return {**seed, "objects": objects}, []
    return {**seed, "objects": [o for o in objects if shares.get(o["id"], 1) >= MIN_VIEW_SHARE]}, [
        o for o in objects if shares.get(o["id"], 1) < MIN_VIEW_SHARE
    ]


def seed_record(obj):
    """A seed as shown to the agent: rounded numbers, and the frames that support it when known."""
    record = {k: obj[k] for k in ("id", "label", "category") if k in obj}
    record.update({k: np.round(obj[k], 3).tolist() for k in ("translation", "rotation", "scale") if k in obj})
    if "confidence" in obj:
        record["confidence"] = round(float(obj["confidence"]), 2)
    if "views" in obj:
        record["views"] = list(obj["views"])[:8]
    for key in ("view_percent", "looked_through_percent", "crowd"):
        if key in obj:
            record[key] = obj[key]
    return record


def bev_image(scene, geometry, path):
    """Top view of a scene, drawn to `path`: the boxes with their IDs, the room outlines, walls and passages, the
    cameras, and points sampled from the depth of the views, all in the same coordinates."""
    basis = world_basis(scene["scene_frame"])
    points = []
    for f in range(0, len(geometry["depth"]), max(1, len(geometry["depth"]) // 12)):
        d = geometry["depth"][f]
        yy, xx = np.mgrid[0 : d.shape[0] : 12, 0 : d.shape[1] : 12]
        z = d[yy, xx]
        good = geometry["valid"][f, yy, xx] & np.isfinite(z) & (z > 0)
        rays = np.c_[xx[good], yy[good], np.ones(good.sum())] @ np.linalg.inv(geometry["K"][f]).T
        xyz = (rays * (z[good] / rays[:, 2])[:, None]) @ geometry["c2w"][f, :3, :3].T + geometry["c2w"][f, :3, 3]
        points.extend((xyz @ basis)[:, :2])
    points = np.asarray(points)
    boxes = [
        (o, box_corners(o) @ basis) for o in scene["objects"] if o.get("category") not in ("wall", "floor", "ceiling")
    ]
    coords = np.vstack([points, *[b[:, :2] for _, b in boxes], geometry["c2w"][:, :3, 3] @ basis[:, :2]])
    lo = np.percentile(coords, 0.1, axis=0) - 0.4
    hi = np.percentile(coords, 99.9, axis=0) + 0.4
    if boxes:
        lo = np.minimum(lo, np.vstack([b[:, :2] for _, b in boxes]).min(0) - 0.2)
        hi = np.maximum(hi, np.vstack([b[:, :2] for _, b in boxes]).max(0) + 0.2)
    W, H = 1200, 1100
    scale = min((W - 100) / (hi[0] - lo[0]), (H - 100) / (hi[1] - lo[1]))

    def xy(v):
        return (int(50 + (v[0] - lo[0]) * scale), int(H - 50 - (v[1] - lo[1]) * scale))

    im = Image.new("RGB", (W, H), "#f4f6f8")
    draw = ImageDraw.Draw(im)
    for pt in points:
        draw.point(xy(pt), fill="#cad1d8")
    for room in scene.get("world_program", {}).get("rooms", []):
        ring = [xy(v) for v in room["outer"]]
        draw.line(ring + [ring[0]], fill="#b7c1cb", width=1)
    layout = scene.get("spatial_contract")
    if layout:
        rooms = {r["id"]: r for r in scene["world_program"]["rooms"]}
        for boundary in layout["boundaries"]:
            if boundary["kind"] not in ("solid", "glass"):
                continue
            room = rooms[boundary["room_id"]]
            e = boundary["edge"]
            a = np.asarray(room["outer"][e])
            b = np.asarray(room["outer"][(e + 1) % len(room["outer"])])
            wall = next((w for w in room["walls"] if w["edge"] == e), dict(openings=[]))
            gaps = sorted((o["start"], o["end"]) for o in wall["openings"] if o["bottom"] <= 1.0 and o["top"] > 1.0)
            intervals = []
            cursor = 0.0
            for start, end in gaps:
                if start > cursor:
                    intervals.append((cursor, start))
                cursor = max(cursor, end)
            if cursor < 1:
                intervals.append((cursor, 1.0))
            for start, end in intervals:
                draw.line(
                    [xy(a + (b - a) * start), xy(a + (b - a) * end)],
                    fill="#384e60" if boundary["kind"] == "solid" else "#38a6b8",
                    width=4,
                )
        for passage in layout["passages"]:
            route_pixels = [xy(np.asarray(p) @ basis[:, :2]) for p in passage["path"]]
            draw.line(route_pixels, fill="#329567", width=3)
            draw.text(route_pixels[0], passage["id"], fill="#24714d")
    for i, (o, box) in enumerate(boxes):
        hull = ConvexHull(box[:, :2])
        ring = [xy(v) for v in box[hull.vertices, :2]]
        color = ["#307da4", "#ad7952", "#658950", "#a56c91"][i % 4]
        draw.line(ring + [ring[0]], fill=color, width=2)
        c = xy(box[:, :2].mean(0))
        draw.text(c, o["id"], fill=color, stroke_width=1, stroke_fill="white")
    for i, pose in enumerate(geometry["c2w"]):
        c = xy(pose[:3, 3] @ basis[:, :2])
        draw.ellipse((c[0] - 2, c[1] - 2, c[0] + 2, c[1] + 2), fill="#222222")
        if i % 6 == 0:
            draw.text(c, str(i), fill="#111111")
    draw.text(
        (15, 12),
        "BEV: u right, v up. Gray=zone outline (NOT wall); dark=wall at h=1; cyan=glass; green=passage.",
        fill="#172635",
    )
    draw.text(
        (15, 30),
        f"u range {lo[0]:.2f} .. {hi[0]:.2f}; v range {lo[1]:.2f} .. {hi[1]:.2f}; depth points are fallible.",
        fill="#172635",
    )
    im.save(path)
    return path


def scene_evidence(config, seed, geometry, output):
    """What the agent composes the scene from: the numbers (frame, observed extent, depth samples, the seeds) and
    the pictures (contact sheets of the views, the observed points and the seeds from above)."""
    manifest, frame = config["input_manifest"], seed["scene_frame"]
    packet, images = build_evidence(manifest, geometry, output / "evidence", scene_frame=frame)
    context = {
        k: packet[k]
        for k in ("scene_id", "scene_frame", "world_basis", "full_scene_observed_surfaces", "direct_rgbd_anchors")
    }
    context.update(
        requested_instances=config["requested_instances"],
        units=seed["units"],
        coordinate_note="Z is up and the floor is at zero. Scale is estimated, not ground truth.",
        seed_candidates=[seed_record(o) for o in seed["objects"]],
    )
    return context, [*images, bev_image(seed, geometry, output / "evidence/seed_bev.png")]


def composition_prompt(config, context, open_air):
    """The prompt of the initial scene, without its closing request."""
    rules = (Path(__file__).parents[1] / "prompts/rules.md").read_text()
    request = "\nUSER RECONSTRUCTION REQUEST (overrides the default rules for what it names, and only for that): "
    return (
        rules
        + request
        + config["user_request"]
        + SCHEMA_HELP
        + PROXY_HELP
        + (OPEN_AIR_HELP if open_air else "")
        + "\nORIGINAL EVIDENCE:\n"
        + json_text(context, indent=None)
        + JOINT_ANSWER
    )


def initial_schema(open_air):
    """Schema of the agent's initial scene: the program, the door bindings, the understanding of the spaces and the
    room layout. An object that keeps the box of its seeds answers box=null, and the fields every object starts with
    are not asked for (see expand_initial_program)."""
    understanding = deepcopy(UNDERSTANDING_SCHEMA)
    understanding["properties"]["geometry_queries"]["maxItems"] = 0
    schema = record_of(
        dict(
            scene_summary=TEXT,
            program=deepcopy(PROGRAM_SCHEMA),
            door_bindings=DOOR_BINDINGS,
            understanding=understanding,
            spatial_contract=LAYOUT_SCHEMA,
        )
    )
    program = schema["properties"]["program"]["properties"]
    if open_air:  # a room may be ground under the open sky
        room = program["rooms"]["items"]
        room["properties"].update(open_sky=OPEN_SKY, ground=GROUND)
        room["required"] += ["open_sky", "ground"]
    obj = program["objects"]["items"]
    for key in ("parent_id", "extent_scope", "orientation_mode", "support"):
        obj["properties"].pop(key)
        obj["required"].remove(key)
    obj["properties"]["box"] = {"anyOf": [obj["properties"]["box"], {"type": "null"}]}
    return schema


def room_axes(rooms, point):
    """Directions (radians) of the main edges of the room around a point, or of all rooms when no room holds it."""
    around = [r for r in rooms if floor_polygon(r).covers(Point(point))] or rooms
    axes = []
    for r in around:
        ring = np.asarray(r["outer"], float)
        edges = np.roll(ring, -1, axis=0) - ring
        lengths = np.linalg.norm(edges, axis=1)
        axes += [float(np.arctan2(e[1], e[0])) for e, l in zip(edges, lengths) if l >= 0.25 * lengths.max()]
    return axes


def enclosing_box(boxes, basis, rooms):
    """One upright box around several seed boxes, turned to the outline of all of them (see footprint_yaw)."""
    if len(boxes) == 1:
        return {k: list(boxes[0][k]) for k in ("translation", "rotation", "scale")}
    R = box_rotation(max(boxes, key=lambda b: float(np.prod(b["scale"]))))
    corners = np.vstack([box_corners(b) for b in boxes])
    xy = corners @ basis[:, :2]
    yaw = footprint_yaw(xy, room_axes(rooms, xy.mean(0)) if rooms else ())
    if yaw is not None:
        c, s = np.cos(yaw), np.sin(yaw)
        R = basis @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    local = corners @ R
    lo, hi = local.min(0), local.max(0)
    return dict(translation=(((lo + hi) / 2) @ R.T).tolist(), rotation=matrix_quaternion(R), scale=(hi - lo).tolist())


def evidence_from_box(box, frames, geometry, count=2):
    """Views in which a box is best seen, with its projected extent as the identity hint."""
    h, w = geometry["depth"].shape[1:]
    candidates = []
    for frame in frames:
        uv, z = project_points(box_corners(box), geometry["K"][frame], geometry["c2w"][frame])
        if np.any(z <= 1e-3):
            continue
        lo = np.clip(uv.min(0) / [w, h], 0, 1)
        hi = np.clip(uv.max(0) / [w, h], 0, 1)
        area = float(np.prod(hi - lo))
        if area > 1e-4:
            candidates.append((area, dict(frame=int(frame), bbox=[round(float(v), 3) for v in (*lo, *hi)])))
    return [record for _, record in sorted(candidates, key=lambda c: -c[0])[:count]]


def fill_seed_references(program, seed, geometry):
    """Give every object that answered box=null the box around its seeds, and every object that names no evidence
    views the views that show its box best."""
    seeds = {o["id"]: o for o in seed["objects"]}
    basis = world_basis(seed["scene_frame"])
    every_frame = range(len(geometry["depth"]))
    for obj in program["objects"]:
        mine = [seeds[s] for s in obj["source_ids"] if s in seeds]
        if obj.get("box") is None:
            if not mine:
                raise ValueError(f"{obj['id']}: an object without a seed needs an explicit box")
            obj["box"] = enclosing_box(mine, basis, program["rooms"])
        if not obj.get("evidence_views"):
            frames = sorted({v for s in mine for v in s.get("views", [])}) or every_frame
            obj["evidence_views"] = evidence_from_box(obj["box"], frames, geometry) or evidence_from_box(
                obj["box"], every_frame, geometry
            )


def expand_initial_program(program, seed, geometry):
    """The full program of an initial answer: seed references filled in, and the fields that the answer leaves out
    set to what every object starts with (one main body, no parent, no support)."""
    program = deepcopy(program)
    fill_seed_references(program, seed, geometry)
    for obj in program["objects"]:
        q = obj["box"]["rotation"]
        relation = obj.get("yaw_relation")
        obj.update(
            parent_id=None,
            extent_scope="main_body",
            orientation_mode="upright" if abs(q[1]) + abs(q[2]) < 1e-7 or relation else "free",
            support={"target": None},
            yaw_relation=relation if isinstance(relation, dict) else None,
        )
    return program


def ground_below_cameras(program, geometry):
    """Open ground lies below every input camera. In a scene entirely outdoors with a camera lower than the rooms'
    ground (a shore below a plaza), the horizon ground is put below that camera; the rooms keep their own level.
    Canonical frame: Z up."""
    rooms = program["rooms"]
    if not rooms or not all(r.get("open_sky") for r in rooms):
        return
    heights = np.asarray(geometry["c2w"], float)[:, 2, 3]
    floor = min(r["floor_height"] for r in rooms)
    margin = 0.02 * max(float(np.ptp(np.asarray(r["outer"], float), axis=0).max()) for r in rooms)
    for r in rooms:
        r.pop("horizon_height", None)
    if heights.min() - margin < floor:
        rooms[0]["horizon_height"] = float(heights.min() - margin)


def check_cited_views(program, count):
    """Every view that a scene program cites as evidence must be one of the `count` context views."""
    frames = [v["frame"] for o in program["objects"] for v in o["evidence_views"]]
    frames += [f for r in program["rooms"] for f in r["evidence_frames"]]
    frames += [f for s in program.get("structures", []) for f in s["evidence_frames"]]
    frames += [
        f for r in program["rooms"] for w in r["walls"] for opening in w["openings"] for f in opening["evidence_frames"]
    ]
    if any(f < 0 or f >= count for f in frames):
        raise ValueError("Program evidence references a nonexistent input frame")


def validate_inventory(program, seed_ids, frame_count):
    """Check a program against the seeds and the views: one box per object, every seed kept or named in an omission,
    new identities marked rgb_, and views that show every object."""
    validate_program(program)
    check_cited_views(program, frame_count)
    if any(o.get("parent_id") is not None for o in program["objects"]):
        raise ValueError("Use one main-body box per physical object; no child components")
    used = {
        sid
        for o in program["objects"] + program.get("structures", []) + program["omissions"]
        for sid in o["source_ids"]
    }
    if set(seed_ids) - used:
        raise ValueError("Unaccounted seed candidates: " + str(sorted(set(seed_ids) - used)))
    if any(sid not in seed_ids and not sid.startswith("rgb_") for sid in used):
        raise ValueError("New visible identities must use an explicit rgb_ source ID")
    missing = [o["id"] for o in program["objects"] if not o["evidence_views"]]
    if missing:
        raise ValueError("Every represented object needs original RGB evidence; missing: " + str(missing))


def bind_doors(program, bindings):
    """Check the door bindings of an answer (which door leaf belongs to which opening). They are kept as a record
    beside the program and do not constrain it: the program is returned as it is, copied."""
    check_schema(bindings, DOOR_BINDINGS)
    return deepcopy(program)


def compile_checked(program, frame, units, scene_id):
    """Compile a program into a scene and build the meshes of its surfaces, so that a program whose geometry cannot
    be exported fails here and not at the export."""
    scene = compile_program(program, frame, units, scene_id)
    scene_geometry(scene)
    return scene


def initial_scene(response, seed, geometry, open_air):
    """The scene of an answer as the refinement session takes it: program, room layout (contract), understanding of
    the spaces and door bindings. Raises ValueError when the answer is not a scene that compiles."""
    frame_count = len(geometry["depth"])
    program = expand_initial_program(response["program"], seed, geometry)
    bindings, understanding = response["door_bindings"], response["understanding"]
    validate_understanding(understanding, frame_count)
    layout = response.get("spatial_contract")
    program = apply_layout(program, layout, frame_count, understanding)
    if open_air:
        ground_below_cameras(program, geometry)
    validate_inventory(program, {o["id"] for o in seed["objects"]}, frame_count)
    program = bind_doors(program, bindings)
    compile_checked(program, seed["scene_frame"], seed["units"], seed["scene_id"])
    return dict(program=program, contract=layout, understanding=understanding, bindings=bindings)


def repair_response(previous, repair):
    """The answer with the agent's repair applied: every edit puts a value at a JSON pointer inside the answer."""
    check_schema(repair, REPAIR_SCHEMA)
    result = deepcopy(previous)
    for edit in repair["edits"]:
        parts = edit["path"].split("/")
        if (
            len(parts) < 3
            or parts[0] != ""
            or parts[1] not in ("program", "door_bindings", "spatial_contract", "understanding")
        ):
            raise ValueError("Repair must address a field inside program/door_bindings/spatial_contract")
        parts = [p.replace("~1", "/").replace("~0", "~") for p in parts[1:]]
        parent = result
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        try:
            value = json.loads(edit["value_json"])
        except json.JSONDecodeError:
            value = edit["value_json"]  # an unquoted string value is still a string
        if isinstance(parent, list) and parts[-1] == "-":  # JSON-pointer append
            parent.append(value)
            continue
        key = int(parts[-1]) if isinstance(parent, list) else parts[-1]
        if isinstance(parent, list) and not 0 <= key < len(parent):
            raise ValueError("Repair array index out of range")
        parent[key] = value
    return result


def observed_extent_room(response, context, frame, frame_count, room_id, label, function, reason, tops=(), **more):
    """Replace the rooms of an answer by one room over the observed extent (canonical frame: X/Y ground axes, Z up)
    that reaches above `tops`. Every edge is unknown, so no wall is built, and the spaces of the answer, which
    carried no geometry, become this one. Returns False when the observed extent is not known."""
    bounds = (context.get("full_scene_observed_surfaces") or {}).get("bounds_world_xyz")
    if not bounds:
        return False
    (x0, y0, _), (x1, y1, z1) = bounds
    pad = 0.05 * max(x1 - x0, y1 - y0, 1e-6)
    frames = sorted({0, frame_count // 2, frame_count - 1})
    floor = -float((frame.get("floor_plane") or {}).get("offset", 0.0))
    response["program"]["rooms"] = [
        dict(
            id=room_id,
            label=label,
            floor_height=floor,
            ceiling_height=float(max([z1, floor, *tops]) + pad),
            outer=[[x0 - pad, y0 - pad], [x1 + pad, y0 - pad], [x1 + pad, y1 + pad], [x0 - pad, y1 + pad]],
            holes=[],
            ceiling_holes=[],
            thickness=float(pad / 5),
            walls=[],
            evidence_frames=frames,
            reason=reason,
            **more,
        )
    ]
    response["understanding"].update(
        spaces=[dict(id=room_id, function=function, coverage="partial", evidence_frames=frames, reason=reason)],
        connections=[],
    )
    response["spatial_contract"] = dict(
        boundaries=[
            dict(room_id=room_id, edge=e, kind="unknown", evidence="inferred", evidence_frames=[], reason=reason)
            for e in range(4)
        ],
        passages=[],
        apertures=[],
    )
    return True


def open_ground(response, context, frame, frame_count):
    """Ground for an open-air answer that has objects but no room: one open-sky room over the observed extent, higher
    than every object. Returns False when the observed extent is not known."""
    tops = [
        o["box"]["translation"][2] + o["box"]["scale"][2] / 2 for o in response["program"]["objects"] if o.get("box")
    ]
    reason = "Open ground under the sky over the observed extent; it continues beyond every edge."
    sky = dict(open_sky=True, ground="terrain")
    return observed_extent_room(
        response, context, frame, frame_count, "site", "Open ground", "Open ground of the scene", reason, tops, **sky
    )


def observed_space(response, context, frame, frame_count):
    """Room for an answer whose rooms did not compile after its repair (with few views the agent places objects and
    gives a room no geometry): one room over the observed extent. Its ceiling is a working surface that the export
    leaves out (drop_unseen_surfaces). The objects of the answer stay. Returns False when the observed extent is not
    known."""
    if not observed_extent_room(
        response, context, frame, frame_count, "space", "Observed space", "Observed part of the scene", OBSERVED_EXTENT
    ):
        return False
    response["door_bindings"] = []
    return True


def observed_extent_scene(response, error, seed, geometry, context, open_air, output, record):
    """The initial scene when the repaired answer does not compile either: the observed extent stands in for its
    rooms and its objects stay, instead of losing the run. Should the objects not compile either, the scene keeps
    the room alone and every seed is listed as left out. Raises ValueError(error) when the extent is not known."""
    frame_count = len(geometry["depth"])
    seed_ids = sorted(o["id"] for o in seed["objects"])
    for keep_objects in (True, False):
        if not keep_objects:
            left_out = dict(source_ids=seed_ids, reason="Left out with a proposal that did not compile.")
            response = dict(
                program=dict(
                    schema_version=1,
                    rooms=[],
                    objects=[],
                    structures=[],
                    omissions=[left_out] if seed_ids else [],
                    unresolved=[],
                ),
                understanding=dict(
                    scene_summary="Observed part of the scene.",
                    spaces=[],
                    connections=[],
                    distinctions=[],
                    uncertainties=[],
                    geometry_queries=[],
                ),
            )
        try:
            if not observed_space(response, context, seed["scene_frame"], frame_count):
                raise ValueError(error)
            initial = initial_scene(response, seed, geometry, open_air)
            break
        except (ValueError, KeyError, TypeError):
            if not keep_objects:
                raise ValueError(error) from None
    record.update(rooms_from_observed_extent=True, objects_dropped=not keep_objects)
    write_json(output / "initial_response_fallback.json", response)
    print("[reconstruct] the answer did not compile: the observed extent stands in for its rooms", flush=True)
    return initial


def compose(agent, config, seed, geometry, context, images, output, record, stage):
    """Ask the agent for the initial scene and return it as the refinement session takes it (see initial_scene).

    An answer that does not compile is repaired once by the agent; when the repaired answer does not compile either,
    the observed extent stands in for its rooms (see observed_extent_scene)."""
    open_air = config["environment"] != "indoor"
    schema = initial_schema(open_air)
    prompt = composition_prompt(config, context, open_air) + BUILD_REQUEST
    tick, error = time.monotonic(), ""
    response = agent.call("global_build_0", prompt, images, schema=schema)
    proposed = response.get("program") if isinstance(response, dict) else None
    if isinstance(proposed, dict) and not proposed.get("rooms") and not proposed.get("objects"):
        # an empty program is a refusal, not a proposal: there is nothing in it to repair, so the agent is asked again
        record["composition_retried"] = True
        response = agent.call("global_build_retry", prompt + EMPTY_ANSWER, images, schema=schema)
    for attempt in range(2):
        if attempt:
            tick = time.monotonic()
            repair = agent.call("global_build_repair", REPAIR_REQUEST + error, [], schema=REPAIR_SCHEMA)
            response = repair_response(response, repair)
        write_json(output / f"initial_response_{attempt}.json", response)
        stage("global_agent", tick)
        try:
            if isinstance(response.get("program"), dict):
                response["program"].setdefault("structures", [])
            check_schema(response, schema)
            if open_air and not response["program"]["rooms"]:
                if open_ground(response, context, seed["scene_frame"], len(geometry["depth"])):
                    record["open_ground_added"] = True
            return initial_scene(response, seed, geometry, open_air)
        except ValueError as problem:
            error = (
                "Previous response failed compilation: "
                + str(problem)
                + ". Repair the supplied program while preserving unrelated objects. Shared wall thickness and plane must agree.\nPREVIOUS RESPONSE:\n"
                + json_text(response, indent=None)
            )
    return observed_extent_scene(response, error, seed, geometry, context, open_air, output, record)


def drop_unseen_surfaces(scene):
    """Remove the room surfaces that no view supports: they were working surfaces of the reconstruction, not
    observations. These are the rooms' floors when no view shows the floor (scene_frame.floor_observed is False), and
    the ceiling of the room that stands in for an answer without room geometry (observed_space) while that room is as
    it was made. Building parts (stairs, platforms) stay. Returns whether the scene changed."""
    no_floor = scene["scene_frame"].get("floor_observed") is False

    def unseen(o):
        if o.get("representation") != "layout_surface" or "room_id" not in o["layout_surface"]["provenance"]:
            return False
        return (
            no_floor
            if o["category"] == "floor"
            else o["category"] == "ceiling" and o["layout_surface"]["provenance"].get("assumption") == OBSERVED_EXTENT
        )

    kept = [o for o in scene["objects"] if not unseen(o)]
    changed = len(kept) < len(scene["objects"])
    scene["objects"] = kept
    return changed


def run(config, output):
    """Compose the scene of a run from its proposals and refine it. `config` is the dictionary built in pipeline.py.

    Writes the scene, its review, the viewer and the bundle to `output` (scene.json is the result the later stages
    read) and returns the scene."""
    from ..refinement.session import edit_session  # the refinement imports this module

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    start, record = time.monotonic(), dict(status="running", environment=config["environment"], stages=[])

    def save():
        record["seconds"] = time.monotonic() - start
        write_json(output / "run.json", record)

    def stage(name, tick):
        record["stages"].append(dict(name=name, seconds=time.monotonic() - tick))
        save()

    save()
    agent = agents.make_agent(output / "agent", config["agent"])
    try:
        tick = time.monotonic()
        seed, geometry = load_inputs(config, output)
        seed, too_small = measured_seeds(
            seed, geometry, keep_all=bool(config["user_request"].strip() or config["requested_instances"])
        )
        record["seeds_too_small"] = len(too_small)
        if too_small:
            write_json(output / "seeds_too_small.json", too_small)
        context, images = scene_evidence(config, seed, geometry, output)
        stage("prepare_evidence", tick)

        initial = compose(agent, config, seed, geometry, context, images, output, record, stage)
        scene, refinement = edit_session(config, output, agent, initial, seed, geometry, stage)
        if drop_unseen_surfaces(scene):
            write_json(output / "scene.json", scene)

        tick = time.monotonic()
        frames = export_viewer(scene, config["input_manifest"], output / "geometry.npz", output / "viewer.html")
        export_bundle(scene, output / "bundle", camera_frames=frames)
        stage("final_export", tick)
        record.update(status="completed", quality=scene["quality"], refinement=refinement, agent_calls=agent.calls)
        save()
        return scene
    except BaseException as error:
        record.update(status="failed", error=str(error), agent_calls=agent.calls)
        save()
        raise
