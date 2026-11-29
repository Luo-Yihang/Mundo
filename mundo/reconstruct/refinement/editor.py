"""The scene editor: the state behind the agent's tools.

`SceneEditor` keeps the scene of a refinement as numbered revisions. A revision is the editable state (the scene
program, the room layout, the understanding of the spaces and the door bindings), the scene compiled from it, its
diagnostics and its export, in a folder of its own. The tools inspect the current revision, render it over the
views, measure the views, and commit a new revision by an edit, a numerical fit or a rollback. The pipeline commits
its own corrections (the fit to depth, the free-space carve) and runs its numeric check through the same editor.
"""

import time
from copy import deepcopy
from pathlib import Path

from ...program.mesh import export_bundle
from ..composition.compose import bev_image, bind_doors, compile_checked, validate_inventory
from ..composition.program import array_of, check_arguments, record_of, world_basis
from ..composition.spaces import QUERIES, apply_layout, check_layout, measure_pixels, validate_understanding
from ..composition.structure import fit_to_depth
from ..io import load_arrays, read_json, write_json
from ..views import image_paths
from .alignment import blocking_views, cameras_inside, carve_objects, checkable, overlapping_kinds, score_objects
from .alignment import seen_through, solid_body, triage, view_shares
from .assessment import ASSESSMENTS, default_assessments, geometry_signature, validate_assessment
from .edges import EDGE_SCHEMA, corner_guides
from .feedback import render_feedback
from .fit_edges import optimize_edges
from .fit_layout import LAYOUT_OBSERVATIONS, optimize_layout
from .fit_points import fit_objects
from .inspect import inspect_object
from .program_edit import run_code_edit
from .review import diagnostics
from .server import content

TEXT = {"type": "string"}
INT = {"type": "integer"}
FRAMES = array_of(INT)
CLOSING_TOOLS = ("render_views", "assess_alignment")  # what the agent may still call once a session's budget is used
SEEN_THROUGH_SHARE = 0.35  # share of a solid body's box that the views look through, from which the box is flagged
BLOCKED_VIEW_SHARE = 0.25  # share of a view that a box hides although the view sees past it, from which it is flagged
SMALL_VIEW_SHARE = 0.02  # share of a view below which an object counts as small in that view


def _tool(name, description, properties, readonly=False):
    """The MCP definition of a tool."""
    hints = dict(readOnlyHint=readonly, destructiveHint=False, idempotentHint=readonly, openWorldHint=False)
    return dict(name=name, description=description, inputSchema=record_of(properties), annotations=hints)


# The tools, in the order the agent is told of them. fit_to_points is offered only when the proposals have instance
# masks.
TOOLS = [
    _tool(
        "inspect_scene",
        "Get the current version, native transforms, semantic program, connectivity, constraints and available editing code examples.",
        {},
        True,
    ),
    _tool(
        "render_views",
        "Return full-resolution instance-colored RGB overlays at selected calibrated cameras and named corner predictions. Never treat predictions as observations.",
        dict(frames=FRAMES),
        True,
    ),
    _tool(
        "inspect_object",
        "Show enlarged instance-colored RGB overlay with target contour highlighted and neighboring objects retained. Use to verify each visible body boundary and instance ownership; crop is a display aid, never a fit target.",
        dict(object_id=TEXT, frames=FRAMES),
        True,
    ),
    _tool(
        "inspect_rgb",
        "Show unannotated original RGB at selected frames when overlay obscures physical boundaries or identity.",
        dict(frames=FRAMES),
        True,
    ),
    _tool(
        "query_geometry",
        "Measure ORIGINAL RGB normalized uv in [0,1], not pixel indices or crop coordinates; return depth/world points and crops. Depth is fallible.",
        dict(queries={**QUERIES, "maxItems": 16}),
        True,
    ),
    _tool(
        "edit_program",
        "Execute Python edits on the boxes of the scene program (objects) and on its records, then compile/export transactionally. Return actual diagnostics; does not imply acceptance.",
        dict(expected_revision=INT, code=TEXT, reason=TEXT, evidence_frames=FRAMES),
    ),
    _tool(
        "optimize_edges",
        "Refine a misaligned upright body using matched real finite RGB edges. Use after semantic/body corrections when reliable correspondences exist. No 2D bbox envelope fit. Returns before/after views.",
        dict(
            expected_revision=INT,
            annotations=EDGE_SCHEMA,
            parameters=array_of({"type": "string", "enum": ["x", "y", "z", "sx", "sy", "sz", "yaw"]}),
            reason=TEXT,
        ),
    ),
    _tool(
        "fit_to_points",
        'Refit boxes to the 3D points of their own instance masks, lifted through predicted depth in every supporting view. Dense evidence, no clicks: works for curved and irregular bodies. mode "tight" replaces a box by the upright box of its points (use when the body is well seen); mode "contain" keeps the box and only grows it until it holds the points (use for a box that cuts off part of the body). Several objects per call. A fit is committed per object only when the current box fails the numeric check on its own object (mask coverage under 70% or under 60% of its points inside) and the fit agrees clearly better without a large volume change; a box that already passes is never refitted, because visible points do not bound the unseen side of a body. Returns the verdict per object and before/after views.',
        dict(
            expected_revision=INT,
            object_ids=array_of(TEXT),
            mode={"type": "string", "enum": ["tight", "contain"]},
            reason=TEXT,
        ),
    ),
    _tool(
        "rollback",
        "Restore a prior scene version as a new recorded revision; re-render to judge it.",
        dict(expected_revision=INT, target_revision=INT, reason=TEXT),
    ),
    _tool(
        "optimize_layout",
        "Local wall/floor/ceiling plane fit using reliable ORIGINAL RGB pixels on opaque surfaces in >=3 views, >=2 points per view. Keeps topology and shared junctions. Do not annotate glass, mirrors or inferred surfaces.",
        dict(expected_revision=INT, annotations=LAYOUT_OBSERVATIONS, reason=TEXT),
    ),
    _tool(
        "assess_alignment",
        "Per-object visual alignment and separate optimization decision for the objects you changed or judged. Objects you leave out are recorded by the pipeline: aligned when they pass the numeric box-versus-mask check, otherwise unassessed; the final reviewer judges them again. Do not spend the session assessing every object. Retained entries are geometry evidence, final whole-scene review checks occlusion. visual_status judges body placement; insufficient_evidence means fitting is unsupported, not necessarily visually wrong. Render current evidence views first. Use optimized only after an actual fit; unresolved cases need concrete reasons.",
        dict(expected_revision=INT, objects=ASSESSMENTS),
    ),
]

# What inspect_scene tells the agent about editing.
DOOR_BINDING_FIELDS = ["object_id", "room_id", "edge", "opening_index", "hinge_side", "evidence_frames", "reason"]
DOOR_CATEGORIES = "door/door_leaf for opaque leaves; glass_door for a movable glazed leaf. Bindings are optional metadata and never snap geometry. glass_panel is a fixed panel."
CODE_HELP = 'objects[object_id] is the box of that scene program object with native transforms: .location XYZ, .scale FULL dimensions, .rotation_quaternion wxyz. .rotation_mode="XYZ" then .rotation_euler for radians. Variables, helper functions, comprehensions, arithmetic, if/for, deepcopy, math and Vector/Quaternion/Euler supported. No imports or filesystem. program, contract, understanding, bindings are editable dict/list records. Change rooms/walls/openings through program; change contract for matching boundary classifications. Native transform changes are read back automatically; program changes compile into the scene. Explicit support/yaw relations apply; clear them when contradicted by RGB. Door associations never constrain the pose. New objects: deepcopy an existing program object to preserve its exact schema, then replace id/label/category/source_ids/box/reason and clear parent_id/support/yaw_relation as appropriate. evidence_views is a list of {frame: integer, bbox: [xmin,ymin,xmax,ymax]} in normalized original RGB; never omit bbox or add fields. New visible source IDs start rgb_. Deletions retain source accounting. No mesh/material edits in this bbox editor. Example: o=objects["object_id"]; o.location.x += 0.1. For a corrected semantic hypothesis edit contract with evidence/reason; versions preserve the old claim.'
DIAGNOSTICS_NOTE = "Diagnostics, not ground truth. A hypothesized path collision or missing corner annotation is not proof of impossible physical geometry. Revise hypotheses explicitly with RGB evidence, never erase failures silently."
SESSION_OVER = "Editing session budget reached. Do not start more edits/queries. Call assess_alignment for the objects you changed or judged (others are recorded by the pipeline), then finish; the pipeline will review and continue unresolved work."


class SceneEditor:
    """The revisions of one scene and the tools on them.

    state: the scene the composition left (program, contract, understanding, bindings); it becomes revision 0.
    seed: the proposals, for the scene frame, the units and the ids an object may cite as its sources.
    geometry, manifest: cameras and depth of the views, and the manifest that lists their images.
    output: the folder of the revisions, the tool call record and the files the tools write.
    max_actions: tool calls the agent has in all; begin_session sets the budget of one session.
    proposal_masks, mask_rows: the instance masks of the proposals and the rows of each proposal among them. With
    them the editor checks boxes against masks (numeric_check) and offers the point fit.
    """

    def __init__(
        self,
        state,
        seed,
        geometry,
        manifest,
        output,
        *,
        max_actions=48,
        proposal_masks=None,
        mask_rows=None,
    ):
        self.seed = seed
        self.geometry = geometry
        self.manifest = manifest
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        if type(max_actions) is not int or not 1 <= max_actions <= 128:
            raise ValueError("max_editor_actions must be an integer in 1..128")
        self.max_actions = max_actions
        self.mask_rows = mask_rows or {}
        self.masks = load_arrays(proposal_masks) if proposal_masks and self.mask_rows else None
        self.tools = [t for t in TOOLS if t["name"] != "fit_to_points" or self.masks is not None]
        self.calls = 0  # tool calls so far, refused ones included
        self.call_records = []  # the record of every tool call, also written to tool_calls.json
        self.session_start_calls = 0
        self.session_limit = None
        self.session_deadline = None
        self.revision = -1
        self.rendered = {}  # revision -> views rendered of it
        self.alignment = None  # the assessment of the objects of the current revision, once there is one
        self.optimized = {}  # object id -> report of its last edge fit, and the geometry the fit left it with
        self.commit(state, "initial", dict(reason="Input scene; not accepted as ground truth"))

    def begin_session(self, max_actions, seconds):
        """Start a session: after `max_actions` further tool calls or `seconds`, only the closing tools are served."""
        self.session_start_calls = self.calls
        self.session_limit = max_actions
        self.session_deadline = time.monotonic() + seconds

    @property
    def folder(self):
        """The folder of the current revision."""
        return self.output / f"revision_{self.revision:03d}"

    # ---- revisions

    def compile_state(self, state):
        """The scene that `state` describes. Raises ValueError when the state is not a valid scene."""
        n = len(self.geometry["depth"])
        validate_understanding(state["understanding"], n)
        program = apply_layout(state["program"], state["contract"], n, state["understanding"])
        validate_inventory(program, {o["id"] for o in self.seed["objects"]}, n)
        program = bind_doors(program, state["bindings"])
        scene = compile_checked(program, self.seed["scene_frame"], self.seed["units"], self.seed["scene_id"])
        scene["spatial_contract"] = deepcopy(state["contract"])
        return scene

    def diagnose(self, scene, state):
        """Diagnostics of a compiled scene: walls, overlaps of objects, and the passages between the spaces."""
        result = diagnostics(scene, self.geometry)
        result["spatial"] = check_layout(scene, state["contract"], self.geometry)
        result["interpretation"] = DIAGNOSTICS_NOTE
        return result

    def commit(self, state, operation, detail):
        """Make `state` the next revision: compile it, export it, and keep it in the folder of the revision.
        Assessments of objects that the change leaves as they were are carried over. Raises, and leaves the current
        revision in place, when the state does not compile or export."""
        scene = self.compile_state(state)
        revision = self.revision + 1
        folder = self.output / f"revision_{revision:03d}"
        # written under another name first: the folder of a revision exists only when the revision is complete
        pending = self.output / f"pending_{self.calls:03d}_{time.time_ns()}"
        pending.mkdir()
        try:
            diagnostic = self.diagnose(scene, state)
            export_bundle(scene, pending / "bundle")
            write_json(pending / "state.json", state)
            write_json(pending / "scene.json", scene)
            write_json(pending / "diagnostics.json", diagnostic)
            write_json(
                pending / "operation.json",
                dict(operation=operation, detail=detail, previous_revision=self.revision, revision=revision),
            )
            pending.rename(folder)
        except BaseException as error:
            write_json(pending / "failed.json", dict(error=str(error)))
            raise
        retained = self.retained_assessments(state, scene)
        self.revision = revision
        self.state = deepcopy(state)
        self.scene = scene
        self.diagnostic = diagnostic
        self.alignment = None
        if retained:
            self.alignment = dict(
                revision=self.revision,
                objects=retained,
                complete={e["object_id"] for e in retained} == {o["id"] for o in state["program"]["objects"]},
                unresolved=[e["object_id"] for e in retained if e["visual_status"] != "aligned"],
            )
            write_json(folder / "alignment.json", self.alignment)
        self.rendered[self.revision] = set()
        return dict(revision=self.revision, diagnostics=diagnostic)

    def retained_assessments(self, state, scene):
        """The assessments of the current revision that still hold for `state` and its compiled `scene`: those of
        objects whose record and box are the same, provided nothing but objects changed."""
        if self.alignment is None:
            return []
        old, new = self.state["program"], state["program"]
        if {k: v for k, v in old.items() if k != "objects"} != {k: v for k, v in new.items() if k != "objects"}:
            return []
        if self.state["contract"] != state["contract"]:
            return []
        old_objects = {o["id"]: o for o in old["objects"]}
        new_objects = {o["id"]: o for o in new["objects"]}
        return [
            entry
            for entry in self.alignment["objects"]
            if entry["object_id"] in new_objects
            and old_objects.get(entry["object_id"]) == new_objects[entry["object_id"]]
            and geometry_signature(self.scene, entry["object_id"]) == geometry_signature(scene, entry["object_id"])
        ]

    # ---- what the pipeline does through the editor

    def fit_to_depth(self):
        """Walls onto the surfaces the depth maps observe, openings where the views see past them, as one revision.
        Returns the report of the fit."""
        state, report = fit_to_depth(self.state, self.geometry, self.seed["scene_frame"])
        if state != self.state:
            self.commit(state, "fit_layout", report)
        return report

    def carve_free_space(self):
        """Cut the boxes of solid bodies back to the part that no input view looks through, as one revision: buildings,
        vegetation and infrastructure in scenes with open sky, structural members in every scene. Returns the report,
        or None when nothing was cut."""
        candidate, report = carve_objects(
            self.state, self.scene, self.geometry, world_basis(self.seed["scene_frame"])[:, 2], open_air=self.open_air()
        )
        if not report["objects"]:
            return None
        self.commit(candidate, "carve_free_space", report)
        return report

    def open_air(self):
        """Whether a space of the scene lies under the open sky."""
        return any(r.get("open_sky") for r in self.state["program"]["rooms"])

    def numeric_check(self):
        """The check of the boxes of the current revision against the instance masks and the depth of the views: the
        scores per object, the objects that need attention with the reason in words, and the objects that pass.
        None without instance masks."""
        if self.masks is None:
            return None
        rows = checkable(self.state["program"]["objects"], self.mask_rows)
        boxes = [o for o in self.scene["objects"] if o["id"] in rows]
        scores = score_objects(boxes, rows, self.masks, self.geometry, points=True)
        flagged = triage(scores)
        open_air = self.open_air()
        if open_air:  # under the open sky, no box may hold a camera of the views
            inside = cameras_inside(boxes, self.geometry)
            flagged = [
                dict(
                    object_id=k,
                    frames=v[:4],
                    reason=f"the camera of frame {v[0]} stands inside this box: the box fills space that was free; shrink it, split it or remove it",
                )
                for k, v in inside.items()
            ] + [f for f in flagged if f["object_id"] not in inside]
        # nor may the box of a solid body fill space that the views look through
        named = {f["object_id"] for f in flagged}
        flagged += [
            dict(
                object_id=k,
                frames=v["frames"],
                reason=f"the cameras look through {round(100 * v['share'])}% of this box to what lies behind it: the box is displaced, too large or fills an opening; move it onto its body, shrink it or remove it",
            )
            for k, v in seen_through([o for o in boxes if solid_body(o, open_air)], self.geometry).items()
            if v["share"] >= SEEN_THROUGH_SHARE and k not in named
        ]
        named = {f["object_id"] for f in flagged}
        for a, b, share in overlapping_kinds(boxes):
            flagged.append(
                dict(
                    object_id=a,
                    reason=f"{round(100 * share)}% of the footprint of this box or of {b}, of the same kind, lies in the other: a group box swallowed its neighbour or one body has two boxes; make them separate or merge them",
                )
            )
            named.add(a)
        for k, (frame, share) in blocking_views(boxes, self.geometry, min_share=BLOCKED_VIEW_SHARE).items():
            if k in named:
                continue
            flagged.append(
                dict(
                    object_id=k,
                    frames=[frame],
                    reason=f"this box covers {round(100 * share)}% of frame {frame} although that view sees past it: it is too large, misplaced, or the body is open; shrink or move it, or leave the body out",
                )
            )
            named.add(k)
        small = {k: v for k, v in view_shares(boxes, self.geometry).items() if v < SMALL_VIEW_SHARE and k not in named}
        return dict(
            revision=self.revision,
            scores=scores,
            attention=flagged,
            passing=sorted(set(scores) - named),
            small_in_every_view={k: round(100 * v, 1) for k, v in small.items()},
        )

    # ---- views

    def check_frames(self, frames):
        """Refuse anything but a non-empty list of distinct views."""
        if (
            not frames
            or len(frames) > len(self.geometry["depth"])
            or len(set(frames)) != len(frames)
            or any(type(f) is not int or not 0 <= f < len(self.geometry["depth"]) for f in frames)
        ):
            raise ValueError("Supply unique valid original frame indices")

    def render(self, frames):
        """Render the current revision over the views `frames`; a view is rendered once per revision. Returns what
        the agent is told about the images (with the corner numbers of the boxes in these views), and the images."""
        self.check_frames(frames)
        folder = self.folder / "renders"
        missing = [f for f in frames if f not in self.rendered[self.revision]]
        if missing:
            render_feedback(self.scene, self.manifest, self.geometry, missing, folder)
        self.rendered[self.revision].update(frames)
        return dict(
            revision=self.revision,
            frames=frames,
            predictions=corner_guides(self.scene, self.geometry, frames),
            warnings="Projected corner numbers are hypotheses. Match only genuinely visible physical edges on ORIGINAL RGB.",
        ), [folder / f"{f:04d}_overlay.jpg" for f in frames]

    # ---- tool calls

    def call(self, name, arguments):
        """Run one tool call of the agent and return its result in MCP form. A call that is refused or fails is
        answered with the reason and leaves the current revision in place. Every call is recorded."""
        started = time.monotonic()
        self.calls += 1
        record = dict(call=self.calls, name=name, arguments=deepcopy(arguments), revision_before=self.revision)
        try:
            self.check_call(name, arguments)
            result, images = getattr(self, "tool_" + name)(arguments)
            record.update(success=True, result=result, images=[str(p) for p in images])
            return content(result, images)
        except Exception as error:
            record.update(success=False, error=str(error))
            text = f"{type(error).__name__}: {error}. Current committed revision: {self.revision}."
            return dict(content=[dict(type="text", text=text)], isError=True)
        finally:
            record.update(revision_after=self.revision, seconds=time.monotonic() - started)
            self.call_records.append(record)
            write_json(self.output / "tool_calls.json", self.call_records)

    def check_call(self, name, arguments):
        """Refuse a call of an unknown tool, with invalid arguments, beyond the budget, on a revision that is no
        longer the current one, or without a reason."""
        schema = next((t["inputSchema"] for t in self.tools if t["name"] == name), None)
        if schema is None:
            raise ValueError("Unknown scene tool")
        check_arguments(arguments, schema, name)
        if self.calls > self.max_actions:
            raise ValueError("Tool action budget exhausted; report remaining issues")
        session_over = self.session_limit is not None and (
            self.calls - self.session_start_calls > self.session_limit or time.monotonic() > self.session_deadline
        )
        if session_over and name not in CLOSING_TOOLS:
            raise ValueError(SESSION_OVER)
        if "expected_revision" in arguments and arguments["expected_revision"] != self.revision:
            raise ValueError(f"Stale edit: current revision is {self.revision}")
        if "reason" in arguments and not arguments["reason"].strip():
            raise ValueError("State the RGB-grounded reason")

    # Each tool returns its result for the agent and the images that go with it.

    def tool_inspect_scene(self, a):
        path = bev_image(self.scene, self.geometry, self.folder / "bev.png")
        return dict(
            revision=self.revision,
            frame_count=len(self.geometry["depth"]),
            state=self.state,
            door_binding_fields=DOOR_BINDING_FIELDS,
            door_categories=DOOR_CATEGORIES,
            native_objects=[
                {k: o[k] for k in ("id", "translation", "rotation", "scale")}
                for o in self.scene["objects"]
                if o.get("representation", "box") == "box"
            ],
            diagnostics=self.diagnostic,
            alignment_assessment=self.alignment,
            optimization_attempts=self.optimized,
            code_help=CODE_HELP,
        ), [path]

    def tool_render_views(self, a):
        return self.render(a["frames"])

    def tool_inspect_object(self, a):
        self.render(a["frames"])
        return inspect_object(self, a["object_id"], a["frames"])

    def tool_inspect_rgb(self, a):
        self.check_frames(a["frames"])
        paths = image_paths(self.manifest)
        return dict(frames=a["frames"], view="original RGB; no proxy or labels"), [paths[f] for f in a["frames"]]

    def tool_query_geometry(self, a):
        results, images = measure_pixels(
            a["queries"], self.geometry, self.manifest, self.output / f"query_{self.calls:03d}"
        )
        return dict(revision=self.revision, measurements=results), images

    def tool_edit_program(self, a):
        _, before = self.render(a["evidence_frames"])
        candidate = run_code_edit(self.scene, self.state, a["code"], self.output / f"code_{self.calls:03d}")
        native = candidate.pop("native_transform_edits", [])
        if candidate == self.state:
            return dict(revision=self.revision, changed=False), []
        result = self.commit(candidate, "edit_program", a)
        result["native_transform_edits"] = native
        view, after = self.render(a["evidence_frames"])
        result["rendered_frames"] = view["frames"]
        result["actual_program"] = self.scene["world_program"]
        result["image_order"] = "BEFORE views, then AFTER views; identical frames and cameras"
        return result, [*before, *after]

    def tool_optimize_edges(self, a):
        candidate, report = optimize_edges(
            self.state, self.geometry, self.compile_state, a["annotations"], a["parameters"]
        )
        frames = sorted({v["frame"] for annotation in a["annotations"] for v in annotation["views"]})
        _, before = self.render(frames)
        if report["accepted"]:
            # the walls of the fitted scene are reported with the fit; they are not a condition of it
            report["wall_diagnostics"] = self.diagnose(self.compile_state(candidate), candidate)["walls"]
            self.commit(candidate, "optimize_edges", dict(**a, optimization=report))
        self.optimized[report["object_id"]] = dict(
            signature=geometry_signature(self.scene, report["object_id"]), report=report
        )
        write_json(self.output / f"optimization_{self.calls:03d}.json", report)
        _, after = self.render(frames)
        return dict(
            revision=self.revision, optimization=report, image_order="before views, then after views", frames=frames
        ), [*before, *after]

    def tool_fit_to_points(self, a):
        candidate, report = fit_objects(
            self.state, self.scene, self.mask_rows, self.masks, self.geometry, a["object_ids"], a["mode"]
        )
        frames = report["frames"] or [0]
        _, before = self.render(frames)
        if report["accepted"]:
            self.commit(candidate, "fit_to_points", dict(**a, fit=report))
        write_json(self.output / f"point_fit_{self.calls:03d}.json", report)
        _, after = self.render(frames)
        return dict(revision=self.revision, fit=report, image_order="before views, then after views", frames=frames), [
            *before,
            *after,
        ]

    def tool_optimize_layout(self, a):
        frames = sorted({v["frame"] for annotation in a["annotations"] for v in annotation["views"]})
        candidate, report = optimize_layout(self.state, self.geometry, self.compile_state, a["annotations"])
        _, before = self.render(frames)
        if report["accepted"]:
            self.commit(candidate, "optimize_layout", dict(**a, optimization=report))
        write_json(self.output / f"layout_optimization_{self.calls:03d}.json", report)
        _, after = self.render(frames)
        return dict(revision=self.revision, optimization=report, frames=frames, image_order="before, after"), [
            *before,
            *after,
        ]

    def tool_rollback(self, a):
        target = a["target_revision"]
        if not 0 <= target < self.revision:
            raise ValueError("Rollback target must be a previous committed revision")
        return self.commit(read_json(self.output / f"revision_{target:03d}/state.json"), "rollback", a), []

    def tool_assess_alignment(self, a):
        check = self.numeric_check()
        object_ids = [o["id"] for o in self.state["program"]["objects"]]
        # an object the agent leaves out is recorded with the outcome of the numeric check
        defaults = default_assessments(check, object_ids, len(self.geometry["depth"])) if check is not None else ()
        self.alignment = validate_assessment(self, a["objects"], defaults)
        write_json(self.folder / "alignment.json", self.alignment)
        return self.alignment, []
