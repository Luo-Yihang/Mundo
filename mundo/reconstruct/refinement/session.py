"""Render-and-compare refinement of the composed scene.

The scene is rendered over the context views and handed to the agent in editing sessions: the agent inspects the
overlays and corrects the scene with the tools of the SceneEditor (edits, fits to image edges and to 3D points,
rollback). After each session a separate read-only call of the agent reviews the result; its issues open the next
session, until a review accepts the scene or the budget is used. Every revision the editor commits is a complete
scene, so a session that is cut short costs that session and not the run.
"""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from ...agents import AgentError
from ..composition.compose import bev_image
from ..composition.program import record_of, world_basis
from ..geometry.transforms import box_corners, project_points
from ..io import fingerprint, json_text, read_json, write_json
from .alignment import hidden_obstacles
from .assessment import ASSESSMENTS, default_assessments, geometry_signature, validate_assessment
from .editor import SceneEditor
from .review import REVIEW_SCHEMA, review_sheets, validate_review
from .server import EditorServer
from .stopping import actionable_issues, stopping_reason

OVERVIEW_ALL_VIEWS = 12  # a capture with up to this many views is attached whole
OVERVIEW_MAX_VIEWS = 20  # views attached from a longer capture, at most
OVERVIEW_VIEWS_PER_OBJECT = 2  # attached views in which every object should appear
MIN_EDITING_SECONDS = 60  # with less of the time budget left, no editing session starts
SESSION_GRACE_SECONDS = 75  # time the agent keeps after the editing deadline to close the session itself
REVIEW_TOOLS = {"render_views", "inspect_object", "inspect_rgb"}  # the review can look closer but not edit

SESSION_SCHEMA = record_of(
    dict(summary={"type": "string"}, remaining_issues={"type": "array", "items": {"type": "string"}})
)

EDITING_PROMPT = """
INTERACTIVE EDITING SESSION. You have executable scene_editor tools; USE THEM.
ALIGNMENT IS A BOUNDARY CORRESPONDENCE TASK, NOT AN INSTANCE-COUNT OR ROUGH-LOCATION CHECK.
For each visible body, compare the projected left/right/top/bottom boundaries and neighboring-instance dividers against physical RGB edges. A box extending substantially into a different body's visible region, outside its own silhouette, or leaving a large portion of its body uncovered is a MAJOR alignment error, even if its count, label, row or approximate position is correct. Real overlap and occlusion are allowed only where the RGB supports them. Choose object IDs and evidence frames yourself; do not infer correctness from the current program reasons.
Before numerical fine-tuning or spending repeated calls on one object, identify the largest visible boundary discrepancies across the scene. Prioritize the user's requested instances. State the specific object, frame, boundary and offset direction, then execute a supported correction. 'Broadly aligned', 'correct column' or 'separate box' alone cannot justify an aligned decision. Use inspect_object for detail and inspect_rgb when an overlay hides physical evidence. Verify before/after overlays and another view; roll back regressions.
The pipeline supplies ALL current instance-colored RGB overlay views before editing. Inspect this entire overview first, then inspect_scene and use edit_program to fix supported errors. Request render_views or inspect_object for local detail when needed.
You may freely choose optional optimize_edges for local refinement ONLY if actual
finite physical edges can be identified in multiple original RGB views. A per-object numerical refinement decision is REQUIRED. If a body remains misaligned and
real multi-view edges are identifiable, execute optimize_edges. First fix semantic/body/topology
errors through code. If straight-edge evidence is insufficient, use inspect_object and edit_program for supported visual position/size/yaw corrections. Only stop for genuinely ambiguous geometry, not because a curved body cannot be edge-fitted. Never match 2D detection
box envelopes. You can query RGB-D for more evidence, and rollback a bad edit.
Read the code_help from inspect_scene. Code changes native box transforms or
the semantic program/topology; all edits return actual rendered images. Re-check
the edited result, including neighboring views, rather than promise future edits.
Building parts that a room outline does not describe live in program['structures'] (see the build rules); edit them there, as records
with id, label, surface, source_ids, points, depth, evidence_frames, reason. A column or a stair is never an object box: if you find one, replace it by a structure.
Understand the entire environment and its free spaces. Functional zones are not
automatically enclosed rooms. Do not block observed corridors or replace glass
with opaque walls. Main body boxes should remain clean, compact and recognizable.
Missing real objects must be restored. No deletion merely to improve diagnostics.
The old spatial contract is a hypothesis, not ground truth. You can correct wrong
path geometry, width estimates, or semantic assumptions through code with a
specific RGB-grounded reason; the old versions remain recorded. Do not move an
observed correct object merely to accommodate an invented path. Depth, glass and
mirror geometry can be unreliable. Distinguish missing measurement from wrong
geometry. An intersection of two coarse object envelopes is a diagnostic, not
automatic evidence that the real objects intersect. Inspect it in RGB/proxy.
Before finishing, inspect the changed objects in focused evidence views. Use inspect_object
for small or partially occluded bodies, including furniture nested under other furniture.
The pipeline independently reviews ALL input frames; do not duplicate a full-frame sweep merely for bookkeeping. Do not finish with only proposed edits or a
list of obvious fixable issues. Use available tools to execute justified fixes.
Batch independent edits in one edit_program call where possible. Retained assessments in inspect_scene remain valid for unchanged objects.
Inspect each visible instance against its own physical body, including all visible boundary sides and its separation from neighboring instances. Colors and ID labels identify hypotheses, not observations. Choose problem objects and evidence frames yourself from the complete overview. Do not assume same-category neighbors share one continuous envelope. Distinguish real overlap from a box covering another object's body using original RGB and multiple views.
Prioritize obvious missing/merged bodies and gross scope/placement errors across the whole scene before numerical refinement of small offsets. After every edit compare the returned BEFORE and AFTER views; use an additional view to check regressions. Correct or roll back a candidate that worsens body ownership or alignment. Do not blame camera/depth errors solely because multiple boxes are wrong: first check actual image evidence and plausible shared geometry corrections.
Batch independent supported corrections in one edit_program call. Verify changed objects in local views.
You may use assess_alignment to retain intermediate decisions, but do not spend the editing window writing
assessments for every unchanged object: the independent final reviewer assesses every object using all final renders.
Final text must honestly list unresolved issues. No action is needed merely to
demonstrate an optimizer. All labels/reasons in English. The pipeline will perform
an independent read-only review of your actual final revision.
"""
EDITING_TASK = (
    "\nCURRENT USER TASK SCOPE:\n"
    "Improve main-body alignment; close known rooms locally while retaining unknown frontiers of partially observed adjacent spaces."
    "\nUser reconstruction request: "
)
OVERLAY_NOTE = "\nReview images use distinct stable instance colors and IDs; model-conditioning exports retain opaque unlit class colors. Keep glass semantics if observed, but never infer glass from an old label or add transparency. One main-body box per physical object; do not split chairs into parts. Overlapping furniture envelopes are allowed when RGB placement is correct.\n"
REVIEW_FEEDBACK = "\nINDEPENDENT REVIEW OF CURRENT VERSION. Re-inspect these views and USE EDITING TOOLS to correct supported errors:\n"

REVIEW_PROMPT = """
    FINAL INDEPENDENT READ-ONLY REVIEW. The attached images show the exact current
    exported geometry, with full-resolution instance-colored RGB overlays. Inspect every
    attached frame and the BEV; list in checked_frames the frames you actually inspected. Frames that are not attached can be requested with render_views. Judge semantic completeness, object scope/placement, free space,
    glass/doors/walls and RGB alignment. Numbers are diagnostics, not ground truth. Report
    blocking issues and actionable object IDs/frames honestly.
    Do not equate correct counts, separate instances or approximate placement with alignment. Check visible left/right/top/bottom outlines AND adjacent-instance dividers. A box visibly crossing into a neighboring body's region without RGB-supported overlap, or substantially missing/exceeding its own body, is a major error. For each assessment, cite concrete visible boundaries and frame evidence, not generic statements of correct location. Use the read-only inspect_object/render_views/inspect_rgb tools to resolve uncertainty or verify a claimed pass; these tools cannot change geometry.
    """
ASSESS_FLAGGED = """Return assessments for every object under attention in the ALIGNMENT CHECK, every object that check does not list as passing, and every object you judge misaligned or uncertain (exclude generated architecture). A passing object you leave out is recorded as aligned on the numeric check plus your review of the overlays without objection, so look at each one before omitting it."""
ASSESS_ALL = """Also return assessments for EVERY program object exactly once (exclude generated architecture)."""
REVIEW_PROMPT_END = """
    Use two or more checked evidence frames, concise reasons, visual_status aligned/misaligned/uncertain,
    and a separate decision aligned/optimized/insufficient_evidence/needs_semantic_edit.
    Only IDs listed in CURRENT FITTED OBJECTS may use optimized; an attempted fit does not prove visual alignment.
    Judge RGB body placement, not whether every geometric corner is a visible physical corner.
    Opaque main-body boxes can hide contained objects; that is not by itself wrong placement. Do not accept a scene
    just because compilation or numerical checks passed. No edits in this call. Write the review in English.
    """


def edit_session(config, output, agent, initial, seed, geometry, stage):
    """Refine the composed scene `initial` by render-and-compare: editing sessions of the agent, each followed by an
    independent review, until a review accepts the scene or the budget is used.

    Returns the final scene and a short record of the refinement."""
    check_budget(config)
    editor = SceneEditor(
        initial,
        seed,
        geometry,
        config["input_manifest"],
        output / "editor",
        max_actions=config["max_editor_actions"],
        proposal_masks=config["proposal_masks"],
        mask_rows=seed["mask_rows"] if "mask_rows" in seed else seed["provenance"]["mask_rows"],
    )
    rules = (Path(__file__).parents[1] / "prompts/rules.md").read_text()
    instructions = rules + EDITING_PROMPT + EDITING_TASK + config["user_request"] + OVERLAY_NOTE
    start = time.monotonic()
    deadline = start + config["max_edit_seconds"]
    history, feedback = [], ""
    stagnant = 0  # editing sessions in a row that left the objects as they were
    for index in range(config["max_editor_sessions"]):
        tick = time.monotonic()
        objects_before = fingerprint(editor.scene["objects"])
        edited = editing_session(index, editor, agent, config, output, geometry, instructions + feedback, deadline)
        stage("editing_session", tick)

        tick = time.monotonic()
        review, check = independent_review(index, editor, agent, config, output, geometry, rules)
        stage("review", tick)

        unchanged = fingerprint(editor.scene["objects"]) == objects_before
        stagnant = stagnant + edited if unchanged else 0
        elapsed = time.monotonic() - start
        stop = stopping_reason(
            review,
            edited=edited,
            calls=editor.calls,
            max_actions=editor.max_actions,
            elapsed=elapsed,
            max_seconds=config["max_edit_seconds"],
            stagnant=stagnant,
            patience=config["no_progress_patience"],
            sessions=index + 1,
            max_sessions=config["max_editor_sessions"],
        )
        history.append(
            dict(session=index, revision=editor.revision, calls=editor.calls, elapsed_seconds=elapsed, stop_reason=stop)
        )
        write_json(output / "review_progress.json", history)
        if stop:
            break
        feedback = REVIEW_FEEDBACK + json_text(review, indent=None)

    scene = final_scene(editor, config, output, seed, geometry, review, check, stop)
    return scene, dict(
        stop_reason=stop,
        review_sessions=len(history),
        final_revision=editor.revision,
        editor_tool_calls=editor.calls,
        rendered_by_editor={str(k): sorted(v) for k, v in editor.rendered.items()},
    )


def check_budget(config):
    """The budget of the refinement comes from the user's settings: refuse what the loop cannot run with."""
    if type(config["max_editor_sessions"]) is not int or not 1 <= config["max_editor_sessions"] <= 10:
        raise ValueError("max_editor_sessions must be 1..10")
    if type(config["max_edit_seconds"]) not in (int, float) or config["max_edit_seconds"] <= 0:
        raise ValueError("max_edit_seconds must be positive")
    if type(config["no_progress_patience"]) is not int or config["no_progress_patience"] < 1:
        raise ValueError("no_progress_patience must be positive")
    if (
        type(config["max_session_actions"]) is not int
        or config["max_session_actions"] < 1
        or config["max_session_seconds"] <= 0
    ):
        raise ValueError("Session limits must be positive")


def overview_views(scene, geometry):
    """Views attached to a session or a review: all of a short capture, otherwise a small set in which every object
    appears, twice where possible. The other views stay available to the agent through render_views."""
    n = len(geometry["depth"])
    objects = [
        o
        for o in scene["objects"]
        if o.get("geometry_role") != "layout_surface" and o.get("category") not in ("wall", "floor", "ceiling")
    ]
    if n <= OVERVIEW_ALL_VIEWS or not objects:
        return list(range(n))
    h, w = geometry["depth"].shape[1:]
    seen = np.zeros((n, len(objects)))  # share of the view an object fills, where the view holds most of its box
    for f in range(n):
        for j, obj in enumerate(objects):
            uv, z = project_points(box_corners(obj), geometry["K"][f], geometry["c2w"][f])
            if np.any(z <= 1e-3):
                continue
            full = float(np.prod(uv.max(0) - uv.min(0)))
            inside = float(np.prod(np.clip(np.clip(uv.max(0), 0, [w, h]) - np.clip(uv.min(0), 0, [w, h]), 0, None)))
            if full > 0 and inside / full > 0.6 and inside / (w * h) > 0.004:
                seen[f, j] = inside / (w * h)
    need = np.minimum((seen > 0).sum(0), OVERVIEW_VIEWS_PER_OBJECT)
    chosen = []
    while (need > 0).any() and len(chosen) < OVERVIEW_MAX_VIEWS:
        gain = ((seen > 0) & (need > 0)).sum(1) + 1e-3 * seen.sum(1)
        gain[chosen] = -1
        best = int(gain.argmax())
        chosen.append(best)
        need = need - ((seen[best] > 0) & (need > 0))
    return sorted(chosen) or list(range(n))


def render_overview(editor, geometry, folder):
    """Render the current revision over its overview views. Returns the views and the sheets of overlays in `folder`."""
    views = overview_views(editor.scene, geometry)
    _, overlays = editor.render(views)
    return views, review_sheets(overlays, folder)


def fit_to_observations(editor, output, name):
    """The corrections the pipeline measures itself, before the agent or the review sees the scene: walls onto the
    observed surfaces, and boxes of solid bodies cut back where the views look through them. Returns the report of
    the fit to depth, whose proposals (changes of the room layout) are left to the agent."""
    fitted = editor.fit_to_depth()
    write_json(output / f"layout_fit_{name}.json", fitted)
    carved = editor.carve_free_space()
    if carved is not None:
        write_json(output / f"free_space_{name}.json", carved)
    return fitted


def editing_session(index, editor, agent, config, output, geometry, instructions, deadline):
    """One editing session: the agent sees the scene over the views and the checks of the current revision, and
    corrects the scene with the editing tools until its budget of tool calls or seconds ends.

    A session that times out, or that finds the agent service busy, keeps the last committed revision. Returns False
    when the time budget (`deadline`, monotonic seconds) leaves no room for the session."""
    fitted = fit_to_observations(editor, output, index)
    views, sheets = render_overview(editor, geometry, output / f"editing_overview_{index}")
    remaining = max(0, deadline - time.monotonic())
    if remaining < MIN_EDITING_SECONDS:
        return False
    check = editor.numeric_check()
    if check is not None:
        write_json(output / f"alignment_check_{index}.json", check)
    actions, seconds = config["max_session_actions"], min(config["max_session_seconds"], remaining)
    prompt = (
        instructions
        + measured_checks(editor, views, len(geometry["depth"]), check, fitted)
        + f"\nThis focused session allows {actions} tool actions and {seconds:.0f} seconds for editing. Prioritize major body placement and known-room boundaries before decoration. Batch independent inspections when possible. Reserve the end to inspect your edits; do not exhaust the whole job in one session. Total calls left: {editor.max_actions - editor.calls}."
    )
    first_call = len(editor.call_records)
    editor.begin_session(actions, seconds)
    # The editor refuses new edits at the session deadline; the grace period lets the agent read that refusal and
    # close the session itself instead of being cut off in the middle of a step.
    timeout = min(agent.config.timeout, max(60, int(seconds)) + SESSION_GRACE_SECONDS)
    interrupted = False
    try:
        with EditorServer(editor) as server:
            response = agent.call(
                f"interactive_edit_{index}", prompt, sheets, schema=SESSION_SCHEMA, tools=server, timeout=timeout
            )
    except AgentError as error:
        if not error.timed_out and not error.busy:
            raise
        interrupted = True
        response = dict(
            summary=("The agent timed out" if error.timed_out else "The agent service stayed busy")
            + "; the review continues with the last committed revision.",
            remaining_issues=["Interrupted session; independent review required."],
        )
    write_json(output / f"interactive_response_{index}.json", response)
    inspected = any(c["name"] == "inspect_scene" and c["success"] for c in editor.call_records[first_call:])
    if not inspected and not interrupted:
        raise RuntimeError("The agent ended the editing session without inspecting the scene")
    return True


def measured_checks(editor, views, view_count, check, fitted):
    """What the pipeline measured on the current revision, as text for the editing agent: the views attached, the
    box-versus-mask check, the places where depth suggests another room layout, and the blocked routes."""
    text = ""
    if len(views) != view_count:
        text += f"\nThe attached overview shows frames {views}: every object appears in them, twice where possible. All other frames remain available through render_views and inspect_object."
    if check is not None:
        text += (
            "\nALIGNMENT CHECK (numeric comparison of each box with instance masks in the listed frames; a hypothesis for triage, not ground truth)."
            "\nObjects needing attention: "
            + json_text(check["attention"], indent=None)
            + "\nObjects that pass: "
            + json_text(check["passing"], indent=None)
            + "\nFor a listed object flagged for low mask coverage or for 3D points outside its box (displaced or cut off), call fit_to_points first (mode tight for a displaced box of a well-seen body, contain for a box that cuts the body): it refits on the 3D points of the object, is kept only when the current box fails this check and the fit agrees clearly better, and returns before/after views. It never shrinks a box that is merely too large; correct those with edit_program or optimize_edges. Roll back a fit that looks worse."
            "\nHandle the objects needing attention first, then anything the overview shows to be clearly wrong. Do not spend calls re-inspecting objects that pass. Finish as soon as these are handled; the budget is a ceiling, not a target."
        )
    if fitted["proposals"]:
        text += (
            "\nLAYOUT CHECK. Predicted depth suggests these places; it is often wrong in dark or textureless photographs, on glass and on mirrors. "
            "Look at the listed frames and change the rooms (an opening in program rooms[...].walls, a hole in a floor, a larger outline or a new partial space with its understanding entry) only where the photographs show it: "
            + json_text(fitted["proposals"][:16], indent=None)
        )
    blocked = [
        f
        for f in editor.diagnostic["spatial"]["failures"]
        if f["kind"] in ("blocked_passage", "passage_without_floor", "passage_endpoint_outside_space")
    ]
    if blocked:
        text += (
            "\nCONNECTIVITY CHECK. The proxy must connect as the photographs show. These routes between spaces do not pass; move the blocking body if it is misplaced, correct the room outline or the passage path otherwise: "
            + json_text(
                [{k: v for k, v in f.items() if k in ("kind", "id", "blocking_objects", "space")} for f in blocked],
                indent=None,
            )
        )
    return text


def independent_review(index, editor, agent, config, output, geometry, rules):
    """The review of the current revision by a separate call of the agent, which sees the final renders and may look
    closer but cannot edit. Returns the review and the alignment check it was given (None without instance masks).

    A review that the busy agent service does not give, or that does not validate, is replaced by a record that says
    so: the committed revision is exported either way."""
    fit_to_observations(editor, output, f"{index}_final")
    folder = output / f"interactive_review_{index}"
    views, sheets = render_overview(editor, geometry, folder / "renders")
    bev = bev_image(editor.scene, geometry, folder / "bev.png")
    schema = deepcopy(REVIEW_SCHEMA)
    schema["properties"]["assessments"] = ASSESSMENTS
    schema["required"].append("assessments")
    editor.begin_session(config["review_actions"], agent.config.timeout)
    check = editor.numeric_check()
    if check is not None:
        write_json(folder / "alignment_check.json", check)
    prompt = review_prompt(rules, config, editor, views, len(geometry["depth"]), check)
    try:
        with EditorServer(editor, allowed_tools=REVIEW_TOOLS) as server:
            review = agent.call(f"interactive_read_only_{index}", prompt, [bev, *sheets], schema=schema, tools=server)
    except AgentError as error:
        if not error.busy:
            raise
        review = missing_review(
            views,
            [],
            "Independent review unavailable: the agent service stayed busy. The exported scene is the last committed revision and has not been reviewed.",
        )
    else:
        review = checked_review(review, editor, views, len(geometry["depth"]), check)
    if assessment_complete(editor):
        # an object the assessments leave misaligned or uncertain is an issue of the review, unless it names it already
        for entry in editor.alignment["objects"]:
            named = any(i["object_id"] == entry["object_id"] for i in review["issues"])
            if entry["visual_status"] != "aligned" and not named:
                review["issues"].append(
                    dict(
                        object_id=entry["object_id"],
                        severity="minor" if entry["visual_status"] == "misaligned" else "uncertain",
                        frames=entry["frames"],
                        description=entry["reason"],
                    )
                )
    if actionable_issues(review):
        review["status"] = "needs_revision"
    write_json(folder / "review.json", review)
    return review, check


def review_prompt(rules, config, editor, views, view_count, check):
    """The request of the independent review: what to judge, and the state, diagnostics and checks of the revision."""
    fitted_ids = [
        oid
        for oid, fit in editor.optimized.items()
        if fit["report"].get("accepted", False)
        and any(o["id"] == oid for o in editor.scene["objects"])
        and fit["signature"] == geometry_signature(editor.scene, oid)
    ]
    return (
        rules
        + REVIEW_PROMPT
        + (ASSESS_FLAGGED if check is not None else ASSESS_ALL)
        + REVIEW_PROMPT_END
        + (
            ""
            if len(views) == view_count
            else f"\nATTACHED OVERLAY FRAMES: {views}. Every object appears in them, twice where possible; request any other frame with render_views."
        )
        + "\nUSER REQUEST:\n"
        + config["user_request"]
        + "\nREQUESTED INSTANCE INVENTORY (verify against RGB; one box per confirmed physical unit, report missing or merged units):\n"
        + json_text(config["requested_instances"], indent=None)
        + "\nSTATE:\n"
        + json_text(editor.state, indent=None)
        + "\nDIAGNOSTICS:\n"
        + json_text(editor.diagnostic, indent=None)
        + "\nCURRENT FITTED OBJECTS:\n"
        + json_text(fitted_ids, indent=None)
        + "\nALIGNMENT DECISIONS:\n"
        + json_text(editor.alignment, indent=None)
        + (
            "\nALIGNMENT CHECK (numeric box-versus-mask comparison; a hypothesis, not ground truth):\n"
            + json_text(dict(attention=check["attention"], passing=check["passing"]), indent=None)
            if check is not None
            else ""
        )
    )


def checked_review(review, editor, views, view_count, check):
    """Validate the agent's review and store its per-object assessments with the revision. A review that does not
    validate is set aside, keeping its issues."""
    assessments = review.pop("assessments")
    # The reviewer may assess a body that is not an object of this scene (one it finds missing). That belongs in its
    # issues; such an assessment is set aside.
    current = {o["id"] for o in editor.state["program"]["objects"]}
    stray = sorted({e.get("object_id") for e in assessments} - current)
    assessments = [e for e in assessments if e.get("object_id") in current]
    try:
        # an assessment may cite views that were not attached: they are rendered, so that it can be checked
        cited = {f for e in assessments for f in e.get("frames", []) if type(f) is int and 0 <= f < view_count}
        cited = sorted(cited - editor.rendered[editor.revision])
        if cited:
            editor.render(cited)
        defaults = (
            default_assessments(check, [o["id"] for o in editor.state["program"]["objects"]], view_count)
            if check is not None
            else ()
        )
        alignment = validate_assessment(editor, assessments, defaults)
        validate_review(review, view_count, views)
    except ValueError as error:
        issues = review.get("issues", []) if isinstance(review.get("issues"), list) else []
        return missing_review(
            views, issues, f"Independent review set aside: {error}. The exported scene is the last committed revision."
        )
    editor.alignment = alignment
    write_json(editor.folder / "alignment.json", alignment)
    if stray:
        review["assessed_unknown_objects"] = stray
    return review


def missing_review(views, issues, summary):
    """Stands in for a review that could not be had: the scene is exported, marked as not reviewed."""
    return dict(status="needs_revision", checked_frames=views, issues=issues, review_unavailable=True, summary=summary)


def assessment_complete(editor):
    """Whether every object of the current revision has an alignment assessment."""
    alignment = editor.alignment
    return alignment is not None and alignment["revision"] == editor.revision and alignment["complete"]


def final_scene(editor, config, output, seed, geometry, review, check, stop):
    """The scene of the last revision with what the refinement adds to it: the bodies left out, as obstacles, and
    the outcome of the review. Writes the scene and its records into the run folder."""
    program = editor.state["program"]
    write_json(
        output / "instance_coverage.json",
        dict(
            request=config["user_request"],
            instances=[
                dict(
                    item,
                    object_ids=[o["id"] for o in program["objects"] if item["id"] in o["source_ids"]],
                    omissions=[o["reason"] for o in program["omissions"] if item["id"] in o["source_ids"]],
                )
                for item in config["requested_instances"]
            ],
        ),
    )
    scene = deepcopy(editor.scene)
    # What is not drawn still stands there: a camera path keeps out of it.
    omitted = {s for o in program["omissions"] for s in o["source_ids"]}
    kept = {s for o in [*program["objects"], *program.get("structures", [])] for s in o["source_ids"]}
    too_small = read_json(output / "seeds_too_small.json") if (output / "seeds_too_small.json").exists() else []
    scene["obstacles"] = hidden_obstacles(
        [
            s
            for s in [*seed["objects"], *too_small]
            if s["id"] not in kept and (s["id"] in omitted or s["id"] in {o["id"] for o in too_small})
        ],
        geometry,
        world_basis(seed["scene_frame"])[:, 2],
        drawn=[o for o in scene["objects"] if o.get("representation", "box") == "box"],
    )
    scene["quality"].update(
        status="agent_reviewed" if review["status"] == "accepted" else "requires_visual_review",
        final_read_only_review=not review.get("review_unavailable", False),
        issues=review["issues"],
        wall_collision_gate_passed=editor.diagnostic["walls"]["passed"],
        spatial_gate_passed=editor.diagnostic["spatial"]["passed"],
        object_overlap_count=len(editor.diagnostic["object_overlaps"]),
        alignment_assessment_complete=assessment_complete(editor),
        stop_reason=stop,
    )
    if check is not None:
        scored = [v for v in check["scores"].values() if v["views"]]
        scene["quality"]["alignment_check"] = dict(
            objects=len(check["scores"]),
            attention=len(check["attention"]),
            median_coverage=float(np.median([v["coverage"] for v in scored] or [0])),
            median_tightness=float(np.median([v["tightness"] for v in scored] or [0])),
        )
    write_json(output / "alignment.json", dict(assessment=editor.alignment, optimization_attempts=editor.optimized))
    for name, data in [
        ("program", scene["world_program"]),
        ("scene", scene),
        ("understanding", editor.state["understanding"]),
        ("spatial_contract", editor.state["contract"]),
        ("door_bindings", editor.state["bindings"]),
        ("diagnostics", editor.diagnostic),
        ("final_review", review),
    ]:
        write_json(output / f"{name}.json", data)
    return scene
