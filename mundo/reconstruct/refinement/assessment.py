"""Per-object alignment assessments: how each box sits on its body in the views, as judged by the agent.

An assessment names the object, the views it was judged in, whether it looks aligned, and what was decided about
fitting it. Objects the agent leaves out are recorded from the numeric box-versus-mask check: aligned when they pass
it, otherwise unassessed, never aligned by default.
"""

from ..composition.program import array_of, record_of
from ..io import fingerprint

ASSESSMENTS = array_of(
    record_of(
        dict(
            object_id={"type": "string"},
            visual_status={"type": "string", "enum": ["aligned", "misaligned", "uncertain"]},
            decision={
                "type": "string",
                "enum": ["aligned", "optimized", "insufficient_evidence", "needs_semantic_edit"],
            },
            frames=array_of({"type": "integer"}),
            reason={"type": "string"},
        )
    )
)


def geometry_signature(scene, oid):
    """Identifies the box of an object: a fit or an assessment holds only while the signature stays the same."""
    obj = next(o for o in scene["objects"] if o["id"] == oid)
    return fingerprint({k: obj.get(k) for k in ("translation", "rotation", "scale", "category")})


def validate_assessment(editor, entries, defaults=()):
    """Check the agent's assessments `entries` of the current revision and complete them to one per object: with the
    assessments already held for this revision, then with `defaults` (see default_assessments) for objects still left
    out. Returns the alignment record of the revision; raises ValueError for assessments that cannot stand."""
    expected = {o["id"] for o in editor.state["program"]["objects"]}
    held = editor.alignment
    previous = {e["object_id"]: e for e in held["objects"]} if held and held["revision"] == editor.revision else {}
    supplied = [e["object_id"] for e in entries]
    judged = [e for oid, e in previous.items() if oid not in supplied] + list(entries)
    ids = {e["object_id"] for e in judged}
    filled = [e for e in defaults if e["object_id"] in expected - ids]
    ids |= {e["object_id"] for e in filled}
    if len(judged) + len(filled) != len(ids) or ids != expected:
        raise ValueError("Assess each current object exactly once; missing=" + str(sorted(expected - ids)))
    for e in judged:
        editor.check_frames(e["frames"])
        if len(e["frames"]) < min(2, len(editor.geometry["depth"])) or not e["reason"].strip():
            raise ValueError("Each decision needs multiple evidence views and a concrete reason")
        if e in entries and not set(e["frames"]) <= editor.rendered[editor.revision]:
            raise ValueError("Render the current revision evidence views before assessing alignment")
        if e["decision"] == "optimized":
            fit = editor.optimized.get(e["object_id"])
            if (
                not fit
                or not fit["report"].get("accepted", False)
                or fit["signature"] != geometry_signature(editor.scene, e["object_id"])
            ):
                raise ValueError("Optimized requires an accepted fit on this object at its current geometry")
    records = judged + filled
    return dict(
        revision=editor.revision,
        objects=records,
        complete=True,
        unresolved=[e["object_id"] for e in records if e["visual_status"] != "aligned"],
    )


def default_assessments(check, object_ids, frame_count):
    """Records for the objects the agent does not assess, from the numeric check of the revision.

    An object that passed the check in enough views is recorded as aligned, with the numbers as the reason; any other
    object is recorded as unassessed."""
    entries = []
    for oid in object_ids:
        s = check["scores"].get(oid) if check else None
        passed = s is not None and oid in check["passing"] and s["views"] >= min(2, frame_count)
        reason = (
            (
                f"Numeric check passed in {s['views']} views (mask coverage {s['coverage']}, silhouette on object {s['tightness']}, "
                f"3D points inside {s.get('points_inside')}); the reviewer saw the overlays and raised no objection."
            )
            if passed
            else "Not assessed by the reviewer and not confirmed by the numeric check."
        )
        entries.append(
            dict(
                object_id=oid,
                visual_status="aligned" if passed else "uncertain",
                decision="aligned" if passed else "insufficient_evidence",
                frames=list((s or {}).get("frames", [])[:4]),
                reason=reason,
                source="numeric_check" if passed else "unassessed",
            )
        )
    return entries
