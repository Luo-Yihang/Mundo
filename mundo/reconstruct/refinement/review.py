"""What the review of a revision is made of: the numerical checks of the scene that the agent is given with its
renders, the sheets of renders, and the form of the answer with its check."""

import itertools

from PIL import Image

from ..composition.collision import convex_pieces, penetration, wall_penetrations
from ..composition.evidence import depth_check
from ..composition.program import array_of, check_schema, record_of

TEXT = {"type": "string"}
FRAMES = array_of({"type": "integer"})
ISSUES = array_of(
    record_of(
        dict(
            object_id=TEXT,
            severity={"type": "string", "enum": ["blocking", "minor", "uncertain"]},
            frames=FRAMES,
            description=TEXT,
        )
    )
)
REVIEW_SCHEMA = record_of(
    dict(
        status={"type": "string", "enum": ["accepted", "needs_revision"]},
        checked_frames=FRAMES,
        issues=ISSUES,
        summary=TEXT,
    )
)


def review_sheets(images, output):
    """Sheets of two pictures each, one above the other, as they are attached to an agent call."""
    output.mkdir(parents=True, exist_ok=True)
    sheets = []
    for index in range(0, len(images), 2):
        selected = images[index : index + 2]
        opened = [Image.open(p).convert("RGB") for p in selected]
        width = max(im.width for im in opened)
        sheet = Image.new("RGB", (width, sum(im.height for im in opened)), "white")
        y = 0
        for im in opened:
            sheet.paste(im, (0, y))
            y += im.height
        path = output / f"review_sheet_{index // 2:02d}.jpg"
        sheet.save(path, quality=93)
        sheets.append(path)
    return sheets


def diagnostics(scene, geometry):
    """Numerical checks of a compiled scene, given to the agent with its renders: objects inside walls, objects
    inside each other, and how the scene agrees with the depth of the views."""
    objects = [o for o in scene["objects"] if o.get("category") not in ("wall", "floor", "ceiling")]
    overlaps = []
    for a, b in itertools.combinations(objects, 2):
        hit = penetration(convex_pieces(a)[0], convex_pieces(b)[0], 1e-5)
        if hit and hit[0] > 0.02 * min(min(a["scale"]), min(b["scale"])):
            overlaps.append(dict(first=a["id"], second=b["id"], separation_depth=round(hit[0], 5)))
    return dict(
        walls=wall_penetrations(scene),
        object_overlaps=overlaps,
        depth_diagnostic=depth_check(scene, geometry),
        note="Diagnostics only; predicted depth is not a semantic acceptance score.",
    )


def validate_review(review, frame_count, attached):
    """Check a review of the agent: its form, the frames it names, and that it does not accept a scene in which it
    reports a blocking issue. `attached` lists the frames the review was shown; they are recorded with it."""
    check_schema(review, REVIEW_SCHEMA)
    checked = sorted(set(review["checked_frames"]))
    if not checked or checked[0] < 0 or checked[-1] >= frame_count:
        raise ValueError("Review must name the valid frames it inspected")
    review["checked_frames"] = checked
    review["attached_frames"] = list(attached)
    if any(f < 0 or f >= frame_count for issue in review["issues"] for f in issue["frames"]):
        raise ValueError("Issue cites unknown frame")
    if review["status"] == "accepted" and any(i["severity"] == "blocking" for i in review["issues"]):
        raise ValueError("Blocking issues cannot pass review")
