"""The six-section user prompt of one chunk, and the system prompt."""

from __future__ import annotations

from pathlib import Path

from .. import CHUNK, FPS, OVERLAP, STEP, frames_for


def system_prompt() -> str:
    return Path(__file__).with_name("system_prompt.txt").read_text()


def path_summary(moves) -> str:
    """One phrase for the whole shot from one camera move per chunk (caption.camera_beats with max_beats=1)."""
    moves = [t.removeprefix("the camera ") for _, _, t in moves]
    return "a smooth camera move in which the camera " + ", then ".join(dict.fromkeys(moves))


def pictures(first, count) -> str:
    return (
        f"<Picture {first}>"
        if count == 1
        else f"<Picture {first}> and <Picture {first + 1}>"
        if count == 2
        else f"<Picture {first}> through <Picture {first + count - 1}>"
    )


def reference_lines(subject, n_contexts, count):
    """The subject definition and the retention line of `count` appearance-only reference pictures, numbered after the
    context photos. `subject` names and describes what they show, e.g. 'a Unitree G1 humanoid robot: ...'."""
    refs = pictures(n_contexts + 1, count)
    return (
        f" {refs} {'is an appearance-only reference picture' if count == 1 else 'are appearance-only reference pictures'} of {subject}. "
        f"{'It has' if count == 1 else 'They have'} no scene camera: the white background, framing, pose and state of the reference are not part of "
        "this place and do not set where the subject is, how large it appears or what it does. Its position, size, pose and motion follow "
        "<Video 1>. Preserve its identity, shape, colors and materials.",
        f"\n{refs}: fully_preserved for the identity, shape, colors and materials of the referenced subject only; nothing else of "
        f"{'this picture' if count == 1 else 'these pictures'} enters the scene.",
    )


def chunk_prompt(description, summary, chunk, chunks, n_contexts, timeline, details="", reference=None) -> str:
    """description: of the part this chunk passes through (caption.Captioner.describe_parts); timeline: [{'start', 'end', 'text'}] in local seconds;
    reference: None or {'subject': text, 'count': n} for n appearance-only reference pictures given after the context photos."""
    begin, end = STEP * chunk / FPS, (STEP * chunk + CHUNK) / FPS
    pics = "<Picture 1>" if n_contexts == 1 else f"<Picture 1> through <Picture {n_contexts}>"
    context = (
        "<Picture 1> is the only calibrated RGB context image."
        if n_contexts == 1
        else f"{pics} are calibrated RGB context photographs of this place; together with their cameras they fix what stands where, also outside this view."
    )
    opening = (
        "The first 34 frames overlap the preceding window. Continue the exact existing appearance, viewpoint and lighting. Never restart the shot."
        if chunk
        else "Start fully photorealistic on the first frame, with the layout prescribed by the proxy."
    )
    lines = "\n".join(f"{s['start']:.3f}–{s['end']:.3f} s: {s['text']}" for s in timeline)
    subject, retained = reference_lines(reference["subject"], n_contexts, reference["count"]) if reference else ("", "")
    return f"""subject_definitions:
<Video 1> supplies calibrated camera motion, scene layout, object positions, occupied scale and timing. It is a geometric guide, not an appearance template.
{context} This window passes through {description["scene"]}. {description["subjects"]} Preserve the identities and visual design of these existing subjects. Do not insert extra people, animals, vehicles or objects.{subject}

summary:
[video editing + reference generation] Render {summary} as one continuous photorealistic cinematic shot through {description["short"]}.

retention_analysis:
<Video 1>: partially_preserved — follow the exact camera, spatial relationships and timing; replace semantic colors and coarse boxes with real appearance. Boxes are occupancy guides, not literal shapes; reconstruct the real furniture, architecture and objects with their actual parts and empty spaces. {description["counts"]}
{pics}: fully_preserved for identity, scene design, object appearance, materials and lighting. Infer newly revealed surfaces consistently with the same place. Do not copy image borders into the scene and do not keep the context pictures' screen-space positions when the camera moves.{retained}

detailed_description:
[Shot 1] This window has {CHUNK} frames at {FPS} fps and covers global seconds {begin:.3f}–{end:.3f} of a {frames_for(chunks) / FPS:.3f}-second shot. All following timestamps are LOCAL to this window.
{opening}
0.000–{CHUNK / FPS:.3f} s: Time is stopped everywhere in the scene: every person, animal, object, plant, liquid and light stays perfectly still in world space. Only the supplied camera moves. No blinking, breathing, swaying, flickering, drifting particles or moving vehicles.
{lines}
{(details + " ") if details else ""}{description["materials"]} Keep perspective, scale and occlusion consistent with the proxy throughout.
There are no cuts, dissolves, viewpoint resets, slow proxy-to-real transformations or visible proxy colors. Keep object identity stable across occlusion.

overall_soundscape:
N/A

non_diegetic_music:
N/A
"""


CONTINUES = "Continuation: these first frames repeat the end of the preceding segment. Keep {keep} exactly as they were; do not restart any action."


def moving_prompt(n_contexts, scene, shot, segments, chunk=0, summary="", subject=None, keep="every object") -> str:
    """The six-section prompt of a chunk in which things move (examples/): the proxy carries a timeline, and the
    text says what happens when. scene: sentences about the place and what moves in it; shot: one sentence about the
    view and its camera; segments: [(start, end, text)] in seconds of the whole video, cut here to this chunk;
    subject: None or {'definition', 'retained', 'introduction'} for an added subject with appearance-only reference
    pictures after the context photos (definition and retained are whole lines, the introduction opens the first
    segment that is not a continuation)."""
    t0, length = STEP * chunk / FPS, CHUNK / FPS
    lines = [
        "subject_definitions:",
        "<Video 1> supplies the aligned target camera, layout, geometry and motion timeline.",
        f"<Subject 1> is the scene shown in context {pictures(1, n_contexts)}. {scene}".rstrip(),
        "Context pictures establish appearance and spatial scene observations; they are not target keyframes.",
    ]
    lines += [subject["definition"]] if subject else []
    lines += [
        "",
        "summary:",
        "[video editing + reference generation] Reconstruct <Subject 1> with the referenced appearance, following <Video 1> frame by frame"
        + (f": {summary}" if summary else "."),
        "",
        "retention_analysis:",
        "<Video 1> (throughout [Shot 1]): partially_preserved - retain camera, spatial arrangement, useful fine geometry, object states and motion "
        "timing; reconstruct coarse placeholders and replace proxy-only appearance.",
        "<Subject 1> (throughout [Shot 1]): fully_preserved - preserve scene identity, object identity, colors and materials across the shot.",
    ]
    lines += [subject["retained"]] if subject else []
    lines += [
        "Object reference images, when supplied, preserve object appearance only; their scene camera is invalid.",
        "",
        "detailed_description:",
        shot,
    ]
    cut = [(0.0, OVERLAP / FPS, CONTINUES.format(keep=keep))] if chunk else []
    first = True
    for a, b, text in segments:
        lo, hi = max(a - t0, OVERLAP / FPS if chunk else 0.0), min(b - t0, length)
        if hi > lo + 1e-6:
            cut.append((lo, hi, (subject["introduction"] + " " if subject and first else "") + text))
            first = False
    for a, b, text in cut:
        lines += ["", f"00:{a:06.3f}–00:{b:06.3f}:", text]
    lines += ["", "overall_soundscape:", "N/A", "", "non_diegetic_music:", "N/A"]
    return "\n".join(lines) + "\n"
