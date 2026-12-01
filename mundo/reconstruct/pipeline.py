"""Agentic proxy world reconstruction: context views -> scene program.

  views        images, one image or a video become the numbered context views
  plan         the agent lists the object categories it sees and marks pixels on the ground
  geometry     cameras and dense depth of the views: Pi3X, or the cameras and depth that come with the capture
  proposals    boxes of the 3D detector and boxes lifted from SAM 3 masks, both prompted with the categories
  composition  the agent composes the proposals into one scene: objects kept, merged, removed and added, and the
               enclosing surfaces
  refinement   the agent renders the scene over the views and corrects it with editing and fitting tools, until an
               independent review accepts it or the budget is used

The plan, the geometry model and the segmentation model start together, since each needs only the views. The models
run in processes of their own. The stages work in a run folder; only the proxy world is kept.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import agents, workspace
from ..config import visible
from ..scene import Scene
from .composition.program import array_of, check_schema, record_of
from .geometry.frame import canonical_geometry
from .io import read_json, write_json
from .proposals.fuse import add_detector_boxes, lift_masks
from .views import contact_sheets, image_paths, prepare_input

REPO = Path(__file__).resolve().parents[2]
VIEWS = dict(max_frames=48, long_edge=640)  # views taken from the input, and their size
# tool calls and seconds the refinement may use: in all, and per editing session
BUDGET = dict(
    max_editor_sessions=1,
    max_editor_actions=64,
    max_edit_seconds=600,
    max_session_actions=30,
    max_session_seconds=300,
    review_actions=6,
    no_progress_patience=2,
)
_PIXELS = array_of(
    record_of(
        dict(
            frame={"type": "integer"},
            uv={"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 2, "maxItems": 2},
        )
    )
)
PLAN_SCHEMA = record_of(
    dict(
        summary={"type": "string"},
        environment={"type": "string", "enum": ["indoor", "outdoor", "mixed"]},
        requested_instances=array_of(
            record_of(
                dict(
                    id={"type": "string"},
                    label={"type": "string"},
                    frames=array_of({"type": "integer"}),
                    description={"type": "string"},
                )
            )
        ),
        categories={"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 64},
        floor_pixels=_PIXELS,
        level_surface={"type": "string", "enum": ["none", "ceiling", "top", "wall"]},
        level_pixels=_PIXELS,
    )
)


def plan(agent, manifest, prompt, out):
    """The agent's plan of the scene: the categories that prompt the detectors, the instances a request names, the
    environment, and pixels on the ground that fix the scene frame."""
    views = image_paths(manifest)
    pictures = views if len(views) == 1 else contact_sheets(manifest, out / "planning_sheets")
    request = (Path(__file__).parent / "prompts/plan.md").read_text().rstrip("\n") + " " + (prompt or "")
    result = agent.call("input_plan", request, pictures, schema=PLAN_SCHEMA)
    check_schema(result, PLAN_SCHEMA)
    result["categories"] = list(
        dict.fromkeys(" ".join(c.replace(",", " ").split()) for c in result["categories"] if c.strip())
    )
    if not result["categories"]:
        raise ValueError("the plan names no object category")
    ids = [item["id"] for item in result["requested_instances"]]
    if len(set(ids)) != len(ids) or any(not i.startswith("rgb_") for i in ids):
        raise ValueError("requested instances need unique rgb_ ids")
    for item in result["requested_instances"]:
        if not item["frames"] or any(type(f) is not int or not 0 <= f < len(views) for f in item["frames"]):
            raise ValueError("requested instances need views that show them")
    write_json(out / "input_plan.json", result)
    return result


def supplied_geometry(cameras, manifest, out):
    """The cameras and depth that come with the capture, brought to the context views. `cameras` is an .npz with one
    entry per input image, in the order of the sorted file names: c2w (N, 4, 4) OpenCV camera-to-world, K (N, 3, 3) in
    the pixels of the input images, depth (N, h, w) along the camera's z axis, 0 or NaN where unknown."""
    import numpy as np
    from PIL import Image

    from .io import save_arrays

    given, frames = np.load(cameras), read_json(manifest)["frames"]
    index = [f["source_frame"] for f in frames]
    K = np.stack([np.asarray(f["pixel_transform"], float) @ given["K"][i] for f, i in zip(frames, index)])
    depth = np.stack(
        [
            np.asarray(
                Image.fromarray(np.nan_to_num(given["depth"][i]).astype(np.float32)).resize(
                    tuple(f["size"]), Image.NEAREST
                )
            )
            for f, i in zip(frames, index)
        ]
    )
    out.mkdir(parents=True, exist_ok=True)
    return save_arrays(
        out / "geometry.npz",
        dict(
            K=K.astype(np.float32),
            c2w=given["c2w"][index].astype(np.float32),
            depth=depth,
            valid=np.isfinite(depth) & (depth > 0),
        ),
    )


def reconstruct(images, out, settings, prompt=None, cameras=None):
    """Reconstruct the proxy world of the scene in `images` (a folder of images, one image, or a video).

    prompt: an optional request to the agent, e.g. "also include the paintings on the wall".
    cameras: optional cameras and depth of the input images (see supplied_geometry); estimated with Pi3X otherwise.
    Returns out/world, the proxy world the later stages read."""
    out = Path(out).resolve()
    with workspace(out) as run:
        scene, seconds = stages(images, run, settings, prompt, cameras)
        Scene.from_reconstruction(run).save(out / "world", copy_images=True)
        shutil.copyfile(run / "scene/viewer.html", out / "world/viewer.html")
    print(f"[reconstruct] {len(scene['objects'])} objects in {seconds:.0f}s -> {out / 'world'}", flush=True)
    return out / "world"


def stages(images, run, settings, prompt, cameras):
    """Run the stages in the folder `run`. Returns the composed scene and the seconds it took."""
    models = settings["reconstruction"]
    start, record = time.monotonic(), dict(status="running", stages=[], prompt=prompt or "")

    def save():
        record["seconds"] = time.monotonic() - start
        write_json(run / "run.json", record)

    def stage(name, work):
        tick = time.monotonic()
        try:
            return work()
        finally:
            record["stages"].append(dict(name=name, seconds=time.monotonic() - tick))
            save()
            print(f"[reconstruct] {name}: {time.monotonic() - tick:.0f}s", flush=True)

    def model(name, module, config, **arguments):
        """Run a model stage in a process of its own (settings may name another Python for it)."""
        arguments["config"] = run / f"{name}_config.json"
        write_json(arguments["config"], {k: v for k, v in config.items() if k != "python"})
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))
        if models.get("gpu") is not None:
            environment["CUDA_VISIBLE_DEVICES"] = visible([models["gpu"]])
        command = [config.get("python") or sys.executable, "-m", module]
        for key, value in arguments.items():
            command += ["--" + key, str(value)]
        with (run / f"{name}.log").open("w") as log:
            if subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode:
                raise RuntimeError(f"{name} failed; see {run / name}.log")

    def segment():
        config = dict(models["sam3"], threshold=0.5)
        model("masks", "mundo.reconstruct.proposals.sam3", config, input=manifest, plan=plan_path, output=proposals)

    def detect():
        inputs = dict(input=manifest, geometry=run / "canonical/geometry.npz", plan=plan_path)
        model("boxes", "mundo.reconstruct.proposals.boxer", models["boxer"], **inputs, output=run / "boxer")

    def estimate():
        model("geometry", "mundo.reconstruct.geometry.pi3x", models["pi3x"], input=manifest, output=run / "geometry")

    def planned():
        try:
            return plan(agent, manifest, prompt, run)
        except BaseException:  # the model stages that wait for the categories stop waiting
            (run / "input_plan.json.failed").write_text("planning failed\n")
            raise

    save()
    try:
        manifest = stage("views", lambda: prepare_input(Path(images).resolve(), run / "input", **VIEWS))
        agent = agents.make_agent(run / "planning_agent", settings.get("agent"))
        plan_path, proposals = run / "input_plan.json", run / "proposals"
        with ThreadPoolExecutor(3) as pool:
            planning = pool.submit(stage, "plan", planned)
            masks = pool.submit(stage, "masks", segment)
            boxes = pool.submit(stage, "boxes", detect)
            try:
                if cameras:
                    stage("geometry", lambda: supplied_geometry(cameras, manifest, run / "geometry"))
                else:
                    stage("geometry", estimate)
                scene_plan = planning.result()
                raw = run / "geometry/geometry.npz"
                geometry, frame = stage("frame", lambda: canonical_geometry(raw, scene_plan, run / "canonical"))
            except BaseException:
                failed = run / "canonical/geometry.npz.failed"
                try:
                    failed.parent.mkdir(parents=True, exist_ok=True)
                    failed.touch()
                except OSError:
                    pass
                raise
            masks.result()
            stage("lift masks", lambda: lift_masks(proposals, geometry, read_json(manifest)["scene_id"]))
            boxes.result()
        # the 3D detector is an indoor model with a metric depth of its own: under the open sky the lifted masks stay
        if scene_plan["environment"] != "outdoor":
            stage("add detector boxes", lambda: add_detector_boxes(proposals, run / "boxer/scene.json"))
        record.update(environment=scene_plan["environment"], plan_calls=agent.calls)

        from .composition.compose import run as compose

        config = dict(
            BUDGET,
            **models.get("budget", {}),
            input_manifest=str(manifest),
            geometry=str(geometry),
            seed_scene=str(proposals / "scene.json"),
            proposal_masks=str(proposals / "masks.npz"),
            scene_frame=frame,
            agent=settings.get("agent"),
            user_request=prompt or "",
            requested_instances=scene_plan["requested_instances"],
            environment=scene_plan["environment"],
        )
        scene = stage("composition and refinement", lambda: compose(config, run / "scene"))
        record.update(status="completed", quality=scene["quality"])
        save()
    except BaseException as error:
        record.update(status="failed", error=str(error)[:2000])
        save()
        raise
    return scene, record["seconds"]
