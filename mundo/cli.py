"""Mundo command line.

  explore      context views -> proxy world -> camera trajectory -> video
  reconstruct  context views -> proxy world
  preview      proxy world + camera trajectory -> proxy video
  render       proxy world + proxy video -> video

  python -m mundo explore --images photos/ --trajectory trajectory.json --contexts contexts.json --out output/room

Without --trajectory a camera trajectory is designed in the proxy world; without --contexts the context views of every
chunk are selected along the trajectory. `render` draws the proxy video of the trajectory, or takes any proxy video
with --proxy. `explore` runs the stages in one go; they also run one at a time:

  python -m mundo reconstruct --images photos/ --out output/room
  python -m mundo preview     --world output/room/world --trajectory trajectory.json --out output/room
  python -m mundo render      --world output/room/world --trajectory trajectory.json --out output/room
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import CHUNK, STEP, config, frames_for


def reconstruct(args, settings):
    """Context views -> out/world (the proxy world with its posed context views)."""
    from .reconstruct import reconstruct as run

    return run(args.images, Path(args.out), settings, prompt=args.prompt, cameras=args.cameras)


def plan(args, scene, out):
    """The camera trajectory as (c2w, K), planned from its key cameras: the given ones, or ones designed in the proxy
    world and written to out/trajectory.json."""
    from .trajectory.plan import plan_path

    if args.trajectory:
        keyframes = json.loads(Path(args.trajectory).read_text())
    else:
        from .trajectory.design import design

        keyframes = design(scene, args.chunks, seed=args.seed)["keyframes"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "trajectory.json").write_text(json.dumps(keyframes, indent=1))
    path = plan_path(scene.proxy, keyframes, frames_for(args.chunks), hfov=args.hfov)
    for warning in path["report"]["warnings"]:
        print(f"trajectory: {warning}", flush=True)
    return path["c2w"], path["K"]


def preview(args, settings):
    """Plan the camera trajectory and show it as a proxy video; no model runs."""
    from .proxy.video import encode_preview, open_sky, render_frames
    from .scene import Scene

    scene, out = Scene.load(args.world), Path(args.out)
    c2w, K = plan(args, scene, out)
    encode_preview(render_frames(scene.proxy, c2w, K, open_sky(scene.proxy, c2w)), out / "proxy.mp4")
    print(f"trajectory of {len(c2w)} frames -> {out / 'proxy.mp4'}", flush=True)


def render(args, settings):
    """Render a proxy video in the appearance of the scene: the proxy world along the camera trajectory, or the proxy
    video given with --proxy."""
    from .proxy.video import read_video
    from .render import pipeline
    from .scene import Scene

    scene, out = Scene.load(args.world), Path(args.out)
    request = {}
    if args.proxy:
        frames = request["frames"] = read_video(args.proxy)
        if len(frames) < CHUNK or (len(frames) - CHUNK) % STEP:
            raise SystemExit(
                f"a proxy video has {CHUNK} frames and {STEP} more for each further chunk, got {len(frames)}"
            )
        args.chunks = 1 + (len(frames) - CHUNK) // STEP
    if args.prompts:
        prompts = json.loads(Path(args.prompts).read_text())
        if len(prompts) != args.chunks:
            raise SystemExit(f"prompts are given for {len(prompts)} chunks, the video has {args.chunks}")
        request["write"] = lambda selections: prompts
    if args.proxy and not args.trajectory:
        c2w, K = np.repeat(scene.c2w[:1], len(frames), 0), scene.context_K(0)  # seen from the first context view
    else:
        c2w, K = plan(args, scene, out)
    renderer = settings["renderer"]
    if args.contexts:
        request["contexts"] = json.loads(Path(args.contexts).read_text())
    video = pipeline.render(scene, c2w, K, out, renderer, renderer["gpus"], steps=args.steps, seed=args.seed, **request)
    print(f"{1 + (len(c2w) - CHUNK) // STEP} chunks, {len(c2w)} frames -> {video}", flush=True)


def explore(args, settings):
    args.world = str(reconstruct(args, settings))
    render(args, settings)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def horizontal_fov(text):
    value = float(text)
    if not 0 < value < 180:
        raise argparse.ArgumentTypeError("must be greater than 0 and less than 180 degrees")
    return value


def main(argv=None):
    p = argparse.ArgumentParser(prog="mundo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["explore", "reconstruct", "preview", "render"])
    p.add_argument("--config", help="settings file (default: $MUNDO_CONFIG, then configs/mundo.json)")
    p.add_argument("--out", required=True, help="output folder")
    g = p.add_argument_group("reconstruction")
    g.add_argument("--images", help="context views: a folder of images, one image, or a video")
    g.add_argument("--prompt", help='optional request to the reconstruction agent, e.g. "give every chair its own box"')
    g.add_argument(
        "--cameras", help="optional cameras and depth of the context views (.npz); estimated with Pi3X when not given"
    )
    g = p.add_argument_group("trajectory")
    g.add_argument("--world", help="proxy world folder (the world/ folder of a reconstruction)")
    g.add_argument(
        "--trajectory", help="camera trajectory: key cameras (JSON); designed in the proxy world when not given"
    )
    g.add_argument(
        "--chunks", type=positive_int, default=1, help="video length: 124 frames for one chunk, 90 more for each further one"
    )
    g.add_argument("--hfov", type=horizontal_fov, default=70.0, help="horizontal field of view of the video, degrees")
    g = p.add_argument_group("rendering")
    g.add_argument(
        "--proxy",
        help="proxy video to render, e.g. of a simulation, with its cameras in --trajectory (the first context view when "
        "not given); the proxy world is drawn along the trajectory when not given",
    )
    g.add_argument("--prompts", help="prompt of every chunk (JSON list); written from the proxy video when not given")
    g.add_argument(
        "--contexts", help="context views of every chunk (JSON); selected along the trajectory when not given"
    )
    g.add_argument("--steps", type=positive_int, default=32, help="denoising steps")
    g.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    required = dict(explore=("images",), reconstruct=("images",), preview=("world",), render=("world",))[args.command]
    if missing := [f"--{name}" for name in required if not getattr(args, name)]:
        p.error(f"{args.command} needs {', '.join(missing)}")
    tick = time.perf_counter()
    commands = dict(explore=explore, reconstruct=reconstruct, preview=preview, render=render)
    commands[args.command](args, config.load(args.config))
    print(f"{args.command} finished in {time.perf_counter() - tick:.0f}s", flush=True)


if __name__ == "__main__":
    main()
