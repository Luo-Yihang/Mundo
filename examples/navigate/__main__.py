"""Robot navigation in a reconstructed scene.

A humanoid robot is placed in the proxy world and walks a route over its free floor with its own walking policy in
MuJoCo. The walk is rendered from a camera that follows the robot, or from its head camera with --view first.

  python -m examples.navigate --world examples/assets/office/world --robot examples/assets/robots/g1 \\
      --waypoints examples/assets/office/waypoints.json --out output/walk
"""

import argparse
import json
from pathlib import Path

from mundo import config
from mundo.render import pipeline
from mundo.render.caption import Captioner
from mundo.scene import Scene

from . import robot as R


def main():
    p = argparse.ArgumentParser(
        prog="python -m examples.navigate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--world", required=True, help="proxy world folder (the world/ folder of a reconstruction)")
    p.add_argument("--robot", required=True, help="robot assets folder (examples/assets/robots/g1)")
    p.add_argument("--out", required=True)
    p.add_argument("--waypoints", help="floor points [[x, y], ...] to walk through (JSON); a route is chosen otherwise")
    p.add_argument("--chunks", type=int, default=1, help="video length: 124 frames, 90 more for each further chunk")
    p.add_argument("--view", choices=["third", "first"], default="third", help="following camera or head camera")
    p.add_argument("--steps", type=int, default=32, help="denoising steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", help="settings file (default: $MUNDO_CONFIG, then configs/mundo.json)")
    args = p.parse_args()
    renderer = config.load(args.config)["renderer"]
    gpus = renderer["gpus"]
    scene, robot, out = Scene.load(args.world), R.load(args.robot), Path(args.out)

    # route over the free floor -> walk with the robot's policy
    waypoints = json.loads(Path(args.waypoints).read_text()) if args.waypoints else None
    route = R.plan(scene, robot, None if waypoints and args.chunks == 1 else args.chunks, waypoints, args.seed)
    walked = R.walk(robot, route)
    if walked["summary"]["fell"]:
        raise SystemExit(f"the robot fell on this route ({walked['summary']}); choose other waypoints")
    if not waypoints:
        out.mkdir(parents=True, exist_ok=True)
        (out / "waypoints.json").write_text(json.dumps(route["waypoints"]))
    print(f"route of {route['length']:.1f} m, {route['chunks']} chunks", flush=True)

    # simulated states -> proxy frames -> video
    first = args.view == "first"
    c2w, K = R.head_cameras(robot, walked) if first else R.follow_cameras(scene, robot, route, walked)
    proxy = R.render(scene, robot, walked, c2w, K, first_person=first)
    references = [] if first else [str(robot["folder"] / r) for r in robot["references"]]

    def write(selections):
        captioner = Captioner(renderer["captioner"], f"cuda:{gpus[0]}")
        descriptions = captioner.describe_parts(
            scene, [s.get("core") or s["context_index"] for s in selections], [[] for _ in selections]
        )
        return R.prompts(robot, route, descriptions, selections, first_person=first)

    video = pipeline.render(
        scene,
        c2w,
        K,
        out,
        renderer,
        gpus,
        steps=args.steps,
        seed=args.seed,
        frames=proxy,
        write=write,
        references=references,
    )
    print(f"{args.view}-person view -> {video}", flush=True)


if __name__ == "__main__":
    main()
