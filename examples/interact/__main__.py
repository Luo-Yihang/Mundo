"""Physical interaction in a reconstructed scene.

The agent reads the instruction and writes the actions: which objects are set free, their physical parameters and the
velocities that set them in motion. MuJoCo executes them, and the renderer turns the simulated proxy frames into video.

  python -m examples.interact --world examples/assets/office/world --out output/tip \\
      --instruction "The blue bin tips over onto the carpet."
"""

import argparse
import json
from pathlib import Path

from mundo import FPS, config, frames_for, workspace
from mundo.agents import make_agent
from mundo.render import pipeline
from mundo.scene import Scene
from mundo.trajectory.plan import plan_path

from . import simulation
from .writer import Writer


def main():
    p = argparse.ArgumentParser(
        prog="python -m examples.interact", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--world", required=True, help="proxy world folder (the world/ folder of a reconstruction)")
    p.add_argument("--instruction", required=True, help="what should happen, in one sentence")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--trajectory", help="camera trajectory (JSON); a fixed camera is placed for the action when not given"
    )
    p.add_argument("--chunks", type=int, default=1, help="video length: 124 frames, 90 more for each further chunk")
    p.add_argument("--steps", type=int, default=32, help="denoising steps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", help="settings file (default: $MUNDO_CONFIG, then configs/mundo.json)")
    args = p.parse_args()
    settings = config.load(args.config)
    renderer, gpus = settings["renderer"], settings["renderer"]["gpus"]
    scene, out, frames = Scene.load(args.world), Path(args.out), frames_for(args.chunks)

    with workspace(out) as work:
        # instruction -> actions -> simulated states
        writer = Writer(make_agent(work / "agent", settings["agent"]))
        checkpoint = settings["reconstruction"]["sam3"]["checkpoint"]
        cameras = None
        if args.trajectory:
            path = plan_path(scene.proxy, json.loads(Path(args.trajectory).read_text()), frames)
            cameras = path["c2w"], path["K"]
        sim, actions, (c2w, K), record = simulation.run(
            scene, args.instruction, writer, checkpoint, frames / FPS, cameras, f"cuda:{gpus[0]}"
        )

        # simulated states -> proxy frames, seen by the camera placed for the action
        proxy = simulation.render(sim, c2w, K)
        segments = simulation.timeline(sim, scene, c2w, frames / FPS)
        (out / "interaction.json").write_text(
            json.dumps(dict(record, actions=actions, summary=sim["summary"], timeline=segments), indent=1)
        )
        print(f"actions: {actions['plan']}", flush=True)

        # proxy frames -> video
        def write(selections):
            texts = simulation.written_texts(writer, scene, actions, segments, proxy, selections[0]["context_index"])
            return simulation.prompts(actions, segments, texts, selections, static=cameras is None)

        video = pipeline.render(
            scene, c2w, K, out, renderer, gpus, steps=args.steps, seed=args.seed, frames=proxy, write=write
        )
    print(f"{len(c2w)} frames -> {video}", flush=True)


if __name__ == "__main__":
    main()
