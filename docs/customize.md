# Customizing Mundo

A reconstruction leaves a **proxy world** on disk. Everything else in this repository reads that folder: the trajectory planner, the physics engine and the renderer. To build something new, change what is in the folder or write the proxy frames yourself; the renderer does not care where they come from.

## The proxy world

```
output/room/world/
├── scene.json    scene program: objects and enclosing surfaces
├── views.json    context views
├── views.npz     cameras (c2w, K) and depth of the context views
└── images/
```

World frame: +Z up, floor near z = 0, metres, OpenCV camera-to-world matrices. An object of the scene program is an oriented box:

```json
{"id": "armchair", "label": "Grey armchair", "category": "chair",
 "translation": [1.2, 0.4, 0.45], "rotation": [1, 0, 0, 0], "scale": [0.8, 0.8, 0.9]}
```

`rotation` is a `wxyz` quaternion and `scale` the full size along the box axes. Floors, walls and ceilings are objects with a `layout_surface` polygon.

```python
from mundo.scene import Scene

scene = Scene.load('output/room/world')
scene.proxy['objects'].append(dict(id='crate', label='Wooden crate', category='box',
                                   translation=[0.5, 1.0, 0.25], rotation=[1, 0, 0, 0], scale=[0.5, 0.5, 0.5]))
scene.save('output/room/world_with_crate', copy_images=True)
```

Any command that takes `--world` runs on the edited folder.

## Camera trajectories

`--trajectory` takes a camera trajectory as a list of key cameras in the world frame of the proxy world. The planner interpolates them into a smooth path that keeps clear of the geometry.

```json
[{"position": [2.25, 0.15, 1.05], "yaw_pitch": [225, -5], "t": 0.0},
 {"position": [2.15, 1.15, 1.76], "look_at": [0.9, 0.2, 0.3], "t": 5.1}]
```

A key camera is a `position` with a view direction, given as `yaw_pitch` in degrees (yaw 0 looks along +X, 90 along +Y), a `look_at` point or a `forward` vector, and an optional time `t` in seconds. The object boxes in `world/scene.json` and the cameras of the context views in `world/views.npz` give the coordinates to start from. `python -m mundo preview` shows a trajectory as a proxy video before anything is rendered. The scenes in [`examples/assets`](../examples/assets) come with the trajectories of our results.

For full control, pass your own cameras to `pipeline.render` in Python: `c2w` of shape `(frames, 4, 4)` and `K` of shape `(frames, 3, 3)` for 640 × 480 frames (see [Rendering your own proxy frames](#rendering-your-own-proxy-frames)).

## Context views

Each chunk of the video is conditioned on up to 12 context views. `--contexts` takes the views by their index in `world/images/`: one list for the whole video, or one list per chunk.

```json
[26, 20, 8, 32, 46, 12, 35, 38, 2, 25, 10, 4]
```

Views that show what the cameras of a chunk see, from similar directions and distances, matter most; a few views of the surroundings tell the model where it stands. Without `--contexts` they are selected this way ([`mundo/render/contexts.py`](../mundo/render/contexts.py)).

## Your own cameras and depth

`--cameras` takes an `.npz` with one entry per input image, in the order of the sorted file names: `c2w (N, 4, 4)`, `K (N, 3, 3)` in pixels of the input images, and `depth (N, h, w)` along the camera z axis, 0 where unknown.

## Physical interaction

[`examples/interact`](../examples/interact) is a simple example of interaction: from one instruction, rigid objects of the scene are set in motion with an initial velocity and spin, under gravity that may change over time.

1. **Actions.** The agent reads the instruction, the context views and the objects, and writes which objects are set free, their mass, friction and restitution, the velocities that set them in motion, and gravity.
2. **Shapes.** Contact is as realistic as the geometry in contact, so objects that move or are touched are upgraded from boxes to finer geometry. Here the agent composes them from primitives fitted to their silhouettes in the context views; geometry from a 3D generator such as [TRELLIS](https://github.com/microsoft/TRELLIS) or [SAM 3D](https://github.com/facebookresearch/sam-3d-objects), or simulation-ready assets from an existing library, take the same place.
3. **Execution.** MuJoCo executes the program ([`dynamics.py`](../mundo/simulate/dynamics.py)); the agent inspects the outcome and may revise its actions.
4. **Camera.** A fixed camera is placed in free space to watch the action ([`camera.py`](../examples/interact/camera.py)); `--trajectory` takes your own.
5. **Rendering.** The simulated states are rasterized into proxy frames and rendered.

The actions the agent wrote are saved as `interaction.json` next to the video. Other interactions build on this example: a new kind of action, e.g., a force over time, a scripted motion or a joint, is a new field in the action format of step 1 and its counterpart in `dynamics.simulate`.

## Embodiments

[`examples/navigate`](../examples/navigate) places a robot in the scene: a route over free floor, the robot's own walking policy in MuJoCo, and a camera that follows the robot or, with `--view first`, its head camera. A robot is a folder:

```
examples/assets/robots/g1/
├── robot.json       name, appearance, gait, controller gains
├── walk/            MuJoCo model and walking policy
├── body/            body model whose meshes are drawn into the proxy frames
└── reference_*.jpg  appearance references of the robot
```

Another embodiment needs the same four parts. Any policy that outputs joint targets from proprioception fits the loop in `robot.walk`.

## Rendering your own proxy frames

`render` takes a proxy video in place of the one it draws: 640 × 480, 124 frames and 90 more for each further chunk. `--trajectory` gives its cameras, `--prompts` the text of every chunk; both are optional.

```bash
python -m mundo render --world output/room/world --proxy proxy.mp4 --out output/room/custom
```

In Python, the renderer takes proxy frames, a camera per frame and the scene:

```python
from mundo import config
from mundo.render import pipeline

settings = config.load()['renderer']
pipeline.render(scene, c2w, K, 'output/room/custom', settings, settings['gpus'], frames=proxy_frames)
```

`proxy_frames` is a `(frames, 480, 640, 3)` array in the proxy style: flat colours, thin edges, added subjects in orange. Whatever you can simulate and rasterize this way can be rendered in the appearance of the scene.

## Agents

The agent is a coding-agent CLI behind one interface ([`mundo/agents`](../mundo/agents/__init__.py)): `agent.call(name, prompt, images, schema)`. Codex and Claude Code are provided; select one with `agent.backend` in `configs/mundo.json`. `agent.model` names the model; `null` leaves the choice to the CLI. The rules the reconstruction agent follows are plain text in [`mundo/reconstruct/prompts`](../mundo/reconstruct/prompts).
