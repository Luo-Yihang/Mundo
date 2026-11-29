# Examples

## Scenes

The scenes in [`assets/`](assets) come with the camera trajectory (`trajectory.json`) and, for multi-view captures, the context views (`contexts.json`) of our results. `office/` and `dominoes/` are reconstructed proxy worlds (`world/`) and render as they are; the others are reconstructed from their context views.

| Scene | Input | Source |
| --- | --- | --- |
| `office/` | proxy world of 48 photographs | scene `09bced689e` of [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/), downsized |
| `berlin/` | 48 photographs | `berlin` capture of [Zip-NeRF](https://jonbarron.info/zipnerf/) (CC BY 4.0), downsized |
| `temple/` | one image | generated image |
| `bedroom_in_arles/` | one painting | Vincent van Gogh, *Bedroom in Arles*, 1888 (public domain) |
| `dominoes/` | proxy world of one generated image, with the proxy video of a simulation and its prompts | generated image |
| `cones/` | one photograph | [Koivuletontie 2 in Tornio](https://commons.wikimedia.org/wiki/File:Koivuletontie_2_in_Tornio_20240607_001.jpg) by Mikko J. Putkonen (CC BY 4.0), downsized |

```bash
python -m mundo render --world examples/assets/office/world \
    --trajectory examples/assets/office/trajectory.json --contexts examples/assets/office/contexts.json --out output/office
python -m mundo explore --images examples/assets/berlin/images \
    --trajectory examples/assets/berlin/trajectory.json --contexts examples/assets/berlin/contexts.json --out output/berlin
python -m mundo explore --images examples/assets/temple/image.jpg \
    --trajectory examples/assets/temple/trajectory.json --out output/temple
python -m mundo explore --images examples/assets/bedroom_in_arles/image.jpg \
    --trajectory examples/assets/bedroom_in_arles/trajectory.json --out output/bedroom
```

## Programs on the proxy world

Each program runs on a proxy world, the `world/` folder of a reconstruction: it simulates in MuJoCo, rasterizes the simulated states into proxy frames, and renders them.

| Program | |
| --- | --- |
| [`interact/`](interact) | physical interaction: the agent writes the actions from one sentence |
| [`navigate/`](navigate) | robot navigation: a humanoid walks a route with its own walking policy, seen by a camera that follows it or, with `--view first`, by its head camera |

```bash
python -m examples.interact --world examples/assets/office/world --out output/tip \
    --instruction "The blue bin tips over onto the carpet."

python -m mundo reconstruct --images examples/assets/cones/image.jpg --out output/cones \
    --prompt "Give every traffic cone its own box."
python -m examples.interact --world output/cones/world --out output/cones/collide \
    --instruction "The left traffic cone slides across the asphalt and bumps into the other cone."

python -m examples.navigate --world examples/assets/office/world --robot examples/assets/robots/g1 \
    --waypoints examples/assets/office/waypoints.json --out output/walk
```

The robot in `assets/robots/g1/` is a Unitree G1: body model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), walking model and policy from [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (BSD-3-Clause).

Other programs follow the same three steps; see [`docs/customize.md`](../docs/customize.md). A proxy video made elsewhere is rendered directly:

```bash
python -m mundo render --world examples/assets/dominoes/world \
    --proxy examples/assets/dominoes/proxy.mp4 --prompts examples/assets/dominoes/prompts.json --out output/dominoes
```
