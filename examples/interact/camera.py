"""The camera that watches an interaction.

The simulation fixes where the action happens, and the camera is placed for it: a fixed camera in free space that looks
at the action from where it fills the frame, where the context views back the view, and where the proxy shows the
moving objects in the open with little standing in front of them. A scene with a single context view is watched from
that view.
"""

from __future__ import annotations

import numpy as np

from mundo import H, W
from mundo.program.mesh import rotation_matrix
from mundo.simulate import dynamics
from mundo.trajectory.design import candidates
from mundo.trajectory.plan import geometry, look_c2w, target_K

HFOV = 70.0  # degrees
FILL = 0.45  # share of the frame's half height that the action spans at best
HEIGHTS = (0.8, 2.0)  # metres above the ground under the camera
STEEPEST = 35.0  # degrees the camera looks down at most
SHORTLIST, APART = 24, 0.4  # camera positions that are rendered, and their least distance from each other
MOMENTS = 5  # moments of the simulation every one of them is rendered at
BLOCKED = 0.2  # what a position counts when the boxes of the scene stand in its line of sight to the action


def action(sim, sizes):
    """Centre and radius of the sphere around everything the moving objects pass through; sizes: {id: largest side}."""
    lo = np.min([sim["pos"][m].min(0) - sizes[m] / 2 for m in sizes], 0)
    hi = np.max([sim["pos"][m].max(0) + sizes[m] / 2 for m in sizes], 0)
    return (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 0.4)


def distance(o, points):
    """Distance from the points to the box of an object."""
    half = np.asarray(o["scale"], float) / 2
    local = (points - np.asarray(o["translation"], float)) @ np.array(rotation_matrix(o["rotation"]))
    return np.linalg.norm(local - np.clip(local, -half, half), axis=1)


def shortlist(scene, centre, radius):
    """Camera poses (n, 4, 4) worth rendering, with their scores: positions in free space and those of the context
    views, each looking at the action; a pose scores by how well the action fills its frame, by the context views
    taken from near it in a similar direction, by how level it looks and by a free line of sight to the action."""
    half = np.arctan(np.tan(np.radians(HFOV) / 2) * H / W)
    far = 2 * radius / np.tan(FILL * half)
    free, _, grid = candidates(geometry(scene.proxy), 0.3, HEIGHTS, np.array([centre - far, centre + far]), 0.0)
    photos, forward = scene.c2w[:, :3, 3], scene.c2w[:, :3, 2]
    P = np.concatenate([free, photos])
    look = centre - P
    d = np.linalg.norm(look, axis=1)
    look /= d[:, None]
    fill = np.arctan(radius / d) / half
    near = np.exp(-0.5 * (np.linalg.norm(P[:, None] - photos[None], axis=2) / np.maximum(0.3 * d, 0.5)[:, None]) ** 2)
    support = (near * np.clip(look @ forward.T, 0, None) ** 3).sum(1)
    score = support / support.max() * np.exp(-(((fill - FILL) / 0.2) ** 2)) * (1 - look[:, 2] ** 2) ** 2
    score[(fill > 0.85) | (look[:, 2] < -np.sin(np.radians(STEEPEST)))] = 0
    sight = P[:, None] + np.linspace(0, 1, 24)[None, :, None] * (centre - radius * look - P)[:, None]
    score[(grid.at(sight.reshape(-1, 3)).reshape(len(P), -1) < 0.05).any(1)] *= BLOCKED
    picked = []
    for i in np.argsort(-score):
        if score[i] <= 0 or len(picked) == SHORTLIST:
            break
        if all(np.linalg.norm(P[i] - P[j]) >= APART for j in picked):
            picked.append(i)
    return look_c2w(P[picked], look[picked]), score[picked]


def watch(scene, sim, movers, others, frames):
    """The fixed camera for the simulation: (c2w [frames, 4, 4], K, {mover: share of it that the proxy shows}).
    others: the objects that crowd a view when they stand in front of the action."""
    program, sizes = sim["scene"], {o["id"]: max(o["scale"]) for o in scene.proxy["objects"] if o["id"] in movers}
    centre, radius = action(sim, sizes)
    if len(scene) == 1:
        eyes, score, K = scene.c2w[:1], np.ones(1), scene.context_K(0)
    else:
        eyes, score = shortlist(scene, centre, radius)
        K = target_K(HFOV)
    times = dynamics.frame_times(frames)[np.linspace(0, frames - 1, MOMENTS).round().astype(int)]
    poses, c2w = dynamics.poses_at(sim, times) * len(eyes), np.repeat(eyes, MOMENTS, 0)
    alone = dict(program, objects=[o for o in program["objects"] if o["id"] in movers])
    seen = dynamics.render(program, poses, c2w, K, watch=movers + others)[1].reshape(len(eyes), MOMENTS, -1)
    whole = dynamics.render(alone, poses, c2w, K, watch=movers)[1].reshape(len(eyes), MOMENTS, -1)
    shown = seen[..., : len(movers)].sum(1) / np.maximum(whole.sum(1), 1e-4 * MOMENTS)
    boxes = {o["id"]: o for o in scene.proxy["objects"]}
    reach = np.stack([distance(boxes[o], eyes[:, :3, 3]) for o in others], 1)
    front = reach < np.linalg.norm(centre - eyes[:, :3, 3], axis=1)[:, None] - radius
    crowd = (seen[..., len(movers) :].mean(1) * front).sum(1)
    score = score * shown.min(1) ** 2 * (1 - crowd) ** 2
    best = int(score.argmax())
    return np.repeat(eyes[best][None], frames, 0), K, dict(zip(movers, shown[best].tolist()))
