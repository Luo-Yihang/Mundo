"""A simulated humanoid robot walking through a reconstructed place, seen by a camera that follows it and by its own
head camera.

  route     points on the floor -> a path over free floor (clear of every object by the robot's width), timed at
            walking speed
  walk      the robot walks that route in MuJoCo with its pretrained walking policy (flat floor, alone: it touches nothing
            of the scene), giving the pose of its body in every frame
  proxy     the place's proxy with the robot's own body in it (orange: an added subject), for the two cameras

The robot comes from an assets folder (`--robot`): robot.json, the walking model and policy, the body model whose
meshes are drawn, and two studio pictures of the robot that give the third-person view its appearance. The head camera
gets no such pictures: it sees at most the robot's hands, and with them the model paints a whole robot into the view.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mundo import FPS, H, W, frames_for
from mundo.render.prompt import moving_prompt, pictures

SPEED, ACCELERATION = 0.5, 0.5  # m/s, m/s^2 along the route
CLEARANCE = 0.35  # metres from the route to anything standing on the floor
SETTLE = 2.0  # seconds the robot steps in place before the video starts
FOLLOW = dict(
    back=1.3, height=1.5, aim=0.6, focal=355.8
)  # the following camera: metres behind on the route, eye height, aim at this share of the robot's height
GAINS = dict(position=1.2, yaw=2.0)


def load(folder):
    folder = Path(folder)
    return dict(json.loads((folder / "robot.json").read_text()), folder=folder)


# ------------------------------------------------------------------ route


class Floor:
    """The free floor of a scene on a grid: inside a level floor surface at the scene's floor height, at least
    `clearance` from its edge and from the footprint of everything that stands between the floor and the robot's height.
    With the photographs' depth (`views`, a scene bundle) only floor that a photograph shows counts, and whatever the
    photographs show standing above it blocks it too, reconstructed as an object or not."""

    def __init__(self, proxy, height, clearance=CLEARANCE, views=None):
        from scipy.ndimage import binary_closing, distance_transform_edt
        from scipy.spatial import ConvexHull

        from mundo.program.mesh import BOX_VERTICES, rotation_matrix

        frame = proxy.get("scene_frame") or {}
        level = -float((frame.get("floor_plane") or {}).get("offset", 0.0))
        floors, blocks, tops = [], [], []
        for o in proxy["objects"]:
            R = np.array(rotation_matrix(o["rotation"]))
            corners = (BOX_VERTICES * np.asarray(o["scale"], float)) @ R.T + np.asarray(o["translation"], float)
            hull = corners[ConvexHull(corners[:, :2]).vertices, :2]
            if o.get("category") == "floor":
                if (
                    abs(R[2, 2]) > 0.985 and abs(corners[:, 2].max() - level) < 0.5
                ):  # level, and where the scene's floor is
                    floors.append(hull), tops.append(corners[:, 2].max())
            elif o.get("category") != "ceiling":
                blocks.append((hull, corners[:, 2].min(), corners[:, 2].max()))
        if not floors or frame.get("floor_observed") is False:
            raise SystemExit("this scene has no level floor that the photographs show: a robot cannot be placed in it")
        self.z = float(np.median(tops))
        lo, hi = np.concatenate(floors).min(0), np.concatenate(floors).max(0)
        self.cell = float(max(0.05, (hi - lo).max() / 400))
        self.lo = lo
        nx, ny = np.ceil((hi - lo) / self.cell).astype(int) + 1
        X, Y = np.meshgrid(lo[0] + np.arange(nx) * self.cell, lo[1] + np.arange(ny) * self.cell, indexing="ij")
        points = np.stack([X.ravel(), Y.ravel()], 1)

        def inside(hull):  # a convex polygon, counter-clockwise
            edges = np.roll(hull, -1, 0) - hull
            return np.all(
                edges[:, 0] * (points[:, None, 1] - hull[:, 1]) - edges[:, 1] * (points[:, None, 0] - hull[:, 0]) >= 0,
                1,
            ).reshape(nx, ny)

        floor = np.any([inside(h) for h in floors], 0)
        blocked = np.zeros_like(floor)
        for hull, z0, z1 in blocks:
            if z1 > self.z + 0.08 and z0 < self.z + height:
                blocked |= inside(hull)
        if views is not None and views.depth is not None:
            above = np.zeros(floor.shape, int)
            bare = np.zeros_like(
                floor
            )  # where the robot may stand; the clearances are kept from walls and objects, not from the edge of what was seen
            for depth, K, c2w in zip(views.depth, views.depth_K, views.c2w):
                v, u = np.mgrid[0 : depth.shape[0] : 2, 0 : depth.shape[1] : 2]
                z = depth[v, u]
                ok = np.isfinite(z) & (z > 0.1)
                world = (
                    np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1)
                    @ c2w[:3, :3].T
                    + c2w[:3, 3]
                )
                ij = np.round((world[:, :2] - lo) / self.cell).astype(int)
                ok = (ij >= 0).all(1) & (ij < [nx, ny]).all(1)
                ij, z = ij[ok], world[ok, 2] - self.z
                bare[tuple(ij[np.abs(z) < 0.06].T)] = True
                np.add.at(above, tuple(ij[(z > 0.12) & (z < height)].T), 1)
            seen = binary_closing(bare, iterations=3)
            blocked |= above >= 3
        else:
            seen = True
        self.free = (
            (distance_transform_edt(floor) * self.cell > clearance)
            & (distance_transform_edt(~blocked) * self.cell > clearance)
            & seen
        )

    def index(self, p):
        return tuple(
            np.clip(
                np.round((np.asarray(p, float)[:2] - self.lo) / self.cell).astype(int), 0, np.array(self.free.shape) - 1
            )
        )

    def point(self, ij):
        return self.lo + np.asarray(ij, float) * self.cell

    def nearest(self, p, largest=False):
        """The free cell nearest to p; with `largest`, within the largest connected piece of free floor."""
        free = self.free
        if largest and free.any():
            from scipy.ndimage import label

            pieces, _ = label(free)
            free = pieces == np.bincount(pieces[free]).argmax()
        cells = np.argwhere(free)
        if not len(cells):
            raise SystemExit("no free floor wide enough for the robot in this scene")
        return tuple(cells[np.argmin(np.linalg.norm(self.point(cells) - np.asarray(p, float)[:2], axis=1))])

    def clear(self, a, b):
        n = int(np.ceil(np.linalg.norm(np.asarray(b) - a) / (self.cell / 2))) + 1
        return all(self.free[self.index(p)] for p in np.linspace(a, b, n))

    def distances(self, start):
        """Path length over free floor from the cell `start` to every cell, and the predecessors."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        nx, ny = self.free.shape
        ids = np.arange(nx * ny).reshape(nx, ny)
        rows, cols, costs = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = ids[max(0, -di) : nx - max(0, di), max(0, -dj) : ny - max(0, dj)]
            b = ids[max(0, di) : nx - max(0, -di), max(0, dj) : ny - max(0, -dj)]
            ok = (self.free.ravel()[a] & self.free.ravel()[b]).ravel()
            (
                rows.append(a.ravel()[ok]),
                cols.append(b.ravel()[ok]),
                costs.append(np.full(ok.sum(), np.hypot(di, dj) * self.cell)),
            )
        graph = coo_matrix(
            (np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny)
        )
        dist, before = dijkstra(graph, directed=False, indices=ids[start], return_predecessors=True)
        return dist.reshape(nx, ny), before

    def path(self, a, b):
        """Points of a short path over free floor from cell a to cell b (pulled straight where the way is clear)."""
        dist, before = self.distances(a)
        if not np.isfinite(dist[b]):
            raise SystemExit(
                f"no way over free floor from {self.point(a).round(2).tolist()} to {self.point(b).round(2).tolist()}"
            )
        nx, ny = self.free.shape
        cells, k = [], b[0] * ny + b[1]
        while k >= 0:
            cells.append(divmod(int(k), ny))
            k = before[k]
        points = self.point(np.array(cells[::-1]))
        out, i = [points[0]], 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self.clear(points[i], points[j]):
                j -= 1
            out.append(points[j])
            i = j
        return np.array(out)


def plan(scene, robot, chunks=None, waypoints=None, seed=0):
    """The robot's route: {'xy' [n, 2], 'yaw' [n], 'ground_z', 'length', 'chunks', 'waypoints'} per video frame.
    waypoints: floor points [[x, y], ...], the first being the start; one point is a goal reached from where the
    photographs were taken; none lets the route run to a far reachable point that fits the video's length."""
    from scipy.ndimage import gaussian_filter1d

    floor = Floor(scene.proxy, robot["height"] + 0.1, views=scene)
    points = [np.asarray(p, float)[:2] for p in (waypoints or [])]
    if len(points) < 2:
        start = floor.nearest(np.median(scene.c2w[:, :2, 3], 0), largest=True)
        if points:
            goal = floor.nearest(points[0])
        else:  # far, but within what the video has time for
            dist, _ = floor.distances(start)
            reach = SPEED * (frames_for(chunks or 3) / FPS - 2 * SPEED / ACCELERATION)
            far = np.where(np.isfinite(dist) & (dist <= reach), dist, -1.0)
            order = np.argsort(-far.ravel())[: max(1, int(0.02 * (far > 0).sum()))]
            goal = np.unravel_index(order[seed % len(order)], far.shape)
        cells = [start, tuple(goal)]
    else:
        cells = [floor.nearest(p) for p in points]
    corners = np.concatenate([floor.path(a, b)[(1 if k else 0) :] for k, (a, b) in enumerate(zip(cells, cells[1:]))])
    seg = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    length = float(seg.sum())
    if length < 0.3:
        raise SystemExit("the route is shorter than 0.3 m")
    seconds = length / SPEED + SPEED / ACCELERATION + 1.0  # ramps, and a second standing at the end
    needed = next((c for c in range(1, 9) if frames_for(c) / FPS >= seconds), None)
    if chunks is None:
        chunks = needed
        if chunks is None or chunks > 3:
            raise SystemExit(
                f"the route is {length:.1f} m, {seconds:.0f} s at walking pace: more than 3 chunks. Shorten it or give --chunks."
            )
    elif needed is None or needed > chunks:
        raise SystemExit(
            f"the route is {length:.1f} m and needs {seconds:.0f} s; {chunks} chunks are {frames_for(chunks) / FPS:.1f} s"
        )
    n = frames_for(chunks)
    t = np.arange(n) / FPS
    ramp = SPEED / ACCELERATION
    cruise = max(length / SPEED - ramp, 0.0)  # trapezoid: ramp up, cruise, ramp down
    s = np.where(
        t < ramp,
        0.5 * ACCELERATION * t**2,
        np.where(
            t < ramp + cruise,
            0.5 * SPEED * ramp + SPEED * (t - ramp),
            length - 0.5 * ACCELERATION * np.clip(2 * ramp + cruise - t, 0, None) ** 2,
        ),
    )
    s = np.clip(s, 0, length)
    along = np.r_[0, np.cumsum(seg)]
    fine = np.linspace(0, length, max(int(length / 0.01), 2))
    line = np.stack([np.interp(fine, along, corners[:, k]) for k in (0, 1)], 1)
    line = gaussian_filter1d(line, 0.2 / 0.01, axis=0, mode="nearest")  # corners rounded over 20 cm
    ends = np.clip(1 - fine / 0.4, 0, 1)[:, None] * (corners[0] - line[0]) + np.clip(1 - (length - fine) / 0.4, 0, 1)[
        :, None
    ] * (corners[-1] - line[-1])
    line = line + ends  # which must not move the two ends
    xy = np.stack([np.interp(s, fine, line[:, k]) for k in (0, 1)], 1)
    ahead, behind = (
        np.interp(np.clip(s + 0.25, 0, length), fine, np.arange(len(fine))),
        np.interp(np.clip(s - 0.25, 0, length), fine, np.arange(len(fine))),
    )
    d = line[ahead.astype(int)] - line[behind.astype(int)]
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(d[:, 1], d[:, 0])), 4, mode="nearest")
    return dict(xy=xy, yaw=yaw, ground_z=floor.z, length=length, chunks=chunks, waypoints=corners.round(3).tolist())


# ------------------------------------------------------------------ walk


def _gravity(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)])


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def walk(robot, route):
    """The robot walking the route under its policy: {'pos' [n, 3], 'quat' [n, 4] wxyz, 'legs' [n, 12], 'leg_names',
    'summary'}. Its velocity commands are the route's own velocity plus feedback on position and heading."""
    import mujoco
    import torch

    cfg, xy, yaw = robot["walk"], route["xy"], route["yaw"]
    n = len(xy)
    vel, turn = np.gradient(xy, axis=0) * FPS, np.gradient(yaw) * FPS
    m = mujoco.MjModel.from_xml_path(str(robot["folder"] / cfg["model"]))
    d = mujoco.MjData(m)
    dt, every = cfg["simulation_dt"], cfg["control_decimation"]
    m.opt.timestep = dt
    kps, kds, default = (np.array(cfg[k], np.float32) for k in ("kps", "kds", "default_angles"))
    d.qpos[:2], d.qpos[3:7] = xy[0], [np.cos(yaw[0] / 2), 0, 0, np.sin(yaw[0] / 2)]
    d.qpos[7:] = default
    mujoco.mj_forward(m, d)
    policy = torch.jit.load(str(robot["folder"] / cfg["policy"]))
    action, target, obs = np.zeros(12, np.float32), default.copy(), np.zeros(cfg["num_obs"], np.float32)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    limits, rec, k = cfg["limits"], [], 0
    for step in range(int(round((SETTLE + n / FPS) / dt))):
        t = step * dt
        if step % every == 0:
            v = t - SETTLE
            cmd = np.zeros(3)
            if v >= 0:
                f = min(n - 1, v * FPS)
                i, j = int(f), min(n - 1, int(f) + 1)
                a = f - i
                want = vel[i] + GAINS["position"] * (xy[i] * (1 - a) + xy[j] * a - d.qpos[:2])
                heading = _yaw(d.qpos[3:7])
                c, s = np.cos(heading), np.sin(heading)
                off = (yaw[i] * (1 - a) + yaw[j] * a - heading + np.pi) % (2 * np.pi) - np.pi
                cmd = np.array(
                    [
                        np.clip(c * want[0] + s * want[1], *limits["vx"]),
                        np.clip(-s * want[0] + c * want[1], *limits["vy"]),
                        np.clip(turn[i] + GAINS["yaw"] * off, *limits["wz"]),
                    ]
                )
            phase = t % cfg["gait_period"] / cfg["gait_period"]
            obs[:3] = d.qvel[3:6] * cfg["ang_vel_scale"]
            obs[3:6] = _gravity(d.qpos[3:7])
            obs[6:9] = cmd * np.array(cfg["cmd_scale"])
            obs[9:21] = (d.qpos[7:] - default) * cfg["dof_pos_scale"]
            obs[21:33] = d.qvel[6:] * cfg["dof_vel_scale"]
            obs[33:45] = action
            obs[45:47] = np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)
            with torch.no_grad():
                action = policy(torch.from_numpy(obs)[None]).numpy().squeeze()
            target = action * cfg["action_scale"] + default
        d.ctrl[:] = (target - d.qpos[7:]) * kps - d.qvel[6:] * kds
        mujoco.mj_step(m, d)
        if d.time >= SETTLE + k / FPS - 1e-9 and k < n:
            rec.append(d.qpos.copy())
            k += 1
    rec = np.asarray(rec)
    pos, quat = rec[:, :3], rec[:, 3:7]
    error = np.linalg.norm(pos[:, :2] - xy, axis=1)
    tilt = np.degrees(np.arccos(np.clip(-np.array([_gravity(q)[2] for q in quat]), -1, 1)))
    summary = dict(
        frames=len(rec),
        fell=bool(tilt.max() > 30 or pos[:, 2].min() < 0.5),
        tilt_max_deg=round(float(tilt.max()), 2),
        route_error_m=dict(
            max=round(float(error.max()), 3), mean=round(float(error.mean()), 3), end=round(float(error[-1]), 3)
        ),
    )
    return dict(pos=pos + [0, 0, route["ground_z"]], quat=quat, legs=rec[:, 7:], leg_names=names, summary=summary)


# ------------------------------------------------------------------ body and cameras


class Body:
    """The robot's drawn body posed per frame: root and legs as walked, arms swinging against the legs."""

    def __init__(self, robot, walked):
        import mujoco

        self.mujoco, cfg = mujoco, robot["body"]
        self.m = mujoco.MjModel.from_xml_path(str(robot["folder"] / cfg["model"]))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(
            self.m, self.d, mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_KEY, cfg["stand_key"])
        )
        self.base, self.walked, self.cfg = self.d.qpos.copy(), walked, cfg
        self.adr = lambda j: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)]
        names = [str(n) for n in walked["leg_names"]]
        self.legs = [self.adr(n) for n in names]
        hips = {s: walked["legs"][:, names.index(f"{s}_hip_pitch_joint")] for s in ("left", "right")}
        self.swing = {s: -cfg["arms"]["swing"] * (hips[s] - hips[s].mean()) for s in hips}
        z = np.load(robot["folder"] / cfg["meshes"])
        self.meshes = {int(k[1:]): (z[k].astype(float), z["f" + k[1:]]) for k in z.files if k.startswith("v")}
        self.visual = [
            g
            for g in range(self.m.ngeom)
            if self.m.geom_contype[g] == 0
            and self.m.geom_conaffinity[g] == 0
            and self.m.geom_rgba[g][3] > 0
            and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        ]
        self.hidden = {
            g
            for g in self.visual
            if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_MESH, self.m.geom_dataid[g])
            in cfg["hidden_in_first_person"]
        }

    def pose(self, i):
        q, arms = self.base.copy(), self.cfg["arms"]
        q[:3], q[3:7] = self.walked["pos"][i], self.walked["quat"][i]
        for a, v in zip(self.legs, self.walked["legs"][i]):
            q[a] = v
        for s, sign in (("left", 1), ("right", -1)):
            q[self.adr(f"{s}_shoulder_pitch_joint")] = arms["shoulder_pitch"] + self.swing[s][i]
            q[self.adr(f"{s}_shoulder_roll_joint")] = sign * arms["shoulder_roll"]
            q[self.adr(f"{s}_elbow_joint")] = arms["elbow"]
        self.d.qpos[:] = q
        self.mujoco.mj_kinematics(self.m, self.d)

    def parts(self, first_person=False):
        from mundo.program.mesh import MeshPart

        out = []
        for g in self.visual:
            if first_person and g in self.hidden:  # the head camera sits inside the head shell
                continue
            v, f = self.meshes[int(self.m.geom_dataid[g])]
            out.append(
                MeshPart(
                    "robot",
                    f"robot_{g}",
                    v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g],
                    f,
                    "new_object",
                    True,
                )
            )
        return out

    def eye(self):
        """(position, forward, down) of the head camera in the world."""
        eye = self.cfg["eye"]
        b = self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_BODY, eye["body"])
        R, p, a = self.d.xmat[b].reshape(3, 3), self.d.xpos[b], np.radians(eye["pitch"])
        return p + R @ np.asarray(eye["pos"]), R @ [np.cos(a), 0, -np.sin(a)], R @ [-np.sin(a), 0, -np.cos(a)]


def _K(focal):
    return np.array([[focal, 0, (W - 1) / 2], [0, focal, (H - 1) / 2], [0, 0, 1.0]])


def _look(eye, target):
    f = (target - eye) / np.linalg.norm(target - eye)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([r, np.cross(f, r), f], 1), eye
    return T


def follow_cameras(scene, robot, route, walked):
    """The camera that follows the robot: it travels the robot's own route, a fixed distance behind it and above its
    head, so it stays over free floor; at the start it stands behind the robot as far as the floor is free."""
    from scipy.ndimage import gaussian_filter1d

    floor = Floor(scene.proxy, FOLLOW["height"] + 0.1, clearance=0.2)
    xy, yaw = route["xy"], route["yaw"]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    back = -np.array([np.cos(yaw[0]), np.sin(yaw[0])])
    lead = FOLLOW["back"]
    while lead > 0.3 and not floor.clear(xy[0], xy[0] + back * lead):
        lead -= 0.1
    line_s = np.r_[-lead, s]  # the route, extended backwards from its start
    line = np.vstack([xy[0] + back * lead, xy])
    behind = np.maximum(s - FOLLOW["back"], -lead)  # it waits there until the robot is far enough ahead
    eyes = np.stack([np.interp(behind, line_s, line[:, k]) for k in (0, 1)], 1)
    eyes = gaussian_filter1d(eyes, 6, axis=0, mode="nearest")
    aim = gaussian_filter1d(walked["pos"][:, :2], 6, axis=0, mode="nearest")
    z = route["ground_z"]
    cams = [
        _look(np.r_[e, z + FOLLOW["height"]], np.r_[a, z + FOLLOW["aim"] * robot["height"]]) for e, a in zip(eyes, aim)
    ]
    return np.stack(cams), _K(FOLLOW["focal"])


def head_cameras(robot, walked):
    """The robot's head camera, lightly steadied against the sway of its gait."""
    from scipy.ndimage import gaussian_filter1d

    body, raw = Body(robot, walked), []
    for i in range(len(walked["pos"])):
        body.pose(i)
        raw.append(np.concatenate(body.eye()))
    cams = []
    for v in gaussian_filter1d(np.asarray(raw), 1.5, axis=0, mode="nearest"):
        f = v[3:6] / np.linalg.norm(v[3:6])
        down = v[6:9] - v[6:9] @ f * f
        down /= np.linalg.norm(down)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.stack([np.cross(down, f), down, f], 1), v[:3]
        cams.append(T)
    return np.stack(cams), _K(robot["body"]["eye"]["focal"])


def _render_job(job):
    proxy, robot, walked, frames, c2w, K, first_person, background = job
    from mundo.program.mesh import scene_geometry
    from mundo.proxy.renderer import ProxyRenderer

    static, body, out = scene_geometry(proxy), Body(robot, walked), []
    with ProxyRenderer(W, H, background=background) as renderer:
        for i, m in zip(frames, c2w):
            body.pose(i)
            out.append(renderer.render(static + body.parts(first_person), m, K).rgb)
    return np.stack(out)


def render(scene, robot, walked, c2w, K, first_person=False, workers=None):
    """Proxy frames (n, H, W, 3) of the place with the robot in it along the cameras."""
    import os
    from multiprocessing import get_context

    from mundo.proxy.renderer import scene_background

    workers = max(1, min(workers or min(24, os.cpu_count() or 2), len(c2w)))
    jobs = [
        (scene.proxy, robot, walked, part.tolist(), c2w[part], K, first_person, scene_background(scene.proxy))
        for part in np.array_split(np.arange(len(c2w)), workers)
    ]
    with get_context("spawn").Pool(len(jobs)) as pool:
        return np.concatenate(pool.map(_render_job, jobs))


# ------------------------------------------------------------------ prompts

THIRD = dict(
    start="stands on the floor and starts walking",
    straight="walks straight ahead",
    left="turns to its left and walks on",
    right="turns to its right and walks on",
    stop="slows down and stops, standing still",
)
FIRST = dict(
    start="starts moving forward",
    straight="moves straight ahead",
    left="turns to the left and moves on",
    right="turns to the right and moves on",
    stop="slows to a stop",
)


def beats(route):
    """The walk as [(start s, end s, kind)]: start, straight, left, right, stop."""
    yaw, n = np.degrees(route["yaw"]), len(route["yaw"])
    speed = np.linalg.norm(np.gradient(route["xy"], axis=0), axis=1) * FPS
    moving = np.nonzero(speed > 0.05)[0]
    go, halt = (int(moving[0]), int(moving[-1])) if len(moving) else (0, 0)
    first = min(max(go + FPS, FPS), n)
    spans, i = [(0, first, "start")], first
    while i < halt:
        j = min(i + FPS, halt)
        turned = yaw[j] - yaw[i]
        kind = "straight" if abs(turned) < 20 else "left" if turned > 0 else "right"
        if spans[-1][2] == kind:
            spans[-1] = (spans[-1][0], j, kind)
        else:
            spans.append((i, j, kind))
        i = j
    if n > spans[-1][1]:
        spans.append((spans[-1][1], n, "stop"))
    return [(a / FPS, b / FPS, kind) for a, b, kind in spans]


def prompts(robot, route, descriptions, selections, first_person):
    """The user prompt of every chunk for the following camera or the head camera. descriptions: per chunk, the place
    as caption.Writer.describe_parts gives it (or pipeline.PLAIN)."""
    name, out = robot["name"], []
    for w, (sel, d) in enumerate(zip(selections, descriptions)):
        n = len(sel["context_index"])
        scene = (
            "The following describe target-scene observations, including any separately referenced added subjects: "
            f"{d['scene'][0].upper() + d['scene'][1:]}. {d['subjects']} {d['counts']}"
        )
        if first_person:
            shot = (
                "[Shot 1] One uninterrupted first-person view from the robot's head camera, completely rendered from the opening frame. The camera is in "
                f"the head of a {name}, about {robot['height'] - 0.07:.2f} metres above the floor and tilted slightly down; the view sways gently from side to "
                "side with each step. No robot body and no person is in view. The intervals are observation checkpoints within the same shot, not cuts."
            )
            timed = [(a, b, f"The view {FIRST[kind]} through {d['short']}.") for a, b, kind in beats(route)]
            out.append(
                moving_prompt(
                    n,
                    scene,
                    shot,
                    timed,
                    chunk=w,
                    summary=f"the first-person view from the head camera of a robot walking through {d['short']}.",
                )
            )
            continue
        refs = pictures(n + 1, len(robot["references"]))
        subject = dict(
            definition=(
                f"<Subject 2> is the {name} shown in appearance-only {refs}: {robot['identity']}; purpose: robot appearance; reference state: the robot "
                "alone in a neutral white studio. Preserve this robot identity, its colors and materials. Its reference background, pose and state do "
                "not define a scene camera or the target initial state; target state and position follow <Video 1>."
            ),
            retained=(
                "<Subject 2> (throughout [Shot 1]): fully_preserved - preserve the robot identity, colors, materials and proportions; follow the orange "
                "proxy for every joint pose and every step."
            ),
            introduction=(
                f"<Subject 2> ({name}) is newly introduced, absent from the context pictures, and uses the orange proxy category. The robot {robot['gait']}."
            ),
        )
        shot = (
            "[Shot 1] One uninterrupted view from a camera that follows the robot from above and slightly behind, completely rendered from the opening frame. "
            "The robot is the only actor; no human appears. The intervals are observation checkpoints within the same shot, not cuts."
        )
        timed = [(a, b, f"The robot {THIRD[kind]}, the camera following it.") for a, b, kind in beats(route)]
        out.append(
            moving_prompt(
                n,
                scene,
                shot,
                timed,
                chunk=w,
                summary=f"the {name} walks through {d['short']}, seen by a camera that follows it.",
                subject=subject,
                keep="the robot, its pose and every object",
            )
        )
    return out
