"""Rigid-body dynamics on a scene bundle: the scene program with chosen objects set free in MuJoCo, and the proxy frames
of what happens, from any camera path.

A `spec` says what moves and how:
  moving          [{id, mass (kg), friction, restitution, v0 (world m/s), w0 (world rad/s)}]; an object listed without
                  v0 / w0 only reacts (it may be hit)
  gravity         world m/s^2 at the start (default [0, 0, -9.81])
  gravity_events  [{t (s), g}] later switches
  refined         {id: {parts: [...]}} the detailed parts of an object; it is drawn and collides as them

Everything else of the scene stays where it is. Every object collides as exactly the shape the proxy draws, and no pair
of objects is left out of the collisions: what must not block a moving object needs a detailed shape instead.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from .. import FPS, H, W

SIM_HZ = 240  # stored state rate, a multiple of the video rate
STEP_HZ = 960  # integration rate


def edited_scene(program, spec):
    """The scene program with the refined parts and the physics of the moving objects."""
    s = json.loads(json.dumps(program))
    refined, by = spec.get("refined", {}), {o["id"]: o for o in s["objects"]}
    for oid, r in refined.items():
        o = by[oid]
        for k in ("translation", "rotation", "scale"):
            if k in r:
                o[k] = r[k]
        o["representation"], o["parts"] = "parts", r["parts"]
        o.pop("coarse_boxes", None)
    for m in spec["moving"]:
        o = by[m["id"]]
        o["physics"] = dict(o.get("physics", {}), static=False, dynamic=True, mass=m["mass"], friction=m["friction"])
    s["physics"] = dict(gravity=spec.get("gravity", [0, 0, -9.81]))
    return s


@lru_cache(None)
def dampratio_for(e, timeconst=0.006):
    """The contact damping ratio that gives restitution e (bisection on a simulated bounce of a box on a plane)."""
    import mujoco

    if e <= 0.02:
        return 1.0

    def bounce(dr):
        xml = f'''<mujoco><option timestep="{1 / STEP_HZ}" integrator="implicitfast"/><worldbody><geom type="plane" size="5 5 .1"/>
        <body pos="0 0 1.0"><freejoint/><geom type="box" size=".15 .15 .15" mass="2" priority="2" solref="{timeconst} {dr}" friction=".5 .005 .0001"/></body></worldbody></mujoco>'''
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        v_in, v_out, hit = None, 0.0, False
        for _ in range(2000):
            vz = d.qvel[2]
            mujoco.mj_step(m, d)
            if d.ncon and not hit:
                hit, v_in = True, -vz
            if hit:
                v_out = max(v_out, d.qvel[2])
                if d.qvel[2] < 0 and v_out > 0:
                    break
        return v_out / v_in

    lo, hi = 0.01, 1.0
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bounce(mid) > e else (lo, mid)
    return (lo + hi) / 2


def compile_model(program, spec):
    """(MuJoCo model, name mapping, edited scene). Moving geoms get their own friction and restitution."""
    import mujoco
    from ..program.physics import _compile

    s = edited_scene(program, spec)
    xml, mapping = _compile(s, timestep=1 / STEP_HZ, allow_estimated_scale=True)
    by = {o["id"]: o for o in s["objects"]}
    for m in spec["moving"]:
        name = mapping["objects"][m["id"]]
        parts = by[m["id"]].get("parts") if by[m["id"]].get("representation") == "parts" else None
        if parts and all("mass_fraction" in p for p in parts):  # the mass follows the modelled parts
            total = sum(p["mass_fraction"] for p in parts)
            for k, p in enumerate(parts):
                share = m["mass"] * p["mass_fraction"] / total / max(1, len(p.get("collision_parts") or []))
                xml = re.sub(
                    rf'(<geom name="{name}_geom_{k:03d}(?:_\d+)?"[^>]*? mass=")[^"]*"',
                    lambda g: f'{g.group(1)}{share:.6g}"',
                    xml,
                )
        ratio = dampratio_for(round(float(m.get("restitution", 0.0)), 3))
        inner = re.search(rf'<body name="{name}"[^>]*>(.*?)</body>', xml, re.S).group(1)
        new = re.sub(
            r"<geom ", f'<geom priority="2" solref="0.006 {ratio:.4f}" friction="{m["friction"]} 0.005 0.0001" ', inner
        )
        new = re.sub(r'(priority="2" solref="[^"]*" friction="[^"]*" [^>]*?) (friction|solref)="[^"]*"', r"\1", new)
        xml = xml.replace(inner, new)
    return mujoco.MjModel.from_xml_string(xml), mapping, s


def overlaps(model, data, bodies, back):
    """{(moving id, other id): depth in metres} of every overlap of a moving body with anything else, as posed in data."""
    import mujoco

    name = lambda b: back.get(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b), "world")
    out = {}
    for c in data.contact[: data.ncon]:
        b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        for oid, b in bodies.items():
            if b in (b1, b2):
                key = (oid, name(b2 if b == b1 else b1))
                out[key] = max(out.get(key, 0.0), float(-c.dist))
    return out


def depenetrate(model, data, dynamic, margin=0.002, rounds=60):
    """Move the dynamic bodies out of their initial overlaps (reconstructed boxes touch walls and neighbours) along the
    contact normals, before anything moves."""
    import mujoco

    for _ in range(rounds):
        mujoco.mj_forward(model, data)
        shift, worst = {b: np.zeros(3) for b in dynamic}, 0.0
        for c in data.contact[: data.ncon]:
            if c.dist >= -margin:
                continue
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            normal, depth = np.asarray(c.frame[:3]), -c.dist + margin  # the normal points from geom1 to geom2
            worst = max(worst, -c.dist)
            share = 0.5 if b1 in dynamic and b2 in dynamic else 1.0
            if b2 in dynamic:
                shift[b2] += normal * depth * share
            if b1 in dynamic:
                shift[b1] -= normal * depth * share
        if worst < margin:
            break
        for b, v in shift.items():
            v = v.copy()
            v[2] = max(v[2], 0.0)  # never into the floor
            a = model.jnt_qposadr[model.body_jntadr[b]]
            data.qpos[a : a + 3] += 0.5 * v
    mujoco.mj_forward(model, data)


def set_down(model, data, reach, margin=0.002):
    """Rest every dynamic body on what lies below it, when that is within `reach[body]` metres: reconstructed objects
    hover a little above their support or stand a little inside it (a slab on the ground has no normal that leads
    out), and the simulation starts from rest."""
    import mujoco

    def sunk(b):
        mujoco.mj_forward(model, data)
        return any(
            c.dist < -margin and b in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
            for c in data.contact[: data.ncon]
        )

    for b, far in reach.items():
        z = model.jnt_qposadr[model.body_jntadr[b]] + 2
        start, low, high = data.qpos[z], 0.0, far
        if sunk(b):
            data.qpos[z] = start + far
            if sunk(b):  # not something it stands in: it stays where it was reconstructed
                data.qpos[z] = start
                continue
            for _ in range(12):
                middle = (low + high) / 2
                data.qpos[z] = start + middle
                low, high = (middle, high) if sunk(b) else (low, middle)
            data.qpos[z] = start + high
            continue
        data.qpos[z] = start - far
        if not sunk(b):  # nothing below within reach: it stays where it was reconstructed
            data.qpos[z] = start
            continue
        for _ in range(12):
            middle = (low + high) / 2
            data.qpos[z] = start - middle
            low, high = (low, middle) if sunk(b) else (middle, high)
        data.qpos[z] = start - low
    mujoco.mj_forward(model, data)


def simulate(program, spec, duration):
    """Run the spec for `duration` seconds. Returns {'hz', 'ids', 'pos': {id: (n, 3)}, 'quat': {id: (n, 4) wxyz},
    'scene': the edited scene program, 'summary': per object where it went and when it stopped, the first time of every
    contact of a moving object ('id|other id': seconds), how deep each pair overlapped as reconstructed and at worst
    during the run (metres), and how far each object was moved out of its initial overlaps}."""
    import mujoco
    from scipy.spatial.transform import Rotation

    model, mapping, edited = compile_model(program, spec)
    data = mujoco.MjData(model)
    ids = [m["id"] for m in spec["moving"]]
    bodies = {oid: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mapping["objects"][oid]) for oid in ids}
    back = {v: k for k, v in mapping["objects"].items()}
    mujoco.mj_forward(model, data)
    at_start = overlaps(model, data, bodies, back)  # as reconstructed, before anything is moved apart
    placed = {oid: data.xpos[b].copy() for oid, b in bodies.items()}
    depenetrate(model, data, set(bodies.values()))
    moved = {oid: float(np.linalg.norm(data.xpos[b] - placed[oid])) for oid, b in bodies.items()}
    heights = {o["id"]: float(o["scale"][2]) for o in edited["objects"]}
    set_down(model, data, {b: heights[oid] / 2 for oid, b in bodies.items()})
    for m in spec["moving"]:
        b = bodies[m["id"]]
        a = model.jnt_dofadr[model.body_jntadr[b]]
        data.qvel[a : a + 3] = m.get("v0") or [0, 0, 0]
        data.qvel[a + 3 : a + 6] = data.xmat[b].reshape(3, 3).T @ np.asarray(m.get("w0") or [0, 0, 0], float)
    events = sorted(spec.get("gravity_events", []), key=lambda e: e["t"])
    n, steps = int(round(duration * SIM_HZ)) + 1, STEP_HZ // SIM_HZ
    pos, quat = {o: np.zeros((n, 3)) for o in ids}, {o: np.zeros((n, 4)) for o in ids}
    contacts, deepest = {}, {}
    for i in range(n):
        for oid, b in bodies.items():
            pos[oid][i], quat[oid][i] = data.xpos[b], data.xquat[b]
        if i == n - 1:
            break
        for event in events:
            if data.time + 1e-9 >= event["t"]:
                model.opt.gravity[:] = event["g"]
        for _ in range(steps):
            mujoco.mj_step(model, data)
            for key, depth in overlaps(model, data, bodies, back).items():
                contacts.setdefault(key, round(data.time, 4))
                deepest[key] = max(deepest.get(key, 0.0), depth)
    objects = {}
    for oid in ids:
        p, q = pos[oid], quat[oid]
        speed = np.linalg.norm(np.diff(p, axis=0), axis=1) * SIM_HZ
        turn = (
            np.degrees(
                (Rotation.from_quat(q[1:, [1, 2, 3, 0]]) * Rotation.from_quat(q[:-1, [1, 2, 3, 0]]).inv()).magnitude()
            )
            * SIM_HZ
        )
        active = np.nonzero((speed > 0.02) | (turn > 3.0))[0]
        rotation = Rotation.from_quat(q[-1][[1, 2, 3, 0]]) * Rotation.from_quat(q[0][[1, 2, 3, 0]]).inv()
        objects[oid] = dict(
            start=p[0].round(3).tolist(),
            end=p[-1].round(3).tolist(),
            displacement=float(np.linalg.norm(p[-1] - p[0])),
            path=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            max_height_gain=float(p[:, 2].max() - p[0, 2]),
            height_change=float(p[-1, 2] - p[0, 2]),
            stop_time=float((active[-1] + 1) / SIM_HZ) if len(active) else 0.0,
            rotation_deg=float(np.degrees(rotation.magnitude())),
            tilt_deg=float(np.degrees(np.arccos(np.clip(rotation.as_matrix()[2, 2], -1, 1)))),
        )
    pairs = lambda d: {f"{a}|{b}": round(v, 4) for (a, b), v in d.items()}
    summary = dict(
        objects=objects,
        first_contacts=pairs(contacts),
        overlap_at_start=pairs(at_start),
        moved_apart_at_start={o: round(v, 4) for o, v in moved.items()},
        penetration=pairs(deepest),
        max_penetration=round(max(deepest.values(), default=0.0), 4),
        duration=duration,
    )
    return dict(hz=SIM_HZ, ids=ids, pos=pos, quat=quat, scene=edited, summary=summary)


def poses_at(sim, times):
    """Per time, {id: {'translation', 'rotation'}} of the moving objects (the form the proxy renderer takes)."""
    idx = np.clip(np.round(np.asarray(times) * sim["hz"]).astype(int), 0, len(sim["pos"][sim["ids"][0]]) - 1)
    return [
        {o: dict(translation=sim["pos"][o][i].tolist(), rotation=sim["quat"][o][i].tolist()) for o in sim["ids"]}
        for i in idx
    ]


def _render_job(job):
    scene, poses, c2w, K, background, watch = job
    from ..proxy.renderer import ProxyRenderer

    frames, shares = [], []
    with ProxyRenderer(W, H, background=background) as renderer:
        for pose, m, k in zip(poses, c2w, K):
            r = renderer.render(scene, m, k, object_poses=pose)
            frames.append(r.rgb)
            shares.append(
                [float((r.instance == r.object_ids.index(o) + 1).mean()) if o in r.object_ids else 0.0 for o in watch]
            )
    return np.stack(frames), np.array(shares).reshape(len(frames), len(watch))


def render(scene, poses, c2w, K, watch=(), workers=None):
    """Proxy frames (n, H, W, 3) of the edited scene with the per-frame object poses, along the cameras c2w / K, and the
    (n, len(watch)) share of each frame that every watched object covers."""
    import os
    from multiprocessing import get_context
    from ..proxy.renderer import scene_background

    c2w, K = np.asarray(c2w, float), np.asarray(K, float)
    K = np.repeat(K[None], len(c2w), 0) if K.ndim == 2 else K
    workers = max(1, min(workers or min(24, os.cpu_count() or 2), len(c2w)))
    background = scene_background(scene)
    jobs = [
        (scene, [poses[i] for i in part], c2w[part], K[part], background, list(watch))
        for part in np.array_split(np.arange(len(c2w)), workers)
        if len(part)
    ]
    if len(jobs) == 1:
        results = [_render_job(jobs[0])]
    else:
        with get_context("spawn").Pool(len(jobs)) as pool:
            results = pool.map(_render_job, jobs)
    return np.concatenate([r[0] for r in results]), np.concatenate([r[1] for r in results])


def frame_times(n):
    return np.arange(n) / FPS
