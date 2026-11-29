"""MuJoCo scene compiler and measured simulation checks.

Reconstructed visual geometry does not establish mass, friction or hidden joint
mechanisms. Defaults are recorded as assumptions.
No simulator/GPU is required until ``simulate`` is called.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .mesh import object_parts, local_mesh


def _fmt(values):
    return " ".join(f"{float(x):.12g}" for x in np.atleast_1d(values))


def _compile(scene, *, asset_root=None, timestep=1 / 960, allow_estimated_scale=False):
    if scene.get("units") != "metres" and not allow_estimated_scale:
        raise ValueError("metric simulation requires units=metres or explicit allow_estimated_scale=True")
    if "up" not in scene.get("scene_frame", {}):
        raise ValueError("physics requires an explicit scene_frame.up; world Z is not assumed")
    up = np.asarray(scene["scene_frame"]["up"], dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-10:
        raise ValueError("scene_frame.up must be a finite nonzero vector")
    up /= np.linalg.norm(up)
    gravity = np.asarray(scene.get("physics", {}).get("gravity", -9.81 * up), dtype=float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError("gravity must be finite xyz")
    root = ET.Element("mujoco", model=str(scene["scene_id"]))
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="true", autolimits="true")
    ET.SubElement(
        root, "option", timestep=str(timestep), gravity=_fmt(gravity), integrator="implicitfast", iterations="100"
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="0.6 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.001", condim="4")
    ET.SubElement(default, "joint", damping="2", armature="0.001")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    actuators = ET.SubElement(root, "actuator")
    mapping = {"objects": {}, "joints": {}, "assumptions": [], "mesh_collision": []}
    if scene.get("units") != "metres":
        mapping["assumptions"].append(
            "Estimated scene units explicitly treated as metres; physical scale is unverified."
        )
    for oi, obj in enumerate(scene["objects"]):
        oid = obj["id"]
        name = f"object_{oi:04d}"
        physical = obj.get("physics", {})
        mapping["assumptions"].extend(f"{oid}: {value}" for value in obj.get("refinement", {}).get("assumptions", []))
        mapping["objects"][oid] = name
        body = ET.SubElement(world, "body", name=name, pos=_fmt(obj["translation"]), quat=_fmt(obj["rotation"]))
        if physical.get("dynamic", False):
            ET.SubElement(body, "freejoint", name=f"{name}_free")
        if "mass" not in physical or "friction" not in physical:
            mapping["assumptions"].append(f"{oid}: density/mass or friction uses assumed defaults where unspecified.")
        if physical.get("parameter_source") != "measured":
            mapping["assumptions"].append(
                f"{oid}: supplied physical parameters are program/user assumptions, not recovered measurements."
            )
        parts = object_parts(obj, asset_root)
        volumes = []
        for part in parts:
            if part.get("layout_surface"):
                volumes.append(float(part["volume"]))
            elif part.get("shape", "box") == "box":
                volumes.append(float(np.prod(part["scale"])))
            else:
                v, _ = local_mesh(part, asset_root)
                volumes.append(max(float(np.prod(np.ptp(v, axis=0))), 1e-8))
        total_volume = sum(volumes)
        masses = [
            float(physical["mass"]) * volume / total_volume
            if "mass" in physical
            else float(physical.get("density", 500)) * volume
            for volume in volumes
        ]
        bodies = {"base": (body, np.zeros(3))}
        for ji, joint in enumerate(obj.get("joints", [])):
            if joint["type"] not in ("hinge", "slide"):
                raise ValueError("joint type must be hinge or slide")
            if joint["body"] in bodies:
                raise ValueError("moving bodies must have unique IDs and one joint")
            jname = f"{name}_joint_{ji:03d}"
            origin = np.asarray(joint.get("origin", [0, 0, 0]), dtype=float)
            child = ET.SubElement(body, "body", name=f"{name}_moving_{ji:03d}", pos=_fmt(origin))
            axis = np.asarray(joint["axis"], dtype=float)
            axis /= np.linalg.norm(axis)
            bounds = np.asarray(joint["range"], dtype=float)
            if bounds.shape != (2,) or not bounds[0] < bounds[1]:
                raise ValueError("joint limits must be increasing")
            ET.SubElement(
                child,
                "joint",
                name=jname,
                type=joint["type"],
                axis=_fmt(axis),
                range=_fmt(bounds),
                damping=str(joint.get("damping", 2)),
                frictionloss=str(joint.get("frictionloss", 0.05)),
            )
            aname = f"{jname}_servo"
            # Default response frequency is independent of assumed drawer mass.
            # For hinges, a box-volume inertia estimate suffices for controller
            # initialization; actual motion/contact is still measured by MuJoCo.
            effective_inertia = 0.0
            for part, mass in zip(parts, masses):
                if part.get("body", "base") != joint["body"]:
                    continue
                if joint["type"] == "slide":
                    effective_inertia += mass
                else:
                    vertices, _ = local_mesh(part, asset_root)
                    center = vertices.mean(axis=0)
                    offset = center - origin
                    centered = vertices - center
                    covariance = centered.T @ centered / (len(vertices) * 3)
                    effective_inertia += mass * (
                        np.trace(covariance) - axis @ covariance @ axis + offset @ offset - (offset @ axis) ** 2
                    )
            default_kp = max(600.0, effective_inertia * (2 * np.pi * 8) ** 2)
            damping = {"kv": str(joint["kv"])} if "kv" in joint else {"dampratio": str(joint.get("dampratio", 1.0))}
            ET.SubElement(
                actuators,
                "position",
                name=aname,
                joint=jname,
                kp=str(joint.get("kp", default_kp)),
                **damping,
                ctrlrange=_fmt(bounds),
                forcerange=_fmt(joint.get("force_range", [-500, 500])),
            )
            bodies[joint["body"]] = (child, origin)
            mapping["joints"][f"{oid}/{joint['id']}"] = {
                "name": jname,
                "actuator": aname,
                "range": bounds.tolist(),
                "type": joint["type"],
                "position": float(joint.get("position", 0)),
            }
        for pi, (part, volume) in enumerate(zip(parts, volumes)):
            body_key = part.get("body", "base")
            if body_key not in bodies:
                raise ValueError(f"part references unknown moving body {body_key}")
            parent, origin = bodies[body_key]
            args = {"name": f"{name}_geom_{pi:03d}", "friction": _fmt(physical.get("friction", [0.6, 0.005, 0.0001]))}
            if "mass" in physical:
                args["mass"] = str(float(physical["mass"]) * volume / total_volume)
            else:
                args["density"] = str(physical.get("density", 500))
            if part.get("collision", True) is False:
                args.update(contype="0", conaffinity="0")
            if part.get("shape", "box") == "box":
                args.update(
                    type="box",
                    size=_fmt(np.asarray(part["scale"]) / 2),
                    pos=_fmt(np.asarray(part.get("translation", [0, 0, 0])) - origin),
                    quat=_fmt(part.get("rotation", [1, 0, 0, 0])),
                )
            else:
                # MuJoCo mesh collision uses a convex hull. Concave objects must
                # provide convex collision_parts; never claim hollow mesh contact.
                collision = part.get("collision_parts")
                if part.get("layout_surface") and not collision:
                    raise ValueError("layout_surface requires exact convex collision decomposition")
                if collision:
                    for ci, collider in enumerate(collision):
                        carg = {**args, "name": f"{args['name']}_{ci}"}
                        if collider.get("shape", "box") == "box":
                            carg.update(
                                type="box",
                                size=_fmt(np.asarray(collider["scale"]) / 2),
                                pos=_fmt(np.asarray(collider.get("translation", [0, 0, 0])) - origin),
                                quat=_fmt(collider.get("rotation", [1, 0, 0, 0])),
                            )
                        else:
                            cv, cf = local_mesh(collider, asset_root)
                            meshname = f"{name}_collision_{pi}_{ci}"
                            ET.SubElement(
                                assets,
                                "mesh",
                                name=meshname,
                                vertex=_fmt((cv - origin).reshape(-1)),
                                face=" ".join(map(str, cf.reshape(-1))),
                            )
                            carg.update(type="mesh", mesh=meshname)
                        if "mass" in carg:
                            carg["mass"] = str(float(carg["mass"]) / len(collision))
                        ET.SubElement(parent, "geom", **carg)
                    if part.get("layout_surface"):
                        mapping["mesh_collision"].append(
                            {
                                "object_id": oid,
                                "part_id": part["id"],
                                "mode": (
                                    "layout_shell_exact_convex_partition"
                                    if part.get("layout_shell")
                                    else "layout_surface_exact_convex_partition"
                                ),
                                "parts": len(collision),
                                "holes_preserved": True,
                            }
                        )
                    continue
                v, f = local_mesh(part, asset_root)
                meshname = f"{name}_mesh_{pi}"
                ET.SubElement(
                    assets,
                    "mesh",
                    name=meshname,
                    vertex=_fmt((v - origin).reshape(-1)),
                    face=" ".join(map(str, f.reshape(-1))),
                )
                args.update(type="mesh", mesh=meshname)
                mapping["mesh_collision"].append({"object_id": oid, "part_id": part["id"], "mode": "convex_hull"})
                mapping["assumptions"].append(
                    f"{oid}/{part['id']}: convex-hull collision; provide collision_parts for concavity."
                )
            ET.SubElement(parent, "geom", **args)
    return ET.tostring(root, encoding="unicode"), mapping
