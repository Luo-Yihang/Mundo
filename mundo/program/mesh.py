"""Deterministic scene programs, explicit refinements, and portable asset export.

Object boxes use full side lengths, wxyz quaternions, and local Z up. Parts
are expressed in object coordinates. Joint axes/origins are also object-local;
the scene's world up is never silently changed. All refinement is opt-in.
Optional coarse_boxes remain a single coarse logical object: the root box is
the whole-instance detection envelope, while 2--4 local boxes define occupancy.
Generate this decomposition after bbox fitting; any later bbox edit must remove
and recompute it. Local coordinates do not automatically track root size edits.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import validate_coarse_boxes

BOX_VERTICES = (
    np.array(
        [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
        dtype=float,
    )
    / 2
)
BOX_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)


def rotation_matrix(quaternion: list[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError("rotation must be a finite nonzero wxyz quaternion")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def matrix_quaternion(matrix: np.ndarray) -> list[float]:
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]].tolist()


@dataclass
class MeshPart:
    object_id: str
    part_id: str
    vertices: np.ndarray  # world coordinates
    faces: np.ndarray
    category: str
    fine: bool = False
    layout_grid: dict | None = None  # Rendering-only adjacency metadata.


def proxy_category(obj: dict) -> str:
    """Motion or refinement never implies the new-object role."""
    role = obj.get("role", obj.get("proxy_role"))
    category = obj.get("category", "object").lower()
    if role == "new_object" or category == "new_object":
        if not obj.get("user_added") or obj.get("context_present", True):
            raise ValueError(f"{obj['id']}: new_object requires user_added=true and context_present=false")
        return "new_object"
    if category == "floor" and obj.get("ground"):  # open ground is drawn as terrain, pavement or water
        return obj["ground"]
    return category


def object_parts(obj: dict, asset_root: str | Path | None = None) -> list[dict]:
    """Resolve part geometry. Mesh vertices are metric object-local coordinates."""
    # Shared by rendering, GLB export and MuJoCo; do not let a direct
    # exporter bypass compound-geometry validation at the scene boundary.
    validate_coarse_boxes(obj)
    rep = obj.get("representation", "box")
    if rep in {"layout_surface", "layout_shell"}:
        from .surface import compile_layout_surface
        from .shell import compile_layout_shell

        compiled = (compile_layout_shell if rep == "layout_shell" else compile_layout_surface)(obj)
        return [
            {
                "id": "surface",
                "shape": "mesh",
                "body": "base",
                "vertices": compiled["vertices"],
                "faces": compiled["faces"],
                "collision_parts": compiled["collision_parts"],
                "layout_surface": True,
                "layout_shell": rep == "layout_shell",
                "volume": compiled["volume"],
                "topology": compiled["topology"],
            }
        ]
    if rep == "box":
        if "coarse_boxes" in obj:
            return [{**deepcopy(child), "shape": "box", "body": "base"} for child in obj["coarse_boxes"]]
        return [
            {
                "id": "box",
                "shape": "box",
                "scale": obj["scale"],
                "translation": [0, 0, 0],
                "rotation": [1, 0, 0, 0],
                "body": "base",
            }
        ]
    if rep == "parts":
        if not obj.get("parts"):
            raise ValueError(f"{obj['id']}: parts representation is empty")
        return obj["parts"]
    if rep == "mesh":
        mesh = deepcopy(obj.get("mesh", {}))
        mesh.setdefault("id", "mesh")
        mesh["shape"] = "mesh"
        mesh.setdefault("body", "base")
        return [mesh]
    raise ValueError(f"unknown representation {rep!r}")


def local_mesh(part: dict, asset_root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    if part.get("shape", "box") == "box":
        scale = np.asarray(part["scale"], dtype=float)
        if scale.shape != (3,) or np.any(scale <= 0) or not np.all(np.isfinite(scale)):
            raise ValueError("box scale must contain three positive finite side lengths")
        vertices, faces = BOX_VERTICES * scale, BOX_FACES.copy()
    else:
        if "path" in part:
            path = Path(part["path"])
            if not path.is_absolute():
                path = Path(asset_root or ".") / path
            if path.suffix.lower() != ".npz":
                raise ValueError("portable mesh assets use NPZ vertices/faces; convert source meshes on import")
            with np.load(path, allow_pickle=False) as data:
                vertices, faces = data["vertices"].copy(), data["faces"].copy()
        else:
            vertices, faces = np.asarray(part["vertices"]), np.asarray(part["faces"])
        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.all(np.isfinite(vertices)):
            raise ValueError("mesh vertices must be finite Nx3")
        if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("mesh faces must be integer Mx3 triangles")
        if faces.size == 0 or faces.min() < 0 or faces.max() >= len(vertices):
            raise ValueError("mesh faces are empty or outside vertex array")
        vertices = vertices * np.asarray(part.get("mesh_scale", [1, 1, 1]))
    vertices = vertices @ rotation_matrix(part.get("rotation", [1, 0, 0, 0])).T
    vertices += np.asarray(part.get("translation", [0, 0, 0]))
    return vertices, faces.astype(np.int32)


def joint_transform(joint: dict, position: float) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(joint["axis"], dtype=float)
    if np.linalg.norm(axis) < 1e-12:
        raise ValueError("joint axis cannot be zero")
    axis /= np.linalg.norm(axis)
    if joint["type"] == "slide":
        return np.eye(3), axis * position
    if joint["type"] != "hinge":
        raise ValueError("supported joints are slide and hinge")
    R = Rotation.from_rotvec(axis * position).as_matrix()
    origin = np.asarray(joint.get("origin", [0, 0, 0]))
    return R, origin - R @ origin


def scene_geometry(
    scene: dict,
    joint_positions: dict | None = None,
    object_poses: dict | None = None,
    asset_root: str | Path | None = None,
) -> list[MeshPart]:
    result = []
    joint_positions, object_poses = joint_positions or {}, object_poses or {}
    for obj in scene["objects"]:
        oid = obj["id"]
        pose = object_poses.get(oid, obj)
        R = rotation_matrix(pose["rotation"])
        translation = np.asarray(pose["translation"])
        body_joints = {j["body"]: j for j in obj.get("joints", [])}
        if len(body_joints) != len(obj.get("joints", [])):
            raise ValueError("each moving body must have one joint; nested mechanisms require separate objects")
        for part in object_parts(obj, asset_root):
            vertices, faces = local_mesh(part, asset_root)
            joint = body_joints.get(part.get("body", "base"))
            if joint is not None:
                position = joint_positions.get(f"{oid}/{joint['id']}", joint.get("position", 0.0))
                jr, jt = joint_transform(joint, float(position))
                vertices = vertices @ jr.T + jt
            grid = None
            if obj.get("geometry_role") == "observed_layout" and obj.get("representation", "box") == "box":
                provenance = obj.get("provenance", {})
                if obj.get("plane_id") and "cell_size" in provenance and "grid_rectangle_xywh" in provenance:
                    grid = {
                        "plane_id": obj["plane_id"],
                        "cell_size": provenance["cell_size"],
                        "rectangle": provenance["grid_rectangle_xywh"],
                    }
            result.append(
                MeshPart(
                    oid,
                    part["id"],
                    vertices @ R.T + translation,
                    faces,
                    proxy_category(obj),
                    obj.get("representation", "box") not in {"box", "layout_surface", "layout_shell"},
                    grid,
                )
            )
    return result


def write_glb(scene: dict, path: str | Path, *, asset_root=None, joint_positions=None) -> Path:
    """Write a self-contained glTF 2 binary using baked world geometry and unlit materials."""
    from ..proxy.renderer import category_color, presentation_opacity

    blob = bytearray()
    doc = {
        "asset": {"version": "2.0", "generator": "mundo"},
        "scene": 0,
        "scenes": [{"nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "bufferViews": [],
        "accessors": [],
        "extensionsUsed": ["KHR_materials_unlit"],
    }
    materials = {}

    def accessor(array, component, kind, target):
        while len(blob) % 4:
            blob.append(0)
        offset = len(blob)
        blob.extend(array.tobytes())
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": array.nbytes, "target": target})
        entry = {"bufferView": view, "componentType": component, "count": len(array), "type": kind}
        if kind == "VEC3":
            entry.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        doc["accessors"].append(entry)
        return len(doc["accessors"]) - 1

    for part in scene_geometry(scene, joint_positions, asset_root=asset_root):
        if part.category not in materials:
            materials[part.category] = len(doc["materials"])
            doc["materials"].append(
                {
                    "name": part.category,
                    "doubleSided": True,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [
                            *category_color(part.category).tolist(),
                            presentation_opacity(part.category),
                        ],
                        "metallicFactor": 0,
                        "roughnessFactor": 1,
                    },
                    "extensions": {"KHR_materials_unlit": {}},
                    "alphaMode": "BLEND" if presentation_opacity(part.category) < 1 else "OPAQUE",
                }
            )
        # Preserve the source world frame and identify its up axis in extras;
        # consumers must transform the scene and cameras together when normalizing.
        vi = accessor(np.asarray(part.vertices, dtype="<f4"), 5126, "VEC3", 34962)
        fi = accessor(np.asarray(part.faces.reshape(-1), dtype="<u4"), 5125, "SCALAR", 34963)
        idx = len(doc["meshes"])
        doc["meshes"].append(
            {"primitives": [{"attributes": {"POSITION": vi}, "indices": fi, "material": materials[part.category]}]}
        )
        doc["nodes"].append(
            {
                "name": f"{part.object_id}/{part.part_id}",
                "mesh": idx,
                "extras": {"object_id": part.object_id, "part_id": part.part_id},
            }
        )
        doc["scenes"][0]["nodes"].append(idx)
    doc["extras"] = {
        "scene_id": scene["scene_id"],
        "units": scene.get("units", "estimated"),
        "scene_frame": scene.get("scene_frame", {}),
        "coordinates": "preserved source world; see scene_frame.up",
    }
    doc["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob))
    data += struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def export_bundle(
    scene: dict,
    output_dir: str | Path,
    *,
    asset_root=None,
    simulation: dict | None = None,
    camera_frames: list[dict] | None = None,
) -> dict:
    """Export portable JSON, rebuild script and GLB.

    The GLB is a geometry snapshot; authoritative dynamics are executed by
    the accompanying MuJoCo compiler.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    portable = deepcopy(scene)
    for obj in portable["objects"]:
        for part in object_parts(obj):
            if "path" in part:
                v, f = local_mesh(part, asset_root)
                part.update(vertices=v.tolist(), faces=f.tolist(), translation=[0, 0, 0], rotation=[1, 0, 0, 0])
                part.pop("path")
                part.pop("mesh_scale", None)
                if obj.get("representation") == "mesh":
                    obj["mesh"] = part
    (out / "scene.json").write_text(json.dumps(portable, indent=2) + "\n")
    (out / "scene.py").write_text('''"""Rebuild this bundle with Mundo installed."""
import json
from pathlib import Path
from mundo.program.mesh import export_bundle
root = Path(__file__).resolve().parent
if __name__ == "__main__":
    simulation = json.loads((root / "simulation.json").read_text()) if (root / "simulation.json").exists() else None
    cameras = json.loads((root / "cameras.json").read_text()) if (root / "cameras.json").exists() else None
    export_bundle(json.loads((root / "scene.json").read_text()), root / "rebuilt", simulation=simulation, camera_frames=cameras)
''')
    write_glb(portable, out / "scene.glb")
    if camera_frames is not None:
        (out / "cameras.json").write_text(json.dumps(camera_frames, separators=(",", ":")))
    if simulation is not None:
        if simulation["scene_id"] != scene["scene_id"]:
            raise ValueError("simulation and scene IDs do not match")
        animation = []
        for state in simulation["states"]:
            transforms = {}
            for obj in portable["objects"]:
                oid = obj["id"]
                pose = state["object_poses"].get(oid, obj)
                rest = np.eye(4)
                rest[:3, :3] = rotation_matrix(obj["rotation"])
                rest[:3, 3] = obj["translation"]
                current = np.eye(4)
                current[:3, :3] = rotation_matrix(pose["rotation"])
                current[:3, 3] = pose["translation"]
                body_joints = {j["body"]: j for j in obj.get("joints", [])}
                for part in object_parts(obj):
                    jrest, jcurrent = np.eye(4), np.eye(4)
                    joint = body_joints.get(part.get("body", "base"))
                    if joint:
                        q0 = joint.get("position", 0.0)
                        q = state["joint_positions"].get(f"{oid}/{joint['id']}", q0)
                        jrest[:3, :3], jrest[:3, 3] = joint_transform(joint, q0)
                        jcurrent[:3, :3], jcurrent[:3, 3] = joint_transform(joint, q)
                    transforms[f"{oid}/{part['id']}"] = (current @ jcurrent @ np.linalg.inv(rest @ jrest)).tolist()
            animation.append({"time": state["time"], "transforms": transforms})
        (out / "animation.json").write_text(
            json.dumps({"fps": simulation["fps"], "frames": animation}, separators=(",", ":"))
        )
        (out / "simulation.json").write_text(json.dumps(simulation, indent=2) + "\n")
    files = ["scene.json", "scene.py", "scene.glb"]
    if camera_frames is not None:
        files.append("cameras.json")
    if simulation is not None:
        files.extend(["animation.json", "simulation.json"])
    manifest = {
        "scene_id": scene["scene_id"],
        "files": {p: hashlib.sha256((out / p).read_bytes()).hexdigest() for p in files},
        "physics_parameters": "assumptions unless measured",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
