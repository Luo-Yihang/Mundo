"""Unlit, opaque proxy rasterization with true crease edges.

Frames are drawn by MuJoCo's native renderer. Cameras are OpenCV c2w and K uses integer pixel centers. No source
textures are sampled.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ..program.mesh import MeshPart, scene_geometry

PALETTE = {
    "unknown": "#30343b",
    "object": "#eeeeee",
    "human": "#f39442",
    "new_object": "#f39442",
    "vehicle": "#c66b63",
    "floor": "#707070",
    "wall": "#a9b6c6",
    "ceiling": "#bba2dc",
    "window": "#56c8d8",
    "door": "#ad7756",
    "door_leaf": "#ad7756",
    "glass_panel": "#eeeeee",
    "glass_door": "#ad7756",
    "sky": "#6495ed",
    # Outdoor classes of the proxy palette.
    "water": "#237dbe",
    "terrain": "#a58b68",
    "road_paved": "#707070",
    "vegetation": "#509650",
    "building_structure": "#8798ad",
    "infrastructure": "#eb871e",
    "animal": "#cd964b",
}


# Ground and water are surfaces, not bodies: they are drawn as plain colour without edge lines, so open ground, a
# raised bank and a pavement or water patch read as flat areas.
PLAIN_SURFACES = frozenset({"water", "terrain", "road_paved"})


def category_color(category: str) -> np.ndarray:
    value = PALETTE.get(category.lower(), PALETTE["object"])
    return np.array([int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def presentation_opacity(category: str) -> float:
    """Every category is drawn opaque."""
    return 1.0


def crease_edges(vertices: np.ndarray, faces: np.ndarray, angle: float = 30) -> np.ndarray:
    """Boundary/crease segments; coplanar triangulation diagonals are omitted."""
    vertices, inverse = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    faces = inverse[faces]
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    pairs = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    ns = np.tile(normals, (3, 1))
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs, ns = pairs[order], ns[order]
    unique, starts, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    keep = counts != 2
    shared = np.flatnonzero(counts == 2)
    keep[shared] = np.abs((ns[starts[shared]] * ns[starts[shared] + 1]).sum(1)) < np.cos(np.deg2rad(angle))
    return vertices[unique[keep]]


def smooth_wall_joins(
    parts: list[MeshPart], angle: float = 30, reach: float = 0.3
) -> dict[tuple[str, str], np.ndarray]:
    """Edges of wall parts without the lines where two parts of one bent wall meet: a curved wall is many flat parts, and
    a line at every part would draw facets the wall does not have. Parts that meet at a real corner keep their edge."""
    walls = [p for p in parts if p.category == "wall" and not p.layout_grid and len(p.faces)]
    if len(walls) < 2:
        return {}
    rows = []
    for part in walls:
        tri = part.vertices[part.faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        size = np.linalg.norm(normal, axis=1)
        if size.max() <= 0:
            return {}
        rows.append((part, crease_edges(part.vertices, part.faces), normal[int(np.argmax(size))] / size.max()))
    limit = np.cos(np.deg2rad(angle))
    result = {}
    middles = [(e[:, 0] + e[:, 1]) / 2 if len(e) else np.zeros((0, 3)) for _, e, _ in rows]
    directions = [(e[:, 1] - e[:, 0]) if len(e) else np.zeros((0, 3)) for _, e, _ in rows]
    for i, (part, edges, normal) in enumerate(rows):
        keep = np.ones(len(edges), bool)
        for j, (_, other, normal_other) in enumerate(rows):
            if i == j or not len(other) or abs(normal @ normal_other) < limit or abs(normal @ normal_other) > 1 - 1e-9:
                continue
            gap = np.linalg.norm(middles[i][:, None] - middles[j][None], axis=2)
            lengths = np.linalg.norm(directions[i], axis=1)
            lengths_other = np.linalg.norm(directions[j], axis=1)
            # an edge along the wall's own height, next to one of the same length on the neighbour
            joined = (
                (gap < reach)
                & (np.abs(lengths[:, None] - lengths_other[None]) < reach)
                & (lengths[:, None] > 2 * reach)
            )
            keep &= ~joined.any(1)
        if not keep.all():
            result[(part.object_id, part.part_id)] = edges[keep]
    return result


def layout_boundary_edges(parts: list[MeshPart]) -> dict[tuple[str, str], np.ndarray]:
    """Hide coplanar grid joins while preserving observed holes and silhouettes.

    Only explicit observed-layout grids participate. Filled triangles, depth,
    identities and object representation are untouched. Inconsistent metadata
    conservatively keeps ordinary crease edges instead of guessing adjacency.
    """
    groups = {}
    result = {}
    for part in parts:
        if part.layout_grid:
            groups.setdefault((part.layout_grid["plane_id"], part.category), []).append(part)
    for members in groups.values():
        if len(members) < 2:
            continue
        cells = {}
        compatible = True
        reference = None
        edges = {}
        for part in members:
            grid = part.layout_grid
            cell = float(grid["cell_size"])
            raw = np.asarray(grid["rectangle"])
            if raw.shape != (4,) or not np.isfinite(raw).all() or not np.array_equal(raw, np.round(raw)):
                compatible = False
                break
            x, y, w, h = map(int, raw)
            if cell <= 0 or min(w, h) <= 0 or w * h + len(cells) > 200000 or part.vertices.shape != (8, 3):
                compatible = False
                break
            u = (part.vertices[1] - part.vertices[0]) / (w * cell)
            v = (part.vertices[3] - part.vertices[0]) / (h * cell)
            normal = part.vertices[4] - part.vertices[0]
            origin = part.vertices[0] + normal / 2 - (u * x + v * y) * cell
            parameters = np.r_[origin, u, v, normal, cell]
            if not np.allclose([np.linalg.norm(u), np.linalg.norm(v), u @ v], [1, 1, 0], atol=1e-6):
                compatible = False
                break
            if reference is None:
                reference = parameters
            elif not np.allclose(parameters, reference, atol=cell * 1e-5, rtol=1e-7):
                compatible = False
                break
            key = (part.object_id, part.part_id)
            edges[key] = []
            for i in range(x, x + w):
                for j in range(y, y + h):
                    cells.setdefault((i, j), key)
        if not compatible:
            continue
        origin, u, v, normal, cell = reference[:3], reference[3:6], reference[6:9], reference[9:12], reference[12]

        def point(x, y, z):
            return origin + (u * x + v * y) * cell + normal * z

        vertices = set()
        for (x, y), key in cells.items():
            candidates = [
                ((x - 1, y), (x, y), (x, y + 1)),
                ((x + 1, y), (x + 1, y), (x + 1, y + 1)),
                ((x, y - 1), (x, y), (x + 1, y)),
                ((x, y + 1), (x, y + 1), (x + 1, y + 1)),
            ]
            for neighbor, a, b in candidates:
                if neighbor in cells:
                    continue
                for z in (-0.5, 0.5):
                    edges[key].append([point(*a, z), point(*b, z)])
                vertices.update((a, b))
        for x, y in vertices:
            around = [(x - 1, y - 1), (x, y - 1), (x, y), (x - 1, y)]
            occupied = [p in cells for p in around]
            # Straight boundary points need no thickness edge. Real outer/inner
            # corners and diagonal contacts retain it, including hole corners.
            straight = sum(occupied) == 2 and any(occupied[i] and occupied[(i + 1) % 4] for i in range(4))
            if straight:
                continue
            owners = [cells[p] for p in around if p in cells]
            if owners:
                edges[min(owners)].append([point(x, y, -0.5), point(x, y, 0.5)])
        result.update({key: np.asarray(value, dtype=float).reshape(-1, 2, 3) for key, value in edges.items()})
    return result


@dataclass
class RenderResult:
    rgb: np.ndarray
    depth: np.ndarray  # optical Z, +inf for background; unsmoothed sample
    instance: np.ndarray  # 0=background, object_ids[index-1]
    object_ids: list[str]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {"quality": 95, "subsampling": 0} if path.suffix.lower() in (".jpg", ".jpeg") else {}
        Image.fromarray(self.rgb).save(path, **kwargs)


class ProxyRenderer:
    def __init__(self, width=640, height=480, supersample=2, near=0.03, far=2000.0, background=None):
        if width <= 0 or height <= 0 or supersample not in (1, 2, 3, 4) or not 0 < near < far:
            raise ValueError("invalid renderer dimensions, supersampling, or clipping range")
        from .mujoco import MuJoCoProxy

        self.width, self.height, self.ss = int(width), int(height), int(supersample)
        self.near, self.far = near, far
        self.background = (
            background or os.environ.get("MUNDO_PROXY_BACKGROUND") or "unknown"
        )  # category that fills empty pixels
        self.native = MuJoCoProxy(self.width, self.height, self.ss, near, far, self.background)

    def render(
        self,
        scene: dict | list[MeshPart],
        c2w,
        K,
        *,
        joint_positions=None,
        object_poses=None,
        asset_root=None,
        draw_edges=True,
    ) -> RenderResult:
        pose, K = np.asarray(c2w, dtype=float), np.asarray(K, dtype=float)
        if pose.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(pose).all() or not np.isfinite(K).all():
            raise ValueError("camera must have finite c2w[4,4] and K[3,3]")
        if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("invalid focal length or homogeneous camera transform")
        if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
            raise ValueError("camera rotation must be orthonormal")
        parts = scene_geometry(scene, joint_positions, object_poses, asset_root) if isinstance(scene, dict) else scene
        ids = sorted({p.object_id for p in parts})
        idmap = {oid: i + 1 for i, oid in enumerate(ids)}
        layout_edges = {**layout_boundary_edges(parts), **smooth_wall_joins(parts)} if draw_edges else {}
        rgb, depth, instance = self.native.render(parts, pose, K, idmap, layout_edges, draw_edges)
        rgb = np.asarray(Image.fromarray(rgb).resize((self.width, self.height), Image.Resampling.LANCZOS))
        offset = self.ss // 2
        return RenderResult(
            rgb,
            depth[offset :: self.ss, offset :: self.ss].copy(),
            instance[offset :: self.ss, offset :: self.ss].copy(),
            ids,
        )

    def close(self):
        if self.native is not None:
            self.native.close()
            self.native = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def scene_background(scene):
    """'sky' for a scene with ground under the open sky, otherwise the neutral backdrop."""
    rooms = scene.get("world_program", {}).get("rooms", []) if isinstance(scene, dict) else []
    return "sky" if any(r.get("open_sky") for r in rooms) else "unknown"
