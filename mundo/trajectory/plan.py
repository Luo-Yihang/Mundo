"""Camera paths: a few user keyframes + the proxy scene -> a smooth camera path that keeps clear of the proxy.

plan_path() first builds the plain curve: a cubic spline through the key positions, monotone
(PCHIP) yaw/pitch, timed either by the keys' own `t` or by travel + turning with a quintic ease. If that curve keeps
the clearance it is returned as it is. Otherwise:
  1. a key inside an obstacle, below the ground or closer than the clearance moves to the nearest free point (its
     look-at target is kept) and is reported;
  2. the curve is displaced where it violates the clearance. The displacement is zero at the keys and, sampled
     about every 5 cm, minimises its bending subject to the clearance: sequential quadratic programming against
     the exact distances to the boxes and mesh triangles near the curve, one trust-region step at a time. The
     plain spline is itself the least-bending curve through the keys, so the result is the smoothest curve
     through the keys that keeps the clearance, and it equals the plain spline wherever nothing is in the way;
  3. a stretch that runs through an obstacle or a gap (or that 2. could not clear) first gets a route: Dijkstra
     over the 26-connected free voxels around its two keys (costlier near obstacles, so routes take the middle of
     doors), simplified by line of sight; that segment starts from the route and 2. smooths it.
The curve is checked every 5 cm against the exact geometry, so the voxel grid only proposes routes and its
resolution cannot hide a collision. Positions are one C2 curve (spline plus displacement spline: no kinks, no
stops), timed keys stay at their frames, the view directions are never rerouted, and cameras have no roll.

Free space
- An object stored as a plain box is solid: the camera may not be inside it or within `clearance` of it. Anything
  else (walls, floors and ceilings with real door and window openings, meshes, parts) is its mesh surface, so
  openings stay passable; a door or window that is itself an object blocks its opening like any other box.
- `obstacles` of a scene are boxes that are not drawn (bodies the reconstruction left out); they count like any box.
- Floors are obstacles like the rest, so the camera stays `clearance` above them. In addition nothing below the
  ground is free: a point must be at least FLOOR_MARGIN above the top of the lowest floor / terrain / road / water
  object in its column. Columns without ground have no such limit; rooms are not assumed to be closed.
- Routes stay inside the box around the scene and the keys; without any ceiling object that box gets headroom, so
  a route may also pass over furniture, walls and buildings when that is shorter.
- Distances are exact (oriented boxes, triangles). Geometry and route grids are cached per proxy content.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt, label, map_coordinates
from scipy.sparse import coo_matrix, csr_matrix, identity, kron
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .. import FPS, H, W
from ..program.mesh import rotation_matrix, scene_geometry

UP = np.array([0.0, 0.0, 1.0])
GROUND = {"floor", "terrain", "road_paved", "water", "ground", "road"}
FLOOR_MARGIN = 0.1  # metres a camera keeps above the lowest ground of its column, whatever the clearance
DEG_PER_M = 35.0  # untimed keys: this many degrees of turning take as long as 1 m of travel
MAX_PITCH = 75.0  # a roll-free camera is ill-defined near straight up/down
MARGIN = 0.02  # repairs aim this far beyond the clearance, which covers the curve between its samples
TOL = 0.01  # report['ok'] accepts min clearance >= clearance - TOL; the planner itself works to half of it
STEP = 0.05  # spacing of the collision check along the curve
TRUST = 0.1  # first step limit of the relaxation; obstacles within target + step limit bound each step
RISE = 0.3  # clearance the relaxed curve is asked to gain per metre travelled from a fixed sample
ROUNDS = 120  # relaxation steps before the result is taken as it is
SOFT, PROX = 0.3, 1.0  # routes cost up to 1 + PROX times more per metre within SOFT of the clearance limit
VOXELS = 6e5  # route grid budget; larger regions get coarser voxels
ANGULAR_DPS = (120.0, 50.0)  # max / mean angular speed above which the report warns
_CACHE: OrderedDict[str, "_Geometry"] = OrderedDict()
_OFFSETS = [o for o in np.ndindex(3, 3, 3) if o > (1, 1, 1)]  # half of the 26 neighbours (as index + 1)


# ---------------------------------------------------------------- cameras
def target_K(hfov: float) -> np.ndarray:
    """Pinhole intrinsics of the W x H model image with the given horizontal field of view in degrees."""
    f = W / 2 / np.tan(np.radians(hfov) / 2)
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1.0]])


def look_c2w(pos: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    """Roll-free OpenCV camera-to-world matrices (n, 4, 4) from positions and view directions."""
    fwd = fwd / np.linalg.norm(fwd, axis=-1, keepdims=True)
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    m = np.tile(np.eye(4), (len(pos), 1, 1))
    m[:, :3, 0], m[:, :3, 1], m[:, :3, 2], m[:, :3, 3] = right, np.cross(fwd, right), fwd, pos
    return m


def _yaw_pitch(f):
    return np.degrees(np.arctan2(f[1], f[0])), np.degrees(np.arcsin(np.clip(f[2] / np.linalg.norm(f), -1, 1)))


def _forward(yaw, pitch):
    yaw, pitch = np.radians(yaw), np.radians(pitch)
    return np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], -1)


def _ease(t):
    return t**3 * (10 - 15 * t + 6 * t * t)


# ---------------------------------------------------------------- geometry
def _subdivide(tris, owner, max_edge):
    """Bisect longest edges until none exceeds max_edge, so that triangles near a point can be found by centroid."""
    done_t, done_o = [tris[:0]], [owner[:0]]
    while len(tris):
        edge = np.linalg.norm(tris[:, [1, 2, 0]] - tris, axis=2)
        k, big = edge.argmax(1), edge.max(1) > max_edge
        done_t.append(tris[~big])
        done_o.append(owner[~big])
        t, k, owner = tris[big], k[big], np.tile(owner[big], 2)
        i = np.arange(len(t))
        a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
        tris = np.concatenate([np.stack([a, (a + b) / 2, c], 1), np.stack([(a + b) / 2, b, c], 1)])
    return np.concatenate(done_t), np.concatenate(done_o)


def _closest_on_triangles(p, a, b, c):
    """Closest point to p on each triangle abc, all (n, 3) (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac = b - a, c - a
    d1, d2 = ((p - a) * ab).sum(1), ((p - a) * ac).sum(1)
    d3, d4 = ((p - b) * ab).sum(1), ((p - b) * ac).sum(1)
    d5, d6 = ((p - c) * ab).sum(1), ((p - c) * ac).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        q = a + (ab * vb[:, None] + ac * vc[:, None]) / (va + vb + vc)[:, None]  # face, unless a region below holds
        for hit, base, along, w in (
            ((va <= 0) & (d4 >= d3) & (d5 >= d6), b, c - b, (d4 - d3) / (d4 - d3 + d5 - d6)),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a, ac, d2 / (d2 - d6)),
            ((d6 >= 0) & (d5 <= d6), c, ac, 0.0),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a, ab, d1 / (d1 - d3)),
            ((d3 >= 0) & (d4 <= d3), b, ab, 0.0),
            ((d1 <= 0) & (d2 <= 0), a, ab, 0.0),
        ):
            q = np.where(hit[:, None], base + along * np.nan_to_num(np.asarray(w, float))[..., None], q)
    return q


def _lattice(tris, spacing):
    """Points on the triangles no farther apart than `spacing` (barycentric lattices)."""
    if not len(tris):
        return np.zeros((0, 3))
    n = np.maximum(np.ceil(np.linalg.norm(tris[:, [1, 2, 0]] - tris, axis=2).max(1) / spacing).astype(int), 1)
    out = []
    for m in np.unique(n):
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        keep = i + j <= m
        w = np.stack([i[keep], j[keep], m - i[keep] - j[keep]], 1) / m
        out.append(np.einsum("kc,tcj->tkj", w, tris[n == m]).reshape(-1, 3))
    return np.concatenate(out)


class _Geometry:
    """Obstacles of one proxy with exact distance queries; the route grids built on it are cached here."""

    def __init__(self, proxy: dict):
        proxy = {
            **proxy,
            "objects": [*proxy["objects"], *proxy.get("obstacles", [])],
        }  # bodies the proxy does not draw still stand there
        objs = proxy["objects"]
        self.names = [f"{o.get('label') or o.get('category') or 'object'} ({o['id']})" for o in objs]
        index = {o["id"]: i for i, o in enumerate(objs)}
        tris, owner = [np.zeros((0, 3, 3))], [np.zeros(0, int)]
        for part in scene_geometry(proxy):
            v, f = np.asarray(part.vertices, float), np.asarray(part.faces)
            if len(f):
                tris.append(v[f])
                owner.append(np.full(len(f), index[part.object_id]))
        tris, owner = np.concatenate(tris), np.concatenate(owner)
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        area = np.linalg.norm(normal, axis=1)
        tris, owner, normal = tris[area > 1e-12], owner[area > 1e-12], normal[area > 1e-12] / area[area > 1e-12, None]
        pts = tris.reshape(-1, 3)
        self.lo, self.hi = (pts.min(0), pts.max(0)) if len(pts) else (np.full(3, np.inf), np.full(3, -np.inf))
        max_edge = (
            max(0.4, float(np.linalg.norm(self.hi - self.lo)) / 250) if len(pts) else 1.0
        )  # smaller: more pairs per query
        self.ceiling = any(o.get("category") == "ceiling" for o in objs)

        solid = np.array([o.get("representation", "box") == "box" and o.get("category") != "sky" for o in objs], bool)
        self.box_obj = np.flatnonzero(solid)
        self.bc = np.array([objs[i]["translation"] for i in self.box_obj], float).reshape(-1, 3)
        self.bR = np.array([rotation_matrix(objs[i]["rotation"]) for i in self.box_obj], float).reshape(-1, 3, 3)
        self.bh = np.array([objs[i]["scale"] for i in self.box_obj], float).reshape(-1, 3) / 2

        surface = ~solid[owner] if len(owner) else np.zeros(0, bool)
        self.tris, self.tri_obj = _subdivide(tris[surface], owner[surface], max_edge)
        ground = (
            np.array([o.get("category") in GROUND for o in objs], bool)[owner] & (np.abs(normal[:, 2]) > 0.3)
            if len(owner)
            else surface
        )
        self.gtris, self.g_obj = _subdivide(tris[ground], owner[ground], max_edge)
        self.tree = self.gtree = None
        if len(self.tris):
            centre = self.tris.mean(1)
            self.tree, self.rmax = cKDTree(centre), float(np.linalg.norm(self.tris - centre[:, None], axis=2).max())
        if len(self.gtris):
            centre = self.gtris[:, :, :2].mean(1)
            self.gtree, self.grmax = (
                cKDTree(centre),
                float(np.linalg.norm(self.gtris[:, :, :2] - centre[:, None], axis=2).max()),
            )
        self.grids: OrderedDict[tuple, _Grid] = OrderedDict()

    def _box_pairs(self, P, reach=None):
        """Signed distance (negative inside) and outward direction from the boxes to points P: for the nearest box
        of every point, or with `reach` for every box within reach. -> (point, distance, direction, box)."""
        out = [(np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0, int))]
        for s in range(0, len(P) if len(self.bc) else 0, 2048):
            loc = np.einsum("nbj,bjk->nbk", P[s : s + 2048, None] - self.bc, self.bR)
            q = np.abs(loc) - self.bh
            sdf = np.linalg.norm(np.maximum(q, 0), axis=2) + np.minimum(q.max(2), 0)
            i, k = (np.arange(len(sdf)), sdf.argmin(1)) if reach is None else np.nonzero(sdf < reach)
            q, loc, d = q[i, k], loc[i, k], sdf[i, k]
            g = np.where(d[:, None] > 0, np.maximum(q, 0), q == q.max(1, keepdims=True)) * np.where(loc < 0, -1.0, 1.0)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            out.append((i + s, d, np.einsum("njk,nk->nj", self.bR[k], g), k))
        return [np.concatenate(v) for v in zip(*out)]

    def _tri_pairs(self, P, cap):
        """Every mesh triangle within `cap` of points P, nearest first per point -> (point, distance, direction, triangle)."""
        none = np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0, int)
        if self.tree is None or not len(P):
            return none
        near = np.flatnonzero(
            self.tree.query(P)[0] <= cap + self.rmax
        )  # a triangle is at most rmax nearer than its centroid
        if not len(near):
            return none
        pair = cKDTree(P[near]).sparse_distance_matrix(self.tree, cap + self.rmax, output_type="ndarray")
        i, t = near[pair["i"]], pair["j"]
        q = _closest_on_triangles(P[i], *self.tris[t].transpose(1, 0, 2))
        d = np.linalg.norm(P[i] - q, axis=1)
        order = np.lexsort((d, i))
        order = order[d[order] < cap]
        i, t, q, d = i[order], t[order], q[order], d[order]
        return i, d, (P[i] - q) / np.maximum(d, 1e-9)[:, None], t

    def query(self, P, cap=1.0):
        """Clearance of points P: (distance, unit direction away from the nearest obstacle, object index).
        Distances to mesh surfaces are exact below `cap` and a lower bound >= cap beyond it."""
        P = np.atleast_2d(np.asarray(P, float))
        d, n, who = np.full(len(P), np.inf), np.zeros((len(P), 3)), np.full(len(P), -1)
        if self.tree is not None and len(P):
            d = np.maximum(self.tree.query(P)[0] - self.rmax, cap)
            i, ds, ns, t = self._tri_pairs(P, cap)
            first = np.flatnonzero(np.r_[True, i[1:] != i[:-1]]) if len(i) else i
            d[i[first]], n[i[first]], who[i[first]] = ds[first], ns[first], self.tri_obj[t[first]]
        i, db, nb, k = self._box_pairs(P)
        if len(i):
            box = db < d
            d, n, who = np.where(box, db, d), np.where(box[:, None], nb, n), np.where(box, self.box_obj[k], who)
        return d, n, who

    def limits(self, P, target, reach):
        """Half-spaces that keep points P clear by their `target` (one per point), as (point, unit normal away from
        the obstacle, distance to it, how far the point has to move along the normal): one per box within `reach`,
        and per point up to three surface points in clearly different directions (the two sides of a doorway, a
        wall and the floor)."""
        ib, db, nb, _ = self._box_pairs(P, reach)
        i, d, n, _ = self._tri_pairs(P, reach)
        keep, left = np.zeros(len(i), bool), np.ones(len(i), bool)
        for _ in range(3 if len(i) else 0):
            idx = np.flatnonzero(left)
            first = idx[np.r_[True, i[idx][1:] != i[idx][:-1]]] if len(idx) else idx  # nearest remaining of each point
            keep[first] = True
            ref = np.zeros((len(P), 3))
            ref[i[first]] = n[first]
            left &= (n * ref[i]).sum(1) < 0.5
        i, n, d = np.r_[ib, i[keep]], np.concatenate([nb, n[keep]]), np.r_[db, d[keep]]
        order = np.argsort(i, kind="stable")
        i, n, d = i[order], n[order], d[order]
        move, ease = target[i] - d, np.zeros(len(d))
        for k in range(1, 6):  # a gap too narrow for both sides: aim for its middle, or the two would push without end
            a = np.flatnonzero((i[k:] == i[:-k]) & ((n[k:] * n[:-k]).sum(1) < -0.8))
            excess = np.maximum(move[a] + move[a + k], 0) / 2
            np.maximum.at(ease, a, excess)
            np.maximum.at(ease, a + k, excess)
        return i, n, d, move - ease

    def distance(self, P, cap):
        """Clearance for the report: exact below `cap`; farther away the surfaces count through the triangles
        with the 8 nearest centroids, which is exact unless a much larger triangle is nearer."""
        d = self.query(P, cap)[0]
        far = np.flatnonzero(d >= cap) if self.tree is not None else []
        if len(far):
            t = self.tree.query(P[far], k=min(8, len(self.tris)))[1].reshape(len(far), -1)
            p = np.repeat(P[far], t.shape[1], 0)
            q = _closest_on_triangles(p, *self.tris[t.ravel()].transpose(1, 0, 2))
            near = np.linalg.norm(p - q, axis=1).reshape(t.shape).min(1)
            d[far] = np.minimum(self._box_pairs(P[far])[1], near) if len(self.bc) else near
        return d

    def ground(self, P):
        """Top of the lowest ground object under or over each point (-inf where the column has no ground)."""
        P = np.atleast_2d(np.asarray(P, float))
        out = np.full(len(P), -np.inf)
        if self.gtree is None or not len(P):
            return out
        pair = cKDTree(P[:, :2]).sparse_distance_matrix(self.gtree, self.grmax, output_type="ndarray")
        i, t = pair["i"], pair["j"]
        a, b, c = self.gtris[t].transpose(1, 0, 2)
        e1, e2, e = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], P[i, :2] - a[:, :2]
        den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = (e[:, 0] * e2[:, 1] - e[:, 1] * e2[:, 0]) / den, (e1[:, 0] * e[:, 1] - e1[:, 1] * e[:, 0]) / den
        hit = (np.abs(den) > 1e-12) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        i, obj, z = i[hit], self.g_obj[t[hit]], (a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2]))[hit]
        if len(i):
            order = np.lexsort((-z, obj, i))  # per point and object the highest hit first, i.e. the object's top
            i, obj, z = i[order], obj[order], z[order]
            top = np.r_[True, (i[1:] != i[:-1]) | (obj[1:] != obj[:-1])]
            out[:] = np.inf
            np.minimum.at(out, i[top], z[top])
            out[np.isinf(out)] = -np.inf
        return out

    def blocked(self, P, need):
        """(violates, distance, direction away from the obstacle, below ground) for points P that need `need` metres."""
        P = np.atleast_2d(np.asarray(P, float))
        d, n, _ = self.query(P, cap=need + 2 * MARGIN)
        below = P[:, 2] < self.ground(P) + FLOOR_MARGIN
        return (d < need) | below, d, n, below

    def push(self, p, target):
        """Walk p up the distance field until it is `target` clear; returns the best point found and its clearance."""
        p = np.array(p, float)
        best, best_d = p, -np.inf
        for it in range(24):
            g = self.ground(p)[0]
            if p[2] < g + FLOOR_MARGIN:
                p = np.array([p[0], p[1], g + max(target, FLOOR_MARGIN)])
            d, n, _ = self.query(p, cap=target + 0.5)
            if d[0] > best_d and p[2] >= self.ground(p)[0] + FLOOR_MARGIN:
                best, best_d = p, float(d[0])
            if d[0] >= target:
                break
            p = (
                p + (target - d[0] + 1e-3) * (1.0 if it < 6 else 0.5) * n[0]
            )  # damped later: settles in the middle of a narrow gap
        return best, best_d

    def grid(self, lo, hi, clearance, dom_lo, dom_hi) -> "_Grid":
        """Route grid over [lo, hi] clipped to the domain, as fine as the voxel budget allows."""
        lo, hi = np.maximum(lo, dom_lo), np.minimum(hi, dom_hi)
        h = max(float(np.clip(clearance / 3, 0.05, 0.1)), float(np.cbrt(np.prod(np.maximum(hi - lo, 0.1)) / VOXELS)))
        h = round(h, 3)
        i0, i1 = np.floor(lo / h).astype(int), np.ceil(hi / h).astype(int) + 1
        key = (*i0, *i1, h, round(clearance, 4))
        if key not in self.grids:
            self.grids[key] = _Grid(self, i0, i1, h, clearance + SOFT + 2 * h)
            while len(self.grids) > 12:
                self.grids.popitem(last=False)
        self.grids.move_to_end(key)
        return self.grids[key]


class _Grid:
    """Voxel distance field of a region (metres to the nearest obstacle, capped; -1 below ground) for route search."""

    def __init__(self, geom: _Geometry, i0, i1, h, cap):
        pad = int(np.ceil(cap / h))  # obstacles just outside the requested region still count inside it
        i0, i1 = i0 - pad, i1 + pad
        self.h, self.lo, self.shape = h, i0 * h, tuple(i1 - i0)
        hi = i1 * h
        axes = [self.lo[k] + h * (np.arange(self.shape[k]) + 0.5) for k in range(3)]
        dist = np.full(self.shape, cap, np.float32)
        if len(geom.tris):  # surfaces: every voxel a triangle passes through is occupied; distance between voxel
            box_lo, box_hi = (
                geom.tris.min(1),
                geom.tris.max(1),
            )  # centres + h/2, the mean offset of the surface inside its voxel
            pts = _lattice(geom.tris[np.all((box_hi >= self.lo) & (box_lo <= hi), 1)], h / 2)
            pts = pts[np.all((pts >= self.lo) & (pts < hi), 1)]
            if len(pts):
                occupied = np.zeros(self.shape, bool)
                occupied[tuple(np.minimum(np.floor((pts - self.lo) / h).astype(int), np.array(self.shape) - 1).T)] = (
                    True
                )
                dist = np.minimum(dist, distance_transform_edt(~occupied, sampling=h) + h / 2).astype(np.float32)
                dist[occupied] = 0
        ext = np.abs(geom.bR) @ geom.bh[:, :, None]  # world half extents of the boxes
        for c, R, half, e in zip(geom.bc, geom.bR, geom.bh, ext[:, :, 0] if len(ext) else ext):
            a = np.clip(np.floor((c - e - cap - self.lo) / h).astype(int), 0, self.shape)
            b = np.clip(np.ceil((c + e + cap - self.lo) / h).astype(int), 0, self.shape)
            if np.any(b <= a):
                continue
            sub = tuple(slice(a[k], b[k]) for k in range(3))
            loc = np.stack(np.meshgrid(*(axes[k][sub[k]] - c[k] for k in range(3)), indexing="ij"), -1) @ R
            q = np.abs(loc) - half
            dist[sub] = np.minimum(dist[sub], np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0))
        col = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), -1).reshape(-1, 2)
        ground = geom.ground(np.c_[col, np.zeros(len(col))]).reshape(self.shape[:2])
        dist[axes[2][None, None, :] < ground[:, :, None] + FLOOR_MARGIN] = -1
        self.dist, self._labels = dist, {}

    def at(self, P):
        return map_coordinates(self.dist, ((np.atleast_2d(P) - self.lo) / self.h - 0.5).T, order=1, mode="nearest")

    def centre(self, idx):
        return self.lo + self.h * (np.asarray(idx) + 0.5)

    def _snap(self, p, free, reach):
        """Index of the free voxel nearest to p within `reach` voxels."""
        k = np.clip(np.floor((p - self.lo) / self.h).astype(int), 0, np.array(self.shape) - 1)
        a, b = np.maximum(k - reach, 0), np.minimum(k + reach + 1, self.shape)
        cand = np.argwhere(free[a[0] : b[0], a[1] : b[1], a[2] : b[2]]) + a
        if not len(cand):
            return None
        return tuple(cand[np.linalg.norm(self.centre(cand) - p, axis=1).argmin()])

    def region(self, p, tau, reach):
        """Label of the connected free region (voxels at least `tau` clear) that p lies in, or None."""
        if tau not in self._labels:
            self._labels[tau] = label(self.dist >= tau, structure=np.ones((3, 3, 3)))[0]
        i = self._snap(p, self.dist >= tau, reach)
        return None if i is None else (self._labels[tau], self._labels[tau][i])

    def nearest_reachable(self, a, b, tau, clearance):
        """When a and b lie in different free regions (voxels at least `tau` clear): which of them to move ('a' or
        'b', the one in the smaller region) and the nearest voxel centre of the other one's region; None otherwise."""
        reach = max(1, int(clearance / self.h))
        ra, rb = self.region(a, tau, reach), self.region(b, tau, reach)
        if ra is None or rb is None or ra[1] == rb[1]:
            return None
        lab = ra[0]
        small_is_a = (lab == ra[1]).sum() <= (lab == rb[1]).sum()
        p, other = (a, rb[1]) if small_is_a else (b, ra[1])
        centre = self.centre(np.argwhere(lab == other))
        return ("a" if small_is_a else "b"), centre[np.linalg.norm(centre - p, axis=1).argmin()]

    def route(self, a, b, tau, clearance):
        """Cheapest 26-connected chain of voxel centres from a to b through voxels at least `tau` clear, or None."""
        reach = max(1, int(clearance / self.h))
        ra, rb = self.region(a, tau, reach), self.region(b, tau, reach)
        if ra is None or rb is None or ra[1] != rb[1]:
            return None
        lab, ia, ib = ra[0], self._snap(a, self.dist >= tau, reach), self._snap(b, self.dist >= tau, reach)
        comp = lab == lab[ia]
        idx = np.full(self.shape, -1, np.int32)
        idx[comp] = np.arange(comp.sum())
        cost = 1 + PROX * np.clip((clearance + SOFT - self.dist[comp]) / SOFT, 0, None) ** 2
        rows, cols, weight = [], [], []
        for off in np.array(_OFFSETS) - 1:
            src = tuple(slice(max(-o, 0), n - max(o, 0)) for o, n in zip(off, self.shape))
            dst = tuple(slice(max(o, 0), n - max(-o, 0)) for o, n in zip(off, self.shape))
            both = comp[src] & comp[dst]
            i, j = idx[src][both], idx[dst][both]
            rows.append(i)
            cols.append(j)
            weight.append(np.linalg.norm(off) * self.h * (cost[i] + cost[j]) / 2)
        n = int(comp.sum())
        graph = coo_matrix((np.concatenate(weight), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        pred = dijkstra(graph, directed=False, indices=int(idx[ia]), return_predecessors=True)[1]
        chain, k = [], int(idx[ib])
        while k >= 0:
            chain.append(k)
            k = int(pred[k])
        return self.centre(np.argwhere(comp)[chain[::-1]])

    def shortcut(self, pts, tau):
        """Fewest waypoints whose straight legs stay as clear as the chain was (up to `tau`)."""
        d = self.at(pts)
        d[[0, -1]] = np.inf  # the end points are known to be free; the grid may put them a voxel too close
        keep, i, last = [0], 0, len(pts) - 1
        while i < last:
            js = np.arange(last, i, -1)
            m = max(2, int(np.ceil(np.linalg.norm(pts[js] - pts[i], axis=1).max() / (self.h / 2))))
            xyz = pts[i] + np.linspace(0, 1, m)[None, :, None] * (pts[js] - pts[i])[:, None]
            seg = self.at(xyz.reshape(-1, 3)).reshape(len(js), m)
            end = (np.linalg.norm(xyz - pts[0], axis=2) < 2 * self.h) | (
                np.linalg.norm(xyz - pts[last], axis=2) < 2 * self.h
            )
            need = np.minimum(tau, np.minimum.accumulate(d[i:])[js - i]) - 1e-4
            ok = np.flatnonzero((np.where(end, np.inf, seg).min(1) >= need) | (js == i + 1))
            i = int(js[ok[0]])
            keep.append(i)
        return pts[keep]


def geometry(proxy: dict) -> _Geometry:
    key = hashlib.sha1(
        json.dumps([proxy["objects"], proxy.get("obstacles", [])], sort_keys=True, default=str).encode()
    ).hexdigest()
    if key not in _CACHE:
        _CACHE[key] = _Geometry(proxy)
        while len(_CACHE) > 8:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(key)
    return _CACHE[key]


# ---------------------------------------------------------------- keys
def _parse(keyframes, n, fps):
    """-> positions (k, 3), yaw/pitch degrees (k, 2), look-at targets (or None), key times in frames (or None), notes."""
    if not isinstance(keyframes, (list, tuple)) or len(keyframes) < 2:
        raise ValueError("plan_path needs at least 2 key cameras")
    pos, yp, look, notes = [], [], [], []
    for i, k in enumerate(keyframes):
        if not isinstance(k, dict):
            raise ValueError(f"key camera {i} is not a dict")
        target = None
        if "c2w" in k:
            m = np.asarray(k["c2w"], float)
            if m.shape != (4, 4):
                raise ValueError(f"key camera {i}: c2w must be 4x4")
            p, f = m[:3, 3], m[:3, 2]
            if abs(m[:3, 0] @ UP) > 0.02 * np.linalg.norm(m[:3, 0]):
                notes.append(f"key camera {i}: camera roll is ignored")
        else:
            kinds = [x for x in ("look_at", "forward", "yaw_pitch") if x in k]
            if "position" not in k or len(kinds) != 1:
                raise ValueError(
                    f"key camera {i} needs position and exactly one of look_at, forward, yaw_pitch (or a c2w)"
                )
            p, v = np.asarray(k["position"], float), np.asarray(k[kinds[0]], float)
            if p.shape != (3,) or v.shape != ((2,) if kinds[0] == "yaw_pitch" else (3,)):
                raise ValueError(
                    f"key camera {i}: position needs 3 numbers and {kinds[0]} {2 if kinds[0] == 'yaw_pitch' else 3}"
                )
            target = v if kinds[0] == "look_at" else None
            f = v - p if kinds[0] == "look_at" else _forward(*v) if kinds[0] == "yaw_pitch" else v
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(f)) and np.linalg.norm(f) > 1e-9):
            raise ValueError(f"key camera {i}: position and view direction must be finite and the direction non-zero")
        yaw, pitch = _yaw_pitch(f) if "yaw_pitch" not in k or "c2w" in k else k["yaw_pitch"]
        if abs(pitch) > MAX_PITCH:
            notes.append(f"key camera {i}: pitch {pitch:.0f} deg limited to {MAX_PITCH:.0f} deg")
        pos.append(p)
        yp.append([yaw, np.clip(pitch, -MAX_PITCH, MAX_PITCH)])
        look.append(target)
    times = [k.get("t") for k in keyframes]
    if all(t is None for t in times):
        return np.array(pos), np.array(yp, float), look, None, notes
    if any(t is None for t in times):
        raise ValueError("give t on every key camera or on none")
    tk = np.asarray(times, float) * fps
    if not (np.all(np.isfinite(tk)) and tk[0] == 0 and np.all(np.diff(tk) >= 1) and tk[-1] <= n - 1 + 1e-6):
        raise ValueError(
            f"key times must start at 0, increase by at least one frame and end within {(n - 1) / fps:.3f} s"
        )
    if tk[-1] < n - 2:
        notes.append(f"last key time {times[-1]:.2f} s stretched to the end of the clip ({(n - 1) / fps:.2f} s)")
    tk[-1] = n - 1
    return np.array(pos), np.array(yp, float), look, tk, notes


def _free_key(geom: _Geometry, p, clearance, dom_lo, dom_hi, anchor=None):
    """Nearest point to p that keeps the clearance -> (point, its clearance). Candidates are p walked up the
    distance field and the nearest free voxels pulled back towards p; with an `anchor` (a neighbouring free key)
    only points in the anchor's free region count, so a key buried in a cupboard against a wall is not moved into
    the room behind the wall. The smallest move wins."""
    target = clearance + MARGIN
    pushed, pushed_d = geom.push(p, target)
    for anchor in (anchor, None) if anchor is not None else (None,):
        cands = [pushed] if pushed_d >= target - 1e-6 and np.all((pushed >= dom_lo) & (pushed <= dom_hi)) else []
        for reach in (1.5, 4.0, 12.0):
            lo, hi = (p, p) if anchor is None else (np.minimum(p, anchor), np.maximum(p, anchor))
            grid = geom.grid(lo - reach, hi + reach, clearance, dom_lo, dom_hi)
            allowed = np.ones(grid.shape, bool)
            if anchor is not None:
                found = grid.region(anchor, clearance, max(1, int(clearance / grid.h)))
                if found is None:
                    continue
                allowed = found[0] == found[1]
                k = grid._snap(pushed, allowed, 1)
                if cands and (k is None or not allowed[k]):
                    cands = []
            centre = grid.centre(np.argwhere((grid.dist >= target + grid.h / 2) & allowed))
            for q in centre[np.argsort(np.linalg.norm(centre - p, axis=1))[:8]]:
                if geom.blocked(q, target)[0][0]:
                    continue
                t0, t1 = 0.0, 1.0  # p + t1 * (q - p) is free: bisect towards p
                for _ in range(12):
                    mid = (t0 + t1) / 2
                    t0, t1 = (mid, t1) if geom.blocked(p + mid * (q - p), target)[0][0] else (t0, mid)
                cands.append(p + t1 * (q - p))
                break
            if cands and (not len(centre) or np.linalg.norm(centre - p, axis=1).min() < reach):
                break
        if cands:
            best = min(cands, key=lambda c: np.linalg.norm(c - p))
            return best, float(geom.query(best)[0][0])
    return pushed, pushed_d


def _move_keys(geom: _Geometry, keys, yp, look, clearance, dom_lo, dom_hi, warnings):
    """Move keys that are inside an obstacle, below the ground or too close into free space (in place)."""
    moved = []
    bad, d, _, below = geom.blocked(keys, clearance - TOL / 2)
    who = geom.query(keys)[2]
    good = np.flatnonzero(~bad)
    for i in np.flatnonzero(bad):
        anchor = keys[good[np.abs(good - i).argmin()]] if len(good) else None  # the nearest free key along the path
        q, dq = _free_key(geom, keys[i], clearance, dom_lo, dom_hi, anchor)
        name = geom.names[who[i]] if who[i] >= 0 else "the scene"
        reason = "below the ground" if below[i] else f"inside {name}" if d[i] < 0 else f"{d[i]:.2f} m from {name}"
        if dq < clearance - TOL:
            warnings.append(f"key camera {i} is {reason} and no free point was found near it")
        if np.linalg.norm(q - keys[i]) > 1e-9:
            moved.append(
                {"index": int(i), "from": keys[i].round(4).tolist(), "to": q.round(4).tolist(), "reason": reason}
            )
            keys[i] = q
            if look[i] is not None and np.linalg.norm(look[i] - q) > 1e-6:  # keep looking at the same target
                yp[i] = np.clip(_yaw_pitch(look[i] - q), [-np.inf, -MAX_PITCH], [np.inf, MAX_PITCH])
    return moved


# ---------------------------------------------------------------- curve
class _Curve:
    """The plain spline through the keys plus a displacement that keeps it clear of the proxy.

    The displacement is zero at the keys and is found as samples (about STEP apart, per key-to-key segment) that
    minimise its bending subject to the clearance. The plain cubic spline is itself the curve of least bending
    through the keys, so the sum is the smoothest curve through the keys that keeps the clearance, and it is exactly
    the plain spline wherever nothing is in the way.
    """

    def __init__(self, keys, yp, tk, n, ease):
        self.keys, self.n, self.ease, self.timed = keys, n, ease, tk is not None
        if tk is None:  # the parameter counts travel + turning, as the frames will be timed
            turn = np.linalg.norm(np.diff(yp, axis=0), axis=1) / DEG_PER_M
            tk = np.r_[0, np.cumsum(np.maximum(np.hypot(np.linalg.norm(np.diff(keys, axis=0), axis=1), turn), 1e-6))]
        self.xk, self.bc = tk, "clamped" if self.timed and ease else "natural"
        self.plain, self.ang, self.shift = CubicSpline(tk, keys, bc_type=self.bc), PchipInterpolator(tk, yp), None
        x = np.linspace(tk[:-1], tk[1:], 65)  # (65, segments)
        length = np.linalg.norm(np.diff(self.plain(x), axis=0), axis=2).sum(0)
        self.step = max(STEP, length.sum() / 6000)  # sample spacing of the displacement
        self.gx = [self._params(s, m) for s, m in enumerate(np.ceil(length / self.step))]
        self.gd = [np.zeros((len(x), 3)) for x in self.gx]

    def _params(self, s, m):
        return self.xk[s] + (self.xk[s + 1] - self.xk[s]) * np.arange(max(int(m), 8)) / max(int(m), 8)

    def pos(self, x):
        return self.plain(x) if self.shift is None else self.plain(x) + self.shift(x)

    def follow(self, s, way):
        """Start segment s on the polyline `way` (a route) instead of the plain spline."""
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
        self.gx[s] = self._params(s, np.ceil(arc[-1] / self.step))
        frac = (self.gx[s] - self.xk[s]) / (self.xk[s + 1] - self.xk[s])
        self.gd[s] = np.stack([np.interp(frac * arc[-1], arc, way[:, k]) for k in range(3)], 1) - self.plain(self.gx[s])

    def relax(self, geom: _Geometry, target, segments, reduced):
        """Minimum-bending displacement of the given segments that keeps `target` clear (the others stay fixed);
        `reduced` maps segments that are only passable with less clearance to the clearance they can have."""
        reach, rounds = TRUST, ROUNDS
        while rounds > 0:
            for s in segments:  # the clearance only binds at the samples: a segment that got stretched gets more
                x, d = np.r_[self.gx[s], self.xk[s + 1]], np.r_[self.gd[s], np.zeros((1, 3))]
                gap = np.linalg.norm(np.diff(self.plain(x) + d, axis=0), axis=1)
                if gap.max() > 1.5 * self.step and len(gap) < 2000:
                    self.gx[s] = self._params(s, min(np.ceil(len(gap) * gap.max() / self.step), 2 * len(gap), 2000))
                    self.gd[s] = CubicSpline(x, d)(self.gx[s])
            x, delta = np.r_[np.concatenate(self.gx), self.xk[-1]], np.concatenate(self.gd + [np.zeros((1, 3))])
            start = np.r_[0, np.cumsum([len(g) for g in self.gx])]
            pinned = np.ones(len(x), bool)
            for s in segments:
                pinned[start[s] + 1 : start[s + 1]] = False
            if self.bc == "clamped":  # the eased ends keep starting from rest: no displacement at the first samples
                pinned[[0, 1, -2, -1]], delta[[0, 1, -2, -1]] = True, 0.0
            want = np.full(len(x), target)
            for s, t in reduced.items():
                want[start[s] + 1 : start[s + 1]] = t
            delta, reach, rounds = _relax(geom, self.plain(x), x, delta, pinned, want, 1.5 * self.step, reach, rounds)
            self.gd = [delta[a:b] for a, b in zip(start[:-1], start[1:])]
        self.shift = CubicSpline(x, delta, bc_type=self.bc)

    def samples(self, step=STEP):
        """Parameters and points along the curve about `step` metres apart."""
        x = np.linspace(self.xk[0], self.xk[-1], 4097)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.pos(x), axis=0), axis=1))]
        x = np.interp(np.linspace(0, arc[-1], int(np.clip(arc[-1] / step, 64, 8000)) + 1), arc, x)
        return x, self.pos(x)

    def frames(self):
        """Positions and view directions of the n frames, and the frame at which each key is reached."""
        if self.timed:
            x = np.arange(self.n, dtype=float)
            key_frames = [int(round(t)) for t in self.xk]
        else:  # retime by travel + turning, so turning in place still receives time
            dense = np.linspace(0, self.xk[-1], 8193)
            P, A = self.pos(dense), self.ang(dense)
            arc = np.r_[
                0,
                np.cumsum(
                    np.hypot(
                        np.linalg.norm(np.diff(P, axis=0), axis=1),
                        np.linalg.norm(np.diff(A, axis=0), axis=1) / DEG_PER_M,
                    )
                ),
            ]
            t = np.linspace(0, 1, self.n)
            x = np.interp((_ease(t) if self.ease else t) * arc[-1], arc, dense)
            key_frames = [int(np.argmin(np.abs(x - k))) for k in self.xk]
        return self.pos(x), _forward(*self.ang(x).T), key_frames


def _relax(geom: _Geometry, base, x, delta, pinned, target, gap, reach, rounds):
    """Displacement `delta` of the points `base` (parameters x) with least bending such that base + delta keeps the
    per-sample clearance `target`; pinned samples keep their displacement. -> (delta, trust radius, rounds left); rounds are left
    when neighbouring samples have drifted more than `gap` apart and the curve has to be resampled first.

    Sequential quadratic programming: each step minimises the bending against the half-spaces of the obstacles
    near the current curve, and is limited to a trust radius within which those half-spaces are all that matters.
    A step must reduce the violation of the true clearance, or keep it and not add bending; otherwise it is halved."""
    live, fixed = np.flatnonzero(~pinned), np.flatnonzero(pinned)
    if not len(live):
        return delta, reach, 0
    h = np.diff(x)
    a, c, w = 2 / (h[:-1] * (h[:-1] + h[1:])), 2 / (h[1:] * (h[:-1] + h[1:])), np.sqrt((h[:-1] + h[1:]) / 2)
    row = np.arange(len(x) - 2)
    D = csr_matrix(
        (np.r_[w * a, -w * (a + c), w * c], (np.r_[row, row, row], np.r_[row, row + 1, row + 2])),
        shape=(len(x) - 2, len(x)),
    )
    free = (3 * live[:, None] + np.arange(3)).ravel()
    K = kron(D.T @ D, identity(3), format="csr")[free]
    A = K[:, free].tocsc()
    pull = K @ delta.ravel() - A @ delta[live].ravel()  # what the pinned samples contribute to the bending gradient
    weight = 100 * A.diagonal().max()
    tmax = float(target.max())
    floor = geom.query(base[fixed] + delta[fixed], tmax)[0]  # clearance the fixed samples have
    before, after = np.searchsorted(fixed, live) - 1, np.minimum(np.searchsorted(fixed, live), len(fixed) - 1)

    def probe(d, reach):
        """Half-spaces C u >= b around the curve displaced by d; how much it violates the clearance; its bending."""
        q = base[live] + d[live]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base + d, axis=0), axis=1))]
        # next to a fixed sample the curve cannot have much more clearance than that sample: asking for it there
        # would turn the curve about the fixed point and swing the whole stretch out
        aim = np.minimum(
            target[live],
            np.minimum(
                floor[before] + RISE * (arc[live] - arc[fixed[before]]),
                floor[after] + RISE * (arc[fixed[after]] - arc[live]),
            ),
        )
        j, n, dist, move = geom.limits(q, aim, tmax + reach)
        C = csr_matrix(
            (n.ravel(), (np.repeat(np.arange(len(j)), 3), (3 * j[:, None] + np.arange(3)).ravel())),
            shape=(len(j), len(free)),
        )
        short = np.maximum(aim[j] - dist, 0).sum() + np.maximum(geom.ground(q) + FLOOR_MARGIN - q[:, 2], 0).sum()
        return C, (n * d[live][j]).sum(1) + move, float(short), float(((D @ d) ** 2).sum())

    def solve(u, C, b):
        """Least bending with one-sided penalties on the half-spaces: semismooth Newton with backtracking."""

        def cost(v):
            return v @ (A @ v) / 2 + pull @ v + weight / 2 * (np.maximum(b - C @ v, 0) ** 2).sum()

        for _ in range(15):
            active = C @ u < b
            Ca = C[active]
            new = spsolve(A + weight * (Ca.T @ Ca), weight * (Ca.T @ b[active]) - pull)
            if np.array_equal(C @ new < b, active):
                return new
            t, c0 = 1.0, cost(u)
            while t > 1e-3 and cost(u + t * (new - u)) > c0:
                t /= 2
            if t * np.abs(new - u).max() < 1e-4:  # stalled on a set of half-spaces that cannot all hold
                return u
            u = u + t * (new - u)
        return u

    C, b, short, bending = probe(delta, reach)
    for left in range(rounds - 1, -1, -1):
        cur = delta[live].ravel()
        new = solve(cur, C, b)
        if (b - C @ new).max(initial=0) > reach / 2:  # no curve satisfies these half-spaces: it runs through something
            break
        step = (new - cur).reshape(-1, 3)
        peak = np.zeros(len(fixed))
        np.maximum.at(peak, before, np.linalg.norm(step, axis=1))  # largest move between two fixed samples
        if peak.max() < 2e-3:
            break
        for halving in range(4):  # no sample moves more than `reach`, so the half-spaces it was given stay valid
            trial, trial_reach = delta.copy(), min(1.5 * reach, 0.3) if not halving else reach / 2**halving
            trial[live] += step * np.minimum(1, trial_reach / np.maximum(peak, 1e-12))[before, None]
            found = probe(trial, trial_reach)
            if found[2] < 0.98 * short or found[2] <= short + 1e-9 and found[3] <= bending * (1 + 1e-6):
                break
        else:
            break
        delta, reach, (C, b, short, bending) = trial, max(trial_reach, 0.02), found
        if np.linalg.norm(np.diff(base + delta, axis=0), axis=1).max() > gap:
            return delta, reach, left
    return delta, reach, 0


def _route(geom: _Geometry, a, b, clearance, dom_lo, dom_hi):
    """Waypoints from a to b through free space, searching wider regions first and lower clearances last.
    -> (polyline or None, clearance the route was found at)."""
    for reach in (1.5, 5.0, 15.0, 45.0):
        lo, hi = np.minimum(a, b) - reach, np.maximum(a, b) + reach
        grid = geom.grid(lo, hi, clearance, dom_lo, dom_hi)
        # with slack over the clearance first: the grid's distances are voxel estimates, and the relaxed curve must
        # still reach the exact clearance between the voxel centres the route passes
        tau = clearance + MARGIN + grid.h / 2
        chain = grid.route(a, b, tau, clearance)
        if chain is None:
            tau, chain = clearance, grid.route(a, b, clearance, clearance)
        if chain is not None or (np.all(lo <= dom_lo) and np.all(hi >= dom_hi)):
            break
    for tau in () if chain is not None else (0.75 * clearance, 0.5 * clearance, 0.25 * clearance):
        chain = grid.route(a, b, tau, clearance)
        if chain is not None:
            break
    if chain is None:
        return None, tau, grid
    return grid.shortcut(np.array([a, *chain, b]), min(tau, clearance)), min(tau, clearance), grid


def _repair(geom: _Geometry, curve: _Curve, clearance, dom_lo, dom_hi, warnings):
    """Displace the curve until its samples keep the clearance -> (final samples, segments that needed it, relocation).
    Stretches that pass beside an obstacle are relaxed away from it; a stretch that passes through an obstacle or a
    gap (or that relaxing twice could not clear) first gets a route between its two keys to start from. When two
    consecutive keys are not connected through free space at all, the one in the smaller free region is handed back
    as (index, point) for relocation to the nearest point of the other's region, and the caller plans again."""
    need = clearance - TOL / 2
    keys, nseg = curve.keys, len(curve.keys) - 1
    routed, failed, touched, reduced, achievable = set(), set(), set(), {}, {}
    for attempt in range(6):
        x, P = curve.samples(STEP if attempt < 3 else STEP / 2)  # the last passes look between the coarse samples too
        bad, d, n, below = geom.blocked(P, need)
        seg = np.clip(np.searchsorted(curve.xk, x, side="right") - 1, 0, nseg - 1)
        bad &= ~np.isin(seg, list(failed))
        touched |= set(seg[bad].tolist())
        if not bad.any() or attempt == 5:
            break
        cut = np.flatnonzero(np.r_[True, (bad[1:] != bad[:-1]) | (seg[1:] != seg[:-1]), True])
        for a, b in zip(cut[:-1], cut[1:]):  # violating stretches, split at the keys
            s = int(seg[a])
            through = below[a:b].any() or d[a:b].min() < 0 or ((n[a : b - 1] * n[a + 1 : b]).sum(1) < -0.2).any()
            if not bad[a] or s in routed | failed or not (through and attempt == 0 or attempt == 2):
                continue
            way, tau, grid = _route(geom, keys[s], keys[s + 1], clearance, dom_lo, dom_hi)
            if way is None:
                # the new key gets a little slack over the clearance, so the route from it and the curve's samples between
                # the grid's voxel centres still clear it after relaxation
                found = grid.nearest_reachable(
                    keys[s], keys[s + 1], clearance + MARGIN + grid.h / 2, clearance
                ) or grid.nearest_reachable(keys[s], keys[s + 1], clearance, clearance)
                if found is not None:
                    return P, sorted(touched), (s if found[0] == "a" else s + 1, found[1]), clearance
                failed.add(s)
                warnings.append(
                    f"no free route between key cameras {s} and {s + 1}: the direct path is kept and collides"
                )
                continue
            if tau < clearance:
                warnings.append(
                    f"key cameras {s} and {s + 1} are only connected through a gap narrower than the clearance allows"
                )
                reduced[s] = tau + MARGIN
                achievable[s] = tau - grid.h / 2  # what the route's voxel estimate of the gap guarantees exactly
            routed.add(s)
            curve.follow(s, way)
        near = {
            t for s in touched for t in range(s - 2, s + 3) if 0 <= t < nseg
        }  # a displacement fades within two segments
        curve.relax(geom, clearance + MARGIN, sorted(near - failed), reduced)
    for s in sorted(set(seg[bad].tolist())):
        warnings.append(f"the path between key cameras {s} and {s + 1} could not be cleared completely")
        reached = float(d[bad & (seg == s)].min())
        if (
            reached > 0
        ):  # free of the geometry but closer than asked, and the relaxation found nothing better: that is the clearance this stretch allows
            achievable[s] = min(achievable.get(s, clearance), reached)
    return P, sorted(touched), None, (max(0.05, min(achievable.values())) if achievable else clearance)


# ---------------------------------------------------------------- planner
def plan_path(
    proxy: dict,
    keyframes: list[dict],
    n_frames: int,
    *,
    hfov: float = 70.0,
    clearance: float = 0.3,
    fps: int = FPS,
    ease: bool = True,
) -> dict:
    """Smooth camera path of n_frames through the keyframes that keeps `clearance` metres from the proxy.

    keyframes: >= 2 dicts with `position` and one of `look_at` | `forward` | `yaw_pitch` (degrees), or a `c2w`;
    `t` (seconds, from 0) on every key fixes when each key is reached, otherwise the path is timed by travel and
    turning. Returns {'c2w': (n, 4, 4), 'K': (3, 3), 'report': {...}}; report['ok'] says whether the path is free of
    collisions. Geometric failures never raise: the best path found is returned with ok=False and warnings.
    """
    start = time.perf_counter()
    if not isinstance(proxy, dict) or not isinstance(proxy.get("objects"), list):
        raise ValueError('proxy must be a scene program with an "objects" list')
    if int(n_frames) != n_frames or n_frames < 2 or not 0 < hfov < 180 or not clearance >= 0 or not fps > 0:
        raise ValueError("need n_frames >= 2, 0 < hfov < 180, clearance >= 0 and fps > 0")
    n, clearance = int(n_frames), float(clearance)
    keys, yp, look, tk, warnings = _parse(keyframes, n, fps)
    geom = geometry(proxy)
    pad = (
        clearance + 1.0
    )  # the routes' domain: the scene box, grown only where keys lie outside it or no ceiling closes it
    dom_lo = np.where(keys.min(0) < geom.lo, keys.min(0) - pad, geom.lo)
    top = geom.hi + (0 if geom.ceiling else pad) * UP
    dom_hi = np.where(keys.max(0) > top, keys.max(0) + pad, top)

    moved = _move_keys(geom, keys, yp, look, clearance, dom_lo, dom_hi, warnings)
    for _ in range(len(keys)):
        yp[:, 0] = np.degrees(np.unwrap(np.radians(yp[:, 0])))
        curve = _Curve(keys, yp, tk, n, ease)
        plain = curve.frames()[0]
        P, touched, relocation, achievable = _repair(geom, curve, clearance, dom_lo, dom_hi, warnings)
        if relocation is None:
            break
        # two consecutive keys sit in free regions that no door or gap joins at this clearance (a closed room of the
        # proxy, a key behind a wall): the key in the smaller region moves to the nearest point of the other region
        i, q = relocation
        pushed, pushed_d = geom.push(
            np.asarray(q, float), clearance + MARGIN
        )  # off the voxel centre to the exact clearance
        if pushed_d >= clearance and np.all((pushed >= dom_lo) & (pushed <= dom_hi)):
            q = pushed
        reason = "not connected to the neighbouring key camera through free space at this clearance: moved to the nearest point that is"
        warnings.append(f"key camera {i} moved {np.linalg.norm(q - keys[i]):.2f} m: {reason}")
        moved.append(
            {
                "index": int(i),
                "from": keys[i].round(4).tolist(),
                "to": np.asarray(q).round(4).tolist(),
                "reason": reason,
            }
        )
        keys[i] = q
        if look[i] is not None and np.linalg.norm(look[i] - q) > 1e-6:
            yp[i] = np.clip(_yaw_pitch(look[i] - q), [-np.inf, -MAX_PITCH], [np.inf, MAX_PITCH])

    pos, fwd, key_frames = curve.frames()
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) * fps
    turn = np.degrees(np.arccos(np.clip((fwd[1:] * fwd[:-1]).sum(1), -1, 1))) * fps
    cap = clearance + 0.5
    P = curve.samples(STEP / 2)[1]
    d_curve = geom.query(P, cap)[0]  # between the frames too, finely, so a fast pass through a thin wall cannot hide
    d_min = min(float(geom.distance(pos, cap).min()), float(np.where(d_curve < cap, d_curve, np.inf).min()))
    inside = (geom.query(pos, cap)[0] < 0) | (pos[:, 2] < geom.ground(pos) + FLOOR_MARGIN)
    under = bool((P[:, 2] < geom.ground(P) + FLOOR_MARGIN).any())
    if turn.max() > ANGULAR_DPS[0] or turn.mean() > ANGULAR_DPS[1]:
        warnings.append(f"fast turning: max {turn.max():.0f} deg/s, mean {turn.mean():.0f} deg/s")
    v_plain = np.linalg.norm(np.diff(plain, axis=0), axis=1).max() * fps
    if speed.max() > 2 * v_plain + 0.5:
        warnings.append(
            f"the detours make the path faster than planned: peak {speed.max():.1f} m/s, plain path {v_plain:.1f} m/s"
        )
    rerouted = [[s, s + 1] for s in touched]
    for s, _ in rerouted if tk is not None else []:
        a, b = key_frames[s], key_frames[s + 1]
        was, now = (np.linalg.norm(np.diff(q[a : b + 1], axis=0), axis=1).sum() for q in (plain, pos))
        if now > 1.5 * was + 0.5:
            warnings.append(
                f"the detour between key cameras {s} and {s + 1} is {now:.1f} m in the time planned for {was:.1f} m "
                f"(peak {speed[a:b].max():.1f} m/s)"
            )
    report = {
        "length_m": round(float(speed.sum() / fps), 3),
        "mean_speed_mps": round(float(speed.mean()), 3),
        "max_speed_mps": round(float(speed.max()), 3),
        "mean_angular_dps": round(float(turn.mean()), 2),
        "max_angular_dps": round(float(turn.max()), 2),
        "min_clearance_m": round(max(d_min, 0.0), 3),
        "inside_frames": int(inside.sum()),
        "rerouted_segments": rerouted,
        "moved_keyframes": moved,
        "key_frames": key_frames,
        "warnings": warnings,
        # ok: no collision and at least the clearance the geometry allows (a gap narrower than `clearance` is
        # passed at the widest clearance it permits, reported in clearance_achievable_m); clearance_met says
        # whether the requested clearance itself was kept everywhere
        "ok": bool(not inside.any() and not under and d_min >= min(clearance, achievable) - TOL),
        "clearance_met": bool(not inside.any() and not under and d_min >= clearance - TOL),
        "clearance_m": clearance,
        "clearance_achievable_m": round(float(min(clearance, achievable)), 3),
        "max_deviation_m": round(float(np.linalg.norm(pos - plain, axis=1).max()), 3),
        "seconds": round(time.perf_counter() - start, 3),
    }
    return {"c2w": look_c2w(pos, fwd), "K": target_K(hfov), "report": report}
