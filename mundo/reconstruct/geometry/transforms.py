"""Geometry shared by the stages: boxes, projection between pixels and the world, and the plane of a marked surface.

Cameras follow OpenCV (x right, y down, z forward) with integer pixel coordinates at pixel centres. A box is a
translation, a wxyz quaternion and its full side lengths; its local z is its upright axis.
"""

from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation


# the corners of a box in units of its half sides, and the pairs of corners joined by an edge
SIGNS = np.asarray(list(product((-1.0, 1.0), repeat=3)))
EDGES = np.asarray([(i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(SIGNS[i] != SIGNS[j]) == 1])


def unit(vector):
    value = np.asarray(vector, dtype=float)
    return value / np.linalg.norm(value)


def box_rotation(box):
    """Rotation matrix of a box; its columns are the box axes in the world."""
    q = np.asarray(box["rotation"], dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-10:
        raise ValueError("Box rotation must be a nonzero wxyz quaternion")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def box_corners(box):
    """The eight corners of a box in the world, in the order of SIGNS."""
    return (SIGNS * np.asarray(box["scale"]) / 2) @ box_rotation(box).T + box["translation"]


def project_points(points, K, c2w):
    """World points -> (pixels, depth along the camera's z axis); pixels are NaN for points behind the camera."""
    camera = (np.asarray(points, float) - np.asarray(c2w)[:3, 3]) @ np.asarray(c2w)[:3, :3]
    homogeneous = camera @ np.asarray(K).T
    depth = camera[:, 2]
    pixels = np.full((len(camera), 2), np.nan)
    valid = depth > 1e-6
    pixels[valid] = homogeneous[valid, :2] / homogeneous[valid, 2:]
    return pixels, depth


def backproject(depth, K, c2w, mask=None, *, valid=None, max_points=10000):
    """World points of the pixels of a depth map (those in `mask` and `valid`), at most `max_points` of them drawn
    at random."""
    depth = np.asarray(depth)
    good = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        good &= np.asarray(mask, bool)
    if valid is not None:
        good &= np.asarray(valid, bool)
    y, x = np.nonzero(good)
    if len(y) > max_points:
        selected = np.random.default_rng(0).choice(len(y), max_points, replace=False)
        y, x = y[selected], x[selected]
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(np.asarray(K)).T
    xyz = rays * depth[y, x, None]
    c2w = np.asarray(c2w)
    return xyz @ c2w[:3, :3].T + c2w[:3, 3]


def footprint_yaw(xy, axes=(), snap=15.0):
    """Heading in radians of the smallest rectangle around 2D points. Each seed's own heading is noisy, the outline
    of all of them is not. A heading within `snap` degrees of one of `axes` (room edge directions, radians) takes
    that direction. None when the points span no area."""
    xy = np.asarray(xy, float)
    try:
        hull = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        return None
    best, yaw = np.inf, 0.0
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        angle = float(np.arctan2(*(b - a)[::-1]))
        c, s = np.cos(angle), np.sin(angle)
        extent = np.ptp(hull @ np.array([[c, -s], [s, c]]), axis=0)
        area = float(np.prod(extent))
        if area < best:
            best, yaw = area, angle
    if len(axes):
        turn = (np.asarray(axes, float) - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        nearest = turn[int(np.argmin(np.abs(turn)))]
        if abs(nearest) <= np.radians(snap):
            yaw += float(nearest)
    return yaw


def observed_points(geometry, stride=6):
    """Depth maps as world points (every `stride` pixels of every view)."""
    points = []
    h, w = geometry["depth"].shape[1:]
    v, u = np.mgrid[stride // 2 : h : stride, stride // 2 : w : stride]
    for f in range(len(geometry["c2w"])):
        d = geometry["depth"][f][v, u]
        ok = geometry["valid"][f][v, u] & np.isfinite(d) & (d > 0)
        rays = np.column_stack([u[ok], v[ok], np.ones(ok.sum())]) @ np.linalg.inv(geometry["K"][f]).T
        points.append((rays * d[ok, None]) @ geometry["c2w"][f][:3, :3].T + geometry["c2w"][f][:3, 3])
    return np.concatenate(points) if points else np.zeros((0, 3))


def clean_points(points, *, max_points):
    """Finite points, at most `max_points` of them, without the isolated ones."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) > max_points:
        points = points[np.random.default_rng(0).choice(len(points), max_points, replace=False)]
    if len(points) >= 32:
        distances = cKDTree(points).query(points, k=8)[0][:, -1]
        median = np.median(distances)
        deviation = np.median(np.abs(distances - median))
        # isolated: much farther from its 7th neighbour than the others; a surface that is only sparse stays whole
        cutoff = max(median + 8 * deviation, 4 * median, 1e-8)
        keep = distances <= cutoff
        if keep.sum() >= 0.85 * len(points):
            points = points[keep]
    return points


def upright_basis(up):
    """Orthonormal columns (u, v, up): two horizontal axes and the given up direction."""
    up = unit(up)
    axis = np.eye(3)[int(np.argmin(np.abs(up)))]
    x = unit(axis - np.dot(axis, up) * up)
    return np.column_stack((x, np.cross(up, x), up))


def _plane_fit(points):
    """Least-squares plane through points: (normal, offset) with normal . p + offset = 0, and the singular values."""
    center = np.median(points, axis=0)
    _, values, vt = np.linalg.svd(points - center, full_matrices=False)
    normal = vt[-1]
    offset = -float(np.median(points @ normal))
    return normal, offset, values


def _plane_candidates(points, threshold, rng, maximum=6, iterations=180):
    """Up to `maximum` planes of a point set, found one after another by RANSAC on the points that the planes found so
    far leave over. `threshold` is the distance within which a point lies on a plane."""
    remaining = np.arange(len(points))
    candidates = []
    for _ in range(maximum):
        if len(remaining) < 30:
            break
        cloud = points[remaining]
        triples = rng.integers(0, len(cloud), size=(iterations, 3))
        a, b, c = cloud[triples[:, 0]], cloud[triples[:, 1]], cloud[triples[:, 2]]
        normals = np.cross(b - a, c - a)
        norms = np.linalg.norm(normals, axis=1)
        good = norms > threshold * threshold
        normals, a = normals[good] / norms[good, None], a[good]
        offsets = -np.sum(a * normals, axis=1)
        if not len(normals):
            break
        best_count, best_mask = 0, None
        for start in range(0, len(normals), 24):  # 24 hypotheses at a time bound the memory
            inliers = np.abs(cloud @ normals[start : start + 24].T + offsets[start : start + 24]) < threshold
            counts = inliers.sum(axis=0)
            index = int(np.argmax(counts))
            if counts[index] > best_count:
                best_count, best_mask = int(counts[index]), inliers[:, index]
        if best_count < max(30, 0.035 * len(points)):
            break
        normal, offset, _ = _plane_fit(cloud[best_mask])
        inlier = np.abs(points @ normal + offset) < threshold
        plane_points = points[inlier]
        basis = upright_basis(normal)[:, :2]
        extent = np.ptp(np.quantile(plane_points @ basis, [0.02, 0.98], axis=0), axis=0)
        candidates.append(
            {
                "normal": normal,
                "offset": offset,
                "count": int(inlier.sum()),
                "area": float(np.prod(extent)),
                "points": plane_points,
                "residual": float(np.median(np.abs(plane_points @ normal + offset))),
            }
        )
        remaining = remaining[~(np.abs(cloud @ normal + offset) < threshold * 1.5)]
    return candidates


def estimate_scene_frame(points, camera_centers):
    """The plane of a flat surface from world points marked on it, with its normal turned towards the cameras.

    Among the planes found, the best one has many points over a large area, the points on or above it and the cameras
    above it. Returns dict(up, confidence, floor_plane) with the plane as normal . p + offset = 0, or None when the
    points show no plane.
    """
    surface = clean_points(points, max_points=9000)
    cameras = np.asarray(camera_centers, float).reshape(-1, 3)
    if len(surface) < 30:
        return None
    diameter = float(np.linalg.norm(np.ptp(np.quantile(surface, [0.02, 0.98], axis=0), axis=0)))
    threshold = max(diameter * 0.003, 1e-5)
    scored = []
    for candidate in _plane_candidates(surface, threshold, np.random.default_rng(0)):
        normal, offset = candidate["normal"].copy(), candidate["offset"]
        if np.median(cameras @ normal + offset) < 0:
            normal, offset = -normal, -offset
        side_fraction = float(np.mean(surface @ normal + offset >= -3 * threshold))
        camera_fraction = float(np.mean(cameras @ normal + offset > threshold * 3))
        score = candidate["count"] * np.sqrt(max(candidate["area"], threshold**2))
        score *= (0.2 + 0.8 * side_fraction) * camera_fraction
        scored.append({**candidate, "normal": normal, "offset": offset, "score": score})
    if not scored:
        return None
    best = max(scored, key=lambda item: item["score"])
    # a second plane in another direction with a comparable score makes the choice uncertain
    competitors = [
        item
        for item in scored
        if abs(np.dot(item["normal"], best["normal"])) < 0.9 and item["score"] > 0.5 * best["score"]
    ]
    fraction = best["count"] / len(surface)
    up = best["normal"]
    confidence = min(0.97, 0.55 + 0.42 * fraction) * (1 - 0.5 * bool(competitors))
    return {
        "up": up.tolist(),
        "confidence": float(confidence),
        "floor_plane": {
            "normal": up.tolist(),
            "offset": -float(np.median(best["points"] @ up)),
            "residual": best["residual"],
            "inlier_count": best["count"],
        },
    }
