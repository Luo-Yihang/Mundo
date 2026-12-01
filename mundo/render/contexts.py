"""Context photo selection: for every chunk, the photos that show what its cameras see, as well as they can.

What a chunk must show is sampled from proxy depth along its cameras. Every (photo, sample) pair gets a quality in
[0, 1]: the sample must project into the photo's model image and be visible there, and it counts for more when the
photo resolves it as finely as the target view does, looks at it from a similar direction, does not see the surface at
a more grazing angle, keeps it away from the image border, and is sharp.  The coverage of a set of photos is, per
sample, its best quality. Photos are added greedily while they still add something (a second view of a surface counts
a little), and a photo that the others make redundant is taken out again: these are the chunk's core photos, the ones
that show what its cameras see. The places left up to `count` go to photos of the rest of the place, each the one that
shows most of the scene that the others do not, so the model knows what surrounds the view and where it stands.

A chunk keeps the photos of the chunk before it, in the same places, unless a fresh choice would cover clearly more:
most consecutive chunks show much the same part of the scene, and photos that change for no reason change the result
for no reason. When the camera has moved on, the photos that no longer add anything leave and new ones take their
places.

Visibility uses the proxy rendered from the photo's own camera (the same geometry on both sides, so a box that is a
little larger than the real object does not hide itself) and, when the photos come with depth, also rejects samples
that lie clearly behind what the photo really saw.
"""

from __future__ import annotations

import numpy as np

from .. import CHUNK, CONTEXTS, H, OVERLAP, STEP, W
from ..proxy.video import render_depth, scaled_K

STRUCTURE = {"floor", "wall", "ceiling", "sky", "terrain", "road_paved", "water"}
RW, RH = 160, 120  # resolution of the depth renders
SECOND = 0.15  # worth of the second-best view of a sample while photos are added
MIN_GAIN = 0.01  # a photo must add this share of the chunk's total weight, and is redundant when it holds less coverage
KEEP = 0.03  # a chunk keeps the previous chunk's photos unless a fresh choice covers this much more
CELLS = 40  # the scene is divided into this many cells along its longest side to measure what a photo shows
SCENE_GAIN = 0.01  # a photo of the surroundings must show this share of the scene that the others do not
PREFIX_WEIGHT = 0.25  # weight of the frames a later chunk receives from the previous one


def _unproject(depth, c2w, K, stride=2):
    """World points, pixel coordinates and normals of the finite samples of one low-resolution depth render."""
    k = scaled_K(K, depth.shape[1], depth.shape[0])
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    cam = np.stack([(u - k[0, 2]) / k[0, 0] * depth, (v - k[1, 2]) / k[1, 1] * depth, depth], -1)
    ok = np.isfinite(depth)
    cam[~ok] = 0
    # normals from neighbouring samples; a depth edge gives a meaningless one, so those get no foreshortening term
    dx, dy = np.zeros_like(cam), np.zeros_like(cam)
    dx[:, 1:-1], dy[1:-1] = cam[:, 2:] - cam[:, :-2], cam[2:] - cam[:-2]
    n = np.cross(dx, dy)
    length = np.linalg.norm(n, axis=-1)
    smooth = ok.copy()
    smooth[:, 1:-1] &= ok[:, 2:] & ok[:, :-2] & (np.abs(depth[:, 2:] - depth[:, :-2]) < 0.2 * depth[:, 1:-1] + 0.1)
    smooth[1:-1] &= ok[2:] & ok[:-2] & (np.abs(depth[2:] - depth[:-2]) < 0.2 * depth[1:-1] + 0.1)
    smooth &= length > 1e-9
    n = np.where(smooth[..., None], n / np.maximum(length, 1e-9)[..., None], 0)
    n = np.where((n * cam).sum(-1, keepdims=True) > 0, -n, n)  # towards the camera
    pick = np.zeros_like(ok)
    pick[stride // 2 :: stride, stride // 2 :: stride] = True
    pick &= ok
    R, t = c2w[:3, :3], c2w[:3, 3]
    return cam[pick] @ R.T + t, n[pick] @ R.T, depth[pick], smooth[pick], np.stack([v[pick], u[pick]], 1)


def sharpness(scene, size=(320, 240)):
    """Relative sharpness of every photo (1 = the pool's median), from the gradient energy of a small greyscale copy."""
    from PIL import Image

    from ..scene import crop_4x3

    out = []
    for path, (w0, h0) in zip(scene.images, scene.sizes):
        im = Image.open(path)
        im.draft("L", (size[0] * 2, size[1] * 2))
        x0, y0, cw, ch = crop_4x3(*im.size)
        g = np.asarray(im.convert("L").crop((x0, y0, x0 + cw, y0 + ch)).resize(size, Image.BILINEAR), np.float32) / 255
        out.append(float(np.mean(np.diff(g, axis=0)[:, 1:] ** 2 + np.diff(g, axis=1)[1:] ** 2) / max(g.var(), 1e-4)))
    out = np.array(out)
    return out / max(float(np.median(out)), 1e-9)


class Selector:
    """Photo-side data of one scene (the depth each photo recorded, sharpness), reusable across requests.

    What the photographs show and what a new camera will see are measured on the scene's own depth maps, the point
    cloud of the reconstruction, whenever the scene carries them; the proxy is used only for scenes without depth. The
    choice of photographs therefore does not change with how the proxy draws the scene."""

    def __init__(self, scene, sharp=None):
        self.scene = scene
        self.K = np.stack([scene.context_K(i) for i in range(len(scene))])
        self.cells = None
        self.cloud = None
        self.sharp = np.ones(len(scene)) if sharp is None else np.asarray(sharp, float)
        self.w2c = np.linalg.inv(scene.c2w)
        self.categories = {o["id"]: o.get("category") for o in scene.proxy["objects"]}
        # model-image pixel -> pixel of the photo's own depth map
        self.to_depth = (
            None
            if scene.depth is None
            else np.stack(
                [
                    scene.depth_K[j] @ np.linalg.inv(scene.K[j]) @ np.linalg.inv(_crop_matrix(scene, j))
                    for j in range(len(scene))
                ]
            )
        )
        if self.to_depth is None:
            self.depth, self.instance, self.ids = render_depth(scene.proxy, scene.c2w, self.K, RW, RH)
        else:
            self.depth = self.recorded_depth()
            self.instance, self.ids = np.zeros(self.depth.shape, int), []
            self.cloud = np.concatenate(
                [_unproject(self.depth[j], scene.c2w[j], self.K[j])[0] for j in range(len(scene))] or [np.zeros((0, 3))]
            )

    def recorded_depth(self):
        """(n, RH, RW) depth each photo recorded, sampled at the low-resolution grid of the model image (inf where unknown)."""
        s = self.scene
        hd, wd = s.depth.shape[1:]
        v, u = np.mgrid[0:RH, 0:RW]
        um, vm = (u + 0.5) * W / RW - 0.5, (v + 0.5) * H / RH - 0.5
        out = np.full((len(s), RH, RW), np.inf, np.float32)
        for j in range(len(s)):
            A = self.to_depth[j]
            x = np.clip((A[0, 0] * um + A[0, 1] * vm + A[0, 2]).round().astype(int), 0, wd - 1)
            y = np.clip((A[1, 0] * um + A[1, 1] * vm + A[1, 2]).round().astype(int), 0, hd - 1)
            d = s.depth[j, y, x]
            out[j] = np.where(np.isfinite(d) & (d > 0), d, np.inf)
        return out

    def cloud_depth(self, c2w, K):
        """(RH, RW) depth of the reconstruction's point cloud seen from a new camera: the nearest point per pixel, with
        one-pixel gaps between points filled."""
        from scipy.ndimage import minimum_filter

        k = scaled_K(K, RW, RH)
        w2c = np.linalg.inv(c2w)
        cam = self.cloud @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        front = z > 0.05
        u = np.round(k[0, 0] * cam[front, 0] / z[front] + k[0, 1] * cam[front, 1] / z[front] + k[0, 2]).astype(int)
        v = np.round(k[1, 1] * cam[front, 1] / z[front] + k[1, 2]).astype(int)
        inside = (u >= 0) & (u < RW) & (v >= 0) & (v < RH)
        depth = np.full(RH * RW, np.inf, np.float32)
        np.minimum.at(depth, v[inside] * RW + u[inside], z[front][inside])
        depth = depth.reshape(RH, RW)
        return np.where(np.isfinite(depth), depth, minimum_filter(depth, 3))

    def samples(self, c2w, K, chunk):
        """What one chunk shows: world samples with normals, their depth, camera centre and focal length in the target
        view, weights (every frame counts the same; structure less than objects; a later chunk's inherited frames
        less), and whether they belong to the opening of the chunk."""
        s0 = STEP * chunk
        frames = sorted(set(range(s0, s0 + CHUNK, 8)) | {s0 + CHUNK - 1})
        if self.cloud is not None:
            depth = np.stack([self.cloud_depth(c2w[f], K[f]) for f in frames])
            instance, ids = np.zeros(depth.shape, int), []
        else:
            depth, instance, ids = render_depth(self.scene.proxy, c2w[frames], K[frames], RW, RH)
        structure = np.array([self.categories.get(i) in STRUCTURE for i in ids] + [True])
        cols = [[] for _ in range(8)]
        for f, d, inst in zip(frames, depth, instance):
            P, N, dz, smooth, vu = _unproject(d, c2w[f], K[f])
            if not len(P):
                continue
            frame_weight = (PREFIX_WEIGHT if chunk and f < s0 + OVERLAP else 1.0) / len(P)
            for col, value in zip(
                cols,
                (
                    P,
                    N,
                    dz,
                    smooth,
                    np.repeat(c2w[f][None, :3, 3], len(P), 0),
                    np.full(len(P), K[f, 0, 0]),
                    np.where(structure[inst[vu[:, 0], vu[:, 1]] - 1], 0.6, 1.0) * frame_weight,
                    np.full(len(P), f < s0 + OVERLAP),
                ),
            ):
                col.append(value)
        if not cols[0]:
            return None
        P, N, dz, smooth, origin, focal, weight, opening = (np.concatenate(c) for c in cols)
        return P, N, dz, smooth, origin, focal, weight / weight.sum(), opening

    def quality(self, P, N, dz, smooth, origin, focal, photos=None):
        """(photos, samples) quality of each photo for world samples P seen from `origin` at depth dz."""
        s = self.scene
        photos = range(len(s)) if photos is None else photos
        out = np.zeros((len(photos), len(P)), np.float32)
        to_target = origin - P
        to_target /= np.maximum(np.linalg.norm(to_target, axis=1, keepdims=True), 1e-9)
        cos_target = np.clip((N * to_target).sum(1), 0, 1)
        footprint = dz / focal
        for row, j in enumerate(photos):
            pc = P @ self.w2c[j, :3, :3].T + self.w2c[j, :3, 3]
            z = pc[:, 2]
            zs = np.maximum(z, 1e-6)
            u = (self.K[j, 0, 0] * pc[:, 0] + self.K[j, 0, 1] * pc[:, 1]) / zs + self.K[j, 0, 2]
            v = self.K[j, 1, 1] * pc[:, 1] / zs + self.K[j, 1, 2]
            idx = np.flatnonzero((z > 0.05) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1))
            if not len(idx):
                continue
            u, v, z = u[idx], v[idx], z[idx]
            # visible from the photo's camera: depth agrees at one of the four pixels of its depth map around the sample
            ur, vr = (u + 0.5) * RW / W - 0.5, (v + 0.5) * RH / H - 0.5
            u0, v0 = np.floor(ur).astype(int), np.floor(vr).astype(int)
            error = np.full(len(idx), np.inf)
            for du in (0, 1):
                for dv in (0, 1):
                    error = np.minimum(
                        error, np.abs(self.depth[j, np.clip(v0 + dv, 0, RH - 1), np.clip(u0 + du, 0, RW - 1)] - z)
                    )
            visible = error <= 0.06 * z + 0.08
            if self.to_depth is not None:  # and not clearly behind what the photo really recorded
                A = self.to_depth[j]
                hd, wd = s.depth.shape[1:]
                real = s.depth[
                    j,
                    np.clip((A[1, 1] * v + A[1, 2]).round().astype(int), 0, hd - 1),
                    np.clip((A[0, 0] * u + A[0, 2]).round().astype(int), 0, wd - 1),
                ]
                has_depth = np.isfinite(real) & (real > 0)
                visible &= ~(has_depth & (z > real * 1.15 + 0.2))
            if not visible.any():
                continue
            idx, u, v, z = idx[visible], u[visible], v[visible], z[visible]
            to_photo = s.c2w[j, :3, 3] - P[idx]
            to_photo /= np.maximum(np.linalg.norm(to_photo, axis=1, keepdims=True), 1e-9)
            detail = np.sqrt(np.clip(footprint[idx] / (z / self.K[j, 0, 0]), 0, 1))
            direction = 0.25 + 0.75 * np.clip((to_photo * to_target[idx]).sum(1), 0, 1)
            cos_photo = np.clip((N[idx] * to_photo).sum(1), 0, 1)
            grazing = np.where(smooth[idx], np.clip(cos_photo / np.maximum(cos_target[idx], 0.2), 0.2, 1), 1.0)
            border = np.clip(np.minimum.reduce([u, W - 1 - u, v, H - 1 - v]) / (0.06 * W), 0.4, 1)
            out[row, idx] = detail * direction * grazing * border * np.clip(0.6 + 0.4 * self.sharp[j], 0.6, 1.0)
        return out

    def scene_cells(self):
        """Per photo, the cells of the scene that it shows, with the weight of each cell (objects count more than
        structure; a surface far beyond what the photos are about, like the ground at the horizon, does not count)."""
        if self.cells is None:
            structure = np.array([self.categories.get(i) in STRUCTURE for i in self.ids] + [True])
            finite = self.depth[np.isfinite(self.depth)]
            far = 3 * float(np.median(finite)) if len(finite) else np.inf
            clouds = []
            for j in range(len(self.scene)):
                d = np.where(self.depth[j] <= far, self.depth[j], np.inf)
                P, *_, vu = _unproject(d, self.scene.c2w[j], self.K[j])
                clouds.append((P, structure[self.instance[j][vu[:, 0], vu[:, 1]] - 1]))
            every = np.concatenate([c[0] for c in clouds]) if clouds else np.zeros((0, 3))
            low, high = np.percentile(every, 2, axis=0), np.percentile(every, 98, axis=0)
            size = max(float((high - low).max()), 1e-6) / CELLS
            self.cells = []
            for P, is_structure in clouds:
                shown = {}
                for cell, flat in zip(map(tuple, np.floor(P / size).astype(int)), is_structure):
                    shown[cell] = max(shown.get(cell, 0.0), 0.5 if flat else 1.0)
                self.cells.append(shown)
        return self.cells

    def surroundings(self, chosen, count):
        """`chosen` with photos of the rest of the place up to `count`: each the one that shows most of the scene that
        the others do not (sharper photos first), while it shows at least SCENE_GAIN of the scene."""
        cells = self.scene_cells()
        everything = {}
        for shown in cells:
            everything.update(shown)
        total = max(sum(everything.values()), 1e-9)
        out = list(chosen)
        seen = set().union(*(cells[j] for j in out)) if out else set()
        while len(out) < min(count, len(cells)):
            gain = np.array(
                [-1.0 if j in out else sum(w for c, w in cells[j].items() if c not in seen) for j in range(len(cells))]
            )
            pick = int(np.argmax(gain * np.clip(0.6 + 0.4 * self.sharp, 0.6, 1.0)))
            if gain[pick] < SCENE_GAIN * total:
                break
            out.append(pick)
            seen |= set(cells[pick])
        return out

    def select(self, c2w, K, chunks, count=CONTEXTS, previous=None):
        """Per chunk: {'start', 'context_index', 'core', 'anchor_reason', 'coverage', 'second_view', 'visible',
        'shared_with_previous'}. `core` are the photos of `context_index` that show what this chunk's cameras see, the
        others show the surroundings. `previous` are the photos of an earlier chunk that the first chunk here continues from."""
        c2w, K = np.asarray(c2w, float), np.asarray(K, float)
        K = np.repeat(K[None], len(c2w), 0) if K.ndim == 2 else K
        out, prev, prev_anchor = [], list(previous or []), None
        for w in range(chunks):
            data = self.samples(c2w, K, w)
            if data is None:
                out.append(
                    dict(
                        start=STEP * w,
                        context_index=[],
                        core=[],
                        anchor_reason="nothing visible",
                        coverage=0.0,
                        second_view=0.0,
                        visible=0.0,
                        shared_with_previous=0,
                    )
                )
                continue
            *geometry, weight, opening = data
            Q = self.quality(*geometry)

            def cover(photos):
                return float((Q[photos].max(0) * weight).sum()) if len(photos) else 0.0

            fresh = _prune(_grow([], Q, weight, count), cover)
            if not prev:
                core, chosen = fresh, self.surroundings(fresh, count)
            elif len(prev) <= count and cover(fresh) - cover(prev) <= KEEP:
                core, chosen = _prune(prev, cover), list(prev)  # still covers this chunk: nothing changes
            else:
                # the camera has moved on: the photos for the new view take the places of photos that matter least,
                # the others stay (they still show the surroundings), each in its place
                core = _prune(_grow(_prune(prev, cover)[:count], Q, weight, count), cover)
                new = [p for p in core if p not in prev]
                stay = [p for p in prev if p in core] + [p for p in prev if p not in core][: max(count - len(core), 0)]
                chosen = [p if p in stay else new.pop(0) if new else None for p in prev] + new
                chosen = self.surroundings([p for p in chosen if p is not None], count)
            # the first photo anchors the camera frame: keep the previous anchor while it still shows the chunk's opening
            # about as well as any chosen photo, otherwise take the chosen photo that shows the opening best
            open_score = (Q[chosen][:, opening] * weight[opening]).sum(1)
            if prev_anchor in chosen and open_score[chosen.index(prev_anchor)] >= 0.5 * open_score.max():
                anchor, reason = prev_anchor, "kept: still shows the opening of the chunk"
            else:
                anchor, reason = chosen[int(np.argmax(open_score))], "best view of the opening of the chunk"
            if prev and chosen[0] != anchor:  # the anchor leads; the other photos stay where they are
                i = chosen.index(anchor)
                chosen[0], chosen[i] = chosen[i], chosen[0]
            else:
                chosen = [anchor] + [c for c in chosen if c != anchor]
            top = np.sort(Q[chosen], 0)[::-1]
            out.append(
                dict(
                    start=STEP * w,
                    context_index=chosen,
                    core=[p for p in chosen if p in core],
                    anchor_reason=reason,
                    **_coverage(top[0], top[1] if len(top) > 1 else np.zeros_like(top[0]), weight),
                    shared_with_previous=len(set(chosen) & set(prev)),
                )
            )
            prev, prev_anchor = chosen, anchor
        return out


def given(contexts, chunks, views, count=CONTEXTS):
    """The selection of every chunk from context views chosen by hand: `contexts` is one list of view indices for all
    chunks, or one list per chunk."""
    lists = contexts if contexts and isinstance(contexts[0], (list, tuple)) else [contexts] * chunks
    if len(lists) != chunks:
        raise ValueError(f"context views are given for {len(lists)} chunks, the trajectory has {chunks}")
    for picked in lists:
        if not 0 < len(picked) <= count or any(type(i) is not int or not 0 <= i < views for i in picked):
            raise ValueError(f"a chunk takes 1 to {count} context views, numbered 0 to {views - 1}")
    return [dict(start=STEP * k, context_index=list(picked)) for k, picked in enumerate(lists)]


def _grow(chosen, Q, weight, count):
    """`chosen` with photos added greedily, each the one that adds most (its best views, plus SECOND of what it adds as
    a second view), until none adds MIN_GAIN of the chunk's weight or `count` photos are reached."""
    chosen = list(chosen)
    top = np.sort(Q[chosen], 0)[::-1] if chosen else np.zeros((2, Q.shape[1]), np.float32)
    best, second = top[0], top[1] if len(top) > 1 else np.zeros_like(top[0])
    while len(chosen) < min(count, len(Q)):
        new_best = np.maximum(Q, best)
        new_second = np.maximum(np.minimum(Q, best), second)
        gain = ((new_best - best + SECOND * (new_second - second)) * weight).sum(1)
        gain[chosen] = -1
        pick = int(np.argmax(gain))
        if chosen and gain[pick] < MIN_GAIN:
            break
        chosen.append(pick)
        best, second = new_best[pick], new_second[pick]
    return chosen


def _prune(chosen, cover):
    """`chosen` without the photos the others make redundant: while taking one out costs less than MIN_GAIN of
    coverage, the one that costs least goes."""
    chosen = list(chosen)
    while len(chosen) > 1:
        full = cover(chosen)
        loss = [full - cover(chosen[:i] + chosen[i + 1 :]) for i in range(len(chosen))]
        i = int(np.argmin(loss))
        if loss[i] >= MIN_GAIN:
            break
        del chosen[i]
    return chosen


def _coverage(best, second, weight):
    return dict(
        coverage=round(float((best * weight).sum()), 4),
        second_view=round(float((second * weight).sum()), 4),
        visible=round(float(((best > 0) * weight).sum()), 4),
    )


def _crop_matrix(scene, j):
    """Pixel transform from the original image of photo j to its model image."""
    from ..scene import crop_4x3

    x0, y0, cw, _ = crop_4x3(*scene.sizes[j])
    r = W / cw
    return np.array([[r, 0, (r - 1) / 2], [0, r, (r - 1) / 2], [0, 0, 1]]) @ np.array(
        [[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]
    )
