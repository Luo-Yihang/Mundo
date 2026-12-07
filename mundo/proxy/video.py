"""Proxy renders: the proxy video of a camera path (the layout the video model follows), and low-resolution depth
for visibility reasoning."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .. import FPS, H, W

os.environ.setdefault("LP_NUM_THREADS", str(min(16, os.cpu_count() or 2)))  # the proxy is rasterized in software


def scaled_K(K, width, height=None):
    """Intrinsics of the W x H model image expressed for a width x height render of the same view."""
    K = np.array(K, float)
    sx, sy = width / W, (height or round(width * H / W)) / H
    K[0], K[1] = K[0] * sx, K[1] * sy
    K[0, 2], K[1, 2] = K[0, 2] + (sx - 1) / 2, K[1, 2] + (sy - 1) / 2  # pixel centres are integers
    return K


class StaticProxy:
    """The proxy of one static scene in the native renderer: the geometry is built once, frames differ by camera only.

    The reconstruction renderer rebuilds every surface for every frame; the frames of this class are the
    same pixels (same primitives, same order, same passes), without that work.
    """

    def __init__(self, proxy, width=W, height=H, supersample=2, draw_edges=True, background=None):
        """background: the proxy category whose colour fills empty pixels ('sky' for outdoor views; default 'unknown')."""
        from .renderer import ProxyRenderer, category_color, layout_boundary_edges
        from ..program.mesh import scene_geometry

        self.width, self.height, self.ss, self.draw_edges = width, height, supersample, draw_edges
        self.renderer = ProxyRenderer(width, height, supersample)
        native = self.native = self.renderer.native
        if background:  # the renderer's backdrop is a flat skybox texture: repaint it
            native.gl.make_current()
            native.model.tex_data[:] = np.tile(
                np.rint(category_color(background) * 255).astype(np.uint8), native.model.tex_data.size // 3
            )
            native.mj.mjr_uploadTexture(native.model, native.context, 0)
        parts = scene_geometry(proxy) if isinstance(proxy, dict) else proxy
        self.ids = sorted({p.object_id for p in parts})
        idmap = {oid: i + 1 for i, oid in enumerate(self.ids)}
        # one render through the reconstruction renderer builds the scene; the count of primitives it added includes the edge lines it hides again
        count, add = [0], native._geom

        def counted(*args):
            count[0] += 1
            return add(*args)

        native._geom = counted
        native.render(
            parts,
            np.eye(4),
            np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1.0]]),
            idmap,
            layout_boundary_edges(parts) if draw_edges else {},
            draw_edges,
        )
        native._geom = add
        self.solid, self.total = native.scene.ngeom, count[0]

    def render(self, c2w, K, rgb=True):
        """(rgb or None, depth, instance) of one camera; K is for this renderer's width x height."""
        n, mj = self.native, self.native.mj
        scn, pose = n.scene, np.asarray(c2w, float)
        if abs(K[0, 1]) > 1e-10 or abs(K[1, 0]) > 1e-10:
            raise ValueError("the proxy renderer needs zero camera skew")
        n.gl.make_current()
        for cam in scn.camera:
            cam.pos, cam.forward, cam.up = pose[:3, 3], pose[:3, 2], -pose[:3, 1]
            cam.frustum_near, cam.frustum_far = n.near, n.far
            cam.frustum_top = (K[1, 2] + 0.5) * n.near / K[1, 1]
            cam.frustum_bottom = -(self.height - K[1, 2] - 0.5) * n.near / K[1, 1]
            cam.frustum_width = 0.5 * self.width * n.near / K[0, 0]
            cam.frustum_center = (0.5 * self.width - K[0, 2] - 0.5) * n.near / K[0, 0]
            cam.orthographic = 0
        shape = (self.height * self.ss, self.width * self.ss)
        image = None
        if rgb:
            from PIL import Image

            scn.ngeom = self.total
            image = np.empty((*shape, 3), np.uint8)
            mj.mjr_render(n.rect, scn, n.context)
            mj.mjr_readPixels(image, None, n.rect, n.context)
            image = np.asarray(Image.fromarray(image[::-1]).resize((self.width, self.height), Image.Resampling.LANCZOS))
        scn.ngeom = self.solid  # edge lines never change depth or identity
        scn.flags[mj.mjtRndFlag.mjRND_SEGMENT] = scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
        labels, zbuf = np.empty((*shape, 3), np.uint8), np.empty(shape, np.float32)
        mj.mjr_render(n.rect, scn, n.context)
        mj.mjr_readPixels(labels, zbuf, n.rect, n.context)
        scn.flags[mj.mjtRndFlag.mjRND_SEGMENT] = scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = False
        labels = labels.astype(np.int32)
        instance = labels[..., 0] + (labels[..., 1] << 8) + (labels[..., 2] << 16)
        near, far = np.float32(n.near), np.float32(n.far)  # reverse-Z, read as the reconstruction renderer reads it
        c = np.float32(-0.5) * (-(far + near) / (far - near)) - np.float32(0.5)
        d = np.float32(-0.5) * (-(np.float32(2) * far * near) / (far - near))
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = d / (zbuf.astype(np.float64) + c)
        depth[instance == 0] = np.inf
        o = self.ss // 2
        return image, depth[::-1][o :: self.ss, o :: self.ss].copy(), instance[::-1][o :: self.ss, o :: self.ss].copy()

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def render_depth(proxy, c2w, K, width=160, height=120):
    """(n, height, width) proxy depth (inf where nothing is hit), instance ids (0 = nothing; i = ids[i - 1]) and the
    ids, for model-image intrinsics K. `proxy` may be a scene program or an open StaticProxy of that size."""
    c2w, K = np.asarray(c2w, float), np.asarray(K, float)
    K = np.repeat(K[None], len(c2w), 0) if K.ndim == 2 else K
    static = proxy if isinstance(proxy, StaticProxy) else StaticProxy(proxy, width, height, 1, draw_edges=False)
    try:
        out = [static.render(m, scaled_K(k, width, height), rgb=False)[1:] for m, k in zip(c2w, K)]
    finally:
        if static is not proxy:
            static.close()
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out]), static.ids


def render_frames(proxy, c2w, K, background=None):
    """(n, H, W, 3) uint8 proxy frames along a path. `background` is one category for the whole path (see open_sky);
    a list with one category per frame is also accepted, and frames of each background are drawn by their own renderer."""
    c2w, K = np.asarray(c2w, float), np.asarray(K, float)
    K = np.repeat(K[None], len(c2w), 0) if K.ndim == 2 else K
    per_frame = [background] * len(c2w) if background is None or isinstance(background, str) else list(background)
    frames = np.empty((len(c2w), H, W, 3), np.uint8)
    for bg in dict.fromkeys(per_frame):
        with StaticProxy(proxy, background=bg) as static:
            for i in [i for i, b in enumerate(per_frame) if b == bg]:
                frames[i] = static.render(c2w[i], K[i])[0]
    return frames


def open_sky(proxy, c2w, reach=60.0):
    """The backdrop of a path's proxy frames, one category for the whole path: 'sky' or None (the neutral backdrop).

    It is a property of the scene, never of a frame: a backdrop that changed along a path (dark under a beam, sky
    beside it) would read as a change of the scene. A reconstructed scene says itself whether it has ground under the
    open sky. A bundle without that record is outdoors when some camera of the path has nothing of the proxy above it."""
    from ..program.mesh import scene_geometry

    rooms = (proxy.get("world_program") or {}).get("rooms")
    if rooms:
        return "sky" if any(room.get("open_sky") for room in rooms) else None
    tris = np.concatenate(
        [np.asarray(p.vertices)[np.asarray(p.faces)] for p in scene_geometry(proxy) if len(getattr(p, "faces", []))]
    )
    lo, hi = tris[..., :2].min(1), tris[..., :2].max(1)
    for origin in np.asarray(c2w, float)[:, :3, 3]:
        # triangles whose footprint contains the camera, then exact upward ray hits (Moller-Trumbore with direction +Z)
        t = tris[(lo[:, 0] <= origin[0]) & (hi[:, 0] >= origin[0]) & (lo[:, 1] <= origin[1]) & (hi[:, 1] >= origin[1])]
        e1, e2, s = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], origin - t[:, 0]
        h = np.cross([0, 0, 1.0], e2)
        a = (e1 * h).sum(1)
        ok = np.abs(a) > 1e-12
        a = np.where(ok, a, 1.0)
        u = (s * h).sum(1) / a
        q = np.cross(s, e1)
        v = q[:, 2] / a
        dist = (e2 * q).sum(1) / a
        if not (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist > 0.05) & (dist < reach)).any():
            return "sky"
    return None


def encode_lossless(frames, out, ffmpeg=None):
    """Lossless RGB H.264, the form the proxy condition is read back in."""
    ffmpeg = ffmpeg or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{frames.shape[2]}x{frames.shape[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "veryfast",
        str(out),
    ]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def read_video(path, ffmpeg=None):
    """(n, H, W, 3) uint8 frames of a video file, scaled to the model image."""
    ffmpeg = ffmpeg or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    # Keep one frame per input picture so proxy frames stay aligned with camera matrices.
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        f"scale={W}:{H}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(-1, H, W, 3)


def encode_preview(frames, out, ffmpeg=None):
    """An ordinary H.264 file of the frames, for showing the proxy to people (players do not read the lossless form)."""
    ffmpeg = ffmpeg or os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{frames.shape[2]}x{frames.shape[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
