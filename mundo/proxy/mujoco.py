"""Native MuJoCo visualization of the shared visual geometry (no physics step).

Use boxes and right-triangle visualization primitives, not collision hulls, so
open/concave surfaces and architectural holes retain their original geometry.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np


def _egl_runtime_paths():
    """Prefer this environment, then its base interpreter, then the OS loader."""
    prefixes = list(dict.fromkeys((Path(sys.prefix), Path(sys.base_prefix))))

    def first(relative):
        return next((prefix / relative for prefix in prefixes if (prefix / relative).is_file()), None)

    vendors = [
        vendor for prefix in prefixes for vendor in sorted((prefix / "share/glvnd/egl_vendor.d").glob("*mesa*.json"))
    ]
    return first("lib/libEGL.so.1"), first("lib/libGL.so.1"), next(iter(vendors), None)


class MuJoCoProxy:
    def __init__(self, width, height, supersample, near, far, background=None):
        from .renderer import category_color

        self.gl = self.context = None
        self.width, self.height, self.ss = width, height, supersample
        self.near, self.far = near, far
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        os.environ.setdefault("LP_NUM_THREADS", "2")
        egl, gl, vendor = _egl_runtime_paths()
        if os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1" and vendor:
            os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(vendor))
        # PyOpenGL may look for unversioned libraries absent in a venv.
        self.libraries = [ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL) for p in (egl, gl) if p]
        import mujoco

        version = tuple(int(v) for v in mujoco.__version__.split(".")[:2])
        if not (3, 13) <= version < (4, 0):
            raise RuntimeError("Native proxy requires MuJoCo >=3.13,<4 (camera/depth API contract)")
        from mujoco.egl import GLContext

        self.mj = mujoco
        w, h = width * supersample, height * supersample
        bg = " ".join(map(str, category_color(background or os.environ.get("MUNDO_PROXY_BACKGROUND", "unknown"))))
        self.model = mujoco.MjModel.from_xml_string(f'''<mujoco>
          <visual><global offwidth="{w}" offheight="{h}"/>
            <quality offsamples="0"/><headlight active="0"/></visual>
          <asset><texture type="skybox" builtin="flat" rgb1="{bg}" rgb2="{bg}"
            width="32" height="32"/></asset>
          <worldbody><light directional="true" ambient="0 0 0" diffuse="0 0 0"
            specular="0 0 0"/></worldbody></mujoco>''')
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        try:
            self.gl = GLContext(w, h)
            self.gl.make_current()
            # Query through the same GL library as the EGL runtime. PyOpenGL
            # can load the system libOpenGL alongside a conda Mesa libGL;
            # those dispatch tables do not necessarily share a current context.
            if gl:
                get_string = self.libraries[-1].glGetString
                get_string.restype = ctypes.c_char_p
                get_string.argtypes = [ctypes.c_uint]
                renderer = get_string(0x1F01)  # GL_RENDERER
            else:
                from OpenGL.GL import glGetString, GL_RENDERER

                renderer = glGetString(GL_RENDERER)
            if not renderer:
                raise RuntimeError("EGL context has no accessible GL renderer")
            self.gl_renderer = renderer.decode()
            if os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1" and not any(
                s in self.gl_renderer.lower() for s in ("llvmpipe", "softpipe", "software", "swrast")
            ):
                raise RuntimeError(f"Software rendering requested, got {self.gl_renderer}")
            self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
            self.scene = mujoco.MjvScene(self.model, maxgeom=1024)
            self.option = mujoco.MjvOption()
            self.camera = mujoco.MjvCamera()
            self.rect = mujoco.MjrRect(0, 0, w, h)
        except BaseException:
            self.close()
            raise

    def _geom(self, kind, size, position, matrix, color, identity):
        mj = self.mj
        g = self.scene.geoms[self.scene.ngeom]
        mj.mjv_initGeom(
            g,
            kind,
            np.asarray(size, float),
            np.asarray(position, float),
            np.asarray(matrix, float).ravel(),
            np.asarray(color, np.float32),
        )
        g.emission = 1
        g.specular = g.shininess = g.reflectance = 0
        g.segid = identity - 1
        self.scene.ngeom += 1
        return g

    def render(self, parts, pose, K, idmap, layout_edges, draw_edges):
        from .renderer import PLAIN_SURFACES, category_color, crease_edges
        from ..program.mesh import BOX_VERTICES, BOX_FACES

        if abs(K[0, 1]) > 1e-10 or abs(K[1, 0]) > 1e-10:
            raise ValueError("MuJoCo proxy requires zero camera skew")
        mj, scn = self.mj, self.scene
        # Upper bound: two right triangles per face, three edges per face.
        capacity = max(1024, sum(5 * len(p.faces) for p in parts))
        if capacity > scn.maxgeom:
            self.scene = scn = mj.MjvScene(self.model, maxgeom=capacity)
        self.gl.make_current()
        mj.mjv_updateScene(self.model, self.data, self.option, None, self.camera, mj.mjtCatBit.mjCAT_ALL, scn)
        for flag in ("SHADOW", "REFLECTION", "FOG", "HAZE", "CULL_FACE"):
            scn.flags[getattr(mj.mjtRndFlag, "mjRND_" + flag)] = False
        for p in parts:
            vertices = np.asarray(p.vertices, float)
            color = np.r_[category_color(p.category), 1]
            identity = idmap[p.object_id]
            # Boxes keep the native box rendering.
            if vertices.shape == (8, 3) and np.array_equal(p.faces, BOX_FACES):
                axes = np.column_stack(
                    (vertices[1] - vertices[0], vertices[3] - vertices[0], vertices[4] - vertices[0])
                )
                lengths = np.linalg.norm(axes, axis=0)
                rotation = axes / np.maximum(lengths, 1e-30)
                center = vertices.mean(axis=0)
                if (
                    np.all(lengths > 0)
                    and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                    and np.allclose(BOX_VERTICES @ axes.T + center, vertices, atol=1e-8)
                ):
                    self._geom(mj.mjtGeom.mjGEOM_BOX, lengths / 2, center, rotation, color, identity)
                    continue
            # Split each actual surface triangle at the altitude to its longest
            # edge. Both native right-triangle transforms stay orthonormal.
            triangles = vertices[np.asarray(p.faces, int)]
            for triangle in triangles:
                lengths = np.linalg.norm(np.roll(triangle, -1, axis=0) - triangle, axis=1)
                i = int(lengths.argmax())
                a, b, c = triangle[i], triangle[(i + 1) % 3], triangle[(i + 2) % 3]
                if lengths[i] <= 1e-15:
                    continue
                axis = (b - a) / lengths[i]
                foot = a + axis * ((c - a) @ axis)
                height = np.linalg.norm(c - foot)
                if height <= 1e-15:
                    continue
                y = (c - foot) / height
                for end in (a, b):
                    width = np.linalg.norm(end - foot)
                    if width <= 1e-15:
                        continue
                    x = (end - foot) / width
                    matrix = np.column_stack((x, y, np.cross(x, y)))
                    self._geom(mj.mjtGeom.mjGEOM_TRIANGLE, [width, height, 0], foot, matrix, color, identity)
        solid_count = scn.ngeom
        if draw_edges:
            for p in parts:
                if p.category in PLAIN_SURFACES:
                    continue
                edges = layout_edges.get((p.object_id, p.part_id))
                if edges is None:
                    edges = crease_edges(p.vertices, p.faces)
                color = np.r_[category_color(p.category) * 0.78, 1]
                for a, b in edges:
                    g = self._geom(mj.mjtGeom.mjGEOM_LINE, [0, 0, 0], [0, 0, 0], np.eye(3), color, idmap[p.object_id])
                    mj.mjv_connector(g, mj.mjtGeom.mjGEOM_LINE, 1.5, a, b)
        for cam in scn.camera:
            cam.pos = pose[:3, 3]
            cam.forward = pose[:3, 2]
            cam.up = -pose[:3, 1]
            cam.frustum_near, cam.frustum_far = self.near, self.far
            cam.frustum_top = (K[1, 2] + 0.5) * self.near / K[1, 1]
            cam.frustum_bottom = -(self.height - K[1, 2] - 0.5) * self.near / K[1, 1]
            cam.frustum_width = 0.5 * self.width * self.near / K[0, 0]
            cam.frustum_center = (0.5 * self.width - K[0, 2] - 0.5) * self.near / K[0, 0]
            cam.orthographic = 0
        shape = (self.height * self.ss, self.width * self.ss)
        rgb = np.empty((*shape, 3), np.uint8)
        mj.mjr_render(self.rect, scn, self.context)
        mj.mjr_readPixels(rgb, None, self.rect, self.context)
        # Lines decorate RGB only: geometry depth and IDs must not change when
        # edges are enabled. Read both from one native ID-color pass.
        scn.ngeom = solid_count
        scn.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
        scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
        labels = np.empty_like(rgb)
        zbuf = np.empty(shape, np.float32)
        mj.mjr_render(self.rect, scn, self.context)
        mj.mjr_readPixels(labels, zbuf, self.rect, self.context)
        scn.flags[mj.mjtRndFlag.mjRND_SEGMENT] = False
        scn.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = False
        labels = labels.astype(np.int32)
        instance = labels[..., 0] + (labels[..., 1] << 8) + (labels[..., 2] << 16)
        # Reverse-Z projection, matching mjr's float32 frustum coefficients.
        near, far = np.float32(self.near), np.float32(self.far)
        c = np.float32(-0.5) * (-(far + near) / (far - near)) - np.float32(0.5)
        d = np.float32(-0.5) * (-(np.float32(2) * far * near) / (far - near))
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = d / (zbuf.astype(np.float64) + c)
        depth[instance == 0] = np.inf
        return rgb[::-1].copy(), depth[::-1].copy(), instance[::-1].copy()

    def close(self):
        if self.context is not None:
            self.gl.make_current()
            self.context.free()
            self.context = None
        if self.gl is not None:
            self.gl.free()
            self.gl = None
