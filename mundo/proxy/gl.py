"""Headless OpenGL for the proxy renderer (selected once, when the package is imported, before MuJoCo loads)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def use_mesa():
    """The proxy is drawn by Mesa's software rasterizer: the video model expects exactly its pixels, and it needs no
    GPU. Mesa is taken from MUNDO_MESA_PREFIX, or else from this Python environment when it
    has one: a prefix with lib/libEGL_mesa.so.0 and share/glvnd/egl_vendor.d/*mesa*.json, e.g. a conda environment
    with `mesalib`. Without either, whatever EGL the system offers is used."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ:
        if not _LIBRARIES and os.environ.get(
            "MUNDO_MESA_LOADED"
        ):  # a worker process of one that chose Mesa: the same libraries
            _load(os.environ["MUNDO_MESA_LOADED"])
        return
    given = os.environ.get("MUNDO_MESA_PREFIX")
    for prefix in [given] if given else dict.fromkeys((sys.prefix, sys.base_prefix)):
        vendors = sorted(Path(prefix, "share/glvnd/egl_vendor.d").glob("*mesa*.json"))
        if not vendors:
            continue
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(vendors[0])
        os.environ["MUNDO_MESA_LOADED"] = str(prefix)
        _load(prefix)
        return
    if given:
        raise FileNotFoundError(f"no Mesa EGL vendor file under {given}/share/glvnd/egl_vendor.d")


def _load(prefix):
    for name in ("libEGL_mesa.so.0", "libGL.so.1"):  # found by name once loaded
        if Path(prefix, "lib", name).is_file():
            _LIBRARIES.append(ctypes.CDLL(str(Path(prefix, "lib", name)), mode=ctypes.RTLD_GLOBAL))


_LIBRARIES = []
