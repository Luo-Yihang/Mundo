"""Scene bundle: the proxy scene and the posed context photos a request is rendered from.

World frame: +Z up, floor near z=0, metres (possibly estimated), OpenCV camera-to-world matrices.
On disk a bundle is a folder with scene.json (proxy scene program), views.json (photo paths) and views.npz
(c2w, K in original-image pixels, sizes, and optionally depth with the intrinsics of the depth maps).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import H, W


def crop_4x3(w0: int, h0: int):
    """Centre 4:3 crop of a w0 x h0 image as (x0, y0, cw, ch)."""
    cw, ch = (round(h0 * 4 / 3), h0) if w0 * 3 >= h0 * 4 else (w0, round(w0 * 3 / 4))
    return (w0 - cw) // 2, (h0 - ch) // 2, cw, ch


def model_K(K: np.ndarray, w0: int, h0: int) -> np.ndarray:
    """Intrinsics of the W x H model image cut from an original w0 x h0 image with intrinsics K."""
    x0, y0, cw, _ = crop_4x3(w0, h0)
    r = W / cw
    return (
        np.array([[r, 0, (r - 1) / 2], [0, r, (r - 1) / 2], [0, 0, 1]])
        @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        @ K
    )


@dataclass
class Scene:
    proxy: dict  # scene program of the reconstruction (objects with boxes or meshes)
    images: list[Path]  # original photos
    c2w: np.ndarray  # (N, 4, 4)
    K: np.ndarray  # (N, 3, 3) in original-image pixels
    sizes: np.ndarray  # (N, 2) original (width, height)
    depth: np.ndarray | None = None  # (N, h, w) metric depth of each photo, NaN/inf where unknown
    depth_K: np.ndarray | None = None  # (N, 3, 3) intrinsics of the depth maps

    def __len__(self):
        return len(self.images)

    def context_K(self, i: int) -> np.ndarray:
        return model_K(self.K[i], *self.sizes[i])

    def context_image(self, i: int) -> Image.Image:
        """The W x H model image of photo i (centre 4:3 crop, Lanczos)."""
        im = Image.open(self.images[i]).convert("RGB")
        assert im.size == tuple(self.sizes[i]), (im.size, tuple(self.sizes[i]))
        x0, y0, cw, ch = crop_4x3(*im.size)
        return im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)

    def save(self, folder, copy_images=False):
        """Write the bundle; with `copy_images` the photos are copied into it (images/), so the folder stands alone."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        images = [str(p) for p in self.images]
        if copy_images:
            (folder / "images").mkdir(exist_ok=True)
            images = [f"images/{i:04d}{p.suffix.lower()}" for i, p in enumerate(self.images)]
            for source, name in zip(self.images, images):
                destination = folder / name
                if not destination.is_file() or not source.samefile(destination):
                    shutil.copyfile(source, destination)
        (folder / "scene.json").write_text(json.dumps(self.proxy))
        (folder / "views.json").write_text(json.dumps(images, indent=1))
        arrays = dict(c2w=self.c2w, K=self.K, sizes=self.sizes)
        if self.depth is not None:
            arrays.update(depth=self.depth.astype(np.float32), depth_K=self.depth_K)
        np.savez_compressed(folder / "views.npz", **arrays)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        v = np.load(folder / "views.npz")
        images = [
            p if (p := Path(s)).is_absolute() else folder / p for s in json.loads((folder / "views.json").read_text())
        ]
        return cls(
            json.loads((folder / "scene.json").read_text()),
            images,
            v["c2w"].astype(float),
            v["K"].astype(float),
            v["sizes"].astype(int),
            v["depth"] if "depth" in v else None,
            v["depth_K"].astype(float) if "depth_K" in v else None,
        )

    @classmethod
    def from_reconstruction(cls, run_dir):
        """The result in a reconstruction run folder (input/input.json, scene/scene.json, scene/geometry.npz).

        The reconstruction works on downsized copies of the input. A context photo is read from the user's own file
        when that file maps onto the copy by a plain resize (K is carried back to its pixels), which keeps its full
        resolution; frames of a video and photos with an EXIF rotation are read from the reconstruction's copies."""
        run = Path(run_dir)
        g = np.load(run / "scene/geometry.npz")
        manifest = json.loads((run / "input/input.json").read_text())
        originals = manifest["source"].get("source_files")
        images, K, sizes = [], [], []
        for i, (frame, K_in) in enumerate(zip(manifest["frames"], g["K"].astype(float))):
            original = Path(originals[i]) if originals else None
            if original is not None and original.is_file() and _plain(original, frame["source_size"]):
                A = np.eye(3)
                A[:2] = np.array(frame["pixel_transform"], float)[:2]
                images.append(original), K.append(np.linalg.inv(A) @ K_in), sizes.append(frame["source_size"])
            else:
                images.append(run / "input" / manifest["image_paths"][i]), K.append(K_in), sizes.append(frame["size"])
        proxy = json.loads((run / "scene/scene.json").read_text())
        proxy.pop("quality", None)  # the review record of the reconstruction is not part of the world
        return cls(
            proxy, images, g["c2w"].astype(float), np.array(K), np.array(sizes, int), g["depth"], g["K"].astype(float)
        )


def _plain(path, size):
    """Whether the file's pixels are the image the reconstruction saw: no EXIF rotation, the recorded size."""
    with Image.open(path) as im:
        return im.getexif().get(274, 1) == 1 and list(im.size) == list(size)
