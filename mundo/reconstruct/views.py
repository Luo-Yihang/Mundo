"""Context views: a folder of images, one image or a video becomes numbered views of one size.

At most `max_frames` images (in the order of their file names) or video frames are taken, evenly spaced, and
downsized to `long_edge` pixels with their aspect ratio kept. The manifest input.json lists the views and, for each
view, the image or video frame it comes from and how its pixels map to the pixels of that source.
"""

import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .io import read_json, write_json

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SHEET_VIEWS, SHEET_COLUMNS = 12, 3  # views on a contact sheet, and in one of its rows


def image_paths(manifest_path):
    """The images of the views of a manifest, in view order."""
    path = Path(manifest_path)
    return [(path.parent / p).resolve() for p in read_json(path)["image_paths"]]


def _resize(image, long_edge):
    """The upright RGB image, downsized so that its longer side is at most `long_edge`."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    factor = min(1.0, long_edge / max(image.size))
    target = tuple(max(1, int(round(v * factor))) for v in image.size)
    return image.resize(target, Image.Resampling.LANCZOS) if target != image.size else image


def _evenly_spaced(count, max_frames):
    """Indices of at most `max_frames` of `count` items, the first and the last included."""
    return np.unique(np.linspace(0, count - 1, min(max_frames, count)).round().astype(int))


def _video_frames(source, max_frames):
    """Evenly spaced frames of a video: (frame indices, RGB images, frames per second)."""
    import cv2

    cap = cv2.VideoCapture(str(source))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count < 2:
            raise ValueError(f"Cannot decode video: {source}")
        indices = _evenly_spaced(count, max_frames)
        images = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed decoding source frame {index}")
            images.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    return indices, images, fps


def prepare_input(source, output, *, max_frames, long_edge):
    """Write the views of `source` (a folder of images, one image or a video) to output/images and return the path of their
    manifest, output/input.json."""
    source, output = Path(source).resolve(), Path(output)
    scene_id = re.sub(r"[^A-Za-z0-9_.-]", "_", source.stem)[:90] or "scene"
    if source.is_dir() or source.suffix.lower() in IMAGE_SUFFIXES:
        files = (
            sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if source.is_dir() else [source]
        )
        if not files:
            raise ValueError(f"No image in {source}")
        indices = _evenly_spaced(len(files), max_frames)
        files = [files[i] for i in indices]
        images = [Image.open(p) for p in files]
        origin = dict(kind="multiview", source_files=[str(p) for p in files])
    else:
        files = None
        indices, images, fps = _video_frames(source, max_frames)
        origin = dict(kind="video", source_file=str(source), fps=fps)
    output.mkdir(parents=True, exist_ok=True)
    # Complete decoding and validation before replacing an existing input set.
    with tempfile.TemporaryDirectory(prefix="prepare-views-", dir=output) as directory:
        staging = Path(directory)
        paths, views = [], []
        for index, (source_index, image) in enumerate(zip(indices, images)):
            source_size = image.size
            image = _resize(image, long_edge)
            name = f"{index:04d}.jpg"
            path = staging / name
            # a JPEG that already is the view (small enough, no EXIF rotation) is copied, not encoded a second time
            if (
                files
                and files[index].suffix.lower() in {".jpg", ".jpeg"}
                and image.size == source_size
                and Image.open(files[index]).getexif().get(274, 1) == 1
            ):
                shutil.copyfile(files[index], path)
            else:
                image.save(path, quality=95, subsampling=0)
            paths.append(f"images/{name}")
            sx, sy = image.width / source_size[0], image.height / source_size[1]
            views.append(
                dict(
                    frame=index,
                    source_frame=int(source_index),  # index among the sorted images, or frame of the video
                    size=list(image.size),
                    source_size=list(source_size),
                    # source pixel -> view pixel, both with integer coordinates at pixel centres
                    pixel_transform=[[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]],
                )
            )
        if len({tuple(view["size"]) for view in views}) != 1:
            raise ValueError("Input images have differing aspect ratios; all views must have the same size")
        write_json(staging / "input.json", dict(scene_id=scene_id, source=origin, image_paths=paths, frames=views))
        (output / "images").mkdir(exist_ok=True)
        for path in paths:
            os.replace(staging / Path(path).name, output / path)
        os.replace(staging / "input.json", output / "input.json")
    return output / "input.json"


def contact_sheets(manifest_path, output, *, frame_ids=None, tile_width=320):
    """Sheets of labelled thumbnails of the views (all of them, or `frame_ids`); returns the paths of the sheets."""
    paths = image_paths(manifest_path)
    frame_ids = list(range(len(paths))) if frame_ids is None else list(frame_ids)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = []
    for start in range(0, len(frame_ids), SHEET_VIEWS):
        selected = frame_ids[start : start + SHEET_VIEWS]
        images = [_resize(Image.open(paths[i]), tile_width) for i in selected]
        tile_h = max(im.height for im in images) + 28
        sheet = Image.new(
            "RGB", (SHEET_COLUMNS * tile_width, tile_h * int(np.ceil(len(images) / SHEET_COLUMNS))), "#101720"
        )
        draw = ImageDraw.Draw(sheet)
        for slot, (frame, im) in enumerate(zip(selected, images)):
            x, y = slot % SHEET_COLUMNS * tile_width, slot // SHEET_COLUMNS * tile_h
            draw.text((x + 8, y + 5), f"frame {frame}", fill="white")
            sheet.paste(im, (x, y + 28))
        target = output / f"sheet_{start // SHEET_VIEWS:03d}.jpg"
        sheet.save(target, quality=95, subsampling=0)
        result.append(target)
    return result
